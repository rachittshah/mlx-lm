# Copyright © 2026 Apple Inc.

"""Fused Metal kernels for the Qwen3.5 GatedDeltaNet decode/prefill path.

Two kernels replace the elementwise glue around Apple's gated delta kernel:

1. ``fused_conv1d_silu_qknorm_step``: depthwise causal conv1d (K taps) + SiLU,
   the q/k RMS (L2) norm with the readout scales, beta = sigmoid(b),
   g = exp(-exp(A_log) * softplus(a + dt_bias)) and the rolled conv state.
   One launch, reading qkv/b/a straight out of the fused projection buffer
   (or directly from separate qkv, b, a buffers via ``_split``).
2. ``fused_rmsnorm_silu_gate``: Qwen3NextRMSNormGated (RMS norm with weight,
   then precise SiLU gate) reading z straight out of the projection buffer
   (or directly from z via ``_split``).

Numerics mirror the stock MLX ops at every rounding point. The Metal helpers
below copy the expressions of MLX's ``Sigmoid`` and ``LogAddExp`` functors
verbatim and run them on the same element type, so bf16/fp16 rounding matches
the stock graph. The rest of the module holds the stock baselines (built from
the exact mlx / mlx-lm ops) and float32 references used by the tests.
"""

from __future__ import annotations

import struct
from typing import Optional

import mlx.core as mx

_SIMD = 32
_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

# Copies of MLX's Sigmoid (unary_ops.h) and LogAddExp (binary_ops.h) functors.
# Keeping the expressions identical keeps the intermediate rounding identical
# for bfloat16_t / half / float.
_HEADER = """
template <typename T>
inline T kda_sigmoid(T x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

template <typename T>
inline T kda_logaddexp(T x, T y) {
  if (metal::isnan(x) || metal::isnan(y)) {
    return metal::numeric_limits<T>::quiet_NaN();
  }
  constexpr T inf = metal::numeric_limits<T>::infinity();
  T maxval = metal::max(x, y);
  T minval = metal::min(x, y);
  return (minval == -inf || maxval == inf)
      ? maxval
      : (maxval + log1p(metal::exp(minval - maxval)));
}
"""


def _f32_literal(x: float) -> str:
    """Metal float literal that parses to exactly float32(x) (what MLX passes)."""
    f32 = struct.unpack("f", struct.pack("f", x))[0]
    return f"{f32:.9e}f"


# --------------------------------------------------------------------------
# Kernel 1: conv1d + SiLU + q/k norm + g/beta + new conv state
# --------------------------------------------------------------------------

# Grid: (32 lanes, NH = 2*HK + HV heads, B*S rows). One SIMD-group per
# (b, s, head); each lane owns D/32 contiguous channels of the head.
_CONV_BODY = """
  constexpr int C = 2 * HK * DK + HV * DV;
  constexpr int NH = 2 * HK + HV;
  constexpr int KM1 = KW - 1;
  constexpr int NMAX = (DK > DV ? DK : DV) / 32;

  const int lane = int(thread_position_in_grid.x);
  const int head = int(thread_position_in_grid.y);
  const int bs = int(thread_position_in_grid.z);
  if (head >= NH) {
    return;
  }
  const int S = __S_EXPR__;
  const int b = bs / S;
  const int s = bs - b * S;

  const bool is_v = head >= 2 * HK;
  const int n = is_v ? DV / 32 : DK / 32;
  const int ch0 = is_v ? 2 * HK * DK + (head - 2 * HK) * DV : head * DK;
  const int c0 = ch0 + lane * n;

  float acc[NMAX];
  for (int i = 0; i < NMAX; ++i) {
    acc[i] = 0.0f;
  }
  for (int j = 0; j < KW; ++j) {
    const int r = s + j - KM1;
    const device T* src = nullptr;
    if (r < 0) {
      __STATE_ROW__
    } else {
      __MASK_GUARD__ src = __QKV_ROW__;
    }
    if (src != nullptr) {
      if (VEC4_ALIGNED && n == 4) {
        const vec<T, 4> x4 = *reinterpret_cast<const device vec<T, 4>*>(src + c0);
        for (int i = 0; i < 4; ++i) {
          acc[i] += static_cast<float>(conv_weight[(c0 + i) * KW + j]) *
              static_cast<float>(x4[i]);
        }
      } else {
        for (int i = 0; i < n; ++i) {
          acc[i] += static_cast<float>(conv_weight[(c0 + i) * KW + j]) *
              static_cast<float>(src[c0 + i]);
        }
      }
    }
  }

  // SiLU with stock rounding: conv -> T, sigmoid in T, x * sig in T.
  T o[NMAX];
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) {
    T c = static_cast<T>(acc[i]);
    T sg = kda_sigmoid(c);
    o[i] = c * sg;
    float of = static_cast<float>(o[i]);
    ss += of * of;
  }

  const size_t row = size_t(bs);
  if (!is_v) {
    ss = simd_sum(ss);
    const float inv = metal::precise::rsqrt(ss / DK + RMS_EPS);
    const bool is_q = head < HK;
    const T scale = static_cast<T>(is_q ? Q_SCALE : K_SCALE);
    device T* dst = is_q ? q : k;
    const int hh = is_q ? head : head - HK;
    const size_t base = (row * HK + hh) * DK + lane * n;
    if (n == 4) {
      vec<T, 4> out4;
      for (int i = 0; i < 4; ++i) {
        out4[i] = scale * static_cast<T>(o[i] * inv);
      }
      *reinterpret_cast<device vec<T, 4>*>(dst + base) = out4;
    } else {
      for (int i = 0; i < n; ++i) {
        dst[base + i] = scale * static_cast<T>(o[i] * inv);
      }
    }
  } else {
    const int hv = head - 2 * HK;
    const size_t base = (row * HV + hv) * DV + lane * n;
    if (n == 4) {
      *reinterpret_cast<device vec<T, 4>*>(v + base) = vec<T, 4>(o[0], o[1], o[2], o[3]);
    } else {
      for (int i = 0; i < n; ++i) {
        v[base + i] = o[i];
      }
    }
    if (lane == 0) {
      beta[row * HV + hv] = kda_sigmoid(__B_VAL__);
      TG ab = static_cast<TG>(__A_VAL__) + static_cast<TG>(dt_bias[hv]);
      TG sp = kda_logaddexp(ab, static_cast<TG>(0));
      const float alog_f = static_cast<float>(A_log[hv]);
      const float ea = metal::precise::exp(alog_f);
      const float sp_f = static_cast<float>(sp);
      float prod = ea * sp_f;
      if (sp_f == 0.0f && metal::isinf(ea)) {
        const float ab_f = static_cast<float>(__A_VAL__) + static_cast<float>(dt_bias[hv]);
        prod = metal::isfinite(ab_f) ? metal::precise::exp(alog_f + ab_f) : 0.0f;
      }
      g[row * HV + hv] = metal::precise::exp(-prod);
    }
  }

  // New conv state = last K-1 rows of concat([conv_state, qkv]).
  if (s == S - 1) {
    for (int rr = 0; rr < KM1; ++rr) {
      const int r = S + rr - KM1;
      device T* dst = new_conv_state + (size_t(b) * KM1 + rr) * C + c0;
      const device T* src = nullptr;
      if (r < 0) {
        __STATE_ROW_NEW__
      } else {
        __MASK_GUARD__ src = __QKV_ROW__;
      }
      if (src == nullptr) {
        if (n == 4) {
          *reinterpret_cast<device vec<T, 4>*>(dst) = vec<T, 4>(static_cast<T>(0));
        } else {
          for (int i = 0; i < n; ++i) {
            dst[i] = static_cast<T>(0);
          }
        }
      } else if (VEC4_ALIGNED && n == 4) {
        *reinterpret_cast<device vec<T, 4>*>(dst) =
            *reinterpret_cast<const device vec<T, 4>*>(src + c0);
      } else {
        for (int i = 0; i < n; ++i) {
          dst[i] = src[c0 + i];
        }
      }
    }
  }
"""

_CONV_KERNELS: dict[tuple, object] = {}


def _build_conv_msl(
    has_state: bool,
    has_mask: bool,
    split_inputs: bool,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    kw: int,
    p_stride: int,
    qkv_off: int,
    b_off: int,
    a_off: int,
    eps: float,
) -> tuple[str, list[str]]:
    inv_scale = dk**-0.5
    vec4 = int((dk == 128 or dv == 128) and (p_stride % 4 == 0) and (qkv_off % 4 == 0))
    if split_inputs:
        s_expr = "qkv_shape[1]"
        qkv_row = "qkv + (size_t(b) * S + r) * C"
        b_val = "b_in[row * HV + hv]"
        a_val = "a_in[row * HV + hv]"
        inputs = ["qkv", "b_in", "a_in"]
        vec4 = int(dk == 128 or dv == 128)
    else:
        s_expr = "proj_shape[1]"
        qkv_row = "proj + (size_t(b) * S + r) * P + QKV_OFF"
        b_val = "proj[row * P + B_OFF + hv]"
        a_val = "proj[row * P + A_OFF + hv]"
        inputs = ["proj"]

    if has_state:
        inputs.append("conv_state")
        state_row = "src = conv_state + (size_t(b) * KM1 + (KM1 + r)) * C;"
        state_row_new = "src = conv_state + (size_t(b) * KM1 + (S + rr)) * C;"
    else:
        state_row = ""
        state_row_new = ""
    inputs += ["conv_weight", "A_log", "dt_bias"]
    if has_mask:
        inputs.append("mask")
        guard = "if (mask[size_t(b) * S + r])"
    else:
        guard = ""

    body = (
        _CONV_BODY.replace("__S_EXPR__", s_expr)
        .replace("__QKV_ROW__", qkv_row)
        .replace("__B_VAL__", b_val)
        .replace("__A_VAL__", a_val)
        .replace("__STATE_ROW__", state_row)
        .replace("__STATE_ROW_NEW__", state_row_new)
        .replace("__MASK_GUARD__", guard)
    )
    consts = (
        f"  constexpr int HK = {hk};\n"
        f"  constexpr int HV = {hv};\n"
        f"  constexpr int DK = {dk};\n"
        f"  constexpr int DV = {dv};\n"
        f"  constexpr int KW = {kw};\n"
        f"  constexpr int P = {p_stride};\n"
        f"  constexpr int QKV_OFF = {qkv_off};\n"
        f"  constexpr int B_OFF = {b_off};\n"
        f"  constexpr int A_OFF = {a_off};\n"
        f"  constexpr bool VEC4_ALIGNED = {'true' if vec4 else 'false'};\n"
        f"  constexpr float RMS_EPS = {_f32_literal(eps * inv_scale**2)};\n"
        f"  constexpr float Q_SCALE = {_f32_literal(inv_scale**2)};\n"
        f"  constexpr float K_SCALE = {_f32_literal(inv_scale)};\n"
    )
    return consts + body, inputs


def _conv_kernel(
    has_state: bool,
    has_mask: bool,
    split_inputs: bool,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    kw: int,
    p_stride: int,
    qkv_off: int,
    b_off: int,
    a_off: int,
    eps: float,
):
    key = (
        has_state,
        has_mask,
        split_inputs,
        hk,
        hv,
        dk,
        dv,
        kw,
        p_stride,
        qkv_off,
        b_off,
        a_off,
        float(eps),
    )
    kern = _CONV_KERNELS.get(key)
    if kern is not None:
        return kern
    source, inputs = _build_conv_msl(
        has_state,
        has_mask,
        split_inputs,
        hk,
        hv,
        dk,
        dv,
        kw,
        p_stride,
        qkv_off,
        b_off,
        a_off,
        eps,
    )
    name = f"qwen35_conv_{len(_CONV_KERNELS)}"
    kern = mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["q", "k", "v", "g", "beta", "new_conv_state"],
        source=source,
        header=_HEADER,
    )
    _CONV_KERNELS[key] = kern
    return kern


_PROMOTED: dict[tuple, mx.Dtype] = {}


def _promoted(a: mx.Dtype, b: mx.Dtype) -> mx.Dtype:
    """Result dtype of a + b under MLX promotion (cached, so decode adds no nodes)."""
    key = (a, b)
    res = _PROMOTED.get(key)
    if res is None:
        res = (mx.zeros((), dtype=a) + mx.zeros((), dtype=b)).dtype
        _PROMOTED[key] = res
    return res


def _check_common(
    proj, num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_weight, offsets
):
    if proj.ndim != 3:
        raise ValueError(f"proj must be [B, S, P], got shape {proj.shape}")
    if proj.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"unsupported proj dtype {proj.dtype}")
    if head_k_dim % _SIMD or head_v_dim % _SIMD:
        raise ValueError("head_k_dim and head_v_dim must be multiples of 32")
    C = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
    w = conv_weight
    if (
        w.ndim not in (2, 3)
        or (w.ndim == 3 and w.shape[2] != 1)
        or w.shape[0] != C
        or w.shape[1] < 1
    ):
        raise ValueError(f"conv_weight must be [{C}, K(, 1)], got {conv_weight.shape}")
    if conv_weight.dtype != proj.dtype:
        raise ValueError(
            f"conv_weight dtype {conv_weight.dtype} must match proj dtype {proj.dtype}"
        )
    P = proj.shape[-1]
    qkv_offset, b_offset, a_offset = offsets
    for off, width, label in (
        (qkv_offset, C, "qkv"),
        (b_offset, num_v_heads, "b"),
        (a_offset, num_v_heads, "a"),
    ):
        if off < 0 or off + width > P:
            raise ValueError(
                f"{label} slice [{off}, {off + width}) out of range for P={P}"
            )
    return C, w


def _conv_dispatch(
    kern,
    inputs: list[mx.array],
    T: mx.Dtype,
    TG: mx.Dtype,
    B: int,
    S: int,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    km1: int,
    C: int,
):
    n_heads = 2 * hk + hv
    tg_y = 2 if B * S * n_heads <= 128 else 4
    return tuple(
        kern(
            inputs=inputs,
            template=[("T", T), ("TG", TG)],
            grid=(_SIMD, n_heads, B * S),
            threadgroup=(_SIMD, tg_y, 1),
            output_shapes=[
                (B, S, hk, dk),
                (B, S, hk, dk),
                (B, S, hv, dv),
                (B, S, hv),
                (B, S, hv),
                (B, km1, C),
            ],
            output_dtypes=[T, T, T, mx.float32, T, T],
        )
    )


def _conv_step_unchecked(
    kern,
    proj: mx.array,
    conv_state: Optional[mx.array],
    conv_weight: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    mask: Optional[mx.array],
    tg_dtype: mx.Dtype,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    km1: int,
    C: int,
):
    B, S, _ = proj.shape
    inputs = [proj]
    if conv_state is not None:
        inputs.append(conv_state)
    inputs += [conv_weight, A_log, dt_bias]
    if mask is not None:
        inputs.append(mask)
    return _conv_dispatch(
        kern, inputs, proj.dtype, tg_dtype, B, S, hk, hv, dk, dv, km1, C
    )


def _conv_split_unchecked(
    kern,
    qkv: mx.array,
    b_in: mx.array,
    a_in: mx.array,
    conv_state: Optional[mx.array],
    conv_weight: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    mask: Optional[mx.array],
    tg_dtype: mx.Dtype,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    km1: int,
    C: int,
):
    B, S, _ = qkv.shape
    inputs = [qkv, b_in, a_in]
    if conv_state is not None:
        inputs.append(conv_state)
    inputs += [conv_weight, A_log, dt_bias]
    if mask is not None:
        inputs.append(mask)
    return _conv_dispatch(
        kern, inputs, qkv.dtype, tg_dtype, B, S, hk, hv, dk, dv, km1, C
    )


def fused_conv1d_silu_qknorm_step(
    proj: mx.array,
    conv_state: Optional[mx.array],
    conv_weight: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    qkv_offset: int,
    b_offset: int,
    a_offset: int,
    mask: Optional[mx.array] = None,
    eps: float = 1e-6,
):
    """Fused conv1d + SiLU + q/k norm + g/beta + conv-state roll in one Metal launch."""
    C, w = _check_common(
        proj,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        conv_weight,
        (qkv_offset, b_offset, a_offset),
    )
    B, S, P = proj.shape
    if S < 1:
        raise ValueError("S must be >= 1")
    K = w.shape[1]
    T = proj.dtype
    if conv_state is not None:
        if conv_state.shape != (B, K - 1, C) or conv_state.dtype != T:
            raise ValueError(
                f"conv_state must be [{B}, {K - 1}, {C}] {T}, got {conv_state.shape} {conv_state.dtype}"
            )
    if mask is not None and (mask.shape != (B, S) or mask.dtype != mx.bool_):
        raise ValueError(f"mask must be bool [{B}, {S}], got {mask.shape} {mask.dtype}")
    for arr, label in ((A_log, "A_log"), (dt_bias, "dt_bias")):
        if arr.shape != (num_v_heads,) or not mx.issubdtype(arr.dtype, mx.floating):
            raise ValueError(
                f"{label} must be a float [{num_v_heads}] array, got {arr.shape} {arr.dtype}"
            )

    kern = _conv_kernel(
        conv_state is not None,
        mask is not None,
        False,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        K,
        P,
        qkv_offset,
        b_offset,
        a_offset,
        eps,
    )
    inputs = [proj]
    if conv_state is not None:
        inputs.append(conv_state)
    inputs += [w, A_log, dt_bias]
    if mask is not None:
        inputs.append(mask)
    return _conv_dispatch(
        kern,
        inputs,
        T,
        _promoted(T, dt_bias.dtype),
        B,
        S,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        K - 1,
        C,
    )


def fused_conv1d_silu_qknorm_split(
    qkv: mx.array,
    b_in: mx.array,
    a_in: mx.array,
    conv_state: Optional[mx.array],
    conv_weight: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    mask: Optional[mx.array] = None,
    eps: float = 1e-6,
):
    """Zero-copy variant for unfused projections (reads qkv, b_in, a_in directly)."""
    if head_k_dim % _SIMD or head_v_dim % _SIMD:
        raise ValueError("head_k_dim and head_v_dim must be multiples of 32")
    C = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
    B, S, _ = qkv.shape
    T = qkv.dtype
    K = conv_weight.shape[1]
    if qkv.shape != (B, S, C) or T not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"qkv must be [{B}, {S}, {C}] in supported float dtype, got {qkv.shape} {T}"
        )
    if b_in.shape != (B, S, num_v_heads) or b_in.dtype != T:
        raise ValueError(
            f"b_in must be [{B}, {S}, {num_v_heads}] {T}, got {b_in.shape} {b_in.dtype}"
        )
    if a_in.shape != (B, S, num_v_heads) or a_in.dtype != T:
        raise ValueError(
            f"a_in must be [{B}, {S}, {num_v_heads}] {T}, got {a_in.shape} {a_in.dtype}"
        )
    if conv_weight.dtype != T:
        raise ValueError(f"conv_weight dtype {conv_weight.dtype} must match {T}")
    if conv_state is not None and (
        conv_state.shape != (B, K - 1, C) or conv_state.dtype != T
    ):
        raise ValueError(f"conv_state must be [{B}, {K - 1}, {C}] {T}")
    if mask is not None and (mask.shape != (B, S) or mask.dtype != mx.bool_):
        raise ValueError(f"mask must be bool [{B}, {S}]")

    kern = _conv_kernel(
        conv_state is not None,
        mask is not None,
        True,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        K,
        C,
        0,
        0,
        0,
        eps,
    )
    inputs = [qkv, b_in, a_in]
    if conv_state is not None:
        inputs.append(conv_state)
    inputs += [conv_weight, A_log, dt_bias]
    if mask is not None:
        inputs.append(mask)
    return _conv_dispatch(
        kern,
        inputs,
        T,
        _promoted(T, dt_bias.dtype),
        B,
        S,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        K - 1,
        C,
    )


# --------------------------------------------------------------------------
# Kernel 2: gated RMS norm (Qwen3NextRMSNormGated + precise_swiglu)
# --------------------------------------------------------------------------

# Grid: (32 lanes, HV heads, B*S rows). One SIMD-group per (b, s, head).
_GATE_BODY = """
  constexpr int N = DV / 32;
  const int lane = int(thread_position_in_grid.x);
  const int head = int(thread_position_in_grid.y);
  const size_t bs = size_t(thread_position_in_grid.z);
  if (head >= HV) {
    return;
  }
  const size_t ybase = (bs * HV + head) * DV + lane * N;
  const size_t zbase = __ZBASE__;

  T yv[N];
  float ss = 0.0f;
  if (N == 4) {
    const vec<T, 4> y4 = *reinterpret_cast<const device vec<T, 4>*>(y + ybase);
    for (int i = 0; i < 4; ++i) {
      yv[i] = y4[i];
      float f = static_cast<float>(yv[i]);
      ss += f * f;
    }
  } else {
    for (int i = 0; i < N; ++i) {
      yv[i] = y[ybase + i];
      float f = static_cast<float>(yv[i]);
      ss += f * f;
    }
  }
  ss = simd_sum(ss);
  const float inv = metal::precise::rsqrt(ss / DV + EPS);
  if (N == 4 && VEC4_Z) {
    const vec<T, 4> w4 = *reinterpret_cast<const device vec<T, 4>*>(weight + lane * 4);
    const vec<T, 4> z4 = *reinterpret_cast<const device vec<T, 4>*>(__ZSRC__ + zbase);
    vec<T, 4> o4;
    for (int i = 0; i < 4; ++i) {
      T xn = w4[i] * static_cast<T>(yv[i] * inv);
      float zf = static_cast<float>(z4[i]);
      float gate = zf * kda_sigmoid(zf);
      o4[i] = static_cast<T>(gate * static_cast<float>(xn));
    }
    *reinterpret_cast<device vec<T, 4>*>(out + ybase) = o4;
  } else {
    for (int i = 0; i < N; ++i) {
      T xn = weight[lane * N + i] * static_cast<T>(yv[i] * inv);
      float zf = static_cast<float>(__ZSRC__[zbase + i]);
      float gate = zf * kda_sigmoid(zf);
      out[ybase + i] = static_cast<T>(gate * static_cast<float>(xn));
    }
  }
"""

_GATE_KERNELS: dict[tuple, object] = {}


def _gate_kernel(
    split_inputs: bool, hv: int, dv: int, p_stride: int, z_off: int, eps: float
):
    key = (split_inputs, hv, dv, p_stride, z_off, float(eps))
    kern = _GATE_KERNELS.get(key)
    if kern is not None:
        return kern
    if split_inputs:
        zbase = "(bs * HV + head) * DV + lane * N"
        zsrc = "z_in"
        vec4_z = dv == 128
        inputs = ["y", "z_in", "weight"]
    else:
        zbase = "bs * P + Z_OFF + head * DV + lane * N"
        zsrc = "proj"
        vec4_z = (dv == 128) and (p_stride % 4 == 0) and (z_off % 4 == 0)
        inputs = ["y", "proj", "weight"]
    consts = (
        f"  constexpr int HV = {hv};\n"
        f"  constexpr int DV = {dv};\n"
        f"  constexpr int P = {p_stride};\n"
        f"  constexpr int Z_OFF = {z_off};\n"
        f"  constexpr bool VEC4_Z = {'true' if vec4_z else 'false'};\n"
        f"  constexpr float EPS = {_f32_literal(eps)};\n"
    )
    body = _GATE_BODY.replace("__ZBASE__", zbase).replace("__ZSRC__", zsrc)
    kern = mx.fast.metal_kernel(
        name=f"qwen35_gate_{len(_GATE_KERNELS)}",
        input_names=inputs,
        output_names=["out"],
        source=consts + body,
        header=_HEADER,
    )
    _GATE_KERNELS[key] = kern
    return kern


def _check_gate(y, proj, weight, z_offset):
    if y.ndim != 4 or proj.ndim != 3 or y.shape[:2] != proj.shape[:2]:
        raise ValueError(
            f"y must be [B, S, Hv, Dv] matching proj [B, S, P], got {y.shape}, {proj.shape}"
        )
    if (
        y.dtype not in _SUPPORTED_DTYPES
        or proj.dtype != y.dtype
        or weight.dtype != y.dtype
    ):
        raise ValueError(
            f"y, proj and weight must share a bf16/fp16/fp32 dtype, got {y.dtype}, {proj.dtype}, {weight.dtype}"
        )
    _, _, Hv, Dv = y.shape
    if Dv % _SIMD:
        raise ValueError("head_v_dim must be a multiple of 32")
    if weight.shape != (Dv,):
        raise ValueError(f"weight must be [{Dv}], got {weight.shape}")
    if z_offset < 0 or z_offset + Hv * Dv > proj.shape[-1]:
        raise ValueError(
            f"z slice [{z_offset}, {z_offset + Hv * Dv}) out of range for P={proj.shape[-1]}"
        )


def _gate_unchecked(
    kern, y: mx.array, z_or_proj: mx.array, weight: mx.array
) -> mx.array:
    B, S, Hv, Dv = y.shape
    T = y.dtype
    tg_y = 2 if B * S * Hv <= 128 else 4
    (out,) = kern(
        inputs=[y, z_or_proj, weight],
        template=[("T", T)],
        grid=(_SIMD, Hv, B * S),
        threadgroup=(_SIMD, tg_y, 1),
        output_shapes=[(B, S, Hv * Dv)],
        output_dtypes=[T],
    )
    return out


def fused_rmsnorm_silu_gate(
    y: mx.array, proj: mx.array, weight: mx.array, *, z_offset: int, eps: float
) -> mx.array:
    """Qwen3NextRMSNormGated(y, z) in one Metal launch, z read from proj at z_offset."""
    _check_gate(y, proj, weight, z_offset)
    B, S, Hv, Dv = y.shape
    P = proj.shape[-1]
    kern = _gate_kernel(False, Hv, Dv, P, z_offset, eps)
    tg_y = 2 if B * S * Hv <= 128 else 4
    (out,) = kern(
        inputs=[y, proj, weight],
        template=[("T", y.dtype)],
        grid=(_SIMD, Hv, B * S),
        threadgroup=(_SIMD, tg_y, 1),
        output_shapes=[(B, S, Hv * Dv)],
        output_dtypes=[y.dtype],
    )
    return out


def fused_rmsnorm_silu_gate_split(
    y: mx.array, z_in: mx.array, weight: mx.array, *, eps: float
) -> mx.array:
    """Zero-copy variant reading separate z_in [B, S, Hv, Dv] directly."""
    if y.ndim != 4 or z_in.shape != y.shape:
        raise ValueError(f"z_in must match y {y.shape}, got {z_in.shape}")
    T = y.dtype
    if T not in _SUPPORTED_DTYPES or z_in.dtype != T or weight.dtype != T:
        raise ValueError("y, z_in and weight must share a supported float dtype")
    B, S, Hv, Dv = y.shape
    if Dv % _SIMD or weight.shape != (Dv,):
        raise ValueError("invalid Dv or weight shape")
    kern = _gate_kernel(True, Hv, Dv, Hv * Dv, 0, eps)
    tg_y = 2 if B * S * Hv <= 128 else 4
    (out,) = kern(
        inputs=[y, z_in, weight],
        template=[("T", T)],
        grid=(_SIMD, Hv, B * S),
        threadgroup=(_SIMD, tg_y, 1),
        output_shapes=[(B, S, Hv * Dv)],
        output_dtypes=[T],
    )
    return out
