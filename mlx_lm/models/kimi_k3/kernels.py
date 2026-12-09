# Copyright © 2026 Apple Inc.

"""Optimized Kimi-K3 ``attn_res_combine`` kernel for Apple Silicon Metal.

Replaces the stock upstream 512-thread two-pass scalar kernel with:

1. Typed 16-byte vector loads and stores (two ``bfloat4``/``half4`` or
   ``float4``) with runtime pointer-alignment fallback for unaligned views.
2. Adaptive threadgroup sizing up to 1024 threads rounded to a simdgroup
   multiple, minimizing vectors per thread ``M`` and hiding register pressure.
3. Single-pass register caching of ``raw`` in the input dtype when
   ``K * M * V * itemsize <= 256`` bytes per thread, eliminating the entire
   second DRAM pass over ``raw`` across both ``K=8, D=4096`` (128 B/thread)
   and ``K=16, D=7168`` (256 B/thread), while falling back cleanly to two-pass
   reads for larger ``K`` or ``D``.
4. Single-barrier cross-simdgroup ``simd_sum`` reduction so every thread computes
   softmax in registers with no thread-0 serial bottleneck.
5. Traced ``mx.compile`` dispatch for decode batches (``N <= 16``) to remove
   per-call Python primitive build overhead, with eager dispatch for variable
   prefill lengths (``N > 16``) and clean fallback for non-GPU / ``use_kernel=False``.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

__all__ = [
    "attn_res_combine",
]

_HEADER = r"""
#pragma clang diagnostic ignored "-Wc++17-extensions"
#define UNROLL _Pragma("clang loop unroll(full)")

template <int DT> struct ET;
template <> struct ET<0> { typedef float T; };
template <> struct ET<1> { typedef half T; };
template <> struct ET<2> { typedef bfloat T; };

template <typename E> struct Pair8 { vec<E, 4> a; vec<E, 4> b; };
template <typename E, int V> struct VecT { typedef vec<E, V> T; };
template <typename E> struct VecT<E, 1> { typedef E T; };
template <typename E> struct VecT<E, 8> { typedef Pair8<E> T; };

template <int DT, int V> struct Vec {
  typedef typename ET<DT>::T E;
  typedef typename VecT<E, V>::T S;
  static inline void unpack(S r, thread float* f) {
    if constexpr (V == 1) {
      f[0] = float(r);
    } else if constexpr (V == 8) {
      float4 x = float4(r.a);
      float4 y = float4(r.b);
      UNROLL for (int e = 0; e < 4; ++e) {
        f[e] = x[e];
        f[4 + e] = y[e];
      }
    } else {
      vec<float, V> x = vec<float, V>(r);
      UNROLL for (int e = 0; e < V; ++e) f[e] = x[e];
    }
  }
  static inline S pack(thread const float* f) {
    S r;
    if constexpr (V == 1) {
      r = E(f[0]);
    } else if constexpr (V == 8) {
      r.a = vec<E, 4>(float4(f[0], f[1], f[2], f[3]));
      r.b = vec<E, 4>(float4(f[4], f[5], f[6], f[7]));
    } else {
      vec<float, V> x;
      UNROLL for (int e = 0; e < V; ++e) x[e] = f[e];
      r = S(x);
    }
    return r;
  }
};

template <typename S, typename T> inline const device S* rc(const device T* p) {
  return reinterpret_cast<const device S*>(p);
}
template <typename S, typename T> inline const constant S* rc(const constant T* p) {
  return reinterpret_cast<const constant S*>(p);
}
template <typename S, typename T> inline device S* rcw(device T* p) {
  return reinterpret_cast<device S*>(p);
}
template <typename P> inline ulong addr(P p) { return reinterpret_cast<ulong>(p); }

template <int DT, int V, typename PR, typename PP, typename PW, typename PO>
inline bool vec_ok(PR raw, PP partial, PW w_eff, PO out) {
  constexpr ulong m = ulong(V * ((DT == 0) ? 4 : 2)) - 1;
  constexpr ulong mw = ulong((V < 4 ? V : 4) * 4) - 1;
  return ((addr(raw) | addr(partial) | addr(out)) & m) == 0 && (addr(w_eff) & mw) == 0;
}

template <int V, typename PW> inline void load_w(PW w_eff, uint j, thread float* w) {
  constexpr int WV = V < 4 ? V : 4;
  typedef Vec<0, WV> VW;
  auto wp = rc<typename VW::S>(w_eff) + j * (V / WV);
  UNROLL for (int c = 0; c < V / WV; ++c) {
    VW::unpack(wp[c], w + c * WV);
  }
}

template <int K, int D, int T, typename PI, typename PE>
inline void tg_softmax(thread float* acc, PI inv_rms, PE eps, ulong NN, ulong n,
                       uint lane, uint sg, threadgroup float* shm, thread float* wt) {
  constexpr int NACC = K + 2;
  constexpr int NSIMD = T / 32;
  float tot[NACC];
  if constexpr (NSIMD == 1) {
    UNROLL for (int i = 0; i < NACC; ++i) tot[i] = simd_sum(acc[i]);
  } else {
    UNROLL for (int i = 0; i < NACC; ++i) {
      float s = simd_sum(acc[i]);
      if (lane == 0) shm[i * NSIMD + sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL for (int i = 0; i < NACC; ++i) {
      tot[i] = simd_sum(lane < uint(NSIMD) ? shm[i * NSIMD + lane] : 0.0f);
    }
  }
  float rinv = metal::rsqrt(tot[K + 1] / float(D) + eps[0]);
  wt[K] = tot[K] * rinv;
  float m = wt[K];
  UNROLL for (int k = 0; k < K; ++k) {
    wt[k] = tot[k] * inv_rms[ulong(k) * NN + n];
    m = metal::max(m, wt[k]);
  }
  float den = 0.0f;
  UNROLL for (int k = 0; k <= K; ++k) {
    wt[k] = metal::exp(wt[k] - m);
    den += wt[k];
  }
  float rden = 1.0f / den;
  UNROLL for (int k = 0; k <= K; ++k) wt[k] *= rden;
}

template <int DT, int K, int D, int V, int T, int M, bool CACHE, typename PR, typename PI,
          typename PP, typename PW, typename PE, typename PO>
inline void attnres_body(PR raw, PI inv_rms, PP partial, PW w_eff, PE eps, PO out,
                         ulong NN, ulong n, uint tid, uint lane, uint sg, threadgroup float* shm) {
  constexpr int NACC = K + 2;
  constexpr int DV = D / V;
  constexpr bool FULL = (M * T == DV);
  typedef Vec<DT, V> VR;
  typedef typename VR::S S;

  auto rawv = rc<S>(raw);
  auto parv = rc<S>(partial) + n * ulong(DV);
  auto outv = rcw<S>(out) + n * ulong(DV);

  S pc[M];
  S cache[CACHE ? K * M : 1];
  float acc[NACC];
  UNROLL for (int i = 0; i < NACC; ++i) acc[i] = 0.0f;

  UNROLL for (int m = 0; m < M; ++m) {
    const uint j = tid + m * T;
    if (FULL || j < uint(DV)) {
      float w[V], p[V];
      load_w<V>(w_eff, j, w);
      pc[m] = parv[j];
      VR::unpack(pc[m], p);
      UNROLL for (int e = 0; e < V; ++e) {
        acc[K] += p[e] * w[e];
        acc[K + 1] += p[e] * p[e];
      }
      UNROLL for (int k = 0; k < K; ++k) {
        S rv = rawv[(ulong(k) * NN + n) * ulong(DV) + j];
        if constexpr (CACHE) cache[k * M + m] = rv;
        float r[V];
        VR::unpack(rv, r);
        UNROLL for (int e = 0; e < V; ++e) acc[k] += r[e] * w[e];
      }
    }
  }

  float wt[K + 1];
  tg_softmax<K, D, T>(acc, inv_rms, eps, NN, n, lane, sg, shm, wt);

  UNROLL for (int m = 0; m < M; ++m) {
    const uint j = tid + m * T;
    if (FULL || j < uint(DV)) {
      float o[V];
      VR::unpack(pc[m], o);
      UNROLL for (int e = 0; e < V; ++e) o[e] *= wt[K];
      UNROLL for (int k = 0; k < K; ++k) {
        S rv;
        if constexpr (CACHE) {
          rv = cache[k * M + m];
        } else {
          rv = rawv[(ulong(k) * NN + n) * ulong(DV) + j];
        }
        float r[V];
        VR::unpack(rv, r);
        UNROLL for (int e = 0; e < V; ++e) o[e] += wt[k] * r[e];
      }
      outv[j] = VR::pack(o);
    }
  }
}
"""

_SOURCE = r"""
  const ulong n = threadgroup_position_in_grid.y;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float shm[(K + 2) * (T / 32)];
  if (V == 1 || vec_ok<DT, V>(raw, partial, w_eff, out)) {
    attnres_body<DT, K, D, V, T, M, CACHE>(raw, inv_rms, partial, w_eff, eps, out, ulong(N), n, tid, lane, sg, shm);
  } else {
    attnres_body<DT, K, D, 1, T, (D + T - 1) / T, false>(raw, inv_rms, partial, w_eff, eps, out, ulong(N), n, tid, lane, sg, shm);
  }
"""

_DT = {mx.float32: 0, mx.float16: 1, mx.bfloat16: 2}
_VEC_BYTES = 16
_TMAX = 1024
_BUDGET_BYTES = 256
_DECODE_N = 16
_MAX_K_SHM = 250  # (250 + 2) * (1024 / 32) * 4 = 32,256 B <= 32 KB threadgroup memory
_GPU = mx.gpu

_attn_res_kernel = (
    mx.fast.metal_kernel(
        name="kimi_k3_attnres_mix",
        input_names=["raw", "inv_rms", "partial", "w_eff", "eps", "N"],
        output_names=["out"],
        header=_HEADER,
        source=_SOURCE,
    )
    if mx.metal.is_available()
    else None
)

_eps_cache: dict[float, mx.array] = {}
_cfg_cache: dict[tuple[Any, int, int], tuple[list[tuple[str, Any]], int]] = {}
_compiled: dict[float, Any] = {}


@mx.compile
def _attn_res_combine_reference(raw, inv_rms, partial_sum, w_eff, eps):
    pf = partial_sum.astype(mx.float32)
    p_logit = (pf @ w_eff) * mx.rsqrt((pf * pf).mean(axis=-1) + eps)
    logits = mx.concatenate([(raw.astype(mx.float32) @ w_eff) * inv_rms, p_logit[None]])
    p = mx.softmax(logits, axis=0, precise=True)
    out = (p[:-1, ..., None] * raw).sum(axis=0) + p[-1, ..., None] * partial_sum
    return out.astype(partial_sum.dtype)


def _vec_width(D: int, itemsize: int) -> int:
    v = max(1, _VEC_BYTES // itemsize)
    while v > 1 and D % v:
        v //= 2
    return v


def _config(K: int, D: int, itemsize: int) -> tuple[int, int, int, bool]:
    v = _vec_width(D, itemsize)
    dv = D // v
    m = -(-dv // _TMAX)
    t = min(_TMAX, 32 * -(-dv // (32 * m)))
    cache = K * m * v * itemsize <= _BUDGET_BYTES
    return v, t, m, cache


def _dispatch(raw, inv_rms, partial_sum, w_eff, eps):
    K, D = raw.shape[0], raw.shape[-1]
    N = raw.size // (K * D)
    dt = partial_sum.dtype
    key = (dt, K, D)
    cfg = _cfg_cache.get(key)
    if cfg is None:
        v, t, m, cache = _config(K, D, dt.size)
        tmpl = [
            ("DT", _DT[dt]),
            ("K", K),
            ("D", D),
            ("V", v),
            ("T", t),
            ("M", m),
            ("CACHE", cache),
        ]
        cfg = _cfg_cache.setdefault(key, (tmpl, t))
    tmpl, t = cfg
    eps_arr = _eps_cache.get(eps)
    if eps_arr is None:
        eps_arr = _eps_cache.setdefault(eps, mx.array([eps], dtype=mx.float32))
    return _attn_res_kernel(
        inputs=[raw, inv_rms, partial_sum, w_eff, eps_arr, N],
        template=tmpl,
        grid=(t, N, 1),
        threadgroup=(t, 1, 1),
        output_shapes=[partial_sum.shape],
        output_dtypes=[dt],
    )[0]


def attn_res_combine(
    raw: mx.array,
    inv_rms: mx.array,
    partial_sum: mx.array,
    w_eff: mx.array,
    eps: float,
    use_kernel: bool = True,
) -> mx.array:
    """Combine residual blocks with the optimized Metal kernel, else reference."""
    dt = partial_sum.dtype
    if (
        use_kernel
        and _attn_res_kernel is not None
        and dt in _DT
        and raw.dtype == dt
        and raw.size > 0
        and raw.shape[0] <= _MAX_K_SHM
        and mx.default_device() == _GPU
    ):
        if w_eff.dtype != mx.float32:
            w_eff = w_eff.astype(mx.float32)
        K, D = raw.shape[0], raw.shape[-1]
        N = raw.size // (K * D)
        if N > _DECODE_N:
            return _dispatch(raw, inv_rms, partial_sum, w_eff, eps)
        fn = _compiled.get(eps)
        if fn is None:
            fn = _compiled.setdefault(
                eps, mx.compile(lambda r, i, p, w: _dispatch(r, i, p, w, eps))
            )
        return fn(raw, inv_rms, partial_sum, w_eff)
    return _attn_res_combine_reference(raw, inv_rms, partial_sum, w_eff, eps)
