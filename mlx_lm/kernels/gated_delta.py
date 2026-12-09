# Copyright © 2025 Apple Inc.

"""The gated delta rule's Metal kernels."""

import os
from functools import lru_cache as _lru_cache
from typing import Optional, Tuple

import mlx.core as mx

__all__ = [
    "gated_delta_kernel",
    "gated_delta_kernel_unpacked",
    "gated_delta_kernel_xtree",
]

# For the shapes it supports, the packed kernel is bitwise-identical by
# construction to an explicit-tree comparator kernel that the tests pin it
# against (see _make_gated_delta_packed_kernel). Every other shape (masks,
# vector gates, Dk != 128) and the MLX_GDN_PACKED=0 kill-switch use the
# original simd_sum kernels, unchanged.
_ENABLE_GDN_PACKED = os.environ.get("MLX_GDN_PACKED", "1") != "0"


def _make_gated_delta_kernel(has_mask=False, vectorized=False):
    if not mx.metal.is_available():
        return None
    mask_source = "mask[b_idx * T + t]" if has_mask else "true"

    # Configure g indexing based on whether gating is vectorized
    if vectorized:
        g_comment = "// g: [B, T, Hv, Dk]"
        g_setup = "auto g_ = g + (b_idx * T * Hv + hv_idx) * Dk;"
        g_access = "g_[s_idx]"
        g_advance = "g_ += Hv * Dk;"
    else:
        g_comment = "// g: [B, T, Hv]"
        g_setup = "auto g_ = g + b_idx * T * Hv;"
        g_access = "g_[hv_idx]"
        g_advance = "g_ += Hv;"

    source = f"""
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        // state_in, state_out: [B, Hv, Dv, Dk]
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {{
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }}

        {g_comment}
        {g_setup}
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {{
          if ({mask_source}) {{
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] * {g_access};
              kv_mem += state[i] * k_[s_idx];
            }}
            kv_mem = simd_sum(kv_mem);

            auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

            float out = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] + k_[s_idx] * delta;
              out += state[i] * q_[s_idx];
            }}
            out = simd_sum(out);
            if (thread_index_in_simdgroup == 0) {{
              y[dv_idx] = static_cast<InT>(out);
            }}
          }} else {{
            y[dv_idx] = static_cast<InT>(0);
          }}
          // Increment data pointers to next time step
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          {g_advance}
          beta_ += Hv;
        }}
        for (int i = 0; i < n_per_t; ++i) {{
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }}
    """
    inputs = ["q", "k", "v", "g", "beta", "state_in", "T"]
    if has_mask:
        inputs.append("mask")

    suffix = ""
    if vectorized:
        suffix += "_vec"
    if has_mask:
        suffix += "_mask"

    return mx.fast.metal_kernel(
        name=f"gated_delta_step{suffix}",
        input_names=inputs,
        output_names=["y", "state_out"],
        source=source,
    )


def _make_gated_delta_kernel_xtree():
    """Scalar-gate, unmasked kernel with an explicitly-written reduction.

    This is the unpacked comparator for the packed kernel: it replaces the
    two simd_sum calls with the ascending butterfly (shuffle_xor 1,2,4,8,16)
    written out in source, so the reduction order is a contract of this file
    rather than of the simd_sum lowering. On current Apple GPUs this is the
    same tree simd_sum lowers to, so it is bit-identical to the generic
    kernel there. Only shapes eligible for the packed kernel ever run it;
    masked, vector-gate and Dk != 128 paths keep the original kernels.
    """
    if not mx.metal.is_available():
        return None

    source = """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        // state_in, state_out: [B, Hv, Dv, Dk]
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }

        // g, beta: [B, T, Hv]
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * g_[hv_idx];
            kv_mem += state[i] * k_[s_idx];
          }
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);
          kv_mem += simd_shuffle_xor(kv_mem, 4);
          kv_mem += simd_shuffle_xor(kv_mem, 8);
          kv_mem += simd_shuffle_xor(kv_mem, 16);

          auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + k_[s_idx] * delta;
            out += state[i] * q_[s_idx];
          }
          out += simd_shuffle_xor(out, 1);
          out += simd_shuffle_xor(out, 2);
          out += simd_shuffle_xor(out, 4);
          out += simd_shuffle_xor(out, 8);
          out += simd_shuffle_xor(out, 16);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
    """
    return mx.fast.metal_kernel(
        name="gated_delta_step_xtree",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out"],
        source=source,
    )


def _make_gated_delta_packed_kernel():
    """Make the scalar-gate Dk=128 prefill specialization.

    The generic kernel assigns one 32-lane SIMD-group to each value row. For
    Dk=128 that leaves every lane with only four state elements and performs
    two full-SIMD reductions per row and token. This kernel instead packs
    eight independent value rows into a SIMD-group: four lanes own each row
    and each lane keeps 32 contiguous state elements in registers.

    The reduction reproduces the unpacked comparator
    (_make_gated_delta_kernel_xtree) bitwise BY CONSTRUCTION: both use the
    same explicitly-written ascending butterfly (shuffle_xor 1,2,4,8,16)
    rather than relying on how simd_sum lowers. The butterfly's first three
    levels combine partials that live in a single packed lane (IEEE addition
    is commutative, so the local pairwise tree is bit-identical), and the
    last two levels map onto shuffle_xor(1) and shuffle_xor(2) within the
    four-lane row group. Each 4-element partial keeps the comparator's
    sequential order, so y and the state are bit-identical to it on any
    device. On current Apple GPUs the explicit tree is also bit-identical
    to the simd_sum-based generic kernel.
    """
    if not mx.metal.is_available():
        return None

    source = r"""
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
        y += (b_idx * T * Hv + hv_idx) * Dv;

        // state_in, state_out: [B, Hv, Dv, Dk]
        auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

        float state[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          state[i] = static_cast<float>(i_state[i]);
        }

        // g, beta: [B, T, Hv]
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float gt = static_cast<float>(g_[hv_idx]);

          // Partials mirror the generic kernel: each 4-element chain is one
          // original lane's sequential accumulation.
          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] * gt;
              acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
          }
          // Butterfly levels xor 1,2,4 stay inside this lane (commutative
          // pairwise tree); levels xor 8,16 become the row-group shuffles.
          float kv_mem =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);

          auto delta =
              (static_cast<float>(v_[dv_idx]) - kv_mem) *
              static_cast<float>(beta_[hv_idx]);

          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] + static_cast<float>(k_[e]) * delta;
              acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
          }
          float out =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          out += simd_shuffle_xor(out, 1);
          out += simd_shuffle_xor(out, 2);
          if (lane_in_row == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }

        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<StT>(state[i]);
        }
    """
    return mx.fast.metal_kernel(
        name="gated_delta_step_packed_btree",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out"],
        source=source,
    )


_KDA_DTYPE_TAGS = ((mx.float32, "f32"), (mx.float16, "f16"), (mx.bfloat16, "bf16"))


def _kda_tag(dtype):
    for dt, tag in _KDA_DTYPE_TAGS:
        if dtype == dt:
            return tag
    return None


def _kda_select_tile(T: int, Dk: int, Dv: int):
    lpr = 1
    for cand in (32, 16, 8, 4):
        if Dk % cand == 0 and (Dk // cand) % 4 == 0 and Dk // cand >= 8:
            lpr = cand
            break
    if lpr == 1:
        for cand in (32, 16, 8, 4, 2):
            if Dk % cand == 0 and (Dk // cand) % 4 == 0:
                lpr = cand
                break
    vpl = Dk // lpr
    cap = 48 if T == 1 else 64
    rpl = 4 if 4 * vpl <= cap else (2 if 2 * vpl <= cap else 1)
    while rpl > 1 and ((32 // lpr) * rpl) // 2 >= Dv:
        rpl //= 2
    return lpr, rpl, 4


def _kda_load4(ptr: str, tag: str) -> str:
    if tag == "f32":
        return f"float4(*reinterpret_cast<const device packed_float4*>({ptr}))"
    if tag == "f16":
        return f"float4(half4(*reinterpret_cast<const device packed_half4*>({ptr})))"
    return f"float4(bfloat4(*reinterpret_cast<const device packed_bfloat4*>({ptr})))"


def _kda_store4(ptr: str, tag: str, val: str) -> str:
    if tag == "f32":
        return f"*reinterpret_cast<device packed_float4*>({ptr}) = {val};"
    if tag == "f16":
        return f"*reinterpret_cast<device packed_half4*>({ptr}) = half4({val});"
    return f"*reinterpret_cast<device packed_bfloat4*>({ptr}) = bfloat4({val});"


@_lru_cache(maxsize=None)
def _make_gated_delta_kda_kernel(
    lpr: int,
    rpl: int,
    Dk_val: int,
    in_tag: str,
    g_tag: str,
    st_tag: str,
    vector_gate: bool,
    has_mask: bool,
    pad: bool,
    decode: bool,
    v4: bool,
):
    if not mx.metal.is_available():
        return None
    vpl = Dk_val // lpr
    nc = vpl // 4
    levels = []
    m = 1
    while m < lpr:
        levels.append(m)
        m *= 2
    lines = []
    add = lines.append
    uid = [0]
    tn = "1" if decode else "T"
    tv = "0" if decode else "t"

    add(f"constexpr int LPR = {lpr}; constexpr int RPL = {rpl};")
    add("constexpr int VPL = Dk / LPR; constexpr int RPS = (32 / LPR) * RPL;")
    add("uint n = thread_position_in_grid.z;")
    add("uint b_idx = n / Hv; uint hv_idx = n % Hv; uint hk_idx = hv_idx / (Hv / Hk);")
    add("uint lane = thread_index_in_simdgroup;")
    add("uint lir = lane % LPR;")
    add("uint rbase = thread_position_in_grid.y * RPS + (lane / LPR) * RPL;")
    for r in range(rpl):
        if pad:
            add(f"bool ok{r} = (rbase + {r}) < uint(Dv);")
            add(f"uint row{r} = min(rbase + {r}, uint(Dv - 1));")
        else:
            add(f"uint row{r} = rbase + {r};")
    add(f"auto q_ = q + (b_idx * {tn} * Hk + hk_idx) * Dk + lir * VPL;")
    add(f"auto k_ = k + (b_idx * {tn} * Hk + hk_idx) * Dk + lir * VPL;")
    if vector_gate:
        add(f"auto g_ = g + (b_idx * {tn} * Hv + hv_idx) * Dk + lir * VPL;")
    else:
        add(f"auto g_ = g + b_idx * {tn} * Hv + hv_idx;")
    add(f"auto v_ = v + (b_idx * {tn} * Hv + hv_idx) * Dv;")
    add(f"auto y_ = y + (b_idx * {tn} * Hv + hv_idx) * Dv;")
    add(f"auto beta_ = beta + b_idx * {tn} * Hv + hv_idx;")
    for r in range(rpl):
        add(f"auto si{r} = state_in + (n * Dv + row{r}) * Dk + lir * VPL;")
        for c in range(nc):
            add(f"float4 s{r}_{c} = {_kda_load4(f'si{r} + {4 * c}', st_tag)};")

    def _pairwise(exprs):
        while len(exprs) > 1:
            exprs = [
                f"({exprs[i]} + {exprs[i + 1]})" if i + 1 < len(exprs) else exprs[i]
                for i in range(0, len(exprs), 2)
            ]
        return exprs[0]

    def dot(name, a, b):
        terms = [f"{a}{c}.{e}" for c in range(nc) for e in "xyzw"]
        bterms = [f"{b}{c}.{e}" for c in range(nc) for e in "xyzw"]
        n_per_t = Dk_val // 32 if (Dk_val >= 32 and Dk_val % 32 == 0) else len(terms)
        parts = []
        for p_idx, start in enumerate(range(0, len(terms), n_per_t)):
            pn = f"{name}_p{p_idx}"
            add(f"float {pn} = 0.0f;")
            for idx in range(start, start + n_per_t):
                add(f"{pn} += {terms[idx]} * {bterms[idx]};")
            parts.append(pn)
        add(f"float {name} = {_pairwise(parts)};")

    def reduce(names):
        if not levels:
            return
        full = lpr == 32
        for i in range(0, len(names), 4):
            grp = names[i : i + 4]
            w = 1 if len(grp) == 1 else (2 if len(grp) == 2 else 4)
            if w == 1:
                if full:
                    add(f"{grp[0]} = simd_sum({grp[0]});")
                else:
                    for lv in levels:
                        add(f"{grp[0]} += simd_shuffle_xor({grp[0]}, ushort({lv}));")
            else:
                vals = grp + ["0.0f"] * (w - len(grp))
                reg = f"R{uid[0]}"
                uid[0] += 1
                add(f"float{w} {reg} = float{w}({', '.join(vals)});")
                if full:
                    add(f"{reg} = simd_sum({reg});")
                else:
                    for lv in levels:
                        add(f"{reg} += simd_shuffle_xor({reg}, ushort({lv}));")
                for j, nm in enumerate(grp):
                    add(f"{nm} = {reg}[{j}];")

    add("{" if decode else "for (int t = 0; t < T; ++t) {")
    if has_mask:
        add(f"if (mask[b_idx * {tn} + {tv}]) {{")
    for c in range(nc):
        if vector_gate:
            add(f"float4 g{c} = {_kda_load4(f'g_ + {4 * c}', g_tag)};")
        add(f"float4 k{c} = {_kda_load4(f'k_ + {4 * c}', in_tag)};")
        add(f"float4 q{c} = {_kda_load4(f'q_ + {4 * c}', in_tag)};")
    if not vector_gate:
        add("float gs = static_cast<float>(g_[0]);")
    add("float bt = static_cast<float>(beta_[0]);")
    if v4:
        for j in range(rpl // 4):
            add(f"float4 vv{j} = {_kda_load4(f'v_ + row{4 * j}', in_tag)};")
        for r in range(rpl):
            add(f"float v{r} = vv{r // 4}[{r % 4}];")
    else:
        for r in range(rpl):
            add(f"float v{r} = static_cast<float>(v_[row{r}]);")
    for r in range(rpl):
        for c in range(nc):
            add(f"s{r}_{c} *= {f'g{c}' if vector_gate else 'gs'};")
        dot(f"pk{r}", f"s{r}_", "k")
    reduce([f"pk{r}" for r in range(rpl)])
    for r in range(rpl):
        add(f"float d{r} = (v{r} - pk{r}) * bt;")
        for c in range(nc):
            add(f"s{r}_{c} = s{r}_{c} + k{c} * d{r};")
        dot(f"y{r}", f"s{r}_", "q")
    reduce([f"y{r}" for r in range(rpl)])

    def store_y(vals):
        if v4:
            add("if (lir == 0) {")
            for j in range(rpl // 4):
                add(
                    _kda_store4(
                        f"y_ + row{4 * j}",
                        in_tag,
                        f"float4({', '.join(vals[4 * j : 4 * j + 4])})",
                    )
                )
            add("}")
        else:
            for r in range(rpl):
                g_cond = "lir == 0" + (f" && ok{r}" if pad else "")
                add(f"if ({g_cond}) y_[row{r}] = static_cast<InT>({vals[r]});")

    store_y([f"y{r}" for r in range(rpl)])
    if has_mask:
        add("} else {")
        store_y(["0.0f"] * rpl)
        add("}")
    if not decode:
        add("q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y_ += Hv * Dv; beta_ += Hv;")
        add("g_ += Hv * Dk;" if vector_gate else "g_ += Hv;")
    add("}")
    for r in range(rpl):
        add(f"auto so{r} = state_out + (n * Dv + row{r}) * Dk + lir * VPL;")
        if pad:
            add(f"if (ok{r}) {{")
        for c in range(nc):
            add(_kda_store4(f"so{r} + {4 * c}", st_tag, f"s{r}_{c}"))
        if pad:
            add("}")

    inputs = ["q", "k", "v", "g", "beta", "state_in", "T"]
    if has_mask:
        inputs.append("mask")
    name = (
        f"gated_delta_kda_l{lpr}r{rpl}_k{Dk_val}_{in_tag}_{g_tag}_{st_tag}"
        f"_{'vg' if vector_gate else 'sg'}{'_m' if has_mask else ''}"
        f"{'_pad' if pad else ''}{'_t1' if decode else ''}{'_v4' if v4 else ''}"
    )
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["y", "state_out"],
        source="\n".join("        " + ln for ln in lines),
    )


_gated_delta_kernel = _make_gated_delta_kernel(has_mask=False, vectorized=False)
_gated_delta_kernel_masked = _make_gated_delta_kernel(has_mask=True, vectorized=False)
_gated_delta_kernel_vec = _make_gated_delta_kernel(has_mask=False, vectorized=True)
_gated_delta_kernel_vec_masked = _make_gated_delta_kernel(
    has_mask=True, vectorized=True
)
_gated_delta_kernel_xtree = _make_gated_delta_kernel_xtree()
_gated_delta_kernel_packed = _make_gated_delta_packed_kernel()


def _gated_delta_kernel_impl(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
    *,
    allow_packed: bool,
) -> Tuple[mx.array, mx.array]:
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    input_type = q.dtype
    state_type = state.dtype

    # The packed kernel gives each lane Dk/4 state elements and packs 32/4
    # value rows into a SIMD-group, so it needs Dk == 128 and Dv divisible by
    # 8. It is otherwise generic in B, Hk, Hv and the input element type.
    # Vector gating and padding masks keep the original kernels untouched.
    packed_eligible = (
        mask is None
        and g.ndim == 3
        and Dk == 128
        and Dv % 8 == 0
        and g.dtype == mx.float32
        and state.dtype == mx.float32
    )

    in_tag, g_tag, st_tag = (
        _kda_tag(input_type),
        _kda_tag(g.dtype),
        _kda_tag(state_type),
    )
    kda_eligible = (
        allow_packed
        and _ENABLE_GDN_PACKED
        and B > 0
        and T > 0
        and Dv > 0
        and Dk >= 16
        and Dk % 4 == 0
        and None not in (in_tag, g_tag, st_tag)
    )

    if packed_eligible and allow_packed and _ENABLE_GDN_PACKED:
        kernel = _gated_delta_kernel_packed
        inputs = [q, k, v, g, beta, state, T]
        grid = (32, Dv // 8, B * Hv)
        threadgroup = (32, 2, 1)
    elif kda_eligible:
        lpr, rpl, sgt = _kda_select_tile(T, Dk, Dv)
        rps = (32 // lpr) * rpl
        grid_y = -(-Dv // rps)
        pad = Dv % rps != 0
        v4 = rpl % 4 == 0 and not pad and v.size >= 8
        if k.dtype != input_type:
            k = k.astype(input_type)
        if v.dtype != input_type:
            v = v.astype(input_type)
        if _kda_tag(beta.dtype) is None:
            beta = beta.astype(mx.float32)
        if mask is not None and mask.dtype != mx.bool_:
            mask = mask.astype(mx.bool_)
        kernel = _make_gated_delta_kda_kernel(
            lpr,
            rpl,
            Dk,
            in_tag,
            g_tag,
            st_tag,
            g.ndim == 4,
            mask is not None,
            pad,
            T == 1,
            v4,
        )
        inputs = [q, k, v, g, beta, state, T]
        if mask is not None:
            inputs.append(mask)
        max_tgy = max(1, (grid_y * B * Hv) // 32)
        grid = (32, grid_y, B * Hv)
        threadgroup = (32, max(1, min(sgt, grid_y, max_tgy)), 1)
    elif g.ndim == 4:
        kernel = _gated_delta_kernel_vec
        inputs = [q, k, v, g, beta, state, T]
        if mask is not None:
            kernel = _gated_delta_kernel_vec_masked
            inputs.append(mask)
        grid = (32, Dv, B * Hv)
        threadgroup = (32, 4, 1)
    else:
        kernel = _gated_delta_kernel
        inputs = [q, k, v, g, beta, state, T]
        if mask is not None:
            kernel = _gated_delta_kernel_masked
            inputs.append(mask)
        grid = (32, Dv, B * Hv)
        threadgroup = (32, 4, 1)

    return kernel(
        inputs=inputs,
        template=[
            ("InT", input_type),
            ("StT", state_type),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(B, T, Hv, Dv), state.shape],
        output_dtypes=[input_type, state_type],
    )


def gated_delta_kernel_xtree(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Explicit-tree comparator for the packed kernel (test use).

    Runs the unpacked layout with the same explicitly-written reduction tree
    the packed kernel uses, defining its bitwise contract independently of
    the simd_sum lowering.
    """
    assert mask is None
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    return _gated_delta_kernel_xtree(
        inputs=[q, k, v, g, beta, state, T],
        template=[
            ("InT", q.dtype),
            ("StT", state.dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid=(32, Dv, B * Hv),
        threadgroup=(32, 4, 1),
        output_shapes=[(B, T, Hv, Dv), state.shape],
        output_dtypes=[q.dtype, state.dtype],
    )


def gated_delta_kernel_unpacked(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Run the original one-value-row-per-SIMD-group kernel."""
    return _gated_delta_kernel_impl(q, k, v, g, beta, state, mask, allow_packed=False)


def gated_delta_kernel(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    return _gated_delta_kernel_impl(q, k, v, g, beta, state, mask, allow_packed=True)
