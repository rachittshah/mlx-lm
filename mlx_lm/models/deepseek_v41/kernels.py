# Copyright © 2026 Apple Inc.

"""Optimized DeepSeek-V4.1 mHC Sinkhorn normalization for Apple Silicon Metal.

Replaces the stock upstream one-thread-per-matrix scalar loop with adaptive
register-resident / simdgroup-cooperative kernels:

* HC = 4 (16 floats): 1 thread per matrix, 16 float4-packed registers, static
  row/column passes, fast::divide reciprocal multiply (eliminates stack array
  indexing and 4x division count).
* HC = 8 (64 floats): 2 lanes per matrix (32 floats / 4 rows each),
  register-only simd_shuffle_xor(1) butterfly column sums.
* HC = 16 (256 floats): 4 lanes per matrix (64 floats / 4 rows each),
  2-step simd_shuffle_xor butterfly column sums (avoids the 256-float register
  spill that throttles 1-thread-per-matrix at HC=16).
* HC = 32 (1024 floats): 16 lanes per matrix (64 floats / 2 rows each),
  4-step simd_shuffle_xor butterfly column sums.
* Other HC (not a power of two, < 4, or > 32): 1-thread-per-matrix scalar
  fallback with static row/column passes and reciprocal multiply.
* CPU / non-Metal / iters < 1 / empty tensor: upstream array fallback.
"""

from __future__ import annotations

from typing import Callable

import mlx.core as mx

__all__ = [
    "sinkhorn",
]

_PREFIX = "ds41_sinkhorn"
_SIMD = 32
_TG = 256
_VT = {1: "float", 2: "float2", 4: "float4"}
_RECIP = {
    "op": "1.0f / ({x})",
    "fast": "fast::divide(1.0f, {x})",
    "precise": "precise::divide(1.0f, {x})",
}
_E = {4: 16, 8: 32, 16: 64, 32: 64}


def _tree_sum(terms: list[str]) -> str:
    terms = list(terms)
    while len(terms) > 1:
        nxt = [f"({terms[i]} + {terms[i + 1]})" for i in range(0, len(terms) - 1, 2)]
        if len(terms) % 2:
            nxt.append(terms[-1])
        terms = nxt
    return terms[0]


def _hsum(var: str, w: int) -> str:
    if w == 1:
        return var
    if w == 2:
        return f"({var}.x + {var}.y)"
    return f"(({var}.x + {var}.y) + ({var}.z + {var}.w))"


def _masks(lo: int, hi: int) -> list[int]:
    out, m = [], lo
    while m < hi:
        out.append(m)
        m *= 2
    return out


def _coop_source(hc: int, e: int, f32: bool, recip: str = "fast") -> str:
    rc = _RECIP[recip].format
    hc2 = hc * hc
    lanes = hc2 // e
    w = min(e, 4)
    vt = _VT[w]
    chunks = e // w
    assert hc2 % e == 0 and lanes <= _SIMD and (lanes & (lanes - 1)) == 0

    src: list[str] = []
    if lanes == 1:
        src += [
            "uint slot = thread_position_in_grid.x;",
            f"uint base = slot * {e}u;",
        ]
    else:
        src += [
            "uint lane = thread_index_in_simdgroup;",
            "uint slot = threadgroup_position_in_grid.x * threads_per_threadgroup.x"
            f" + simdgroup_index_in_threadgroup * {_SIMD}u + lane;",
            "uint total = 1u;",
            "for (int i = 0; i < comb_ndim; i++) { total *= uint(comb_shape[i]); }",
            f"bool live = slot * {e}u < total;",
            f"uint base = (live ? slot : (lane & {lanes - 1}u)) * {e}u;",
        ]

    for j in range(chunks):
        off = f"base + {j * w}u"
        if w == 1:
            src.append(f"float v{j} = float(comb[{off}]);")
        elif f32:
            src.append(f"{vt} v{j} = *(const device packed_{vt}*)(comb + {off});")
        else:
            comps = ", ".join(f"float(comb[{off} + {k}u])" for k in range(w))
            src.append(f"{vt} v{j} = {vt}({comps});")
    src.append("float e = float(eps[0]);")

    row: list[str] = []
    col: list[str] = []
    if e >= hc:
        rows_per_lane = e // hc
        q_per_row = hc // 4
        for i in range(rows_per_lane):
            js = [i * q_per_row + q for q in range(q_per_row)]
            row.append(f"{{ float4 t = {_tree_sum([f'v{j}' for j in js])};")
            row.append(f"  float inv = {rc(x=_hsum('t', 4) + ' + e')};")
            row += [f"  v{j} *= inv;" for j in js]
            row.append("}")
        for q in range(q_per_row):
            js = [i * q_per_row + q for i in range(rows_per_lane)]
            col.append(f"{{ float4 c = {_tree_sum([f'v{j}' for j in js])};")
            col += [
                f"  c += simd_shuffle_xor(c, (ushort){m});" for m in _masks(1, lanes)
            ]
            col.append(f"  c = {rc(x='c + e')};")
            col += [f"  v{j} *= c;" for j in js]
            col.append("}")
    else:
        lanes_per_row = hc // e
        row.append(f"{{ {vt} t = {_tree_sum([f'v{j}' for j in range(chunks)])};")
        row.append(f"  float s = {_hsum('t', w)};")
        row += [
            f"  s += simd_shuffle_xor(s, (ushort){m});"
            for m in _masks(1, lanes_per_row)
        ]
        row.append(f"  float inv = {rc(x='s + e')};")
        row += [f"  v{j} *= inv;" for j in range(chunks)]
        row.append("}")
        for j in range(chunks):
            col.append(f"{{ {vt} c = v{j};")
            col += [
                f"  c += simd_shuffle_xor(c, (ushort){m});"
                for m in _masks(lanes_per_row, lanes)
            ]
            col.append(f"  v{j} *= {rc(x='c + e')};")
            col.append("}")

    src += col
    src.append("for (int it = 1; it < ITERS; it++) {")
    src += ["  " + line for line in row + col]
    src.append("}")

    store: list[str] = []
    for j in range(chunks):
        off = f"base + {j * w}u"
        if w == 1:
            store.append(f"out[{off}] = v{j};")
        else:
            store.append(f"*(device packed_{vt}*)(out + {off}) = v{j};")
    if lanes == 1:
        src += store
    else:
        src.append("if (live) {")
        src += ["  " + line for line in store]
        src.append("}")
    return "\n".join("        " + line for line in src) + "\n"


def _scalar_source(vec_io: bool, recip: str = "fast") -> str:
    if vec_io:
        load = """
        for (int k = 0; k < HC * HC; k += 4) {
            float4 v = *(const device packed_float4*)(comb + n * HC * HC + k);
            m[k] = v.x; m[k + 1] = v.y; m[k + 2] = v.z; m[k + 3] = v.w;
        }"""
        store = """
        for (int k = 0; k < HC * HC; k += 4) {
            *(device packed_float4*)(out + n * HC * HC + k) =
                float4(m[k], m[k + 1], m[k + 2], m[k + 3]);
        }"""
    else:
        load = """
        for (int k = 0; k < HC * HC; k++) {
            m[k] = float(comb[n * HC * HC + k]);
        }"""
        store = """
        for (int k = 0; k < HC * HC; k++) {
            out[n * HC * HC + k] = m[k];
        }"""
    inv = _RECIP[recip].format(x="s + e")
    cols = f"""
            for (int c = 0; c < HC; c++) {{
                float s = 0.0f;
                for (int r = 0; r < HC; r++) {{ s += m[r * HC + c]; }}
                float inv = {inv};
                for (int r = 0; r < HC; r++) {{ m[r * HC + c] *= inv; }}
            }}"""
    rows = f"""
            for (int r = 0; r < HC; r++) {{
                float s = 0.0f;
                for (int c = 0; c < HC; c++) {{ s += m[r * HC + c]; }}
                float inv = {inv};
                for (int c = 0; c < HC; c++) {{ m[r * HC + c] *= inv; }}
            }}"""
    return f"""
        uint n = thread_position_in_grid.x;
        float m[HC * HC];{load}
        float e = float(eps[0]);
        {{{cols}
        }}
        for (int it = 1; it < ITERS; it++) {{{rows}{cols}
        }}{store}
    """


def _simd_width() -> int:
    if not mx.metal.is_available():
        return 0
    probe = mx.fast.metal_kernel(
        name=f"{_PREFIX}_simd_probe",
        input_names=["inp"],
        output_names=["out"],
        source="out[thread_position_in_grid.x] = inp[0] + float(threads_per_simdgroup);",
    )
    try:
        with mx.stream(mx.gpu):
            (o,) = probe(
                inputs=[mx.zeros((1,), dtype=mx.float32)],
                grid=(1, 1, 1),
                threadgroup=(1, 1, 1),
                output_shapes=[(1,)],
                output_dtypes=[mx.float32],
            )
            return int(o.item())
    except Exception:
        return 0


_METAL = mx.metal.is_available()
_SIMD_OK: bool | None = None
_HALF = (mx.float16, mx.bfloat16)
_KERNEL_CACHE: dict[tuple[int, int, bool], Callable] = {}
_E_BY_HC: dict[int, int] = {}


def _check_simd_ok() -> bool:
    global _SIMD_OK
    if _SIMD_OK is None:
        _SIMD_OK = _METAL and _simd_width() == _SIMD
    return _SIMD_OK


def _pick_e(hc: int) -> int:
    e = _E_BY_HC.get(hc)
    if e is None:
        hc2 = hc * hc
        e = 0
        if 4 <= hc <= _SIMD and (hc & (hc - 1)) == 0:
            candidate = _E.get(hc, 0)
            if (
                candidate > 0
                and (candidate & (candidate - 1)) == 0
                and candidate <= hc2
                and hc2 // candidate <= _SIMD
            ):
                if candidate == hc2 or _check_simd_ok():
                    e = candidate
        _E_BY_HC[hc] = e
    return e


def _kernel_for(hc: int, e: int, f32: bool) -> Callable:
    key = (hc, e, f32)
    kern = _KERNEL_CACHE.get(key)
    if kern is None:
        tag = "f32" if f32 else "gen"
        if e:
            name = f"{_PREFIX}_hc{hc}_e{e}_{tag}"
            source = _coop_source(hc, e, f32, "fast")
        else:
            name = f"{_PREFIX}_scalar_{tag}"
            source = _scalar_source(f32, "fast")
        kern = mx.fast.metal_kernel(
            name=name,
            input_names=["comb", "eps"],
            output_names=["out"],
            source=source,
        )
        _KERNEL_CACHE[key] = kern
    return kern


def _mx_fallback(comb: mx.array, iters: int, eps: mx.array) -> mx.array:
    comb = comb.astype(mx.float32)
    comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (mx.sum(comb, axis=-1, keepdims=True) + eps)
        comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
    return comb


def sinkhorn(comb: mx.array, *, iters: int, eps: mx.array) -> mx.array:
    """Normalize the columns, then the rows and columns iters - 1 more times."""
    if not _METAL or iters < 1 or comb.size == 0 or mx.default_device() != mx.gpu:
        return _mx_fallback(comb, iters, eps)
    if not isinstance(eps, mx.array) or eps.ndim == 0:
        eps = mx.array([eps], dtype=mx.float32)
    shape = comb.shape
    hc = shape[-1]
    hc2 = hc * hc
    dt = comb.dtype
    f32 = dt == mx.float32
    if not f32 and dt not in _HALF:
        comb = comb.astype(mx.float32)
        f32 = True
    n = comb.size // hc2
    e = _pick_e(hc)
    if e:
        lanes = hc2 // e
        if lanes == 1:
            grid, tgs = n, min(n, _TG)
        else:
            total = n * lanes
            tgs = min(_TG, (total + _SIMD - 1) // _SIMD * _SIMD)
            grid = (total + tgs - 1) // tgs * tgs
        (out,) = _kernel_for(hc, e, f32)(
            inputs=[comb, eps],
            template=[("ITERS", iters)],
            grid=(grid, 1, 1),
            threadgroup=(tgs, 1, 1),
            output_shapes=[shape],
            output_dtypes=[mx.float32],
        )
    else:
        (out,) = _kernel_for(0, 0, f32 and hc2 % 4 == 0 and hc >= 4)(
            inputs=[comb, eps],
            template=[("HC", hc), ("ITERS", iters)],
            grid=(n, 1, 1),
            threadgroup=(min(n, _TG), 1, 1),
            output_shapes=[shape],
            output_dtypes=[mx.float32],
        )
    return out
