# Copyright © 2026 Apple Inc.

import unittest

import mlx.core as mx

from mlx_lm.models.kimi_k3.kernels import attn_res_combine


class TestKimiK3Kernels(unittest.TestCase):
    def _make_inputs(self, K, N, D, dtype, w_dtype=mx.float32):
        mx.random.seed(11)
        raw = mx.random.normal((K, 1, N, D)).astype(dtype)
        inv_rms = mx.rsqrt(
            mx.mean(raw.astype(mx.float32) ** 2, axis=-1, keepdims=False) + 1e-6
        )
        partial = mx.random.normal((1, N, D)).astype(dtype)
        w_eff = mx.random.normal((D,)).astype(w_dtype)
        mx.eval(raw, inv_rms, partial, w_eff)
        return raw, inv_rms, partial, w_eff

    def test_attn_res_combine_matches_reference(self):
        cases = [
            (8, 1, 256, mx.bfloat16, 2e-2),
            (16, 32, 1024, mx.bfloat16, 2e-2),
            (16, 24, 512, mx.float16, 5e-3),
            (4, 17, 259, mx.float32, 1e-5),
            (40, 8, 1024, mx.bfloat16, 2e-2),
        ]
        for K, N, D, dt, atol in cases:
            for w_dt in (mx.float32, dt):
                with self.subTest(K=K, N=N, D=D, dt=dt, w_dt=w_dt):
                    raw, inv_rms, partial, w_eff = self._make_inputs(
                        K, N, D, dt, w_dtype=w_dt
                    )
                    out = attn_res_combine(
                        raw, inv_rms, partial, w_eff, eps=1e-6, use_kernel=True
                    )
                    ref = attn_res_combine(
                        raw, inv_rms, partial, w_eff, eps=1e-6, use_kernel=False
                    )
                    mx.eval(out, ref)
                    self.assertEqual(out.dtype, dt)
                    self.assertTrue(mx.allclose(out, ref, atol=atol, rtol=atol))

    def test_attn_res_combine_strided_and_mixed_dtypes(self):
        raw_t = mx.random.normal((1, 12, 8, 256)).astype(mx.bfloat16)
        raw = mx.transpose(raw_t, (2, 0, 1, 3))
        inv_rms = mx.rsqrt(
            mx.mean(raw.astype(mx.float32) ** 2, axis=-1, keepdims=False) + 1e-6
        )
        partial = mx.random.normal((1, 12, 256)).astype(mx.bfloat16)
        w_eff = mx.random.normal((256,)).astype(mx.float32)
        out = attn_res_combine(raw, inv_rms, partial, w_eff, eps=1e-6, use_kernel=True)
        ref = attn_res_combine(raw, inv_rms, partial, w_eff, eps=1e-6, use_kernel=False)
        mx.eval(out, ref)
        self.assertTrue(mx.allclose(out, ref, atol=2e-2, rtol=2e-2))

        out_mix = attn_res_combine(
            raw.astype(mx.float16), inv_rms, partial, w_eff, eps=1e-6, use_kernel=True
        )
        ref_mix = attn_res_combine(
            raw.astype(mx.float16), inv_rms, partial, w_eff, eps=1e-6, use_kernel=False
        )
        mx.eval(out_mix, ref_mix)
        self.assertTrue(mx.allclose(out_mix, ref_mix, atol=2e-2, rtol=2e-2))


if __name__ == "__main__":
    unittest.main()
