# Copyright © 2026 Apple Inc.

import unittest

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.recurrent import compute_g, normalize_qk
from mlx_lm.models import qwen3_5
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen3_5.config import TextModelArgs
from mlx_lm.models.qwen3_5.kernels import (
    fused_conv1d_silu_qknorm_split,
    fused_rmsnorm_silu_gate_split,
)
from mlx_lm.models.qwen3_5.layers import GatedDeltaNet


class TestQwen35FusedGDN(unittest.TestCase):
    def test_fused_kernels_bit_exact_against_stock(self):
        if mx.default_device() != mx.gpu:
            raise unittest.SkipTest("Qwen3.5 fused Metal kernels are GPU only")

        args = TextModelArgs(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            linear_conv_kernel_dim=4,
            vocab_size=256,
        )
        mx.random.seed(19)
        for dt in (mx.bfloat16, mx.float16, mx.float32):
            layer = GatedDeltaNet(args)
            layer.apply(lambda p: p.astype(dt))
            layer.A_log = layer.A_log.astype(mx.float32)
            layer.dt_bias = layer.dt_bias.astype(dt)
            x = mx.random.normal((2, 11, args.hidden_size)).astype(dt)
            mask = mx.arange(11)[None] < mx.array([[11], [8]])

            qkv = layer.in_proj_qkv(x)
            z = layer.in_proj_z(x).reshape(2, 11, 4, 64)
            b = layer.in_proj_b(x)
            a = layer.in_proj_a(x)

            q, k, v, g, beta, cs = fused_conv1d_silu_qknorm_split(
                qkv,
                b,
                a,
                None,
                layer.conv1d.weight,
                layer.A_log,
                layer.dt_bias,
                num_k_heads=2,
                num_v_heads=4,
                head_k_dim=64,
                head_v_dim=64,
                mask=mask,
                eps=1e-6,
            )

            qkv_m = mx.where(mask[..., None], qkv, 0)
            conv_in = mx.concatenate(
                [mx.zeros((2, 3, layer.conv_dim), dtype=dt), qkv_m], axis=1
            )
            cs_ref = mx.contiguous(conv_in[:, -3:, :])
            conv_out = nn.silu(layer.conv1d(conv_in))
            q_r, k_r, v_r = [
                t.reshape(2, 11, h, 64)
                for t, h in zip(
                    mx.split(conv_out, [128, 256], -1),
                    (2, 2, 4),
                )
            ]
            q_r, k_r = normalize_qk(q_r, k_r, inv_scale=64**-0.5, eps=1e-6)
            g_r = compute_g(layer.A_log, a, layer.dt_bias)
            beta_r = mx.sigmoid(b)

            y_sample = mx.random.normal((2, 11, 4, 64)).astype(dt)
            out_f = fused_rmsnorm_silu_gate_split(
                y_sample, z, layer.norm.weight, eps=layer.norm.eps
            )
            out_r = layer.norm(y_sample, z).reshape(2, 11, -1)

            mx.eval(
                q, k, v, g, beta, cs, out_f, q_r, k_r, v_r, g_r, beta_r, cs_ref, out_r
            )
            if dt in (mx.bfloat16, mx.float16):
                self.assertTrue(mx.array_equal(q, q_r))
                self.assertTrue(mx.array_equal(k, k_r))
                self.assertTrue(mx.array_equal(v, v_r))
                self.assertTrue(mx.array_equal(g, g_r))
                self.assertTrue(mx.array_equal(beta, beta_r))
                self.assertTrue(mx.array_equal(cs, cs_ref))
                self.assertTrue(mx.array_equal(out_f, out_r))
            else:
                self.assertTrue(mx.allclose(q, q_r, atol=1e-7, rtol=1e-6))
                self.assertTrue(mx.allclose(k, k_r, atol=1e-7, rtol=1e-6))
                self.assertTrue(mx.allclose(v, v_r, atol=1e-7, rtol=1e-6))
                self.assertTrue(mx.allclose(g, g_r, atol=1e-7, rtol=1e-6))
                self.assertTrue(mx.allclose(beta, beta_r, atol=1e-7, rtol=1e-6))
                self.assertTrue(mx.array_equal(cs, cs_ref))
                self.assertTrue(mx.allclose(out_f, out_r, atol=1e-6, rtol=1e-6))

    def test_extreme_a_log_has_no_nan(self):
        if mx.default_device() != mx.gpu:
            raise unittest.SkipTest("Qwen3.5 fused Metal kernels are GPU only")

        qkv = mx.zeros((1, 2, 256), dtype=mx.float32)
        b = mx.zeros((1, 2, 2), dtype=mx.float32)
        a = mx.full((1, 2, 2), -1000.0, dtype=mx.float32)
        w = mx.ones((256, 4, 1), dtype=mx.float32)
        a_log = mx.full((2,), 100.0, dtype=mx.float32)
        dt_bias = mx.zeros((2,), dtype=mx.float32)
        _, _, _, g, _, _ = fused_conv1d_silu_qknorm_split(
            qkv,
            b,
            a,
            None,
            w,
            a_log,
            dt_bias,
            num_k_heads=1,
            num_v_heads=2,
            head_k_dim=64,
            head_v_dim=64,
            eps=1e-6,
        )
        mx.eval(g)
        self.assertFalse(mx.any(mx.isnan(g)).item())

    def test_cached_matches_forward(self):
        args = qwen3_5.ModelArgs.from_dict(
            {
                "model_type": "qwen3_5",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 4,
                "vocab_size": 128,
                "full_attention_interval": 4,
            }
        )
        mx.random.seed(5)
        model = qwen3_5.Model(args)
        tokens = mx.random.randint(0, 128, (1, 12))
        full = model(tokens)
        cache = model.make_cache()
        self.assertIsInstance(cache[0], ArraysCache)
        parts = [
            model(tokens[:, 0:7], cache=cache),
            model(tokens[:, 7:11], cache=cache),
            model(tokens[:, 11:12], cache=cache),
        ]
        mx.eval(full, *parts)
        self.assertTrue(
            mx.allclose(mx.concatenate(parts, axis=1), full, atol=1e-4, rtol=1e-4)
        )


if __name__ == "__main__":
    unittest.main()
