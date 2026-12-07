import unittest

import torch

from .run import q, tiny
from .affine import Tree, apply, summarize


class AffineTests(unittest.TestCase):
    def test_eviction_from_nonzero_anchor(self):
        torch.manual_seed(1)
        anchor = torch.randn(1, 2, 5, 3)
        tree = Tree(3)
        history = []
        for step in range(9):
            k = torch.randn(1, 4, 2, 5)
            v = torch.randn(1, 4, 2, 3)
            g = -torch.rand(1, 4, 2)
            beta = torch.rand_like(g)
            history.append((k, v, g, beta))
            tree.put(step % 3, summarize(k, v, g, beta))
            oldest = max(0, step - 2) % 3
            rebuilt = anchor
            for node in tree.covering(oldest, min(step + 1, 3)) + tree.covering(0, oldest):
                rebuilt = apply(rebuilt, node)
            state = anchor
            for k, v, g, beta in history[-3:]:
                _, state = q.torch_recurrent_gated_delta_rule(
                    k, k, v, g, beta, state, True, use_qk_l2norm_in_kernel=True)
            torch.testing.assert_close(rebuilt, state, atol=2e-6, rtol=1e-5)

    def test_bf16_diagonal_residual(self):
        key = torch.zeros(1, 1, 1, 2)
        d, b = summarize(key, key, torch.full((1, 1, 1), -0.0001),
                         torch.ones(1, 1, 1), dtype=torch.bfloat16)
        self.assertEqual(d.dtype, torch.bfloat16)
        self.assertEqual(b.dtype, torch.bfloat16)
        self.assertLess(d[0, 0, 0, 0].item(), -0.00009)

    def test_variable_block_tail_moves(self):
        from types import SimpleNamespace
        from .attention import fill_tail

        owners = [-1, 0, 0, 0, 1, 2, 2, 3]
        ids = torch.arange(len(owners))
        layer = SimpleNamespace(keys=ids.view(1, 1, -1, 1).clone(),
                                values=(ids + 10).view(1, 1, -1, 1))
        cache = SimpleNamespace(layers=[layer])
        original = owners.copy()
        for expired in range(4):
            fill_tail(cache, owners, expired)
            kept = layer.keys.flatten().tolist()
            self.assertEqual(sorted(kept), [i for i,b in enumerate(original) if b == -1 or b > expired])
            self.assertEqual([original[i] for i in kept], owners)
            self.assertEqual(layer.values.flatten().tolist(), [i+10 for i in kept])

    def test_tiny_with_cuda_extensions_present(self):
        from unittest.mock import patch

        def cuda_only(*args, **kwargs):
            self.fail("CPU diagnostic selected a CUDA extension")

        with patch.multiple(q, causal_conv1d_fn=cuda_only, causal_conv1d_update=cuda_only,
                            chunk_gated_delta_rule=cuda_only, fused_recurrent_gated_delta_rule=cuda_only,
                            FusedRMSNormGated=cuda_only), torch.inference_mode():
            model = tiny()
            first = model(torch.tensor([[1, 2, 3]]), use_cache=True)
            next_token = model(torch.tensor([[4]]), past_key_values=first.past_key_values)
            self.assertTrue(torch.isfinite(next_token.logits).all())
            self.assertIs(q.causal_conv1d_fn, cuda_only)
