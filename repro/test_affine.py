import unittest

import torch

from .run import q
from .affine import Tree, compose, summarize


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
            a, b = compose(tree.query(oldest, 3), tree.query(0, oldest))
            state = anchor
            for k, v, g, beta in history[-3:]:
                _, state = q.torch_recurrent_gated_delta_rule(
                    k, k, v, g, beta, state, True, use_qk_l2norm_in_kernel=True)
            torch.testing.assert_close(a @ anchor + b, state, atol=2e-6, rtol=1e-5)
