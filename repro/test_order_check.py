import unittest

import torch

from .benchmark import sample_videos
from .order_check import dense_fp32, tail_order


class OrderTests(unittest.TestCase):
    def test_repeated_tail_fill(self):
        slots = tail_order(list(range(9)), {2, 3, 4})
        self.assertEqual(slots, [0, 1, 6, 7, 8, 5])
        self.assertEqual(tail_order(slots + [9, 10], {5, 6}), [0, 1, 9, 7, 8, 10])

    def test_masked_reference(self):
        torch.manual_seed(18)
        query, key, value = (torch.randn(1,h,n,8) for h,n in [(4,3),(2,7),(2,7)])
        order = [0,3,1,2,4,5,6]
        visible = torch.ones(3,7,dtype=torch.bool).tril(4)
        result = dense_fp32(query, key, value, visible, .25)
        torch.testing.assert_close(result, dense_fp32(query, key[:,:,order], value[:,:,order], visible, .25))
        value[:,:,-1] += 100
        torch.testing.assert_close(result[:,:2], dense_fp32(query,key,value,visible,.25)[:,:2])

    def test_sampling_distinct_videos(self):
        questions = [(i, i//3) for i in range(30)]
        selected = sample_videos(questions, 7, 3)
        self.assertEqual(len({q[1] for q in selected}), 7)
        self.assertEqual(sample_videos(questions, 7, 3), selected)
