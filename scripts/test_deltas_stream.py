import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deltas_stream import POLICIES, Stream, selection
from deltas_capacity import upper_bound
from repro.run import positions, tiny


class RetentionTests(unittest.TestCase):
    def test_selection(self):
        times = list(range(13))
        scores = [(i, 0.0) for i in times]
        self.assertEqual(list(selection(times, scores, 7, 1, 2, 2, "deltas")), [0, 4, 5, 9, 10, 11, 12])
        self.assertEqual(list(selection(times, scores, 7, 1, 2, 2, "recent")), [0, 7, 8, 9, 10, 11, 12])
        self.assertEqual(upper_bound(lambda n: n <= 9, 32), 9)
        self.assertEqual(upper_bound(lambda n: False, 1), 0)

    @torch.inference_mode()
    def test_full_budget_and_forks(self):
        torch.manual_seed(7)
        net = tiny()
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=net.model), device=net.device, lm_head=net.lm_head
        )

        def part(i):
            ids = torch.tensor([[i + 1, i + 2]])
            return net.model.embed_tokens(ids), positions(ids, 2 * i)

        args = SimpleNamespace(budget=10, sink=2, recent=2, buckets=2)
        streams = [Stream(model, part(0), args, p) for p in POLICIES]
        for i in range(1, 10):
            for s in streams:
                s.append(part(i))
                self.assertEqual(len(s.times), min(2 * (i + 1), 10))
                for layer in s.cache.layers:
                    if hasattr(layer, "keys"):
                        self.assertEqual(layer.keys.shape[-2], len(s.times))
                        self.assertEqual(layer.values.shape[-2], len(s.times))
            if i <= 4:
                for s in streams[1:]:
                    torch.testing.assert_close(s.answer(part(13)), streams[0].answer(part(13)))
        for s in streams:
            initial = s.answer(part(14))
            fork = s.fork()
            fork.append(part(10))
            torch.testing.assert_close(s.answer(part(14)), initial)


if __name__ == "__main__":
    unittest.main()
