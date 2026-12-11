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


class MediaRecoveryTests(unittest.TestCase):
    def test_evaluate_excludes_only_unverified_questions(self):
        from contextlib import ExitStack
        from unittest.mock import patch
        import tempfile
        import deltas_stream as runner

        with tempfile.NamedTemporaryFile() as f, ExitStack() as stack:
            rows = [
                dict(id=str(t), at=t, video=f.name, prompt="?", answer="A", task="QA") for t in (1, 3, 9)
            ]
            ids = torch.tensor([[1, 2]])
            part = (torch.zeros(1, 2, 8), positions(ids, 0))
            decoder = stack.enter_context(
                patch.object(
                    runner,
                    "video_blocks",
                    side_effect=[(part, [part] * 5, part), (part, [part] * 3, part)],
                )
            )
            stack.enter_context(patch.object(runner, "clean_prefix", side_effect=lambda v, t: t <= 3))
            stream = stack.enter_context(patch.object(runner, "Stream"))
            stream.return_value.answer.return_value = torch.tensor([1.0, 0.0, 0.0, 0.0])
            stream.return_value.fork.return_value = stream.return_value
            stream.return_value.evictions = 0
            stack.enter_context(patch.object(runner, "letter_ids", return_value=[0, 1, 2, 3]))
            for fn in ("reset_peak_memory_stats", "synchronize", "max_memory_allocated"):
                stack.enter_context(patch.object(torch.cuda, fn, return_value=0))
            model = SimpleNamespace(device="cpu", get_input_embeddings=lambda: lambda ids: part[0])
            tok = SimpleNamespace(encode=lambda *a, **kw: ids)
            result = runner.evaluate(model, tok, None, rows, SimpleNamespace(model="tiny", budget=10))
            self.assertEqual([c.kwargs["cutoff"] for c in decoder.call_args_list], [9, 3])
            self.assertEqual([r["at"] for r in result["excluded"]], [9])
            self.assertEqual([r["at"] for r in result["records"]], [1, 3])
            self.assertTrue(all(set(r["modes"]) == set(runner.POLICIES) for r in result["records"]))


if __name__ == "__main__":
    unittest.main()
