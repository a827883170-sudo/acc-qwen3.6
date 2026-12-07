from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from .affine import apply, summarize as block_summary
from .benchmark import MODES, evaluate, read_questions, summarize
from .run import positions, q, tiny


class BenchmarkTests(unittest.TestCase):
    def test_multiple_chunks(self):
        torch.manual_seed(12)
        for length in (1, 32, 66):
            key = torch.randn(1, length, 3, 8)
            value = torch.randn(1, length, 3, 5)
            g = -torch.rand(1, length, 3)
            beta = torch.rand_like(g)
            state = torch.randn(1, 3, 8, 5)
            _, expected = q.torch_recurrent_gated_delta_rule(
                key, key, value, g, beta, state, True, use_qk_l2norm_in_kernel=True)
            actual = apply(state, block_summary(key, value, g, beta))
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)

    def test_annotation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "annotations.csv"
            path.write_text("question_id,question,time_stamp,answer,options\n"
                            '''Real-Time Visual Understanding_sample_17_2,Where?,01:03,C,"['A. park','B. sky','C. room','D. sea']"\n''')
            qid, video, seconds, prompt, gold = next(read_questions(path, Path(folder)))
            self.assertEqual(seconds, 63)
            self.assertEqual(video.parent.name, "sample_17")
            self.assertIn("C. room", prompt)
            self.assertEqual(gold, "C")

    @torch.inference_mode()
    def test_paired_scoring(self):
        model = tiny()
        wrapper = SimpleNamespace(model=SimpleNamespace(language_model=model.model), lm_head=model.lm_head,
                                  device=model.device, config=SimpleNamespace(text_config=model.config))
        def part(offset):
            ids = torch.tensor([[1, 2]])
            return model.model.embed_tokens(ids), positions(ids, offset)
        rows = evaluate(wrapper, part(0), [part(i) for i in (2,4,6,8)], part(10), 3, [1,2,3,4])
        report = summarize([dict(modes=rows, answer=rows["recompute"]["prediction"])])
        self.assertEqual(set(report), set(MODES))
        self.assertEqual(report["recompute"]["accuracy"], 1)
        self.assertEqual(rows["recompute"]["kl"], 0)
        for result in rows.values():
            self.assertGreater(result["query_seconds"], 0)
