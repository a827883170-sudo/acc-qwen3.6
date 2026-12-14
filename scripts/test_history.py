"""CPU regressions for the evidence experiments, using the actual tiny hybrid decoder."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from history_experiment import Vision, evidence_blocks
from history_memory import Experiment, eligible, join, target_ids
from history_report import report

from repro.run import positions, tiny


class Tokens:
    def encode(self, text, **kw):
        ids = ["ABCD".index(text) + 1] if text in list("ABCD") else [5, 6, 7]
        return torch.tensor([ids]) if kw.get("return_tensors") else ids


class HistoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        net = tiny()
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=net.model),
            device=net.device,
            lm_head=net.lm_head,
            get_input_embeddings=net.get_input_embeddings,
        )
        self.args = SimpleNamespace(short=18, budgets=[6, 18, 30], topk=1, seed=7)
        self.frames = []
        for t in range(41):
            ids = torch.randint(0, 64, (1, 2))
            self.frames.append((net.model.embed_tokens(ids).detach(), positions(ids, t * 2)))
        self.exp = Experiment(model, Tokens(), self.frames.pop(0), 2, self.args)
        self.items = [
            {
                "id": str(t),
                "prompt": "Which?\nA. x",
                "task": "Task",
                "clue": "Prior",
                "video": "v",
                "at": t,
                "answer": "A",
            }
            for t in (1, 2, 11, 19, 20, 39, 40)
        ]

    @torch.inference_mode()
    def test_no_future_no_cross_query_and_aligned_windows(self):
        ex = self.exp
        rows = ex.natural(self.frames, self.items, {"19": 4, "40": 0})
        self.assertEqual([r["at"] for r in rows], [r["at"] for r in self.items])
        for r in rows:
            t = r["at"]
            a = r["retrieval"]
            self.assertEqual(len(a["selected"]), len(a["random"]))
            for j in a["selected"] + a["random"]:
                self.assertGreaterEqual(2 * j, t - 14)
                self.assertLessEqual(2 * j + 2, t - 8)
            if t <= 8:
                self.assertEqual(r["modes"]["event"], r["modes"]["recent_18"])
                self.assertEqual(r["modes"]["restore"], r["modes"]["recent_18"])
            else:
                self.assertIn("without_event", r["modes"])
                self.assertEqual(a["restored_tokens"], 4)
        self.assertIn("oracle", rows[3]["modes"])
        self.assertNotIn("oracle", rows[-1]["modes"])
        odd = ex.natural(self.frames[:19], [self.items[3]], {"19": 4})[0]
        self.assertEqual(odd, rows[3])
        altered = self.frames.copy()
        altered[:30] = [self.frames[-1]] * 30
        self.assertEqual(ex.reset(altered[-8:], "Q"), ex.reset(self.frames[-8:], "Q"))

    @torch.inference_mode()
    def test_intervention_isolated_and_archive_bounded(self):
        batch = self.exp.start()
        history = batch.histories[0]
        for t in range(0, 40, 2):
            batch.append([join(self.frames[t : t + 2])])
            self.assertLessEqual(len(history.location), 16)
        self.assertGreater(history.first_page, 0)
        candidates = eligible(history, 4, history.clock - 28)
        self.assertEqual(candidates, [13, 14, 15])
        target = target_ids(history, [13], 2)
        self.assertEqual(target, [0, 1, *range(54, 58), *range(70, 82)])
        before = history.location.copy()
        branch = batch.subset([0], fork_history=True)
        branch.append([self.frames[-1]])
        self.assertEqual(history.location, before)
        # Two identical KV inputs to the counterfactual path must yield identical logits.
        page, off = history.location[54]
        tile = history.pages[page][off : off + 4]
        ident = [(tile[:, 0, 0].transpose(0, 1)[None], tile[:, 0, 1].transpose(0, 1)[None])]
        modes = {}
        self.exp.intervention(batch, self.items[-1], self.exp.probe("Q", 82), modes, 13, ident)
        self.assertEqual(modes["oracle"], modes["flip"])
        self.assertEqual(history.location, before)

    @torch.inference_mode()
    def test_control_and_report(self):
        cards = {
            (shape, i): self.frames[i][0] for shape in ("circle", "triangle") for i in range(4)
        }
        control = self.exp.control(self.frames, cards, "v", 1)
        a = control["retrieval"]
        self.assertIn(a["target"], a["oracle"])
        self.assertNotEqual(control["answer"], control["foil"])
        self.assertEqual(len(a["selected"]), len(a["oracle"]))
        self.assertLessEqual(2 * a["target"] + 2, control["at"] - 8)
        self.assertIn("flip", control["modes"])
        rows = self.exp.natural(self.frames[:2], self.items[:2], {})
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            (path / "manifest.json").write_text(
                json.dumps(
                    {
                        "videos": 1,
                        "questions": 2,
                        "vision": {},
                        "limits": self.exp.limits,
                        "short": 18,
                        "topk": 1,
                    }
                )
            )
            (path / "0000.json").write_text(
                json.dumps(
                    {
                        "records": rows,
                        "control": control,
                        "excluded": [],
                        "seconds": 1,
                        "peak_GiB": 0,
                    }
                )
            )
            with patch("builtins.print"):
                report(path, require_complete=True)
            self.assertIn("=== END ===", (path / "report.txt").read_text())
            manual = path / "frames.csv"
            manual.write_text("question_id,frame\n19,10\n")
            self.assertEqual(evidence_blocks(manual, [self.items]), {"19": 4})
            manual.write_text("question_id,frame\n19,20\n")
            with self.assertRaises(ValueError):
                evidence_blocks(manual, [self.items])

    def test_bad_media_uses_only_verified_prefix(self):
        v = Vision.__new__(Vision)
        v.stride = 3
        v.size = (1, 1)
        v.pos = 0
        v.start = v.span = 1
        v.encode = lambda images: [None] * len(images)
        with (
            patch.object(v, "decode", side_effect=[None, bytes(6)]),
            patch("history_experiment.clean_prefix", side_effect=lambda _, t: t <= 2),
        ):
            frames, kept, excluded = v.video(self.items)
        self.assertEqual(len(frames), 2)
        self.assertEqual(kept, self.items[:2])
        self.assertEqual(len(excluded), len(self.items) - 2)


if __name__ == "__main__":
    unittest.main()
