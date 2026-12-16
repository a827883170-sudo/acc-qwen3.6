"""CPU-only checks for the LVBench exchange policy and paired evaluation."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from deltas_events import Event, History
from lvbench_eval import LVExperiment, reset_indices
from lvbench_report import report, validate
from lvbench_swap import plan
from ovos_study import Study
from test_history import Tokens
from test_ovos import item

from repro.run import positions, tiny


class SwapTests(unittest.TestCase):
    def history(self, hot):
        h = History(1)
        h.hot = [0, *hot, 13, 14]
        h.priority = [(i, 0) for i in h.hot]
        h.events = [Event(i, i + 2, 1, None) for i in range(1, 15, 2)]
        h.location = {i: None for i in range(15) if i not in h.hot}
        return h

    def test_reject_ties_and_charges(self):
        h = self.history(range(7, 13))
        for score, margin in [(0.5, 0), (0.49, 0), (0.51, 0.02)]:
            proposals, _, k = plan(
                h, [0, 1, 2], [score] * 3 + [0.5] * 4, 1, 2, 2, margin
            )
            self.assertEqual(k, 0)
            self.assertEqual(proposals[k], h.hot)
            self.assertEqual(proposals[3], [0, 1, 2, 3, 4, 5, 6, 13, 14])

    def test_prefer_two_and_preserve_tail(self):
        h = self.history(range(7, 13))
        ids, trace, k = plan(
            h, [0, 1, 2], [0.9, 0.8, 0.7, 0.95, 0.2, 0.1, -0.5], 1, 2, 2, 0.01
        )
        self.assertEqual(k, 2)
        self.assertEqual(ids[k], [0, 1, 2, 3, 4, 7, 8, 13, 14])
        self.assertEqual(trace[1]["outgoing"], [(4, 2), (5, 2)])
        self.assertEqual(h.hot, [0, 7, 8, 9, 10, 11, 12, 13, 14])

    def test_partial_block_only_pays_for_missing_row(self):
        h = self.history([1, 7, 8, 9, 10, 12])
        ids, trace, k = plan(
            h, [0, 1, 2], [0.95, 0.4, 0.2, 0.75, 0.6, 0.1, -1], 1, 2, 2, 0.05
        )
        self.assertEqual(k, 1)
        self.assertEqual(ids[k], [0, 1, 2, 7, 8, 9, 10, 13, 14])
        self.assertAlmostEqual(trace[0]["net"], 0.8)
        self.assertEqual(trace[0]["rows"], 1)
        del h.location[2]
        with self.assertRaises(ValueError):
            plan(h, [0, 1, 2], [0.5] * 7, 1, 2, 2, 0)

    def test_fresh_controls(self):
        original = item(121, 4)
        other = {**original, "evidence": [3, 28]}
        ctrl = reset_indices(original, 11, 3, 7)
        self.assertEqual(ctrl["reset_recent"], list(range(110, 121)))
        self.assertIn(0, ctrl["reset_oracle"])
        self.assertEqual(
            ctrl["reset_random"], reset_indices(other, 11, 3, 7)["reset_random"]
        )
        for frames in ctrl.values():
            self.assertEqual(len(frames), 11)
            self.assertEqual(frames, sorted(set(frames)))
            self.assertEqual(frames[-5:], list(range(116, 121)))


class ReplayTests(unittest.TestCase):
    @torch.inference_mode()
    def test_equivalence_and_abstention(self):
        torch.manual_seed(123)
        net = tiny()
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=net.model),
            device=net.device,
            lm_head=net.lm_head,
            get_input_embeddings=net.get_input_embeddings,
        )
        frames = []
        for t in range(122):
            ids = torch.randint(0, 64, (1, 2))
            frames.append((net.model.embed_tokens(ids), positions(ids, 2 * t)))
        prefix = frames.pop(0)
        args = SimpleNamespace(
            short=24, budgets=[24], topk=3, seed=7, protected=5, margin=3.0
        )
        exp = LVExperiment(model, Tokens(), prefix, 2, args)
        reference = Study(model, Tokens(), prefix, 2, args)
        question = item(121, 4)
        alt = {
            **question,
            "question_id": "other",
            "evidence": [4, 8],
            "answer": "B",
            "gap": 113,
        }
        # Verify that the rejected branch never even tries to materialize rows.
        calls = []
        original = History.materialize

        def observe(self, cache, target):
            calls.append(target)
            return original(self, cache, target)

        with patch.object(History, "materialize", observe):
            data = exp.replay(frames, [question, alt])
        self.assertEqual(len(calls), 8)  # event, forced, random and oracle only
        first, second = data["records"]
        m = first["modes"]
        self.assertEqual(first["decision"]["k"], 0)
        self.assertEqual(first["decision"]["changed_victims_selected"], 0)
        self.assertEqual(m["bidir"]["bytes"], 0)
        self.assertEqual(m["bidir"]["logits"], m["deltas"]["logits"])
        self.assertEqual(first["decision"]["top"], second["decision"]["top"])
        for name in (
            "event",
            "forced",
            "matched",
            "bidir",
            "deltas",
            "text",
            "reset_recent",
        ):
            self.assertEqual(m[name]["logits"], second["modes"][name]["logits"])
        ref_rows = [dict(**question, modes={}, candidates={})]
        reference.trajectory(frames, ref_rows, "deltas", 11, (3,))
        for name, baseline in (
            ("event", "deltas_event"),
            ("random", "deltas_random"),
            ("oracle", "deltas_oracle"),
            ("deltas", "deltas"),
        ):
            for field in ("blocks", "logits", "bytes", "added", "lost", "restored"):
                self.assertEqual(m[name][field], ref_rows[0]["modes"][baseline][field])
        self.assertTrue(data["archive_bytes"] > 0)
        exp.margin = 0
        accepted = exp.replay(frames[:-1], [item(120, 4)])["records"][0]
        self.assertGreater(accepted["decision"]["k"], 0)
        self.assertGreater(accepted["modes"]["bidir"]["bytes"], 0)
        for field in ("bytes", "restored", "blocks"):
            self.assertEqual(
                accepted["modes"]["bidir"][field], accepted["modes"]["matched"][field]
            )

        group = {"video": "clip", "ids": ["121", "other"], "at": 121}
        config = {
            "study": "lvbench-846-v1",
            "groups": [group],
            "window": 11,
            "seed": 7,
            "margin": 3.0,
            "tokens": 2,
            "fingerprint": "test",
        }
        data.update(fingerprint="test", seconds=2, peak_bytes=0)
        validate(data, config, group)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "videos").mkdir()
            (out / "videos/clip.json").write_text(json.dumps(data))
            extra = {"video": "pending", "ids": ["pending"], "at": 125}
            (out / "manifest.json").write_text(
                json.dumps(dict(config, groups=[group, extra]))
            )
            with patch("builtins.print"):
                self.assertFalse(report(out)["complete"])
                self.assertFalse((out / "report.txt").exists())
                (out / "manifest.json").write_text(json.dumps(config))
                payload = report(out)
            self.assertEqual(payload["groups"]["all"]["k_counts"], {0: 2})
            self.assertIn("event → bidir", (out / "report.txt").read_text())
            m["bidir"]["bytes"] = 10
            with self.assertRaises(ValueError):
                validate(data, config, group)
