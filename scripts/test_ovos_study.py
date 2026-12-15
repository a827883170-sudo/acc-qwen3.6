"""CPU checks for the paired DeltaS study, including an actual hybrid decoder."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from deltas_events import Event, History
from ovos_study import Study, audit, candidates, oracle_blocks, oracle_frames, target
from ovos_study_report import (
    MODES,
    SWEEP,
    WINDOWS,
    event_name,
    report,
    validate,
    window_effect,
)
from test_history import Tokens
from test_ovos import item

from repro.run import positions, tiny


class StudyTests(unittest.TestCase):
    def test_paired_window_effect(self):
        def row(i, baseline, event):
            return {
                "question_id": i,
                "video": i // 2,
                "answer": "A",
                "modes": {
                    "deltas": {"prediction": baseline},
                    "deltas_event": {"prediction": event},
                },
            }

        small = [row(0, "A", "B"), row(1, "B", "B"), row(2, "A", "A")]
        large = [row(2, "B", "A"), row(1, "A", "B"), row(0, "B", "A")]
        effect = window_effect(small, large, 7)
        self.assertEqual(effect["videos"], 2)
        self.assertAlmostEqual(effect["delta_points"], 200 / 3)
        self.assertEqual(effect["video_ci95"], [50.0, 100.0])
        with self.assertRaises(ValueError):
            window_effect(small, large[:-1], 7)

    def test_partial_eviction_and_protection(self):
        h = History(2)
        h.clock = 18
        h.hot = [0, 1, 2, 5, 6, 7, 8, 9, 12, 13, 16, 17]
        h.priority = [(i, 0) for i in h.hot]
        h.events = [Event(i, i + 4, 1, torch.tensor([1.0])) for i in range(2, 18, 4)]
        h.location = {i: (0, i) for i in range(h.clock) if i not in h.hot}
        self.assertEqual(candidates(h, 2, 4, "deltas"), [0, 2, 3])
        self.assertEqual(candidates(h, 2, 4, "recent"), [])
        self.assertEqual(oracle_blocks(h, [2, 3, 0], (2, 6), 2), [0, 2])
        ids = target(h, [0], 2, 2)
        self.assertEqual(ids, [0, 1, 2, 3, 4, 5, 8, 9, 12, 13, 16, 17])
        change = audit(h.hot, ids, (2, 8))
        self.assertEqual((change["added"], change["lost"]), (2, 2))
        self.assertEqual(target(h, [], 2, 2), h.hot)
        with self.assertRaises(ValueError):
            target(h, [0, 0], 2, 2)

    def test_oracle_reset_whole_blocks_and_tail(self):
        self.assertEqual(oracle_frames(111, 11, (2, 4), 2, 2), [0, 1, *range(102, 111)])
        indices = oracle_frames(210, 90, (12, 100), 2, 2)
        self.assertEqual(len(indices), 90)
        self.assertEqual(indices, sorted(set(indices)))
        self.assertEqual(indices[-84:], list(range(126, 210)))
        with self.assertRaises(ValueError):
            oracle_frames(100, 90, (10, 48), 2, 2)

    @torch.inference_mode()
    def test_real_replay_sweep_query_isolation_and_report(self):
        torch.manual_seed(123)
        net = tiny()
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=net.model),
            device=net.device,
            lm_head=net.lm_head,
            get_input_embeddings=net.get_input_embeddings,
        )
        parts = []
        for t in range(125):
            ids = torch.randint(0, 64, (1, 2))
            parts.append((net.model.embed_tokens(ids), positions(ids, 2 * t)))
        params = SimpleNamespace(short=24, budgets=[24, 90, 182], topk=3, seed=7)
        exp = Study(model, Tokens(), parts.pop(0), 2, params)
        self.assertEqual(set(exp.limits.values()), set(WINDOWS.values()))
        exp.limits = WINDOWS  # same frame capacities with two tiny tokens per frame
        qs = [item(121), item(124, 4)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            ids = [r["question_id"] for r in qs]
            conf = {"ids": [ids], "seed": 7, "study": "ovos-deltas-v1"}
            (out / "manifest.json").write_text(json.dumps(conf))
            for budget, window in WINDOWS.items():
                rows, archive = exp.run_window(parts, qs, budget)
                data = {
                    "records": rows,
                    "archive": archive,
                    "peak_GiB": 0,
                    "seconds": 0,
                }
                validate(data, ids, budget)
                self.assertEqual(set(archive), {"recent", "deltas"})
                self.assertEqual(archive["recent"], archive["deltas"])
                for row in rows:
                    m = row["modes"]
                    self.assertTrue(set(MODES).issubset(m))
                    self.assertEqual(m["recent"]["before"], 0)
                    self.assertEqual(m["recent_event"]["restored"], 12)
                    self.assertEqual(len(m["oracle_reset"]["frames"]), window)
                    self.assertEqual(len(m["deltas_event"]["logits"]), row["options"])
                    self.assertEqual(
                        m["deltas_oracle"]["after"],
                        m["deltas_oracle"]["evidence_tokens"],
                    )
                    for k in SWEEP if window == 90 else (3,):
                        val = m[event_name(k)]
                        self.assertLessEqual(val["restored"], 4 * k)
                        self.assertEqual(len(val["blocks"]), k)
                        self.assertLessEqual(val["added"], val["restored"])
                path = out / f"w{window}"
                path.mkdir()
                (path / "0000.json").write_text(json.dumps(data))
                with patch("builtins.print"):
                    report(out)
                if window == 90:
                    self.assertFalse((out / "report.txt").exists())
                    # Different annotation and answer, no future frames or later queries.
                    alt = {**qs[0], "evidence": [6, 10], "answer": "B", "gap": 111}
                    repeated, _ = exp.run_window(parts[:121], [alt], budget)
                    for name in (
                        "recent",
                        "recent_event",
                        "deltas",
                        "deltas_event",
                        "deltas_random",
                        event_name(12),
                    ):
                        a, b = rows[0]["modes"][name], repeated[0]["modes"][name]
                        self.assertEqual(a["blocks"], b["blocks"])
                        self.assertEqual(a["logits"], b["logits"])
                    alone, _ = exp.run_window(parts, [qs[1]], budget)
                    for name, a in rows[1]["modes"].items():
                        self.assertEqual(a["logits"], alone[0]["modes"][name]["logits"])
            self.assertIn("D→D+E", (out / "report.txt").read_text())
            summary = json.loads((out / "report.json").read_text())
            self.assertEqual(summary["90"]["groups"]["(90,300]s"]["questions"], 2)
            with self.assertRaises(ValueError):
                validate(data, ["unexpected"], budget)
