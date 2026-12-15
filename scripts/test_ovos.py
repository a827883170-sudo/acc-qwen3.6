"""Regressions for offline long-history evaluation. No downloads or GPU required."""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from ovos_data import fetch, questions
from ovos_eval import LongMemory, plan, snapshot, swap
from ovos_report import MODES, chance, report
from test_history import Tokens

from repro.run import positions, tiny


def item(at, options=2):
    return {
        "at": at,
        "evidence": [0, 2],
        "gap": at - 2,
        "question_id": str(at),
        "stem": "Which?",
        "prompt": "Which?\nA. x\nB. y",
        "options": options,
        "video": "clip",
        "answer": "A",
        "task": "Recall",
    }


class OvosTests(unittest.TestCase):
    def test_alignment_filter_and_validation(self):
        row = {
            "id": "2.1",
            "task_type_name": "Recall",
            "video_path": "Source/foo.mp4",
            "level": 2,
            "options": [["A", "yes"], ["B", "no"]],
            "question": "Which?",
            "query_times": [20, 22.7],
            "evidence_times": [[0, 9], [1, 2]],
            "answers": ["A", "B"],
        }
        group = questions([row])["Source/foo.mp4"]
        self.assertEqual(len(group), 1)
        self.assertEqual(group[0]["question_id"], "2.1_q1")
        self.assertEqual((group[0]["at"], group[0]["answer"]), (22, "B"))
        with self.assertRaises(ValueError):
            questions([{**row, "answers": ["A"]}])
        with self.assertRaises(ValueError):
            questions([{**row, "video_path": "../bad.mp4"}])

    def test_offline_media_hash(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = b"test"
            spec = [len(data), hashlib.sha256(data).hexdigest()]
            (root / "test.mp4.part").write_bytes(data)
            path = fetch(root, "test.mp4", spec, True)
            self.assertEqual(path.read_bytes(), data)
            path.write_bytes(b"bad!")
            with self.assertRaises(ValueError):
                fetch(root, "test.mp4", spec, True)

    def test_download_resumes_after_network_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            part = root / "test.mp4.part"
            spec = [4, hashlib.sha256(b"test").hexdigest()]

            def download(args, check):
                self.assertIn("-C", args)
                if not part.exists():
                    part.write_bytes(b"te")
                    return subprocess.CompletedProcess(args, 18)
                self.assertEqual(part.read_bytes(), b"te")
                part.write_bytes(b"test")
                return subprocess.CompletedProcess(args, 0)

            with (
                patch("ovos_data.subprocess.run", side_effect=download),
                patch("ovos_data.time.sleep"),
            ):
                path = fetch(root, "test.mp4", spec, True)
            self.assertEqual(path.read_bytes(), b"test")
            self.assertFalse(part.exists())

    def test_retrieval_cold_only_and_label_blind(self):
        q = item(112)
        order = list(reversed(range(50)))
        a = plan(q, order, 11, 90, 3, 7)
        b = plan({**q, "evidence": [20, 33], "answer": "B"}, order, 11, 90, 3, 7)
        for name in ("event", "random"):
            self.assertEqual(a[name]["blocks"], b[name]["blocks"])
        self.assertFalse(a["event"]["hit"])
        self.assertEqual(a["oracle"]["blocks"], [0, 49, 48])
        self.assertEqual(a["long_overlap"], 0)
        self.assertAlmostEqual(chance({"retrieval": a}), 3 / 50)
        self.assertEqual(len(a["interval_frames"]), len(a["sampled_frames"]))
        with self.assertRaises(ValueError):
            plan(q, [50, *order], 11, 90, 3, 7)
        with self.assertRaises(ValueError):
            plan({**q, "evidence": [101, 104]}, order, 11, 90, 3, 7)

    def test_swap_chronology_prefix_and_ownership(self):
        def cache(data):
            keys = torch.tensor(data).reshape(1, 1, -1, 1)
            return SimpleNamespace(
                layers=[SimpleNamespace(keys=keys, values=keys + 10)]
            )

        hot = cache([0, 5, 6, 7, 8, 9])
        pages = {0: snapshot(cache([1, 2]), 2), 1: snapshot(cache([3, 4]), 2)}
        patched = swap(hot, pages, [1, 0], 1, 2)
        self.assertEqual(
            patched.layers[0].values.flatten().tolist(), [10, 11, 12, 13, 14, 19]
        )
        self.assertEqual(hot.layers[0].keys.flatten().tolist(), [0, 5, 6, 7, 8, 9])

    @torch.inference_mode()
    def test_same_answers_without_future_frames_or_prior_queries(self):
        torch.manual_seed(123)
        net = tiny()
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=net.model),
            device=net.device,
            lm_head=net.lm_head,
            get_input_embeddings=net.get_input_embeddings,
        )
        args = SimpleNamespace(short=18, budgets=[18, 30], topk=2, seed=7)
        parts = []
        for t in range(25):
            ids = torch.randint(0, 64, (1, 2))
            parts.append((net.model.embed_tokens(ids), positions(ids, 2 * t)))
        exp = LongMemory(model, Tokens(), parts.pop(0), 2, args)
        qs = [item(19), item(20, 3), item(24, 4)]
        rows = exp.run_video(parts, qs)
        self.assertEqual(rows, exp.run_video(parts, qs, low_ram=True))
        for q, row in zip(qs, rows, strict=True):
            self.assertEqual(set(row["modes"]), set(MODES))
            for mode in row["modes"].values():
                self.assertEqual(len(mode["logits"]), q["options"])
            self.assertEqual(exp.run_video(parts[: q["at"]], [q]), [row])
        with tempfile.TemporaryDirectory() as root, patch("builtins.print"):
            out = Path(root)
            ids = [r["question_id"] for r in rows]
            config = {"ids": [ids, ["other"]], "min_gap": 11, "topk": 2, "seed": 7}
            (out / "manifest.json").write_text(json.dumps(config))
            (out / "0000.json").write_text(
                json.dumps({"records": rows, "seconds": 1, "peak_GiB": 0})
            )
            report(out)
            self.assertFalse((out / "report.txt").exists())
            extra = {**rows[0], "video": "other", "question_id": "other"}
            (out / "0001.json").write_text(
                json.dumps({"records": [extra], "seconds": 1, "peak_GiB": 0})
            )
            report(out)
            self.assertIn("计分 4/4", (out / "report.txt").read_text())
