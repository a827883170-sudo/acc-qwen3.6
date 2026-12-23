"""Offline C regressions, including B's actual archive format from a tiny CPU replay."""

import copy
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from lvbench_b import manifest
from lvbench_c import HERE, read
from lvbench_c_rank import (
    C1,
    C2,
    auc,
    crossfit,
    gate_reason,
    rank_candidates,
    video_folds,
)
from lvbench_data import sha256
from memory_rank import shortlist
from test_lvbench_b import experiment
from test_ovos import item


class AuditTests(unittest.TestCase):
    def test_reasons_and_inclusive_thresholds(self):
        for tail, k, rank, cap, reason in (
            (0.36, 0, 1, 0, "tail_reject"),
            (0.35, 1, 2, 1, "tail_truncate"),
            (0.15, 0, 2, 2, "gain_reject"),
            (0.05, 1, 3, 3, "gain_truncate"),
            (0.02, 1, 1, 3, "adopted"),
            (0.5, 0, 0, 0, "no_top3_hit"),
        ):
            self.assertEqual(gate_reason(tail, k, rank), (cap, reason))
        with self.assertRaises(ValueError):
            gate_reason(0.36, 1, 1)

    def test_candidates_and_ties(self):
        s = {
            name: np.zeros(140)
            for name in ("mean", "original_mean", "visual", "local", "multi")
        }
        cold = np.ones(140, dtype=int)
        cold[2] = 0
        s["short"] = shortlist(s, cold)
        s["head"] = s["token"] = np.zeros(96)
        s["multi"][[2, 130]] = [20, 10]
        orders, _, tail = rank_candidates(s, cold)
        self.assertEqual(tail, 1)
        self.assertEqual(orders["multi"][0], 130)
        for name in (*C1, "multi_short", "multi_fine"):
            self.assertNotIn(130, orders[name])
        for ids in orders.values():
            self.assertNotIn(2, ids)
            self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(
            auc(np.array([2, 2, 1, 1]), np.array([True, False, True, False])), 0.5
        )

    def test_no_validation_label_leakage(self):
        rng = np.random.default_rng(7)
        folds = video_folds(np.repeat(np.arange(10), 6), 7)
        self.assertTrue(all(len(set(chunk)) == 1 for chunk in folds.reshape(-1, 6)))
        x = rng.normal(size=(len(folds), 8))
        y = {key: rng.random(len(folds)) < 0.25 for key in (*C1, *C2)}
        first = crossfit(folds, x, y)
        mask = folds == 0
        for arr in y.values():
            arr[mask] = ~arr[mask]
        second = crossfit(folds, x, y)
        np.testing.assert_array_equal(first[0][mask], second[0][mask])
        for j in (1, 2):
            for key in first[j]:
                np.testing.assert_array_equal(
                    np.asarray(first[j][key])[mask], np.asarray(second[j][key])[mask]
                )

    @torch.inference_mode()
    def test_original_b_format_and_offline_cli(self):
        exp, frames = experiment()
        q = item(161, 4)
        data, features = exp.replay_b(
            frames, [q, dict(q, question_id="b", evidence=[6, 12], gap=149)], "native"
        )
        groups = [
            [
                dict(r, video=f"v{i}.mp4", question_id=f"{i}_{j}")
                for j, r in enumerate(data["records"])
            ]
            for i in range(5)
        ]
        cfg = manifest(SimpleNamespace(model="tiny", archive="native", seed=7), groups)
        cfg.update(tokens=4)
        cfg.pop("fingerprint")
        cfg["fingerprint"] = hashlib.sha256(
            json.dumps(cfg, sort_keys=True).encode()
        ).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "lvbench-b"
            out = root.parent / "lvbench-c"
            (root / "scores").mkdir(parents=True)
            (root / "videos").mkdir()
            (root / "manifest.json").write_text(json.dumps(cfg))
            for g in groups:
                video = g[0]["video"]
                bank = root / "scores" / (video + ".npz")
                np.savez_compressed(bank, **features)
                record = copy.deepcopy(data)
                record.update(
                    records=g,
                    fingerprint=cfg["fingerprint"],
                    scores_sha256=sha256(bank),
                )
                (root / "videos" / (video + ".json")).write_text(json.dumps(record))
            before = {f: sha256(f) for f in root.rglob("*") if f.is_file()}
            env = dict(os.environ, PYTHON_BIN=sys.executable, PYTHONPATH="")
            subprocess.run(
                ["bash", str(HERE / "run_lvbench_c.sh"), str(root)],
                env=env,
                check=True,
                stdout=subprocess.PIPE,
            )
            summary = json.loads((out / "report.json").read_text())
            self.assertEqual(summary["n"], 10)
            self.assertEqual(summary["videos"], 5)
            self.assertEqual(
                summary["retrieval"]["fusion"]["hit_counts"]["3"],
                summary["c0"]["stages"][2],
            )
            self.assertEqual(
                len(
                    list(
                        csv.DictReader((out / "questions.csv").read_text().splitlines())
                    )
                ),
                10,
            )
            self.assertEqual(len((out / "rankings.jsonl").read_text().splitlines()), 10)
            self.assertEqual(
                before, {f: sha256(f) for f in root.rglob("*") if f.is_file()}
            )
            bank.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Damaged score"):
                read(root)
            (root / "videos" / (video + ".json")).unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete B"):
                read(root)
