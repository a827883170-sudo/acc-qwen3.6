"""CPU checks for P1-1 spatial indexing, matched budgets and checkpoints."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from lvbench import HERE
from lvbench_p1_eval import region_means, spatial_order
from lvbench_p1_report import STUDY, validate
from lvbench_spatial import (
    ARMS,
    BUDGET,
    DEPTHS,
    FRAME,
    POLICIES,
    TILES,
    WIDTHS,
    decode_order,
    encode_order,
    plan,
    quotas,
)


class SpatialTests(unittest.TestCase):
    def test_layout_and_query(self):
        keys = torch.arange(364.0).reshape(364, 1, 1)
        means = region_means(keys)
        np.testing.assert_array_equal(means[0, :, 0], TILES.mean(1))
        np.testing.assert_array_equal(means[1, :, 0], FRAME + TILES.mean(1))
        np.testing.assert_array_equal(np.sort(TILES.flatten()), np.arange(1, 181))
        bank = torch.zeros(2, 2, 30, 4)
        bank[:, :, 12, 0] = 1
        bank[:, :, 28, 1] = 1
        for p in POLICIES:
            order = spatial_order(bank, [1, 0], torch.eye(4)[:1], p, 7, "qid")
            np.testing.assert_array_equal(order, decode_order(encode_order(order), 2))
            if p in ("query", "diverse"):
                self.assertTrue((order[:, 0] == 12).all())
                self.assertTrue(
                    (
                        spatial_order(bank, [1, 0], torch.eye(4)[1:2], p, 7, "qid")[
                            :, 0
                        ]
                        == 28
                    ).all()
                )
            else:
                np.testing.assert_array_equal(
                    order, spatial_order(None, [1, 0], None, p, 7, "qid")
                )
        with self.assertRaises(ValueError):
            decode_order(encode_order(np.zeros((4, 30))), 2)

    def test_exact_quota(self):
        np.testing.assert_array_equal(
            quotas(np.array([182, 182, 182]), True, 183), [180, 3, 0]
        )
        np.testing.assert_array_equal(
            quotas(np.array([2, 182, 182]), False, 81), [2, 40, 39]
        )
        with self.assertRaises(ValueError):
            quotas(np.array([100]), False)

    def test_nested_views(self):
        hot = np.array(sorted({0, 1, 2, *range(5, 50000, 11), *range(70000, 72000)}))
        rng = np.random.default_rng(9)
        blocks = rng.permutation(192).tolist()
        for k in DEPTHS:
            matched = []
            for _ in range(2):
                order = rng.random((k * 2, 30)).argsort(1)
                previous = set(hot)
                for w in WIDTHS:
                    ids, counts = plan(hot, 3, blocks[:k], order, w)
                    self.assertEqual(ids, sorted(set(ids)))
                    self.assertTrue(previous < set(ids))
                    self.assertTrue(max(counts) <= 2 * w)
                    self.assertEqual(sum(counts), len(ids) - len(hot))
                    previous = set(ids)
                for dense in (True, False):
                    ids, counts = plan(hot, 3, blocks[:k], order, 0, dense=dense)
                    self.assertEqual(len(ids), len(hot) + BUDGET)
                    self.assertEqual(sum(counts), BUDGET)
                    chosen = set(ids)
                    for token in chosen - set(hot):
                        first = 3 + ((token - 3) // FRAME) * FRAME
                        self.assertIn(first, chosen)
                        self.assertIn(first + 181, chosen)
                    if not dense:
                        matched.append(counts)
            self.assertEqual(matched[0], matched[1])

    def test_offline_report_and_guards(self):
        # Synthetic complete video with all 192 selected blocks cold and an odd tail.
        g = {"video": "clip", "at": 481, "ids": ["q"]}
        cfg = {
            "study": STUDY,
            "fingerprint": "test",
            "sink": 3,
            "seed": 7,
            "matched_rows": BUDGET,
            "groups": [g],
        }
        modes = {}
        for key, (k, w, policy) in ARMS.items():
            counts = (
                [2 * w] * k
                if w or policy == "full"
                else quotas(np.full(2 * k, FRAME), policy == "dense")
                .reshape(-1, 2)
                .sum(1)
                .tolist()
            )
            n = sum(counts)
            modes[key] = {
                "counts": counts,
                "restored": n,
                "bytes": n * 32768,
                "removed": 0,
                "lost": 0,
                "past_tokens": n + 16383,
                "before": 0,
                "after": 0,
                "evidence_tokens": 364,
                "added": 0,
                "image_added": 0,
                "logits": [1, 2, 3, 4],
                "prediction": "D",
                "peak_bytes": 10,
                "select_ms": 1,
                "plan_ms": 2,
                "h2d_ms": 3,
                "prepare_ms": 4,
                "forward_ms": 5,
                "answer_ms": 9,
            }
        orders = {
            f"{p}{k}": encode_order(np.tile(np.arange(30), (k * 2, 1)))
            for p in POLICIES
            for k in DEPTHS
        }
        q = {
            "question_id": "q",
            "at": 481,
            "gap": 93,
            "evidence": [386, 388],
            "video": "clip",
            "answer": "D",
            "top": list(range(192)),
            "modes": modes,
            "probe_ms": 10,
            "rank_ms": 1,
            "orders": orders,
        }
        hot = [0, 1, 2, *range(3 + 391 * FRAME, 3 + 481 * FRAME)]
        cold = [364] * 195 + [182] + [0] * 44
        data = {
            "fingerprint": "test",
            "records": [q],
            "kv_row_bytes": 32768,
            "archive_bytes": sum(cold) * 32768,
            "region_bytes": 1,
            "index_bytes": 1,
            "peak_bytes": 10,
            "seconds": 1,
            "middle": 19,
            "hot": hot,
            "cold": cold,
        }
        validate(data, cfg, g)
        for field in ("bytes", "image_added", "lost", "past_tokens"):
            bad = copy.deepcopy(data)
            bad["records"][0]["modes"]["equal_query96"][field] += 1
            self.assertRaises(ValueError, validate, bad, cfg, g)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "videos").mkdir()
            (root / "manifest.json").write_text(json.dumps(cfg))
            (root / "videos/clip.json").write_text(json.dumps(data))
            subprocess.run(
                ["bash", str(HERE / "run_lvbench_p1.sh"), "report", "--out", tmp],
                env=dict(os.environ, PYTHON_BIN=sys.executable, PYTHONPATH=""),
                check=True,
                capture_output=True,
            )
            r = json.loads((root / "report.json").read_text())
            self.assertEqual(len(r["methods"]), 37)
            self.assertEqual(r["methods"]["equal_dense"]["h2d_MiB"], 240.0)
            self.assertEqual(r["methods"]["equal_query96"]["total_ms"][0], 23)
            self.assertEqual(
                r["comparisons"]["equal_dense→equal_query96"]["delta_pp"], 0.0
            )
