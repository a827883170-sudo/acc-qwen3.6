"""P1-2 invariants and independent GQA deletion reference."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import lvbench_p12 as cli
import numpy as np
import torch
from lvbench_p12_eval import Study, local_scores
from lvbench_p12_policy import (
    CAP,
    FRAME,
    PHASES,
    SINK,
    SMALL,
    WIDTHS,
    choose,
    frozen,
    protected,
    tiles,
)
from lvbench_spatial import encode_order, plan
from test_history import Tokens
from test_ovos import item

from repro.run import positions, tiny


class RetentionTests(unittest.TestCase):
    def test_causal_gqa_vs_direct_removal(self):
        torch.manual_seed(1)
        q = torch.randn(6, 5, 7)
        k = torch.randn(2, 14, 7)
        v = torch.randn_like(k)
        idx = torch.tensor([[3, 5, 7], [6, -1, -1], [4, 8, -1]])
        pos = [0, 1, 4]
        mass, cost = local_scores(q, k, v, 9, idx, pos, 0.33, chunk=2)
        baseline = torch.zeros(2, len(idx))
        for head in range(len(q)):
            for j in pos:
                key = k[head // 3, : 10 + j]
                value = v[head // 3, : 10 + j]
                logits = key @ q[head, j] * 0.33
                a = logits.softmax(0)
                out = a @ value
                for i, group in enumerate(idx):
                    rows = group[group >= 0]
                    keep = torch.ones_like(a, dtype=torch.bool)
                    keep[rows] = False
                    reduced = logits[keep].softmax(0) @ value[keep]
                    baseline[0, i] += a[rows].sum() / len(rows)
                    baseline[1, i] += (reduced - out).norm() / len(rows)
        torch.testing.assert_close(
            torch.stack([mass, cost]),
            baseline / (len(q) * len(pos)),
            rtol=1e-5,
            atol=1e-6,
        )

    def test_fixed_cold_set_and_fragmented_tiles(self):
        clock = 300 * FRAME + SINK
        hot = sorted(protected(clock) | set(range(SINK, SINK + 85 * FRAME * 2, 2)))
        self.assertEqual(len(hot), CAP)
        padded, groups = tiles(hot)
        self.assertEqual(sorted(padded[padded >= 0]), list(range(SINK, CAP)))
        for i, x in enumerate(padded):
            self.assertTrue(np.all(groups[x[x >= 0]] == i))
        h = SimpleNamespace(
            hot=hot,
            clock=clock,
            times=[x // 364 for x in hot],
            priority=[(0.0, i) for i in hot],
        )
        c = set(range(90, 8100))
        scores = {j: list(range(CAP)) for j in range(5, 9)}
        for b in range(2, 10):
            ids = choose(h, c, b, scores, 7, "q", groups)
            self.assertEqual(len(ids), CAP)
            self.assertEqual(ids, sorted(set(ids)))
            self.assertTrue((c | protected(clock)).issubset(ids))
            self.assertEqual(set(ids) - set(hot), c - set(hot))
            if b == 2:
                self.assertEqual(
                    ids,
                    sorted(c | set(range(SINK)) | set(hot[-(CAP - len(c) - SINK) :])),
                )
            if b == 3:
                self.assertEqual(ids, choose(h, c, b, scores, 7, "q", groups))
                self.assertNotEqual(ids, choose(h, c, b, scores, 8, "q", groups))
        with self.assertRaises(ValueError):
            choose(h, set(range(CAP)), 3, scores, 7, "q", groups)

    @torch.inference_mode()
    def test_odd_frame_all_arms_report_and_resume(self):
        torch.manual_seed(21)
        net = tiny()
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=net.model),
            device=net.device,
            lm_head=net.lm_head,
            get_input_embeddings=net.get_input_embeddings,
        )

        def buf(n, t):
            ids = torch.randint(0, 64, (1, n))
            return net.model.embed_tokens(ids), positions(ids, t)

        # Include a partially resident block. Use full image token geometry.
        n = 199
        q = item(n, 4)
        frames = [buf(FRAME, SINK + i * FRAME) for i in range(n)]
        hot = sorted(protected(SINK + n * FRAME) | set(range(SINK, SINK + 85 * FRAME)))
        order = np.tile(np.arange(30), (192, 1))
        row = {
            "orders": {"query96": encode_order(order)},
            "top": list(range(96)),
            "modes": {},
        }
        for w in WIDTHS:
            _, counts = plan(np.asarray(hot), SINK, row["top"], order, w)
            row["modes"][f"query96_{w}"] = {"counts": counts}
        targets = frozen(row, hot)
        self.assertLess(targets[20], targets[44])
        self.assertEqual(len(targets[44]), 8448)
        row["modes"]["query96_44"]["counts"][0] += 1
        with self.assertRaises(ValueError):
            frozen(row, hot)
        base = {"B0": "A", "B1_44": "A", "B1_20": "A"}
        ref = {"hot": hot, "records": [{"targets": targets, "reference": base}]}
        study = Study(model, Tokens(), buf(SINK, 0), FRAME, 7)
        info = {"video": "clip", "at": n, "ids": [q["question_id"]]}
        cfg = {"groups": [info], "fingerprint": "test", "seed": 7, "study": cli.STUDY}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "manifest.json").write_text(json.dumps(cfg))
            for phase in PHASES:
                data = study.replay(frames, [q], phase, ref)
                data.update(fingerprint="test", source="f" * 64, seconds=1000.0)
                cli.validate(data, cfg, info, phase)
                self.assertEqual(len(data["hot"]), CAP if phase == "matrix" else SMALL)
                (root / phase).mkdir()
                (root / phase / "clip.json").write_text(json.dumps(data))
                if phase == "matrix":
                    cli.report(root)
                    self.assertFalse(
                        json.loads((root / "partial.json").read_text())["complete"]
                    )
                    data["records"][0]["modes"]["B8_44"]["cold_hash"] = "tampered"
                    with self.assertRaises(ValueError):
                        cli.validate(data, cfg, info, phase)
            args = SimpleNamespace(phase="all", out=root)
            cli.run(args, [[q]], {}, cfg, None, {"clip": "f" * 64})
            full = json.loads((root / "report.json").read_text())
            self.assertTrue(full["complete"])
            self.assertEqual(len(full["methods"]), 23)
            self.assertIn("recent_44->B2_44", full["comparisons"])
            with self.assertRaises(ValueError):
                cli.run(args, [[q]], {}, cfg, None, {"clip": "a" * 64})
