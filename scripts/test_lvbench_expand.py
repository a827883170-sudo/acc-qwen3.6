"""Large K tests using real CPU hybrid layers and archived KV fragments."""

import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from lvbench import HERE
from lvbench_answer_eval import Views
from lvbench_expand_eval import Study, materialize, plans
from lvbench_expand_report import KS, STUDY, report, validate
from lvbench_p0_eval import additive_ids
from lvbench_prune_eval import Study as Pruning
from test_lvbench_answer import snapshot
from test_lvbench_b import experiment
from test_ovos import item


class ExpandTest(unittest.TestCase):
    @torch.inference_mode()
    def test_staging_and_short_pool(self):
        b, frames = experiment(deep=True)
        exp = Study(b.model, b.tok, b.prefix, 4, 7)
        batch, router, _, _ = exp.ingest_layers(frames, "native")
        self.assertRaises(ValueError, plans, router, {}, 3, 7, "q")
        before = snapshot(batch.cache)
        blocks = router.pool[:24].tolist()
        ids, _ = additive_ids(router, blocks, 77)
        for wanted in (router.h.hot, ids, router.select(64, blocks)):
            reference, _, size = Views.branch(
                router, batch.cache, wanted, exp.model.device
            )
            new, n, h2d = materialize(
                batch.cache, router, wanted, exp.model.device, chunk=7
            )
            self.assertEqual((n, h2d), (size, 0))
            for x, y in zip(snapshot(reference), snapshot(new), strict=True):
                self.assertTrue(torch.equal(x, y))
        for x, y in zip(before, snapshot(batch.cache), strict=True):
            self.assertTrue(torch.equal(x, y))

    @torch.inference_mode()
    def test_full_sweep(self):
        b, short = experiment(deep=True)
        frames = [(x, p + j * len(short) * 4) for j in range(3) for x, p in short]
        q = item(len(frames), 4)
        qid = q["question_id"]
        exp = Study(b.model, b.tok, b.prefix, 4, 7)
        # Force a frozen set different from the fresh probe, including the last full block.
        blocks = [len(frames) // 2 - 1] + list(range(23))
        frozen = {qid: (blocks, np.arange(len(frames) // 2))}
        data = exp.replay(frames, [q], frozen)
        old = Pruning(b.model, b.tok, b.prefix, 4, 7).replay(frames, [q], frozen)
        row = data["records"][0]
        for key, v in row["c6"].items():
            self.assertEqual(v["logits"], old["records"][0]["modes"][key]["logits"])
        modes = row["modes"]
        for k in KS:
            self.assertEqual(
                modes[f"multi{k}"]["restored"], modes[f"volume{k}"]["restored"]
            )
            self.assertEqual(len(modes[f"random{k}"]["blocks"]), k)
        ref = {
            "blocks": blocks,
            "answer": q["answer"],
            "evidence": q["evidence"],
            "resident": "A",
            "full": "B",
        }
        g = {"video": "clip", "at": len(frames), "ids": [qid], "reference": {qid: ref}}
        cfg = {
            "groups": [g],
            "fingerprint": "test",
            "tokens": 4,
            "sink": 3,
            "seed": 7,
            "prune": True,
            "study": STUDY,
            "topks": list(KS),
        }
        data.update(fingerprint="test", seconds=1.0)
        validate(data, cfg, g)
        for key, field in (
            ("volume96", "restored"),
            ("multi192", "past_tokens"),
            ("random48", "lost"),
        ):
            bad = copy.deepcopy(data)
            bad["records"][0]["modes"][key][field] += 1
            self.assertRaises(ValueError, validate, bad, cfg, g)
        bad = copy.deepcopy(data)
        for key in ("blocks", "counts"):
            bad["records"][0]["modes"]["multi36"][key].reverse()
        self.assertRaises(ValueError, validate, bad, cfg, g)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "videos").mkdir()
            (root / "videos/clip.json").write_text(json.dumps(data))
            (root / "manifest.json").write_text(json.dumps(cfg))
            result = report(root)
            self.assertTrue(result["complete"])
            self.assertIn("multi24→multi96", result["comparisons"])
            self.assertIn("full→query_swap", result["comparisons"])
            subprocess.run(
                [
                    "bash",
                    str(HERE / "run_lvbench_p0.sh"),
                    "expand",
                    "report",
                    "--out",
                    tmp,
                ],
                check=True,
                capture_output=True,
                env=dict(os.environ, PYTHON_BIN=sys.executable, PYTHONPATH=""),
            )
            subprocess.run(
                [sys.executable, str(HERE / "diagnose_p0_budget.py"), tmp],
                check=True,
                capture_output=True,
                env=dict(os.environ, PYTHONPATH=""),
            )
            diagnostic = json.loads((root / "budget-diagnostic.json").read_text())
            self.assertEqual(diagnostic["questions"], 1)
            self.assertEqual(
                diagnostic["paired"]["multi24→multi96"],
                result["comparisons"]["multi24→multi96"],
            )
            self.assertEqual(
                diagnostic["paired"]["full→query_swap"],
                result["comparisons"]["full→query_swap"],
            )
            cfg["prune"] = False
            row["c6"] = {}
            row["blocks"] = []
            validate(data, cfg, g)
