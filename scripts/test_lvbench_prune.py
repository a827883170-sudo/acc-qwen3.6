"""C6 regression checks with real tiny hybrid inference on CPU."""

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
from types import SimpleNamespace

import numpy as np
import torch
from lvbench import HERE
from lvbench_answer_eval import Views
from lvbench_data import sha256
from lvbench_prune_eval import Study, selections
from lvbench_prune_report import ARMS, LEVELS, report, validate
from test_lvbench_p0 import setup
from test_ovos import item


class TestPrune(unittest.TestCase):
    def test_protected_overlap_partial_blocks_and_orders(self):
        # Odd frame count, missing rows in both selected and unselected blocks.
        hot = (
            list(range(3))
            + list(range(3, 3 + 142 * 4, 2))
            + list(range(3 + 142 * 4, 3 + 161 * 4))
        )
        h = SimpleNamespace(hot=hot, priority=list(reversed(hot)), clock=3 + 161 * 4)
        h.events = [range(3 + 8 * j, 11 + 8 * j) for j in range(80)]
        v = Views(h, 3, 4)
        scores = np.arange(80)
        blocks = list(range(24))
        plans = selections(v, blocks, scores, 7, "q")
        self.assertEqual(plans, selections(v, blocks, scores, 7, "q"))
        self.assertEqual(set(plans), set(ARMS))
        must = set(range(3 + 24 * 8)) | v.pinned
        self.assertEqual(set(plans["minimum"]), must)
        self.assertEqual(len(plans["full"]), 363 + 96)
        for name, ids in plans.items():
            self.assertEqual(ids, sorted(set(ids)))
            if name != "resident":
                self.assertEqual(set(ids) - set(hot), must - set(hot))
                self.assertTrue(must <= set(ids))
        for policy in ("random", "query", "deltas"):
            light, swap, tight = [set(plans[f"{policy}_{k}"]) for k in LEVELS]
            self.assertTrue(must < tight < swap < light < set(plans["full"]))
            self.assertEqual([len(light), len(swap), len(tight)], [411, 363, 259])
        self.assertEqual(
            plans["query_swap"], selections(v, blocks, -scores, 7, "q")["reverse_swap"]
        )
        self.assertNotEqual(plans["query_swap"], plans["reverse_swap"])
        self.assertEqual(plans["deltas_swap"], v.select(90, blocks))
        self.assertRaises(ValueError, selections, v, [0] * 24, scores, 7, "q")

    @torch.inference_mode()
    def test_p0_control_equivalence_and_report(self):
        b, base, frames = setup()
        q = item(len(frames), 4)
        old, arrays = base.replay(frames, [q], "native")
        original = old["records"][0]["modes"]
        blocks = original["multi24"]["blocks"]
        frozen = {q["question_id"]: (blocks, arrays["0_cos"].mean(0))}
        exp = Study(b.model, b.tok, b.prefix, 4, 7)
        data = exp.replay(frames, [q], frozen)
        m = data["records"][0]["modes"]
        for a, c in (("full", "multi24"), ("resident", "resident")):
            self.assertEqual(m[a]["logits"], original[c]["logits"])
        changed = exp.replay(
            frames, [dict(q, answer="B", gap=149, evidence=[6, 12])], frozen
        )
        for name in ARMS:
            self.assertEqual(
                m[name]["logits"], changed["records"][0]["modes"][name]["logits"]
            )
        ref = dict(
            answer=q["answer"],
            evidence=q["evidence"],
            blocks=blocks,
            resident=original["resident"]["prediction"],
            full=original["multi24"]["prediction"],
            **{k: original["multi24"][k] for k in ("added", "restored", "before")},
        )
        g = {"video": "clip", "at": 161, "ids": ["161"], "reference": {"161": ref}}
        cfg = {
            "fingerprint": "test",
            "study": "lvbench-p0-prune-v1",
            "groups": [g],
            "seed": 7,
            "sink": 3,
            "tokens": 4,
        }
        data.update(fingerprint="test", seconds=1, peak_bytes=1000)
        validate(data, cfg, g)
        for field in ("past_tokens", "removed", "added", "restored"):
            bad = copy.deepcopy(data)
            bad["records"][0]["modes"]["query_swap"][field] += 1
            self.assertRaises(ValueError, validate, bad, cfg, g)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "videos").mkdir()
            (root / "videos/clip.json").write_text(json.dumps(data))
            (root / "manifest.json").write_text(json.dumps(cfg))
            before = sha256(root / "videos/clip.json")
            result = report(root)
            self.assertTrue(result["complete"])
            self.assertFalse(any(result["drift"].values()))
            self.assertIn("full→query_swap", result["comparisons"])
            subprocess.run(
                [
                    "bash",
                    str(HERE / "run_lvbench_p0.sh"),
                    "prune",
                    "report",
                    "--out",
                    tmp,
                ],
                check=True,
                env=dict(os.environ, PYTHONPATH="", PYTHON_BIN=sys.executable),
                capture_output=True,
            )
            self.assertEqual(before, sha256(root / "videos/clip.json"))
