"""P0 CPU regressions for additive KV, layer scores, paired controls and checkpoints."""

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
from lvbench_data import sha256
from lvbench_p0_eval import Study, additive_ids
from lvbench_p0_report import KS, MODES, oracle, report, validate
from memory_index import capture
from memory_route import isolated
from test_history import Tokens
from test_lvbench_answer import snapshot
from test_lvbench_b import experiment
from test_ovos import item


def setup():
    b, frames = experiment(deep=True)
    return b, Study(b.model, Tokens(), b.prefix, 4, 7), frames


class P0Tests(unittest.TestCase):
    def test_oracle(self):
        order = [5, 2, 4, 0, 1]
        self.assertEqual(oracle(order, np.array([4, 0, 0, 20, 5, 0])), [4, 0, 5])
        self.assertEqual(oracle(order, np.zeros(6)), order[:3])

    @torch.inference_mode()
    def test_expansion_matches_full_materialization(self):
        b, exp, frames = setup()
        batch, router, attn, keys = exp.ingest_layers(frames, "native")
        before = snapshot(batch.cache)
        blocks = router.pool[:24].tolist()
        ids, counts = additive_ids(router, blocks)
        self.assertTrue(set(router.h.hot) <= set(ids))
        self.assertEqual(ids, sorted(set(ids)))
        self.assertEqual(len(ids), len(router.hot) + sum(counts))
        limited, part = additive_ids(router, blocks, counts[0] + 1)
        self.assertEqual(part, [counts[0], 1])
        self.assertTrue(set(limited) < set(ids))
        self.assertRaises(ValueError, additive_ids, router, [blocks[0]] * 2)
        other = batch.subset([0]).cache
        new = isolated(batch.cache)
        self.assertEqual(
            router.h.materialize(other, ids), router.fill(new, ids, b.model.device)
        )
        for x, y in zip(snapshot(other), snapshot(new), strict=True):
            self.assertTrue(torch.equal(x, y))
        q = item(len(frames), 4)
        row, raw, _ = exp.ask(
            batch, router, attn, keys, q, 647, {"multi": [0, 1, 2], "L3": [0]}, 0
        )
        for x, y in zip(before, snapshot(batch.cache), strict=True):
            self.assertTrue(torch.equal(x, y))
        # Cross-check the P0 first/middle/last scores against B's independent code.
        old, idx, old_router = b.ingest_index(frames, "native")
        with capture([a.q_norm for a in idx.attn]) as taps:
            b.predict(old.subset([0]).cache, b.probe(q["prompt"], 647))
        score = idx.multilayer(
            taps, len(b.tok.encode(q["stem"], add_special_tokens=False))
        )
        self.assertEqual(router.h.hot, old_router.h.hot)
        self.assertEqual(
            row["ranking"]["multi"],
            sorted(router.pool.tolist(), key=score.__getitem__, reverse=True)[:24],
        )
        self.assertEqual(raw.shape, (3, 80))
        changed = dict(q, evidence=[6, 12], gap=149, answer="B")
        second, _, _ = exp.ask(
            batch, router, attn, keys, changed, 647, {"multi": [0, 1, 2], "L3": [0]}, 1
        )
        self.assertEqual(row["ranking"], second["ranking"])
        for name in MODES:
            if not name.startswith("oracle"):
                for key in ("blocks", "logits", "counts"):
                    self.assertEqual(
                        row["modes"][name][key], second["modes"][name][key]
                    )

    @torch.inference_mode()
    def test_reports_and_corruption(self):
        _, exp, frames = setup()
        q = item(len(frames), 4)
        data, scores = exp.replay(
            frames,
            [q, dict(q, question_id="additional", gap=149, evidence=[6, 12])],
            "int8",
        )
        group = {"video": "clip", "at": 161, "ids": ["161", "additional"]}
        cfg = {
            "fingerprint": "test",
            "study": "lvbench-c345-add-v1",
            "groups": [group],
            "tokens": 4,
            "sink": 3,
            "seed": 7,
            "codec": "int8",
        }
        data.update(fingerprint="test", seconds=1, peak_bytes=1000)
        validate(data, cfg, group, scores)
        for r in data["records"]:
            m = r["modes"]
            for k in KS:
                self.assertEqual(
                    m[f"multi{k}"]["restored"], m[f"volume{k}"]["restored"]
                )
                self.assertEqual(m[f"multi{k}"]["lost"], 0)
            self.assertTrue(set(m["oracle24"]["blocks"]) <= set(m["multi24"]["blocks"]))
        for key, field in (
            ("multi24", "lost"),
            ("oracle24", "past_tokens"),
            ("volume12", "restored"),
        ):
            bad = copy.deepcopy(data)
            bad["records"][0]["modes"][key][field] += 1
            self.assertRaises(ValueError, validate, bad, cfg, group, scores)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "videos").mkdir()
            (root / "scores").mkdir()
            bank = root / "scores/clip.npz"
            np.savez_compressed(bank, **scores)
            data["scores_sha256"] = sha256(bank)
            (root / "videos/clip.json").write_text(json.dumps(data))
            (root / "manifest.json").write_text(json.dumps(cfg))
            output = report(root)
            self.assertTrue(output["complete"])
            self.assertEqual(output["n"], 2)
            self.assertEqual(set(output["methods"]), set(MODES))
            self.assertEqual(
                output["retrieval"]["multi"]["hits_pct"][-1],
                output["methods"]["multi24"]["new_hit_pct"],
            )
            self.assertGreater(
                output["methods"]["multi3"]["total_ms"][0],
                output["methods"]["multi3"]["answer_ms"][0],
            )
            env = dict(os.environ, PYTHONPATH="", PYTHON_BIN=sys.executable)
            subprocess.run(
                ["bash", str(HERE / "run_lvbench_p0.sh"), "report", "--out", str(root)],
                check=True,
                env=env,
                stdout=subprocess.PIPE,
            )
            bank.write_bytes(b"bad")
            self.assertRaises(ValueError, report, root)


if __name__ == "__main__":
    unittest.main()
