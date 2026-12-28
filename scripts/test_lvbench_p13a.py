"""CPU checks for Recent vs DeltaS retrieval and response interventions."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import lvbench_p13a as cli
import torch
from lvbench_p12_policy import FRAME, SINK, SMALL, digest
from lvbench_p13a_eval import Study, hybrid, matched
from lvbench_p13a_report import CUBE, delta, shapley
from lvbench_p13a_views import (
    PREFIX,
    TAILS,
    TARGET_ROWS,
    ablations,
    decode_target,
    encode_target,
    target_view,
)
from test_history import Tokens
from test_ovos import item

from repro.run import positions, tiny


class P13ATests(unittest.TestCase):
    def test_mask_protection_and_overlap(self):
        hot = {"D": set(range(SMALL)), "R": set(range(500, 500 + SMALL))}
        c = set(range(100, 400)) | set(range(9000, 9000 + 8448 - 300))
        m = matched(hot, c, 7, "q")
        self.assertEqual(m, matched(hot, c, 7, "q"))
        self.assertEqual(len(m["D"]), len(m["R"]))
        self.assertEqual(set(m["D"]) & set(m["R"]), c | (hot["D"] & hot["R"]))
        for s in "DR":
            self.assertTrue(set(m["common"]) <= set(m[s]) <= hot[s] | c)
            self.assertEqual(len(m[s]), min(len(x | c) for x in hot.values()))

    def test_history_only_includes_hot_targets_and_deduplicates_tail(self):
        clock = SINK + FRAME * 300
        c = {SINK + i * FRAME + k for i in range(108, 300) for k in range(44)}
        record = {"target_hash": digest(c), "target_gaps": encode_target(c)}
        self.assertEqual(decode_target(record, clock), c)
        ids = target_view(c, clock)
        self.assertEqual(ids, PREFIX + sorted(c))
        self.assertEqual(len(ids), 8451)
        self.assertNotIn(clock - 1, ids)
        for n in TAILS:
            view = target_view(c, clock, n)
            self.assertEqual(len(view), 8451 + n * (FRAME - 44))
            self.assertEqual(
                view, sorted(set(ids) | set(range(clock - n * FRAME, clock)))
            )
        record["target_hash"] = "bad"
        with self.assertRaises(ValueError):
            decode_target(record, clock)
        with self.assertRaises(ValueError):
            target_view(c, clock, 50)

    def test_hybrid_does_not_modify_donor(self):
        def stream(k):
            layers = [
                SimpleNamespace(keys=k),
                SimpleNamespace(recurrent_states=k, conv_states=k),
            ]
            return (SimpleNamespace(cache=SimpleNamespace(layers=layers)),)

        streams = {s: stream(s) for s in "DR"}
        x = hybrid(streams, "D", "R")
        self.assertEqual(x.cache.layers[0].keys, "D")
        self.assertEqual(x.cache.layers[1].conv_states, "R")
        self.assertEqual(streams["D"][0].cache.layers[1].recurrent_states, "D")

    def test_attribution_interaction(self):
        rows = []
        for i in range(3):
            m = {
                k: {"prediction": "A" if (k[0] == k[2] == "R" and i != 2) else "B"}
                for k in CUBE
            }
            rows.append({"answer": "A", "video": i // 2, "modes": m})
        effects = [shapley(rows, j, 7)["delta_pp"] for j in range(3)]
        self.assertAlmostEqual(effects[0], 100 / 3)
        self.assertAlmostEqual(effects[2], 100 / 3)
        self.assertEqual(effects[1], 0.0)
        self.assertAlmostEqual(
            sum(effects), delta(rows, ["RRR"], ["DDD"], 7)["delta_pp"]
        )

    @torch.inference_mode()
    def test_independent_retrieval_and_replay(self):
        torch.manual_seed(22)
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

        n = 239
        frames = [buf(FRAME, SINK + i * FRAME) for i in range(n)]
        q = item(n, 4)
        study = Study(model, Tokens(), buf(SINK, 0), FRAME, 7)
        ref = {
            "records": [
                {
                    "targets": {
                        44: {
                            SINK + j * FRAME + i for j in range(192) for i in range(44)
                        }
                    }
                }
            ]
        }
        info = {"video": "clip", "ids": [q["question_id"]], "at": n}
        cfg = {
            "groups": [info],
            "online": True,
            "fingerprint": "t",
            "study": cli.STUDY,
            "seed": 7,
        }
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            data = study.replay(frames, [q], ref, True)
            data.update(fingerprint="t", source="x" * 64)
            cli.validate(data, cfg, info)
            r = data["records"][0]
            self.assertEqual(len(r["modes"]), 34)
            m = r["modes"]
            self.assertTrue(ablations(True) <= m.keys())
            self.assertEqual(len(ablations(False)), 16)
            self.assertEqual(
                len({m["E0-" + k + g]["view_hash"] for k in "DR" for g in "DR"}), 1
            )
            for s in "DR":
                self.assertEqual(m["G0-" + s]["past_tokens"], SINK)
                self.assertEqual(m["G0-" + s]["bytes"], 0)
                self.assertEqual(m["G0-" + s]["removed"], SMALL - SINK)
                for only, full in (
                    ("E0-" + s + s, s + "full"),
                    ("Eself-" + s, s + "self"),
                ):
                    self.assertEqual(m[only]["past_tokens"], SINK + TARGET_ROWS)
                    self.assertEqual(m[only]["restored"], m[full]["restored"])
                for n in TAILS:
                    self.assertEqual(
                        m[f"T{n}-D"]["view_hash"], m[f"T{n}-R"]["view_hash"]
                    )
            for s in "DR":
                self.assertEqual(
                    r["modes"][s + "self"]["probe"], r["modes"][s + "0"]["prediction"]
                )
            root = Path(tmp)
            (root / "videos").mkdir()
            (root / "manifest.json").write_text(json.dumps(cfg))
            (root / "videos/clip.json").write_text(json.dumps(data))
            cli.run(
                SimpleNamespace(out=root),
                [[q]],
                {},
                cfg,
                None,
                {"clip": data["source"]},
            )
            out = json.loads((root / "report.json").read_text())
            self.assertTrue(out["complete"])
            self.assertIn("Dself->Rself", out["effects"])
            self.assertIn("E0-RR->Rfull", out["effects"])
            self.assertIn("Eself-D->Dself", out["effects"])
            self.assertEqual(out["views"]["E0-DD"]["rows"], 8451)
            for name in ("E0-DD", "T40-D", "G0-R", "Eself-R"):
                original = m[name]["view_hash"]
                m[name]["view_hash"] = "bad"
                with self.assertRaises(ValueError):
                    cli.validate(data, cfg, info)
                m[name]["view_hash"] = original
            r["modes"]["RDR"]["view_hash"] = "bad"
            with self.assertRaises(ValueError):
                cli.validate(data, cfg, info)
