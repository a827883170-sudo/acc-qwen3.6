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
from lvbench_p12_policy import FRAME, SINK, SMALL
from lvbench_p13a_eval import Study, hybrid, matched
from lvbench_p13a_report import CUBE, delta, shapley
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
            self.assertEqual(len(r["modes"]), 16)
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
            r["modes"]["RDR"]["view_hash"] = "bad"
            with self.assertRaises(ValueError):
                cli.validate(data, cfg, info)
