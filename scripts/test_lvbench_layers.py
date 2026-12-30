import unittest
from types import SimpleNamespace
from unittest.mock import patch

import lvbench_layers_eval as le
import torch
from lvbench_expand_eval import materialize
from lvbench_p12_policy import FRAME, SINK, SMALL, digest
from lvbench_p13a_views import encode_target
from test_history import Tokens
from test_ovos import item

from repro.run import positions, q, tiny


class LayerTest(unittest.TestCase):
    @torch.inference_mode()
    def test_suffix(self):
        torch.manual_seed(31)
        cfg = tiny().config
        cfg.num_hidden_layers = 32
        cfg.layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 8
        with patch.multiple(
            q,
            causal_conv1d_fn=None,
            causal_conv1d_update=None,
            chunk_gated_delta_rule=None,
            fused_recurrent_gated_delta_rule=None,
            FusedRMSNormGated=None,
        ):
            net = q.Qwen3_5ForCausalLM(cfg).eval()
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=net.model),
            device=net.device,
            lm_head=net.lm_head,
            get_input_embeddings=net.get_input_embeddings,
        )

        def part(n, t):
            ids = torch.randint(0, 64, (1, n))
            return net.model.embed_tokens(ids), positions(ids, t)

        n = 56
        frames = [part(FRAME, SINK + i * FRAME) for i in range(n)]
        study = le.Study(model, Tokens(), part(3, 0), 182, 7)
        target = set(range(3, 8451))
        full = study.ingest_phase(frames, "deltas", target)
        batch, router, attn = full[:3]
        source = {
            "hot": router.h.hot,
            "records": [
                {
                    "target_hash": digest(target),
                    "target_gaps": encode_target(target),
                    "modes": {"Eself-D": {"prediction": "A"}},
                    "probe": "A",
                }
            ],
        }
        ids = list(range(8451))
        ref, total, _ = materialize(batch.cache, router, ids, net.device)
        mixed, half, _ = le.restore(batch, router, ids, 1)
        self.assertGreater(total, 0)
        self.assertEqual(total, half * 8)
        for name in ("keys", "values"):
            self.assertTrue(
                torch.equal(
                    getattr(mixed.layers[3], name), getattr(batch.cache.layers[3], name)
                )
            )
            self.assertTrue(
                torch.equal(
                    getattr(mixed.layers[31], name), getattr(ref.layers[31], name)
                )
            )
        question = item(n, 4)
        offset = int(frames[-1][1].max()) + 1
        probe = study.probe(question["prompt"], offset)
        expected = study.predict(ref, probe)
        # Independent per-token decode verifies the mixed-length causal mask.
        for i in range(probe[0].size(1)):
            with le.suffix_masks(attn, 1, len(ids) + i):
                pred = study.predict(
                    mixed, (probe[0][:, i : i + 1], probe[1][..., i : i + 1])
                )
        with patch.object(study, "ingest_phase", return_value=full):
            d = study.replay(frames, [question], source, [8, 6, 4, 3, 2, 1, 0])
        m = d["records"][0]["modes"]
        self.assertEqual(m["8"]["logits"], expected["logits"])
        self.assertEqual(m["1"]["lengths"], [SMALL] * 7 + [8451])
        torch.testing.assert_close(
            torch.tensor(m["1"]["logits"]),
            torch.tensor(pred["logits"]),
            atol=2e-5,
            rtol=2e-5,
        )
        self.assertEqual(m["0"]["h2d_bytes"], 0)

    def test_report(self):
        import json
        import tempfile
        from pathlib import Path

        import lvbench_layers as cli
        import lvbench_layers_report as report

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "videos").mkdir()
            items = [[item(n, 4)] for n in (301, 302)]
            items[1][0]["video"] = "clip2"
            args = SimpleNamespace(reference=root, model="tiny")
            cfg = cli.joint.manifest(args, items)
            (root / "manifest.json").write_text(json.dumps(cfg))
            cfg, _ = cli.manifest(args, items)
            (root / "manifest.json").write_text(json.dumps(cfg))
            for g in items:
                modes = {
                    str(k): {
                        "lengths": [SMALL] * (8 - k) + [8451] * k,
                        "h2d_bytes": 4096 * k,
                        "prepare_ms": 1.0,
                        "h2d_ms": 0.5,
                        "forward_ms": 1.0,
                        "answer_ms": 2.0,
                        "prediction": "A" if k == 8 else "B",
                    }
                    for k in cli.COUNTS
                }
                record = dict(**g[0], modes=modes, previous="A", probe="B", cold=1)
                data = {
                    "records": [record],
                    "fingerprint": cfg["fingerprint"],
                    "layers": report.LAYERS,
                    "seconds": 2,
                    "decode_seconds": 1,
                    "peak": 0,
                    "selected_bytes": 32768,
                    "changed": 0,
                }
                (root / "videos" / (record["video"] + ".json")).write_text(
                    json.dumps(data)
                )
            report.report(root)
            result = json.loads((root / "report.json").read_text())
            self.assertEqual(result["paired"]["8->4"]["losses"], 2)
            self.assertEqual(result["methods"]["4"]["layers"], [19, 23, 27, 31])
            modes["4"]["h2d_bytes"] = 0
            with self.assertRaises(ValueError):
                cli.validate(data, cfg, cfg["groups"][1])
