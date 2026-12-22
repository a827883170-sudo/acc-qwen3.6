"""CPU regressions for B1/B2/B3. Real hybrid model, no downloaded weights."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from lvbench_b_eval import Study
from lvbench_b_report import STUDY, report, rerank, validate
from lvbench_data import sha256
from lvbench_eval import LVExperiment
from memory_index import late
from memory_rank import route, shift_tail, shortlist
from memory_route import isolated, pack_page, unpack_page
from test_history import Tokens
from test_lvbench_answer import snapshot
from test_ovos import item

from repro.run import positions, q, tiny


class RetrievalTest(unittest.TestCase):
    def test_neutral_and_localized(self):
        cold = np.ones(220, dtype=int)
        cold[0] = 0
        signals = {n: np.zeros(220) for n in ("mean", "visual", "local")}
        signals["short"] = shortlist(signals, cold)
        signals["token"] = signals["head"] = np.zeros(96)
        order, p, k, _ = route(signals, cold)
        self.assertEqual(order[0], 1)
        self.assertEqual((k, p), (0, 1))
        for n in ("mean", "visual", "local"):
            signals[n][33] = 2
        signals["short"] = shortlist(signals, cold)
        order, p, k, _ = route(signals, cold)
        self.assertEqual(order[0], 33)
        self.assertEqual(k, 3)
        self.assertGreater(
            shift_tail(
                signals["local"], np.roll(signals["visual"], 40), np.arange(220), 33
            ),
            0.35,
        )
        with self.assertRaises(ValueError):
            route(signals, cold, [1, -1, 1])
        signals["short"][0] = 0
        with self.assertRaises(ValueError):
            route(signals, cold)

    def test_maxsim_and_grouping(self):
        torch.manual_seed(22)
        x = torch.randn(4, 9, 2, 8)
        queries = torch.randn(5, 6, 8)
        a, b = late(x, queries, 3)
        f = torch.nn.functional.cosine_similarity
        grouped = queries.view(5, 2, 3, 8).mean(2)
        expected = torch.stack(
            [
                f(block.flatten(1)[:, None], grouped.flatten(1)[None], dim=-1)
                .amax(0)
                .mean()
                for block in x
            ]
        )
        head = torch.stack(
            [
                f(block.repeat_interleave(3, dim=1)[:, None], queries[None], dim=-1)
                .amax(0)
                .mean()
                for block in x
            ]
        )
        torch.testing.assert_close(a, expected)
        torch.testing.assert_close(b, head)

    def test_int8_roundtrip(self):
        x = torch.randn(10, 8, 2, 4, 256)
        x[0] = 0
        packed = pack_page(x)
        self.assertEqual(packed.size(-1), 260)
        restored = unpack_page(packed, torch.float32)
        self.assertTrue(
            torch.all(
                (x - restored).abs() <= x.abs().amax(-1, keepdim=True) / 254 + 1e-6
            )
        )


def experiment(deep=False):
    torch.manual_seed(13)
    net = tiny()
    if deep:
        cfg = net.config
        cfg.num_hidden_layers = 8
        cfg.layer_types = ["linear_attention"] * 3 + [
            "full_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ]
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

    def buf(n, t):
        ids = torch.randint(0, 64, (1, n))
        return net.model.embed_tokens(ids), positions(ids, t)

    frames = [buf(4, 3 + i * 4) for i in range(161)]
    prefix = buf(3, 0)
    return Study(model, Tokens(), prefix, 4, 7), frames


class ReplayTest(unittest.TestCase):
    @torch.inference_mode()
    def test_gain_gate_and_resident_ranking(self):
        exp, frames = experiment()
        _, _, router = exp.ingest_index(frames, "native")
        order = router.pool
        for requested, width in enumerate((90, 44, 22, 11)):
            # Compare the fast planner with actual W90 gathers, including hot fragments.
            blocks = order[:requested].tolist()
            utility = np.linspace(0, 1, len(router.cold))
            utility[blocks] += 5
            with patch(
                "memory_route.route", return_value=(order, 0, requested, utility)
            ):
                choice, ids = router.choose({})
            self.assertEqual((choice["blocks"], choice["frames"]), (blocks, width))
            self.assertEqual(len(ids), exp.sink + width * exp.tokens)
            self.assertTrue(router.pinned.issubset(ids))
            self.assertEqual(ids, sorted(set(ids)))
            full = set(router.select(90, blocks))
            incoming = full - router.hot.keys()
            self.assertEqual(set(ids) - router.hot.keys(), incoming)
            if requested:

                def val(rows, utility=utility):
                    return np.mean(
                        [utility[(i - exp.sink) // (2 * exp.tokens)] for i in rows]
                    )

                self.assertAlmostEqual(
                    choice["gain"], val(incoming) - val(router.hot.keys() - full)
                )
        # No relative advantage over the victims, even with high retrieval confidence.
        with patch(
            "memory_route.route", return_value=(order, 0, 3, np.ones(len(router.cold)))
        ):
            choice, ids = router.choose({})
        self.assertEqual(choice["blocks"], [])
        self.assertIs(ids, router.h.hot)

    @torch.inference_mode()
    def test_single_pass_every_route(self):
        exp, frames = experiment(deep=True)
        r = item(len(frames), 4)
        offset = 3 + len(frames) * 4
        for codec in ("native", "int8"):
            batch, index, router = exp.ingest_index(frames, codec)
            before = snapshot(batch.cache)
            for k, w in enumerate((90, 44, 22, 11)):
                blocks = router.pool[:k].tolist()
                ids = router.select(w, blocks)
                decision = {"frames": w, "blocks": blocks, "gain": 1.0, "tail": 0.0}
                calls = []
                handles = [
                    layer.register_forward_hook(
                        lambda m, args, out, calls=calls: calls.append(m)
                    )
                    for layer in exp.lm.layers
                ]
                try:
                    with patch.object(router, "choose", return_value=(decision, ids)):
                        auto, actual, _ = exp.adaptive(
                            batch, index, router, r["prompt"], r["stem"], offset
                        )
                finally:
                    for hook in handles:
                        hook.remove()
                self.assertEqual(calls, list(exp.lm.layers))
                self.assertEqual(actual, ids)
                cache = isolated(batch.cache)
                router.fill(cache, ids, exp.model.device)
                base = exp.predict(cache, exp.probe(r["prompt"], offset))
                self.assertEqual(auto["logits"], base["logits"])
                if codec == "native":
                    legacy = batch.subset([0]).cache
                    if blocks:
                        router.h.materialize(legacy, ids)
                    self.assertEqual(
                        auto["logits"],
                        exp.predict(legacy, exp.probe(r["prompt"], offset))["logits"],
                    )
            for x, y in zip(before, snapshot(batch.cache), strict=True):
                self.assertTrue(torch.equal(x, y))

    @torch.inference_mode()
    def test_full_replay_and_report(self):
        exp, frames = experiment()
        q1 = item(161, 4)
        q2 = dict(q1, evidence=[6, 12], gap=149, answer="B", question_id="new")
        data, features = exp.replay_b(frames, [q1, q2], "native")
        a, b = data["records"]
        self.assertEqual(a["ranking"]["fusion"], b["ranking"]["fusion"])
        self.assertEqual(
            a["modes"]["adaptive"]["logits"], b["modes"]["adaptive"]["logits"]
        )
        self.assertEqual(
            a["modes"]["adaptive"]["blocks"], b["modes"]["adaptive"]["blocks"]
        )
        old = LVExperiment(
            exp.model,
            Tokens(),
            exp.prefix,
            4,
            SimpleNamespace(
                short=363, budgets=[363], topk=3, protected=5, seed=7, margin=0.01
            ),
        )
        oldrow = old.replay(frames, [q1])["records"][0]
        for name, ref in (
            ("mean90", "event"),
            ("random90", "random"),
            ("resident90", "deltas"),
            ("oracle90", "oracle"),
        ):
            for field in ("logits", "blocks", "restored", "added", "lost"):
                self.assertEqual(a["modes"][name][field], oldrow["modes"][ref][field])
        info = {"video": "clip", "at": 161, "ids": ["161", "new"]}
        cfg = {
            "fingerprint": "run",
            "groups": [info],
            "study": STUDY,
            "sink": 3,
            "tokens": 4,
            "seed": 7,
            "codec": "native",
        }
        data.update(seconds=3, peak_bytes=99, fingerprint="run")
        validate(data, cfg, info)
        bad = copy.deepcopy(data)
        bad["records"][0]["modes"]["matched"]["bytes"] += 1
        with self.assertRaises(ValueError):
            validate(bad, cfg, info)
        with tempfile.TemporaryDirectory() as t, redirect_stdout(io.StringIO()) as buf:
            root = Path(t)
            (root / "videos").mkdir()
            (root / "scores").mkdir()
            path = root / "scores/clip.npz"
            np.savez_compressed(path, **features)
            data.update(scores_sha256=sha256(path))
            (root / "videos/clip.json").write_text(json.dumps(data, allow_nan=False))
            (root / "manifest.json").write_text(json.dumps(cfg))
            summary = report(root)
            self.assertEqual(summary["questions"], 2)
            self.assertEqual(len(summary["methods"]), 23)
            self.assertTrue(summary["complete"])
            rerank(root, [0.5, 0.25, 0.25])
            self.assertIn("Δ+0.00", buf.getvalue())
            path.write_bytes(b"unrelated")
            with self.assertRaises(ValueError):
                rerank(root, [0, 1, 0])
