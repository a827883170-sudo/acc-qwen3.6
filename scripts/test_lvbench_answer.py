"""CPU regressions for the fixed-history answer sweep."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from lvbench_answer_eval import AnswerExperiment, Views
from lvbench_answer_report import ARMS, STUDY, contrast, report, validate
from lvbench_eval import LVExperiment
from test_history import Tokens
from test_ovos import item

from repro.run import positions, tiny


def snapshot(cache):
    tensors = []
    for layer in cache.layers:
        if hasattr(layer, "keys"):
            tensors.extend([layer.keys, layer.values])
        if hasattr(layer, "recurrent_states"):
            tensors.extend(layer.conv_states.values())
            tensors.extend(layer.recurrent_states.values())
    return [t.clone() for t in tensors]


class TestAnswerViews(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        net = tiny()
        self.model = SimpleNamespace(
            model=SimpleNamespace(language_model=net.model),
            device=net.device,
            lm_head=net.lm_head,
            get_input_embeddings=net.get_input_embeddings,
        )
        self.frames = []
        for i in range(162):
            ids = torch.randint(0, 64, (1, 2))
            self.frames.append(
                (net.model.embed_tokens(ids).detach(), positions(ids, 2 * i))
            )
        self.prefix = self.frames.pop(0)
        self.exp = AnswerExperiment(self.model, Tokens(), self.prefix, 2, 7)

    @torch.inference_mode()
    def test_anchors_and_report(self):
        args = SimpleNamespace(
            short=182, budgets=[182], topk=3, seed=7, protected=5, margin=0.01
        )
        old = LVExperiment(self.model, Tokens(), self.prefix, 2, args)
        for length in (160, 161):
            frames = self.frames[:length]
            first = item(length, 4)
            alt = dict(
                first,
                question_id="other",
                evidence=[4, 16],
                gap=length - 16,
                answer="B",
            )
            items = [first, alt]
            before = old.replay(frames, items)
            frozen = {
                r["question_id"]: r["modes"]["oracle"]["blocks"]
                for r in before["records"]
            }
            data = self.exp.replay(frames, items, frozen)
            self.assertLess(data["archive_bytes"], before["archive_bytes"])
            ref = {}
            for prev, r in zip(before["records"], data["records"], strict=True):
                for key, oldkey in [("A0", "deltas"), ("A1", "oracle")]:
                    for field in (
                        "logits",
                        "prediction",
                        "blocks",
                        "added",
                        "restored",
                        "bytes",
                        "lost",
                        "after",
                    ):
                        self.assertEqual(
                            r["modes"][key][field], prev["modes"][oldkey][field]
                        )
                for key, (frames_n, oracle) in ARMS.items():
                    m = r["modes"][key]
                    self.assertEqual(m["past_tokens"], 2 + 2 * frames_n)
                    self.assertEqual(
                        m["blocks"], frozen[r["question_id"]] if oracle else []
                    )
                    self.assertEqual(
                        m["bytes"], r["modes"]["A1"]["bytes"] if oracle else 0
                    )
                ref[r["question_id"]] = dict(
                    r["modes"]["A1"],
                    A0=r["modes"]["A0"]["prediction"],
                    A1=r["modes"]["A1"]["prediction"],
                    answer=r["answer"],
                    evidence=r["evidence"],
                )
            group = {"reference": ref, "ids": list(ref), "video": "clip", "at": length}
            data.update(fingerprint="a", peak_bytes=1, seconds=2)
            cfg = {
                "study": STUDY,
                "fingerprint": "a",
                "groups": [group],
                "tokens": 2,
                "sink": 2,
                "seed": 7,
            }
            validate(data, cfg, group)
            with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
                out = Path(d)
                (out / "videos").mkdir()
                (out / "videos/clip.json").write_text(json.dumps(data))
                (out / "manifest.json").write_text(
                    json.dumps(
                        dict(cfg, groups=[group, {"video": "missing", "ids": ["x"]}])
                    )
                )
                self.assertFalse(report(out)["complete"])
                self.assertFalse((out / "report.txt").exists())
                (out / "manifest.json").write_text(json.dumps(cfg))
                payload = report(out)
                self.assertTrue(payload["complete"])
                self.assertFalse(any(payload["reference_drift"].values()))
                self.assertIn("A1→A4", payload["paired"])
                self.assertIn("A0→A7", payload["paired"])
            bad = copy.deepcopy(data)
            bad["records"][0]["modes"]["A4"]["restored"] += 1
            with self.assertRaises(ValueError):
                validate(bad, cfg, group)

    @torch.inference_mode()
    def test_isolation_and_physical_order(self):
        batch = self.exp.ingest(self.frames, range(80))
        h = batch.histories[0]
        views = Views(h, 2, 2)
        original = snapshot(batch.cache)
        hot = h.hot.copy()
        # Select a partially resident event if possible, including the odd-frame tail boundary.
        chosen = sorted(
            range(80),
            key=lambda j: abs(
                sum(i in h.location for i in range(2 + 4 * j, 6 + 4 * j)) - 2
            ),
        )[:3]
        self.assertTrue(
            any(
                0 < sum(i in h.location for i in range(2 + 4 * j, 6 + 4 * j)) < 4
                for j in chosen
            )
        )
        row = item(161, 4)
        a = self.exp.answer(batch, views, row, 324, chosen, 0)
        b = self.exp.answer(batch, views, row, 324, chosen, 3)
        self.assertNotEqual(a["order"], b["order"])
        for name, (frames, oracle) in ARMS.items():
            self.assertEqual(a["modes"][name]["logits"], b["modes"][name]["logits"])
            ids = views.select(frames, chosen if oracle else [])
            self.assertEqual(ids, sorted(set(ids)))
            self.assertEqual(ids[-10:], list(range(h.clock - 10, h.clock)))
            self.assertEqual(ids[:2], [0, 1])
            branch, n, _ = views.branch(batch.cache, ids, self.model.device)
            self.assertEqual(n, len(set(ids) - set(hot)))
            # Compare with an explicit per-row absolute-position reconstruction.
            for src, dst in zip(batch.cache.layers, branch.layers, strict=True):
                if not hasattr(src, "keys"):
                    continue
                for k, field in enumerate(("keys", "values")):

                    def read(i, src=src, k=k, field=field):
                        if i in views.hot:
                            return getattr(src, field)[0, :, views.hot[i]]
                        page, index = h.location[i]
                        return h.pages[page][index, 0, k]

                    torch.testing.assert_close(
                        getattr(dst, field)[0],
                        torch.stack([read(i) for i in ids], dim=1),
                        rtol=0,
                        atol=0,
                    )
        for x, y in zip(original, snapshot(batch.cache), strict=True):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(hot, h.hot)

    def test_cluster_weighting(self):
        rows = [
            {
                "video": v,
                "answer": "A",
                "modes": {"A1": {"prediction": "B"}, "A4": {"prediction": p}},
            }
            for v, p in [("clip", "A"), ("clip", "A"), ("other", "B")]
        ]
        c = contrast(rows, ["A4"], ["A1"], 7)
        self.assertEqual(c["wins"], 2)
        self.assertEqual(c["ci95"], [0.0, 100.0])
        self.assertAlmostEqual(c["delta_pp"], 200 / 3)
