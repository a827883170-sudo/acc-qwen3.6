"""Offline controls must respect option IDs, query boundaries and paired cohorts."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from memory_probe import audit, evaluate, paired, probe, rotations, study, text_report
from ovos_study_report import MODES, SWEEP, WINDOWS, event_name
from test_history import Tokens
from test_ovos import item

from repro.run import tiny


def question(n=4):
    row = item(121, n)
    row["prompt"] = (
        "Question?\n"
        + "\n".join(f"({label}) {i}" for i, label in enumerate("ABCD"[:n]))
        + "\nAnswer"
    )
    row.update(answer="B", question_id=f"q{n}", expired=110)
    return row


class MemoryProbeTests(unittest.TestCase):
    def test_balance_and_content_mapping(self):
        def follow(prompt, count):
            line = next(s for s in prompt.splitlines() if s.endswith(" 1"))
            return {"prediction": line[1], "logits": [0] * count}

        for n in [2, 4]:
            r = question(n)
            versions = list(rotations(r))
            self.assertEqual(versions[0][0], r["prompt"])
            self.assertEqual(len(versions), n)
            x = probe(r, follow)
            self.assertEqual({s["original"] for s in x["runs"]}, {"B"})
            self.assertEqual({s["slot"] for s in x["runs"]}, set("ABCD"[:n]))
            self.assertEqual(versions, list(rotations({**r, "answer": "A"})))
        q = question()
        q["prompt"] = q["prompt"].replace("(A) 0", "(A) 1")
        self.assertTrue(probe(q, follow)["ambiguous_gold"])
        with self.assertRaises(ValueError):
            list(rotations({**q, "prompt": q["prompt"].replace("(B)", "(C)")}))

    def test_fixed_letter_question_weighting(self):
        def first(prompt, count):
            return {"prediction": "A", "logits": [0] * count}

        rows = [probe(question(n), first) for n in [2, 4]]
        self.assertIn("全部 n=2 0.00 37.50 0.00 0.00 100.00", text_report(rows))

    def test_paired_study_and_audit(self):
        r = item(121)
        r["prompt"] += "\nAnswer with one letter (A, B)."
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "manifest.json").write_text(
                json.dumps({"study": "ovos-deltas-v1", "ids": [["121"]]})
            )
            for budget, w in WINDOWS.items():
                branch = root / f"w{w}"
                branch.mkdir()
                modes = {}
                for name in set(MODES) | (
                    {event_name(k) for k in SWEEP} if w == 90 else set()
                ):
                    k = (
                        0
                        if name in ("deltas", "recent")
                        else int(name.split("_k")[-1])
                        if "_k" in name
                        else 3
                    )
                    win = name == "deltas_event"
                    modes[name] = {
                        "blocks": list(range(k)),
                        "before": 0,
                        "added": int(win),
                        "after": int(win),
                        "lost": 0,
                        "evidence_tokens": 2,
                        "restored": k,
                        "logits": [1, 0] if win else [0, 1],
                        "prediction": "A" if win else "B",
                        "frames": list(range(w)),
                    }
                data = {
                    "records": [dict(r, window=budget, expired=121 - w, modes=modes)]
                }
                path = branch / "0000.json"
                path.write_text(json.dumps(data))
            _, windows = study(root)
            self.assertIn("新增 1题 赢/输=1/0", "\n".join(audit(windows)))
            records = [
                probe(r, lambda prompt, n: {"prediction": "B", "logits": [0, 1]})
            ]
            self.assertIn("E +100.00 1/0", "\n".join(paired(windows, records, 7)))
            data["records"][0]["prompt"] += "changed"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                study(root)

    def test_real_tiny_reset_on_cpu(self):
        torch.manual_seed(3)
        net = tiny()
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=net.model),
            device=net.device,
            lm_head=net.lm_head,
            get_input_embeddings=net.get_input_embeddings,
        )
        with patch("deltas_stream.load", return_value=(model, Tokens(), None)):
            out = evaluate("test", [question(n) for n in [2, 4, 2]])
        self.assertEqual(out[0], out[-1])
        self.assertEqual([len(r["runs"][0]["logits"]) for r in out], [2, 4, 2])
