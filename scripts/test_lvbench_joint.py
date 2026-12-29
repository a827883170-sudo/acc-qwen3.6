"""Fixed-budget joint retrieval and isolation checks, no videos or GPU needed."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lvbench_joint as cli
import numpy as np
import torch
from lvbench_joint_eval import Study, joint_view, state
from lvbench_p12_policy import FRAME, SINK
from lvbench_spatial import plan
from test_history import Tokens
from test_ovos import item

from repro.run import positions, tiny


class JointTests(unittest.TestCase):
    def test_fragment_and_overlap(self):
        prefix = np.arange(SINK)
        order = np.tile(np.arange(30), (192, 1))
        target, _ = plan(prefix, SINK, list(range(96)), order, 44)
        core, _ = plan(prefix, SINK, list(range(96)), order, 20)
        # The extra hot frame has only two image rows and its boundaries.
        start = SINK + 192 * FRAME
        extra = [start, start + 1, start + 2, start + 181]
        hot = target[:10] + extra
        pre = torch.zeros((len(hot), 2))
        bank = torch.zeros((96, 2, 30, 2))
        query = torch.tensor([[1.0, 0.0]])
        scores = np.zeros(97, dtype=np.float32)
        pre[-3:-1, 0] = 1
        chosen = joint_view(hot, pre, bank, query, scores, target, core)
        self.assertEqual(sorted(set(chosen)), chosen)
        self.assertTrue(set(core + extra) <= set(chosen) <= set(target + hot))
        self.assertEqual(len(chosen), 8451)
        self.assertEqual(
            joint_view(hot, pre, bank, -query, scores, target, core), target
        )

    @torch.inference_mode()
    def test_online_replay_and_next_append(self):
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
        study = Study(model, Tokens(), buf(SINK, 0), FRAME, 7)
        q = item(n, 4)
        stream, keys, bank, pre = study.ingest(frames)
        batch = stream[0]
        control = batch.subset([0], fork_history=True)
        # P1-3A's original self-retrieval, including a final odd frame.
        _, target, blocks, _, _ = study.retrieve_self(
            stream, keys[: len(bank)], bank, q, int(frames[-1][1].max()) + 1
        )
        with patch.object(study, "ingest", return_value=(stream, keys, bank, pre)):
            d = study.replay(frames, [q])
        r = d["records"][0]
        self.assertEqual(r["blocks"], blocks)
        from lvbench_p13a_views import decode_target

        self.assertEqual(decode_target(r, batch.histories[0].clock), target)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            args = SimpleNamespace(model="tiny", out=root)
            cfg = cli.manifest(args, [[q]])
            d.update(fingerprint=cfg["fingerprint"], seconds=1, decode_seconds=1)
            (root / "videos").mkdir()
            (root / "videos/clip.json").write_text(json.dumps(d))
            (root / "manifest.json").write_text(json.dumps(cfg))
            cli.run(args, [[q]], {}, cfg)
            out = json.loads((root / "report.json").read_text())
            self.assertTrue(out["complete"])
            self.assertEqual(out["methods"]["joint"]["rows"], 8451)
            r["modes"]["joint"]["view_hash"] = "wrong"
            with self.assertRaises(ValueError):
                cli.validate(d, cfg, cfg["groups"][0])
        more = buf(2 * FRAME, SINK + n * FRAME)
        batch.append([more])
        control.append([more])
        before, a = state(control)
        after, b = state(batch)
        self.assertEqual(before, after)
        for x, y in zip(a, b, strict=True):
            self.assertTrue(torch.equal(x, y))
        self.assertTrue(
            torch.equal(batch.histories[0].pages[-1], control.histories[0].pages[-1])
        )
