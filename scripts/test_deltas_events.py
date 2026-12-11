import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import event_stream as runner
import torch
from deltas_events import Event, EventBatch, History
from deltas_stream import Stream

from repro.run import positions, tiny


class EventTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.net = tiny()
        self.model = SimpleNamespace(
            model=SimpleNamespace(language_model=self.net.model),
            device=self.net.device,
            lm_head=self.net.lm_head,
            parameters=self.net.parameters,
            get_input_embeddings=self.net.get_input_embeddings,
        )
        self.args = SimpleNamespace(
            budget=12,
            sink=2,
            recent=2,
            buckets=2,
            event_blocks=2,
            event_cos=-1,
            topk=2,
            archive_gib=1,
        )

    def part(self, clock, seed, n=2):
        rng = torch.Generator().manual_seed(seed)
        ids = torch.randint(0, 64, (1, n), generator=rng)
        return self.net.model.embed_tokens(ids), positions(ids, clock)

    def test_question_changes_event_selection(self):
        h = History(2)
        h.hot = [0, 1, 4, 8, 9, 10, 11, 15]
        h.priority = [(float(i), i) for i in h.hot]
        h.events = [
            Event(2, 6, 1, torch.tensor([1.0, 0.0])),
            Event(6, 10, 1, torch.tensor([0.0, 1.0])),
        ]
        h.location = {i: (0, 0) for i in (2, 3, 5, 6, 7)}
        h.pages = [None]
        args = SimpleNamespace(budget=8, sink=2, recent=2, topk=1)
        for query, start in (([1.0, 0.0], 2), ([0.0, 1.0], 6)):
            ids, events = h.plan(torch.tensor(query), args)
            self.assertEqual([e["start"] for e in events], [start])
            self.assertEqual(ids, sorted({0, 1, 11, 15, *range(start, start + 4)}))
        args.budget = 6
        self.assertEqual(h.plan(torch.tensor([1.0, 0.0]), args), (h.hot, []))

    @torch.inference_mode()
    def test_multistream_matches_serial_and_archived_kv_oracle(self):
        prefixes = [self.part(0, k) for k in (1000, 2000)]
        batch = EventBatch(self.model, prefixes, self.args)
        refs = [Stream(self.model, p, self.args, "deltas") for p in prefixes]
        originals = [[], []]
        for j, ref in enumerate(refs):
            layer = ref.cache.layers[1]
            originals[j].append(torch.stack((layer.keys, layer.values)))
            old_forward = ref.forward

            def record(part, cache, original=old_forward, log=originals[j]):
                output = original(part, cache)
                layer = output.past_key_values.layers[1]
                n = part[0].size(1)
                log.append(torch.stack((layer.keys[:, :, -n:], layer.values[:, :, -n:])))
                return output

            ref.forward = record
        for i in range(1, 17):
            parts = [self.part(2 * i, i + j * 300) for j in range(2)]
            batch.append(parts)
            for j, ref in enumerate(refs):
                ref.append(parts[j])
                h = batch.histories[j]
                self.assertEqual(h.times, ref.times)
                self.assertEqual(set(h.location).intersection(h.hot), set())
                self.assertEqual(sorted([*h.location, *h.hot]), list(range(h.clock)))
                self.assertEqual(len(h.hot), min(h.clock, self.args.budget))
                torch.testing.assert_close(
                    batch.cache.layers[1].keys[j : j + 1], ref.cache.layers[1].keys
                )
                torch.testing.assert_close(
                    batch.cache.layers[0].recurrent_states[0][j : j + 1],
                    ref.cache.layers[0].recurrent_states[0],
                )
        for j, ref in enumerate(refs):
            h = batch.histories[j]
            oracle = torch.cat(originals[j], dim=-2)
            query = h.events[0].key_sum
            ids, chosen = h.plan(query, self.args)
            self.assertTrue(chosen)
            branch = batch.subset([j])
            n, b = h.materialize(branch.cache, ids)
            self.assertGreater(n, 0)
            self.assertEqual(b, n * oracle[..., 0, :].numel() * oracle.element_size())
            actual = branch.cache.layers[1]
            torch.testing.assert_close(
                torch.stack((actual.keys, actual.values)), oracle[..., ids, :]
            )
            for token, (page, off) in h.location.items():
                torch.testing.assert_close(h.pages[page][off, 0], oracle[:, 0, :, token, :])
            probe = self.part(h.clock, 99, 3)
            hot, retrieved, audit = batch.answer(j, probe, 2)
            torch.testing.assert_close(hot, ref.answer(probe))
            self.assertTrue(audit["restored_tokens"])
            self.assertTrue(retrieved.isfinite().all())
            # Repeated/interleaved questions must have no write-through to video history.
            torch.testing.assert_close(retrieved, batch.answer(j, probe, 2)[1])
            fork = batch.subset([j], fork_history=True)
            fork.append([self.part(h.clock, 60, 1)])
            self.assertEqual(fork.histories[0].clock, h.clock + 1)
            torch.testing.assert_close(hot, batch.answer(j, probe, 2)[0])
        self.args.topk = 0
        base, off, audit = batch.answer(0, probe, 3)
        self.assertTrue(torch.equal(base, off))
        self.assertEqual(audit["restored_tokens"], 0)

    def test_restore_bitwise_across_layers_and_pages(self):
        h = History(0)
        n, layers, heads, dim = 12, 3, 2, 8
        original = torch.randn(n, layers, 2, heads, dim).bfloat16()
        h.hot = [0, 3, 6, 9, 11]
        for ids in ([1, 5, 8], [2, 4, 7, 10]):
            h.location.update({token: (len(h.pages), j) for j, token in enumerate(ids)})
            h.pages.append(original[ids])
        cache = SimpleNamespace(
            layers=[
                SimpleNamespace(
                    keys=original[h.hot, layer, 0].transpose(0, 1)[None],
                    values=original[h.hot, layer, 1].transpose(0, 1)[None],
                )
                for layer in range(layers)
            ]
        )
        target = [0, 1, 2, 7, 11]
        restored, size = h.materialize(cache, target)
        self.assertEqual((restored, size), (3, 3 * original[0].numel() * 2))
        for i, layer in enumerate(cache.layers):
            self.assertTrue(torch.equal(layer.keys[0].transpose(0, 1), original[target, i, 0]))
            self.assertTrue(torch.equal(layer.values[0].transpose(0, 1), original[target, i, 1]))

    @torch.inference_mode()
    def test_capacity_exercises_swaps_and_host_limit(self):
        import json
        from contextlib import ExitStack

        x, p = self.part(0, 3)
        fixture = SimpleNamespace(
            prefix=self.part(0, 1),
            cached=x,
            pos=p,
            offset=lambda i: 2 * i + 2,
            query_emb=x,
            query_ids=torch.tensor([[1, 2]]),
            encode=lambda: x,
        )
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            self.args.out = Path(tmp)
            self.args.max_streams = 3
            self.args.history_blocks = 14
            self.args.rounds = 2
            self.args.query_every = 1
            self.args.fps = 1
            self.args.query_slo_ms = 2000
            # Budget permits two complete archives. Third trial must be rejected.
            need = runner.archive_requirement(self.model, self.args, [34])
            self.args.archive_gib = 2.5 * need / 2**30
            stack.enter_context(patch.object(runner, "Fixture", return_value=fixture))
            for name in (
                "max_memory_allocated",
                "max_memory_reserved",
                "reset_peak_memory_stats",
                "synchronize",
            ):
                stack.enter_context(patch.object(torch.cuda, name, return_value=0))
            runner.capacity(self.model, None, None, self.args, {})
            report = json.loads((Path(tmp) / "capacity.json").read_text())
            self.assertTrue(report["complete"])
            self.assertEqual(report["max_tested_fit"], 2)
            self.assertIn(report["recommended_offline_batch"], (1, 2))
            self.assertEqual(report["trials"][0]["throughput_vs_batch1"], 1)
            self.assertTrue(
                all(r["restored_tokens"]["p50"] > 0 for r in report["trials"] if r["fit"])
            )
            self.assertIn("archive needs", report["trials"][-1]["reason"])

    @torch.inference_mode()
    def test_odd_and_even_schedules_with_ragged_batch(self):
        class Tok:
            def encode(self, text, **kw):
                # Single-token letter answers; deterministic multi-token prompts.
                ids = [ord(text) - 64] if text in "ABCD" and len(text) == 1 else [6, 7, 8, 9]
                return torch.tensor([ids]) if kw.get("return_tensors") else ids

        with tempfile.TemporaryDirectory() as folder:
            self.args.out = Path(folder)
            sessions = []
            for j, end in enumerate((11, 14, 16)):
                video = Path(folder) / f"{j}.mp4"
                video.touch()
                rows = [
                    {
                        "id": f"{j}-{at}",
                        "at": at,
                        "prompt": "Question?\nA. option",
                        "answer": "A",
                        "video": str(video),
                        "task": "QA",
                    }
                    for at in (1, 7, end)
                ]
                frames = [self.part(2 + i * 2, i + j * 200) for i in range(end)]
                sessions.append((self.part(0, j), frames, rows, []))
            members = [(j, s[2]) for j, s in enumerate(sessions)]
            with (
                patch.object(runner, "decode_session", side_effect=sessions),
                patch.object(torch.cuda, "synchronize"),
            ):
                runner.cohort(self.model, Tok(), None, members, self.args)
            import json

            for j, (_, frames, items, _) in enumerate(sessions):
                data = json.loads((Path(folder) / f"{j:04d}.json").read_text())
                self.assertEqual([r["at"] for r in data["records"]], [1, 7, len(frames)])
                self.assertEqual(data["records"][0]["retrieval"]["events"], [])
                for row in data["records"]:
                    length = 2 + 2 * row["at"]
                    memory = row["retrieval"]
                    self.assertTrue(all(e["stop"] <= length for e in memory["events"]))
                    self.assertEqual(
                        memory["archive_kv_bytes"],
                        runner.archive_requirement(self.model, self.args, [length]),
                    )
                # Compare each row against a fresh single-video run, including odd-frame evictions.
                self.args.out = Path(folder) / f"serial-{j}"
                self.args.out.mkdir()
                with (
                    patch.object(runner, "decode_session", return_value=sessions[j]),
                    patch.object(torch.cuda, "synchronize"),
                ):
                    runner.cohort(self.model, Tok(), None, [(j, items)], self.args)
                serial = json.loads((self.args.out / f"{j:04d}.json").read_text())["records"]
                for row, expected in zip(data["records"], serial):
                    for mode in ("deltas", "event"):
                        torch.testing.assert_close(
                            torch.tensor(row["modes"][mode]["option_logits"]),
                            torch.tensor(expected["modes"][mode]["option_logits"]),
                        )


if __name__ == "__main__":
    unittest.main()
