"""Experiment A: private, nested attention views of a single frozen W90 trajectory."""

import copy
import hashlib
import time
from collections import defaultdict
from itertools import islice
from types import SimpleNamespace

import torch
from deltas_events import EventBatch, History
from history_memory import Experiment, join
from lvbench_answer_report import ARMS
from ovos_study import audit, evidence_span, target


class ReplayHistory(History):
    """Offline only. Keep just the evicted rows requested by the frozen W90 block lists."""

    def __init__(self, sink, tokens, blocks):
        super().__init__(sink)
        self.sink = sink
        self.width = 2 * tokens
        self.blocks = set(blocks)

    def archive(self, keep, drop, page):
        # EventBatch already copied the page to the host. This filter affects neither
        # the DeltaS eviction decision nor the stream's GPU cache.
        wanted = [
            j
            for j, i in enumerate(drop)
            if (self.hot[i] - self.sink) // self.width in self.blocks
        ]
        retained = page if len(wanted) == len(drop) else page[wanted]
        super().archive(keep, [drop[j] for j in wanted], retained)


class Views:
    """One resident priority order. Pin the same protected rows at every budget."""

    def __init__(self, h, sink, tokens):
        self.h = h
        self.sink = sink
        self.tokens = tokens
        self.hot = {i: p for p, i in enumerate(h.hot)}
        self.pinned = set(range(sink)) | set(range(h.clock - 5 * tokens, h.clock))
        if (
            len(h.hot) != sink + 90 * tokens
            or h.hot != sorted(self.hot)
            or not self.pinned <= self.hot.keys()
        ):
            raise ValueError("Invalid W90 resident cache or unprotected tail")
        self.order = [
            i for _, i in sorted(zip(h.priority, h.hot, strict=True), reverse=True)
        ]

    def select(self, frames, blocks):
        if frames == 90 and not blocks:
            return self.h.hot
        keep = self.pinned.copy()
        for j in blocks:
            e = self.h.events[j]
            if (
                e.stop - e.start != 2 * self.tokens
                or e.start != self.sink + 2 * j * self.tokens
            ):
                raise ValueError("Expected a complete two-frame block")
            keep.update(range(e.start, e.stop))
        remaining = self.sink + frames * self.tokens - len(keep)
        if remaining < 0:
            raise ValueError("Protected rows exceed the answer budget")
        keep.update(islice((i for i in self.order if i not in keep), remaining))
        if len(keep) != self.sink + frames * self.tokens:
            raise ValueError("Incorrect answer capacity")
        return sorted(keep)

    def branch(self, cache, ids, device):
        """Gather directly to the requested length; never concatenate a full hot+cold cache."""
        cold = defaultdict(list)
        indices = []
        for dest, token in enumerate(ids):
            if token in self.hot:
                indices.append(self.hot[token])
            else:
                page, offset = self.h.location[token]
                cold[page].append((dest, offset))
                indices.append(0)  # overwritten below
        gather = torch.tensor(indices, device=device)
        destinations, pages = [], []
        for page, entries in cold.items():
            positions, offsets = zip(*entries)
            destinations.extend(positions)
            pages.append(self.h.pages[page][list(offsets)])
        transfer = 0
        if pages:
            payload = torch.cat(pages).to(device)
            scatter = torch.tensor(destinations, device=device)
            transfer = payload.numel() * payload.element_size()

        out = copy.copy(cache)
        out.layers = []
        full = 0
        for src in cache.layers:
            layer = copy.copy(src)
            if hasattr(src, "keys"):
                for kv, attr in enumerate(("keys", "values")):
                    x = getattr(src, attr)
                    if x.size(0) != 1 or x.size(2) != len(self.hot):
                        raise ValueError("Unexpected resident tensor shape")
                    selected = x.index_select(2, gather)
                    if pages:
                        updates = payload[:, full, kv].transpose(0, 1).unsqueeze(0)
                        selected.index_copy_(2, scatter, updates)
                    setattr(layer, attr, selected)
                full += 1
            if hasattr(src, "recurrent_states"):
                # The decoder updates these in-place even for a read-only question.
                for attr in ("conv_states", "recurrent_states"):
                    setattr(
                        layer,
                        attr,
                        {k: v.clone() for k, v in getattr(src, attr).items()},
                    )
            out.layers.append(layer)
        if (
            not full
            or (pages and payload.size(1) != full)
            or out.get_seq_length() != len(ids)
        ):
            raise ValueError("Hybrid cache length/layout mismatch")
        return out, len(destinations), transfer


def check_views(views, blocks, selected):
    h = views.h
    if selected["A1"] != target(h, blocks, views.sink, 5 * views.tokens):
        raise ValueError("A1 changed the original W90 Oracle packing rule")
    for chain in (("A0", "A5", "A6", "A7"), ("A1", "A2", "A3", "A4")):
        prev = set(selected[chain[0]])
        for key in chain[1:]:
            current = set(selected[key])
            if not views.pinned <= current < prev:
                raise ValueError("Answer views are not nested")
            prev = current
    pinned_blocks = {
        i for j in blocks for i in range(h.events[j].start, h.events[j].stop)
    }
    if not pinned_blocks.issubset(selected["A4"]):
        raise ValueError("Incomplete Oracle block")


class AnswerExperiment(Experiment):
    def __init__(self, model, tok, prefix, tokens, seed):
        # Logical sizes scale with tokens/frame for the tiny regression tests.
        resident = prefix[0].size(1) + tokens * 90
        args = SimpleNamespace(budgets=[resident], short=resident, seed=seed, topk=3)
        super().__init__(model, tok, prefix, tokens, args)

    def ingest(self, frames, blocks):
        args = SimpleNamespace(
            sink=self.sink,
            budget=self.short,
            buckets=4,
            recent=5 * self.tokens,
            event_blocks=1,
        )
        batch = EventBatch(self.model, [self.prefix], args)
        h = ReplayHistory(self.sink, self.tokens, blocks)
        batch.histories = [h]
        h.rng.seed(self.seed)
        last = time.monotonic()
        for i in range(0, len(frames), 2):
            batch.append([join(frames[i : i + 2])])
            if time.monotonic() - last >= 30:
                print(
                    f"  W90 {min(i + 2, len(frames))}/{len(frames)} frames, retained CPU KV {h.bytes / 2**20:.1f} MiB"
                )
                last = time.monotonic()
        if h.clock != self.sink + self.tokens * len(frames):
            raise ValueError("Unexpected frame/token count")
        return batch

    def answer(self, batch, views, item, offset, blocks, rotation):
        h = batch.histories[0]
        span = evidence_span(item, self.tokens, self.sink)
        modes, selections = {}, {}
        names = list(ARMS)
        shift = rotation % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            frames, oracle = ARMS[name]
            chosen = blocks if oracle else []
            device = self.model.device
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            ids = views.select(frames, chosen)
            probe = self.probe(item["prompt"], offset)
            cache, n, size = views.branch(batch.cache, ids, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ready = time.perf_counter()
            # The CPU readback of logits synchronizes the forward.
            pred = self.predict(cache, probe)
            stop = time.perf_counter()
            del cache
            selections[name] = ids
            modes[name] = dict(
                **pred,
                blocks=chosen,
                restored=n,
                bytes=size,
                past_tokens=len(ids),
                query_ms=1000 * (stop - start),
                prepare_ms=1000 * (ready - start),
                forward_ms=1000 * (stop - ready),
                **audit(h.hot, ids, span),
            )
        check_views(views, blocks, selections)
        return dict(
            **item,
            window=90,
            expired=item["at"] - 90,
            offset=offset,
            order=order,
            modes=modes,
        )

    def replay(self, frames, items, frozen):
        if not items or any(
            q["video"] != items[0]["video"] or q["at"] != len(frames) for q in items
        ):
            raise ValueError("Expected one end-of-video trajectory")
        blocks = {j for q in items for j in frozen[q["question_id"]]}
        start = time.perf_counter()
        batch = self.ingest(frames, blocks)
        h = batch.histories[0]
        views = Views(h, self.sink, self.tokens)
        offset = int(frames[-1][1].max()) + 1
        ingest = time.perf_counter() - start
        print(f"  {len(items)} questions × 8 views, CPU KV {h.bytes / 2**20:.1f} MiB")
        kv_row_bytes = sum(
            x[0, :, 0].numel() * x.element_size()
            for layer in batch.cache.layers
            if hasattr(layer, "keys")
            for x in (layer.keys, layer.values)
        )
        rotation = int.from_bytes(
            hashlib.sha256(items[0]["video"].encode()).digest()[:2], "big"
        )
        rows = [
            self.answer(batch, views, q, offset, frozen[q["question_id"]], rotation + i)
            for i, q in enumerate(items)
        ]
        return {
            "records": rows,
            "sink": self.sink,
            "kv_row_bytes": kv_row_bytes,
            "ingest_s": ingest,
            "archive_bytes": h.bytes,
        }
