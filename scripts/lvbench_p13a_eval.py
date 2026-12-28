"""P1-3A. Cross the hot row mask, producing KV stream and final GDN state."""

import copy
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
from deltas_events import EventBatch
from deltas_events import History as BaseHistory
from history_memory import join
from lvbench_p0_eval import layer_scores
from lvbench_p0_report import combinations
from lvbench_p1_eval import region_means, spatial_order
from lvbench_p12_eval import History
from lvbench_p12_eval import Study as Parent
from lvbench_p12_policy import CAP, FRAME, SINK, SMALL, digest, protected
from lvbench_p13a_views import PREFIX, TAILS, encode_target, target_view
from lvbench_spatial import plan
from memory_index import capture, grouped
from memory_rank import best
from memory_route import sync
from ovos_study import evidence_span


def matched(hot, c, seed, qid):
    """Hold C and both masks' shared context fixed. Equalize only the exclusive rows."""
    shared = (hot["D"] & hot["R"]) | c
    unique = {s: sorted(hot[s] - shared) for s in "DR"}
    n = min(map(len, unique.values()))
    result = {"common": sorted(shared)}
    for s, x in unique.items():
        rng = random.Random(f"p13a:{seed}:{qid}:{s}")
        result[s] = sorted(shared.union(rng.sample(x, n)))
    if len(shared) + n > CAP or len(c) != 192 * 44:
        raise ValueError("Invalid target or answer budget")
    return result


class Native(History):
    """Keep all native KV until this stream has answered its own retrieval queries."""

    def archive(self, keep, drop, page):
        BaseHistory.archive(self, keep, drop, page)

    def shrink(self, wanted):
        pages = []
        loc = {}
        size = 0
        by_page = {}
        for token in sorted(wanted.difference(self.hot)):
            j, i = self.location[token]
            by_page.setdefault(j, []).append((token, i))
        for j in range(len(self.pages)):
            page, self.pages[j] = self.pages[j], None
            if j not in by_page:
                continue
            entries = by_page[j]
            x = page[[i for _, i in entries]]
            for i, (token, _) in enumerate(entries):
                loc[token] = (len(pages), i)
            pages.append(x)
            size += x.numel() * x.element_size()
        self.pages, self.location, self.bytes = pages, loc, size


def hybrid(streams, kv, state):
    # answer_view isolates all mutable state before the query. Select source layers
    # without writing to either stream. GDN includes the convolution history.
    batch = copy.copy(streams[kv][0])
    cache = copy.copy(batch.cache)
    other = streams[state][0].cache
    cache.layers = [
        a if hasattr(a, "keys") else b
        for a, b in zip(cache.layers, other.layers, strict=True)
    ]
    batch.cache = cache
    return batch


class Study(Parent):
    def native(self, frames, phase):
        args = SimpleNamespace(
            sink=SINK, budget=SMALL, recent=5 * FRAME, buckets=4, event_blocks=1
        )
        batch = EventBatch(self.model, [self.prefix], args)
        h = Native(phase, None)
        h.rng.seed(self.seed)
        batch.histories = [h]
        attn = [x.self_attn for x in self.lm.layers if hasattr(x, "self_attn")]
        last = time.monotonic()
        n = len(frames) // 2
        with capture([a.k_norm for a in attn]) as taps:
            for i in range(0, len(frames), 2):
                taps.clear()
                batch.append([join(frames[i : i + 2])])
                if i + 1 == len(frames):
                    break
                block = torch.stack(
                    [taps[j].float().mean(0).flatten() for j in range(len(attn))]
                )
                mid = taps[len(attn) // 2]
                if i == 0:
                    keys = block.new_empty((n, *block.shape))
                    bank = mid.new_empty((n, 2, 30, mid.shape[-2] * mid.shape[-1]))
                keys[i // 2].copy_(block)
                bank[i // 2].copy_(region_means(mid))
                if time.monotonic() - last > 30:
                    print(
                        f"  {phase} {i + 2}/{len(frames)} 帧 归档 {h.bytes / 2**30:.2f} GiB"
                    )
                    last = time.monotonic()
        if len(h.hot) != SMALL or len(h.location) + SMALL != SINK + len(frames) * FRAME:
            raise ValueError("Incomplete stream")
        occupied = np.bincount(
            (np.asarray(h.hot[SINK:]) - SINK) // (2 * FRAME), minlength=n
        )[:n]
        pool = np.flatnonzero(occupied < 2 * FRAME)
        if len(pool) < 96:
            raise ValueError("Fewer than 96 eligible blocks")
        router = SimpleNamespace(
            h=h, hot={x: j for j, x in enumerate(h.hot)}, pool=pool
        )
        return (batch, router, attn), keys, bank

    def retrieve_self(self, stream, keys, bank, item, offset):
        batch, router, attn = stream
        ix = combinations([a.layer_idx for a in attn])["multi"]
        mid = len(attn) // 2
        sync(self.model.device)
        start = time.perf_counter()
        length = len(self.tok.encode(item["stem"], add_special_tokens=False))
        probe = self.probe(item["prompt"], offset)
        if not 0 < length <= probe[0].size(1):
            raise ValueError("Invalid stem")
        with capture([a.q_norm for a in attn]) as taps:
            pred = self.predict(batch.subset([0]).cache, probe)
        _, z = layer_scores(keys, attn, taps, length, ix)
        scores = z.mean(0).cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite retrieval score")
        blocks = best(scores, router.pool)[:96].tolist()
        query = grouped(taps[mid][:length], attn[mid]).flatten(1)
        order = spatial_order(
            bank, blocks, query, "query", self.seed, item["question_id"]
        )
        ids, _ = plan(np.asarray(router.h.hot), SINK, blocks, order, 44)
        elapsed = (time.perf_counter() - start) * 1000
        c, _ = plan(np.arange(SINK), SINK, blocks, order, 44)
        return ids, set(c[SINK:]), blocks, pred["prediction"], elapsed

    def read(self, stream, item, offset, ids):
        batch, router, attn = stream
        v = self.answer_view(
            batch,
            router,
            attn,
            item["prompt"],
            offset,
            evidence_span(item, FRAME, SINK),
            None,
            ids,
        )
        v["view_hash"] = digest(ids)
        return v

    def replay(self, frames, items, ref, online):
        clock = SINK + FRAME * len(frames)
        offset = int(frames[-1][1].max()) + 1
        targets = [r["targets"][44] for r in ref["records"]]
        recent = set(range(SINK)) | set(range(clock - SMALL + SINK, clock))
        # Also retain the full last 40 frames from D, even when no longer resident.
        wanted = recent.union(*targets)
        streams = {}
        hot = {}
        rows = [
            dict(
                **q,
                modes={},
                own={},
                target_hash=digest(c),
                target_gaps=encode_target(c),
            )
            for q, c in zip(items, targets, strict=True)
        ]
        stats = {}
        peak = 0

        def mark_peak():
            nonlocal peak
            if self.model.device.type == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated(self.model.device))

        # D first. Recent's continuous mask is known without consulting D.
        for s, phase in (("D", "deltas"), ("R", "recent")):
            if self.model.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.model.device)
            start = time.perf_counter()
            if online:
                streams[s], keys, bank = self.native(frames, phase)
            else:
                streams[s] = self.ingest_phase(frames, phase, wanted)[:3]
            sync(self.model.device)
            mark_peak()
            h = streams[s][1].h
            stats[s] = {"ingest_s": time.perf_counter() - start, "archive": h.bytes}
            hot[s] = set(h.hot)
            if not protected(clock) <= hot[s] or (s == "R" and hot[s] != recent):
                raise ValueError("Bad resident set")
            wanted.update(hot[s])
            if online:
                for row in rows:
                    ids, c, blocks, pred, ms = self.retrieve_self(
                        streams[s], keys, bank, row, offset
                    )
                    mark_peak()
                    v = self.read(streams[s], row, offset, ids)
                    mark_peak()
                    v.update(query_ms=ms + v["answer_ms"], retrieval_ms=ms, probe=pred)
                    row["modes"][s + "self"] = v
                    row["own"][s] = {
                        "blocks": blocks,
                        "ids": c,
                        "target_gaps": encode_target(c),
                    }
                    # Own targets may be outside the frozen archive. Answer before shrink.
                    only = self.read(streams[s], row, offset, target_view(c, clock))
                    mark_peak()
                    only.update(retrieval_ms=ms, query_ms=ms + only["answer_ms"])
                    row["modes"]["Eself-" + s] = only
                del keys, bank
                h.shrink(wanted)
            print(
                f"  {phase} 接入完成 {stats[s]['ingest_s']:.1f}s，留存 {h.bytes / 2**20:.1f} MiB"
            )
        for j, (row, c) in enumerate(zip(rows, targets, strict=True)):
            masks = matched(hot, c, self.seed, row["question_id"])
            if online:
                a, b = row["own"]["R"], row["own"]["D"]
                row["block_overlap"] = len(set(a["blocks"]) & set(b["blocks"])) / 96
                row["target_overlap"] = len(a["ids"] & b["ids"]) / len(c)
                for own in (a, b):
                    selected = own.pop("ids")
                    own.update(
                        target_hash=digest(selected),
                        frozen_overlap=len(selected & c) / len(c),
                    )

            def answer(k, g, ids, row=row):
                value = self.read(
                    (hybrid(streams, k, g), *streams[k][1:]), row, offset, ids
                )
                mark_peak()
                return value

            evidence = target_view(c, clock)
            for s in "DR":
                row["modes"][s + "0"] = answer(s, s, sorted(hot[s]))
                row["modes"][s + "full"] = answer(s, s, sorted(hot[s] | c))
                row["modes"][s + "common"] = answer(s, s, masks["common"])
                for g in "DR":
                    for m in "DR":
                        row["modes"][s + g + m] = answer(s, g, masks[m])
                    row["modes"][f"E0-{s}{g}"] = answer(s, g, evidence)
                # Keep the original question position and the terminal GDN/conv states.
                row["modes"]["G0-" + s] = answer(s, s, PREFIX)
            for n in TAILS:
                ids = target_view(c, clock, n)
                for s in "DR":
                    row["modes"][f"T{n}-{s}"] = answer(s, s, ids)
            print(
                f"  {j + 1}/{len(rows)} {row['question_id']} · {len(row['modes'])} 分支"
            )
        return {
            "records": rows,
            "stats": stats,
            "peak_bytes": peak,
            "kv_row_bytes": sum(
                x[0, :, 0].numel() * x.element_size()
                for layer in streams["R"][0].cache.layers
                if hasattr(layer, "keys")
                for x in (layer.keys, layer.values)
            ),
            "hot": {s: sorted(hot[s]) for s in "DR"},
        }
