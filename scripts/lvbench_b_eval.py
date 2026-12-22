"""LVBench B1/B2/B3 on a shared W90 stream. No prior checkpoint or archived labels needed."""

import random
import time

import numpy as np
import torch
from lvbench_eval import similarities
from memory_index import capture
from memory_rank import WINDOWS, orders, recall
from memory_route import Memory, isolated, sync
from ovos_study import audit, evidence_span, oracle_blocks


class Study(Memory):
    def fixed(self, batch, router, item, offset, width, blocks):
        device = self.model.device
        sync(device)
        start = time.perf_counter()
        ids = router.select(width, blocks)
        cache = isolated(batch.cache)
        n, size = router.fill(cache, ids, device)
        probe = self.probe(item["prompt"], offset)
        sync(device)
        ready = time.perf_counter()
        result = self.predict(cache, probe)
        return dict(
            **result,
            frames=width,
            blocks=blocks,
            bytes=size,
            restored=n,
            query_ms=1000 * (time.perf_counter() - start),
            prepare_ms=1000 * (ready - start),
        ), ids

    def answer_b(self, batch, index, router, item, offset, i):
        h = router.h

        # Counterbalance first-call cost. Neither path consumes outputs of the other.
        def adaptive():
            return self.adaptive(
                batch, index, router, item["prompt"], item["stem"], offset
            )

        def resident():
            with capture([a.q_norm for a in index.attn]) as taps:
                pred, ids = self.fixed(batch, router, item, offset, 90, [])
            return pred, ids, taps

        if i % 2:
            pred, ids, taps = resident()
            auto, auto_ids, scores = adaptive()
        else:
            auto, auto_ids, scores = adaptive()
            pred, ids, taps = resident()
        span = evidence_span(item, self.tokens, self.sink)

        def record(pred, ids):
            if (
                ids != sorted(set(ids))
                or len(ids) != self.sink + pred["frames"] * self.tokens
                or not router.pinned.issubset(ids)
                or len(set(ids) - router.hot.keys()) != pred["restored"]
                or any(
                    not set(range(h.events[j].start, h.events[j].stop)).issubset(ids)
                    for j in pred["blocks"]
                )
            ):
                raise ValueError("Broken KV selection")
            return dict(**pred, **audit(h.hot, ids, span))

        modes = {"adaptive": record(auto, auto_ids)}
        modes["resident90"] = record(pred, ids)
        length = len(self.tok.encode(item["stem"], add_special_tokens=False))
        scores["multi"] = index.multilayer(taps, length)
        rankings = orders(scores, router.cold)
        # Match the previous B1 Mean-QK and Random policies including CPU sorting/ties.
        baseline = similarities(h, index.attn[0], [taps[0].unsqueeze(0)], length)
        pool = router.pool.tolist()
        mean = sorted(pool, key=baseline.__getitem__, reverse=True)
        rng = random.Random(f"{self.seed}:{item['question_id']}")
        # random.sample can switch algorithms depending on k. Preserve the original
        # three draws before extending the nested retrieval curve out to K=24.
        draw = rng.sample(pool, 3)
        remaining = [j for j in pool if j not in draw]
        draw.extend(rng.sample(remaining, min(21, len(remaining))))
        rankings.update(mean=np.asarray(mean), random=np.asarray(draw))
        oracle = oracle_blocks(h, mean, span, 3)
        chosen = {
            "resident": [],
            "random": draw[:3],
            "mean": mean[:3],
            "oracle": oracle,
            "fusion": rankings["fusion"][:3].tolist(),
        }
        if auto["blocks"] != chosen["fusion"][: len(auto["blocks"])]:
            raise ValueError("Calibration changed the ranking")
        plans = [
            (f"{method}{w}", w, blocks)
            for method, blocks in chosen.items()
            for w in WINDOWS
            if not (method == "resident" and w == 90)
        ]
        # Matched controls separate changes to the window from the resident selection rule.
        plans.extend(
            [("wide", 90, auto["blocks"]), ("matched", auto["frames"], auto["blocks"])]
        )
        shift = i % len(plans)
        for name, width, blocks in plans[shift:] + plans[:shift]:
            result, ids = self.fixed(batch, router, item, offset, width, blocks)
            modes[name] = record(result, ids)
        # Retrieval metrics count missing evidence only. Fully resident evidence cannot be re-added.
        start, end = span
        available = np.zeros(index.count, dtype=np.int32)
        for t in range(start, end):
            if t not in router.hot:
                available[(t - self.sink) // (2 * self.tokens)] += 1
        if int(available.sum()) != end - start - modes["resident90"]["after"]:
            raise ValueError("Bad interval accounting")
        ranks = {key: v[:24].tolist() for key, v in rankings.items()}
        added = {key: recall(v, available, end - start) for key, v in ranks.items()}
        for method in ("random", "mean", "fusion"):
            if (
                round(added[method]["3"] * (end - start))
                != modes[method + "90"]["added"]
            ):
                raise ValueError("Retrieval and physical transfer disagree")
        scores["available"] = available
        scores["total"] = np.asarray(end - start)
        scores["original_mean"] = np.asarray(baseline[: index.count], dtype=np.float32)
        # Save only the diagnostic flags. The array of cold evidence counts is
        # stored separately and never enters ranking or the automatic controller.
        return dict(
            **item,
            modes=modes,
            ranking=ranks,
            recall=added,
            offset=offset,
            recoverable=bool(available.any()),
            shortlisted=bool(available[scores["short"]].any()),
        ), scores

    def replay_b(self, frames, items, codec):
        if not items or any(
            r["video"] != items[0]["video"] or r["at"] != len(frames) for r in items
        ):
            raise ValueError("Expected a shared end-of-video context")
        start = time.perf_counter()
        batch, index, router = self.ingest_index(frames, codec)
        offset = int(frames[-1][1].max()) + 1
        sync(self.model.device)
        ingest = time.perf_counter() - start
        print(
            f"  {len(items)} questions · archive {router.h.bytes / 2**30:.2f} GiB · index {index.nbytes / 2**20:.1f} MiB"
        )
        rows = []
        features = {"cold": router.cold}
        for i, item in enumerate(items):
            row, signals = self.answer_b(batch, index, router, item, offset, i)
            rows.append(row)
            features.update({f"{i}_{key}": v for key, v in signals.items()})
            a = row["modes"]["adaptive"]
            print(
                f"  {i + 1}/{len(items)} auto W{a['frames']} K={len(a['blocks'])} {a['query_ms']:.1f}ms"
            )
        # Compare each question to all other queries on the same trajectory.
        # They share exactly the same cold rows, so even partially hot blocks
        # are scored against the target question's *missing* annotated KV.
        for i, row in enumerate(rows):
            available = features[f"{i}_available"]
            row["other_hits"] = {
                name: sum(
                    bool(available[r["ranking"][name][:3]].any())
                    for r in rows
                    if r is not row
                )
                for name in ("mean", "fusion")
            }
        row_bytes = sum(
            x[0, :, 0].numel() * x.element_size()
            for layer in batch.cache.layers
            if hasattr(layer, "keys")
            for x in (layer.keys, layer.values)
        )
        if not all(
            torch.isfinite(x).all()
            for x in (index.bank["means"], index.bank["parts"], index.bank["visual"])
        ):
            raise ValueError("Invalid stored index")
        return {
            "records": rows,
            "ingest_s": ingest,
            "transfer_row_bytes": router.h.bytes // len(router.h.location),
            "archive_bytes": router.h.bytes,
            "index_bytes": index.nbytes,
            "kv_row_bytes": row_bytes,
            "candidates": len(router.pool),
            "sink": self.sink,
        }, features
