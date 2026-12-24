"""C6. Intervene only on unprotected W90 rows after freezing P0 Multi Top24."""

import hashlib
import random
import time

import numpy as np
from lvbench_answer_eval import AnswerExperiment, Views
from lvbench_prune_report import ARMS, budgets
from memory_route import sync
from ovos_study import audit, evidence_span


def selections(views, blocks, scores, seed, qid):
    """Return absolute row IDs. No labels, evidence timestamps or predictions enter."""
    h = views.h
    width = 2 * views.tokens
    if (
        len(blocks) != 24
        or len(set(blocks)) != 24
        or not 0 <= min(blocks) <= max(blocks) < len(scores)
    ):
        raise ValueError("Expected 24 distinct complete blocks")
    if len(scores) != (h.clock - views.sink) // width or not np.isfinite(scores).all():
        raise ValueError("Wrong number of complete block scores or nonfinite score")
    must = set(views.pinned)
    for j in blocks:
        start = views.sink + j * width
        must.update(range(start, start + width))
    hot = set(h.hot)
    full = hot | must
    eligible = [i for i in views.order if i not in must]
    # Break ties within each block by the same resident priority for every policy.
    groups = {}
    for i in eligible:
        groups.setdefault((i - views.sink) // width, []).append(i)
    perm = sorted(groups)
    random.Random(f"C6:{seed}:{qid}").shuffle(perm)
    ranked = sorted(sorted(groups), key=scores.__getitem__, reverse=True)
    orders = {
        "query": [i for j in ranked for i in groups[j]],
        "random": [i for j in perm for i in groups[j]],
        "deltas": eligible,
        "reverse": [i for j in reversed(ranked) for i in groups[j]],
    }
    sizes = budgets(views.sink, views.tokens, len(full) - len(hot), len(must))
    plans = {"resident": h.hot, "full": sorted(full), "minimum": sorted(must)}
    for name in ARMS:
        if name in plans:
            continue
        policy, budget = name.split("_")
        n = sizes[budget] - len(must)
        if not 0 <= n <= len(eligible):
            raise ValueError("Infeasible budget")
        plans[name] = sorted(must.union(orders[policy][:n]))
    for name, ids in plans.items():
        if name != "resident" and not (
            must <= set(ids) <= full and len(ids) == sizes[name.split("_")[-1]]
        ):
            raise ValueError(f"Invalid protected or restored rows for {name}")
    return plans


class Study(AnswerExperiment):
    def replay(self, frames, items, frozen):
        if not items or any(
            q["at"] != len(frames) or q["video"] != items[0]["video"] for q in items
        ):
            raise ValueError("Expected shared end-of-video questions")
        blocks = {j for q in items for j in frozen[q["question_id"]][0]}
        batch = self.ingest(frames, blocks)
        h = batch.histories[0]
        views = Views(h, self.sink, self.tokens)
        offset = int(frames[-1][1].max()) + 1
        device = self.model.device
        row_bytes = sum(
            x[0, :, 0].numel() * x.element_size()
            for layer in batch.cache.layers
            if hasattr(layer, "keys")
            for x in (layer.keys, layer.values)
        )
        shift = int.from_bytes(
            hashlib.sha256(items[0]["video"].encode()).digest()[:2], "big"
        )
        records = []
        for number, q in enumerate(items):
            qid = q["question_id"]
            top, scores = frozen[qid]
            plans = selections(views, top, scores, self.seed, qid)
            span = evidence_span(q, self.tokens, self.sink)
            idx = (shift + number) % len(ARMS)
            modes = {}
            for name in ARMS[idx:] + ARMS[:idx]:
                ids = plans[name]
                sync(device)
                start = time.perf_counter()
                cache, n, size = views.branch(batch.cache, ids, device)
                probe = self.probe(q["prompt"], offset)
                sync(device)
                ready = time.perf_counter()
                pred = self.predict(cache, probe)
                stop = time.perf_counter()
                del cache
                modes[name] = dict(
                    **pred,
                    past_tokens=len(ids),
                    restored=n,
                    bytes=size,
                    removed=len(h.hot) + n - len(ids),
                    prepare_ms=1000 * (ready - start),
                    answer_ms=1000 * (stop - start),
                    **audit(h.hot, ids, span),
                )
            records.append(dict(**q, offset=offset, blocks=top, modes=modes))
            print(
                f"  {number + 1}/{len(items)} · {len(modes)} views · restored {modes['full']['restored']} rows"
            )
        return {"records": records, "kv_row_bytes": row_bytes, "archive_bytes": h.bytes}
