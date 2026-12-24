"""Shared native W90 replay for C6 pruning and C7/C8 additive retrieval."""

import itertools
import random
import time
from collections import defaultdict
from contextlib import contextmanager

import torch
from lvbench_expand_report import KS, MIDDLE_KS
from lvbench_p0_eval import Study as P0
from lvbench_p0_eval import additive_ids
from lvbench_p0_report import combinations
from lvbench_prune_eval import selections
from memory_route import isolated, sync
from ovos_study import audit, evidence_span


@contextmanager
def attention_timer(attn, device):
    """Measure whole full-attention modules, including projections and cache updates."""
    pairs, handles = [], []
    try:
        if device.type == "cuda":
            for module in attn:
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                pairs.append((begin, end))
                handles.append(
                    module.register_forward_pre_hook(
                        lambda m, args, e=begin: e.record()
                    )
                )
                handles.append(
                    module.register_forward_hook(lambda m, args, out, e=end: e.record())
                )
        yield pairs
    finally:
        for handle in handles:
            handle.remove()


def materialize(cache, router, ids, device, chunk=4096):
    """Gather hot rows once. Bound temporary host and device KV to one chunk each."""
    if chunk < 1 or not ids or any(a >= b for a, b in itertools.pairwise(ids)):
        raise ValueError("Expected chronological unique IDs and a positive chunk size")
    out = isolated(cache)
    layers = [layer for layer in out.layers if hasattr(layer, "keys")]
    cold = defaultdict(list)
    take = []
    for dst, token in enumerate(ids):
        if token not in router.hot:
            page, loc = router.h.location[token]
            cold[page].append((loc, dst))
        take.append(router.hot.get(token, 0))
    gather = torch.tensor(take, device=device)
    for layer in layers:
        layer.keys = layer.keys.index_select(2, gather)
        layer.values = layer.values.index_select(2, gather)
    n = sum(map(len, cold.values()))
    size = 0
    h2d_ms = 0.0
    if cold:
        example = router.h.pages[next(iter(cold))]
        buf = example.new_empty((min(n, chunk), *example.shape[1:]))
        dest = []
        for page, entries in cold.items():
            start = 0
            while start < len(entries):
                subset = entries[start : start + len(buf) - len(dest)]
                offsets, targets = zip(*subset)
                torch.index_select(
                    router.h.pages[page],
                    0,
                    torch.tensor(offsets, device="cpu"),
                    out=buf[len(dest) : len(dest) + len(subset)],
                )
                dest.extend(targets)
                start += len(subset)
                if len(dest) == min(n, chunk):
                    dst = torch.tensor(dest, device=device)
                    sync(device)
                    begin = time.perf_counter()
                    payload = buf[: len(dest)].to(device)
                    sync(device)
                    if device.type == "cuda":
                        h2d_ms += 1000 * (time.perf_counter() - begin)
                    size += payload.numel() * payload.element_size()
                    for j, layer in enumerate(layers):
                        for kv, x in enumerate((layer.keys, layer.values)):
                            x.index_copy_(
                                2, dst, payload[:, j, kv].transpose(0, 1).unsqueeze(0)
                            )
                    del payload
                    n -= len(dest)
                    dest.clear()
        if n or dest:
            raise ValueError("Incomplete archive transfer")
    if out.get_seq_length() != len(ids):
        raise ValueError("Wrong KV length")
    return out, size, h2d_ms


def plans(router, ranks, middle, seed, qid):
    """Each family uses one nested order across K, independent of evidence labels."""
    if len(router.pool) < max(KS):
        raise ValueError(
            f"{qid}: fewer than {max(KS)} eligible blocks, refusing to silently cap K"
        )
    perm = router.pool.tolist()
    random.Random(f"{seed}:{qid}").shuffle(perm)
    result = {"resident": ([], None)}
    for k in KS:
        ids = ranks["multi"][:k].tolist()
        result[f"multi{k}"] = (ids, None)
        result[f"random{k}"] = (perm[:k], None)
        result[f"volume{k}"] = (perm, int(router.cold[ids].sum()))
        if k in MIDDLE_KS:
            result[f"middle{k}"] = (ranks[f"L{middle}"][:k].tolist(), None)
    return result


class Study(P0):
    def answer_view(
        self, batch, router, attn, prompt, offset, span, plan, preselected=None
    ):
        device = self.model.device
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        if preselected is None:
            blocks, limit = plan
            ids, counts = additive_ids(router, blocks, limit)
            info = {"blocks": blocks[: len(counts)], "counts": counts}
        else:
            ids = preselected
            info = {}
        cache, size, h2d = materialize(batch.cache, router, ids, device)
        probe = self.probe(prompt, offset)
        sync(device)
        ready = time.perf_counter()
        with attention_timer(attn, device) as events:
            pred = self.predict(cache, probe)
        sync(device)
        end = time.perf_counter()
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        restored = sum(i not in router.hot for i in ids)
        return dict(
            **info,
            **pred,
            **audit(router.h.hot, ids, span),
            restored=restored,
            removed=len(router.hot) + restored - len(ids),
            past_tokens=len(ids),
            bytes=size,
            peak_bytes=peak,
            h2d_ms=h2d,
            prepare_ms=1000 * (ready - start),
            forward_ms=1000 * (end - ready),
            answer_ms=1000 * (end - start),
            attention_ms=sum(a.elapsed_time(b) for a, b in events) if events else None,
        )

    def replay(self, frames, items, frozen=None):
        if not items or any(
            q["at"] != len(frames) or q["video"] != items[0]["video"] for q in items
        ):
            raise ValueError("Expected shared end-of-video questions")
        batch, router, attn, keys = self.ingest_layers(frames, "native")
        layers = [a.layer_idx for a in attn]
        middle = layers[len(layers) // 2]
        combos = combinations(layers)
        offset = int(frames[-1][1].max()) + 1
        device = self.model.device

        def peak():
            return (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
            )

        ingest_peak = peak()
        overall = ingest_peak
        rows = []
        for q in items:
            qid = q["question_id"]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            ranks, _, timing = self.retrieve(
                batch, router, attn, keys, q["prompt"], q["stem"], offset, combos
            )
            overall = max(overall, peak())
            choices = plans(router, ranks, middle, self.seed, qid)
            prune = {}
            top = []
            if frozen is not None:
                top, scores = frozen[qid]
                prune = selections(router, top, scores, self.seed, qid)
                del prune["resident"]
                if top == choices["multi24"][0]:
                    del prune["full"]
            # Labels are used for post-selection audits only.
            span = evidence_span(q, self.tokens, self.sink)
            order = list(choices) + list(prune)
            random.Random(f"views:{self.seed}:{qid}").shuffle(order)
            modes, c6 = {}, {}
            for name in order:
                result = self.answer_view(
                    batch,
                    router,
                    attn,
                    q["prompt"],
                    offset,
                    span,
                    choices.get(name),
                    prune.get(name),
                )
                overall = max(overall, result["peak_bytes"])
                (c6 if name in prune else modes)[name] = result
            if frozen is not None:
                c6["resident"] = modes["resident"]
                c6.setdefault("full", modes["multi24"])
            rows.append(
                dict(**q, **timing, offset=offset, modes=modes, c6=c6, blocks=top)
            )
            print(
                f"  {len(rows)}/{len(items)} {qid} · {len(order)} views · K192 +{modes['multi192']['restored']} rows"
            )
        return {
            "records": rows,
            "archive_bytes": router.h.bytes,
            "kv_row_bytes": router.h.bytes // len(router.h.location),
            "cold": router.cold.tolist(),
            "middle": middle,
            "ingest_peak_bytes": ingest_peak,
            "peak_bytes": overall,
        }
