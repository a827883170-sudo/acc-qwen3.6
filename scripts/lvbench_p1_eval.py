"""Sparse event restoration on a single unmodified DeltaS W90 trajectory."""

import hashlib
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from lvbench_expand_eval import Study as Expansion
from lvbench_p0_report import combinations
from lvbench_spatial import ARMS, DEPTHS, FRAME, POLICIES, encode_order, plan
from memory_index import capture, grouped
from memory_route import sync
from ovos_study import evidence_span


def region_means(keys):
    # Same row-major 10x18 image convention as memory_index.regions.
    visual = keys.reshape(2, FRAME, -1)[:, 1:-1]
    return visual.float().reshape(2, 5, 2, 6, 3, -1).mean((2, 4)).reshape(2, 30, -1)


def spatial_order(bank, blocks, query, policy, seed, qid):
    """Return a nested order of 30 tiles per frame. Query contains only stem positions."""
    frames = len(blocks) * 2
    if policy == "random":
        key = hashlib.sha256(f"{seed}:{qid}:tiles".encode()).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(key, "big"))
        return rng.random((frames, 30)).argsort(axis=1)
    if policy == "uniform":
        # Stratified cyclic sampling on a 5x6 grid. Stride 11 is coprime with 30.
        # Rotate phases by absolute frame, independent of query and block rank.
        frame = (np.asarray(blocks)[:, None] * 2 + np.arange(2)).reshape(-1, 1)
        return (11 * np.arange(30) + 7 * frame) % 30
    if policy not in ("query", "diverse"):
        raise ValueError(policy)
    device = bank.device
    tiles = bank.index_select(0, torch.as_tensor(blocks, device=device)).reshape(
        frames, 30, -1
    )
    # GQA-pooled normalized stem queries; local normalization per word and frame.
    similarities = (
        F.normalize(tiles.float(), dim=-1) @ F.normalize(query.float(), dim=-1).T
    )
    centered = similarities - similarities.mean(1, keepdim=True)
    word = torch.sigmoid(
        centered / similarities.std(1, unbiased=False, keepdim=True).clamp_min(1e-6)
    )
    relevance = word.topk(min(2, word.shape[-1]), dim=-1).values.mean(-1)
    if policy == "query":
        return (
            torch.argsort(relevance, dim=1, descending=True, stable=True).cpu().numpy()
        )
    # Greedy stem coverage + distance from already selected tiles in this frame.
    ids = torch.arange(30, device=device)

    def diff(x):
        return (x[:, None] - x[None, :]).abs()

    distance = (diff(ids // 6) + diff(ids % 6)) / 9.0
    nearest = torch.ones_like(relevance)
    covered = torch.zeros_like(word[:, :1])
    used = torch.zeros_like(relevance, dtype=torch.bool)
    result = []
    for _ in range(30):
        gain = (word - covered).clamp_min(0).amax(-1)
        score = 0.5 * relevance + 0.3 * gain + 0.2 * nearest
        winner = score.masked_fill(used, -torch.inf).argmax(1)
        used.scatter_(1, winner[:, None], True)
        nearest = torch.minimum(nearest, distance.index_select(0, winner))
        selected = word.gather(1, winner[:, None, None].expand(-1, 1, word.shape[-1]))
        covered = torch.maximum(covered, selected)
        result.append(winner)
    return torch.stack(result, 1).cpu().numpy()


class Study(Expansion):
    def ingest_spatial(self, frames):
        if self.tokens != FRAME:
            raise ValueError("P1 requires 180 image rows and two delimiters")
        layers = [
            layer.self_attn for layer in self.lm.layers if hasattr(layer, "self_attn")
        ]
        middle = layers[len(layers) // 2]
        bank = None
        count = 0

        def collect(module, inputs, output):
            nonlocal bank, count
            if output.shape[1] in (self.sink, FRAME):
                return  # prompt prefix or final odd frame
            if output.shape[:2] != (1, 2 * FRAME):
                raise ValueError("Unexpected visual key layout")
            means = region_means(output[0])
            if bank is None:
                bank = output.new_empty((len(frames) // 2, *means.shape))
            bank[count].copy_(means)
            count += 1

        hook = middle.k_norm.register_forward_hook(collect)
        try:
            batch, router, attn, keys = self.ingest_layers(frames, "native")
        finally:
            hook.remove()
        if count != len(frames) // 2 or len(router.pool) < 192:
            raise ValueError("Missing region index or fewer than 192 eligible blocks")
        return batch, router, attn, keys, bank, middle

    def replay(self, frames, items):
        if not items or any(
            q["at"] != len(frames) or q["video"] != items[0]["video"] for q in items
        ):
            raise ValueError("Expected one complete end-of-video trajectory")
        batch, router, attn, keys, bank, mid = self.ingest_spatial(frames)
        combos = combinations([a.layer_idx for a in attn])
        hot = np.asarray(router.h.hot)
        offset = int(frames[-1][1].max()) + 1
        device = self.model.device

        def peak():
            return (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
            )

        overall = peak()
        rows = []
        for q in items:
            qid = q["question_id"]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            # Capture the same retrieval pass used in C7. No additional QA forward.
            with capture([mid.q_norm]) as taps:
                ranks, _, timing = self.retrieve(
                    batch, router, attn, keys, q["prompt"], q["stem"], offset, combos
                )
            top = ranks["multi"][:192].tolist()
            length = len(self.tok.encode(q["stem"], add_special_tokens=False))
            sync(device)
            start = time.perf_counter()
            query = grouped(taps[0][:length], mid).flatten(1)
            sync(device)
            project_ms = 1000 * (time.perf_counter() - start)
            orders = {}
            costs = {}
            for k in DEPTHS:
                for policy in POLICIES:
                    start = time.perf_counter()
                    order = spatial_order(bank, top[:k], query, policy, self.seed, qid)
                    elapsed = 1000 * (time.perf_counter() - start)
                    if not (np.sort(order, axis=1) == np.arange(30)).all():
                        raise ValueError("Invalid tile permutation")
                    orders[k, policy] = order
                    costs[k, policy] = elapsed + (
                        project_ms if policy in ("query", "diverse") else 0.0
                    )
            overall = max(overall, peak())
            span = evidence_span(q, self.tokens, self.sink)
            # Evidence endpoints are only used by metrics. Delimiters alone do not count
            # as a visual hit. All full blocks contain their original delimiters.
            boundaries = {
                pos
                for base in range(*span, FRAME)
                for pos in (base, base + FRAME - 1)
                if pos not in router.hot
            }
            boundary_blocks = [(pos - self.sink) // (2 * FRAME) for pos in boundaries]
            names = list(ARMS)
            random.Random(f"p1:{self.seed}:{qid}").shuffle(names)
            modes = {}
            for name in names:
                k, width, policy = ARMS[name]
                blocks = top[:k]
                if policy == "full":
                    result = self.answer_view(
                        batch, router, attn, q["prompt"], offset, span, (blocks, None)
                    )
                    block_set = set(blocks)
                    n_boundaries = sum(i in block_set for i in boundary_blocks)
                    result.pop("blocks")
                    result.update(select_ms=0.0, plan_ms=0.0)
                else:
                    start = time.perf_counter()
                    dense = policy == "dense"
                    order = (
                        np.broadcast_to(np.arange(30), (2 * k, 30))
                        if dense
                        else orders[k, policy]
                    )
                    ids, counts = plan(
                        hot, self.sink, blocks, order, width, dense=dense
                    )
                    plan_ms = 1000 * (time.perf_counter() - start)
                    result = self.answer_view(
                        batch, router, attn, q["prompt"], offset, span, None, ids
                    )
                    n_boundaries = len(boundaries.intersection(ids))
                    result.update(
                        counts=counts,
                        select_ms=costs.get((k, policy), 0.0),
                        plan_ms=plan_ms,
                    )
                result["image_added"] = result["added"] - n_boundaries
                modes[name] = result
                overall = max(overall, result["peak_bytes"])
            saved_orders = {
                f"{p}{k}": encode_order(order) for (k, p), order in orders.items()
            }
            rows.append(
                dict(
                    **q,
                    **timing,
                    offset=offset,
                    top=top,
                    modes=modes,
                    orders=saved_orders,
                )
            )
            print(
                f"  {len(rows)}/{len(items)} {qid} · {len(modes)} views · query96_44 +{modes['query96_44']['restored']} rows"
            )
        return {
            "records": rows,
            "archive_bytes": router.h.bytes,
            "kv_row_bytes": router.h.bytes // len(router.h.location),
            "cold": router.cold.tolist(),
            "hot": router.h.hot,
            "middle": mid.layer_idx,
            "peak_bytes": overall,
            "region_bytes": bank.numel() * bank.element_size(),
            "index_bytes": keys.numel() * keys.element_size(),
        }
