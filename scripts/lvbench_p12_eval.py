"""P1-2 isolated QA over W90 or a separately ingested smaller stream."""

import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from deltas_events import EventBatch
from deltas_events import History as BaseHistory
from deltas_stream import selection
from history_memory import join
from lvbench_expand_eval import Study as Expansion
from lvbench_p0_eval import layer_scores
from lvbench_p0_report import combinations
from lvbench_p12_policy import (
    CAP,
    FRAME,
    SINK,
    SMALL,
    arms,
    choose,
    digest,
    protected,
    tiles,
)
from memory_index import capture, grouped
from memory_route import sync
from ovos_study import evidence_span

from repro.run import q as modeling


class History(BaseHistory):
    def __init__(self, phase, wanted):
        super().__init__(SINK)
        self.phase = phase
        self.wanted = wanted
        self.kept = None

    def advance(self, n, key, score, step, args):
        self.kept = None
        if self.phase == "recent":
            # Advance shared bookkeeping without paying for a discarded DeltaS sort.
            unbounded = SimpleNamespace(**vars(args))
            unbounded.budget = self.clock + n
            super().advance(n, key, score, step, unbounded)
            return list(
                selection(
                    self.times,
                    self.priority,
                    args.budget,
                    SINK,
                    args.recent,
                    4,
                    "recent",
                )
            )
        return super().advance(n, key, score, step, args)

    def archive(self, keep, drop, page):
        self.kept = keep
        wanted = [j for j, i in enumerate(drop) if self.hot[i] in self.wanted]
        super().archive(keep, [drop[j] for j in wanted], page[wanted])


def tile_similarity(pre, query, index):
    valid = index >= 0
    pooled = (pre.flatten(1)[index.clamp_min(0)].float() * valid[..., None]).sum(1)
    sim = F.normalize(pooled, dim=1) @ F.normalize(query.float(), dim=1).T
    z = (sim - sim.mean(0)) / sim.std(0, unbiased=False).clamp_min(1e-6)
    return z.sigmoid().topk(min(2, z.size(1)), dim=1).values.mean(1)


def local_scores(q, k, v, past, index, positions, scale, chunk=8):
    """FP32 causal GQA on selected probe positions. Exact single-group deletion
    cost per row, averaged over positions and heads, before gating/projection.
    q,k,v are [head,sequence,channel]. -1 is tile padding.
    """
    heads, t, _d = q.shape
    kv, n, _ = k.shape
    if n != past + t or k.shape != v.shape or heads % kv or not positions:
        raise ValueError("Mismatched probe cache or GQA")
    ratio = heads // kv
    valid = index >= 0
    count = valid.sum(1).float()
    idx = index.clamp_min(0)
    mass = torch.zeros_like(count)
    cost = torch.zeros_like(count)
    axis = torch.arange(n, device=q.device)
    for h in range(kv):
        key = k[h].float()
        value = v[h].float()
        vg = value[idx]
        for j in range(0, len(positions), chunk):
            pos = torch.tensor(positions[j : j + chunk], device=q.device)
            query = q[h * ratio : (h + 1) * ratio].index_select(1, pos).float()
            logits = (query @ key.T) * scale
            logits.masked_fill_(axis > past + pos[:, None], -torch.inf)
            weights = logits.flatten(0, 1).softmax(-1)
            out = weights @ value
            tile = weights[:, idx].permute(1, 0, 2) * valid[:, None]
            m = tile.sum(-1)
            u = torch.bmm(tile, vg)
            error = (u - m[..., None] * out).norm(dim=-1) / (1 - m).clamp_min(1e-6)
            cost += error.sum(1)
            mass += m.sum(1)
    denom = count * (heads * len(positions))
    return mass / denom, cost / denom


class Study(Expansion):
    def ingest_phase(self, frames, phase, wanted):
        budget = CAP if phase == "matrix" else SMALL
        args = SimpleNamespace(
            sink=SINK, budget=budget, recent=5 * FRAME, buckets=4, event_blocks=1
        )
        batch = EventBatch(self.model, [self.prefix], args)
        h = History(phase, wanted)
        h.rng.seed(self.seed)
        batch.histories = [h]
        attn = [
            layer.self_attn for layer in self.lm.layers if hasattr(layer, "self_attn")
        ]
        keys = pre = None
        last = time.monotonic()
        with capture([a.k_norm for a in attn] if phase == "matrix" else []) as taps:
            for i in range(0, len(frames), 2):
                taps.clear()
                batch.append([join(frames[i : i + 2])])
                if phase == "matrix":
                    block = torch.stack(
                        [taps[j].float().mean(0).flatten() for j in range(len(attn))]
                    )
                    new = taps[len(attn) // 2]
                    if keys is None:
                        keys = block.new_empty((len(frames) // 2, *block.shape))
                        pre = new.new_zeros((SINK, *new.shape[1:]))
                    if i + 1 < len(frames):
                        keys[i // 2].copy_(block)
                    pre = torch.cat([pre, new])
                    if h.kept is not None:
                        pre = pre.index_select(
                            0, torch.tensor(h.kept, device=pre.device)
                        )
                if time.monotonic() - last >= 30:
                    print(f"  {phase} {min(i + 2, len(frames))}/{len(frames)} 帧")
                    last = time.monotonic()
        if (
            len(h.hot) != budget
            or h.clock != SINK + len(frames) * FRAME
            or set(h.location) != wanted.difference(h.hot)
        ):
            raise ValueError("Incomplete ingestion or archive")
        return (
            batch,
            SimpleNamespace(h=h, hot={x: i for i, x in enumerate(h.hot)}),
            attn,
            keys,
            pre,
        )

    def scores(self, batch, attn, keys, pre, item, offset, index, group):
        h = batch.histories[0]
        device = self.model.device
        mid = len(attn) // 2
        a = attn[mid]
        rope = []
        sync(device)
        start = time.perf_counter()
        probe = self.probe(item["prompt"], offset)
        length = len(self.tok.encode(item["stem"], add_special_tokens=False))
        if not 0 < length <= probe[0].size(1):
            raise ValueError("Invalid question stem")
        branch = batch.subset([0])
        hook = a.register_forward_pre_hook(
            lambda m, args, kw: rope.append(kw["position_embeddings"]), with_kwargs=True
        )
        try:
            with capture([layer.q_norm for layer in attn]) as taps:
                pred = self.predict(branch.cache, probe)
        finally:
            hook.remove()
        sync(device)
        end = time.perf_counter()
        timing = {
            "probe_ms": 1000 * (end - start),
            "probe_prediction": pred["prediction"],
        }
        ix = combinations([layer.layer_idx for layer in attn])["multi"]
        _, std = layer_scores(keys, attn, taps, length, ix)
        block = std.mean(0).cpu().tolist()
        by_block = [
            0.0
            if j < SINK or (j - SINK) // (2 * FRAME) >= len(block)
            else block[(j - SINK) // (2 * FRAME)]
            for j in h.hot
        ]
        now = time.perf_counter()
        timing["block_ms"] = 1000 * (now - end)
        query = grouped(taps[mid][:length], a).flatten(1)
        spatial = tile_similarity(pre, query, index).cpu().numpy()
        end = time.perf_counter()
        timing["tile_ms"] = 1000 * (end - now)
        raw = taps[mid].transpose(0, 1).unsqueeze(0)
        q = modeling.apply_rotary_pos_emb(raw, raw, *rope[0])[0][0]
        layer = branch.cache.layers[a.layer_idx]
        positions = sorted(set(range(length)) | {q.size(1) - 1})
        mass, cost = local_scores(
            q, layer.keys[0], layer.values[0], len(h.hot), index, positions, a.scaling
        )
        scores = {
            5: by_block,
            6: spatial[group].tolist(),
            7: mass.cpu().numpy()[group].tolist(),
            8: cost.cpu().numpy()[group].tolist(),
        }
        timing["local_ms"] = 1000 * (time.perf_counter() - end)
        if not np.isfinite(list(scores.values())).all():
            raise ValueError("Nonfinite hot scores")
        return scores, timing

    def replay(self, frames, items, phase, ref):
        device = self.model.device

        def peak():
            return (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
            )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        wanted = set().union(*(r["targets"][44] for r in ref["records"]))
        sync(device)
        begin = time.perf_counter()
        batch, router, attn, keys, pre = self.ingest_phase(frames, phase, wanted)
        if phase == "matrix":
            padded, groups = tiles(router.h.hot)
            index = torch.as_tensor(padded, device=device)
        sync(device)
        elapsed = time.perf_counter() - begin
        overall = ingest_peak = peak()
        h = router.h
        row_bytes = sum(
            x[0, :, 0].numel() * x.element_size()
            for layer in batch.cache.layers
            if hasattr(layer, "keys")
            for x in (layer.keys, layer.values)
        )
        offset = int(frames[-1][1].max()) + 1
        rows = []
        for item, prior in zip(items, ref["records"], strict=True):
            qid = item["question_id"]
            if phase == "matrix":
                scores, timing = self.scores(
                    batch, attn, keys, pre, item, offset, index, groups
                )
                overall = max(overall, peak())
            else:
                scores, groups, timing = {}, None, {}
            span = evidence_span(item, FRAME, SINK)
            modes = {}
            for name, (b, w) in arms(phase).items():
                c = prior["targets"].get(w, set())
                start = time.perf_counter()
                ids = choose(h, c, b, scores, self.seed, qid, groups)
                ms = 1000 * (time.perf_counter() - start)
                result = self.answer_view(
                    batch, router, attn, item["prompt"], offset, span, None, ids
                )
                cold = set(ids).difference(router.hot)
                if (
                    cold != c.difference(router.hot)
                    or not c.issubset(ids)
                    or not protected(h.clock).issubset(ids)
                ):
                    raise ValueError("Changed frozen target rows")
                result.update(
                    plan_ms=ms,
                    cold_hash=digest(cold),
                    view_hash=digest(ids),
                    image_added=sum(
                        span[0] <= i < span[1] and 0 < (i - SINK) % FRAME < FRAME - 1
                        for i in cold
                    ),
                )
                modes[name] = result
                overall = max(overall, result["peak_bytes"])
            rows.append(
                dict(**item, **timing, modes=modes, reference=prior["reference"])
            )
            print(f"  {phase} {len(rows)}/{len(items)} {qid} · {len(modes)} views")
        return {
            "phase": phase,
            "records": rows,
            "hot": h.hot,
            "hot_changed": len(set(h.hot).difference(ref["hot"])),
            "archive_bytes": h.bytes,
            "kv_row_bytes": row_bytes,
            "peak_bytes": overall,
            "ingest_peak": ingest_peak,
            "ingest_seconds": elapsed,
            "middle": attn[len(attn) // 2].layer_idx,
        }
