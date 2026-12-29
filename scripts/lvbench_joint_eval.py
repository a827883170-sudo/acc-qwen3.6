"""One online DeltaS trajectory. Jointly rank spatial regions at read time only."""

import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from deltas_events import EventBatch
from history_memory import join
from lvbench_p0_eval import layer_scores
from lvbench_p0_report import combinations
from lvbench_p1_eval import region_means, spatial_order
from lvbench_p12_policy import FRAME, SINK, SMALL, TILE_ID, digest, protected, tiles
from lvbench_p13a_eval import Native
from lvbench_p13a_eval import Study as Parent
from lvbench_p13a_views import TARGET_ROWS, encode_target
from lvbench_spatial import plan
from memory_index import capture, grouped
from memory_rank import best
from memory_route import sync


class Archive(Native):
    def archive(self, keep, drop, page):
        self.kept = keep
        super().archive(keep, drop, page)


def joint_view(hot, pre, bank, query, scores, target, core):
    """Keep the 20-row Query96 core, then bid for the remaining 4608 rows.

    Each group is a complete recalled tile or exactly the surviving resident
    fragment. No cold row outside the target can enter the answer.
    """
    union = np.union1d(hot, target)
    groups, _ = tiles(union)
    first = union[groups[:, 0]]
    frame, offset = np.divmod(first - SINK, FRAME)
    visual = (offset != 0) & (offset != FRAME - 1)
    groups, frame = groups[visual], frame[visual]
    ids = union[groups]
    # A target tile is complete even where it intersects a resident fragment.
    is_target = np.isin(ids[:, 0], target, assume_unique=True)
    if not np.all(groups[is_target] >= 0):
        raise ValueError("Incomplete target tile")
    features = query.new_empty((len(ids), query.shape[-1]), dtype=torch.float32)
    device = features.device
    t = torch.as_tensor(is_target, device=device)

    src = frame[is_target] * 30 + TILE_ID[offset[visual][is_target]]
    features[t] = (
        bank.flatten(0, 2).index_select(0, torch.as_tensor(src, device=device)).float()
    )
    if not is_target.all():
        valid = groups[~is_target] >= 0
        slots = np.searchsorted(hot, ids[~is_target])
        idx = torch.as_tensor(np.where(valid, slots, 0), device=device)
        # Prefix entries of pre are zeros, also used for padding.
        features[~t] = pre.flatten(1)[idx].float().sum(1)

    # One normalization over the same candidate set for both sources.
    sim = F.normalize(features, dim=1) @ F.normalize(query.float(), dim=1).T
    z = (sim - sim.mean(0)) / sim.std(0, unbiased=False).clamp_min(1e-6)
    region = z.sigmoid().topk(min(2, z.size(1)), dim=1).values.mean(1)
    block = torch.as_tensor(scores[frame // 2], device=device).sigmoid()
    value = (0.7 * region + 0.3 * block).cpu().numpy()
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite joint scores")

    selected = set(core)
    # Attach available delimiters once for newly admitted resident frames.
    markers = {}
    for f, row in zip((first[~visual] - SINK) // FRAME, first[~visual]):
        if row not in selected:
            markers.setdefault(int(f), []).append(int(row))
    free = SINK + TARGET_ROWS - len(selected)
    for i in np.argsort(-value, kind="stable"):
        if not free:
            break
        if ids[i, 0] in selected:
            continue
        bounds = markers.get(frame[i], [])
        if free <= len(bounds):
            continue
        markers.pop(frame[i], None)
        image = ids[i, groups[i] >= 0][: free - len(bounds)].tolist()
        selected.update(bounds)
        selected.update(image)
        free -= len(bounds) + len(image)
    if free or len(selected) != SINK + TARGET_ROWS:
        raise ValueError("Joint budget mismatch")
    return sorted(selected)


def state(batch):
    """Snapshot data that must survive every question, outside the timed path."""
    h = batch.histories[0]
    meta = (
        batch.step,
        h.clock,
        h.bytes,
        len(h.pages),
        len(h.location),
        h.rng.getstate(),
        tuple(h.hot),
        tuple(h.priority),
        tuple(h.times),
    )
    tensors = []
    for layer in batch.cache.layers:
        if hasattr(layer, "keys"):
            tensors.extend((layer.keys, layer.values))
        else:
            tensors.extend(layer.recurrent_states.values())
            tensors.extend(layer.conv_states.values())
    return meta, tensors


class Study(Parent):
    def ingest(self, frames):
        phase = "deltas"
        args = SimpleNamespace(
            sink=SINK, budget=SMALL, recent=5 * FRAME, buckets=4, event_blocks=1
        )
        batch = EventBatch(self.model, [self.prefix], args)
        h = Archive(phase, None)
        h.rng.seed(self.seed)
        batch.histories = [h]
        attn = [x.self_attn for x in self.lm.layers if hasattr(x, "self_attn")]
        last = time.monotonic()
        n = len(frames) // 2
        with capture([a.k_norm for a in attn]) as taps:
            for i in range(0, len(frames), 2):
                taps.clear()
                batch.append([join(frames[i : i + 2])])
                block = torch.stack(
                    [taps[j].float().mean(0).flatten() for j in range(len(attn))]
                )
                mid = taps[len(attn) // 2]
                if i == 0:
                    pre = mid.new_zeros((SINK, *mid.shape[1:]))
                    keys = block.new_empty(((len(frames) + 1) // 2, *block.shape))
                    bank = mid.new_empty((n, 2, 30, mid.shape[-2] * mid.shape[-1]))
                keys[i // 2].copy_(block)
                pre = torch.cat((pre, mid))
                if h.kept is not None:
                    pre = pre.index_select(
                        0, torch.as_tensor(h.kept, device=pre.device)
                    )
                if i + 1 < len(frames):
                    bank[i // 2].copy_(region_means(mid))
                if time.monotonic() - last > 30:
                    print(
                        f"  {phase} {min(i + 2, len(frames))}/{len(frames)} 帧 归档 {h.bytes / 2**30:.2f} GiB"
                    )
                    last = time.monotonic()
        if (
            len(pre) != SMALL
            or not protected(h.clock) <= set(h.hot)
            or len(h.hot) != SMALL
            or len(h.location) + SMALL != SINK + len(frames) * FRAME
        ):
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
        return (batch, router, attn), keys, bank, pre

    def retrieve(self, stream, keys, bank, item, offset):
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
        # Keep the P1-3A retrieval scale. Score the odd final resident frame
        # against completed blocks, without making it eligible for retrieval.
        raw, z = layer_scores(keys[: len(bank)], attn, taps, length, ix)
        if len(keys) > len(bank):
            tail, _ = layer_scores(keys[-1:], attn, taps, length, ix)
            z = torch.cat(
                (
                    z,
                    (tail - raw.mean(1, keepdim=True))
                    / raw.std(1, unbiased=False, keepdim=True).clamp_min(1e-7),
                ),
                dim=1,
            )
        scores = z.mean(0).cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite retrieval score")
        blocks = best(scores, router.pool)[:96].tolist()
        query = grouped(taps[mid][:length], attn[mid]).flatten(1)
        order = spatial_order(
            bank, blocks, query, "query", self.seed, item["question_id"]
        )
        target, _ = plan(np.arange(SINK), SINK, blocks, order, 44)
        ms = (time.perf_counter() - start) * 1000
        return target, blocks, pred["prediction"], ms, order, scores, query

    def replay(self, frames, items):
        if not items or any(
            q["at"] != len(frames) or q["video"] != items[0]["video"] for q in items
        ):
            raise ValueError("Expected questions at a common video endpoint")
        device = self.model.device
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        stream, keys, bank, pre = self.ingest(frames)
        sync(device)
        ingest = time.perf_counter() - start
        batch, router, _ = stream
        h = router.h
        meta, tensors = state(batch)
        snapshot = [x.clone() for x in tensors]
        offset = int(frames[-1][1].max()) + 1
        rows = []
        peak = 0
        print(f"  DeltaS 接入 {ingest:.1f}s，开始问答")
        for i, item in enumerate(items):
            target, blocks, pred, ms, order, scores, query = self.retrieve(
                stream, keys, bank, item, offset
            )
            start = time.perf_counter()
            core, _ = plan(np.arange(SINK), SINK, blocks, order, 20)
            ids = joint_view(h.hot, pre, bank, query, scores, target, core)
            joint_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            full = np.union1d(h.hot, target).tolist()
            full_ms = (time.perf_counter() - start) * 1000
            branches = [
                ("Eself-D", target, 0.0),
                ("Dself", full, full_ms),
                ("joint", ids, joint_ms),
            ]
            modes = {}
            for name, view, extra in branches[i % 3 :] + branches[: i % 3]:
                if cuda:
                    peak = max(peak, torch.cuda.max_memory_allocated(device))
                v = self.read(stream, item, offset, view)
                peak = max(peak, v["peak_bytes"])
                v.update(query_ms=ms + extra + v["answer_ms"], plan_ms=extra)
                modes[name] = v
            rows.append(
                dict(
                    **item,
                    blocks=blocks,
                    probe=pred,
                    retrieval_ms=ms,
                    target_hash=digest(target[SINK:]),
                    target_gaps=encode_target(target[SINK:]),
                    joint_hash=digest(ids[SINK:]),
                    joint_gaps=encode_target(ids[SINK:]),
                    modes=modes,
                )
            )
        after, current = state(batch)
        if meta != after or any(
            not torch.equal(a, b) for a, b in zip(snapshot, current, strict=True)
        ):
            raise RuntimeError("Question modified the live stream")
        return {
            "records": rows,
            "hot": h.hot,
            "archive": h.bytes,
            "peak_bytes": peak,
            "ingest_s": ingest,
            "kv_row_bytes": sum(
                x[0, :, 0].numel() * x.element_size()
                for layer in batch.cache.layers
                if hasattr(layer, "keys")
                for x in (layer.keys, layer.values)
            ),
        }
