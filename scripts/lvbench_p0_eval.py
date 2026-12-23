"""C3-C5: one frozen W90 trajectory, additive QA views of archived attention rows."""

import random
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from deltas_events import EventBatch
from history_memory import join
from lvbench_answer_eval import AnswerExperiment
from lvbench_p0_report import KS, combinations, oracle
from memory_index import capture, grouped
from memory_rank import best
from memory_route import Archive, Router, isolated, sync
from ovos_study import audit, evidence_span


def additive_ids(router, blocks, limit=None):
    """All hot rows plus the missing rows from ranked blocks, sorted by absolute ID."""
    if not blocks:
        return router.h.hot, []
    if len(set(blocks)) != len(blocks):
        raise ValueError("Duplicate retrieval block")
    added = []
    counts = []
    for j in blocks:
        if not 0 <= j < len(router.cold) or not router.cold[j]:
            raise ValueError("Expected a complete block with missing KV")
        event = router.h.events[j]
        missing = [i for i in range(event.start, event.stop) if i not in router.hot]
        if len(missing) != router.cold[j]:
            raise ValueError("Missing rows disagree with the block index")
        if limit is not None:
            missing = missing[: limit - len(added)]
        counts.append(len(missing))
        added.extend(missing)
        if len(added) == limit:
            break
    if limit is not None and len(added) != limit:
        raise ValueError("Insufficient cold rows for matched random control")
    ids = sorted(router.h.hot + added)
    if len(ids) != len(set(ids)) or not router.hot.keys() <= set(ids):
        raise ValueError("Additive branch changed the resident set")
    return ids, counts


def layer_scores(keys, attn, taps, length, indices):
    raw = []
    std = []
    for j in indices:
        query = grouped(taps[j][:length], attn[j]).mean(0).flatten()
        cos = F.cosine_similarity(keys[:, j], query[None], dim=-1)
        raw.append(cos)
        std.append((cos - cos.mean()) / cos.std(unbiased=False).clamp_min(1e-7))
    return torch.stack(raw), torch.stack(std)


class Study(AnswerExperiment):
    def ingest_layers(self, frames, codec):
        args = SimpleNamespace(
            sink=self.sink,
            budget=self.short,
            recent=5 * self.tokens,
            buckets=4,
            event_blocks=1,
        )
        batch = EventBatch(self.model, [self.prefix], args)
        h = Archive(self.sink, codec)
        h.rng.seed(self.seed)
        batch.histories = [h]
        attn = [
            layer.self_attn for layer in self.lm.layers if hasattr(layer, "self_attn")
        ]
        keys = None
        last = time.monotonic()
        with capture([a.k_norm for a in attn]) as taps:
            for i in range(0, len(frames), 2):
                taps.clear()
                batch.append([join(frames[i : i + 2])])
                if i + 1 < len(frames):
                    block = torch.stack(
                        [taps[j].float().mean(0).flatten() for j in range(len(attn))]
                    )
                    if keys is None:
                        keys = block.new_empty((len(frames) // 2, *block.shape))
                    keys[i // 2].copy_(block)
                if time.monotonic() - last >= 30:
                    print(
                        f"  接入 {min(i + 2, len(frames))}/{len(frames)} 帧 CPU KV {h.bytes / 2**30:.2f} GiB"
                    )
                    last = time.monotonic()
        router = Router(h, self.sink, self.tokens)
        if (
            len(router.pool) < max(KS)
            or h.clock != self.sink + len(frames) * self.tokens
        ):
            raise ValueError("Not enough historical blocks or wrong frame count")
        if not keys.isfinite().all():
            raise ValueError("Invalid layer index")
        return batch, router, attn, keys

    def branch(self, batch, router, prompt, offset, blocks, limit=None):
        device = self.model.device
        sync(device)
        start = time.perf_counter()
        ids, counts = additive_ids(router, blocks, limit)
        cache = isolated(batch.cache)
        restored, size = router.fill(cache, ids, device)
        if (
            restored != sum(counts)
            or len(ids) != self.short + restored
            or cache.get_seq_length() != len(ids)
        ):
            raise ValueError("Invalid expanded cache")
        probe = self.probe(prompt, offset)
        sync(device)
        ready = time.perf_counter()
        pred = self.predict(cache, probe)
        stop = time.perf_counter()
        return dict(
            **pred,
            blocks=blocks[: len(counts)],
            counts=counts,
            past_tokens=len(ids),
            restored=restored,
            bytes=size,
            prepare_ms=1000 * (ready - start),
            answer_ms=1000 * (stop - start),
        ), ids

    def retrieve(self, batch, router, attn, keys, prompt, stem, offset, combos):
        # Probe is shared by all K. Charge it once per standalone Multi query.
        indices = combos["multi"]
        sync(self.model.device)
        start = time.perf_counter()
        length = len(self.tok.encode(stem, add_special_tokens=False))
        probe = self.probe(prompt, offset)
        if not 0 < length <= probe[0].size(1):
            raise ValueError("Invalid stem length")
        with capture([a.q_norm for a in attn]) as taps:
            branch = batch.subset([0])
            pred = self.predict(branch.cache, probe)
        del branch
        middle = time.perf_counter()
        _, std = layer_scores(keys, attn, taps, length, indices)
        score = std.mean(0).cpu().numpy()
        multi = best(score, router.pool)
        end = time.perf_counter()
        # Additional C3 diagnostics are excluded from Multi serving time.
        raw, standard = layer_scores(keys, attn, taps, length, range(len(attn)))
        ranks = {"multi": multi}
        for name, ix in combos.items():
            if name != "multi":
                ranks[name] = best(standard[ix].mean(0).cpu().numpy(), router.pool)
        if not raw.isfinite().all():
            raise ValueError("Invalid layer scores")
        timing = {
            "probe_ms": 1000 * (middle - start),
            "rank_ms": 1000 * (end - middle),
            "probe_prediction": pred["prediction"],
        }
        return ranks, raw.cpu().numpy(), timing

    def ask(self, batch, router, attn, keys, item, offset, combos, number):
        prompt = item["prompt"]

        def base():
            return self.branch(batch, router, prompt, offset, [])[0]

        if number % 2 == 0:
            resident = base()
        ranks, raw, timing = self.retrieve(
            batch, router, attn, keys, prompt, item["stem"], offset, combos
        )
        if number % 2:
            resident = base()
        order = ranks["multi"].tolist()
        perm = router.pool.tolist()
        random.Random(f"{self.seed}:{item['question_id']}").shuffle(perm)
        plans = {}
        for k in KS:
            plans[f"multi{k}"] = (order[:k], None)
            plans[f"random{k}"] = (perm[:k], None)
            plans[f"volume{k}"] = (perm, int(router.cold[order[:k]].sum()))
        plans["first3"] = (ranks["L" + str(attn[0].layer_idx)][:3].tolist(), None)

        # Annotations enter only after label-free ranks and automatic plans are frozen.
        span = evidence_span(item, self.tokens, self.sink)
        evidence = np.zeros(len(keys), dtype=np.int32)
        for row in range(*span):
            if row not in router.hot:
                evidence[(row - self.sink) // (2 * self.tokens)] += 1
        plans["oracle24"] = (oracle(order[:24], evidence), None)
        plans["oracle_all"] = (oracle(order, evidence), None)
        modes = {
            "resident": dict(**resident, **audit(router.h.hot, router.h.hot, span))
        }
        names = list(plans)
        shift = number % len(names)
        for name in names[shift:] + names[:shift]:
            pred, ids = self.branch(batch, router, prompt, offset, *plans[name])
            modes[name] = dict(**pred, **audit(router.h.hot, ids, span))
        ranking = {name: ids[:24].tolist() for name, ids in ranks.items()}
        return (
            dict(**item, offset=offset, ranking=ranking, modes=modes, **timing),
            raw,
            evidence,
        )

    def replay(self, frames, items, codec):
        if not items or any(
            q["at"] != len(frames) or q["video"] != items[0]["video"] for q in items
        ):
            raise ValueError("Expected shared end-of-video questions")
        start = time.perf_counter()
        batch, router, attn, keys = self.ingest_layers(frames, codec)
        ingest = time.perf_counter() - start
        layers = [a.layer_idx for a in attn]
        combos = combinations(layers)
        offset = int(frames[-1][1].max()) + 1
        signals = {"cold": router.cold, "layers": np.array(layers)}
        records = []
        for i, item in enumerate(items):
            record, raw, evidence = self.ask(
                batch, router, attn, keys, item, offset, combos, i
            )
            records.append(record)
            signals[f"{i}_cos"] = raw
            signals[f"{i}_missing"] = evidence
            print(
                f"  问题 {i + 1}/{len(items)} · Top24 新增 {record['modes']['multi24']['restored']} 行"
            )
        row_bytes = sum(
            x[0, :, 0].numel() * x.element_size()
            for layer in batch.cache.layers
            if hasattr(layer, "keys")
            for x in (layer.keys, layer.values)
        )
        return {
            "records": records,
            "layers": layers,
            "ingest_s": ingest,
            "kv_row_bytes": row_bytes,
            "transfer_row_bytes": router.h.bytes // len(router.h.location),
            "archive_bytes": router.h.bytes,
            "index_bytes": keys.numel() * keys.element_size(),
        }, signals
