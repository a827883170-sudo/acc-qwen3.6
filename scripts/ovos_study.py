"""Fixed-cohort OVO-S-Bench experiment on independent Recent and DeltaS trajectories."""

import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import torch
from deltas_events import EventBatch
from deltas_stream import load
from history_experiment import Vision
from history_memory import Experiment, RecentHistory, join
from ovos_eval import decode, spaced
from ovos_study_report import (
    BLOCK_K,
    PROTECTED,
    SWEEP,
    WINDOWS,
    event_name,
    report,
    validate,
)
from torch.nn import functional as F

from repro.window_sweep import save


def evidence_span(item, tokens, sink):
    """Contiguous half-open absolute token interval, including both frame delimiters."""
    start, end = item["evidence"]
    frames = [i for i in range(item["at"]) if start <= i + 0.5 <= end]
    if not frames:
        raise ValueError(f"{item['question_id']}: no sampled evidence")
    return sink + frames[0] * tokens, sink + (frames[-1] + 1) * tokens


def candidates(history, sink, block, policy):
    # Each Event here is one two-frame block. DeltaS can evict only part of it.
    counts = Counter((i - sink) // block for i in history.hot[sink:])
    complete = (history.clock - sink) // block
    limit = 1 if policy == "recent" else block
    return [j for j in range(complete) if counts[j] < limit]


def target(history, selected, sink, protect):
    """Use the same priority/tie break as History.plan, also for random and oracle."""
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate blocks")
    keep = set(history.hot[:sink] + history.hot[-protect:])
    for j in selected:
        e = history.events[j]
        keep.update(range(e.start, e.stop))
    slots = len(history.hot) - len(keep)
    if slots < 0:
        raise ValueError("Swap exceeds available KV capacity")
    ranked = sorted(zip(history.priority, history.hot), reverse=True)
    others = (i for _, i in ranked if i not in keep)
    keep.update(islice(others, slots))
    if len(keep) != len(history.hot):
        raise ValueError("Swap changed resident KV size")
    return sorted(keep)


def oracle_blocks(history, ranked, span, k):
    """Prioritize blocks that can *restore* evidence, filling spare slots by rank."""
    left, right = span
    relevant = []
    for j in sorted(ranked):
        e = history.events[j]
        overlap = range(max(e.start, left), min(e.stop, right))
        if any(i in history.location for i in overlap):
            relevant.append(j)
    chosen = spaced(relevant, k)
    return chosen + [j for j in ranked if j not in chosen][: k - len(chosen)]


def oracle_frames(at, window, span, sink, tokens):
    # A fresh reference uses complete evidence frames plus a contiguous recent tail.
    first = (span[0] - sink) // tokens
    stop = (span[1] - sink) // tokens
    if stop > at - window:
        raise ValueError("Evidence must be outside the entire Recent window")
    blocks = spaced(range(first // 2, (stop + 1) // 2), BLOCK_K)
    past = [i for j in blocks for i in (2 * j, 2 * j + 1)]
    return past + list(range(at - window + len(past), at))


def audit(before, after, span):
    left, right = span
    original = {i for i in before if left <= i < right}
    final = {i for i in after if left <= i < right}
    return {
        "evidence_tokens": right - left,
        "before": len(original),
        "after": len(final),
        "added": len(final - original),
        "lost": len(original - final),
    }


def rank(history, attn, queries, length, pool):
    q = queries[0][0, :length].float().mean(0)
    q = q.reshape(-1, attn.num_key_value_groups, attn.head_dim).mean(1)
    keys = torch.stack([history.events[j].key_sum for j in pool])
    sim = F.cosine_similarity(keys, q.flatten().cpu()[None], dim=1)
    if not sim.isfinite().all():
        raise ValueError("Non-finite retrieval score")
    return [pool[i] for i in torch.argsort(sim, descending=True, stable=True).tolist()]


class Study(Experiment):
    def answer(self, batch, item, policy, window, frames, ks):
        h = batch.histories[0]
        attn = batch.attn
        span = evidence_span(item, self.tokens, self.sink)
        if (
            len(h.hot) != self.sink + window * self.tokens
            or h.clock != self.sink + item["at"] * self.tokens
        ):
            raise ValueError(
                "Expected a full cache with exactly the available video prefix"
            )
        modes = {}
        queries = []
        # CPU readback in predict() synchronizes all preceding CUDA work on this stream.
        start = time.perf_counter()
        prompt = item["prompt"]
        probe = self.probe(prompt, int(frames[item["at"] - 1][1].max()) + 1)
        hook = attn.q_norm.register_forward_hook(lambda m, x, out: queries.append(out))
        try:
            base = self.predict(batch.subset([0]).cache, probe)
        finally:
            hook.remove()
        base_ms = 1000 * (time.perf_counter() - start)
        modes[policy] = {
            **base,
            "query_ms": base_ms,
            "restored": 0,
            "bytes": 0,
            "blocks": [],
            **audit(h.hot, h.hot, span),
        }
        start = time.perf_counter()
        pool = candidates(h, self.sink, 2 * self.tokens, policy)
        if len(pool) < max(ks):
            raise ValueError(
                f"{item['question_id']}: only {len(pool)} restorable blocks"
            )
        pool_ms = 1000 * (time.perf_counter() - start)
        start = time.perf_counter()
        length = len(self.tok.encode(item["stem"], add_special_tokens=False))
        order = rank(h, attn, queries, length, pool)
        rank_ms = 1000 * (time.perf_counter() - start)

        def restore(name, ids, planning_ms):
            start = time.perf_counter()
            wanted = target(h, ids, self.sink, batch.args.recent)
            branch = batch.subset([0])
            n, size = h.materialize(branch.cache, wanted)
            pred = self.predict(branch.cache, probe)
            query_ms = (
                base_ms + pool_ms + planning_ms + 1000 * (time.perf_counter() - start)
            )
            if (
                n != len(set(wanted) - set(h.hot))
                or not 0 < n <= 2 * len(ids) * self.tokens
            ):
                raise ValueError("Invalid transfer accounting")
            modes[name] = {
                **pred,
                "blocks": ids,
                "restored": n,
                "bytes": size,
                "query_ms": query_ms,
                **audit(h.hot, wanted, span),
            }

        if policy == "recent":
            restore("recent_event", order[:BLOCK_K], rank_ms)
        else:
            for k in ks:
                if k:
                    restore(event_name(k), order[:k], rank_ms)
            start = time.perf_counter()
            rng = random.Random(f"{self.seed}:{item['question_id']}")
            draw = rng.sample(pool, BLOCK_K)
            restore("deltas_random", draw, 1000 * (time.perf_counter() - start))
            start = time.perf_counter()
            oracle = oracle_blocks(h, order, span, BLOCK_K)
            restore(
                "deltas_oracle", oracle, rank_ms + 1000 * (time.perf_counter() - start)
            )

            start = time.perf_counter()
            indices = oracle_frames(item["at"], window, span, self.sink, self.tokens)
            ref = self.reset([frames[i] for i in indices], prompt)
            modes["oracle_reset"] = {
                **ref,
                "frames": indices,
                "query_ms": 1000 * (time.perf_counter() - start),
            }
        return modes, len(pool)

    def trajectory(self, frames, rows, policy, window, ks):
        args = SimpleNamespace(
            sink=self.sink,
            budget=self.sink + self.tokens * window,
            buckets=4,
            recent=PROTECTED * self.tokens,
            event_blocks=1,
        )
        batch = EventBatch(self.model, [self.prefix], args)
        if policy == "recent":
            batch.histories[0] = RecentHistory(self.sink, len(frames) * self.tokens)
        batch.histories[0].rng.seed(self.seed)
        scheduled = defaultdict(list)
        for row in rows:
            scheduled[row["at"]].append(row)
        labels = self.labels
        peak = 0

        def ask(at, branch):
            nonlocal peak
            peak = max(peak, branch.histories[0].bytes)
            for row in scheduled[at]:
                self.labels = labels[: row["options"]]
                modes, n = self.answer(branch, row, policy, window, frames, ks)
                row["modes"].update(modes)
                row["candidates"][policy] = n

        try:
            last = time.monotonic()
            end = max(scheduled)
            for t in range(0, end, 2):
                if time.monotonic() - last >= 45:
                    print(f"  {window} frames/{policy}: {t}/{end}s", flush=True)
                    last = time.monotonic()
                if t + 1 in scheduled:
                    odd = batch.subset([0], fork_history=True)
                    odd.append([frames[t]])
                    ask(t + 1, odd)
                    del odd
                if t + 2 <= end:
                    batch.append([join(frames[t : t + 2])])
                    if t + 2 in scheduled:
                        ask(t + 2, batch)
        finally:
            self.labels = labels
        return peak

    def run_window(self, frames, items, budget):
        window = self.limits[budget]
        ks = SWEEP if window == 90 else (BLOCK_K,)
        if window < PROTECTED + 2 * max(ks):
            raise ValueError("Insufficient room for protected recent frames and Top-K")
        rows = []
        for item in items:
            if item["at"] > len(frames) or item["gap"] <= 90:
                raise ValueError("Invalid question for the >90 second cohort")
            rows.append(
                {
                    **item,
                    "window": budget,
                    "expired": item["at"] - window,
                    "modes": {},
                    "candidates": {},
                }
            )
        archive = {}
        # Each policy has its own ingest trajectory. The shared video embeddings
        # are read-only. Release the first CPU archive before starting the next.
        for policy in ("recent", "deltas"):
            archive[policy] = self.trajectory(frames, rows, policy, window, ks)
        return rows, archive


@torch.inference_mode()
def run_study(args, groups):
    code = hashlib.sha256()
    for file in (
        "ovos.py",
        "ovos_data.py",
        "ovos_eval.py",
        "ovos_study.py",
        "ovos_study_report.py",
        "deltas_events.py",
        "deltas_stream.py",
        "history_experiment.py",
        "history_memory.py",
    ):
        code.update(Path(__file__).with_name(file).read_bytes())
    config = {
        "study": "ovos-deltas-v1",
        "model": args.model,
        "seed": args.seed,
        "torch": str(torch.__version__),
        "code": code.hexdigest(),
        "budgets": list(WINDOWS),
        "topk": BLOCK_K,
        "sweep": list(SWEEP),
        "protected_frames": PROTECTED,
        "min_gap": 90,
        "buckets": 4,
        "ids": [[r["question_id"] for r in g] for g in groups],
        "data": hashlib.sha256(json.dumps(groups).encode()).hexdigest(),
    }
    manifest = args.out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError("Study configuration changed, choose a new --out")
    elif any(args.out.glob("w*/*.json")):
        raise ValueError("Study checkpoints without manifest, choose a new --out")
    else:
        save(manifest, config)
    exp = None
    for i, group in enumerate(groups):
        pending = {}
        for budget, window in WINDOWS.items():
            dest = args.out / f"w{window}" / f"{i:04d}.json"
            if dest.exists():
                validate(json.loads(dest.read_text()), config["ids"][i], budget)
            else:
                pending[budget] = dest
        if not pending:
            continue
        if exp is None:
            model, tok, proc = load(args.model)
            vision = Vision(model, tok, proc)
            params = SimpleNamespace(
                budgets=list(WINDOWS), short=min(WINDOWS), topk=BLOCK_K, seed=args.seed
            )
            exp = Study(model, tok, vision.prefix, vision.tokens, params)
            if exp.limits != WINDOWS or vision.tokens != 182:
                raise ValueError(f"Check image processor: frame limits {exp.limits}")
        video = group[0]["video"]
        end = group[-1]["at"]
        print(
            f"[{i + 1}/{len(groups)}] {video} {end} frames, {len(group)} queries",
            flush=True,
        )
        frames = decode(vision, args.dataset / "videos" / video, end)
        for budget, dest in pending.items():
            print(f"  W={WINDOWS[budget]}, {budget} tokens", flush=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            rows, archive = exp.run_window(frames, group, budget)
            torch.cuda.synchronize()
            data = {
                "records": rows,
                "archive": archive,
                "seconds": time.perf_counter() - start,
                "peak_GiB": torch.cuda.max_memory_allocated() / 2**30,
            }
            validate(data, config["ids"][i], budget)
            dest.parent.mkdir(exist_ok=True)
            save(dest, data)
            print(f"  saved {dest} in {data['seconds']:.1f}s", flush=True)
        del frames
    report(args.out)
