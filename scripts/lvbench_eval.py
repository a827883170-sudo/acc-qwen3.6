"""One DeltaS trajectory per video, shared by all LVBench questions and swaps."""

import random
import time
from types import SimpleNamespace

import torch
from deltas_events import EventBatch
from history_memory import Experiment, join
from lvbench_swap import plan
from ovos_eval import spaced
from ovos_study import audit, candidates, evidence_span, oracle_blocks, target
from torch.nn import functional as F


def similarities(history, attn, queries, length):
    # Identical pooling, grouped heads, pre-RoPE keys and cosine to ovos_study.rank.
    # Include resident events to be able to price both sides of a proposed swap.
    q = queries[0][0, :length].float().mean(0)
    q = q.reshape(-1, attn.num_key_value_groups, attn.head_dim).mean(1)
    keys = torch.stack([e.key_sum for e in history.events])
    scores = F.cosine_similarity(keys, q.flatten().cpu()[None], dim=1)
    if not scores.isfinite().all():
        raise ValueError("Nonfinite event score")
    return scores.tolist()


def reset_indices(row, window, k, seed):
    """Three equal-size inputs: tail, random history + tail, labelled history + tail."""
    at = row["at"]
    first, end = row["evidence"]
    pool = range((at - window) // 2)
    rng = random.Random(f"reset:{seed}:{row['question_id']}")
    draw = rng.sample(pool, k)
    known = spaced(range(first // 2, (end + 1) // 2), k)
    if not known or any(i not in pool for i in known):
        raise ValueError("Evidence is not fully outside the recent window")
    # Only the labelled control uses timestamps. Complete short references with
    # the same random pool, keeping exactly k old blocks in both controls.
    oracle = (known + [i for i in draw if i not in known])[:k]

    def indices(blocks):
        return [i for j in sorted(blocks) for i in (2 * j, 2 * j + 1)] + list(
            range(at - window + 2 * k, at)
        )

    return {
        "reset_recent": list(range(at - window, at)),
        "reset_random": indices(draw),
        "reset_oracle": indices(oracle),
    }


class LVExperiment(Experiment):
    def __init__(self, model, tok, prefix, tokens, args):
        super().__init__(model, tok, prefix, tokens, args)
        self.window = self.limits[args.short]
        self.protect = args.protected * tokens
        self.margin = args.margin
        if self.window < args.protected + self.topk * 2:
            raise ValueError("Top-K and protected tail exceed the window")

    def controls(self, row, frames):
        inputs = reset_indices(row, self.window, self.topk, self.seed)
        # Assign consecutive coordinates for every fresh reset. No GDN, conv or
        # visual KV from the original history enters these comparisons.
        tail = frames[-self.window :]
        modes = {}
        for name, ids in {"text": [], **inputs}.items():
            parts = [(frames[i][0], tail[j][1]) for j, i in enumerate(ids)]
            start = time.perf_counter()
            result = self.reset(parts, row["prompt"])
            modes[name] = dict(
                **result, frames=ids, query_ms=(time.perf_counter() - start) * 1000
            )
        return modes

    def answer(self, batch, row, offset):
        h = batch.histories[0]
        span = evidence_span(row, self.tokens, self.sink)
        block = 2 * self.tokens
        if (
            len(h.hot) != self.sink + self.tokens * self.window
            or h.clock != self.sink + row["at"] * self.tokens
        ):
            raise ValueError("Unexpected stream length")
        queries = []
        attn = batch.attn
        start = time.perf_counter()
        probe = self.probe(row["prompt"], offset)
        hook = attn.q_norm.register_forward_hook(lambda m, x, y: queries.append(y))
        try:
            base = self.predict(batch.subset([0]).cache, probe)
        finally:
            hook.remove()
        # predict() has synchronized the GPU by reading option logits to CPU.
        base_ms = (time.perf_counter() - start) * 1000
        modes = {
            "deltas": dict(
                **base,
                query_ms=base_ms,
                blocks=[],
                restored=0,
                bytes=0,
                **audit(h.hot, h.hot, span),
            )
        }
        start = time.perf_counter()
        pool = candidates(h, self.sink, block, "deltas")
        if len(pool) < self.topk:
            raise ValueError("Not enough cold candidates")
        common_ms = base_ms + (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        length = len(self.tok.encode(row["stem"], add_special_tokens=False))
        scores = similarities(h, attn, queries, length)
        order = sorted(pool, key=scores.__getitem__, reverse=True)
        top = order[: self.topk]
        rank_ms = (time.perf_counter() - start) * 1000

        def evaluate(name, chosen, planning_ms, ids=None):
            start = time.perf_counter()
            if ids is None:
                ids = target(h, chosen, self.sink, self.protect)
            if chosen:
                branch = batch.subset([0])
                n, size = h.materialize(branch.cache, ids)
                pred = self.predict(branch.cache, probe)
            else:
                # No copy, no materialization, no second forward when k=0.
                pred, n, size = base, 0, 0
            ms = common_ms + planning_ms + (time.perf_counter() - start) * 1000
            if (
                len(ids) != len(h.hot)
                or ids != sorted(set(ids))
                or n != len(set(ids) - set(h.hot))
                or bool(n) != bool(chosen)
            ):
                raise ValueError("Inconsistent budget or transfer")
            modes[name] = dict(
                **pred,
                blocks=chosen,
                restored=n,
                bytes=size,
                query_ms=ms,
                **audit(h.hot, ids, span),
            )
            return ids

        original_ids = evaluate("event", top, rank_ms)
        start = time.perf_counter()
        targets, trace, best = plan(
            h, top, scores, self.sink, self.protect, block, self.margin
        )
        bidir_ms = rank_ms + (time.perf_counter() - start) * 1000
        # Same planner, but force its K=3 proposal for the eviction-only ablation.
        evaluate("forced", top, bidir_ms, targets[-1])
        evaluate("bidir", top[:best], bidir_ms, targets[best])
        # At W11, 3 fully cold blocks fill all unprotected slots. Also compare
        # victims at the *actual* K, where the planner may have more choice.
        matched_ids = evaluate("matched", top[:best], bidir_ms)
        start = time.perf_counter()
        draw = random.Random(f"{self.seed}:{row['question_id']}").sample(
            pool, self.topk
        )
        evaluate("random", draw, (time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        oracle = oracle_blocks(h, order, span, self.topk)
        evaluate("oracle", oracle, rank_ms + (time.perf_counter() - start) * 1000)
        return modes, {
            "candidates": len(pool),
            "top": top,
            "scores": [scores[i] for i in top],
            "k": best,
            "changed_victims_k3": len(set(original_ids) - set(targets[-1])),
            "changed_victims_selected": len(set(matched_ids) - set(targets[best])),
            "proposals": trace,
            "rank_ms": rank_ms,
            "plan_ms": bidir_ms - rank_ms,
        }

    def replay(self, frames, items):
        if not items or any(
            x["at"] != len(frames) or x["video"] != items[0]["video"] for x in items
        ):
            raise ValueError("Expected end-of-video queries on a single video")
        args = SimpleNamespace(
            sink=self.sink,
            budget=self.sink + self.window * self.tokens,
            buckets=4,
            recent=self.protect,
            event_blocks=1,
        )
        batch = EventBatch(self.model, [self.prefix], args)
        h = batch.histories[0]
        h.rng.seed(self.seed)
        started = last = time.monotonic()
        for t in range(0, len(frames), 2):
            batch.append([join(frames[t : t + 2])])
            if time.monotonic() - last >= 30:
                last = time.monotonic()
                print(
                    f"  DeltaS {min(t + 2, len(frames))}/{len(frames)} frames, CPU KV {h.bytes / 2**30:.2f} GiB"
                )
        ingest = time.monotonic() - started
        offset = int(frames[-1][1].max()) + 1
        print(f"  Answering {len(items)} questions · CPU KV {h.bytes / 2**30:.2f} GiB")
        rows = []
        for item in items:
            modes, decision = self.answer(batch, item, offset)
            modes.update(self.controls(item, frames))
            rows.append(
                dict(
                    **item,
                    window=self.window,
                    expired=len(frames) - self.window,
                    decision=decision,
                    modes=modes,
                )
            )
        return {"records": rows, "ingest_s": ingest, "archive_bytes": h.bytes}
