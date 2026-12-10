"""Capacity of independent resident streams on one shared model, serial round-robin scheduler."""

import argparse
import gc
import json
import time

import torch
from PIL import Image

from deltas_stream import POLICIES, Stream, load, options, validate
from repro.performance import stats
from repro.run import positions


class Fixture:
    """Decoded 224px frames; run the real vision tower for every measured stream and frame."""

    def __init__(self, model, tok, processor):
        self.model = model
        image = Image.new("RGB", (224, 224), (96, 128, 160))
        self.data = processor(images=[image], return_tensors="pt").to(model.device)
        grid = self.data.image_grid_thw
        vc = model.config
        count = int(grid.prod()) // vc.vision_config.spatial_merge_size**2
        ids = torch.tensor(
            [[vc.vision_start_token_id, *([vc.image_token_id] * count), vc.vision_end_token_id]],
            device=model.device,
        )
        self.emb = model.get_input_embeddings()(ids)
        self.mask = ids == vc.image_token_id
        pos, _ = model.model.get_rope_index(
            input_ids=ids, mm_token_type_ids=self.mask.long(), image_grid_thw=grid
        )
        self.frame_span = int(pos.max()) + 1
        self.pos = torch.cat([pos, pos + self.frame_span], -1)
        prefix = tok.encode("<|im_start|>user\n", return_tensors="pt").to(model.device)
        self.prefix = model.get_input_embeddings()(prefix), positions(prefix, 0)
        self.query_ids = tok.encode(
            "What is happening? Answer briefly.<|im_end|>\n<|im_start|>assistant\n",
            return_tensors="pt",
            add_special_tokens=False,
        ).to(model.device)
        self.query_emb = model.get_input_embeddings()(self.query_ids)
        self.cached = self.encode()

    def encode(self):
        parts = []
        for _ in range(2):
            feats = self.model.model.get_image_features(
                self.data.pixel_values.to(self.model.dtype), self.data.image_grid_thw
            ).pooler_output
            emb = self.emb.clone()
            emb[self.mask] = torch.cat(feats).to(emb.dtype)
            parts.append(emb)
        return torch.cat(parts, 1)

    def offset(self, i):
        return self.prefix[0].size(1) + 2 * self.frame_span * i


def trial(model, fixture, a, policy, n):
    stream = Stream(model, fixture.prefix, a, policy)
    while not stream.evictions:
        stream.append((fixture.cached, fixture.pos + fixture.offset(stream.step)))
    streams = [stream] + [stream.fork() for _ in range(n - 1)]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    service, finishes, questions = [], [], []
    debt = 0.0
    period = 2000 / a.fps
    for step in range(a.rounds):
        start = time.perf_counter()
        for i, s in enumerate(streams):
            emb = fixture.encode()
            s.append((emb, fixture.pos + fixture.offset(s.step)))
            if (step + i) % a.query_every == 0:
                probe = fixture.query_emb, positions(fixture.query_ids, fixture.offset(s.step))
                s.answer(probe)
                questions.append(debt + 1000 * (time.perf_counter() - start))
            torch.cuda.synchronize()
            finishes.append(debt + 1000 * (time.perf_counter() - start))
        elapsed = 1000 * (time.perf_counter() - start)
        service.append(elapsed)
        debt = max(0.0, debt + elapsed - period)
    q95 = stats(questions)["p95"]
    return dict(
        streams=n,
        fit=True,
        realtime=max(finishes) <= period and q95 <= a.query_slo_ms,
        peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
        round_ms=stats(service),
        completion_p95_ms=stats(finishes)["p95"],
        latest_completion_ms=max(finishes),
        question_arrival_to_logits_p95_ms=q95,
        final_backlog_ms=debt,
    )


def upper_bound(check, limit):
    lo, hi = 0, 1
    while hi <= limit and check(hi):
        lo = hi
        if lo == limit:
            return lo
        hi = min(limit, 2 * lo)
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if check(mid):
            lo = mid
        else:
            hi = mid
    return lo


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--max-streams", type=int, default=64)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--query-every", type=int, default=4, help="one query per stream every N blocks")
    p.add_argument("--query-slo-ms", type=float, default=2000.0)
    p.add_argument("--output", default="deltas-capacity.jsonl")
    a = p.parse_args()
    validate(a)
    if (
        min(a.rounds, a.query_every, a.max_streams, a.fps, a.query_slo_ms) <= 0
        or a.rounds < a.query_every
    ):
        p.error("Use positive limits and rounds >= query-every")
    with open(a.output, "x") as out:

        def write(**row):
            print(json.dumps(row), flush=True)
            print(json.dumps(row), file=out, flush=True)

        model, tok, proc = load(a.model)
        fixture = Fixture(model, tok, proc)
        write(
            kind="config",
            gpu=torch.cuda.get_device_name(),
            free_bytes=torch.cuda.mem_get_info()[0],
            block_tokens=fixture.cached.shape[1],
            settings=vars(a),
        )
        for policy in POLICIES:
            results = {}

            def measure(n):
                if n not in results:
                    gc.collect()
                    torch.cuda.empty_cache()
                    try:
                        row = trial(model, fixture, a, policy, n)
                    except torch.cuda.OutOfMemoryError:
                        row = dict(streams=n, fit=False, realtime=False)
                    results[n] = row
                    write(kind="trial", policy=policy, **row)
                return results[n]

            fit = upper_bound(lambda n: measure(n)["fit"], a.max_streams)
            live = upper_bound(lambda n: measure(n)["realtime"], fit) if fit else 0
            live = max([live] + [n for n, r in results.items() if r["realtime"]])
            write(
                kind="capacity",
                policy=policy,
                max_tested_fit=fit,
                max_tested_realtime=live,
                reached_search_limit=fit == a.max_streams,
            )


if __name__ == "__main__":
    main()
