"""Paired event-memory QA and single-GPU batch capacity calibration."""

import argparse
import fcntl
import gc
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from deltas_capacity import Fixture, upper_bound
from deltas_events import EventBatch
from deltas_stream import (
    decode_session,
    effective_items,
    load,
    media_version,
    options,
    validate,
)
from PIL import Image

from repro.benchmark import letter_ids
from repro.full_stream import pair_frames
from repro.performance import stats
from repro.quality import compare
from repro.run import positions
from repro.stream_data import read_dataset
from repro.window_sweep import save


def setup(p):
    options(p)
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--event-blocks", type=int, default=4)
    p.add_argument("--event-cos", type=float, default=0.85)
    p.add_argument(
        "--archive-gib",
        type=float,
        default=8,
        help="host KV payload limit per active cohort, excluding embeddings and metadata",
    )


def signature(a, model):
    keys = [
        "model",
        "budget",
        "sink",
        "recent",
        "buckets",
        "topk",
        "event_blocks",
        "event_cos",
        "archive_gib",
    ]
    return {
        "settings": {k: getattr(a, k) for k in keys},
        "gpu": torch.cuda.get_device_name(),
        "gpu_bytes": torch.cuda.get_device_properties(0).total_memory,
        "dtype": str(model.dtype),
        "torch": str(torch.__version__),
        "implementation": hashlib.sha256(
            b"".join(
                Path(__file__).with_name(f).read_bytes()
                for f in ("deltas_events.py", "event_stream.py", "deltas_stream.py")
            )
        ).hexdigest(),
    }


def bytes_per_token(model):
    cfg = model.model.language_model.config
    return (
        cfg.layer_types.count("full_attention")
        * 2
        * cfg.num_key_value_heads
        * cfg.head_dim
        * next(model.parameters()).element_size()
    )


def archive_requirement(model, a, lengths):
    return bytes_per_token(model) * sum(max(0, n - a.budget) for n in lengths)


def check_host(required, a):
    if required > a.archive_gib * 2**30:
        raise HostCapacity(f"archive needs {required / 2**30:.2f} GiB, limit {a.archive_gib:g} GiB")


class HostCapacity(Exception):
    pass


def scored(batch, idx, frame_pos, requests, model, tok, labels, a, branch_ms):
    rows = []
    for item in requests:
        stem = item["prompt"].partition("\nA. ")[0]
        stem_tokens = len(tok.encode(stem, add_special_tokens=False))
        text = tok.encode(
            item["prompt"] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
            return_tensors="pt",
        ).to(model.device)
        probe = model.get_input_embeddings()(text), positions(text, frame_pos)
        hot, event, audit = batch.answer(idx, probe, max(1, stem_tokens))
        modes = {}
        for name, logits, ms in (
            ("deltas", hot, audit.pop("hot_ms")),
            ("event", event, audit.pop("event_ms")),
        ):
            if not logits.isfinite().all():
                raise ValueError(f"Nonfinite logits for {item['id']}")
            scores = logits[labels]
            modes[name] = {
                "prediction": "ABCD"[int(scores.argmax())],
                "query_ms": ms + branch_ms,
                "option_logits": scores.tolist(),
            }
        rows.append(
            {
                "question_id": item["id"],
                "at": item["at"],
                "answer": item["answer"],
                "task": item["task"],
                "video": item["video"],
                "expired": batch.histories[idx].evictions,
                "window": a.budget,
                "modes": modes,
                "retrieval": audit,
            }
        )
    return rows


def cohort(model, tok, proc, members, a):
    active, prefixes, lengths = [], [], []
    for i, group in members:
        video = group[0]["video"]
        prefix, frames, items, excluded = decode_session(model, tok, proc, group, a)
        result = {
            "records": [],
            "excluded": excluded,
            "media_version": media_version(video),
            "encoded_frames": len(frames),
            "archive_kv_bytes": 0,
        }
        if not items:
            save(a.out / f"{i:04d}.json", result)
            continue
        schedule = defaultdict(list)
        for item in items:
            schedule[item["at"]].append(item)
        lengths.append(prefix[0].size(1) + sum(x.shape[1] for x, _ in frames))
        active.append((i, frames, schedule, result))
        prefixes.append(prefix)
    if not active:
        return
    # One transient odd-frame branch may archive at most one additional frame.
    odd_extra = max(f[0][0].size(1) for _, f, _, _ in active) * bytes_per_token(model)
    check_host(archive_requirement(model, a, lengths) + odd_extra, a)
    batch = EventBatch(model, prefixes, a)
    labels = letter_ids(tok)
    t = 0

    def query(stream, row, entry, at, branch_ms=0):
        _, frames, schedule, result = entry
        if at in schedule:
            position = int(frames[at - 1][1].max()) + 1
            result["records"].extend(
                scored(stream, row, position, schedule[at], model, tok, labels, a, branch_ms)
            )

    def retain(rows):
        nonlocal active, batch
        if len(rows) < len(active):
            batch = batch.subset(rows) if rows else None
            active = [active[k] for k in rows]

    def finish(entry, history):
        i, frames, schedule, result = entry
        if sorted(r["question_id"] for r in result["records"]) != sorted(
            r["id"] for requests in schedule.values() for r in requests
        ):
            raise RuntimeError(f"Incomplete question schedule: {i}")
        result["archive_kv_bytes"] = history.bytes
        save(a.out / f"{i:04d}.json", result)
        print(
            f"Saved video {i + 1}, {len(frames)} sampled frames, {len(result['records'])} answers",
            flush=True,
        )

    while active:
        remaining = []
        for j, entry in enumerate(active):
            _, frames, schedule, _ = entry
            if t + 1 in schedule:
                torch.cuda.synchronize()
                begin = time.perf_counter()
                branch = batch.subset([j], fork_history=True)
                branch.append([frames[t]])
                torch.cuda.synchronize()
                query(branch, 0, entry, t + 1, (time.perf_counter() - begin) * 1000)
                if len(frames) == t + 1:
                    finish(entry, branch.histories[0])
                del branch
            if len(frames) >= t + 2:
                remaining.append(j)
        retain(remaining)
        if not active:
            break
        parts = [pair_frames(frames[t : t + 2])[0] for _, frames, _, _ in active]
        batch.append(parts)
        t += 2
        remaining = []
        for j, entry in enumerate(active):
            query(batch, j, entry, t)
            if len(entry[1]) == t:
                finish(entry, batch.histories[j])
            else:
                remaining.append(j)
        retain(remaining)


def qa(model, tok, proc, a, config):
    if a.capacity_report:
        cap = json.loads(a.capacity_report.read_text())
        if cap["config"] != config or not cap.get("complete"):
            raise ValueError(
                "Capacity report is incomplete or differs from this model/GPU/configuration"
            )
        a.batch = cap["recommended_offline_batch"]
        if not a.batch:
            raise ValueError("No batch passed calibration")
    groups = [
        effective_items(g)
        for (split, _), g in read_dataset(
            a.dataset,
            next(
                d
                for d in (a.dataset / "annotations", a.dataset / "StreamingBench", a.dataset)
                if (d / "Real_Time_Visual_Understanding.csv").exists()
            ),
        ).items()
        if split == "Real_Time_Visual_Understanding"
    ]
    if a.videos is not None and not 1 <= a.videos <= len(groups):
        raise ValueError("Invalid --videos")
    groups = groups[: a.videos]
    manifest = {
        "config": config,
        "batch": a.batch,
        "data": hashlib.sha256(json.dumps(groups).encode()).hexdigest(),
    }
    path = a.out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Settings changed; use a separate --out")
    save(path, manifest)

    def complete(i, group):
        path = a.out / f"{i:04d}.json"
        if not path.exists():
            return False
        saved = json.loads(path.read_text())
        completed = sorted(
            (r["question_id"], r["at"]) for r in saved["records"] + saved["excluded"]
        )
        return completed == sorted((r["id"], r["at"]) for r in group) and saved[
            "media_version"
        ] == media_version(group[0]["video"])

    pending = [(i, group) for i, group in enumerate(groups) if not complete(i, group)]
    # Group similar durations to keep language-model batch rows occupied.
    pending.sort(key=lambda pair: max(r["at"] for r in pair[1]))
    image = proc(images=[Image.new("RGB", (224, 224))], return_tensors="pt")
    frame_tokens = (
        2 + int(image.image_grid_thw.prod()) // model.config.vision_config.spatial_merge_size**2
    )
    prefix_tokens = len(tok.encode("<|im_start|>user\n"))
    batches = []

    def run_members(members):
        lengths = [prefix_tokens + frame_tokens * max(r["at"] for r in g) for _, g in members]
        # Split before loading long videos into RAM. A singleton still goes through
        # verified media decoding: damaged tails can substantially reduce its real length.
        estimated = archive_requirement(model, a, lengths) + bytes_per_token(model) * frame_tokens
        if len(members) == 1 or estimated <= a.archive_gib * 2**30:
            try:
                cohort(model, tok, proc, members, a)
                batches.append(len(members))
                return
            except (HostCapacity, torch.cuda.OutOfMemoryError) as exc:
                if len(members) == 1:
                    raise
                print(f"Retrying smaller batches after {type(exc).__name__}", flush=True)
            # Release failed forward frames before retrying; resume videos already saved.
            gc.collect()
            torch.cuda.empty_cache()
            members = [(i, g) for i, g in members if not complete(i, g)]
        mid = (len(members) + 1) // 2
        for chunk in (members[:mid], members[mid:]):
            if chunk:
                run_members(chunk)

    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for j in range(0, len(pending), a.batch):
        print(
            f"Starting {j + 1}–{min(j + a.batch, len(pending))}/{len(pending)} pending videos",
            flush=True,
        )
        run_members(pending[j : j + a.batch])
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    sessions = [json.loads((a.out / f"{i:04d}.json").read_text()) for i in range(len(groups))]
    rows = [r for s in sessions for r in s["records"]]
    report = {
        "expected_questions": sum(map(len, groups)),
        "scored_questions": len(rows),
        "excluded": [r for s in sessions for r in s["excluded"]],
        "batch": a.batch,
    }
    if pending:
        report["last_measured_run"] = {
            "videos": len(pending),
            "wall_s": elapsed,
            "completed_cohort_sizes": batches,
            "sampled_frames_per_s": sum(sessions[i]["encoded_frames"] for i, _ in pending)
            / elapsed,
            "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
        }
    elif (a.out / "report.json").exists():
        previous = json.loads((a.out / "report.json").read_text())
        if "last_measured_run" in previous:
            report["last_measured_run"] = previous["last_measured_run"]
    for name, subset in (
        ("all", rows),
        ("after_eviction", [r for r in rows if r["expired"]]),
        ("swap_used", [r for r in rows if r["retrieval"]["restored_tokens"]]),
    ):
        if subset:
            report[name] = {
                "paired": compare(subset, "deltas", "event", 7),
                "restored_tokens": stats([r["retrieval"]["restored_tokens"] for r in subset]),
                "methods": {
                    m: {
                        "accuracy": sum(r["modes"][m]["prediction"] == r["answer"] for r in subset)
                        / len(subset),
                        "query_ms": stats([r["modes"][m]["query_ms"] for r in subset]),
                    }
                    for m in ("deltas", "event")
                },
            }
    save(a.out / "report.json", report)
    print("Report:", a.out / "report.json")


def trial(model, fixture, a, n):
    block_tokens = fixture.cached.size(1)
    warm = max(a.history_blocks, (a.budget + block_tokens - 1) // block_tokens + a.event_blocks + 1)
    check_host(
        archive_requirement(
            model, a, [fixture.prefix[0].size(1) + (warm + a.rounds) * block_tokens] * n
        ),
        a,
    )
    torch.cuda.reset_peak_memory_stats()
    batch = EventBatch(model, [fixture.prefix] * n, a)
    for i in range(warm):
        batch.append([(fixture.cached, fixture.pos + fixture.offset(i))] * n)
    probe = fixture.query_emb, positions(fixture.query_ids, fixture.offset(batch.step))
    batch.answer(0, probe, fixture.query_ids.size(1))
    torch.cuda.synchronize()
    period = 2000 / a.fps
    debt = 0.0
    queries, completions, rounds, swaps = [], [], [], []
    for i in range(a.rounds):
        start = time.perf_counter()
        parts = [(fixture.encode(), fixture.pos + fixture.offset(batch.step)) for _ in range(n)]
        batch.append(parts)
        if i % a.query_every == 0:
            probe = fixture.query_emb, positions(fixture.query_ids, fixture.offset(batch.step))
            for j in range(n):
                _, _, row = batch.answer(j, probe, fixture.query_ids.size(1))
                queries.append(debt + (time.perf_counter() - start) * 1000)
                swaps.append(row["restored_tokens"])
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        rounds.append(elapsed)
        completions.append(debt + elapsed)
        debt = max(0, debt + elapsed - period)
    q95 = stats(queries)["p95"]
    exercised = all(s > 0 for s in swaps) or a.topk == 0
    return {
        "batch": n,
        "fit": True,
        "exercised": exercised,
        "realtime": exercised and max(completions) <= period and q95 <= a.query_slo_ms,
        "sampled_frames_per_s": 2000 * n * len(rounds) / sum(rounds),
        "round_ms": stats(rounds),
        "burst_query_p95_ms": q95,
        "restored_tokens": stats(swaps),
        "warm_blocks": warm,
        "archive_GiB": sum(h.bytes for h in batch.histories) / 2**30,
        "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
    }


def capacity(model, tok, proc, a, config):
    fixture = Fixture(model, tok, proc)
    trials = {}
    report = {
        "config": config,
        "complete": False,
        "trials": [],
        "workload": {
            k: getattr(a, k)
            for k in (
                "fps",
                "query_every",
                "query_slo_ms",
                "rounds",
                "max_streams",
                "history_blocks",
            )
        },
    }

    def measure(n):
        if n not in trials:
            gc.collect()
            torch.cuda.empty_cache()
            print(f"Calibrating batch {n}", flush=True)
            try:
                row = trial(model, fixture, a, n)
            except (torch.cuda.OutOfMemoryError, HostCapacity) as exc:
                row = {"batch": n, "fit": False, "realtime": False, "reason": str(exc)}
            trials[n] = row
            report["trials"].append(row)
            save(a.out / "capacity.json", report)
            print(json.dumps(row), flush=True)
        return trials[n]

    def passed(n):
        row = measure(n)
        return row["fit"] and row["exercised"]

    fit = upper_bound(passed, a.max_streams)
    if fit:
        upper_bound(lambda n: measure(n)["realtime"], fit)
    ok = [r for r in trials.values() if r["fit"] and r["exercised"]]
    for row in ok:
        row["throughput_vs_batch1"] = (
            row["sampled_frames_per_s"] / trials[1]["sampled_frames_per_s"]
        )
    report.update(
        complete=True,
        max_tested_fit=fit,
        search_limit_reached=fit == a.max_streams,
        max_tested_realtime=max((r["batch"] for r in ok if r["realtime"]), default=0),
        recommended_offline_batch=max(ok, key=lambda r: r["sampled_frames_per_s"])["batch"]
        if ok
        else 0,
    )
    save(a.out / "capacity.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("max_tested_fit", "max_tested_realtime", "recommended_offline_batch")
            }
        )
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    p = subs.add_parser("qa")
    setup(p)
    p.add_argument("--dataset", type=Path, default=Path("/home/huangboran/jiasu/StreamingBench"))
    p.add_argument("--out", type=Path, default=Path("results/event-qa"))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--batch", type=int, default=1)
    group.add_argument("--capacity-report", type=Path)
    p.add_argument("--videos", type=int)
    c = subs.add_parser("capacity")
    setup(c)
    c.add_argument("--out", type=Path, default=Path("results/event-capacity"))
    c.add_argument("--max-streams", type=int, default=16)
    c.add_argument("--history-blocks", type=int, default=0)
    c.add_argument("--rounds", type=int, default=8)
    c.add_argument("--fps", type=float, default=1.0)
    c.add_argument("--query-every", type=int, default=4)
    c.add_argument("--query-slo-ms", type=float, default=2000)
    a = parser.parse_args()
    validate(a)
    if (
        a.topk < 0
        or a.event_blocks < 1
        or not -1 <= a.event_cos <= 1
        or a.archive_gib <= 0
        or (a.action == "qa" and a.batch < 1)
        or (
            a.action == "capacity"
            and (
                a.history_blocks < 0
                or min(a.max_streams, a.fps, a.query_every, a.query_slo_ms, a.rounds) <= 0
            )
        )
    ):
        parser.error("Invalid batch, event or workload parameters")
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model, tok, proc = load(a.model)
        run = qa if a.action == "qa" else capacity
        run(model, tok, proc, a, signature(a, model))


if __name__ == "__main__":
    main()
