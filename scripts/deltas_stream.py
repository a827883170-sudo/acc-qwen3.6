"""Query-independent token eviction on a shared carry-state backbone."""

import argparse
import copy
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repro.benchmark import letter_ids
from repro.full_stream import pair_frames
from repro.performance import stats
from repro.quality import compare
from repro.run import positions, q, video_blocks
from repro.stream_data import read_dataset
from repro.window_sweep import save

POLICIES = ("recent", "uniform", "deltas")


def selection(times, priorities, budget, sink, recent, buckets, policy):
    n = len(times)
    if n <= budget:
        return range(n)
    if policy == "recent":
        return [*range(sink), *range(n - budget + sink, n)]
    end = n - recent
    candidates = list(range(sink, end))
    lo, hi = times[sink], times[end - 1]
    bins = [[] for _ in range(buckets)]
    for i in candidates:
        bins[(times[i] - lo) * buckets // (hi - lo + 1)].append(i)
    slots = budget - sink - recent
    selected, leftovers = [], []
    for b, indices in enumerate(bins):
        ranked = sorted(indices, key=priorities.__getitem__, reverse=True)
        quota = slots // buckets + (b < slots % buckets)
        selected.extend(ranked[:quota])
        leftovers.extend(ranked[quota:])
    selected.extend(sorted(leftovers, key=priorities.__getitem__, reverse=True)[: slots - len(selected)])
    return [*range(sink), *sorted(selected), *range(end, n)]


class Stream:
    def __init__(self, model, prefix, args, policy):
        self.model = model
        self.args = args
        self.policy = policy
        self.cache = self.forward(prefix, None).past_key_values
        self.times = [-1] * prefix[0].size(1)
        self.priority = [(0.0, 0.0)] * len(self.times)
        self.step = 0
        self.rng = random.Random(7)
        self.evictions = 0

    def forward(self, part, cache):
        x, p = part
        return self.model.model.language_model(
            inputs_embeds=x.to(self.model.device),
            position_ids=p.to(self.model.device),
            past_key_values=cache,
            use_cache=True,
        )

    def states(self):
        return [
            layer.recurrent_states[0]
            for layer in self.cache.layers
            if hasattr(layer, "recurrent_states")
        ]

    def append(self, part):
        before = [s.clone() for s in self.states()] if self.policy == "deltas" else []
        self.cache = self.forward(part, self.cache).past_key_values
        score = 0.0
        if before:
            ratios = [
                (y.float() - x.float()).norm() / x.float().norm().clamp_min(1e-12)
                for x, y in zip(before, self.states())
            ]
            score = torch.stack(ratios).mean().item()
        n = part[0].size(1)
        self.times.extend([self.step] * n)
        self.priority.extend((score, self.rng.random()) for _ in range(n))
        self.step += 1
        a = self.args
        if len(self.times) <= a.budget:
            return
        keep = selection(self.times, self.priority, a.budget, a.sink, a.recent, a.buckets, self.policy)
        ids = torch.tensor(keep, device=self.model.device)
        for layer in self.cache.layers:
            if hasattr(layer, "keys"):
                layer.keys = layer.keys.index_select(-2, ids)
                layer.values = layer.values.index_select(-2, ids)
        self.times = [self.times[i] for i in keep]
        self.priority = [self.priority[i] for i in keep]
        self.evictions += 1

    def answer(self, probe):
        branch = copy.deepcopy(self.cache)
        out = self.forward(probe, branch)
        return self.model.lm_head(out.last_hidden_state[:, -1]).float().cpu()[0]

    def fork(self):
        other = copy.copy(self)
        other.cache = copy.deepcopy(self.cache)
        other.times = self.times.copy()
        other.priority = self.priority.copy()
        other.rng = copy.deepcopy(self.rng)
        return other


def load(path):
    from transformers import AutoTokenizer, Qwen2VLImageProcessorPil

    return (
        q.Qwen3_5ForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16
        )
        .eval()
        .to("cuda"),
        AutoTokenizer.from_pretrained(path, local_files_only=True),
        Qwen2VLImageProcessorPil.from_pretrained(path, local_files_only=True),
    )


# Official questions_real.json (89299232c4cc1cc3721951173c5f107b48cf6877)
# records 00:24 (MM:SS) for the same sample_242 video and teddy-bear question.
TIMESTAMP_ID = "Real-Time Visual Understanding_sample_242_1"
PRE_FIX_CODE = "af8bdabf710374b50c65f78251db277e47e39be27e265a35dab8722367c8f1c5"


def effective_items(items):
    return [dict(r, at=24) if r["id"] == TIMESTAMP_ID and r["at"] == 1440 else r for r in items]


def compatible_manifest(saved, current):
    # The only scoring change in this migration is the verified timestamp.
    versions = (
        current["code"],
        PRE_FIX_CODE,
        "455a20ba537a2ae87bec1b789a85f21430ec73f00d782b7e464959781ff2307c",
        "830b3827ef21bf894d2d19398e86cd3bd0fa349c5de7a5f24bfe53a72176383c",
    )
    return any(saved == {**current, "code": version} for version in versions)


def clean_prefix(video, cutoff):
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-t",
        str(cutoff),
        "-i",
        video,
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "fps=1,scale=224:224",
        "-frames:v",
        str(cutoff),
        "-progress",
        "pipe:1",
        "-nostats",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    counts = [int(x.split("=")[1]) for x in result.stdout.splitlines() if x.startswith("frame=")]
    return result.returncode == 0 and not result.stderr.strip() and counts and counts[-1] == cutoff


def media_version(video):
    info = Path(video).stat()
    return [info.st_size, info.st_mtime_ns]


def decode_session(model, tok, processor, items, a):
    video = items[0]["video"]
    end = max(r["at"] for r in items)

    def decode(n):
        inputs = SimpleNamespace(video=video, model=a.model, blocks=n, question="")
        return video_blocks(model, inputs, tokenizer=tok, processor=processor, cutoff=n, cpu_frames=True)

    excluded = []
    try:
        prefix, frames, _ = decode(end)
        failure = None if len(frames) == end else f"requested {end} samples; decoded {len(frames)}"
    except subprocess.CalledProcessError as exc:
        if exc.cmd[0] != "ffmpeg":
            raise
        failure = f"ffmpeg exited {exc.returncode} at requested cutoff {end}"
    except ValueError as exc:
        if not str(exc).startswith("No frames available before query:"):
            raise
        failure = str(exc)
    if failure:
        # A returned frame count alone cannot prove that a damaged stream has a clean prefix.
        cutoff = next(
            (
                t
                for t in sorted({r["at"] for r in items}, reverse=True)
                if t < end and clean_prefix(video, t)
            ),
            0,
        )
        excluded = [
            dict(
                question_id=r["id"],
                at=r["at"],
                video=video,
                reason=failure,
                verified_prefix_seconds=cutoff,
            )
            for r in items
            if r["at"] > cutoff
        ]
        print(
            f"Media coverage {video}: {failure}; verified through {cutoff}s; "
            f"excluded {len(excluded)}/{len(items)} questions",
            flush=True,
        )
        items = [r for r in items if r["at"] <= cutoff]
        if not items:
            return None, [], items, excluded
        prefix, frames, _ = decode(cutoff)
        if len(frames) != cutoff:
            raise RuntimeError(f"Decoder results changed for verified prefix {video}")
    return prefix, frames, items, excluded


def evaluate(model, tok, processor, items, a, rotation=0):
    video = items[0]["video"]
    prefix, frames, items, excluded = decode_session(model, tok, processor, items, a)
    if not items:
        return dict(records=[], performance={}, excluded=excluded, media_version=media_version(video))
    blocks = pair_frames(frames)
    ids = letter_ids(tok)
    probes = defaultdict(list)
    records = {}
    for r in items:
        t = r["at"]
        text = tok.encode(
            r["prompt"] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
            return_tensors="pt",
        ).to(model.device)
        probes[t].append(
            (
                r["id"],
                (model.get_input_embeddings()(text), positions(text, int(frames[t - 1][1].max()) + 1)),
            )
        )
        records[r["id"]] = dict(
            question_id=r["id"],
            at=t,
            video=video,
            task=r["task"],
            window=a.budget,
            expired=0,
            answer=r["answer"],
            modes={},
        )
    perf = {}
    for policy in POLICIES[rotation:] + POLICIES[:rotation]:
        torch.cuda.reset_peak_memory_stats()
        stream = Stream(model, prefix, a, policy)
        times = []
        for i, block in enumerate(blocks):
            odd = 2 * i + 1
            if odd < len(frames) and odd in probes:
                torch.cuda.synchronize()
                started = time.perf_counter()
                branch = stream.fork()
                branch.append(frames[odd - 1])
                torch.cuda.synchronize()
                branch_ms = 1000 * (time.perf_counter() - started)
                record_answers(branch, odd, probes, records, policy, ids, branch_ms)
                del branch
            torch.cuda.synchronize()
            start = time.perf_counter()
            stream.append(block)
            torch.cuda.synchronize()
            if stream.evictions:
                times.append(1000 * (time.perf_counter() - start))
            t = min(2 * i + 2, len(frames))
            record_answers(stream, t, probes, records, policy, ids)
        perf[policy] = dict(eviction_block_ms=times, peak_bytes=torch.cuda.max_memory_allocated())
        del stream
    return dict(
        records=list(records.values()),
        performance=perf,
        excluded=excluded,
        media_version=media_version(video),
    )


def record_answers(stream, t, probes, records, policy, ids, branch_ms=0.0):
    for key, probe in probes.get(t, []):
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits = stream.answer(probe)
        elapsed = branch_ms + 1000 * (time.perf_counter() - start)
        if not torch.isfinite(logits).all():
            raise ValueError(f"Nonfinite logits: {key}")
        scores = logits[ids]
        records[key]["expired"] = stream.evictions
        records[key]["modes"][policy] = dict(
            prediction="ABCD"[int(scores.argmax())], query_ms=elapsed, option_logits=scores.tolist()
        )


def options(p):
    p.add_argument("--model", default="/home/huangboran/HERMES/models/Qwen3.5-4B")
    p.add_argument("--budget", type=int, default=8192)
    p.add_argument("--sink", type=int, default=4)
    p.add_argument("--recent", type=int, default=1024)
    p.add_argument("--buckets", type=int, default=4)


def validate(a):
    if min(a.sink, a.recent, a.buckets) < 1 or a.budget <= a.sink + a.recent:
        raise ValueError("Require positive sink/recent/buckets and a budget larger than sink + recent")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--dataset", type=Path, default=Path("/home/huangboran/jiasu/StreamingBench"))
    p.add_argument("--out", type=Path, default=Path("results/deltas-qa"))
    p.add_argument("--videos", type=int, default=None, help="default: entire real-time visual split")
    a = p.parse_args()
    validate(a)
    source = next(
        d
        for d in (a.dataset / "annotations", a.dataset / "StreamingBench", a.dataset)
        if (d / "Real_Time_Visual_Understanding.csv").exists()
    )
    groups = [
        v
        for (split, _), v in read_dataset(a.dataset, source).items()
        if split == "Real_Time_Visual_Understanding"
    ]
    if a.videos is not None and not 1 <= a.videos <= len(groups):
        p.error("Invalid number of videos")
    groups = groups[: a.videos]
    a.out.mkdir(exist_ok=True, parents=True)
    config = dict(
        settings=vars(a).copy(),
        data=hashlib.sha256(json.dumps(groups).encode()).hexdigest(),
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(),
    )
    config = json.loads(json.dumps(config, default=str))
    manifest = a.out / "manifest.json"
    if manifest.exists() and not compatible_manifest(json.loads(manifest.read_text()), config):
        p.error("Changed configuration; use a separate --out")
    save(manifest, config)
    model, tok, processor = load(a.model)
    sessions = []
    for i, items in enumerate(groups):
        dest = a.out / f"{i:04d}.json"
        items = effective_items(items)
        cached = json.loads(dest.read_text()) if dest.exists() else None
        expected = [(r["id"], r["at"]) for r in items]
        completed = [] if cached is None else cached["records"] + cached.get("excluded", [])
        retry_media = (
            cached
            and cached.get("excluded")
            and cached.get("media_version") != media_version(items[0]["video"])
        )
        if sorted((r["question_id"], r["at"]) for r in completed) != sorted(expected) or retry_media:
            print(i + 1, len(groups), items[0]["video"], flush=True)
            cached = evaluate(model, tok, processor, items, a, i % len(POLICIES))
            save(dest, cached)
        sessions.append(cached)
    rows = [r for s in sessions for r in s["records"]]
    excluded = [r for s in sessions for r in s.get("excluded", [])]
    report = {
        "coverage": dict(
            expected_questions=sum(map(len, groups)),
            scored_questions=len(rows),
            excluded_questions=len(excluded),
            excluded=excluded,
        )
    }
    sessions = [s for s in sessions if s["records"]]
    for name, subset in (
        ("all", rows),
        ("after_eviction", [r for r in rows if r["expired"]]),
        ("Counting", [r for r in rows if r["task"].lower() == "counting"]),
        ("before_eviction", [r for r in rows if not r["expired"]]),
    ):
        if subset:
            report[name] = dict(
                n=len(subset),
                accuracy={
                    m: statistics.mean(r["modes"][m]["prediction"] == r["answer"] for r in subset)
                    for m in POLICIES
                },
                paired={m: compare(subset, m, "deltas", 7) for m in POLICIES[:-1]},
            )
    report["performance"] = {}
    for m in POLICIES if rows else ():
        stamps = [t for s in sessions for t in s["performance"][m]["eviction_block_ms"]]
        report["performance"][m] = dict(
            ingest_ms=stats(stamps) if stamps else None,
            query_ms=stats([r["modes"][m]["query_ms"] for r in rows]),
            peak_GiB=max(s["performance"][m]["peak_bytes"] for s in sessions) / 2**30,
        )
    save(a.out / "report.json", report)
    print("Report:", a.out / "report.json")


if __name__ == "__main__":
    main()
