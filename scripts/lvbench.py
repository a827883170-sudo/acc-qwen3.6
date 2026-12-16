"""Prepare, run or summarize paired end-of-video LVBench replay."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import lvbench_data as data

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

BUDGETS = {11: 2048, 44: 8192, 90: 16384}


def questions(root):
    path = root / "annotations/lvbench-846.jsonl"
    if data.sha256(path) != data.OUTPUT_HASHES[path.name]:
        raise ValueError(
            f"Wrong LVBench split at {path}. Run scripts/download_lvbench.sh."
        )
    groups = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        question = row["question"].strip()
        if re.findall(r"(?m)^\(([A-D])\)", question) != list("ABCD"):
            raise ValueError(f"Invalid question {row['uid']}")
        stem = question.partition("\n(A)")[0].strip()
        if not stem:
            raise ValueError(f"Empty question stem {row['uid']}")
        groups[row["video"]].append(
            {
                "video": row["video"],
                "question_id": f"lvbench_{row['uid']}",
                "task": row["question_type"],
                "at": row["query_full_seconds"],
                "evidence": [row["ref_start_s"], row["ref_end_s"]],
                "gap": row["gap_to_full_seconds_s"],
                "answer": row["answer"],
                "options": 4,
                "stem": stem,
                "prompt": question + "\nAnswer with one letter (A, B, C, D).",
            }
        )
    return sorted(groups.values(), key=lambda g: (g[0]["at"], g[0]["video"]))


def files():
    specs = json.loads((HERE / "lvbench_archives.json").read_text())
    return {k: v for part in specs for k, v in part["files"].items()}


def manifest(args, groups):
    import torch
    import transformers

    sources = [
        "lvbench.py",
        "lvbench_eval.py",
        "lvbench_swap.py",
        "lvbench_archives.json",
        "deltas_stream.py",
        "deltas_events.py",
        "history_experiment.py",
        "history_memory.py",
        "ovos_study.py",
        "ovos_eval.py",
        "../repro/run.py",
        "../repro/benchmark.py",
        "../qwen3_5/modeling_qwen3_5.py",
    ]
    config = {
        "study": "lvbench-846-v1",
        "seed": args.seed,
        "model": args.model,
        "window": args.window,
        "budget": BUDGETS[args.window],
        "tokens": 182,
        "topk": 3,
        "protected": 5,
        "margin": args.margin,
        "fps": 1,
        "size": [576, 320],
        "block_frames": 2,
        "buckets": 4,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "annotations": data.OUTPUT_HASHES["lvbench-846.jsonl"],
        "code": {s: data.sha256(HERE / s) for s in sources},
        "groups": [
            {
                "video": g[0]["video"],
                "at": g[0]["at"],
                "ids": [r["question_id"] for r in g],
            }
            for g in groups
        ],
    }
    config["fingerprint"] = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    return config


def run(args, groups, specs):
    import torch
    from lvbench_report import report, validate

    from repro.window_sweep import save

    out = args.out
    dest = out / "videos"
    dest.mkdir(exist_ok=True)
    cfg = manifest(args, groups)
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != cfg:
            raise ValueError("Changed code, data, model or settings. Use a new --out.")
    elif any(dest.glob("*.json")):
        raise ValueError("Checkpoints without manifest. Use a new --out.")
    else:
        save(path, cfg)

    exp = None
    failed = []
    with torch.inference_mode():
        for index, group in enumerate(groups[: args.videos]):
            info = cfg["groups"][index]
            video, end = info["video"], info["at"]
            checkpoint = dest / (video + ".json")
            if checkpoint.exists():
                validate(json.loads(checkpoint.read_text()), cfg, info)
                print(f"[{index + 1}/{args.videos}] already complete: {video}")
                continue
            print(
                f"[{index + 1}/{args.videos}] {video} · {end} frames, {len(group)} questions"
            )
            media = args.dataset / "videos" / video
            if not data.existing_ok(media, specs[video]):
                raise FileNotFoundError(media)
            if exp is None:
                from deltas_stream import load
                from history_experiment import Vision
                from lvbench_eval import LVExperiment
                from ovos_eval import decode

                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is required for the 4B model")
                if not shutil.which("ffmpeg"):
                    raise RuntimeError("ffmpeg is required")
                print(f"  Loading {args.model} on {torch.cuda.get_device_name()}")
                model, tok, proc = load(args.model)
                vision = Vision(model, tok, proc)
                params = SimpleNamespace(
                    short=cfg["budget"],
                    budgets=[cfg["budget"]],
                    topk=3,
                    protected=5,
                    seed=args.seed,
                    margin=args.margin,
                )
                exp = LVExperiment(model, tok, vision.prefix, vision.tokens, params)
                if vision.tokens != 182 or exp.window != args.window:
                    raise ValueError(
                        "Unexpected frame capacity. Check model image processor."
                    )
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            print("  Decoding and encoding at 1 FPS")
            try:
                frames = decode(vision, media, end)
            except ValueError as error:
                # A failed decode must never be silently treated as a shorter movie.
                print(f"  Incomplete media: {error}", file=sys.stderr)
                failed.append(video)
                continue
            print(f"  Encoded {len(frames)} frames, starting shared replay")
            result = exp.replay(frames, group)
            del frames
            torch.cuda.synchronize()
            result.update(
                fingerprint=cfg["fingerprint"],
                peak_bytes=torch.cuda.max_memory_allocated(),
                seconds=time.monotonic() - start,
            )
            validate(result, cfg, info)
            save(checkpoint, result)
            print(f"  Saved {checkpoint} ({result['seconds']:.1f}s)")
    report(out)
    if failed:
        raise RuntimeError(
            f"Incomplete media, no checkpoint for {failed}. Rerun after checking files."
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", nargs="?", choices=("run", "plan", "report"), default="run"
    )
    p.add_argument(
        "--dataset",
        type=Path,
        default=os.getenv("LVBENCH_DIR", str(Path.home() / "jiasu/LVBench")),
    )
    p.add_argument(
        "--model",
        default=os.getenv("MODEL_DIR", str(Path.home() / "HERMES/models/Qwen3.5-4B")),
    )
    p.add_argument("--window", type=int, choices=BUDGETS, default=11)
    p.add_argument(
        "--margin",
        type=float,
        default=0.01,
        help="Required cosine advantage per restored row",
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--videos", type=int, default=103, help="Run the first N videos, shortest first"
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    args.out = args.out or Path(f"results/lvbench-w{args.window}")
    if args.action == "report":
        from lvbench_report import report

        report(args.out)
        return
    if not math.isfinite(args.margin) or args.margin < 0 or not 1 <= args.videos <= 103:
        p.error("Expected finite margin >=0, 1..103 videos")
    args.dataset = args.dataset.expanduser().resolve()
    groups = questions(args.dataset)
    specs = files()
    selected = groups[: args.videos]
    missing = []
    for group in selected:
        name = group[0]["video"]
        path = args.dataset / "videos" / name
        if not path.is_file() or path.stat().st_size != specs[name][0]:
            missing.append(name)
    print(
        f"LVBench W{args.window} · {len(selected)} videos / {sum(map(len, selected))} questions / "
        f"{sum(g[0]['at'] for g in selected)} sampled frames · {len(missing)} missing or wrong size"
    )
    print(f"Results: {args.out} · margin={args.margin}, seed={args.seed}")
    if args.action == "plan":
        return
    if missing:
        p.error(
            f"Missing/incomplete videos including {missing[:3]}. Finish scripts/download_lvbench.sh first."
        )
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f"An evaluation is already writing to {args.out}")
        run(args, groups, specs)


if __name__ == "__main__":
    main()
