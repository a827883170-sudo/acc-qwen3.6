"""Run LVBench B on Qwen3.5-4B. One shared W90 stream per video, no reference answers needed."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import lvbench
import lvbench_data
import numpy as np
from lvbench_b_report import STUDY, atomic, report, rerank, validate
from memory_rank import SHORTLIST, THRESHOLDS


def manifest(args, groups):
    cfg = lvbench.manifest(
        SimpleNamespace(model=args.model, window=90, seed=args.seed, margin=0), groups
    )
    cfg.pop("margin")
    cfg.pop("fingerprint")
    cfg.update(
        study=STUDY,
        sink=3,
        codec=args.archive,
        shortlist=SHORTLIST,
        thresholds=list(THRESHOLDS),
        numpy=np.__version__,
    )
    for name in (
        "memory_index",
        "memory_rank",
        "memory_route",
        "lvbench_answer_eval",
        "lvbench_answer_report",
        "ovos_study_report",
        "lvbench_b",
        "lvbench_b_eval",
        "lvbench_b_report",
    ):
        filename = name + ".py"
        cfg["code"][filename] = lvbench_data.sha256(lvbench.HERE / filename)
    cfg["fingerprint"] = hashlib.sha256(
        json.dumps(cfg, sort_keys=True).encode()
    ).hexdigest()
    return cfg


def run(args, groups, specs):
    import torch

    cfg = manifest(args, groups)
    root = args.out
    dest = root / "videos"
    scores = root / "scores"
    path = root / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != cfg:
            raise ValueError("Configuration or code changed. Use a new --out.")
    elif any(dest.glob("*.json")) or any(scores.glob("*.npz")):
        raise ValueError("Missing manifest")
    else:
        atomic(path, json.dumps(cfg, ensure_ascii=False, indent=2))
    dest.mkdir(exist_ok=True)
    scores.mkdir(exist_ok=True)
    exp = None
    with torch.inference_mode():
        for i, g in enumerate(groups[: args.videos]):
            info = cfg["groups"][i]
            video = info["video"]
            checkpoint = dest / (video + ".json")
            bank = scores / (video + ".npz")
            print(
                f"[{i + 1}/{args.videos}] {video} · {info['at']} frames · {len(g)} questions"
            )
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text())
                validate(saved, cfg, info)
                if lvbench_data.sha256(bank) != saved["scores_sha256"]:
                    raise ValueError(f"Corrupt score file: {bank}")
                print("  already complete")
                continue
            media = args.dataset / "videos" / video
            if not lvbench_data.existing_ok(media, specs[video]):
                raise ValueError(f"Check original video: {media}")
            if exp is None:
                from deltas_stream import load
                from history_experiment import Vision
                from lvbench_b_eval import Study
                from ovos_eval import decode

                if not torch.cuda.is_available() or not shutil.which("ffmpeg"):
                    raise RuntimeError("Need a visible CUDA GPU and ffmpeg")
                # Host page quantization is mostly bandwidth-bound.
                torch.set_num_threads(min(4, torch.get_num_threads()))
                print(f"Loading {args.model} on {torch.cuda.get_device_name()}")
                model, tok, processor = load(args.model)
                vision = Vision(model, tok, processor)
                exp = Study(model, tok, vision.prefix, vision.tokens, args.seed)
                if (exp.sink, exp.tokens) != (cfg["sink"], cfg["tokens"]):
                    raise ValueError("Unexpected model prefix or frame length")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            frames = decode(vision, media, info["at"])
            data, signals = exp.replay_b(frames, g, args.archive)
            del frames
            torch.cuda.synchronize()
            temp = bank.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez_compressed(f, **signals)
            temp.replace(bank)
            data.update(
                fingerprint=cfg["fingerprint"],
                seconds=time.perf_counter() - start,
                peak_bytes=torch.cuda.max_memory_allocated(),
                scores_sha256=lvbench_data.sha256(bank),
            )
            validate(data, cfg, info)
            atomic(checkpoint, json.dumps(data, ensure_ascii=False, allow_nan=False))
            print(f"  Saved {checkpoint} ({data['seconds']:.1f}s)")
    report(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", nargs="?", choices=("plan", "run", "report", "rerank"), default="run"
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
    p.add_argument("--videos", type=int, default=103)
    p.add_argument(
        "--archive",
        choices=("native", "int8"),
        default="native",
        help="Host KV storage; native preserves the previous BF16 baseline",
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--weights",
        type=float,
        nargs=3,
        metavar=("CONTEXT", "TOKEN", "HEAD"),
        help="rerank only",
    )
    args = p.parse_args()
    args.out = args.out or Path(
        "results/lvbench-b" + ("-int8" if args.archive == "int8" else "")
    )
    if args.action == "rerank":
        rerank(args.out, args.weights or [0.5, 0.25, 0.25])
        return
    if args.weights:
        p.error("--weights is only for offline rerank")
    if args.action == "report":
        report(args.out)
        return
    args.dataset = args.dataset.expanduser().resolve()
    groups = lvbench.questions(args.dataset)
    if not 1 <= args.videos <= len(groups):
        p.error("Expected 1..103 videos")
    specs = lvbench.files()
    selected = groups[: args.videos]
    missing = []
    for g in selected:
        name = g[0]["video"]
        path = args.dataset / "videos" / name
        if not path.is_file() or path.stat().st_size != specs[name][0]:
            missing.append(name)
    n = max(g[0]["at"] for g in selected)
    print(
        f"B · {len(selected)} videos · {sum(map(len, selected))} questions · {args.archive} · {args.out}"
    )
    b = (n - 90) * 182 * 32768
    print(
        f"Longest video {n}s · estimated archived KV {b * (1 if args.archive == 'native' else 260 / 512) / 2**30:.2f} GiB plus embeddings, index, staging and OS"
    )
    if missing:
        p.error(f"Missing or incomplete media: {missing[:3]}")
    if args.action == "plan":
        return
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error("An evaluation is already writing here")
        run(args, groups, specs)


if __name__ == "__main__":
    main()
