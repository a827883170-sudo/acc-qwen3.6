"""Offline Qwen3.5 long-memory diagnostic on the OVO-S-Bench L2 cold subset."""

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ovos_data import prepare


def run(args, groups):
    import torch
    from deltas_stream import load
    from history_experiment import Vision
    from ovos_eval import LongMemory, decode
    from ovos_report import check_result, report

    from repro.window_sweep import save

    h = hashlib.sha256()
    for file in (
        "ovos_data.py",
        "ovos_eval.py",
        "history_memory.py",
        "history_experiment.py",
        "deltas_stream.py",
        "deltas_events.py",
    ):
        h.update(Path(__file__).with_name(file).read_bytes())
    config = {
        "model": args.model,
        "code": h.hexdigest(),
        "min_gap": args.min_gap,
        "topk": args.topk,
        "low_ram": args.low_ram,
        "seed": args.seed,
        "torch": str(torch.__version__),
        "ids": [[r["question_id"] for r in g] for g in groups],
        "data": hashlib.sha256(json.dumps(groups).encode()).hexdigest(),
    }
    manifest = args.out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError("Configuration changed, choose a new --out")
    elif any(args.out.glob("[0-9]*.json")):
        raise ValueError("Found checkpoints without manifest, choose a new --out")
    else:
        save(manifest, config)
    exp = None
    with torch.inference_mode():
        for i, group in enumerate(groups):
            dest = args.out / f"{i:04d}.json"
            if dest.exists():
                check_result(json.loads(dest.read_text()), config["ids"][i])
                continue
            if exp is None:
                model, tok, proc = load(args.model)
                vision = Vision(model, tok, proc)
                args.budgets = [2048, 16384]
                args.short = 2048
                exp = LongMemory(model, tok, vision.prefix, vision.tokens, args)
                if exp.limits != {2048: 11, 16384: 90}:
                    raise ValueError(
                        f"Unexpected frame limits {exp.limits}. Check processor"
                    )
            video = group[0]["video"]
            end = group[-1]["at"]
            print(
                f"[{i + 1}/{len(groups)}] {video} {end} frames, {len(group)} queries",
                flush=True,
            )
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            frames = decode(vision, args.dataset / "videos" / video, end)
            print("  encoded, starting historical KV experiment", flush=True)
            rows = exp.run_video(frames, group, low_ram=args.low_ram)
            del frames
            torch.cuda.synchronize()
            data = {
                "records": rows,
                "seconds": time.perf_counter() - start,
                "peak_GiB": torch.cuda.max_memory_allocated() / 2**30,
            }
            check_result(data, config["ids"][i])
            save(dest, data)
            print(f"  saved {dest.name} in {data['seconds']:.1f}s", flush=True)
    report(args.out)


def main():
    study = sys.argv[1:2] == ["study"]
    p = argparse.ArgumentParser(
        prog="bash scripts/run_ovos.sh study" if study else "bash scripts/run_ovos.sh",
        description="Fixed DeltaS study, gap > 90s. Defaults to download + run."
        if study
        else __doc__,
        epilog=None
        if study
        else "For the DeltaS study use bash scripts/run_ovos.sh study --help",
    )
    p.add_argument(
        "action",
        choices=("plan", "download", "check", "run", "report", "all"),
        nargs="?" if study else None,
        default="all",
    )
    p.add_argument(
        "--dataset",
        type=Path,
        default=Path(os.getenv("OVOS_DIR", "/home/huangboran/jiasu/OVO-S-Bench")),
    )
    p.add_argument(
        "--model",
        default=os.getenv("MODEL_DIR", "/home/huangboran/HERMES/models/Qwen3.5-4B"),
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("results/ovos-deltas" if study else "results/ovos-l2"),
    )
    p.add_argument(
        "--videos", type=int, help="Take the smallest N source files for a smoke test"
    )
    if study:
        p.set_defaults(min_gap=90, topk=3)
    else:
        p.add_argument(
            "--min-gap",
            type=int,
            default=11,
            help="Strict lower bound on query minus evidence end (seconds)",
        )
        p.add_argument("--topk", type=int, default=3)
        p.add_argument(
            "--low-ram",
            action="store_true",
            help="Two decoder passes, keeping only requested KV pages",
        )
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(sys.argv[2:] if study else sys.argv[1:])
    if args.action == "report":
        if study:
            from ovos_study_report import report
        else:
            from ovos_report import report

        report(args.out)
        return
    if args.min_gap < 11 or not 1 <= args.topk <= 5:
        p.error("--min-gap must be >=11 and --topk must be in 1..5")
    groups = prepare(args)
    if study:
        from ovos_study_report import BINS

        counts = [sum(a < r["gap"] <= b for g in groups for r in g) for a, b in BINS]
        print(
            f"Study W=90/11/44 TopK=3, W90 K=0/1/3/6/12, gap bins={counts}", flush=True
        )
        if args.videos is None and (len(groups) != 36 or counts != [34, 19, 24]):
            raise ValueError("Unexpected OVO-S fixed cohort")
    if args.action not in ("run", "all"):
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if study:
            from ovos_study import run_study

            run_study(args, groups)
        else:
            run(args, groups)


if __name__ == "__main__":
    main()
