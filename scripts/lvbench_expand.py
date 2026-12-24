"""Run the native W90 Top24–192 sweep, optionally sharing ingestion with C6."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import lvbench
import lvbench_data
import lvbench_prune
from lvbench_expand_report import ARMS, KS, STUDY, atomic, report, validate


def manifest(args, old, infos):
    cfg = lvbench_prune.manifest(args, old, infos)
    cfg.pop("fingerprint")
    for name in (
        "lvbench_expand.py",
        "lvbench_expand_eval.py",
        "lvbench_expand_report.py",
    ):
        cfg["code"][name] = lvbench_data.sha256(lvbench.HERE / name)
    cfg.update(
        study=STUDY,
        topks=list(KS),
        prune=not args.skip_prune,
        eviction_at_query=not args.skip_prune,
        arms=list(ARMS),
        prune_arms=[] if args.skip_prune else list(lvbench_prune.ARMS),
    )
    cfg["fingerprint"] = hashlib.sha256(
        json.dumps(cfg, sort_keys=True).encode()
    ).hexdigest()
    return cfg


def run(args, items, specs, cfg, frozen):
    import torch

    dest = args.out / "videos"
    dest.mkdir(exist_ok=True)
    path = args.out / "manifest.json"
    if path.exists():
        if cfg != json.loads(path.read_text()):
            raise ValueError("Run configuration or reference changed. Use a new --out.")
    elif any(dest.glob("*.json")):
        raise ValueError("Checkpoints without a manifest")
    else:
        atomic(path, json.dumps(cfg, ensure_ascii=False, allow_nan=False, indent=2))
    exp = None
    with torch.inference_mode():
        for index, questions in enumerate(items):
            info = cfg["groups"][index]
            video = info["video"]
            checkpoint = dest / (video + ".json")
            print(
                f"[{index + 1}/{len(items)}] {video} · {info['at']} frames · {len(questions)} questions"
            )
            if checkpoint.exists():
                validate(json.loads(checkpoint.read_text()), cfg, info)
                print("  already complete")
                continue
            media = args.dataset / "videos" / video
            if not lvbench_data.existing_ok(media, specs[video]):
                raise ValueError(f"Check LVBench video size and CRC: {media}")
            if exp is None:
                from deltas_stream import load
                from history_experiment import Vision
                from lvbench_expand_eval import Study
                from ovos_eval import decode

                if not torch.cuda.is_available() or not shutil.which("ffmpeg"):
                    raise RuntimeError("Need a visible CUDA GPU and ffmpeg")
                torch.set_num_threads(min(4, torch.get_num_threads()))
                print(f"  Loading {args.model} on {torch.cuda.get_device_name()}")
                model, tok, processor = load(args.model)
                vision = Vision(model, tok, processor)
                exp = Study(model, tok, vision.prefix, vision.tokens, cfg["seed"])
                if exp.sink != cfg["sink"] or exp.tokens != cfg["tokens"]:
                    raise ValueError("Unexpected model prefix or frame token count")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            frames = decode(vision, media, info["at"])
            result = exp.replay(frames, questions, frozen if cfg["prune"] else None)
            del frames
            torch.cuda.synchronize()
            result.update(
                seconds=time.perf_counter() - start,
                fingerprint=cfg["fingerprint"],
            )
            validate(result, cfg, info)
            atomic(checkpoint, json.dumps(result, ensure_ascii=False, allow_nan=False))
            print(f"  Saved {checkpoint} ({result['seconds']:.1f}s)")
    report(args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("plan", "run", "report"), nargs="?", default="run"
    )
    p.add_argument("--reference", type=Path, default=Path("results/lvbench-p0"))
    p.add_argument("--out", type=Path, default=Path("results/lvbench-p0-expand"))
    p.add_argument(
        "--skip-prune",
        action="store_true",
        help="Run only C7/C8 if C6 has already run separately",
    )
    p.add_argument(
        "--dataset",
        type=Path,
        default=os.getenv("LVBENCH_DIR", str(Path.home() / "jiasu/LVBench")),
    )
    p.add_argument(
        "--model",
        default=os.getenv("MODEL_DIR"),
        help="Defaults to the model recorded by P0",
    )
    p.add_argument(
        "--videos",
        type=int,
        default=103,
        help="First N videos, shortest first. Can resume with a larger N.",
    )
    args = p.parse_args()
    if args.action == "report":
        report(args.out)
        return
    if not 1 <= args.videos <= 103:
        p.error("Expected 1..103 videos")
    args.dataset = args.dataset.expanduser().resolve()
    if args.out.resolve() == args.reference.resolve():
        p.error("Use a separate --out directory")
    groups = lvbench.questions(args.dataset)
    old, infos, frozen = lvbench_prune.read_reference(args.reference, groups)
    args.model = args.model or old["model"]
    specs = lvbench.files()
    selected = groups[: args.videos]
    missing = []
    for group in selected:
        video = group[0]["video"]
        media = args.dataset / "videos" / video
        if not media.is_file() or media.stat().st_size != specs[video][0]:
            missing.append(video)
    if any((g[0]["at"] - 90) // 2 < max(KS) for g in selected):
        p.error("Too few historical frames to guarantee the largest K")
    print("C7 K=", KS, "C8 middle K=24,96", "C6=", not args.skip_prune)
    print(
        f"LVBench P0 expand · {len(selected)} videos · {sum(map(len, selected))} questions × {len(ARMS)} additive views · "
        f"{sum(g[0]['at'] for g in selected)} frames · {len(missing)} missing/wrong size"
    )
    archive = (max(g[0]["at"] for g in selected) - 90) * 182 * 32768
    print(
        f"Longest archive {archive / 2**30:.2f} GiB + host overhead. K192 up to 86,271 rows, 2,184 MiB H2D."
    )
    print(f"Reference P0: {args.reference} · Output: {args.out} · seed={old['seed']}")
    if missing:
        p.error(f"Missing or incomplete videos: {missing[:3]}")
    if args.action == "plan":
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f"Another evaluation is writing to {args.out}")
        run(args, selected, specs, manifest(args, old, infos), frozen)


if __name__ == "__main__":
    main()
