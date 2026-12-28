"""P1-3A. Diagnose Recent versus DeltaS before and after restoring Query96."""

import argparse
import fcntl
import json
import os
import shutil
import time
from pathlib import Path

import lvbench
import lvbench_data
import lvbench_p12 as p12
from lvbench_p13a_report import STUDY, atomic, audit, report, validate
from lvbench_p13a_views import TAILS, ablations


def manifest(args, groups, prior):
    cfg = p12.manifest(args, groups, prior)
    for name in (
        "lvbench_p13a.py",
        "lvbench_p13a_eval.py",
        "lvbench_p13a_report.py",
        "lvbench_p13a_views.py",
    ):
        cfg["code"][name] = lvbench_data.sha256(lvbench.HERE / name)
    for k in ("arms", "eviction_at_query", "budget", "window"):
        cfg.pop(k)
    cfg.update(
        study=STUDY,
        tail_frames=[0, *TAILS],
        online=not args.frozen_only,
        widths=[44],
        stream_rows=cfg["small"],
    )
    cfg["fingerprint"] = p12.fingerprint(cfg)
    return cfg


def run(args, items, specs, cfg, prior, hashes):
    import torch

    path = args.out / "manifest.json"
    if path.exists():
        if cfg != json.loads(path.read_text()):
            raise ValueError("Run configuration changed. Use a new --out.")
    elif any(args.out.glob("*/*.json")):
        raise ValueError("Checkpoints without manifest")
    else:
        atomic(path, json.dumps(cfg, ensure_ascii=False, allow_nan=False, indent=2))
    exp = None
    with torch.inference_mode():
        for index, questions in enumerate(items):
            info = cfg["groups"][index]
            video = info["video"]
            print(
                f"[{index + 1}/{len(items)}] {video} · {info['at']} frames · {len(questions)} questions"
            )

            checkpoint = args.out / "videos" / (video + ".json")
            if checkpoint.exists():
                completed = json.loads(checkpoint.read_text())
                validate(completed, cfg, info)
                if completed["source"] != hashes[video]:
                    raise ValueError(f"Changed P1-1 reference for {video}")
                print("  already complete")
                continue
            source = args.reference / "videos" / (video + ".json")
            if lvbench_data.sha256(source) != hashes[video]:
                raise ValueError(f"Reference changed during run: {video}")
            ref = p12.reference(source, prior, info, questions)
            media = args.dataset / "videos" / video
            if not lvbench_data.existing_ok(media, specs[video]):
                raise ValueError(f"Check video CRC: {media}")
            if exp is None:
                from deltas_stream import load
                from history_experiment import Vision
                from lvbench_p13a_eval import Study
                from ovos_eval import decode

                if not torch.cuda.is_available() or not shutil.which("ffmpeg"):
                    raise RuntimeError("Need a visible CUDA GPU and ffmpeg")
                torch.set_num_threads(min(4, torch.get_num_threads()))
                print(f"  Loading {args.model} on {torch.cuda.get_device_name()}")
                model, tok, processor = load(args.model)
                vision = Vision(model, tok, processor)
                exp = Study(model, tok, vision.prefix, vision.tokens, cfg["seed"])
                if (
                    exp.sink != cfg["sink"]
                    or exp.tokens != cfg["tokens"]
                    or vision.grid.tolist() != [[1, 20, 36]]
                ):
                    raise ValueError("Wrong Qwen prefix or image grid")
            start = time.perf_counter()
            frames = decode(vision, media, info["at"])
            torch.cuda.synchronize()
            decode_seconds = time.perf_counter() - start
            if len(frames) != info["at"]:
                raise ValueError("Video length mismatch")
            start = time.perf_counter()
            result = exp.replay(frames, questions, ref, cfg["online"])
            torch.cuda.synchronize()
            result.update(
                seconds=time.perf_counter() - start,
                decode_seconds=decode_seconds,
                fingerprint=cfg["fingerprint"],
                source=hashes[video],
            )
            validate(result, cfg, info)
            checkpoint.parent.mkdir(exist_ok=True)
            atomic(checkpoint, json.dumps(result, ensure_ascii=False, allow_nan=False))
            print(f"  Saved {checkpoint} ({result['seconds']:.1f}s)")
            del frames, ref
    report(args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("audit", "plan", "run", "report"), nargs="?", default="run"
    )
    p.add_argument("--out", type=Path, default=Path("results/lvbench-p13a-e0"))
    p.add_argument("--previous", type=Path, default=Path("results/lvbench-p12"))
    p.add_argument(
        "--frozen-only",
        action="store_true",
        help="Preselect only controlled KV. Skip independent retrieval to reduce host memory.",
    )
    p.add_argument("--reference", type=Path, default=Path("results/lvbench-p1-spatial"))
    p.add_argument(
        "--dataset",
        type=Path,
        default=os.getenv("LVBENCH_DIR", str(Path.home() / "jiasu/LVBench")),
    )
    p.add_argument(
        "--model",
        default=os.getenv("MODEL_DIR", str(Path.home() / "HERMES/models/Qwen3.5-4B")),
    )
    p.add_argument(
        "--videos",
        type=int,
        default=103,
        help="First N videos, shortest first. Can resume with a larger N.",
    )
    args = p.parse_args()
    if args.out.resolve() in {args.reference.resolve(), args.previous.resolve()}:
        p.error("P1-3A needs its own output directory")
    if args.action == "audit":
        audit(args.previous, args.out)
        return
    if args.action == "report":
        report(args.out)
        return
    if not 1 <= args.videos <= 103:
        p.error("Expected 1..103 videos")
    args.dataset = args.dataset.expanduser().resolve()
    groups = lvbench.questions(args.dataset)
    specs = lvbench.files()
    selected = groups[: args.videos]
    missing = []
    for group in selected:
        video = group[0]["video"]
        media = args.dataset / "videos" / video
        if not media.is_file() or media.stat().st_size != specs[video][0]:
            missing.append(video)
    if missing:
        p.error(f"Missing or incomplete videos: {missing[:3]}")
    path = args.reference / "manifest.json"
    if not path.is_file():
        p.error(f"Need P1-1 checkpoints. Missing {path}")
    prior = json.loads(path.read_text())
    cfg = manifest(args, groups, prior)
    hashes = {}
    print(f"Checking P1-1 Top96 and spatial plans for {len(selected)} videos")
    for i, questions in enumerate(selected):
        info = cfg["groups"][i]
        video = info["video"]
        src = args.reference / "videos" / (video + ".json")
        if not src.is_file():
            p.error(f"Missing P1-1 checkpoint {src}")
        hashes[video] = lvbench_data.sha256(src)
        p12.reference(src, prior, info, questions)
        if (i + 1) % 20 == 0:
            print(f"  verified {i + 1}/{len(selected)}")
    print(
        f"P1-3A {len(selected)} videos · {sum(map(len, selected))} questions · {args.out}"
    )
    count = (16 if cfg["online"] else 14) + len(ablations(cfg["online"]))
    print(f"{count} views · E0, G0, recent frames {cfg['tail_frames']}")
    if cfg["online"]:
        size = (max(g[0]["at"] for g in selected) * 182 + 3 - cfg["small"]) * 32768
        print(
            f"Largest native CPU archive {size / 2**30:.2f} GiB plus retained controls, indices and frames."
        )
    else:
        print("Frozen controls only.")
    if args.action == "plan":
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f"Another evaluation is writing to {args.out}")
        run(args, selected, specs, cfg, prior, hashes)


if __name__ == "__main__":
    main()
