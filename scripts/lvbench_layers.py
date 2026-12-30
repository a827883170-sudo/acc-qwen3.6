"""LVBench suffix restoration from frozen Eself-D targets."""

import argparse
import fcntl
import json
import os
import shutil
import time
from pathlib import Path

import lvbench
import lvbench_data
import lvbench_joint as joint
import lvbench_joint_report as previous
from lvbench_layers_report import COUNTS, STUDY, atomic, report, validate
from lvbench_p12 import fingerprint


def manifest(args, groups):
    prior = json.loads((args.reference / "manifest.json").read_text())
    cfg = joint.manifest(args, groups)
    if prior != cfg or prior["study"] != previous.STUDY:
        raise ValueError(
            "Expected matching lvbench-joint model, dataset, environment and source versions"
        )
    cfg["reference"] = prior["fingerprint"]
    cfg.update(study=STUDY, counts=COUNTS)
    for k in ("core_width", "region_weight"):
        del cfg[k]
    for name in (
        "lvbench_layers.py",
        "lvbench_layers_eval.py",
        "lvbench_layers_report.py",
    ):
        cfg["code"][name] = lvbench_data.sha256(lvbench.HERE / name)
    cfg["fingerprint"] = fingerprint(cfg)
    return cfg, prior


def reference(args, questions, prior, info):
    path = args.reference / "videos" / (info["video"] + ".json")
    d = json.loads(path.read_text())
    previous.validate(d, prior, info)
    for r, q in zip(d["records"], questions, strict=True):
        if any(r[k] != v for k, v in q.items()):
            raise ValueError("Question metadata changed")
    if d["kv_row_bytes"] != 32768:
        raise ValueError("Expected Qwen3.5-4B BF16 KV")
    return d, lvbench_data.sha256(path)


def run(args, items, specs, cfg, prior):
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

            source, sha = reference(args, questions, prior, info)
            checkpoint = args.out / "videos" / (video + ".json")
            if checkpoint.exists():
                completed = json.loads(checkpoint.read_text())
                validate(completed, cfg, info)
                if completed["source"] != sha:
                    raise ValueError("Changed reference")
                print("  already complete")
                continue
            media = args.dataset / "videos" / video
            if not lvbench_data.existing_ok(media, specs[video]):
                raise ValueError(f"Check video CRC: {media}")
            if exp is None:
                from deltas_stream import load
                from history_experiment import Vision
                from lvbench_layers_eval import Study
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
            result = exp.replay(frames, questions, source, COUNTS)
            torch.cuda.synchronize()
            result.update(
                source=sha,
                seconds=time.perf_counter() - start,
                decode_seconds=decode_seconds,
                fingerprint=cfg["fingerprint"],
            )
            validate(result, cfg, info)
            checkpoint.parent.mkdir(exist_ok=True)
            atomic(checkpoint, json.dumps(result, ensure_ascii=False, allow_nan=False))
            print(f"  Saved {checkpoint} ({result['seconds']:.1f}s)")
            del frames
    report(args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("plan", "run", "report"), nargs="?", default="run"
    )
    p.add_argument("--out", type=Path, default=Path("results/lvbench-layers"))
    p.add_argument("--reference", type=Path, default=Path("results/lvbench-joint"))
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
    if args.action == "report":
        report(args.out)
        return
    if not 1 <= args.videos <= 103:
        p.error("Expected 1..103 videos")
    args.dataset = args.dataset.expanduser().resolve()
    if args.out.resolve() == args.reference.resolve():
        p.error("Use a separate output directory")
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
    cfg, prior = manifest(args, groups)
    print(
        f"LVBench layers {len(selected)} videos · {sum(map(len, selected))} questions · {args.out}"
    )
    print("One DeltaS pass, frozen Top96 targets, suffix lengths", COUNTS)
    if args.action == "plan":
        for group, info in zip(selected, cfg["groups"]):
            reference(args, group, prior, info)
        print("All selected reference files verified.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f"Another evaluation is writing to {args.out}")
        run(args, selected, specs, cfg, prior)


if __name__ == "__main__":
    main()
