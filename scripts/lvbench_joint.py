"""Run a single fixed-budget joint reader and its paired controls."""

import argparse
import fcntl
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import lvbench
import lvbench_data
import lvbench_p0
import lvbench_p12 as p12
from lvbench_joint_report import STUDY, atomic, report, validate
from lvbench_p12_policy import SMALL
from lvbench_p13a_views import TARGET_ROWS


def manifest(args, groups):
    cfg = lvbench_p0.manifest(
        SimpleNamespace(model=args.model, seed=7, archive="native"), groups
    )
    for module in (
        "lvbench_expand_eval",
        "lvbench_p1_eval",
        "lvbench_spatial",
        "lvbench_p12_eval",
        "lvbench_p12_policy",
        "lvbench_p13a_eval",
        "lvbench_p13a_views",
        "lvbench_joint",
        "lvbench_joint_eval",
        "lvbench_joint_report",
    ):
        name = module + ".py"
        cfg["code"][name] = lvbench_data.sha256(lvbench.HERE / name)
    for name in ("window", "eviction_at_query", "topks"):
        del cfg[name]
    cfg.update(
        study=STUDY,
        budget=SMALL,
        topk=96,
        target_width=44,
        core_width=20,
        answer_rows=TARGET_ROWS + cfg["sink"],
        region_weight=0.7,
    )
    cfg["fingerprint"] = p12.fingerprint(cfg)
    return cfg


def run(args, items, specs, cfg):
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
                print("  already complete")
                continue
            media = args.dataset / "videos" / video
            if not lvbench_data.existing_ok(media, specs[video]):
                raise ValueError(f"Check video CRC: {media}")
            if exp is None:
                from deltas_stream import load
                from history_experiment import Vision
                from lvbench_joint_eval import Study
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
            result = exp.replay(frames, questions)
            torch.cuda.synchronize()
            result.update(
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
    p.add_argument("--out", type=Path, default=Path("results/lvbench-joint"))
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
    cfg = manifest(args, groups)
    print(
        f"LVBench joint {len(selected)} videos · {sum(map(len, selected))} questions · {args.out}"
    )
    size = (max(g[0]["at"] for g in selected) * 182 + 3 - SMALL) * 32768
    print(
        f"One DeltaS pass, three reads. Largest CPU KV archive {size / 2**30:.2f} GiB plus indices and frames."
    )
    if args.action == "plan":
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f"Another evaluation is writing to {args.out}")
        run(args, selected, specs, cfg)


if __name__ == "__main__":
    main()
