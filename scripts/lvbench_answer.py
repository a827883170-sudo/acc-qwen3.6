"""LVBench Experiment A. Freeze W90 Oracle block IDs; replay each video once."""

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
import lvbench_report
from lvbench_answer_report import (
    ARMS,
    BUDGET,
    STUDY,
    atomic,
    reference_drift,
    report,
    validate,
)


def read_reference(root, groups):
    """Read the intervention, not just aggregate scores. Predictions are audit-only."""
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Point --reference to the completed W90 run."
        )
    old = json.loads(path.read_text())
    required = {
        "study": "lvbench-846-v1",
        "window": 90,
        "budget": 16384,
        "protected": 5,
        "topk": 3,
        "block_frames": 2,
        "fps": 1,
        "size": [576, 320],
        "tokens": 182,
        "buckets": 4,
        "annotations": lvbench_data.OUTPUT_HASHES["lvbench-846.jsonl"],
    }
    for key, value in required.items():
        if old.get(key) != value:
            raise ValueError(f"Unexpected {key} in {path}")
    infos = []
    lookup = {g["video"]: g for g in old["groups"]}
    if len(lookup) != len(groups) or len(groups) != len(old["groups"]):
        raise ValueError("W90 cohort does not match LVBench")
    for items in groups:
        video = items[0]["video"]
        group = lookup[video]
        src = root / "videos" / (video + ".json")
        if not src.is_file():
            raise FileNotFoundError(f"Need complete W90 checkpoints, missing {src}")
        data = json.loads(src.read_text())
        lvbench_report.validate(data, old, group)
        refs = {}
        for q, r in zip(items, data["records"], strict=True):
            if any(
                q[k] != r[k]
                for k in (
                    "question_id",
                    "video",
                    "prompt",
                    "at",
                    "answer",
                    "gap",
                    "evidence",
                )
            ):
                raise ValueError(f"W90 annotation mismatch for {q['question_id']}")
            base = r["modes"]["deltas"]
            oracle = r["modes"]["oracle"]
            refs[q["question_id"]] = dict(
                answer=q["answer"],
                evidence=q["evidence"],
                A0=base["prediction"],
                A1=oracle["prediction"],
                **{
                    k: oracle[k]
                    for k in ("blocks", "before", "after", "added", "lost", "restored")
                },
            )
        infos.append(dict(**group, reference=refs))
    return old, infos


def manifest(args, old, groups):
    # Preserve every source in the old evaluation fingerprint; the previous
    # manifest and all previous checkpoint files remain untouched.
    current = lvbench.manifest(
        SimpleNamespace(
            seed=old["seed"], model=args.model, window=90, margin=old["margin"]
        ),
        [],
    )
    for key in ("code", "model", "torch", "transformers"):
        if current[key] != old[key]:
            print(f"Warning: {key} differs from W90. Check A0/A1 reference drift.")
    for src in (
        "lvbench_answer.py",
        "lvbench_answer_eval.py",
        "lvbench_answer_report.py",
    ):
        current["code"][src] = lvbench_data.sha256(lvbench.HERE / src)
    current.pop("fingerprint")
    current.pop("margin")
    current.update(
        study=STUDY,
        reference_fingerprint=old["fingerprint"],
        sink=3,
        groups=groups,
        arms={k: [BUDGET[n], o] for k, (n, o) in ARMS.items()},
    )
    current["fingerprint"] = hashlib.sha256(
        json.dumps(current, sort_keys=True).encode()
    ).hexdigest()
    return current


def run(args, items, specs, cfg):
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
                from lvbench_answer_eval import AnswerExperiment
                from ovos_eval import decode

                if not torch.cuda.is_available() or not shutil.which("ffmpeg"):
                    raise RuntimeError("Need a visible CUDA GPU and ffmpeg")
                print(f"  Loading {args.model} on {torch.cuda.get_device_name()}")
                model, tok, processor = load(args.model)
                vision = Vision(model, tok, processor)
                exp = AnswerExperiment(
                    model, tok, vision.prefix, vision.tokens, cfg["seed"]
                )
                if (
                    exp.sink != cfg["sink"]
                    or exp.tokens != cfg["tokens"]
                    or any((b - exp.sink) // exp.tokens != n for n, b in BUDGET.items())
                ):
                    raise ValueError("Unexpected model prefix or frame token count")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            frames = decode(vision, media, info["at"])
            # Never pass previous logits or predictions into the evaluation.
            frozen = {qid: r["blocks"] for qid, r in info["reference"].items()}
            result = exp.replay(frames, questions, frozen)
            del frames
            torch.cuda.synchronize()
            result.update(
                seconds=time.perf_counter() - start,
                peak_bytes=torch.cuda.max_memory_allocated(),
                fingerprint=cfg["fingerprint"],
            )
            validate(result, cfg, info)
            atomic(checkpoint, json.dumps(result, ensure_ascii=False, allow_nan=False))
            drift = reference_drift(result["records"], info)
            if any(drift.values()):
                print(f"  W90 differences (changed choices and KV counts): {drift}")
            print(f"  Saved {checkpoint} ({result['seconds']:.1f}s)")
    report(args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("plan", "run", "report"), nargs="?", default="run"
    )
    p.add_argument("--reference", type=Path, default=Path("results/lvbench-w90"))
    p.add_argument("--out", type=Path, default=Path("results/lvbench-answer-a"))
    p.add_argument(
        "--dataset",
        type=Path,
        default=os.getenv("LVBENCH_DIR", str(Path.home() / "jiasu/LVBench")),
    )
    p.add_argument(
        "--model",
        default=os.getenv("MODEL_DIR"),
        help="Defaults to the model recorded by W90",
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
    old, infos = read_reference(args.reference, groups)
    args.model = args.model or old["model"]
    specs = lvbench.files()
    selected = groups[: args.videos]
    missing = []
    for group in selected:
        video = group[0]["video"]
        media = args.dataset / "videos" / video
        if not media.is_file() or media.stat().st_size != specs[video][0]:
            missing.append(video)
    print(
        f"LVBench A · {len(selected)} videos · {sum(map(len, selected))} questions × 8 · "
        f"{sum(g[0]['at'] for g in selected)} frames · {len(missing)} missing/wrong size"
    )
    print(f"Frozen W90: {args.reference} · Output: {args.out} · seed={old['seed']}")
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
        run(args, selected, specs, manifest(args, old, infos))


if __name__ == "__main__":
    main()
