"""LVBench P0 C6. Replay frozen Multi Top24 with controlled W90 eviction."""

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
import lvbench_p0
import lvbench_p0_report as p0
import numpy as np
from lvbench_prune_report import ARMS, STUDY, atomic, report, validate


def read_reference(root, groups):
    path = root / "manifest.json"
    old = json.loads(path.read_text())
    required = {
        "study": p0.STUDY,
        "window": 90,
        "codec": "native",
        "budget": 16384,
        "sink": 3,
        "tokens": 182,
        "fps": 1,
        "block_frames": 2,
        "buckets": 4,
        "protected": 5,
        "size": [576, 320],
        "annotations": lvbench_data.OUTPUT_HASHES["lvbench-846.jsonl"],
    }
    if any(old.get(k) != v for k, v in required.items()) or len(groups) != len(
        old["groups"]
    ):
        raise ValueError(f"Expected matching native W90 P0 manifest at {path}")
    infos, frozen = [], {}
    for items, g in zip(groups, old["groups"], strict=True):
        name = g["video"]
        src = root / "videos" / (name + ".json")
        bank = root / "scores" / (name + ".npz")
        if not src.exists() or not bank.exists():
            raise FileNotFoundError(
                f"Need complete P0 videos/ and scores/ in {root}, missing {name}"
            )
        data = json.loads(src.read_text())
        if lvbench_data.sha256(bank) != data["scores_sha256"]:
            raise ValueError(f"Corrupt P0 scores {bank}")
        refs = {}
        with np.load(bank, allow_pickle=False) as arrays:
            p0.validate(data, old, g, arrays)
            layers = p0.combinations(data["layers"])["multi"]
            for i, (q, r) in enumerate(zip(items, data["records"], strict=True)):
                qid = q["question_id"]
                if qid in frozen or any(
                    q[k] != r[k]
                    for k in (
                        "question_id",
                        "video",
                        "prompt",
                        "stem",
                        "at",
                        "answer",
                        "gap",
                        "evidence",
                    )
                ):
                    raise ValueError(f"Duplicate or mismatched P0 item {qid}")
                m = r["modes"]["multi24"]
                # Normalize over ALL complete blocks, including entirely resident ones.
                # Only the original saved rank determines which 24 blocks are protected.
                raw = arrays[f"{i}_cos"][layers].astype(np.float64)
                z = (raw - raw.mean(1, keepdims=True)) / raw.std(1, keepdims=True).clip(
                    min=1e-7
                )
                frozen[qid] = (m["blocks"], z.mean(0))
                refs[qid] = dict(
                    answer=q["answer"],
                    evidence=q["evidence"],
                    resident=r["modes"]["resident"]["prediction"],
                    full=m["prediction"],
                    **{k: m[k] for k in ("blocks", "before", "added", "restored")},
                )
        infos.append(dict(**g, reference=refs, source_sha256=lvbench_data.sha256(src)))
    return old, infos, frozen


def manifest(args, old, infos):
    current = lvbench_p0.manifest(
        SimpleNamespace(seed=old["seed"], model=args.model, archive="native"), []
    )
    for k in ("code", "model", "torch", "transformers", "numpy"):
        if current[k] != old[k]:
            print(f"Warning: {k} differs from P0. Check reference drift.")
    for name in (
        "lvbench_prune.py",
        "lvbench_prune_eval.py",
        "lvbench_prune_report.py",
    ):
        current["code"][name] = lvbench_data.sha256(lvbench.HERE / name)
    current.pop("fingerprint")
    current.update(
        study=STUDY,
        reference_fingerprint=old["fingerprint"],
        groups=infos,
        topks=[24],
        eviction_at_query=True,
        arms=list(ARMS),
    )
    current["fingerprint"] = hashlib.sha256(
        json.dumps(current, sort_keys=True).encode()
    ).hexdigest()
    return current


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
                from lvbench_prune_eval import Study
                from ovos_eval import decode

                if not torch.cuda.is_available() or not shutil.which("ffmpeg"):
                    raise RuntimeError("Need a visible CUDA GPU and ffmpeg")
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
            print(f"  Saved {checkpoint} ({result['seconds']:.1f}s)")
    report(args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("plan", "run", "report"), nargs="?", default="run"
    )
    p.add_argument("--reference", type=Path, default=Path("results/lvbench-p0"))
    p.add_argument("--out", type=Path, default=Path("results/lvbench-p0-prune"))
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
    old, infos, frozen = read_reference(args.reference, groups)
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
        f"LVBench P0 C6 · {len(selected)} videos · {sum(map(len, selected))} questions × {len(ARMS)} · "
        f"{sum(g[0]['at'] for g in selected)} frames · {len(missing)} missing/wrong size"
    )
    print(f"Frozen P0: {args.reference} · Output: {args.out} · seed={old['seed']}")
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
