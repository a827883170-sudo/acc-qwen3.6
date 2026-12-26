"""LVBench P1-2. Freeze P1-1 spatial targets, vary resident retention."""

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
import lvbench_p1
import lvbench_p1_report
from lvbench_p12_policy import CAP, PHASES, SMALL, WIDTHS, arms, digest, frozen
from lvbench_p12_report import STUDY, atomic, report, validate


def fingerprint(cfg):
    return hashlib.sha256(
        json.dumps(
            {k: v for k, v in cfg.items() if k != "fingerprint"}, sort_keys=True
        ).encode()
    ).hexdigest()


def manifest(args, groups, prior):
    if (
        prior.get("study") != lvbench_p1_report.STUDY
        or fingerprint(prior) != prior["fingerprint"]
    ):
        raise ValueError("Expected a valid P1-1 manifest")
    cfg = lvbench_p1.manifest(
        SimpleNamespace(model=args.model, seed=prior["seed"]), groups
    )
    for k in (
        "seed",
        "model",
        "groups",
        "sink",
        "tokens",
        "window",
        "protected",
        "annotations",
        "block_frames",
        "size",
        "codec",
        "fps",
        "budget",
    ):
        if cfg[k] != prior[k]:
            raise ValueError(f"P1-1 mismatch: {k}")
    for k in ("matched_rows", "arms", "topks"):
        cfg.pop(k)
    for name in (
        "lvbench_p12",
        "lvbench_p12_eval",
        "lvbench_p12_policy",
        "lvbench_p12_report",
    ):
        src = name + ".py"
        cfg["code"][src] = lvbench_data.sha256(lvbench.HERE / src)
    cfg.update(
        study=STUDY,
        reference=prior["fingerprint"],
        topk=96,
        widths=list(WIDTHS),
        small=SMALL,
        answer_rows=CAP,
        eviction_at_query=True,
        arms={p: list(arms(p)) for p in PHASES},
    )
    cfg["fingerprint"] = fingerprint(cfg)
    return cfg


def reference(path, prior, info, questions):
    data = json.loads(path.read_text())
    lvbench_p1_report.validate(data, prior, info)
    records = []
    for r, q in zip(data["records"], questions, strict=True):
        if any(r[k] != v for k, v in q.items()):
            raise ValueError(f"Changed question {q['question_id']}")
        targets = frozen(r, data["hot"])
        baseline = {"B0": r["modes"]["resident"]["prediction"]}
        for w, c in targets.items():
            v = r["modes"][f"query96_{w}"]
            baseline[f"B1_{w}"] = v["prediction"]
            baseline[f"cold_{w}"] = v["restored"]
            baseline[f"hash_{w}"] = digest(c)
        records.append({"targets": targets, "reference": baseline})
    return {"hot": data["hot"], "records": records}


def run(args, items, specs, cfg, prior, hashes):
    import torch

    phases = {"all": PHASES, "small": PHASES[1:]}.get(args.phase, (args.phase,))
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
            todo = {}
            for phase in PHASES:
                dest = args.out / phase / (video + ".json")
                if dest.exists():
                    completed = json.loads(dest.read_text())
                    validate(completed, cfg, info, phase)
                    if completed["source"] != hashes[video]:
                        raise ValueError(f"Changed P1-1 reference for {video}")
                elif phase in phases:
                    todo[phase] = dest
            if not todo:
                print("  already complete")
                continue
            source = args.reference / "videos" / (video + ".json")
            if lvbench_data.sha256(source) != hashes[video]:
                raise ValueError(f"Reference changed during run: {video}")
            ref = reference(source, prior, info, questions)
            media = args.dataset / "videos" / video
            if not lvbench_data.existing_ok(media, specs[video]):
                raise ValueError(f"Check video CRC: {media}")
            if exp is None:
                from deltas_stream import load
                from history_experiment import Vision
                from lvbench_p12_eval import Study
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
            for phase, checkpoint in todo.items():
                start = time.perf_counter()
                result = exp.replay(frames, questions, phase, ref)
                torch.cuda.synchronize()
                result.update(
                    seconds=time.perf_counter() - start,
                    decode_seconds=decode_seconds,
                    fingerprint=cfg["fingerprint"],
                    source=hashes[video],
                )
                validate(result, cfg, info, phase)
                checkpoint.parent.mkdir(exist_ok=True)
                atomic(
                    checkpoint, json.dumps(result, ensure_ascii=False, allow_nan=False)
                )
                print(f"  Saved {checkpoint} ({result['seconds']:.1f}s)")
            del frames, ref
    report(args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("plan", "run", "report"), nargs="?", default="run"
    )
    p.add_argument("--out", type=Path, default=Path("results/lvbench-p12"))
    p.add_argument("--phase", choices=("all", "small", *PHASES), default="all")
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
    if args.out.resolve() == args.reference.resolve():
        p.error("Use a separate --out for P1-2")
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
        reference(src, prior, info, questions)
        if (i + 1) % 20 == 0:
            print(f"  verified {i + 1}/{len(selected)}")
    print(
        f"P1-2 {args.phase} · {len(selected)} videos · {sum(map(len, selected))} questions · seed={cfg['seed']} · {args.out}"
    )
    print(
        f"W90 {CAP} rows × 19 views (44/20) · independent Recent/DeltaS {SMALL} rows × 2 views each (44)"
    )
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
