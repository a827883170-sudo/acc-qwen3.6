"""One-pass visual encoding, paired window sweep and evidence interventions on StreamingBench."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import torch
from deltas_stream import clean_prefix, effective_items, load, media_version
from history_memory import Experiment
from history_report import report
from PIL import Image, ImageDraw

from repro.run import positions
from repro.stream_data import read_dataset
from repro.window_sweep import save


def dataset(root):
    split = "Real_Time_Visual_Understanding"
    source = next(
        (
            d
            for d in (root / "annotations", root / "StreamingBench", root)
            if (d / f"{split}.csv").exists()
        ),
        None,
    )
    if not source:
        raise FileNotFoundError(f"Missing StreamingBench CSV under {root}")
    with (source / f"{split}.csv").open(encoding="utf-8-sig", newline="") as f:
        clues = {
            r["question_id"]: r.get("temporal_clue_type", "unknown") for r in csv.DictReader(f)
        }
    return [
        [dict(r, clue=clues[r["id"]]) for r in effective_items(group)]
        for (family, _), group in read_dataset(root, source).items()
        if family == split
    ]


def evidence_blocks(path, groups):
    if not path:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        mapping = {}
        times = {r["id"]: r["at"] for group in groups for r in group}
        for row in csv.DictReader(f):
            qid, frame = row["question_id"], int(row["frame"])
            if qid in mapping or qid not in times or not 1 <= frame <= times[qid]:
                raise ValueError(f"Invalid or duplicate 1-based evidence frame: {qid}, {frame}")
            mapping[qid] = (frame - 1) // 2
        return mapping


class Vision:
    def __init__(self, model, tok, proc):
        self.model = model
        self.proc = proc
        self.size = (576, 320)
        self.stride = 3 * self.size[0] * self.size[1]
        cfg = model.config
        vc = cfg.vision_config
        if (proc.patch_size, proc.merge_size, proc.temporal_patch_size) != (
            vc.patch_size,
            vc.spatial_merge_size,
            vc.temporal_patch_size,
        ):
            raise ValueError(
                "Image processor patch/merge dimensions differ from model. Check local preprocessor_config.json"
            )
        inputs = tok.encode("<|im_start|>user\n", return_tensors="pt").to(model.device)
        self.prefix = model.get_input_embeddings()(inputs), positions(inputs, 0)
        self.start = inputs.size(1)
        self.info = {}
        for size in ((224, 224), self.size):
            data = proc(images=[Image.new("RGB", size)], return_tensors="pt")
            grid = data.image_grid_thw
            count = int(grid.prod()) // vc.spatial_merge_size**2
            self.info[f"{size[0]}x{size[1]}"] = {
                "grid": grid[0].tolist(),
                "processed_wh": [
                    int(grid[0, 2]) * proc.patch_size,
                    int(grid[0, 1]) * proc.patch_size,
                ],
                "tokens": count + 2,
            }
        self.tokens = count + 2
        self.grid = grid
        ids = torch.tensor(
            [[cfg.vision_start_token_id, *([cfg.image_token_id] * count), cfg.vision_end_token_id]],
            device=model.device,
        )
        self.mask = ids == cfg.image_token_id
        self.emb = model.get_input_embeddings()(ids)
        pos, _ = model.model.get_rope_index(
            input_ids=ids, mm_token_type_ids=self.mask.long(), image_grid_thw=grid.to(model.device)
        )
        self.pos = pos.cpu()
        self.span = int(self.pos.max()) + 1

    def encode(self, images):
        inputs = self.proc(images=images, return_tensors="pt")
        if not torch.equal(inputs.image_grid_thw, self.grid.expand(len(images), -1)):
            raise ValueError("Unexpected dynamic vision grid")
        inputs = inputs.to(self.model.device)
        features = self.model.model.get_image_features(
            inputs.pixel_values.to(self.model.dtype), inputs.image_grid_thw
        ).pooler_output
        out = self.emb.expand(len(images), -1, -1).clone()
        out[self.mask.expand(len(images), -1)] = torch.cat(features).to(out.dtype)
        return out.cpu().split(1)

    def cards(self):
        cards = {}
        for kind in ("circle", "triangle"):
            for i, color in enumerate(("#ff0000", "#00bd00", "#0000ff", "#ffff00")):
                image = Image.new("RGB", self.size, "white")
                draw = ImageDraw.Draw(image)
                if kind == "circle":
                    draw.ellipse((160, 32, 416, 288), fill=color)
                else:
                    draw.polygon([(288, 24), (148, 288), (428, 288)], fill=color)
                cards[kind, i] = image
        return dict(zip(cards, self.encode(list(cards.values())), strict=True))

    def decode(self, video, end):
        # A common canvas avoids aspect distortion and makes token limits comparable.
        filters = (
            "fps=1,scale=576:320:force_original_aspect_ratio=decrease,"
            "pad=576:320:(ow-iw)/2:(oh-ih)/2,setsar=1"
        )
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-t",
            str(end),
            "-i",
            video,
            "-an",
            "-vf",
            filters,
            "-frames:v",
            str(end),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        result = subprocess.run(cmd, capture_output=True, check=False)
        if result.returncode or result.stderr.strip() or len(result.stdout) != end * self.stride:
            error = result.stderr.decode(errors="replace")[:240]
            if (
                result.returncode
                and not result.stdout
                and not any(
                    s in error.lower() for s in ("invalid data", "decoding", "nal unit", "corrupt")
                )
            ):
                raise RuntimeError(f"FFmpeg failed: {video}: {error}")
            return None
        return result.stdout

    def video(self, items):
        video = items[0]["video"]
        times = sorted({r["at"] for r in items}, reverse=True)
        if times[-1] < 1:
            raise ValueError("Invalid question time")
        cutoff = times[0]
        data = self.decode(video, cutoff)
        if data is None:
            cutoff = 0
            for t in times[1:]:
                if clean_prefix(video, t):
                    data = self.decode(video, t)
                    if data is not None:
                        cutoff = t
                        break
            print(f"Damaged/short video {video}, verified through {cutoff}s", flush=True)
        excluded = [
            {"question_id": r["id"], "at": r["at"], "verified_through": cutoff}
            for r in items
            if r["at"] > cutoff
        ]
        frames = []
        for t in range(0, cutoff, 8):
            images = [
                Image.frombytes("RGB", self.size, data[i * self.stride : (i + 1) * self.stride])
                for i in range(t, min(t + 8, cutoff))
            ]
            for emb in self.encode(images):
                frames.append((emb, self.pos + self.start + len(frames) * self.span))
        return frames, [r for r in items if r["at"] <= cutoff], excluded


def configure(a):
    groups = dataset(a.dataset)
    evidence = evidence_blocks(a.evidence, groups)
    if a.videos is not None and not 1 <= a.videos <= len(groups):
        raise ValueError("Invalid --videos")
    groups = groups[: a.videos]
    model, tok, proc = load(a.model)
    vision = Vision(model, tok, proc)
    exp = Experiment(model, tok, vision.prefix, vision.tokens, a)
    code = hashlib.sha256()
    for file in (
        "history_memory.py",
        "history_experiment.py",
        "deltas_stream.py",
        "deltas_events.py",
    ):
        code.update(Path(__file__).with_name(file).read_bytes())
    config = {
        "model": a.model,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "vision": vision.info,
        "limits": exp.limits,
        "short": a.short,
        "topk": a.topk,
        "seed": a.seed,
        "videos": len(groups),
        "questions": sum(map(len, groups)),
        "code": code.hexdigest(),
        "data": hashlib.sha256(json.dumps([groups, evidence]).encode()).hexdigest(),
    }
    config = json.loads(json.dumps(config))
    print(json.dumps(config, ensure_ascii=False), flush=True)
    manifest = a.out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Configuration changed, choose another --out")
    if not manifest.exists() and any(a.out.glob("[0-9]*.json")):
        raise ValueError("Checkpoints without a manifest, choose another --out")
    save(manifest, config)
    return exp, vision, groups, evidence


@torch.inference_mode()
def run(a):
    exp, vision, groups, evidence = configure(a)
    cards = vision.cards()
    for i, items in enumerate(groups):
        dest = a.out / f"{i:04d}.json"
        version = media_version(items[0]["video"])
        if dest.exists():
            old = json.loads(dest.read_text())
            done = sorted(r["question_id"] for r in old["records"] + old["excluded"])
            if version == old["media_version"] and done == sorted(r["id"] for r in items):
                continue
        print(f"[{i + 1}/{len(groups)}] {items[0]['video']} decoding", flush=True)
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        frames, valid, excluded = vision.video(items)
        print(f"  {len(frames)} frames, {len(valid)} questions, H1 windows + H2 swaps", flush=True)
        rows = exp.natural(frames, valid, evidence) if valid else []
        control = exp.control(frames, cards, items[0]["video"], i)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        save(
            dest,
            {
                "records": rows,
                "excluded": excluded,
                "control": control,
                "media_version": version,
                "seconds": seconds,
                "peak_GiB": torch.cuda.max_memory_allocated() / 2**30,
            },
        )
        print(f"  saved {dest.name} in {seconds:.1f}s, H3 card={control is not None}", flush=True)
        del frames
    report(a.out, require_complete=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        type=Path,
        default=Path(os.getenv("DATASET_DIR", "/home/huangboran/jiasu/StreamingBench")),
    )
    p.add_argument(
        "--model", default=os.getenv("MODEL_DIR", "/home/huangboran/HERMES/models/Qwen3.5-4B")
    )
    p.add_argument("--out", type=Path, default=Path("results/history-576"))
    p.add_argument("--videos", type=int)
    p.add_argument("--budgets", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192, 16384])
    p.add_argument("--short", type=int, default=2048)
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--evidence",
        type=Path,
        help="Optional CSV with question_id,frame (one-based sampled frame)",
    )
    a = p.parse_args()
    a.budgets = sorted(set(a.budgets))
    if a.short not in a.budgets or a.short == max(a.budgets) or a.topk < 1 or min(a.budgets) < 1:
        p.error("Require a short budget in --budgets, a larger reference, and positive limits")
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a)


if __name__ == "__main__":
    main()
