"""Compare streaming QA on an identical long-video cohort at three window sizes."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from .benchmark import MODES, letter_ids, read_questions, sample_videos
from .performance import Profile, stats
from .run import q, run_mode, video_blocks

WINDOWS = (3, 64, 128)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(path)


def score(model, parts, window, ids, mode):
    lm = model.model.language_model
    cuda = model.device.type == "cuda"
    profile = Profile(cuda, False, window)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    logits, elapsed = run_mode(lm, model.lm_head, *parts, window, mode,
                               lm.config.max_position_embeddings, question_only=True, profile=profile)
    peak = torch.cuda.max_memory_allocated() if cuda else None
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite question logits")
    options = logits[-1, ids]
    return dict(prediction="ABCD"[int(options.argmax())], option_logits=options.tolist(),
                query_ms=elapsed*1000, peak_bytes=peak, **profile.memory,
                eviction_frame_ms=[row["ms"]["ingest"] for row in profile.frames])


def aggregate(rows, window):
    result = []
    for mode in MODES:
        data = [r["modes"][mode] for r in rows]
        query = stats([r["query_ms"] for r in data])
        frames = [t for r in data for t in r["eviction_frame_ms"]]
        ingest = stats(frames) if frames else {}
        correct = sum(d["prediction"] == r["gold"] for r,d in zip(rows,data))
        result.append(dict(window=window, mode=mode, questions=len(rows), correct=correct,
                           accuracy_pct=100*correct/len(rows), measured_evictions=len(frames),
                           ingest_p50_ms=ingest.get("p50"), ingest_p95_ms=ingest.get("p95"),
                           query_p50_ms=query["p50"], query_p95_ms=query["p95"],
                           peak_allocated_GiB=max(r["peak_bytes"] or 0 for r in data)/2**30,
                           summary_MiB=max(r["summary_bytes"] for r in data)/2**20,
                           cached_KV_MiB=max(r["attention_kv_bytes"] for r in data)/2**20))
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    from transformers import AutoTokenizer, Qwen2VLImageProcessorPil
    source = args.dataset/"annotations"/"Real_Time_Visual_Understanding.csv"
    questions = sample_videos([r for r in read_questions(source,args.dataset) if r[2] > max(WINDOWS)],
                              args.count,args.seed)
    device = torch.cuda.get_device_name()
    manifest = dict(model=args.model, torch=str(torch.__version__), gpu=device, seed=args.seed,
                    windows=list(WINDOWS), modes=list(MODES), fps=1, size=224,
                    questions=[dict(id=qid, video=str(path), seconds=sec, prompt=prompt, gold=gold)
                               for qid,path,sec,prompt,gold in questions])
    # A completed question can be reused only with the same code and cohort.
    code = hashlib.sha256()
    for name in ("window_sweep","run","benchmark","performance","affine","attention"):
        code.update(Path(__file__).with_name(name+".py").read_bytes())
    manifest["code_hash"] = code.hexdigest()
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out/"manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        parser.error("Configuration or cohort changed: choose a new output directory")
    save(path,manifest)
    print(f"{len(questions)} videos, {sum(r[2] for r in questions)} sampled seconds per window. Output: {args.out}",flush=True)
    model = q.Qwen3_5ForConditionalGeneration.from_pretrained(args.model, local_files_only=True,
                                                              dtype=torch.bfloat16).eval().to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    processor = Qwen2VLImageProcessorPil.from_pretrained(args.model, local_files_only=True)
    ids = letter_ids(tokenizer)
    table = []
    for window in WINDOWS:
        directory = args.out/f"w{window}"
        directory.mkdir(exist_ok=True)
        rows = []
        warmed = False
        for i,(qid,clip,sec,prompt,gold) in enumerate(questions):
            path = directory/f"{i:04d}.json"
            if path.exists():
                row = json.loads(path.read_text())
                if row["id"] != qid or row["window"] != window or set(row["modes"]) != set(MODES):
                    raise ValueError(f"Incompatible saved result: {path}")
            else:
                print(f"W={window} question {i+1}/{len(questions)}: {qid} ({sec}s)",flush=True)
                inputs = SimpleNamespace(model=args.model, video=str(clip), blocks=sec, window=window, question=prompt)
                torch.cuda.synchronize()
                started = time.perf_counter()
                prefix, blocks, probe = video_blocks(model, inputs, tokenizer=tokenizer, processor=processor,
                                                     cutoff=sec, answer_prefix="<think>\n\n</think>\n\n")
                torch.cuda.synchronize()
                preprocess_seconds = time.perf_counter() - started
                if len(blocks) <= max(WINDOWS):
                    raise ValueError(f"{qid}: decoded {len(blocks)} frames; all questions must evict at W=128")
                if not warmed:
                    print("Warming each mode through first eviction...",flush=True)
                    for mode in MODES:
                        score(model,(prefix,blocks[:window+1],probe),window,ids,mode)
                    warmed = True
                modes = {}
                rotation = i % len(MODES)
                for mode in MODES[rotation:] + MODES[:rotation]:
                    modes[mode] = score(model,(prefix,blocks,probe),window,ids,mode)
                row = dict(id=qid, window=window, frames=len(blocks),gold=gold,modes=modes,
                           preprocess_seconds=preprocess_seconds)
                del prefix,blocks,probe
                save(path,row)
            rows.append(row)
        summary = aggregate(rows,window)
        table.extend(summary)
        for r in summary:
            print(json.dumps(r),flush=True)
        save(directory/"summary.json",summary)
    with (args.out/"comparison.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"Completed all windows: {args.out/'comparison.csv'}")


if __name__ == "__main__":
    main()
