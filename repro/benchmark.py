"""Paired, offline StreamingBench real-time visual understanding evaluation."""
import argparse
import ast
import csv
import hashlib
import json
import math
import re
import random
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

from .quality import paired_report
from .run import q, run_mode, video_blocks

MODES = ("recompute", "carry", "scan", "tree", "tree_fill")
LETTERS = "ABCD"


def read_questions(csv_path, dataset):
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            qid = row["question_id"]
            match = re.fullmatch(r".*_sample_(\d+)_\d+", qid)
            options = ast.literal_eval(row["options"])
            if not match or len(options) != 4 or row["answer"].strip() not in list(LETTERS):
                raise ValueError(f"Invalid multiple-choice annotation: {qid}")
            fields = row["time_stamp"].strip().split(":")
            if len(fields) not in (2, 3):
                raise ValueError(f"Invalid timestamp: {qid}")
            seconds = 0
            for field in fields:
                seconds = 60 * seconds + int(field)
            if seconds < 1:
                raise ValueError(f"Question precedes first sampled frame: {qid}")
            video = dataset / "Real_Time_Visual_Understanding" / f"sample_{match[1]}" / "video.mp4"
            prompt = row["question"] + "\n" + "\n".join(options) + "\nAnswer with one letter (A, B, C or D)."
            yield qid, video, seconds, prompt, row["answer"].strip()


def sample_videos(questions, count, seed):
    by_video = {}
    for question in questions:
        by_video.setdefault(question[1], []).append(question)
    if not 1 <= count <= len(by_video):
        raise ValueError(f"Requested {count} videos; available: {len(by_video)}")
    rng = random.Random(seed)
    return [rng.choice(by_video[path]) for path in rng.sample(sorted(by_video), count)]


def letter_ids(tokenizer):
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(x) != 1 for x in ids) or len({tuple(x) for x in ids}) != 4:
        raise ValueError("A/B/C/D must be distinct single tokens")
    return [item[0] for item in ids]


def evaluate(model, prefix, blocks, probe, window, candidates):
    rows = {}
    for mode in MODES:
        if model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        states = {}
        logits, seconds = run_mode(model.model.language_model, model.lm_head, prefix, blocks,
                                  probe, window, mode, model.config.text_config.max_position_embeddings,
                                  question_only=True, state_sink=states)
        logp = logits[-1].double().log_softmax(-1)
        if not torch.isfinite(logp).all():
            raise RuntimeError(f"Nonfinite question logits for {mode}")
        if mode == "recompute":
            reference = logp
            reference_states = states
        errors = {}
        for idx, state in states.items():
            target = reference_states[idx]
            norm = torch.linalg.vector_norm(target).item()
            if norm:
                errors[str(idx)] = float(torch.linalg.vector_norm(state - target)) / norm
        choices = logits[-1, candidates].double()
        top = choices.topk(2).values
        rows[mode] = dict(option_logits=dict(zip(LETTERS, choices.tolist())),
                          top_two_logit_margin=float(top[0] - top[1]), relative_state_error_by_layer=errors,
                          mean_relative_state_error=statistics.mean(errors.values()) if errors else None,
                          prediction=LETTERS[int(logp[candidates].argmax())],
                          kl=float((reference.exp() * (reference-logp)).sum()),
                          query_seconds=seconds,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated() if model.device.type == "cuda" else None)
    return rows


def summarize(records):
    summary = {}
    for mode in MODES:
        correct = [r["modes"][mode]["prediction"] == r["answer"] for r in records]
        times = sorted(r["modes"][mode]["query_seconds"] for r in records)
        summary[mode] = dict(questions=len(records), correct=sum(correct), accuracy=statistics.mean(correct),
                             p50_query_seconds=statistics.median(times),
                             p95_query_seconds=times[math.ceil(.95*len(times))-1],
                             mean_kl=statistics.mean(r["modes"][mode]["kl"] for r in records))
    return summary


def paired_expiry_results(records):
    bins = {}
    for row in records:
        ratio = row["expired"] / row["window"]
        name = next((label for upper, label in ((0, "0"), (.5, "(0,0.5]"), (1, "(0.5,1]"),
                                                (2, "(1,2]"), (4, "(2,4]"), (8, "(4,8]"))
                     if ratio <= upper), ">8")
        bins.setdefault(name, []).append(row)
    result = {}
    for name, rows in bins.items():
        gain = loss = 0
        for row in rows:
            carry = row["modes"]["carry"]["prediction"] == row["answer"]
            tree = row["modes"]["tree"]["prediction"] == row["answer"]
            gain += tree and not carry
            loss += carry and not tree
        result[name] = dict(questions=len(rows), only_tree_correct=gain, only_carry_correct=loss,
                            tree_minus_carry_points=100 * (gain-loss) / len(rows))
    return result


@torch.inference_mode()
def main():
    from transformers import AutoTokenizer, Qwen2VLImageProcessorPil
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--limit", type=int, help="number of scored questions (default: full split)")
    parser.add_argument("--sample-videos", type=int, help="sample distinct videos and one question per video")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0, help="zero-based shard of the selected question list")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.window < 1 or args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid window, offset or limit")
    source = args.annotations or args.dataset / "annotations" / "Real_Time_Visual_Understanding.csv"
    questions = list(read_questions(source, args.dataset))
    if args.sample_videos is None:
        questions = questions[args.offset:][:args.limit]
    else:
        if args.offset or args.limit is not None:
            parser.error("--sample-videos selects from the full CSV; omit --limit and --offset")
        questions = sample_videos(questions, args.sample_videos, args.seed)
    selection_count = len(questions)
    if not 0 <= args.shard < args.shards <= selection_count:
        parser.error("Require 0 <= shard < shards <= number of selected questions")
    selection_hash = hashlib.sha256(json.dumps(questions, default=str).encode()).hexdigest()
    questions = questions[args.shard::args.shards]
    if not questions:
        parser.error("No questions selected")
    if args.output.exists():
        parser.error("Output file already exists; select a new path")
    model = q.Qwen3_5ForConditionalGeneration.from_pretrained(args.model, local_files_only=True,
                                                              dtype=torch.bfloat16).eval().to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    processor = Qwen2VLImageProcessorPil.from_pretrained(args.model, local_files_only=True)
    candidates = letter_ids(tokenizer)
    records = []
    warmed_up = False
    with args.output.open("x", encoding="utf-8") as output:
        for qid, path, seconds, prompt, answer in questions:
            inputs = SimpleNamespace(model=args.model, video=str(path), blocks=seconds,
                                     window=args.window, question=prompt)
            prefix, blocks, probe = video_blocks(model, inputs, tokenizer=tokenizer, processor=processor,
                                                 cutoff=seconds, answer_prefix="<think>\n\n</think>\n\n")
            if not warmed_up:
                evaluate(model, prefix, blocks, probe, args.window, candidates)
                warmed_up = True
            rows = evaluate(model, prefix, blocks, probe, args.window, candidates)
            record = dict(question_id=qid, video=str(path), cutoff_seconds=seconds, frames=len(blocks),
                          expired=max(0,len(blocks)-args.window), window=args.window, answer=answer, modes=rows)
            print(json.dumps(record), file=output, flush=True)
            print(f"{qid}  gold={answer}  " + " ".join(f"{m}={r['prediction']}" for m,r in rows.items()), flush=True)
            records.append(record)
            del prefix, blocks, probe
        report = dict(shard=args.shard, shards=args.shards, selection_count=selection_count,
                      selection_hash=selection_hash, summary=summarize(records), paired=paired_report(records), expiry_bins=paired_expiry_results(records),
                      model=args.model, annotations=str(source), offset=args.offset, window=args.window,
                      distinct_videos=len({r["video"] for r in records}), sample_videos=args.sample_videos,
                      sampling_seed=args.seed if args.sample_videos else None)
        print(json.dumps(report), file=output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
