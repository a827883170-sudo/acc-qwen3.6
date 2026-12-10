"""Paired chronological StreamingBench replay, with two visual frames per GDN leaf."""

import argparse
import copy
import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

from .performance import Profile, stats
from .quality import compare
from .run import positions, q, run_mode, video_blocks
from .stream_data import SPLITS, read_dataset
from .window_sweep import save

CORE_MODES = ("recompute", "carry", "scan", "tree")
MODES = (*CORE_MODES, "recompute_each_block")


def pair_frames(frames):
    pairs = []
    for i in range(0, len(frames), 2):
        embeddings, pos = zip(*frames[i : i + 2])
        pairs.append((torch.cat(embeddings, 1), torch.cat(pos, -1)))
    return pairs


class Triggered(Exception):
    """A proactive session stops at the first positive poll."""


class ReplayProfile(Profile):
    """Time every eviction, with CUDA-event component measurements every 32 evictions."""

    def begin_frame(self, index):
        self.detailed = index >= self.start and (index - self.start) % 32 == 0
        if index >= self.start:
            self.sync()
            self.wall_start = time.perf_counter()
        super().begin_frame(index)

    def end_frame(self):
        super().end_frame()
        if self.index >= self.start:
            self.frames[-1]["ms"]["ingest"] = 1000 * (time.perf_counter() - self.wall_start)


def replay(model, prefix, frames, pairs, probes, window, mode, proactive=False, stage=None):
    lm = model.model.language_model
    cap = window // 2
    profile = ReplayProfile(prefix[0].is_cuda, False, cap)
    if stage:
        print(
            f"{stage} {mode}: {len(pairs)} blocks, {sum(map(len, probes.values()))} scheduled queries",
            flush=True,
        )
    last_log = time.monotonic()
    predictions = {}
    odd_cost = {}
    query_total = 0.0

    def ask(t, cache, forward, parts):
        nonlocal query_total
        for qid, probe, labels, ids, *on_trigger in probes.get(t, ()):
            if stage and mode == "recompute":
                print(f"{stage} {mode}: query {qid} at frame {t}", flush=True)
            profile.sync()
            started = time.perf_counter()
            # Questions branch off the video-only state. GDN and convolution caches mutate in-place.
            branch = copy.deepcopy(cache) if cache is not None else None
            out = forward([*parts, probe], branch)
            logits = model.lm_head(out.last_hidden_state[:, -1]).float().cpu()[0]
            elapsed = (time.perf_counter() - started) * 1000
            query_total += elapsed
            if not logits.isfinite().all():
                raise ValueError(f"Nonfinite logits: {qid}, t={t}, {mode}")
            pred = labels[int(logits[ids].argmax())]
            predictions[qid, t] = (
                pred,
                None if proactive else logits.double().log_softmax(-1),
                elapsed,
            )
            if proactive and pred == "yes":
                if on_trigger:
                    # Upstream asks the original instruction a second time after the trigger.
                    # Fork from the same visual context; the yes/no probe must not enter it.
                    original_probe, tokenizer = on_trigger
                    del branch, out
                    branch = copy.deepcopy(cache) if cache is not None else None
                    response = forward([*parts, original_probe], branch)
                    generated = []
                    pos = int(original_probe[1].max()) + 1
                    for _ in range(32):
                        token = model.lm_head(response.last_hidden_state[:, -1]).argmax(-1)
                        if int(token) == tokenizer.eos_token_id:
                            break
                        generated.append(int(token))
                        token = token.view(1, 1)
                        part = model.get_input_embeddings()(token), positions(token, pos)
                        response = forward([part], response.past_key_values)
                        pos += 1
                    predictions[qid, t] = (
                        pred,
                        tokenizer.decode(generated, skip_special_tokens=True).strip(),
                        elapsed,
                    )
                raise Triggered

    def on_block(i, phase, cache, forward):
        nonlocal last_log
        if phase == "after" and stage and time.monotonic() - last_log >= 15:
            print(f"{stage} {mode}: block {i + 1}/{len(pairs)}", flush=True)
            last_log = time.monotonic()
        # At an odd timestamp inside a pair, branch after eviction, before the second frame arrives.
        if phase == "before":
            t = 2 * i + 1
            if t < len(frames) and t in probes:
                profile.sync()
                started = time.perf_counter()
                if mode == "recompute_each_block":
                    ask(t, None, forward, [prefix, *pairs[max(0, i - cap + 1) : i], frames[t - 1]])
                else:
                    ask(t, cache, forward, [frames[t - 1]])
                odd_cost[i] = (time.perf_counter() - started) * 1000
        elif phase == "after":
            t = min(2 * i + 2, len(frames))
            if t in probes:
                ask(t, cache, forward, [])

    profile.sync()
    if profile.cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        if mode == "recompute":

            def forward(parts, cache):
                emb, pos = zip(*parts)
                return lm(
                    inputs_embeds=torch.cat([x.to(prefix[0].device) for x in emb], 1),
                    position_ids=torch.cat([p.to(prefix[0].device) for p in pos], -1),
                    past_key_values=cache,
                    use_cache=True,
                )

            for t in sorted(probes):
                start = 2 * max(0, (t + 1) // 2 - cap)
                ask(t, None, forward, [prefix, *frames[start:t]])
        else:
            run_mode(
                lm,
                model.lm_head,
                prefix,
                pairs,
                prefix,
                cap,
                "recompute" if mode == "recompute_each_block" else mode,
                question_only=True,
                profile=profile,
                stream_query=on_block,
            )
    except Triggered:
        if mode != "recompute" and profile.memory["attention_kv_bytes"] == 0:
            profile.memory = dict.fromkeys(profile.memory)
    profile.sync()
    total = (time.perf_counter() - started) * 1000
    return predictions, dict(
        total_ms=total,
        query_total_ms=query_total,
        peak_bytes=torch.cuda.max_memory_allocated() if profile.cuda else None,
        eviction_block_ms=[
            max(0.0, r["ms"]["ingest"] - odd_cost.get(r["block"], 0.0)) for r in profile.frames
        ],
        phase_samples_ms=[
            {k: v for k, v in r["ms"].items() if k != "ingest"}
            for r in profile.frames
            if len(r["ms"]) > 1
        ],
        **profile.memory,
    )


def session(model, tokenizer, processor, items, window, warm, *, modes=MODES, sparse_replay=True):
    first = items[0]
    proactive = "target" in first
    start = first["at"] if proactive else 0
    end = max(start + 1, first["target"] + 4) if proactive else max(x["at"] for x in items)
    args = SimpleNamespace(
        model=None, video=first["video"], blocks=end - start, window=window, question=""
    )
    print(f"Decoding and encoding {end - start} frames for {len(items)} question(s)", flush=True)
    begin = time.perf_counter()
    prefix, frames, _ = video_blocks(
        model,
        args,
        tokenizer=tokenizer,
        processor=processor,
        cutoff=end - start,
        start_second=start,
        cpu_frames=True,
        log_progress=True,
    )
    if len(frames) < end - start and not proactive:
        raise ValueError(
            f"{first['video']}: need {end - start} frames for annotated cutoff, got {len(frames)}"
        )
    pairs = pair_frames(frames)
    probes = defaultdict(list)
    labels = ("no", "yes") if proactive else tuple("ABCD")
    ids = []
    for label in labels:
        tokens = tokenizer.encode(label, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(f"Expected a single token for {label}")
        ids.append(tokens[0])
    for item in items:
        prompt = item["prompt"]
        if proactive:
            prompt += f' Is it the right time to output "{item["output"]}"? Answer yes or no.'
        text = tokenizer.encode(
            prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
            return_tensors="pt",
        ).to(model.device)
        emb = model.get_input_embeddings()(text)
        if proactive:
            original = tokenizer.encode(
                item["prompt"] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                add_special_tokens=False,
                return_tensors="pt",
            ).to(model.device)
            original_emb = model.get_input_embeddings()(original)
        for t in (
            range(1, min(len(frames), first["target"] + 4 - start) + 1) if proactive else [item["at"]]
        ):
            offset = int(frames[t - 1][1].max()) + 1
            entry = (item["id"], (emb, positions(text, offset)), labels, ids)
            if proactive:
                entry += ((original_emb, positions(original, offset)), tokenizer)
            probes[t].append(entry)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    prepared = time.perf_counter() - begin
    if warm and probes:
        n = min(len(frames), window + 2)
        # Exercise the same kernels and query branches without retaining warmup measurements.
        one = next(iter(probes.values()))[:1]
        for mode in modes:
            replay(
                model,
                prefix,
                frames[:n],
                pair_frames(frames[:n]),
                {n: one},
                window,
                mode,
                proactive,
                stage="warmup",
            )
    records = {
        x["id"]: {
            "question_id": x["id"],
            "video": x["video"],
            "split": x["split"],
            "task": x["task"],
            "window": window,
            "at": x["at"],
            "answer": x.get("answer"),
            "target": x.get("target"),
            "expired": 2 * max(0, (x["at"] + 1) // 2 - window // 2) if not proactive else 0,
            "modes": {},
        }
        for x in items
    }
    perf = {}
    sparse = {}
    for mode in modes:
        results, perf[mode] = replay(
            model, prefix, frames, pairs, probes, window, mode, proactive, stage="scored"
        )
        if mode == "recompute" and not proactive:
            reference = {key: value[1].double() for key, value in results.items()}
        for item in items:
            qid = item["id"]
            polls = [(t, p, lp, ms) for (key, t), (p, lp, ms) in results.items() if key == qid]
            if proactive:
                trigger = next((t + start for t, p, _, _ in polls if p == "yes"), None)
                content = next((text for _, p, text, _ in polls if p == "yes"), None)
                data = {
                    "trigger": trigger,
                    "output": content,
                    "expected_output": item["output"],
                    "exact_output": content is not None
                    and content.casefold() == item["output"].strip().casefold(),
                    "polls": len(polls),
                    "query_ms": [r[3] for r in polls],
                    "timing_error_s": None if trigger is None else trigger - item["target"],
                }
            else:
                t, pred, lp, ms = polls[0]
                ref = reference[qid, t]
                data = {
                    "prediction": pred,
                    "query_ms": [ms],
                    "kl": float((ref.exp() * (ref - lp.double())).sum()),
                }
            records[qid]["modes"][mode] = data
        del results
        if sparse_replay and not proactive:
            # Same stream endpoint, one last question versus the observed multi-question schedule.
            t = max(probes)
            _, measurement = replay(
                model, prefix, frames, pairs, {t: probes[t][-1:]}, window, mode, stage="sparse"
            )
            sparse[mode] = measurement["total_ms"]
    return {
        "records": list(records.values()),
        "performance": perf,
        "sparse_total_ms": sparse,
        "preprocess_seconds": prepared,
        "frames": len(frames),
    }


def report(sessions, modes=MODES):
    records = [r for s in sessions for r in s["records"]]
    summary = {}
    for split in (*SPLITS, "Proactive_Output_50"):
        rows = [r for r in records if r["split"] == split]
        if not rows:
            continue
        sub = [s for s in sessions if s["records"][0]["split"] == split]
        out = summary[split] = {
            "questions": len(rows),
            "videos": len({r["video"] for r in rows}),
            "modes": {},
        }
        out["input_modality"] = "vision_only"
        for mode in modes:
            ms = [t for r in rows for t in r["modes"][mode]["query_ms"]]
            per = [s["performance"][mode] for s in sub]
            blocks = [t for p in per for t in p["eviction_block_ms"]]
            metrics = out["modes"][mode] = {
                "query_ms": stats(ms) if ms else None,
                "eviction_block_ms": stats(blocks) if blocks else None,
                "peak_bytes": max(p["peak_bytes"] or 0 for p in per),
                "summary_bytes": max(
                    (p["summary_bytes"] for p in per if p["summary_bytes"] is not None), default=None
                ),
                "attention_kv_bytes": max(
                    (p["attention_kv_bytes"] for p in per if p["attention_kv_bytes"] is not None),
                    default=None,
                ),
                "replay_seconds": sum(p["total_ms"] for p in per) / 1000,
                "vision_and_replay_seconds": sum(s["preprocess_seconds"] for s in sub)
                + sum(p["total_ms"] for p in per) / 1000,
            }
            phases = defaultdict(list)
            for p in per:
                for sample in p["phase_samples_ms"]:
                    for name, value in sample.items():
                        phases[name].append(value)
            metrics["sampled_phase_ms"] = {name: stats(values) for name, values in phases.items()}
            if mode in sub[0]["sparse_total_ms"]:
                metrics["one_last_query_replay_seconds"] = (
                    sum(s["sparse_total_ms"][mode] for s in sub) / 1000
                )
            if split.startswith("Proactive_Output"):
                errors = [r["modes"][mode]["timing_error_s"] for r in rows]
                metrics["trigger_accuracy"] = {
                    str(n): sum(e is not None and abs(e) <= n for e in errors) / len(rows)
                    for n in (1, 2, 3, 4)
                }
                metrics["exact_output_and_within_4s"] = sum(
                    r["modes"][mode]["exact_output"] and e is not None and abs(e) <= 4
                    for r, e in zip(rows, errors)
                ) / len(rows)
                metrics["no_trigger"] = errors.count(None)
            else:
                metrics.update(
                    accuracy=sum(r["answer"] == r["modes"][mode]["prediction"] for r in rows)
                    / len(rows),
                    mean_kl=statistics.mean(r["modes"][mode]["kl"] for r in rows),
                )
        if not split.startswith("Proactive_Output"):
            out["paired"] = {}
            out["quality_by_expiry"] = {}
            for name, selected in [
                ("all", rows),
                ("no_expiry", [r for r in rows if not r["expired"]]),
                ("through_1_window", [r for r in rows if 0 < r["expired"] <= r["window"]]),
                (
                    "one_to_two_windows",
                    [r for r in rows if r["window"] < r["expired"] <= 2 * r["window"]],
                ),
                ("over_2_windows", [r for r in rows if r["expired"] > 2 * r["window"]]),
            ]:
                if selected:
                    out["quality_by_expiry"][name] = {
                        m: {
                            "questions": len(selected),
                            "accuracy": statistics.mean(
                                r["answer"] == r["modes"][m]["prediction"] for r in selected
                            ),
                            "mean_kl": statistics.mean(r["modes"][m]["kl"] for r in selected),
                        }
                        for m in modes
                    }
                    out["paired"][name] = {
                        m: compare(selected, m, "tree", 7) for m in ("recompute", "carry", "scan")
                    }
    return summary


@torch.inference_mode()
def main():
    from transformers import AutoTokenizer, Qwen2VLImageProcessorPil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--windows", type=int, nargs="+", default=[128, 64, 4])
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument(
        "--core",
        action="store_true",
        help="Evaluate the four primary modes on every question, with one scored replay per mode",
    )
    a = parser.parse_args()
    modes = CORE_MODES if a.core else MODES
    if any(w < 2 or w % 2 for w in a.windows) or len(set(a.windows)) != len(a.windows):
        parser.error("Choose distinct positive even frame windows for two-frame block eviction")
    source = a.annotations or next(
        (
            p
            for p in (a.dataset / "annotations", a.dataset / "StreamingBench", a.dataset)
            if (p / "Real_Time_Visual_Understanding.csv").exists()
        ),
        a.dataset / "annotations",
    )
    groups = read_dataset(a.dataset, source)
    print(
        f"Validated {sum(map(len, groups.values()))} annotation rows (including the separate 50-row view), {len({v for _, v in groups})} videos.",
        flush=True,
    )
    if a.preflight:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.read_bytes())
    manifest = {
        "code": digest.hexdigest(),
        "dataset": hashlib.sha256(json.dumps(list(groups.values())).encode()).hexdigest(),
        "model": str(Path(a.model).resolve()),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "windows": a.windows,
        "modes": list(modes),
        "sparse_replay": not a.core,
        "frames_per_block": 2,
        "fps": 1,
    }
    dest = a.out / "manifest.json"
    if dest.exists() and json.loads(dest.read_text()) != manifest:
        parser.error("Run configuration changed; select a new output directory")
    save(dest, manifest)
    model = (
        q.Qwen3_5ForConditionalGeneration.from_pretrained(
            a.model, local_files_only=True, dtype=torch.bfloat16
        )
        .eval()
        .to("cuda")
    )
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    processor = Qwen2VLImageProcessorPil.from_pretrained(a.model, local_files_only=True)
    for window in a.windows:
        directory = a.out / f"w{window}"
        directory.mkdir(exist_ok=True)
        sessions = []
        warmed = False
        for i, items in enumerate(groups.values()):
            for j, unit in enumerate(([x] for x in items) if "target" in items[0] else [items]):
                path = directory / f"{i:04d}-{j}.json"
                if not path.exists():
                    print(f"W={window} {i + 1}/{len(groups)} {unit[0]['id']}", flush=True)
                    result = session(
                        model,
                        tokenizer,
                        processor,
                        unit,
                        window,
                        not warmed,
                        modes=modes,
                        sparse_replay=not a.core,
                    )
                    save(path, result)
                    warmed = True
                result = json.loads(path.read_text())
                if [r["question_id"] for r in result["records"]] != [x["id"] for x in unit] or any(
                    r["window"] != window or set(r["modes"]) != set(modes) for r in result["records"]
                ):
                    raise ValueError(f"Incompatible checkpoint: {path}")
                sessions.append(result)
        save(directory / "report.json", report(sessions, modes))
        print(f"Completed W={window}: {directory / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
