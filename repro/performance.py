"""Steady-state sliding-window ingestion and query benchmark."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import time

import torch

from .affine import Tree
from .run import positions, q, run_mode, tiny, video_blocks

MODES = ("recompute", "carry", "scan", "tree", "tree_fill")


def storage_bytes(tensors):
    sizes = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        sizes[storage.data_ptr()] = storage.nbytes()
    return sum(sizes.values())


class Profile:
    def __init__(self, cuda, detailed, start):
        self.cuda = cuda
        self.detailed = detailed
        self.start = start
        self.frames = []
        self.memory = {"summary_bytes": 0, "attention_kv_bytes": 0}
        self.index = -1
        self.pending = {}
        self.intervals = []

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def mark(self):
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter()

    def begin_frame(self, index):
        self.index = index
        if index >= self.start and not self.detailed:
            self.sync()
            self.started = time.perf_counter()

    def begin(self, name):
        if self.detailed and self.index >= self.start:
            self.pending[name] = self.mark()

    def end(self, name):
        if self.detailed and self.index >= self.start:
            self.intervals.append((name, self.pending.pop(name), self.mark()))

    def end_frame(self):
        if self.index < self.start:
            return
        self.sync()
        times = defaultdict(float)
        if self.detailed:
            for name, start, end in self.intervals:
                times[name] += start.elapsed_time(end) if self.cuda else 1000 * (end-start)
            self.intervals.clear()
        else:
            times["ingest"] = 1000 * (time.perf_counter()-self.started)
        self.frames.append(dict(block=self.index, ms=dict(times)))

    def snapshot(self, cache, stores):
        tensors = []
        for store in stores.values():
            pairs = store.nodes if isinstance(store, Tree) else store.values()
            tensors.extend(t for pair in pairs if pair is not None for t in pair)
        self.memory = dict(summary_bytes=storage_bytes(tensors),
                           attention_kv_bytes=storage_bytes(t for layer in cache.layers if hasattr(layer, "keys")
                                                            for t in (layer.keys, layer.values)))


def stats(values):
    ordered = sorted(values)
    return dict(n=len(values), p50=statistics.median(values), p95=ordered[math.ceil(.95*len(values))-1])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--video")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--windows", type=int, nargs="+")
    group.add_argument("--fit-window", type=int, help="single tree pass through first eviction and question")
    parser.add_argument("--blocks", type=int, help="default: twice the largest window plus measured frames")
    parser.add_argument("--frames", type=int, default=8, help="measure final N frames for every window")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--question", default="What is happening in this video?")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.windows = [args.fit_window] if args.fit_window is not None else (args.windows or [3,8,16,32])
    if min(*args.windows, args.frames, args.repeats, args.warmups) < 1 or len(set(args.windows)) != len(args.windows):
        parser.error("Use distinct positive windows and positive frame, warmup and repeat counts")
    args.window = max(args.windows)
    if args.fit_window is not None:
        if args.blocks is not None:
            parser.error("--fit-window sets blocks to window + 1")
        args.blocks = args.window + 1
        args.frames, args.warmups, args.repeats = 1, 0, 1
    elif args.blocks is None:
        args.blocks = 2*args.window + args.frames
    if (args.fit_window is None and args.blocks < 2*args.window + args.frames) or bool(args.model) != bool(args.video):
        parser.error("Require blocks >= twice max window + measured frames; supply both model and video for GPU")
    if args.output.exists():
        parser.error("Output exists; use a new path")
    cuda = bool(args.model)
    torch.manual_seed(7)
    if cuda:
        model = q.Qwen3_5ForConditionalGeneration.from_pretrained(args.model, local_files_only=True,
                                                                  dtype=torch.bfloat16).eval().to("cuda")
        lm = model.model.language_model
        prefix, blocks, probe = video_blocks(model, args)
        if len(blocks) != args.blocks:
            parser.error(f"Video yielded {len(blocks)} frames, need {args.blocks} at 1 fps")
    else:
        model = tiny()
        lm = model.model
        def part(n, offset):
            ids = torch.randint(1, 60, (1,n))
            return lm.embed_tokens(ids), positions(ids, offset)
        prefix = part(3,0)
        blocks = [part(4,3+4*i) for i in range(args.blocks)]
        probe = part(2,3+4*args.blocks)

    def run(window, mode, profile=None):
        return run_mode(lm, model.lm_head, prefix, blocks, probe, window, mode,
                        lm.config.max_position_embeddings, question_only=True, profile=profile)

    with args.output.open("x", encoding="utf-8") as output:
        def write(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
        write(dict(kind="config", model=args.model or "tiny", video=args.video, windows=args.windows,
                   blocks=args.blocks, measured_frames=args.frames, warmups=args.warmups, repeats=args.repeats,
                   device=torch.cuda.get_device_name() if cuda else "cpu", torch=torch.__version__,
                   prefix_tokens=prefix[0].size(1), question_tokens=probe[0].size(1),
                   block_tokens=[x.size(1) for x,_ in blocks]))
        if args.fit_window is not None:
            profile = Profile(cuda, False, args.window)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            try:
                logits, _ = run(args.window, "tree", profile)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite logits")
            except torch.cuda.OutOfMemoryError:
                write(dict(kind="out_of_memory", window=args.window,
                           peak_allocated_bytes=torch.cuda.max_memory_allocated()))
                raise
            result = dict(kind="fit_complete", window=args.window, blocks=args.blocks, mode="tree",
                          peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else None,
                          **profile.memory)
            write(result)
            print(json.dumps(result), flush=True)
            return
        table = []
        for wi, window in enumerate(args.windows):
            samples = defaultdict(lambda: defaultdict(list))
            memories = {}
            for mode in MODES:
                for _ in range(args.warmups):
                    run(window, mode)
            for repeat in range(args.repeats):
                rotation = (wi + repeat) % len(MODES)
                for mode in MODES[rotation:] + MODES[:rotation]:
                    for detailed in ([False] if mode == "recompute" else [False, True]):
                        profile = Profile(cuda, detailed, args.blocks-args.frames)
                        if cuda:
                            profile.sync()
                            torch.cuda.reset_peak_memory_stats()
                        logits, seconds = run(window, mode, profile)
                        peak = torch.cuda.max_memory_allocated() if cuda else None
                        if not torch.isfinite(logits).all():
                            raise FloatingPointError(f"Nonfinite logits: {window}, {mode}")
                        write(dict(kind="trial", window=window, mode=mode, repeat=repeat, detailed=detailed,
                                   frames=profile.frames, query_ms=seconds*1000, peak_allocated_bytes=peak,
                                   **profile.memory))
                        for frame in profile.frames:
                            for name, ms in frame["ms"].items():
                                samples[mode][name].append(ms)
                        if not detailed:
                            samples[mode]["query"].append(seconds*1000)
                            memories[mode] = dict(**profile.memory, peak_allocated_bytes=max(
                                peak, memories.get(mode, {}).get("peak_allocated_bytes", 0)) if cuda else None)
            for mode in MODES:
                row = dict(window=window, mode=mode, ms={k:stats(v) for k,v in samples[mode].items()}, **memories[mode])
                table.append(row)
                print(json.dumps(row), flush=True)
                write(dict(kind="window_summary", **row))
        def faster(field):
            medians = {(r["window"],r["mode"]):r["ms"][field]["p50"] for r in table if field in r["ms"]}
            return [w for w in args.windows if medians[w,"tree"] < medians[w,"scan"]]
        result = dict(kind="complete", tree_faster_than_scan_reconstruction=faster("reconstruct"),
                      tree_faster_than_scan_ingest=faster("ingest"))
        print("window  reconstruct_ms(scan/tree)  ingest_ms(scan/tree)  extra_summary_MiB  extra_peak_MiB")
        for w in args.windows:
            scan, tree = [next(r for r in table if r["window"] == w and r["mode"] == m) for m in ("scan", "tree")]
            peak_delta = (tree["peak_allocated_bytes"] - scan["peak_allocated_bytes"])/2**20 if cuda else None
            cells = [f"{scan['ms'][key]['p50']:.3f}/{tree['ms'][key]['p50']:.3f}" for key in ("reconstruct", "ingest")]
            print(w, *cells, round((tree["summary_bytes"]-scan["summary_bytes"])/2**20, 2),
                  round(peak_delta, 2) if cuda else "n/a")
        write(result)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
