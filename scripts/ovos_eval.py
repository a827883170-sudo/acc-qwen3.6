"""Long-history QA with cold-interval annotations and bounded GPU KV."""

import copy
import random
import subprocess
import time
from collections import defaultdict

import torch
from deltas_events import forward
from history_memory import Experiment, join, restrict
from PIL import Image
from torch.nn import functional as F


def decode(vision, path, end):
    # Output tick i chooses a frame just before i+0.5 s. Retain only completed seconds.
    filters = (
        "fps=1:round=near,scale=576:320:force_original_aspect_ratio=decrease,"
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
        str(path),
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
    frames = []
    # Keep embeddings on the host, never a whole uncompressed video.
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            for start in range(0, end, 8):
                images = []
                for t in range(start, min(start + 8, end)):
                    buf = proc.stdout.read(vision.stride)
                    if len(buf) != vision.stride:
                        raise ValueError(
                            f"{path}: decoded {t}/{end} frames, check media and duration"
                        )
                    images.append(Image.frombytes("RGB", vision.size, buf))
                for x in vision.encode(images):
                    frames.append(
                        (x, vision.pos + vision.start + len(frames) * vision.span)
                    )
                if start and start % 256 == 0:
                    print(f"  encoded {len(frames)}/{end}", flush=True)
            if proc.wait() or len(frames) != end:
                raise ValueError(f"{path}: FFmpeg or frame count failure")
        finally:
            if proc.poll() is None:
                proc.kill()
    return frames


def spaced(indices, n):
    """Sample at the midpoints of n equal bins without duplicating frames."""
    if n >= len(indices):
        return list(indices)
    return [indices[(2 * i + 1) * len(indices) // (2 * n)] for i in range(n)]


def plan(item, ranking, short, long, topk, seed):
    """Rankings and random draws are blind to annotated intervals and answers."""
    stop = item["at"] - short
    count = stop // 2
    if count < 1 or sorted(ranking) != list(range(count)):
        raise ValueError("Expected all and only fully evicted two-frame blocks")
    k = min(topk, count)
    rng = random.Random(f"{seed}:{item['question_id']}")
    event = ranking[:k]
    random_ids = rng.sample(range(count), k)
    start, end = item["evidence"]
    evidence = [j for j in range(stop) if start <= j + 0.5 <= end]
    targets = sorted({j // 2 for j in evidence if j // 2 < count})
    if not targets or end >= stop + 0.5:
        raise ValueError(
            f"{item['question_id']}: no cold evidence or evidence in short window"
        )
    # Only the annotation controls see the interval. Match the number of swaps,
    # supplementing a short interval with the best remaining non-evidence blocks.
    oracle = spaced(targets, k)
    oracle.extend([j for j in event if j not in oracle][: k - len(oracle)])
    rich = spaced(evidence, long - short)
    draws = sorted(rng.sample(range(stop), len(rich)))
    audit = {
        "candidates": count,
        "evidence_blocks": targets,
        "evidence_frames": len(evidence),
        "interval_frames": rich,
        "sampled_frames": draws,
        "long_overlap": sum(j >= item["at"] - long for j in evidence),
    }
    for name, ids in (("event", event), ("random", random_ids), ("oracle", oracle)):
        covered = sum(j // 2 in ids for j in evidence)
        audit[name] = {
            "blocks": ids,
            "hit": covered > 0,
            "coverage": covered / len(evidence),
        }
    return audit


def full_layers(cache):
    return (layer for layer in cache.layers if hasattr(layer, "keys"))


def snapshot(cache, n):
    return [
        (
            layer.keys[:, :, -n:].to("cpu", copy=True).contiguous(),
            layer.values[:, :, -n:].to("cpu", copy=True).contiguous(),
        )
        for layer in full_layers(cache)
    ]


def swap(cache, pages, ids, prefix, block):
    """Replace the oldest equally sized hot region. Preserve prefix, positions and GDN."""
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate cold blocks")
    branch = copy.deepcopy(cache)
    for l, layer in enumerate(full_layers(branch)):
        for j, attr in enumerate(("keys", "values")):
            x = getattr(layer, attr)
            if prefix + len(ids) * block >= x.size(2):
                raise ValueError("Swap would overwrite all recent context")
            for slot, idx in enumerate(sorted(ids)):
                offset = prefix + slot * block
                x[:, :, offset : offset + block].copy_(pages[idx][l][j])
    return branch


class LongMemory(Experiment):
    def run_video(self, frames, items, *, low_ram=False):
        short, long = self.limits[self.short], self.limits[self.long]
        labels = self.labels[:]
        attn = next(l.self_attn for l in self.lm.layers if hasattr(l, "self_attn"))
        schedule = defaultdict(list)
        for item in items:
            schedule[item["at"]].append(item)
        if min(schedule) <= short or max(schedule) > len(frames):
            raise ValueError("Invalid query time")
        keys, rows, pages = [], {}, {}
        required = set()

        def rank(cache, item, probe):
            queries = []
            hook = attn.q_norm.register_forward_hook(
                lambda m, x, out: queries.append(out)
            )
            try:
                base = self.predict(copy.deepcopy(cache), probe)
            finally:
                hook.remove()
            n = len(self.tok.encode(item["stem"], add_special_tokens=False))
            q = queries[0][0, :n].float().mean(0)
            q = q.reshape(-1, attn.num_key_value_groups, attn.head_dim).mean(1)
            count = (item["at"] - short) // 2
            sim = F.cosine_similarity(
                torch.stack(keys[:count]), q.flatten().cpu()[None], dim=1
            )
            if not sim.isfinite().all():
                raise ValueError("Non-finite ranking")
            return base, torch.argsort(sim, descending=True, stable=True).tolist()

        def ask(at, cache, phase):
            for item in schedule[at]:
                qid = item["question_id"]
                self.labels = labels[: item["options"]]
                prompt = item["prompt"]
                probe = self.probe(prompt, int(frames[at - 1][1].max()) + 1)
                if phase != "answer":
                    base, ranking = rank(cache, item, probe)
                    audit = plan(item, ranking, short, long, self.topk, self.seed)
                    for name in ("event", "random", "oracle"):
                        required.update(audit[name]["blocks"])
                    rows[qid] = dict(
                        item,
                        window=self.short,
                        expired=at - short,
                        retrieval=audit,
                        modes={"recent": base},
                    )
                    if phase == "rank":
                        continue
                row = rows[qid]
                modes, audit = row["modes"], row["retrieval"]
                if phase == "answer":
                    repeat = self.predict(copy.deepcopy(cache), probe)
                    if repeat["prediction"] != modes["recent"]["prediction"]:
                        raise ValueError(f"{qid}: unstable Recent prediction on replay")
                    modes["recent"] = repeat
                tail = frames[at - short : at]
                modes["text"] = self.reset([], prompt)
                modes["short"] = self.reset(tail, prompt)
                modes["long"] = self.reset(frames[max(0, at - long) : at], prompt)
                for name, field in (
                    ("interval", "interval_frames"),
                    ("sampled", "sampled_frames"),
                ):
                    modes[name] = self.reset(
                        [frames[i] for i in audit[field]] + tail, prompt
                    )
                for name in ("event", "random", "oracle"):
                    ids = audit[name]["blocks"]
                    modes[name] = self.predict(
                        swap(cache, pages, ids, self.sink, 2 * self.tokens), probe
                    )
                    if name in ("oracle", "event"):
                        # Identical visible frames, reset state instead of historical KV.
                        raw = [
                            frames[i] for j in sorted(ids) for i in (2 * j, 2 * j + 1)
                        ]
                        modes[name + "_reset"] = self.reset(
                            raw + tail[2 * len(ids) :], prompt
                        )

        def advance(cache, part):
            cache = forward(self.lm, [part], cache).past_key_values
            restrict(cache, self.sink, short * self.tokens)
            return cache

        def capture(m, x, out):
            keys.append(F.normalize(out.float().mean(1).flatten(1), dim=1)[0].cpu())

        # Default: archive each completed block once. In low-RAM mode the first
        # pass records choices, then the replay saves only the requested pages.
        try:
            for phase in ("rank", "answer") if low_ram else ("stream",):
                cache = forward(self.lm, [self.prefix], None).past_key_values
                last = time.monotonic()
                for t in range(0, max(schedule), 2):
                    if time.monotonic() - last >= 45:
                        print(f"  {phase} {t}/{max(schedule)} frames", flush=True)
                        last = time.monotonic()
                    if t + 1 in schedule:
                        ask(t + 1, advance(copy.deepcopy(cache), frames[t]), phase)
                    if t + 2 > max(schedule):
                        break
                    hook = (
                        attn.k_norm.register_forward_hook(capture)
                        if phase != "answer"
                        else None
                    )
                    try:
                        cache = advance(cache, join(frames[t : t + 2]))
                    finally:
                        if hook is not None:
                            hook.remove()
                    if phase == "stream" or (phase == "answer" and t // 2 in required):
                        pages[t // 2] = snapshot(cache, 2 * self.tokens)
                    if t + 2 in schedule:
                        ask(t + 2, cache, phase)
                del cache
        finally:
            self.labels = labels
        if len(rows) != len(items) or not required.issubset(pages):
            raise ValueError("Incomplete question or block replay")
        return list(rows.values())
