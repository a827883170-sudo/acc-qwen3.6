"""Paired W11/W90 LVBench checkpoint audit. Python 3.9+, standard library.
Run from the repository root with python scripts/compare_lvbench_windows.py
Reads existing result directories only. No media, network, CUDA or model needed.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def load(root):
    cfg = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    if (cfg["study"], cfg["fps"], cfg["block_frames"], cfg["topk"]) != (
        "lvbench-846-v1",
        1,
        2,
        3,
    ):
        raise ValueError("Expected LVBench 1 FPS, 2 frames per block, K=3")
    rows, seen = [], set()
    for group in cfg["groups"]:
        path = root / "videos" / (group["video"] + ".json")
        data = json.loads(path.read_text(encoding="utf8"))
        if (
            data["fingerprint"] != cfg["fingerprint"]
            or [r["question_id"] for r in data["records"]] != group["ids"]
        ):
            raise ValueError(f"Wrong or incomplete run: {path}")
        for r in data["records"]:
            a, b = r["evidence"]
            modes = r["modes"]
            if (
                r["question_id"] in seen
                or r["video"] != group["video"]
                or r["at"] != group["at"]
                or r["window"] != cfg["window"]
                or not (0 <= a < b < r["at"] - 90)
                or r["answer"] not in list("ABCD")
                or modes["event"]["blocks"] != r["decision"]["top"]
            ):
                raise ValueError(f"Invalid question in {path}")
            for name in ("event", "random", "oracle"):
                m = modes[name]
                if (
                    len(m["blocks"]) != 3
                    or len(set(m["blocks"])) != 3
                    or not all(0 <= i < r["at"] // 2 for i in m["blocks"])
                    or m["before"] != modes["deltas"]["after"]
                    or m["after"] != m["before"] + m["added"] - m["lost"]
                    or m["evidence_tokens"] != (b - a) * cfg["tokens"]
                    or not 0 < m["restored"] <= 6 * cfg["tokens"]
                    or (m["added"] > 0 and not hit(r, m["blocks"]))
                    or (not m["before"] and bool(m["added"]) != hit(r, m["blocks"]))
                ):
                    raise ValueError(f"Inconsistent KV data: {r['question_id']} {name}")
            seen.add(r["question_id"])
            rows.append(r)
    if not rows:
        raise ValueError("No questions")
    return cfg, rows


def hit(row, blocks):
    # Integer-second, half-open annotations and frames sampled at i+0.5.
    a, b = row["evidence"]
    return any(2 * j < b and 2 * j + 2 > a for j in blocks)


def correct(r, name):
    return r["modes"][name]["prediction"] == r["answer"]


def paired(label, samples):
    """Question-weighted difference, resampling whole videos with replacement."""
    groups = defaultdict(list)
    for video, x, y in samples:
        groups[video].append(y - x)
    if not samples:
        print(label, "无可用题")
        return
    x = mean(s[1] for s in samples)
    y = mean(s[2] for s in samples)
    vals = [(sum(ds), len(ds)) for ds in groups.values()]
    ci = ""
    if len(vals) >= 2:
        rng = random.Random(7)
        draws = []
        for _ in range(4000):
            batch = rng.choices(vals, k=len(vals))
            draws.append(100 * sum(t[0] for t in batch) / sum(t[1] for t in batch))
        draws.sort()
        ci = f" [{draws[99]:+.2f},{draws[3899]:+.2f}]"
    changes = ""
    if all(isinstance(a, bool) and isinstance(b, bool) for _, a, b in samples):
        changes = f" 赢/输={sum(b and not a for _, a, b in samples)}/{sum(a and not b for _, a, b in samples)}"
    print(
        f"{label} n={len(samples)} 视频={len(groups)} {x:.2%}→{y:.2%} Δ{100 * (y - x):+.2f}pp{ci}{changes}"
    )


def read_pair(small, large):
    c, a = load(small)
    d, b = load(large)
    if (c["window"], c["budget"], d["window"], d["budget"]) != (11, 2048, 90, 16384):
        raise ValueError("Expected W11 and W90, respectively")
    for field in (
        "study",
        "seed",
        "model",
        "tokens",
        "topk",
        "protected",
        "margin",
        "fps",
        "size",
        "block_frames",
        "buckets",
        "annotations",
    ):
        if c[field] != d[field]:
            raise ValueError(f"Runs differ in {field}")
    for field in ("code", "torch", "transformers"):
        if c[field] != d[field]:
            print(f"注意，两次运行的 {field} 不同，请先确认其影响。")
    lookup = {r["question_id"]: r for r in b}
    if (
        len(a) != 846
        or len(b) != 846
        or {r["question_id"] for r in a} != set(lookup)
        or len({r["video"] for r in a}) != 103
    ):
        raise ValueError("Expected the same 846 questions and 103 videos")
    pairs = []
    for x in a:
        y = lookup[x["question_id"]]
        if any(
            x[k] != y[k] for k in ("video", "at", "evidence", "answer", "prompt", "gap")
        ):
            raise ValueError("Question mismatch: " + x["question_id"])
        for r in (x, y):
            for m in r["modes"].values():
                if m["prediction"] not in list("ABCD"):
                    raise ValueError("Missing prediction")
            for method in ("reset_oracle", "reset_random"):
                frames = r["modes"][method]["frames"]
                if (
                    len(frames) != r["window"]
                    or frames != sorted(set(frames))
                    or frames[6:] != list(range(r["at"] - r["window"] + 6, r["at"]))
                ):
                    raise ValueError("Unexpected reset frames")
        pairs.append((x, y))
    return pairs


def report(pairs):
    print(
        "LVBench W11→W90，逐题等权，按视频配对重采样4000次，95%区间，探索性比较。赢输按后者。"
    )

    def compare(name, group, title=None):
        paired(
            title or name,
            [(x["video"], correct(x, name), correct(y, name)) for x, y in group],
        )

    for method in (
        "text",
        "deltas",
        "random",
        "event",
        "bidir",
        "oracle",
        "reset_recent",
        "reset_random",
        "reset_oracle",
    ):
        compare(method, pairs)
    for name in ("reset_oracle", "reset_random"):
        subset = [
            (x, y)
            for x, y in pairs
            if x["modes"][name]["frames"][:6] == y["modes"][name]["frames"][:6]
        ]
        compare(name, subset, name + " 历史6帧相同")
    print("增益随窗口的变化，先逐题计算方法差再比较两窗")
    for left, right in (
        ("deltas", "event"),
        ("deltas", "bidir"),
        ("matched", "bidir"),
        ("deltas", "oracle"),
        ("reset_random", "reset_oracle"),
    ):

        def delta(r, left=left, right=right):
            return correct(r, right) - correct(r, left)

        paired(f"{right}−{left}", [(x["video"], delta(x), delta(y)) for x, y in pairs])
    print("事件块检索。新增指补回标注区间内至少一行KV。按命中分组只作描述。")

    def new(r):
        return r["modes"]["event"]["added"] > 0

    paired("Event新增率", [(a["video"], new(a), new(b)) for a, b in pairs])
    print(
        f"两窗均新增={sum(new(a) and new(b) for a, b in pairs)}题，Top3块平均重合率={mean(len(set(a['decision']['top']) & set(b['decision']['top'])) / 3 for a, b in pairs):.2%}"
    )
    for i in (0, 1):
        rows = [pair[i] for pair in pairs]
        print(f"W{rows[0]['window']}")
        paired(
            "新增率 random→event",
            [(r["video"], r["modes"]["random"]["added"] > 0, new(r)) for r in rows],
        )
        for flag in (True, False):
            part = [r for r in rows if new(r) == flag]
            paired(
                ("有" if flag else "无") + "新增 DeltaS→Event",
                [(r["video"], correct(r, "deltas"), correct(r, "event")) for r in part],
            )
        rescued = [r for r in rows if not correct(r, "deltas") and correct(r, "oracle")]
        print(
            f"DeltaS错且Oracle对 {len(rescued)} 题，Event新增 {sum(map(new, rescued))}，Event答对 {sum(correct(r, 'event') for r in rescued)}，二者兼有 {sum(new(r) and correct(r, 'event') for r in rescued)}"
        )
        groups = defaultdict(list)
        for r in rows:
            groups[r["video"]].append(r)
        controls = []
        for v, group in groups.items():
            if len(group) < 2:
                continue
            for r in group:
                other = mean(hit(r, s["decision"]["top"]) for s in group if s is not r)
                controls.append((v, other, hit(r, r["decision"]["top"])))
        paired("参考区间重叠率 同视频其他题的Top3→本题Top3", controls)
        print(
            f"逐题中位数ms  Event减DeltaS={median(r['modes']['event']['query_ms'] - r['modes']['deltas']['query_ms'] for r in rows):.1f}，检索排序={median(r['decision']['rank_ms'] for r in rows):.1f}，双向规划={median(r['decision']['plan_ms'] for r in rows):.1f}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("w11", nargs="?", type=Path, default=Path("results/lvbench-w11"))
    p.add_argument("w90", nargs="?", type=Path, default=Path("results/lvbench-w90"))
    a = p.parse_args()
    report(read_pair(a.w11, a.w90))
