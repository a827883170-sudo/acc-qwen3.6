"""Read the completed LVBench P0 expansion checkpoints. No model or CUDA needed."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lvbench_answer_report import contrast
from lvbench_expand_report import KS, STUDY, atomic, latency, validate


def partition(rows, left, right):
    """Partition every question, including cases that already had evidence at left."""
    groups = {"首次补回": [], "已有且继续补回": [], "已有未增加": [], "两档均无": []}
    for r in rows:
        a, b = (r["modes"][key]["added"] for key in (left, right))
        if b < a:
            raise ValueError("Non-nested evidence")
        if a == 0:
            key = "首次补回" if b else "两档均无"
        else:
            key = "已有且继续补回" if b > a else "已有未增加"
        groups[key].append(r)
    return groups


def costs(rows, key):
    # The difference of marginal medians need not equal the median difference.
    samples = []
    for r in rows:
        m = r["modes"][key]
        probe = r["probe_ms"] + r["rank_ms"] if key != "resident" else 0
        samples.append(
            {
                "probe_rank": probe,
                "h2d": m["h2d_ms"],
                "other_prepare": m["prepare_ms"] - m["h2d_ms"],
                "forward": m["forward_ms"],
                "total": probe + m["answer_ms"],
                "without_h2d": probe + m["answer_ms"] - m["h2d_ms"],
                "probe_plus_forward": probe + m["forward_ms"],
            }
        )
    return {field: latency([s[field] for s in samples]) for field in samples[0]}


def summarize(rows, seed, prune):
    lines = [
        f"P0 预算诊断 · {len(rows)}题 · 后者减前者 pp [按视频配对95%区间] 赢/输，事后分组仅作描述"
    ]
    pairs = {}

    def pair(source, left, right, label=""):
        name = f"{left}→{right} {label}".rstrip()
        if not source:
            lines.append(f"{name} n=0")
            return
        c = contrast(source, [right], [left], seed)
        pairs[name] = c
        ci = c["ci95"]
        interval = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "单视频"
        lines.append(
            f"{name} n={len(source)} {c['delta_pp']:+.2f} {interval} {c['wins']}/{c['losses']}"
        )

    pair(rows, "resident", "multi96")
    for left, right in (("multi24", "multi96"), ("multi96", "multi192")):
        pair(rows, left, right)
        for group, subset in partition(rows, left, right).items():
            pair(subset, left, right, group)
    if prune:
        lines.append("C6 固定原Top24，驻留预算内比较。移出指移出至少一行标注KV")
        c6 = [dict(r, modes=r["c6"]) for r in rows]
        for policy in ("query_swap", "random_swap", "deltas_swap", "reverse_swap"):
            pair(c6, "resident", policy)
            pair(c6, "full", policy)
            for lost in (False, True):
                subset = [r for r in c6 if bool(r["modes"][policy]["lost"]) == lost]
                pair(subset, "full", policy, "有移出" if lost else "无移出")
        # Is the selection policy capable of changing the answer even with
        # identical evidence-row counts? This does not imply identical evidence.
        subset = [
            r
            for r in c6
            if r["modes"]["query_swap"]["lost"]
            == r["modes"]["random_swap"]["lost"]
            == 0
        ]
        pair(subset, "random_swap", "query_swap", "均无移出")
    lines.append(
        "逐题计时 P50 ms · 探测排序 回传 其余准备 前向 总计 去回传后账面耗时 探测排序加前向"
    )
    metrics = {}
    fields = (
        "probe_rank",
        "h2d",
        "other_prepare",
        "forward",
        "total",
        "without_h2d",
        "probe_plus_forward",
    )
    for key in ["resident", *(f"multi{k}" for k in KS)]:
        metrics[key] = a = costs(rows, key)
        lines.append(key + " " + " ".join(f"{a[k][0]:.1f}" for k in fields))
    lines.append(
        "账面扣减保持其余阶段不变。其余准备含选行、CPU打包、GPU组装、问题编码及同步。"
    )
    return {
        "questions": len(rows),
        "paired": pairs,
        "times_ms_p50_p95": metrics,
    }, "\n".join(lines) + "\n"


def run(root):
    cfg = json.loads((root / "manifest.json").read_text())
    if cfg.get("study") != STUDY or cfg.get("topks") != list(KS):
        raise ValueError("Expected results/lvbench-p0-expand")
    rows = []
    for g in cfg["groups"]:
        path = root / "videos" / (g["video"] + ".json")
        if not path.exists():
            raise FileNotFoundError(
                f"Complete the P0 expansion run first. Missing {path}"
            )
        data = json.loads(path.read_text())
        validate(data, cfg, g)
        rows.extend(data["records"])
    if not rows or max(Counter(r["question_id"] for r in rows).values()) != 1:
        raise ValueError("Missing or repeated questions")
    result, text = summarize(rows, cfg["seed"], cfg["prune"])
    result.update(fingerprint=cfg["fingerprint"], videos=len(cfg["groups"]))
    atomic(
        root / "budget-diagnostic.json",
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
    )
    atomic(root / "budget-diagnostic.txt", text)
    print(text, end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, nargs="?", default=Path("results/lvbench-p0-expand")
    )
    run(p.parse_args().root)
