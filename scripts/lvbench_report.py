"""Read only complete LVBench video checkpoints. No model, video files or CUDA needed."""

import json
import math
from collections import Counter
from statistics import median

from ovos_study_report import atomic, metrics

from repro.quality import compare

STREAM = ("deltas", "random", "event", "forced", "matched", "bidir", "oracle")
RESET = ("text", "reset_recent", "reset_random", "reset_oracle")
PAIRS = (
    ("deltas", "event"),
    ("event", "bidir"),
    ("deltas", "bidir"),
    ("random", "event"),
    ("random", "bidir"),
    ("event", "forced"),
    ("forced", "bidir"),
    ("event", "matched"),
    ("matched", "bidir"),
    ("deltas", "oracle"),
    ("bidir", "oracle"),
    ("text", "reset_recent"),
    ("reset_recent", "reset_oracle"),
    ("reset_random", "reset_oracle"),
)


def validate(data, config, group):
    rows = data["records"]
    if (
        data["fingerprint"] != config["fingerprint"]
        or [r["question_id"] for r in rows] != group["ids"]
    ):
        raise ValueError(f"Wrong run or incomplete checkpoint: {group['video']}")
    for row in rows:
        modes, decision = row["modes"], row["decision"]
        k, top = decision["k"], decision["top"]
        if (
            row["window"] != config["window"]
            or row["video"] != group["video"]
            or row["at"] != group["at"]
            or row["gap"] <= 90
            or row["answer"] not in list("ABCD")
            or set(modes) != set(STREAM + RESET)
            or len(top) != 3
            or k not in range(4)
            or modes["event"]["blocks"] != top
            or modes["forced"]["blocks"] != top
            or modes["bidir"]["blocks"] != top[:k]
            or modes["matched"]["blocks"] != top[:k]
        ):
            raise ValueError(f"Invalid LVBench pairing: {row['question_id']}")
        base = modes["deltas"]
        for name, m in modes.items():
            logits = m["logits"]
            if (
                len(logits) != 4
                or not all(map(math.isfinite, logits))
                or m["prediction"] != "ABCD"[logits.index(max(logits))]
                or not math.isfinite(m["query_ms"])
                or m["query_ms"] < 0
            ):
                raise ValueError(f"Invalid prediction: {name}")
            if name in RESET:
                frames = m["frames"]
                if (
                    len(frames) != (0 if name == "text" else row["window"])
                    or frames != sorted(set(frames))
                    or any(i < 0 or i >= row["at"] for i in frames)
                ):
                    raise ValueError("Invalid reset frame list")
                continue
            ids = m["blocks"]
            n = 0 if name == "deltas" else k if name in ("bidir", "matched") else 3
            if (
                len(ids) != n
                or len(set(ids)) != n
                or any(j < 0 or 2 * j + 2 > row["at"] for j in ids)
                or m["before"] != base["after"]
                or m["evidence_tokens"] != base["evidence_tokens"]
                or m["after"] != m["before"] + m["added"] - m["lost"]
                or not 0 <= m["after"] <= m["evidence_tokens"]
                or not 0 <= m["added"] <= m["restored"] <= 2 * n * config["tokens"]
                or not 0 <= m["lost"] <= m["restored"]
                or bool(n) != bool(m["restored"])
                or bool(n) != bool(m["bytes"])
            ):
                raise ValueError(f"Invalid KV accounting: {name}")
        for left, right, changed in (
            ("event", "forced", "changed_victims_k3"),
            ("matched", "bidir", "changed_victims_selected"),
        ):
            a, b = modes[left], modes[right]
            if (
                a["restored"] != b["restored"]
                or a["bytes"] != b["bytes"]
                or not 0 <= decision[changed] <= a["restored"]
                or (
                    not a["restored"]
                    and (a["logits"] != base["logits"] or b["logits"] != base["logits"])
                )
            ):
                raise ValueError("Unexpected change in a controlled pair")


def summary(rows, seed):
    result = {"n": len(rows), "videos": len({r["video"] for r in rows})}
    methods = {name: metrics(rows, name) for name in STREAM}
    for name in RESET:
        times = sorted(r["modes"][name]["query_ms"] for r in rows)
        correct = sum(r["modes"][name]["prediction"] == r["answer"] for r in rows)
        methods[name] = {
            "correct": correct,
            "accuracy_pct": 100 * correct / len(rows),
            "query_ms_p50": median(times),
            "query_ms_p95": times[math.ceil(0.95 * len(times)) - 1],
        }
    result["methods"] = methods
    result["k_counts"] = dict(sorted(Counter(r["decision"]["k"] for r in rows).items()))
    for field in ("changed_victims_k3", "changed_victims_selected"):
        result[field] = sum(r["decision"][field] > 0 for r in rows)
    result["paired"] = {}
    for a, b in PAIRS:
        test = compare(rows, a, b, seed)
        test.pop("disagreements")
        result["paired"][f"{a} → {b}"] = test
    return result


def paired_line(name, test):
    ci = test["paired_video_bootstrap_95pct"]
    interval = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "—"
    return (
        f"{name} {test['delta_points']:+.2f} {interval} "
        f"赢/输={test['only_candidate_correct']}/{test['only_baseline_correct']}"
    )


def report(out):
    cfg = json.loads((out / "manifest.json").read_text())
    if cfg.get("study") != "lvbench-846-v1":
        raise ValueError("Not an LVBench run")
    videos = []
    for group in cfg["groups"]:
        path = out / "videos" / (group["video"] + ".json")
        if path.exists():
            data = json.loads(path.read_text())
            validate(data, cfg, group)
            videos.append(data)
    rows = [r for v in videos for r in v["records"]]
    if len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated question IDs")
    complete = len(videos) == len(cfg["groups"])
    n_total = sum(len(g["ids"]) for g in cfg["groups"])
    lines = [
        (
            f"LVBench {'完成' if complete else '进行中'} 视频 {len(videos)}/{len(cfg['groups'])} "
            f"题 {len(rows)}/{n_total} W{cfg['window']} K≤3 保护5帧 margin={cfg['margin']} seed={cfg['seed']}"
        )
    ]
    if not rows:
        print(lines[0])
        return
    perf = {
        "seconds": sum(v["seconds"] for v in videos),
        "peak_allocated_GiB": max(v["peak_bytes"] for v in videos) / 2**30,
        "peak_archive_GiB": max(v["archive_bytes"] for v in videos) / 2**30,
        "ingest_s": sum(v["ingest_s"] for v in videos),
    }
    lines.append(
        f"累计视频耗时 {perf['seconds'] / 3600:.2f}h GPU峰值 {perf['peak_allocated_GiB']:.2f}GiB "
        f"单视频CPU归档 {perf['peak_archive_GiB']:.2f}GiB"
    )
    groups = {
        "all": rows,
        "90-600s": [r for r in rows if r["gap"] <= 600],
        ">600s": [r for r in rows if r["gap"] > 600],
    }
    results = {
        name: summary(part, cfg["seed"]) for name, part in groups.items() if part
    }
    overall = results["all"]
    lines.append(
        "方法 答对 准确率% P50/P95ms 覆盖% 新命中% 移出% 平均换入token H2D_MiB"
    )
    for name, m in overall["methods"].items():
        line = (
            f"{name} {m['correct']} {m['accuracy_pct']:.2f} "
            f"{m['query_ms_p50']:.1f}/{m['query_ms_p95']:.1f}"
        )
        if name in STREAM:
            line += (
                f" {m['coverage_pct']:.2f} {m['new_hit_pct']:.2f} {m['lost_pct']:.2f}"
                f" {m['restored_mean']:.1f} {m['h2d_MiB_mean']:.2f}"
            )
        lines.append(line)
    lines.append(
        f"双向实际换入块数 → 题量 {overall['k_counts']}，0 块沿用 DeltaS 首次答案"
    )
    lines.append(
        f"相同换入下，换出对象发生变化的题数  固定3块 {overall['changed_victims_k3']}，"
        f"按实际块数 {overall['changed_victims_selected']}"
    )
    lines.append("差值为后者减前者 pp [视频聚类 95% CI]")
    for name, s in results.items():
        lines.append(f"{name} n={s['n']} 视频={s['videos']}")
        for key, test in list(s["paired"].items())[: None if name == "all" else 3]:
            lines.append(paired_line(key, test))
    lines.append(
        "event=原版，forced=按问题换出且强制换入3块，matched=沿用原版换出但换入量与双向相同，bidir=双向可拒绝，oracle=提供标注时间。"
    )
    lines.append(
        "reset 使用独立重算。查询计时不含共享视频接入。参考区间重叠不能保证看到了答案。"
    )
    text = "\n".join(lines) + "\n"
    payload = {
        "fingerprint": cfg["fingerprint"],
        "complete": complete,
        "performance": perf,
        "groups": results,
    }
    # Avoid overwriting the final report with an older snapshot from another reader.
    stem = "report" if complete else "partial"
    atomic(
        out / (stem + ".json"),
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
    )
    atomic(out / (stem + ".txt"), text)
    print(text)
    return payload
