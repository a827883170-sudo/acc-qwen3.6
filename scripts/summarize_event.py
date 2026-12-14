"""Print a compact, pasteable summary of a completed event-qa run (standard library only)."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percentiles(values):
    ordered = sorted(values)
    return f"{statistics.median(ordered):.2f}/{ordered[math.ceil(.95 * len(ordered)) - 1]:.2f}"


def outcomes(rows):
    counts = Counter()
    for row in rows:
        modes = row["modes"]
        base = modes["deltas"]["prediction"]
        event = modes["event"]["prediction"]
        counts["changed"] += base != event
        counts["deltas"] += base == row["answer"]
        counts["event"] += event == row["answer"]
        counts["wins"] += event == row["answer"] and base != event
        counts["losses"] += base == row["answer"] and base != event
    return counts


def score_line(name, rows, summary=None):
    if not rows:
        return f"{name} n=0"
    n = len(rows)
    c = outcomes(rows)
    delta = 100 * (c["event"] - c["deltas"]) / n
    line = (f"{name} n={n} D={c['deltas']}({100*c['deltas']/n:.2f}%) "
            f"E={c['event']}({100*c['event']/n:.2f}%) Δ={delta:+.2f}pp "
            f"改选={c['changed']} E独赢/独输={c['wins']}/{c['losses']}")
    if summary is not None:
        paired = summary["paired"]
        if (paired["questions"] != n or paired["changed_choices"] != c["changed"]
                or paired["only_candidate_correct"] != c["wins"]
                or paired["only_baseline_correct"] != c["losses"]
                or any(round(summary["methods"][m]["accuracy"] * n) != c[m]
                       for m in ("deltas", "event"))):
            raise ValueError(f"{name} 的 report 与逐题记录不一致")
        ci = paired["paired_video_bootstrap_95pct"]
        if ci:
            line += f" CI95=[{ci[0]:+.2f},{ci[1]:+.2f}]pp"
    return line


def latency(name, rows):
    base = [r["modes"]["deltas"]["query_ms"] for r in rows]
    event = [r["modes"]["event"]["query_ms"] for r in rows]
    extra = [e - d for e, d in zip(event, base)]
    return (f"{name} 查询ms P50/P95 D={percentiles(base)} E={percentiles(event)} "
            f"逐题增量={percentiles(extra)}")


def summarize(root):
    report = read(root / "report.json")
    paths = sorted(root.glob("[0-9][0-9][0-9][0-9].json"))
    rows, excluded, archives = [], [], []
    for index, path in enumerate(paths):
        if path.stem != f"{index:04d}":
            raise ValueError(f"缺少检查点 {index:04d}.json")
        session = read(path)
        rows.extend(session["records"])
        excluded.extend(session["excluded"])
        archives.append(session["archive_kv_bytes"] / 2**30)
    ids = [r["question_id"] for r in rows + excluded]
    if (not paths or len(ids) != len(set(ids)) or len(ids) != report["expected_questions"]
            or len(rows) != report["scored_questions"] or excluded != report["excluded"]):
        raise ValueError("检查点缺失、题号重复或覆盖率与 report 不一致")

    lines = [f"视频={len(paths)} batch={report['batch']} 计分={len(rows)}/{len(ids)} 排除={len(excluded)}"]
    manifest = root / "manifest.json"
    if manifest.exists():
        settings = read(manifest)["config"]["settings"]
        lines.append(" ".join(f"{k}={settings[k]}" for k in
                              ("budget", "sink", "recent", "buckets", "topk", "event_blocks", "event_cos")))
    if excluded:
        lines.append("排除题号(最多5条) " + " ".join(r["question_id"] for r in excluded[:5]))
    run = report.get("last_measured_run")
    if run:
        sizes = Counter(run["completed_cohort_sizes"])
        lines.append(f"最近计时 视频={run['videos']} 耗时={run['wall_s']:.1f}s "
                     f"FPS={run['sampled_frames_per_s']:.2f} "
                     f"显存allocated/reserved={run['peak_allocated_GiB']:.2f}/{run['peak_reserved_GiB']:.2f}GiB "
                     f"批量及次数={dict(sorted(sizes.items()))}")
    lines.append(f"单视频CPU归档峰值={max(archives):.3f}GiB")
    before = [r for r in rows if not r["expired"]]
    after = [r for r in rows if r["expired"]]
    swapped = [r for r in rows if r["retrieval"]["restored_tokens"]]
    lines.append("D=DeltaS E=DeltaS+Event Δ=E−D 视频聚类置信区间")
    for key, group in (("all", rows), ("before_eviction", before),
                       ("after_eviction", after), ("swap_used", swapped)):
        summary = report[key] if group and key != "before_eviction" else None
        lines.append(score_line(key, group, summary))
        if group and key in ("all", "swap_used"):
            lines.append(latency(key, group))
    if swapped:
        audits = [r["retrieval"] for r in swapped]
        lines.append("实际换入 P50/P95 " + " ".join([
            "事件数=" + percentiles([len(a["events"]) for a in audits]),
            "token=" + percentiles([a["restored_tokens"] for a in audits]),
            "H2D_MiB=" + percentiles([a["h2d_bytes"] / 2**20 for a in audits]),
        ]))
        tasks = defaultdict(list)
        for row in swapped:
            tasks[row["task"]].append(row)
        lines.append("实际换入按题型分组（按题量取前12类）")
        for task, group in sorted(tasks.items(), key=lambda item: (-len(item[1]), item[0]))[:12]:
            lines.append(score_line(task, group))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("results/event-8k-b2-full"))
    args = parser.parse_args()
    try:
        print(summarize(args.root))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
