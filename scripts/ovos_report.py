"""Small paired report, usable on partial runs without loading torch or videos."""

import json
import math
from statistics import mean

from repro.quality import compare

MODES = (
    "text",
    "short",
    "long",
    "sampled",
    "interval",
    "recent",
    "random",
    "event",
    "oracle",
    "event_reset",
    "oracle_reset",
)


def check_result(data, ids):
    rows = data["records"]
    if sorted(r["question_id"] for r in rows) != sorted(ids):
        raise ValueError("Question IDs do not match the run manifest")
    for r in rows:
        if set(r["modes"]) != set(MODES):
            raise ValueError(f"Incomplete modes for {r['question_id']}")
        for mode in r["modes"].values():
            if len(mode["logits"]) != r["options"] or mode["prediction"] not in list(
                "ABCD"[: r["options"]]
            ):
                raise ValueError(f"Invalid choices for {r['question_id']}")


def chance(r):
    a = r["retrieval"]
    n, k = a["candidates"], len(a["event"]["blocks"])
    return 1 - math.comb(n - len(a["evidence_blocks"]), k) / math.comb(n, k)


def report(out):
    config = json.loads((out / "manifest.json").read_text())
    videos = []
    for i, ids in enumerate(config["ids"]):
        path = out / f"{i:04d}.json"
        if path.exists():
            data = json.loads(path.read_text())
            check_result(data, ids)
            videos.append(data)
    rows = [r for v in videos for r in v["records"]]
    total = sum(map(len, config["ids"]))
    lines = [
        (
            f"OVO-S-Bench L2 gap>{config['min_gap']}s 视频 {len(videos)}/{len(config['ids'])} "
            f"计分 {len(rows)}/{total} 累计 {sum(v['seconds'] for v in videos) / 3600:.2f}h "
            f"峰值 {max((v['peak_GiB'] for v in videos), default=0):.2f}GiB"
        ),
        f"576x320 1FPS Reset 11/90s Recent 11s TopK={config['topk']} 两帧/块 seed={config['seed']}",
    ]
    if not rows:
        print(lines[0])
        return

    def summary(label, group):
        if not group:
            return

        def acc(name):
            return 100 * mean(
                r["modes"][name]["prediction"] == r["answer"] for r in group
            )

        def hit(name):
            return 100 * mean(r["retrieval"][name]["hit"] for r in group)

        lines.append(
            f"{label} n={len(group)} "
            + " ".join(f"{acc(m):.1f}" for m in MODES)
            + f" | {hit('event'):.1f}/{hit('random'):.1f}/{100 * mean(map(chance, group)):.1f}"
        )

    def pair(title, group, x, y):
        if not group:
            return
        test = compare(group, x, y, config["seed"])
        ci = test["paired_video_bootstrap_95pct"]
        interval = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "[单视频]"
        lines.append(
            f"{title} {x}→{y} n={len(group)} Δ{test['delta_points']:+.2f} {interval} "
            f"赢/输={test['only_candidate_correct']}/{test['only_baseline_correct']} "
            f"改选={test['changed_choices']}"
        )

    far = [r for r in rows if r["gap"] > 90]
    hits = [r for r in rows if r["retrieval"]["event"]["hit"]]
    misses = [r for r in rows if not r["retrieval"]["event"]["hit"]]
    lines.append("准确率% " + " ".join(MODES) + " | 区间命中% event/random/理论随机")
    summary("全体", rows)
    summary("(11,90]s", [r for r in rows if r["gap"] <= 90])
    summary(">90s", far)
    summary(">300s", [r for r in far if r["gap"] > 300])
    for task in sorted({r["task"] for r in rows}):
        summary(task, [r for r in rows if r["task"] == task])
    lines.append(
        f"90s窗口覆盖过标注帧的题 {sum(r['retrieval']['long_overlap'] > 0 for r in rows)}/{len(rows)} "
        f"TopK命中 {len(hits)}/{len(rows)} 区间帧平均覆盖率 "
        + " ".join(
            f"{m}={100 * mean(r['retrieval'][m]['coverage'] for r in rows):.2f}%"
            for m in ("event", "random", "oracle")
        )
    )
    lines.append("Δ 后者减前者，百分点 [按视频配对重采样95%CI]")
    for x, y in (
        ("short", "long"),
        ("short", "interval"),
        ("sampled", "interval"),
        ("short", "recent"),
        ("recent", "event"),
        ("random", "event"),
        ("recent", "oracle"),
        ("event", "oracle"),
        ("oracle", "oracle_reset"),
    ):
        pair("全体", rows, x, y)
    for x, y in (("sampled", "interval"), ("recent", "event"), ("event", "oracle")):
        pair(">90s", far, x, y)
    pair("未命中", misses, "event", "oracle")
    pair("已命中", hits, "recent", "event")
    pair("已命中", hits, "event", "event_reset")
    lines.append(
        "命中只表示采样帧与标注区间重叠。interval / oracle 使用标注，分组为探索性诊断。"
    )
    text = "\n".join(lines) + "\n"
    if len(rows) == total:
        temp = out / "report.txt.tmp"
        temp.write_text(text, encoding="utf-8")
        temp.replace(out / "report.txt")
    print(text, end="")
