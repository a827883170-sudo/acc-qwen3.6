"""Offline summary of fully committed history experiment videos, no model/GPU required."""

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repro.quality import compare


def prediction(r, mode):
    return r["modes"][mode]["prediction"]


def right(r, mode):
    return prediction(r, mode) == r["answer"]


def rate(count, total):
    return f"{100 * count / total:.2f}%" if total else "—"


def accuracy(rows, mode):
    return rate(sum(right(r, mode) for r in rows), len(rows))


def margin(row, mode, answer):
    scores = row["modes"][mode]["logits"]
    j = "ABCD".index(answer)
    return scores[j] - max(x for k, x in enumerate(scores) if k != j)


def direction(rows, base, candidate):
    if not rows:
        return "无样本"
    ci = compare(rows, base, candidate, 7)["paired_video_bootstrap_95pct"]
    if ci is None:
        return "视频数不足"
    if ci[0] > 0:
        return "提高"
    if ci[1] < 0:
        return "降低"
    return "未检出明确差异"


def pair(rows, base, candidate):
    if not rows:
        return "n=0"
    result = compare(rows, base, candidate, 7)
    ci = result["paired_video_bootstrap_95pct"]
    interval = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "—"
    return (
        f"n={len(rows)} {accuracy(rows, base)}→{accuracy(rows, candidate)} "
        f"Δ{result['delta_points']:+.2f} {interval} "
        f"赢/输={result['only_candidate_correct']}/{result['only_baseline_correct']}"
    )


def localization(lines, group, short, title):
    if not group:
        lines.append(f"{title} n=0")
        return
    hits = [r for r in group if r["retrieval"]["hit"]]
    random_hits = sum(r["retrieval"]["random_hit"] for r in group)
    chance = statistics.mean(r["retrieval"]["chance"] for r in group)
    lines.append(
        f"{title} n={len(group)} 命中={len(hits)}({rate(len(hits), len(group))}) "
        f"随机命中={rate(random_hits, len(group))} 理论随机={chance:.2%}"
    )
    lines.append("短窗→强制证据 " + pair(group, short, "oracle"))
    misses = [r for r in group if not r["retrieval"]["hit"]]
    lines.append("未命中时 检索→强制替换末位 " + pair(misses, "event", "oracle"))
    lines.append("命中时 短窗→检索 " + pair(hits, short, "event"))


def summary(config, sessions):
    limits = config["limits"]
    budgets = sorted(map(int, limits))
    short, long = config["short"], max(budgets)
    base = f"recent_{short}"
    rows = [r for s in sessions for r in s["records"]]
    controls = [s["control"] for s in sessions if s["control"]]
    excluded = [e for s in sessions for e in s["excluded"]]
    ids = [r["question_id"] for r in rows + excluded]
    if len(set(ids)) != len(ids) or len(ids) > config["questions"]:
        raise ValueError("Duplicate or unexpected questions")
    if len(sessions) == config["videos"] and len(ids) != config["questions"]:
        raise ValueError("Incomplete question coverage")
    complete = len(sessions) == config["videos"]
    lines = [
        "=== HISTORY " + ("完成" if complete else "部分结果") + " ===",
        (
            f"视频 {len(sessions)}/{config['videos']} 计分 {len(rows)}/{config['questions']} "
            f"排除 {len(excluded)} 累计视频耗时 {sum(s['seconds'] for s in sessions) / 3600:.2f}h "
            f"峰值 {max(s['peak_GiB'] for s in sessions):.2f}GiB"
        ),
    ]
    for size, data in config["vision"].items():
        lines.append(
            f"{size} → {data['processed_wh']} grid={data['grid']} tokens/帧={data['tokens']}"
        )
    lines.append(
        f"短窗={short} 长窗={long} TopK={config['topk']} 每块2帧 1FPS "
        "Δ单位pp [视频聚类95%CI] 赢/输按后者计"
    )
    lines.append("H1 窗口曲线 全体准确率 纯文本=" + accuracy(rows, "text"))
    lines.append("预算 秒 Recent Reset | Reset本窗→长窗（仅本窗外有历史的题）")
    for b in budgets:
        beyond = [r for r in rows if r["at"] > limits[str(b)]]
        comparison = pair(beyond, f"reset_{b}", f"reset_{long}") if b != long else ""
        lines.append(
            f"{b} {limits[str(b)]} {accuracy(rows, f'recent_{b}')} "
            f"{accuracy(rows, f'reset_{b}')} {comparison}".rstrip()
        )
    expired = [r for r in rows if r["at"] > limits[str(short)]]
    lines.append("短窗外有历史 Recent短→长 " + pair(expired, base, f"recent_{long}"))
    lines.append("同短窗 Reset→Recent " + pair(expired, f"reset_{short}", base))
    for clue in ("Prior", "Concurrent"):
        selected = [r for r in expired if r["clue"] == clue]
        lines.append(clue + " Reset短→长 " + pair(selected, f"reset_{short}", f"reset_{long}"))
    lines.append("题型 n | Reset% 按预算升序 | Recent% 按预算升序")
    for task in sorted({r["task"] for r in rows}):
        subset = [r for r in rows if r["task"] == task]
        curves = [
            " ".join(accuracy(subset, f"{m}_{b}").rstrip("%") for b in budgets)
            for m in ("reset", "recent")
        ]
        lines.append(f"{task} {len(subset)} | " + " | ".join(curves))
    swap = [r for r in rows if r["retrieval"]["selected"]]
    counts = Counter(len(r["retrieval"]["selected"]) for r in rows)
    lines.append(f"H2 真实题 换入块数及对应题量={dict(sorted(counts.items()))} 下列仅统计实际换入")
    for a, b in [
        (base, "event"),
        ("random", "event"),
        (base, "restore"),
        (base, "trim"),
        ("trim", "event"),
    ]:
        lines.append(f"{a}→{b} " + pair(swap, a, b))
    recoverable = [r for r in swap if not right(r, base) and right(r, "restore")]
    lines.append(
        f"短窗错+扩容恢复对 n={len(recoverable)} 其中检索救回={accuracy(recoverable, 'event')} "
        f"随机救回={accuracy(recoverable, 'random')}（条件诊断）"
    )
    if swap:
        lines.append("扩容后 等量删随机→删检索块 " + pair(swap, "without_random", "without_event"))
        needed = [
            r for r in recoverable if not right(r, "without_event") and right(r, "without_random")
        ]
        reverse = [
            r for r in recoverable if right(r, "without_event") and not right(r, "without_random")
        ]
        lines.append(
            f"扩容救回中 仅删检索块后答错={len(needed)} 仅删随机块后答错={len(reverse)} "
            f"前者短窗换入准确率={accuracy(needed, 'event')}"
        )
        changed = sum(prediction(r, "trim") != prediction(r, "event") for r in swap)
        effect = [margin(r, "event", r["answer"]) - margin(r, "trim", r["answer"]) for r in swap]
        lines.append(
            f"固定幸存KV，加入所选块 改选={changed}/{len(swap)} "
            f"正确选项margin平均变化={statistics.mean(effect):+.4f}"
        )
    annotated = [r for r in rows if r["evidence_block"] is not None]
    if annotated:
        localization(
            lines,
            [r for r in annotated if "hit" in r["retrieval"]],
            base,
            f"人工标注{len(annotated)}题中证据属于候选集",
        )
    else:
        lines.append("真实题无逐帧证据标签，无法直接判断命中。")
    lines.append("H3 独立色卡受控实验（不计入真实题）")
    localization(lines, controls, base, "色卡")
    if controls:
        lines.append(
            "色卡 "
            + " ".join(
                f"{m}={accuracy(controls, m)}"
                for m in ("visible", "full", base, "event", "random", "oracle")
            )
        )
        visible = [r for r in controls if right(r, "visible") and right(r, "full")]
        lines.append(
            f"单看及完整重算均正确 n={len(visible)} 强制恢复={accuracy(visible, 'oracle')}"
        )
        readable = [r for r in visible if prediction(r, "visible_foil") == r["foil"]]
        for title, group in (
            ("两色均能辨认且全片正确", readable),
            ("强制", controls),
            ("自然命中", [r for r in controls if r["retrieval"]["hit"]]),
        ):
            if not group:
                continue
            changed = sum(prediction(r, "oracle") != prediction(r, "flip") for r in group)
            follows = sum(right(r, "oracle") and prediction(r, "flip") == r["foil"] for r in group)

            def contrast(r, mode):
                logits = r["modes"][mode]["logits"]
                return logits["ABCD".index(r["answer"])] - logits["ABCD".index(r["foil"])]

            effect = [contrast(r, "oracle") - contrast(r, "flip") for r in group]
            lines.append(
                f"{title}仅换证据颜色KV n={len(group)} 改选={changed} "
                f"原答对且跟随新颜色={follows} 原色相对替代色logit平均降幅={statistics.mean(effect):+.4f}"
            )
    lines.append(
        "H1 有窗口外历史时，Reset短→长 " + direction(expired, f"reset_{short}", f"reset_{long}")
    )
    lines.append(
        "H2 短窗→扩容 "
        + direction(swap, base, "restore")
        + "，随机→检索 "
        + direction(swap, "random", "event")
    )
    missed = [r for r in controls if not r["retrieval"]["hit"]]
    lines.append(
        "H3 色卡漏检时强制换入 "
        + direction(missed, "event", "oracle")
        + "。改色仅测KV影响，GDN仍保留原始轨迹。"
    )
    lines.append("=== END ===")
    return "\n".join(lines)


def report(root, require_complete=False):
    config = json.loads((root / "manifest.json").read_text())
    paths = sorted(root.glob("[0-9][0-9][0-9][0-9].json"))
    if not paths or (require_complete and len(paths) != config["videos"]):
        raise ValueError("No checkpoints or incomplete run")
    if any(int(p.stem) >= config["videos"] for p in paths):
        raise ValueError("Unexpected video index")
    sessions = [json.loads(path.read_text()) for path in paths]
    output = summary(config, sessions)
    if require_complete:
        tmp = root / "report.tmp"
        tmp.write_text(output + "\n", encoding="utf-8")
        tmp.replace(root / "report.txt")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("results/history-576"))
    report(parser.parse_args().root)
