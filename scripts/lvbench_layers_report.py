"""Offline paired report, conditioning on the previous Top96 retrieval."""

import json
from statistics import mean, median

from lvbench_answer_report import contrast
from lvbench_p0_report import atomic, latency
from lvbench_p12 import fingerprint
from lvbench_p12_policy import FRAME, SINK, SMALL
from lvbench_p13a_views import TARGET_ROWS

STUDY = "lvbench-suffix-v1"
COUNTS = [8, 6, 4, 3, 2, 1, 0]
LAYERS = list(range(3, 32, 4))
UNIT = 4096


def validate(d, cfg, info):
    if (
        d["fingerprint"] != cfg["fingerprint"]
        or d["layers"] != LAYERS
        or [r["question_id"] for r in d["records"]] != info["ids"]
    ):
        raise ValueError("Invalid suffix checkpoint")
    for r in d["records"]:
        if (
            r["video"] != info["video"]
            or set(r["modes"]) != set(map(str, COUNTS))
            or not 0 <= r["cold"] <= TARGET_ROWS
        ):
            raise ValueError("Invalid paired data")
        for n in COUNTS:
            m = r["modes"][str(n)]
            if (
                m["lengths"] != [SMALL] * (8 - n) + [TARGET_ROWS + SINK] * n
                or m["h2d_bytes"] != r["cold"] * n * UNIT
                or m["prediction"] not in tuple("ABCD")
            ):
                raise ValueError("Invalid mask length or transferred bytes")


def report(root):
    cfg = json.loads((root / "manifest.json").read_text())
    if cfg["study"] != STUDY or cfg["fingerprint"] != fingerprint(cfg):
        raise ValueError("Invalid manifest")
    videos = []
    for g in cfg["groups"]:
        p = root / "videos" / (g["video"] + ".json")
        if p.exists():
            d = json.loads(p.read_text())
            validate(d, cfg, g)
            videos.append(d)
    if not videos:
        print("暂无已完成视频")
        return
    rows = [r for d in videos for r in d["records"]]
    n = len(rows)
    prior_changes = sum(r["previous"] != r["modes"]["8"]["prediction"] for r in rows)
    probe_changes = sum(r["probe"] != r["modes"]["0"]["prediction"] for r in rows)
    out = {
        "videos": len(videos),
        "changed_videos": sum(d["changed"] > 0 for d in videos),
        "questions": n,
        "previous_changes": prior_changes,
        "probe_changes": probe_changes,
        "gpu_GiB": max(d["peak"] for d in videos) / 2**30,
        "selected_GiB": max(d["selected_bytes"] for d in videos) / 2**30,
        "hours": sum(d["seconds"] + d["decode_seconds"] for d in videos) / 3600,
        "methods": {},
        "paired": {},
    }
    lines = [
        f"LVBench 分层恢复 {len(videos)}/103 视频 {n}/846 题  固定 Eself-D Top96 × 44 行",
        f"含解码 {out['hours']:.2f}h 回放GPU峰值 {out['gpu_GiB']:.2f}GiB 预选CPU KV峰值 {out['selected_GiB']:.2f}GiB",
        f"相对上轮驻留变化 {out['changed_videos']} 视频，改选 8层对纯召回 {prior_changes} 题，0层对驻留探测 {probe_changes} 题",
        "恢复末N层 正确 准确率% KV/回传均值MiB 在线归档估算GiB 准备(含回传)/回传/前向P50ms 读出P50/P95ms",
    ]
    for k in COUNTS:
        vals = [r["modes"][str(k)] for r in rows]
        correct = sum(v["prediction"] == r["answer"] for v, r in zip(vals, rows))
        m = {
            "correct": correct,
            "accuracy_pct": 100 * correct / n,
            "layers": LAYERS[8 - k :],
            "kv_MiB": sum(vals[0]["lengths"]) * UNIT / 2**20,
            "h2d_MiB": mean(v["h2d_bytes"] for v in vals) / 2**20,
            "archive_est_GiB": (max(r["at"] for r in rows) * FRAME + SINK - SMALL)
            * UNIT
            * k
            / 2**30,
        }
        for field in ("prepare_ms", "h2d_ms", "forward_ms", "answer_ms"):
            m[field] = latency([v[field] for v in vals])
        out["methods"][str(k)] = m
        lines.append(
            f"{k} {correct} {m['accuracy_pct']:.2f} {m['kv_MiB']:.1f}/{m['h2d_MiB']:.1f} {m['archive_est_GiB']:.2f} "
            f"{m['prepare_ms'][0]:.1f}/{m['h2d_ms'][0]:.1f}/{m['forward_ms'][0]:.1f} {m['answer_ms'][0]:.1f}/{m['answer_ms'][1]:.1f}"
        )
    lines.append("后者减前者 pp [视频配对95%CI] 赢/输 逐题读出差中位数 · 首行为主比较")
    for a, b in [(8, 4), (8, 6), (8, 3), (8, 2), (8, 1), (0, 8), (0, 4)]:
        c = contrast(rows, [str(b)], [str(a)], cfg["seed"])
        c["ms"] = median(
            r["modes"][str(b)]["answer_ms"] - r["modes"][str(a)]["answer_ms"]
            for r in rows
        )
        out["paired"][f"{a}->{b}"] = c
        ci = c["ci95"]
        interval = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "—"
        lines.append(
            f"{a}→{b} {c['delta_pp']:+.2f} {interval} {c['wins']}/{c['losses']} {c['ms']:+.1f}ms"
        )
    lines.append(
        "未恢复层读驻留，恢复层只读目标。读出不含检索和接入。在线归档为仅存对应层的理论值，不含索引。"
    )
    text = "\n".join(lines) + "\n"
    atomic(root / "report.json", json.dumps(out, indent=2, allow_nan=False))
    atomic(root / "report.txt", text)
    print(text, end="")
