"""Validate paired checkpoints and summarize complete videos without CUDA."""

import json
import math
from statistics import mean, median

from lvbench_answer_report import contrast
from lvbench_p0_report import atomic, latency
from lvbench_p12 import fingerprint
from lvbench_p12_policy import FRAME, SINK, SMALL, digest, protected
from lvbench_p13a_views import PREFIX, decode_target

STUDY = "lvbench-joint-v1"
NAMES = ("Eself-D", "Dself", "joint")


def validate(d, cfg, g):
    rows = d["records"]
    hot = set(d["hot"])
    clock = SINK + FRAME * g["at"]
    if (
        d["fingerprint"] != cfg["fingerprint"]
        or [x["question_id"] for x in rows] != g["ids"]
        or len(hot) != SMALL
        or sorted(hot) != d["hot"]
        or not protected(clock) <= hot
        or min(hot) < 0
        or max(hot) >= clock
        or d["archive"] != (clock - SMALL) * d["kv_row_bytes"]
    ):
        raise ValueError(f"Bad checkpoint {g['video']}")
    for r in rows:
        target = decode_target(r, clock)
        chosen = decode_target(
            {"target_gaps": r["joint_gaps"], "target_hash": r["joint_hash"]}, clock
        )
        blocks = set(r["blocks"])
        if (
            r["video"] != g["video"]
            or r["at"] != g["at"]
            or r["answer"] not in tuple("ABCD")
            or len(blocks) != 96
            or len(r["blocks"]) != 96
            or max(blocks) >= g["at"] // 2
            or {(x - SINK) // (2 * FRAME) for x in target} != blocks
            or not chosen <= hot | target
            or set(r["modes"]) != set(NAMES)
        ):
            raise ValueError(f"Bad plan {r['question_id']}")
        per_frame = {}
        for x in target:
            frame = (x - SINK) // FRAME
            counts = per_frame.setdefault(frame, [0, 0])
            counts[0] += 1
            counts[1] += x in chosen
        if len(per_frame) != 192 or any(
            n != 44 or k < 20 for n, k in per_frame.values()
        ):
            raise ValueError("Lost Query96 coverage")
        views = {
            "Dself": hot | target,
            "Eself-D": target.union(PREFIX),
            "joint": chosen.union(PREFIX),
        }
        for name, ids in views.items():
            v = r["modes"][name]
            if (
                v["prediction"] not in tuple("ABCD")
                or v["view_hash"] != digest(ids)
                or v["past_tokens"] != len(ids)
                or v["restored"] != len(ids - hot)
                or v["bytes"] != v["restored"] * d["kv_row_bytes"]
                or v["removed"] != len(hot - ids)
                or not math.isclose(
                    v["query_ms"], v["answer_ms"] + r["retrieval_ms"] + v["plan_ms"]
                )
            ):
                raise ValueError(f"Bad view {name} {r['question_id']}")


def report(root):
    cfg = json.loads((root / "manifest.json").read_text())
    if cfg["study"] != STUDY or fingerprint(cfg) != cfg["fingerprint"]:
        raise ValueError("Wrong study or changed manifest")
    videos = []
    for g in cfg["groups"]:
        path = root / "videos" / (g["video"] + ".json")
        if path.exists():
            d = json.loads(path.read_text())
            validate(d, cfg, g)
            videos.append(d)
    if not videos:
        print("暂无已完成视频")
        return
    rows = [r for d in videos for r in d["records"]]
    total = sum(len(g["ids"]) for g in cfg["groups"])
    n = len(rows)
    complete = n == total
    row_bytes = videos[0]["kv_row_bytes"]
    if any(d["kv_row_bytes"] != row_bytes for d in videos):
        raise ValueError("Inconsistent model geometry")
    out = {
        "complete": complete,
        "videos": len(videos),
        "questions": n,
        "methods": {},
        "paired": {},
        "hours": sum(d["seconds"] + d["decode_seconds"] for d in videos) / 3600,
        "gpu_GiB": max(d["peak_bytes"] for d in videos) / 2**30,
        "archive_GiB": max(d["archive"] for d in videos) / 2**30,
    }
    lines = [
        f"LVBench joint {'完成' if complete else '进行中'} {len(videos)}/{len(cfg['groups'])} 视频 {n}/{total} 题 · DeltaS {SMALL} 行 Top96 每帧44行 核心20行",
        f"累计含解码 {out['hours']:.2f}h 回放GPU峰值 {out['gpu_GiB']:.2f}GiB CPU归档 {out['archive_GiB']:.2f}GiB",
        "方法 正确 准确率% 回答行数 KV/H2D均值MiB 规划P50ms 含检索查询P50/P95ms",
    ]
    for name in NAMES:
        views = [r["modes"][name] for r in rows]
        hits = sum(r["answer"] == v["prediction"] for r, v in zip(rows, views))
        size = mean(v["past_tokens"] for v in views)
        mem = size * row_bytes / 2**20
        h2d = mean(v["bytes"] for v in views) / 2**20
        plan = median(v["plan_ms"] for v in views)
        times = latency([v["query_ms"] for v in views])
        out["methods"][name] = {
            "correct": hits,
            "accuracy_pct": 100 * hits / n,
            "rows": size,
            "kv_MiB": mem,
            "h2d_MiB": h2d,
            "plan_p50_ms": plan,
            "query_ms": times,
        }
        lines.append(
            f"{name} {hits} {100 * hits / n:.2f} {size:.1f} {mem:.1f}/{h2d:.1f} {plan:.1f} {times[0]:.1f}/{times[1]:.1f}"
        )
    replaced = [
        r["modes"]["Dself"]["past_tokens"]
        - r["modes"]["joint"]["removed"]
        - cfg["answer_rows"]
        for r in rows
    ]
    out.update(
        changed_views=sum(x > 0 for x in replaced), mean_replacements=mean(replaced)
    )
    lines.append(
        f"相对纯召回，联合引入额外驻留行 {out['changed_views']}/{n} 题，逐题均值 {mean(replaced):.1f} 行，等量移出目标行"
    )
    lines.append("后者减前者 pp [按视频配对95%区间] 赢/输 · 首行为主对照")
    for left in NAMES[:2]:
        c = contrast(rows, ["joint"], [left], cfg["seed"])
        ci = c["ci95"]
        interval = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "—"
        c["paired_ms"] = median(
            r["modes"]["joint"]["query_ms"] - r["modes"][left]["query_ms"] for r in rows
        )
        out["paired"][left] = c
        lines.append(
            f"{left}→joint {c['delta_pp']:+.2f} {interval} {c['wins']}/{c['losses']} 逐题时延差中位数 {c['paired_ms']:+.1f}ms"
        )
    ci = out["paired"]["Eself-D"]["ci95"]
    if complete and ci:
        decision = "提高" if ci[0] > 0 else "降低" if ci[1] < 0 else "未检出明确差异"
        lines.append(f"相对等预算纯召回，联合筛选准确率{decision}。")
    lines.append(
        "各分支计入同一次探测和检索，不含视频接入。Dself 为全拼接，Eself-D 为纯召回。"
    )
    text = "\n".join(lines) + "\n"
    atomic(root / "report.json", json.dumps(out, allow_nan=False, indent=2))
    atomic(root / "report.txt", text)
    print(text, end="")
