"""Paired accuracy and costs for fixed Top24 and nested W90 pruning."""

import json
import math
from statistics import mean

from lvbench_answer_report import contrast
from lvbench_p0_report import latency
from ovos_study_report import atomic

STUDY = "lvbench-p0-prune-v1"
LEVELS = ("light", "swap", "tight")
ARMS = (
    "resident",
    "full",
    *(f"{p}_{b}" for b in LEVELS for p in ("random", "deltas", "query")),
    "reverse_swap",
    "minimum",
)


def budgets(sink, t, restored, minimum):
    resident = sink + 90 * t
    return {
        "resident": resident,
        "full": resident + restored,
        "light": resident + restored - restored // 2,
        "swap": resident,
        "tight": sink + 64 * t,
        "minimum": minimum,
    }


def validate(data, cfg, group):
    rows = data["records"]
    if (
        data["fingerprint"] != cfg["fingerprint"]
        or [r["question_id"] for r in rows] != group["ids"]
        or data["kv_row_bytes"] <= 0
    ):
        raise ValueError(f"Stale or partial checkpoint for {group['video']}")
    t = cfg["tokens"]
    for r in rows:
        qid = r["question_id"]
        ref = group["reference"][qid]
        modes = r["modes"]
        if (
            set(modes) != set(ARMS)
            or r["video"] != group["video"]
            or r["at"] != group["at"]
            or any(r[k] != ref[k] for k in ("answer", "evidence", "blocks"))
        ):
            raise ValueError(f"Invalid C6 record {qid}")
        base, full = modes["resident"], modes["full"]
        end = r["at"]
        minimum = cfg["sink"] + t * len(
            set(range(end - 5, end))
            | {2 * b + i for b in ref["blocks"] for i in (0, 1)}
        )
        sizes = budgets(cfg["sink"], t, full["restored"], minimum)
        width = (r["evidence"][1] - r["evidence"][0]) * t
        for name, m in modes.items():
            logits = m["logits"]
            expected = sizes[name.split("_")[-1]]
            if not (
                len(logits) == 4
                and all(map(math.isfinite, logits))
                and m["prediction"] == "ABCD"[logits.index(max(logits))]
                and 0 <= m["prepare_ms"] <= m["answer_ms"] < math.inf
                and m["past_tokens"] == expected
                and m["restored"]
                == (0 if name == "resident" else full["restored"])
                <= 48 * t
                and m["bytes"] == m["restored"] * data["kv_row_bytes"]
                and m["removed"] == sizes["resident"] + m["restored"] - expected
                and m["evidence_tokens"] == width
                and m["before"] == base["after"]
                and m["after"] == m["before"] + m["added"] - m["lost"] <= width
                and 0
                <= m["added"]
                == (0 if name == "resident" else full["added"])
                <= m["restored"]
                and 0 <= m["lost"] <= min(m["removed"], m["before"])
            ):
                raise ValueError(f"Bad C6 prediction or KV counts for {qid}/{name}")


def report(out):
    cfg = json.loads((out / "manifest.json").read_text())
    if cfg["study"] != STUDY:
        raise ValueError("Expected a P0 prune directory")
    videos, rows = [], []
    drift = {"resident": 0, "full": 0, "counts": 0}
    for group in cfg["groups"]:
        path = out / "videos" / (group["video"] + ".json")
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        validate(data, cfg, group)
        videos.append(data)
        for r in data["records"]:
            rows.append(r)
            ref = group["reference"][r["question_id"]]
            for k in ("resident", "full"):
                drift[k] += r["modes"][k]["prediction"] != ref[k]
            drift["counts"] += any(
                r["modes"]["full"][k] != ref[k] for k in ("restored", "before", "added")
            )
    n = len(rows)
    complete = len(videos) == len(cfg["groups"])
    total = sum(len(g["ids"]) for g in cfg["groups"])
    lines = [
        f"LVBench P0 C6 {'完成' if complete else '进行中'} {len(videos)}/{len(cfg['groups'])}视频 {n}/{total}题 固定Multi Top24 seed={cfg['seed']}"
    ]
    if not rows:
        print(lines[0])
        return
    layout = {v["kv_row_bytes"] for v in videos}
    if len(layout) != 1 or len({r["question_id"] for r in rows}) != n:
        raise ValueError("Inconsistent KV layout or duplicate question")
    unit = layout.pop() / 2**20
    perf = {
        "hours": sum(v["seconds"] for v in videos) / 3600,
        "peak_GiB": max(v["peak_bytes"] for v in videos) / 2**30,
        "retained_MiB": max(v["archive_bytes"] for v in videos) / 2**20,
    }
    lines.extend(
        [
            f"累计 {perf['hours']:.2f}h GPU峰值 {perf['peak_GiB']:.2f}GiB 预选CPU归档峰值 {perf['retained_MiB']:.1f}MiB",
            f"相对原P0 改选 resident={drift['resident']} multi24={drift['full']} 补回或证据计数差异={drift['counts']}",
            "分支 正确 准确率% 平均移出/补回行 回答KV/H2D均值MiB 覆盖/损失% 组装+回答P50/P95ms",
        ]
    )
    methods, pairs = {}, {}
    for k in ARMS:
        ms = [r["modes"][k] for r in rows]
        correct = sum(r["answer"] == r["modes"][k]["prediction"] for r in rows)
        methods[k] = a = {
            "correct": correct,
            "accuracy_pct": 100 * correct / n,
            "removed": mean(m["removed"] for m in ms),
            "restored": mean(m["restored"] for m in ms),
            "kv_MiB": mean(m["past_tokens"] for m in ms) * unit,
            "h2d_MiB": mean(m["bytes"] for m in ms) / 2**20,
            "coverage_pct": 100 * mean(m["after"] / m["evidence_tokens"] for m in ms),
            "lost_pct": 100 * mean(m["lost"] / m["evidence_tokens"] for m in ms),
            "answer_ms": latency([m["answer_ms"] for m in ms]),
        }
        lines.append(
            f"{k} {correct} {a['accuracy_pct']:.2f} {a['removed']:.1f}/{a['restored']:.1f} "
            f"{a['kv_MiB']:.1f}/{a['h2d_MiB']:.1f} {a['coverage_pct']:.2f}/{a['lost_pct']:.2f} "
            f"{a['answer_ms'][0]:.1f}/{a['answer_ms'][1]:.1f}"
        )
    lines.append("后者减前者 pp [视频聚类95%区间] 赢/输。第一行为主对照，其余探索性。")

    def compare(subset, left, right, tag=""):
        if not subset:
            return
        key = f"{tag}{left}→{right}"
        pairs[key] = c = contrast(subset, [right], [left], cfg["seed"])
        ci = c["ci95"]
        interval = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "单视频"
        lines.append(
            f"{key} n={c['n']} {c['delta_pp']:+.2f} {interval} {c['wins']}/{c['losses']}"
        )

    for b in ("swap", "light", "tight"):
        for left in ("full", f"random_{b}", f"deltas_{b}"):
            compare(rows, left, f"query_{b}")
    for left, right in (
        ("resident", "full"),
        ("resident", "query_swap"),
        ("reverse_swap", "query_swap"),
        ("full", "minimum"),
    ):
        compare(rows, left, right)
    for hit in (True, False):
        subset = [r for r in rows if bool(r["modes"]["full"]["added"]) == hit]
        compare(subset, "full", "query_swap", "标注新增 " if hit else "无标注新增 ")
    lines.extend(
        [
            "full=W90并Top24，light删补回量一半，swap等量删，tight保留64帧等量，minimum只保留前缀、末5帧和Top24。",
            "query优先留高分，reverse优先留低分。覆盖和损失分母为标注区间行数。时间不含视频接入、探测、排序及选行规划。",
        ]
    )
    name = "report" if complete else "partial"
    result = {
        "complete": complete,
        "n": n,
        "videos": len(videos),
        "drift": drift,
        "performance": perf,
        "methods": methods,
        "comparisons": pairs,
    }
    atomic(
        out / (name + ".json"),
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
    )
    atomic(out / (name + ".txt"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return result
