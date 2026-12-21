"""Read-only validation and paired video bootstrap for the LVBench answer-window sweep."""

import json
import math
from statistics import median

import numpy as np
from ovos_study_report import atomic, metrics

STUDY = "lvbench-answer-a-v1"
# Number of frame-equivalent KV rows and whether to pin the W90 Oracle blocks.
ARMS = {
    "A0": (90, False),
    "A1": (90, True),
    "A2": (44, True),
    "A3": (22, True),
    "A4": (11, True),
    "A5": (44, False),
    "A6": (22, False),
    "A7": (11, False),
}
BUDGET = {90: 16384, 44: 8192, 22: 4096, 11: 2048}
PAIRS = (
    ("A1", "A4"),
    ("A1", "A3"),
    ("A1", "A2"),
    ("A0", "A7"),
    ("A0", "A6"),
    ("A0", "A5"),
    ("A0", "A1"),
    ("A5", "A2"),
    ("A6", "A3"),
    ("A7", "A4"),
)


def validate(data, cfg, group):
    rows = data["records"]
    if (
        data["fingerprint"] != cfg["fingerprint"]
        or [r["question_id"] for r in rows] != group["ids"]
        or data["sink"] != cfg["sink"]
    ):
        raise ValueError(f"Stale or incomplete checkpoint for {group['video']}")
    for r in rows:
        qid = r["question_id"]
        source = group["reference"][qid]
        modes = r["modes"]
        if (
            r["video"] != group["video"]
            or r["at"] != group["at"]
            or r["window"] != 90
            or r["answer"] != source["answer"]
            or r["evidence"] != source["evidence"]
            or r["gap"] != r["at"] - r["evidence"][1]
            or r["gap"] <= 90
            or set(modes) != set(ARMS)
            or sorted(r["order"]) != sorted(ARMS)
        ):
            raise ValueError(f"Wrong question or arms for {qid}")
        for key, (frames, oracle) in ARMS.items():
            m = modes[key]
            logits = m["logits"]
            timings = [m[t] for t in ("prepare_ms", "forward_ms", "query_ms")]
            if (
                len(logits) != 4
                or not all(map(math.isfinite, logits))
                or m["prediction"] != "ABCD"[logits.index(max(logits))]
                or not all(math.isfinite(t) and t >= 0 for t in timings)
                or not math.isclose(timings[0] + timings[1], timings[2], abs_tol=1e-5)
            ):
                raise ValueError(f"Invalid logits or timing for {key} {qid}")
            if (
                m["past_tokens"] != data["sink"] + frames * cfg["tokens"]
                or m["past_tokens"] > BUDGET[frames]
                or m["blocks"] != (source["blocks"] if oracle else [])
                or m["before"] != modes["A0"]["after"]
                or m["evidence_tokens"]
                != (r["evidence"][1] - r["evidence"][0]) * cfg["tokens"]
                or m["after"] != m["before"] + m["added"] - m["lost"]
                or not 0 <= m["after"] <= m["evidence_tokens"]
                or not 0 <= m["lost"] <= m["before"]
                or not 0 <= m["added"] <= m["restored"] <= 6 * cfg["tokens"]
                or m["bytes"] != m["restored"] * data["kv_row_bytes"]
                or bool(m["bytes"]) != bool(m["restored"])
                or any(
                    m[k] != (modes["A1"][k] if oracle else 0)
                    for k in ("added", "restored", "bytes")
                )
            ):
                raise ValueError(f"Inconsistent KV accounting for {key} {qid}")
        for names in (("A0", "A5", "A6", "A7"), ("A1", "A2", "A3", "A4")):
            counts = [modes[n]["after"] for n in names]
            if counts != sorted(counts, reverse=True):
                raise ValueError(f"Non-nested evidence for {qid}")


def contrast(rows, positive, negative, seed):
    """Per-question sum of paired differences, clustered by whole video."""
    groups = {}
    wins = losses = 0
    for row in rows:

        def score(names, row=row):
            return sum(row["modes"][k]["prediction"] == row["answer"] for k in names)

        delta = score(positive) - score(negative)
        wins += delta > 0
        losses += delta < 0
        pair = groups.setdefault(row["video"], [0, 0])
        pair[0] += delta
        pair[1] += 1
    values = np.asarray(list(groups.values()))
    ci = None
    if len(values) > 1:
        rng = np.random.default_rng(seed)
        sample = values[rng.integers(len(values), size=(4000, len(values)))].sum(axis=1)
        ci = np.quantile(100 * sample[:, 0] / sample[:, 1], [0.025, 0.975]).tolist()
    return {
        "n": len(rows),
        "videos": len(values),
        "delta_pp": 100 * int(values[:, 0].sum()) / len(rows),
        "ci95": ci,
        "wins": wins,
        "losses": losses,
    }


def reference_drift(rows, group):
    counts = {"A0": 0, "A1": 0, "KV": 0}
    for r in rows:
        old = group["reference"][r["question_id"]]
        for k in ("A0", "A1"):
            counts[k] += old[k] != r["modes"][k]["prediction"]
        counts["KV"] += any(
            r["modes"]["A1"][k] != old[k]
            for k in ("restored", "before", "after", "added", "lost")
        )
    return counts


def report(out):
    cfg = json.loads((out / "manifest.json").read_text())
    if cfg["study"] != STUDY:
        raise ValueError("Expected an Experiment A directory")
    videos = []
    drift = {"A0": 0, "A1": 0, "KV": 0}
    for group in cfg["groups"]:
        path = out / "videos" / (group["video"] + ".json")
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        validate(data, cfg, group)
        for k, n in reference_drift(data["records"], group).items():
            drift[k] += n
        videos.append(data)
    rows = [r for v in videos for r in v["records"]]
    if len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated question IDs")
    complete = len(videos) == len(cfg["groups"])
    total = sum(len(g["ids"]) for g in cfg["groups"])
    lines = [
        f"LVBench A {'完成' if complete else '进行中'}  视频 {len(videos)}/{len(cfg['groups'])} 题 {len(rows)}/{total} 常驻W90 保护5帧 3个固定双帧块 seed={cfg['seed']}"
    ]
    if not rows:
        print(lines[0])
        return
    row_bytes = {v["kv_row_bytes"] for v in videos}
    if len(row_bytes) != 1:
        raise ValueError("Different KV tensor layouts")
    perf = {
        "kv_row_bytes": row_bytes.pop(),
        "hours": sum(v["seconds"] for v in videos) / 3600,
        "gpu_GiB": max(v["peak_bytes"] for v in videos) / 2**30,
        "retained_MiB": max(v["archive_bytes"] for v in videos) / 2**20,
    }
    lines.extend(
        [
            f"累计视频耗时 {perf['hours']:.2f}h GPU峰值 {perf['gpu_GiB']:.2f}GiB 单视频预选归档 {perf['retained_MiB']:.1f}MiB",
            f"相对旧W90 改选题数 DeltaS={drift['A0']} Oracle={drift['A1']} Oracle的KV计数不一致={drift['KV']}",
            "组别 预算 分支 正确 准确率% 分支KV_MiB 证据覆盖% 新命中% 移出% H2D_MiB均值 预备P50 前向P50 查询P50/P95(ms)",
        ]
    )
    methods = {}
    for name, (frames, oracle) in ARMS.items():
        m = metrics(rows, name)
        for field in ("prepare_ms", "forward_ms"):
            m[field + "_p50"] = median(r["modes"][name][field] for r in rows)
        m["view_MiB"] = (
            (cfg["sink"] + frames * cfg["tokens"]) * perf["kv_row_bytes"] / 2**20
        )
        methods[name] = m
        lines.append(
            f"{name} {BUDGET[frames] // 1024}K {'Oracle' if oracle else '驻留'} {m['correct']} {m['accuracy_pct']:.2f} {m['view_MiB']:.1f} "
            f"{m['coverage_pct']:.2f} {m['new_hit_pct']:.2f} {m['lost_pct']:.2f} {m['h2d_MiB_mean']:.2f} "
            f"{m['prepare_ms_p50']:.1f} {m['forward_ms_p50']:.1f} {m['query_ms_p50']:.1f}/{m['query_ms_p95']:.1f}"
        )
    results = {}

    def add(label, part, pos, neg):
        if not part:
            lines.append(label + " n=0")
            return
        res = contrast(part, pos, neg, cfg["seed"])
        results[label] = res
        ci = res["ci95"]
        interval = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "—"
        if len(pos) == 1:
            res["median_query_delta_ms"] = median(
                r["modes"][pos[0]]["query_ms"] - r["modes"][neg[0]]["query_ms"]
                for r in part
            )
        info = (
            f" 赢/输={res['wins']}/{res['losses']} 逐题Δms中位数={res['median_query_delta_ms']:+.1f}"
            if len(pos) == 1
            else ""
        )
        lines.append(f"{label} n={len(part)} Δ{res['delta_pp']:+.2f} {interval}{info}")

    lines.append("后者减前者 pp [按视频配对95%CI] 主对照 A1→A4，其余为探索性")
    for a, b in PAIRS:
        add(f"{a}→{b}", rows, [b], [a])
    for resident, oracle in (("A5", "A2"), ("A6", "A3"), ("A7", "A4")):
        add(f"({oracle}−{resident})−(A1−A0)", rows, [oracle, "A0"], [resident, "A1"])
    # Views are nested by construction: equal counts imply identical interval rows.
    fixed = [
        r
        for r in rows
        if r["modes"]["A1"]["added"]
        and r["modes"]["A1"]["after"] == r["modes"]["A4"]["after"]
    ]
    add("有新增且四档标注KV相同 A1→A4", fixed, ["A4"], ["A1"])
    for label, subset in [
        ("90–600s", [r for r in rows if r["gap"] <= 600]),
        (">600s", [r for r in rows if r["gap"] > 600]),
    ]:
        add(label + " A1→A4", subset, ["A4"], ["A1"])
    lines.extend(
        [
            "查询含问题编码、选行、独立缓存、必要回传和一次前向。固定块来自旧W90，不含检索或视频接入。",
            "分支KV仅统计回答前的全注意力KV，主流16K仍驻留。预选归档只统计留存KV张量。标注用于机制对照，不能代表自动检索或在线内存成本。",
        ]
    )
    summary = {
        "fingerprint": cfg["fingerprint"],
        "complete": complete,
        "questions": len(rows),
        "videos": len(videos),
        "performance": perf,
        "reference_drift": drift,
        "methods": methods,
        "paired": results,
    }
    stem = "report" if complete else "partial"
    body = "\n".join(lines) + "\n"
    atomic(
        out / (stem + ".json"),
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2),
    )
    atomic(out / (stem + ".txt"), body)
    print(body, end="")
    return summary
