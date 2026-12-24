"""P0 large-K paired, video-clustered evaluation and checkpoint audits."""

import json
import math
import random
from statistics import mean, median

import lvbench_prune_report as prune
from lvbench_answer_report import contrast
from lvbench_p0_report import latency
from ovos_study_report import atomic

STUDY = "lvbench-p0-expand-v1"
KS = (24, 36, 48, 64, 96, 128, 192)
MIDDLE_KS = (24, 96)
FAMILIES = ("multi", "random", "volume")
ARMS = (
    "resident",
    *(f"{f}{k}" for k in KS for f in FAMILIES),
    *(f"middle{k}" for k in MIDDLE_KS),
)


def validate(data, cfg, g):
    rows = data["records"]
    t = cfg["tokens"]
    cold = data["cold"]
    pool = [i for i, n in enumerate(cold) if n > 0]
    size = data["kv_row_bytes"]
    if not (
        data["fingerprint"] == cfg["fingerprint"]
        and [r["question_id"] for r in rows] == g["ids"]
        and len(cold) == g["at"] // 2
        and len(pool) >= max(KS)
        and all(0 <= n <= 2 * t for n in cold)
        and sum(cold) == (g["at"] - 90) * t
        and size > 0
        and data["archive_bytes"] == size * sum(cold)
        and 0 <= data["ingest_peak_bytes"] <= data["peak_bytes"]
    ):
        raise ValueError(f"Bad expansion checkpoint {g['video']}")
    for r in rows:
        qid = r["question_id"]
        ref = g["reference"][qid]
        m = r["modes"]
        if not (
            set(m) == set(ARMS)
            and r["video"] == g["video"]
            and r["at"] == g["at"]
            and all(r[key] == ref[key] for key in ("answer", "evidence"))
            and bool(r["c6"]) == cfg["prune"]
            and 0 <= r["probe_ms"] < math.inf
            and 0 <= r["rank_ms"] < math.inf
        ):
            raise ValueError(f"Invalid expansion record {qid}")
        order = pool.copy()
        random.Random(f"{cfg['seed']}:{qid}").shuffle(order)
        width = (r["evidence"][1] - r["evidence"][0]) * t
        for name, v in m.items():
            ids, counts = v["blocks"], v["counts"]
            n = v["restored"]
            logits = v["logits"]
            if not (
                len(ids) == len(set(ids)) == len(counts)
                and all(
                    0 <= b < len(cold) and 0 < c <= cold[b]
                    for b, c in zip(ids, counts, strict=True)
                )
                and sum(counts) == n
                and v["bytes"] == n * size
                and v["removed"] == v["lost"] == 0
                and v["past_tokens"] == cfg["sink"] + 90 * t + n
                and v["before"] == m["resident"]["after"]
                and 0 <= v["added"] <= n
                and v["evidence_tokens"] == width
                and 0 <= v["after"] == v["before"] + v["added"] <= width
                and len(logits) == 4
                and all(map(math.isfinite, logits))
                and v["prediction"] == "ABCD"[logits.index(max(logits))]
                and 0 <= v["peak_bytes"] <= data["peak_bytes"]
                and 0 <= v["h2d_ms"] <= v["prepare_ms"] <= v["answer_ms"] < math.inf
                and math.isclose(
                    v["prepare_ms"] + v["forward_ms"], v["answer_ms"], abs_tol=1e-5
                )
                and (
                    v["attention_ms"] is None
                    if not data["peak_bytes"]
                    else v["attention_ms"] is not None
                    and 0 <= v["attention_ms"] < math.inf
                )
            ):
                raise ValueError(f"Invalid counts, logits or times {qid}/{name}")
            if name.startswith("volume"):
                if (
                    ids != order[: len(ids)]
                    or counts[:-1] != [cold[b] for b in ids[:-1]]
                    or n != m[name.replace("volume", "multi")]["restored"]
                ):
                    raise ValueError(f"Unmatched row budget {qid}/{name}")
            elif counts != [cold[b] for b in ids]:
                raise ValueError(f"Incomplete blocks {qid}/{name}")
        if m["resident"]["blocks"]:
            raise ValueError("Unexpected resident restoration")
        for family, levels in (("random", KS), ("multi", KS), ("middle", MIDDLE_KS)):
            expected = (
                order if family == "random" else m[f"{family}{max(levels)}"]["blocks"]
            )
            prior = 0
            for k in levels:
                v = m[f"{family}{k}"]
                if (
                    len(v["blocks"]) != k
                    or v["blocks"] != expected[:k]
                    or v["added"] < prior
                ):
                    raise ValueError(f"Non-nested ranks {qid}/{family}{k}")
                prior = v["added"]
    if cfg["prune"]:
        prune.validate(
            dict(data, records=[dict(r, modes=r["c6"]) for r in rows]), cfg, g
        )


def stats(rows, key, unit):
    views = [r["modes"][key] for r in rows]
    correct = sum(
        v["prediction"] == r["answer"] for v, r in zip(views, rows, strict=True)
    )
    result = {
        "correct": correct,
        "accuracy": 100 * correct / len(rows),
        "hit": 100 * mean(v["added"] > 0 for v in views),
        "coverage": 100 * mean(v["after"] / v["evidence_tokens"] for v in views),
        "lost": 100 * mean(v["lost"] / v["evidence_tokens"] for v in views),
        "kv_MiB": unit * mean(v["past_tokens"] for v in views),
        "h2d_MiB": mean(v["bytes"] for v in views) / 2**20,
        "peak_GiB": max(v["peak_bytes"] for v in views) / 2**30,
    }
    for field in ("prepare_ms", "answer_ms", "forward_ms", "h2d_ms", "attention_ms"):
        times = [v[field] for v in views]
        result[field] = latency(times) if None not in times else None
    if key.startswith("multi"):
        result["total_ms"] = latency(
            [r["probe_ms"] + r["rank_ms"] + r["modes"][key]["answer_ms"] for r in rows]
        )
    elif key == "resident":
        result["total_ms"] = result["answer_ms"]
    return result


def report(out):
    cfg = json.loads((out / "manifest.json").read_text())
    if cfg["study"] != STUDY or cfg["topks"] != list(KS):
        raise ValueError("Expected P0 expand directory")
    videos, rows = [], []
    drift = {"resident": 0, "multi24": 0, "changed_top24_set": 0}
    for g in cfg["groups"]:
        path = out / "videos" / (g["video"] + ".json")
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        validate(data, cfg, g)
        videos.append(data)
        for r in data["records"]:
            old = g["reference"][r["question_id"]]
            drift["resident"] += old["resident"] != r["modes"]["resident"]["prediction"]
            drift["multi24"] += old["full"] != r["modes"]["multi24"]["prediction"]
            drift["changed_top24_set"] += set(old["blocks"]) != set(
                r["modes"]["multi24"]["blocks"]
            )
            rows.append(r)
    n = len(rows)
    complete = len(videos) == len(cfg["groups"])
    total = sum(len(g["ids"]) for g in cfg["groups"])
    lines = [
        f"LVBench P0 {'完成' if complete else '进行中'} {len(videos)}/{len(cfg['groups'])} 视频 {n}/{total} 题 W90 native seed={cfg['seed']}"
    ]
    if not rows:
        print(lines[0])
        return
    layouts = {(v["kv_row_bytes"], v["middle"]) for v in videos}
    if len(layouts) != 1 or len({r["question_id"] for r in rows}) != n:
        raise ValueError("Duplicate questions or different models")
    size, mid = layouts.pop()
    unit = size / 2**20
    perf = {
        "hours": sum(v["seconds"] for v in videos) / 3600,
        "peak_GiB": max(v["peak_bytes"] for v in videos) / 2**30,
        "archive_GiB": max(v["archive_bytes"] for v in videos) / 2**30,
        "probe_ms": latency([r["probe_ms"] for r in rows]),
        "rank_ms": latency([r["rank_ms"] for r in rows]),
    }
    lines.extend(
        [
            f"累计 {perf['hours']:.2f}h GPU峰值 {perf['peak_GiB']:.2f}GiB CPU归档 {perf['archive_GiB']:.2f}GiB 探测/排序P50 {perf['probe_ms'][0]:.1f}/{perf['rank_ms'][0]:.1f}ms",
            f"相对旧P0 改选 resident={drift['resident']} multi24={drift['multi24']} Top24集合变化={drift['changed_top24_set']}",
            "C7 方法 正确 准确率% 新命中% 覆盖% 回答KV/H2D均值MiB GPU峰值GiB H2D/全注意力/前向/组装含前向P50ms 总P50/P95ms",
        ]
    )
    methods = {key: stats(rows, key, unit) for key in ARMS}
    pairs = {}
    for key in (
        "resident",
        *(f"multi{k}" for k in KS),
        *(f"middle{k}" for k in MIDDLE_KS),
    ):
        a = methods[key]
        times = "/".join(
            f"{a[k][0]:.1f}" if a[k] else "—"
            for k in ("h2d_ms", "attention_ms", "forward_ms", "answer_ms")
        )
        total_ms = (
            "/".join(f"{t:.1f}" for t in a["total_ms"]) if "total_ms" in a else "—"
        )
        lines.append(
            f"{key} {a['correct']} {a['accuracy']:.2f} {a['hit']:.2f} {a['coverage']:.2f} {a['kv_MiB']:.1f}/{a['h2d_MiB']:.1f} {a['peak_GiB']:.2f} {times} {total_ms}"
        )
    lines.append("K 同块随机/同行随机准确率% 同块/同行随机新命中%")
    for k in KS:
        a, b = (methods[f"{f}{k}"] for f in ("random", "volume"))
        lines.append(
            f"{k} {a['accuracy']:.2f}/{b['accuracy']:.2f} {a['hit']:.2f}/{b['hit']:.2f}"
        )
    lines.append(
        "准确率后者减前者 pp [按视频配对95%区间] 赢/输。C7主对照 24→96，其余探索性"
    )

    def compare(source, left, right):
        name = f"{left}→{right}"
        pairs[name] = c = contrast(source, [right], [left], cfg["seed"])
        lohi = c["ci95"]
        ci = f"[{lohi[0]:+.2f},{lohi[1]:+.2f}]" if lohi else "单视频"
        lines.append(f"{name} {c['delta_pp']:+.2f} {ci} {c['wins']}/{c['losses']}")

    compare(rows, "multi24", "multi96")
    compare(rows, "resident", "multi24")
    for i, k in enumerate(KS):
        key = f"multi{k}"
        if i:
            compare(rows, f"multi{KS[i - 1]}", key)
        if i > 1 and k != 96:
            compare(rows, "multi24", key)
        for family in ("random", "volume"):
            compare(rows, f"{family}{k}", key)
    best = max(methods[f"multi{k}"]["correct"] for k in KS)
    winners = [k for k in KS if methods[f"multi{k}"]["correct"] == best]
    lines.append(
        f"Multi 样本最高 K={winners} {best}/{n}。相邻K边际收益 Δpp / 新增命中题 / 逐题Δms中位数 / 平均ΔMiB"
    )
    increments = {}
    for i, k in enumerate(KS[1:], start=1):
        prev = KS[i - 1]
        a, b = f"multi{prev}", f"multi{k}"
        gain = pairs[f"{a}→{b}"]["delta_pp"]
        hits = sum(
            r["modes"][a]["added"] == 0 and r["modes"][b]["added"] > 0 for r in rows
        )
        delay = median(
            r["modes"][b]["answer_ms"] - r["modes"][a]["answer_ms"] for r in rows
        )
        transfer = methods[b]["h2d_MiB"] - methods[a]["h2d_MiB"]
        increments[f"{prev}→{k}"] = {
            "delta_pp": gain,
            "first_hits": hits,
            "delta_ms": delay,
            "delta_MiB": transfer,
            "pp_per_100ms": 100 * gain / delay if delay > 0 else None,
            "pp_per_100MiB": 100 * gain / transfer,
        }
        lines.append(
            f"{prev}→{k} {gain:+.2f} / {hits} / {delay:+.1f} / {transfer:+.1f}"
        )
    lines.append(f"C8 middle=L{mid} 单层选块，仅报告组装与回答时间")
    for k in MIDDLE_KS:
        compare(rows, f"multi{k}", f"middle{k}")
    if cfg["prune"]:
        c6 = [dict(r, modes=r["c6"]) for r in rows]
        lines.append(
            "C6 原P0固定Top24 方法 准确率% 覆盖/损失% KV均值MiB 组装含前向P50ms"
        )
        for key in prune.ARMS:
            a = stats(c6, key, unit)
            methods["c6_" + key] = a
            lines.append(
                f"{key} {a['accuracy']:.2f} {a['coverage']:.2f}/{a['lost']:.2f} {a['kv_MiB']:.1f} {a['answer_ms'][0]:.1f}"
            )
        for b in ("swap", "light", "tight"):
            for left in ("full", f"random_{b}", f"deltas_{b}"):
                compare(c6, left, f"query_{b}")
        compare(c6, "reverse_swap", "query_swap")
        compare(c6, "resident", "query_swap")
        compare(c6, "full", "minimum")
    lines.extend(
        [
            "C7用当前探测排名，前K逐档嵌套。新命中指至少补回一行标注KV。区间未校正多重比较。",
            "总时延按题累加探测、排序和组装回答，不含视频接入。全注意力模块时间包含在前向中。",
        ]
    )
    result = {
        "complete": complete,
        "n": n,
        "videos": len(videos),
        "middle": mid,
        "performance": perf,
        "drift": drift,
        "methods": methods,
        "comparisons": pairs,
        "best_observed_k": winners,
        "increments": increments,
    }
    name = "report" if complete else "partial"
    atomic(
        out / (name + ".json"),
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
    )
    atomic(out / (name + ".txt"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return result
