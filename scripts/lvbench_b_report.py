"""CPU-only aggregation and score replay. No model or videos are loaded here."""

import json
import math
from collections import Counter
from statistics import mean, median

import numpy as np
from lvbench_answer_report import contrast
from lvbench_data import sha256
from memory_rank import CUTOFFS, METHODS, SHORTLIST, WINDOWS, recall, route
from ovos_study_report import atomic, metrics

STUDY = "lvbench-b-v1"
GRID = ("resident", "random", "mean", "fusion", "oracle")
MODES = [f"{m}{w}" for m in GRID for w in WINDOWS] + ["adaptive", "wide", "matched"]


def validate(data, cfg, info):
    rows = data["records"]
    if (
        data["fingerprint"] != cfg["fingerprint"]
        or [r["question_id"] for r in rows] != info["ids"]
        or cfg["sink"] != data["sink"]
        or len(set(info["ids"])) != len(rows)
    ):
        raise ValueError("Wrong run, order or incomplete checkpoint")
    for r in rows:
        modes = r["modes"]
        if (
            r["at"] != info["at"]
            or r["video"] != info["video"]
            or set(modes) != set(MODES)
            or r["gap"] <= 90
            or r["gap"] != r["at"] - r["evidence"][1]
            or not 0 <= r["evidence"][0] < r["evidence"][1]
            or any(not 0 <= r["other_hits"][n] < len(rows) for n in ("mean", "fusion"))
            or (r["shortlisted"] and not r["recoverable"])
            or (hit(r, "fusion") and not r["shortlisted"])
            or r["answer"] not in list("ABCD")
            or set(r["ranking"]) != set(METHODS)
        ):
            raise ValueError("Missing comparison or question mismatch")
        for name, ids in r["ranking"].items():
            if (
                len(ids) != min(24, data["candidates"])
                or len(set(ids)) != len(ids)
                or not all(0 <= x < r["at"] // 2 for x in ids)
            ):
                raise ValueError("Bad retrieval ranking")
            coverage = [r["recall"][name][str(k)] for k in CUTOFFS if k <= len(ids)]
            if (
                not coverage
                or coverage != sorted(coverage)
                or not 0 <= min(coverage) <= max(coverage) <= 1
            ):
                raise ValueError("Invalid recall")
        a = modes["adaptive"]
        k = len(a["blocks"])
        if (
            k > 3
            or not 0 <= a["rank_ms"] <= a["query_ms"]
            or not math.isfinite(a["gain"])
            or not 0 <= a["tail"] <= 1
            or a["frames"] != WINDOWS[k]
            or a["blocks"] != r["ranking"]["fusion"][:k]
            or (k and a["gain"] <= 0)
        ):
            raise ValueError("Adaptive decision is not a valid prefix")
        for method in GRID:
            top = modes[method + "90"]["blocks"]
            if method == "resident" and top or method != "resident" and len(top) != 3:
                raise ValueError("Wrong number of fixed blocks")
            if method in METHODS and top != r["ranking"][method][:3]:
                raise ValueError("Retrieval mismatch")
            for w in WINDOWS:
                m = modes[method + str(w)]
                if (
                    m["frames"] != w
                    or m["blocks"] != top
                    or m["restored"] != modes[method + "90"]["restored"]
                ):
                    raise ValueError("Changed blocks across answer widths")
        for name, m in modes.items():
            scores = m["logits"]
            if (
                len(scores) != 4
                or not all(map(math.isfinite, scores))
                or m["prediction"] != "ABCD"[scores.index(max(scores))]
                or not math.isfinite(m["query_ms"])
                or not 0 <= m["prepare_ms"] <= m["query_ms"]
                or m["before"] != modes["resident90"]["after"]
                or m["evidence_tokens"]
                != (r["evidence"][1] - r["evidence"][0]) * cfg["tokens"]
                or r["recoverable"] != (m["before"] < m["evidence_tokens"])
                or m["after"] != m["before"] + m["added"] - m["lost"]
                or not 0 <= m["after"] <= m["evidence_tokens"]
                or not 0 <= m["lost"] <= m["before"]
                or not 0
                <= m["added"]
                <= m["restored"]
                <= len(m["blocks"]) * 2 * cfg["tokens"]
                or bool(m["blocks"]) != bool(m["restored"])
                or m["bytes"] != m["restored"] * data["transfer_row_bytes"]
            ):
                raise ValueError(f"Invalid measurement for {name}")
        for key, w in (("wide", 90), ("matched", a["frames"])):
            m = modes[key]
            if m["frames"] != w or any(
                m[f] != a[f] for f in ("blocks", "restored", "bytes", "added")
            ):
                raise ValueError(f"Unmatched {key} control")


def load(out):
    cfg = json.loads((out / "manifest.json").read_text())
    if cfg.get("study") != STUDY:
        raise ValueError("Not an LVBench B run")
    videos = []
    for g in cfg["groups"]:
        path = out / "videos" / (g["video"] + ".json")
        if path.exists():
            data = json.loads(path.read_text())
            validate(data, cfg, g)
            videos.append(data)
    return cfg, videos


def correct(r, m):
    return r["modes"][m]["prediction"] == r["answer"]


def hit(r, name, k=3):
    return r["recall"][name][str(k)] > 0


def retrieval(rows, names):
    result = {}
    for m in names:
        counts = {}
        for k in CUTOFFS:
            part = [r for r in rows if str(k) in r["recall"][m]]
            if part:
                counts[str(k)] = 100 * mean(hit(r, m, k) for r in part)
        result[m] = {
            "hit_pct": counts,
            "coverage3_pct": 100 * mean(r["recall"][m]["3"] for r in rows),
        }
    return result


def paired_text(test):
    ci = test["ci95"]
    band = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "—"
    return f"Δ{test['delta_pp']:+.2f} {band} 赢/输={test['wins']}/{test['losses']}"


def check_retrieval(rows, left, right, seed):
    # Reuse the cluster resampler for two per-question hit indicators.
    subset = [
        {
            "video": r["video"],
            "answer": True,
            "modes": {n: {"prediction": hit(r, n)} for n in (left, right)},
        }
        for r in rows
    ]
    return contrast(subset, [right], [left], seed)


def specificity(videos, name, seed):
    """Question-weighted difference against same-video, other-question Top3."""
    pairs = []
    for d in videos:
        rows = d["records"]
        if len(rows) > 1:
            pairs.append(
                (
                    sum(r["other_hits"][name] for r in rows) / (len(rows) - 1),
                    sum(hit(r, name) for r in rows),
                    len(rows),
                )
            )
    if not pairs:
        return None
    other, own, n = np.sum(pairs, axis=0)
    ci = None
    if len(pairs) > 1:
        rng = np.random.default_rng(seed)
        draws = np.asarray(pairs)[
            rng.integers(len(pairs), size=(4000, len(pairs)))
        ].sum(1)
        diffs = 100 * (draws[:, 1] - draws[:, 0]) / draws[:, 2]
        ci = np.quantile(diffs, (0.025, 0.975)).tolist()
    return {
        "n": int(n),
        "other_pct": float(other * 100 / n),
        "own_pct": float(own * 100 / n),
        "delta_pp": float((own - other) * 100 / n),
        "ci95": ci,
    }


def report(out):
    cfg, videos = load(out)
    rows = [r for d in videos for r in d["records"]]
    if len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate questions")
    complete = len(videos) == len(cfg["groups"])
    lines = [
        f"LVBench B {'完成' if complete else '进行中'} 视频 {len(videos)}/{len(cfg['groups'])} 题 {len(rows)}/{sum(len(g['ids']) for g in cfg['groups'])} W90 {cfg['codec']} seed={cfg['seed']}"
    ]
    if not rows:
        print(lines[0])
        return
    perf = {
        "hours": sum(v["seconds"] for v in videos) / 3600,
        "gpu_GiB": max(v["peak_bytes"] for v in videos) / 2**30,
        "cpu_kv_GiB": max(v["archive_bytes"] for v in videos) / 2**30,
        "index_MiB": max(v["index_bytes"] for v in videos) / 2**20,
    }
    lines.append(
        f"耗时 {perf['hours']:.2f}h GPU峰值 {perf['gpu_GiB']:.2f}GiB CPU归档KV峰值 {perf['cpu_kv_GiB']:.2f}GiB GPU索引峰值 {perf['index_MiB']:.1f}MiB"
    )
    methods = {key: metrics(rows, key) for key in MODES}
    lines.append("B1 准确率%  顺序为驻留、随机、Mean-QK、融合、Oracle")
    for w in WINDOWS:
        lines.append(
            f"W{w} "
            + " ".join(f"{methods[s + str(w)]['accuracy_pct']:.2f}" for s in GRID)
        )
    lines.append("B2 新命中率% @1/3/6/12/24 和平均新增覆盖@3%")
    retr = retrieval(rows, METHODS)
    for name, m in retr.items():
        lines.append(
            name
            + " "
            + " ".join(f"{v:.2f}" for v in m["hit_pct"].values())
            + f" | {m['coverage3_pct']:.2f}"
        )
    funnel = {
        "recoverable": sum(r["recoverable"] for r in rows),
        "shortlisted": sum(r["shortlisted"] for r in rows),
        "top3": sum(hit(r, "fusion") for r in rows),
        "adopted": sum(r["modes"]["adaptive"]["added"] > 0 for r in rows),
    }
    lines.append(
        f"可补回→粗筛前{SHORTLIST}→融合前三→自适应实际补回 题数 "
        + "→".join(str(n) for n in funnel.values())
    )
    specificity_tests = {}
    for name in ("mean", "fusion"):
        control = specificity(videos, name, cfg["seed"])
        if control:
            specificity_tests[name] = control
            ci = control["ci95"]
            band = f" [{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else ""
            lines.append(
                f"{name} 同视频其他题→本题 新命中@3 n={control['n']} "
                f"{control['other_pct']:.2f}%→{control['own_pct']:.2f}% Δ{control['delta_pp']:+.2f}pp{band}"
            )
    hit_ci = check_retrieval(rows, "mean", "fusion", cfg["seed"])
    lines.append("新命中@3 mean→fusion " + paired_text(hit_ci))
    rescue = [
        r for r in rows if not correct(r, "resident90") and correct(r, "oracle90")
    ]
    lines.append(
        f"驻留错且Oracle90对 n={len(rescue)} "
        + " ".join(
            f"{n}新增@3={sum(hit(r, n) for r in rescue)}" for n in ("mean", "fusion")
        )
        + f" adaptive救回={sum(correct(r, 'adaptive') for r in rescue)}"
    )
    for name, m in methods.items():
        m["answer_kv_MiB_mean"] = (
            mean(
                (cfg["sink"] + cfg["tokens"] * r["modes"][name]["frames"])
                * d["kv_row_bytes"]
                for d in videos
                for r in d["records"]
            )
            / 2**20
        )
    lines.append("B3 方法 正确 准确率% 新命中% 回答KV/H2D均值MiB 查询P50/P95ms")
    for name in (
        "resident90",
        "mean90",
        "fusion90",
        "fusion11",
        "wide",
        "matched",
        "adaptive",
    ):
        m = methods[name]
        lines.append(
            f"{name} {m['correct']} {m['accuracy_pct']:.2f} {m['new_hit_pct']:.2f} {m['answer_kv_MiB_mean']:.1f}/{m['h2d_MiB_mean']:.2f} {m['query_ms_p50']:.1f}/{m['query_ms_p95']:.1f}"
        )
    auto = [r["modes"]["adaptive"] for r in rows]
    frequencies = Counter(len(m["blocks"]) for m in auto)
    perf["rank_p50_ms"] = median(a["rank_ms"] for a in auto)
    perf["adaptive_minus_resident_p50_ms"] = median(
        r["modes"]["adaptive"]["query_ms"] - r["modes"]["resident90"]["query_ms"]
        for r in rows
    )
    lines.append(
        f"自适应 K→题量 {dict(sorted(frequencies.items()))} 排序与决策P50 {perf['rank_p50_ms']:.1f}ms "
        f"相对驻留逐题时延增量中位数 {perf['adaptive_minus_resident_p50_ms']:+.1f}ms"
    )
    comparisons = {}

    def compare(label, subset, left, right):
        if not subset:
            return
        test = contrast(subset, [right], [left], cfg["seed"])
        comparisons[label] = test
        lines.append(f"{label} n={len(subset)} " + paired_text(test))

    lines.append("后者减前者 pp [视频聚类95%CI] 首行为主对照")
    for left, right in (
        ("resident90", "adaptive"),
        ("mean90", "adaptive"),
        ("fusion90", "adaptive"),
        ("wide", "matched"),
        ("matched", "adaptive"),
        ("mean90", "mean11"),
        ("random90", "random11"),
        ("fusion90", "fusion11"),
        ("mean90", "fusion90"),
        ("mean11", "fusion11"),
        ("oracle90", "oracle11"),
    ):
        compare(left + "→" + right, rows, left, right)
    for k, w in enumerate(WINDOWS):
        part = [r for r in rows if len(r["modes"]["adaptive"]["blocks"]) == k]
        compare(f"路由K{k}/W{w} 驻留→自适应", part, "resident90", "adaptive")
    compare(
        "间隔>600s 驻留→自适应",
        [r for r in rows if r["gap"] > 600],
        "resident90",
        "adaptive",
    )
    unresolved = sum(
        not a["blocks"] and a["prediction"] != r["modes"]["resident90"]["prediction"]
        for r, a in zip(rows, auto, strict=True)
    )
    lines.append(
        f"拒绝后与驻留改选={unresolved}。自适应含检索，固定块对照不含选块。均不含共享视频接入。"
    )
    lines.append(
        "命中指新补回标注区间KV。multi使用额外驻留探测，仅评估检索。按路由分组为事后描述。"
    )
    summary = {
        "fingerprint": cfg["fingerprint"],
        "complete": complete,
        "questions": len(rows),
        "videos": len(videos),
        "performance": perf,
        "methods": methods,
        "retrieval": retr,
        "retrieval_ci": hit_ci,
        "retrieval_funnel": funnel,
        "specificity": specificity_tests,
        "paired": comparisons,
        "k_counts": frequencies,
        "reject_changed": unresolved,
    }
    text = "\n".join(lines) + "\n"
    stem = "report" if complete else "partial"
    atomic(
        out / (stem + ".json"),
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2),
    )
    atomic(out / (stem + ".txt"), text)
    print(text, end="")
    return summary


def rerank(out, weights):
    """Explore signal weights on the saved shortlist without simulating model answers."""
    cfg, videos = load(out)
    rows = []
    for data in videos:
        path = out / "scores" / (data["records"][0]["video"] + ".npz")
        if sha256(path) != data["scores_sha256"]:
            raise ValueError("Retrieval scores changed after checkpointing")
        with np.load(path, allow_pickle=False) as saved:
            cold = saved["cold"]
            for i, r in enumerate(data["records"]):
                scores = {
                    key: saved[f"{i}_{key}"]
                    for key in ("short", "token", "head", "mean", "local", "visual")
                }
                order, _, _, _ = route(scores, cold, weights)
                curve = recall(order, saved[f"{i}_available"], int(saved[f"{i}_total"]))
                rows.append(
                    {"video": r["video"], "recall": dict(**r["recall"], trial=curve)}
                )
    if not rows:
        raise ValueError("No complete videos")
    print(f"离线探索 n={len(rows)} 权重={weights} 仅在原短名单重排，不预测准确率")
    print(json.dumps(retrieval(rows, ("fusion", "trial")), indent=2))
    print(
        "新命中@3 原融合→试验 "
        + paired_text(check_retrieval(rows, "fusion", "trial", cfg["seed"]))
    )
