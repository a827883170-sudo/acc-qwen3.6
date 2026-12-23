"""C0/C1/C2 offline audit of a completed LVBench B directory. Requires only NumPy."""

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from lvbench_b_report import correct, load
from lvbench_c_rank import (
    C1,
    C2,
    auc,
    crossfit,
    gate_reason,
    rank_candidates,
    video_folds,
)
from lvbench_data import sha256
from memory_rank import CUTOFFS, SHORTLIST, THRESHOLDS, recall
from ovos_study_report import atomic

FIELDS = ("mean", "original_mean", "multi", "local", "visual", "token", "head", "short")
EXTRA = ("c1_oof", "c2_oof")
METHODS = ("random", "mean", "local", "visual", *C1, *C2)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit_one(r, arrays, i, cold, tokens):
    qid = r["question_id"]
    scores = {k: arrays[f"{i}_{k}"] for k in FIELDS}
    n = len(cold)
    m = min(SHORTLIST, np.count_nonzero(cold))
    for key, val in scores.items():
        expected = m if key in ("short", "token", "head") else n
        require(
            val.shape == (expected,) and np.isfinite(val).all(), f"{qid}: invalid {key}"
        )
    require(scores["short"].dtype.kind in "iu", f"{qid}: non-integer shortlist")
    ranks, confidence, tail = rank_candidates(scores, cold)
    ranks["random"] = np.array(r["ranking"]["random"])
    for name, ids in r["ranking"].items():
        require(
            np.array_equal(ranks[name][:24], ids) and (cold[ids] > 0).all(),
            f"{qid}: cannot reproduce {name} ranks",
        )

    # Keep annotations outside ranking and routing. Only count previously missing rows.
    avail = arrays[f"{i}_available"]
    total = int(arrays[f"{i}_total"].item())
    modes = r["modes"]
    auto = modes["adaptive"]
    require(
        avail.shape == cold.shape
        and avail.dtype.kind in "iu"
        and (avail >= 0).all()
        and (avail <= cold).all()
        and total == auto["evidence_tokens"]
        and int(avail.sum()) == total - auto["before"],
        f"{qid}: inconsistent missing rows",
    )
    start, end = r["evidence"]
    overlap = (
        np.maximum(
            0,
            np.minimum(2 * np.arange(n) + 2, end) - np.maximum(2 * np.arange(n), start),
        )
        * tokens
    )
    require(
        (avail <= overlap).all()
        and bool(avail[scores["short"]].any()) == r["shortlisted"],
        f"{qid}: interval or shortlist mismatch",
    )
    require(tail == auto["tail"], f"{qid}: shift statistic mismatch")
    for name, ids in r["ranking"].items():
        require(
            recall(ids, avail, total) == r["recall"][name],
            f"{qid}: {name} recall mismatch",
        )
    actual = len(auto["blocks"])
    top = ranks["fusion"][:3]
    found = np.flatnonzero(avail[top])
    first = int(found[0] + 1) if found.size else 0
    cap, reason = gate_reason(tail, actual, first)
    require(
        int(avail[top[:actual]].sum()) == auto["added"]
        and int(cold[top[:actual]].sum()) == auto["restored"]
        and (reason == "adopted") == bool(auto["added"])
        and (cap or auto["gain"] == 0)
        and (auto["gain"] > 0) == bool(actual),
        f"{qid}: adaptive trace mismatch",
    )
    for method in ("mean", "random", "fusion"):
        v = modes[method + "90"]
        ids = ranks[method][:3]
        require(
            int(avail[ids].sum()) == v["added"]
            and int(cold[ids].sum()) == v["restored"],
            f"{qid}: {method} transfer mismatch",
        )

    detail = {
        "question_id": qid,
        "video": r["video"],
        "gap": r["gap"],
        "task": r.get("task", ""),
        "recoverable": int(avail.any()),
        "shortlisted": int(r["shortlisted"]),
        "first_hit": first,
        "tail": tail,
        "cap": cap,
        "k": actual,
        "last_gain": auto["gain"],
        "reason": reason,
        "added_at_cap": int(avail[top[:cap]].sum()),
        "adaptive_added": auto["added"],
        "fusion_added": modes["fusion90"]["added"],
        "blocks": " ".join(map(str, top)),
        "evidence_rows": " ".join(map(str, avail[top])),
        **{
            name: int(correct(r, name))
            for name in ("resident90", "fusion90", "fusion11", "adaptive", "oracle90")
        },
        **{k: float(v) for k, v in confidence.items()},
    }
    result = {}
    for name, ids in ranks.items():
        positions = np.flatnonzero(avail[ids[:96]])
        result[name] = {
            "rank": int(positions[0] + 1) if positions.size else 0,
            "coverage": float(avail[ids[:3]].sum() / total),
            "top": ids[:24].tolist(),
        }
    return detail, result


def read(root):
    cfg, videos = load(root)
    require(
        len(videos) == len(cfg["groups"]),
        "Incomplete B run. Finish B before running C.",
    )
    require(
        cfg["shortlist"] == SHORTLIST and tuple(cfg["thresholds"]) == THRESHOLDS,
        "B thresholds or shortlist changed",
    )
    fp = {k: v for k, v in cfg.items() if k != "fingerprint"}
    require(
        hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()
        == cfg["fingerprint"],
        "B manifest fingerprint mismatch",
    )
    for name in ("memory_rank.py", "memory_route.py", "lvbench_b_eval.py"):
        require(
            cfg["code"][name] == sha256(HERE / name),
            f"Different B implementation: {name}",
        )
    rows, results = [], []
    for j, data in enumerate(videos, 1):
        name = data["records"][0]["video"]
        path = root / "scores" / (name + ".npz")
        require(sha256(path) == data["scores_sha256"], f"Damaged score file: {path}")
        with np.load(path, allow_pickle=False) as arrays:
            cold = arrays["cold"]
            require(
                cold.shape == (data["records"][0]["at"] // 2,)
                and cold.dtype.kind in "iu"
                and (cold >= 0).all()
                and (cold <= 2 * cfg["tokens"]).all()
                and np.count_nonzero(cold) == data["candidates"] >= 24,
                f"Invalid cold KV counts: {name}",
            )
            for i, r in enumerate(data["records"]):
                row, ranks = audit_one(r, arrays, i, cold, cfg["tokens"])
                rows.append(row)
                results.append(ranks)
        if j % 20 == 0 or j == len(videos):
            print(
                f"B 校验与重排 {j}/{len(videos)} 视频，{len(rows)} 题", file=sys.stderr
            )
    require(
        len({r["question_id"] for r in rows}) == len(rows)
        and len({r["video"] for r in rows}) == len(videos),
        "Duplicate B records",
    )
    return cfg, rows, results


def paired(videos, left, right, seed):
    """Fixed paired outcomes, resampled by whole videos."""
    _, group = np.unique(videos, return_inverse=True)
    d = right.astype(int) - left.astype(int)
    w, n = np.bincount(group, weights=d), np.bincount(group)
    lo = hi = None
    if len(n) > 1:
        draws = np.random.default_rng(seed).integers(len(n), size=(4000, len(n)))
        lo, hi = np.quantile(
            100 * w[draws].sum(1) / n[draws].sum(1), [0.025, 0.975]
        ).tolist()
    return {
        "n": len(d),
        "delta_pp": float(100 * d.mean()),
        "ci95": [lo, hi],
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
    }


def comparison(stat):
    lo, hi = stat["ci95"]
    ci = f"[{lo:+.2f},{hi:+.2f}]" if lo is not None else "—"
    return f"Δ{stat['delta_pp']:+.2f}pp {ci} 赢/输={stat['wins']}/{stat['losses']}"


def count(y):
    return int(np.count_nonzero(y))


def bucket(y, mask):
    return {
        "n": count(mask),
        "hits": count(mask & y),
        "rate_pct": float(y[mask].mean() * 100) if mask.any() else None,
    }


def diagnostic(rows, log):
    counts = Counter(r["reason"] for r in rows)
    stages = [
        sum(bool(r[key]) for r in rows)
        for key in (
            "recoverable",
            "shortlisted",
            "first_hit",
            "added_at_cap",
            "adaptive_added",
        )
    ]
    require(stages == sorted(stages, reverse=True), "Non-nested evidence counts")
    log.append(
        "C0 可补回→粗筛→融合前三→移位门控后→收益检查后  " + "→".join(map(str, stages))
    )
    log.append(
        "命中题归因  "
        + "  ".join(
            f"{title}={counts[key]}"
            for title, key in (
                ("置信拒绝", "tail_reject"),
                ("置信截短", "tail_truncate"),
                ("收益拒绝", "gain_reject"),
                ("收益截短", "gain_truncate"),
                ("补回", "adopted"),
            )
        )
    )
    by_k = [
        [sum(r["cap"] == i and r["k"] == j for r in rows) for j in range(4)]
        for i in range(4)
    ]
    log.append(f"全部题 K上限→最终K 矩阵(行列均0至3) {by_k}")
    by_rank = []
    for i in (1, 2, 3):
        subset = [r for r in rows if r["first_hit"] == i]
        by_rank.append(
            [
                len(subset),
                sum(r["cap"] >= i for r in subset),
                sum(r["k"] >= i for r in subset),
            ]
        )
    log.append(f"首个命中排名1/2/3 [原有,置信后,最终] {by_rank}")
    return {
        "stages": stages,
        "reasons": dict(counts),
        "by_k": by_k,
        "by_first_rank": by_rank,
    }


def confidence_stats(y, signals, prob, log):
    log.append("C1 预测 Fusion 新命中@3 的 AUROC（0.5 为随机水平）")
    stats = {}
    for name, s in {**signals, "OOF": prob}.items():
        stats[name] = {
            "auc": auc(s, y),
            "brier": float(np.mean((s - y) ** 2)) if name == "OOF" else None,
        }
    log.append(
        " ".join(
            f"{n}={v['auc']:.3f}" if v["auc"] is not None else n + "=NA"
            for n, v in stats.items()
        )
    )
    calibration = []
    for lower, upper in ((0, 0.025), (0.025, 0.05), (0.05, 0.10), (0.10, 1.01)):
        mask = (prob >= lower) & (prob < upper)
        if mask.any():
            calibration.append(
                {
                    **bucket(y, mask),
                    "from": lower,
                    "to": upper,
                    "pred_pct": float(prob[mask].mean() * 100),
                }
            )
    log.append(
        "折外校准 题数(预测%→实际%) "
        + " ".join(
            f"{b['n']}({b['pred_pct']:.1f}→{b['rate_pct']:.1f})" for b in calibration
        )
    )
    return {"signals": stats, "bins": calibration}


def analyze(cfg, rows, results):
    seed = cfg["seed"]

    def col(k):
        return np.array([r[k] for r in rows])

    videos = col("video")
    folds = video_folds(videos, seed)
    hits = {
        name: np.array([0 < r[name]["rank"] <= 3 for r in results]) for name in METHODS
    }
    signals = {
        k: col(k)
        for k in (
            "1-tail",
            "peak",
            "margin12",
            "top3_z",
            "language",
            "visual",
            "nearby",
            "token_head",
        )
    }
    pred, allow, choices, training = crossfit(
        folds, np.column_stack(list(signals.values())), hits
    )
    for i, (r, res) in enumerate(zip(rows, results, strict=True)):
        r.update(fold=int(folds[i]), p_hit=float(pred[i]))
        for key, selected in choices.items():
            r[key] = selected[i]
            res[key] = res[selected[i]]
        for q, flag in allow.items():
            r["allow" + str(q)] = int(flag[i])
        for name in (*METHODS, *EXTRA):
            r[name + "_first96" if name != "random" else "random_first24"] = res[name][
                "rank"
            ]
    hits.update(
        {name: np.array([0 < r[name]["rank"] <= 3 for r in results]) for name in EXTRA}
    )
    log = [
        f"LVBench C0/1/2  视频={len(set(videos))} 题={len(rows)} {cfg['codec']} seed={seed} 按视频{len(training)}折"
    ]
    c0 = diagnostic(rows, log)
    # Observed fixed-arm outcomes only. These hit-conditioned subsets are
    # diagnostics, not deployable gates and not counterfactual QA estimates.
    missed = hits["fusion"] & (col("adaptive_added") == 0)
    c0["missed_qa"] = {}
    if missed.any():
        for mode in ("fusion90", "fusion11"):
            c0["missed_qa"][mode] = paired(
                videos[missed], col("resident90")[missed], col(mode)[missed], seed
            )
        log.append(
            f"漏掉的命中题 n={count(missed)} 驻留→已测固定分支（事后描述） "
            + "  ".join(f"{m} {comparison(v)}" for m, v in c0["missed_qa"].items())
        )
    c1 = confidence_stats(hits["fusion"], signals, pred, log)
    c1["by_cap"] = [bucket(hits["fusion"], col("cap") == i) for i in range(4)]
    log.append(
        "原门控K上限0/1/2/3 各组Fusion前三命中数/题量 "
        + " ".join(f"{v['hits']}/{v['n']}" for v in c1["by_cap"])
    )
    qa = {}
    log.append("折外门控回放 仅在接收时选择已测 Fusion 三块分支，否则沿用 resident90")
    base = col("resident90")
    for q, flag in allow.items():
        test = bucket(hits["fusion"], flag)
        deltas = {}
        for mode in ("fusion90", "fusion11"):
            y = np.where(flag, col(mode), base)
            deltas[mode] = {
                **paired(videos, base, y, seed),
                "accuracy_pct": float(y.mean() * 100),
            }
        qa[str(q)] = {**test, "qa": deltas}
        log.append(
            f"训练折前{q}%门槛 接收{test['n']}题 命中{test['hits']}  "
            + "  ".join(
                f"{m} {d['accuracy_pct']:.2f}% {comparison(d)}"
                for m, d in deltas.items()
            )
        )
    methods = {}
    rescue = (base == 0) & (col("oracle90") == 1)
    log.append(
        "C1/C2 新命中率% @1/3/6/12/24 | 新增覆盖@3% | 前96命中数 | 驻留错且Oracle90对的"
        + str(count(rescue))
        + "题中@3命中数"
    )
    for name in (*METHODS, *EXTRA):
        rank = np.array([r[name]["rank"] for r in results])
        curve = {str(k): count((rank > 0) & (rank <= k)) for k in CUTOFFS}
        cover = float(100 * np.mean([r[name]["coverage"] for r in results]))
        n96 = count(rank) if name != "random" else None
        methods[name] = {
            "hit_counts": curve,
            "coverage3_pct": cover,
            "hits96": n96,
            "rescue_hits": count(rescue & hits[name]),
        }
        log.append(
            name
            + " "
            + " ".join(f"{100 * h / len(rank):.2f}" for h in curve.values())
            + f" | {cover:.2f} | {n96 if n96 is not None else '—'} | {methods[name]['rescue_hits']}"
        )
    log.append("新命中@3 后者减前者，按视频配对95%区间")
    pairs = {}
    for left, right in (
        ("fusion", "c1_oof"),
        ("fusion", "multi"),
        ("multi_short", "multi"),
        ("multi", "c2_oof"),
        ("fusion", "c2_oof"),
    ):
        key = left + "→" + right
        pairs[key] = paired(videos, hits[left], hits[right], seed)
        log.append(key + " " + comparison(pairs[key]))
    breakdown = {}
    for name in ("multi", "c2_oof"):
        top24 = np.array([0 < r[name]["rank"] <= 24 for r in results])
        breakdown[name] = {
            "top24_not_top3": count(top24 & ~hits[name]),
            "hits3_outside_B_shortlist_questions": count(
                hits[name] & (col("shortlisted") == 0)
            ),
            "rescue_hits24": count(top24 & rescue),
        }
        d = breakdown[name]
        log.append(
            f"{name} 前24命中但前三未命中={d['top24_not_top3']} "
            f"原粗筛漏掉且本方法前三命中={d['hits3_outside_B_shortlist_questions']} "
            f"驻留错且Oracle90对中前24命中={d['rescue_hits24']}"
        )
    for key in choices:
        log.append(f"{key} 各折选择 " + " ".join(entry[key] for entry in training))
    log.append(
        "multi 需额外探测。C2 只估检索，区间固定折外预测，不含重训波动。结果属探索性。"
    )
    summary = {
        "source": cfg["fingerprint"],
        "seed": seed,
        "n": len(rows),
        "videos": len(set(videos)),
        "c0": c0,
        "confidence": c1,
        "replay": qa,
        "retrieval": methods,
        "paired": pairs,
        "breakdown": breakdown,
        "training": training,
        "rescue_n": count(rescue),
    }
    return summary, "\n".join(log) + "\n"


def save(out, rows, results, summary, text):
    out.mkdir(parents=True, exist_ok=True)
    for filename, subset in (
        ("questions.csv", rows),
        ("c0_hits.csv", [r for r in rows if r["first_hit"]]),
    ):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(subset)
        atomic(out / filename, buf.getvalue())
    atomic(
        out / "rankings.jsonl",
        "".join(
            json.dumps(
                {
                    "question_id": r["question_id"],
                    "video": r["video"],
                    "fold": r["fold"],
                    "top24": {name: res[name]["top"] for name in (*METHODS, *EXTRA)},
                },
                ensure_ascii=False,
            )
            + "\n"
            for r, res in zip(rows, results, strict=True)
        ),
    )
    atomic(
        out / "report.json",
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2),
    )
    atomic(out / "report.txt", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", nargs="?", type=Path, default=Path("results/lvbench-b")
    )
    parser.add_argument(
        "--out", type=Path, help="Default: results/lvbench-c for the native B run"
    )
    args = parser.parse_args()
    root = args.source.expanduser().resolve()
    out = (
        (
            args.out
            or root.with_name(
                root.name.replace("lvbench-b", "lvbench-c", 1)
                if root.name.startswith("lvbench-b")
                else root.name + "-c"
            )
        )
        .expanduser()
        .resolve()
    )
    if root == out or root in out.parents or (out / "manifest.json").exists():
        parser.error("Choose a separate output directory outside the B run")
    cfg, rows, results = read(root)
    if (out / "report.json").exists() and json.loads(
        (out / "report.json").read_text()
    ).get("source") != cfg["fingerprint"]:
        parser.error("Different run in --out. Use a new directory")
    summary, text = analyze(cfg, rows, results)
    save(out, rows, results, summary, text)
    print(text, end="")
    print("报告目录", out)


if __name__ == "__main__":
    main()
