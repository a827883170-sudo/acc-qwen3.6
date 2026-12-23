"""CPU-side validation, C3 retrieval metrics and paired additive QA comparisons."""

import json
import math
import random
from statistics import mean, median

import numpy as np
from lvbench_answer_report import contrast
from lvbench_data import sha256
from ovos_study_report import atomic

STUDY = "lvbench-c345-add-v1"
KS = (3, 6, 12, 24)
MODES = (
    "resident",
    "first3",
    *(f"{family}{k}" for k in KS for family in ("multi", "random", "volume")),
    "oracle24",
    "oracle_all",
)


def combinations(layers):
    n = len(layers)
    if not n or layers != sorted(set(layers)):
        raise ValueError("Bad full attention layer list")
    ix = list(range(n))
    a, b, c = 0, n // 2, n - 1
    return {
        **{f"L{layer}": [i] for i, layer in enumerate(layers)},
        "early": ix[: max(1, b)],
        "late": ix[b:],
        "first_mid": sorted({a, b}),
        "first_last": sorted({a, c}),
        "mid_last": sorted({b, c}),
        "all": ix,
        "multi": sorted({a, b, c}),
    }


def oracle(order, available):
    # Disjoint blocks: choosing the three greatest missing-row counts maximizes
    # the annotated coverage gain. Stable rank order fills ties and unused slots.
    return sorted(order, key=lambda i: -int(available[i]))[:3]


def check(ok, what):
    if not ok:
        raise ValueError(f"Invalid P0 checkpoint: {what}")


def validate(data, cfg, g, signals):
    layers = data["layers"]
    combos = combinations(layers)
    t = cfg["tokens"]
    n = g["at"] // 2
    cold = signals["cold"]
    rows = data["records"]
    check(
        data["fingerprint"] == cfg["fingerprint"]
        and [r["question_id"] for r in rows] == g["ids"],
        g["video"],
    )
    check(
        np.array_equal(signals["layers"], layers)
        and cold.shape == (n,)
        and (cold >= 0).all()
        and (cold <= 2 * t).all()
        and cold.sum() == (g["at"] - 90) * t
        and data["archive_bytes"] == cold.sum() * data["transfer_row_bytes"],
        "archive",
    )
    pool = np.flatnonzero(cold > 0).tolist()
    for i, r in enumerate(rows):
        qid = r["question_id"]
        s, e = r["evidence"]
        m = r["modes"]
        rankings = r["ranking"]
        check(
            r["video"] == g["video"]
            and r["at"] == g["at"]
            and r["gap"] == r["at"] - e > 90
            and 0 <= s < e
            and r["answer"] in list("ABCD")
            and set(m) == set(MODES)
            and set(rankings) == set(combos),
            qid,
        )
        raw = signals[f"{i}_cos"]
        missing = signals[f"{i}_missing"]
        width = (e - s) * t
        overlap = (
            np.maximum(
                0, np.minimum(np.arange(n) * 2 + 2, e) - np.maximum(np.arange(n) * 2, s)
            )
            * t
        )
        check(
            raw.shape == (len(layers), n)
            and np.isfinite(raw).all()
            and missing.shape == (n,)
            and (missing >= 0).all()
            and (missing <= cold).all()
            and (missing <= overlap).all(),
            qid,
        )
        for ids in rankings.values():
            check(
                len(set(ids)) == len(ids) == 24
                and min(ids) >= 0
                and max(ids) < n
                and (cold[ids] > 0).all(),
                qid,
            )
        order = rankings["multi"]
        perm = pool.copy()
        random.Random(f"{cfg['seed']}:{qid}").shuffle(perm)
        for name, mode in m.items():
            ids = mode["blocks"]
            counts = mode["counts"]
            size = mode["restored"]
            logits = mode["logits"]
            check(
                len(logits) == 4
                and all(map(math.isfinite, logits))
                and mode["prediction"] == "ABCD"[logits.index(max(logits))]
                and math.isfinite(mode["answer_ms"])
                and 0 <= mode["prepare_ms"] <= mode["answer_ms"]
                and 0 <= r["rank_ms"] < math.inf
                and 0 <= r["probe_ms"] < math.inf,
                qid,
            )
            check(
                len(set(ids)) == len(ids) == len(counts)
                and all(0 <= j < n for j in ids)
                and sum(counts) == size
                and size >= 0
                and mode["bytes"] == size * data["transfer_row_bytes"]
                and mode["past_tokens"] == cfg["sink"] + 90 * t + size
                and mode["lost"] == 0
                and mode["evidence_tokens"] == width
                and mode["before"] == width - missing.sum()
                and mode["after"] == mode["before"] + mode["added"] <= width
                and 0 <= mode["added"] <= size,
                f"{qid} {name}",
            )
            if name.startswith("volume"):
                check(
                    ids == perm[: len(ids)]
                    and counts[:-1] == cold[ids[:-1]].tolist()
                    and counts
                    and 0 < counts[-1] <= cold[ids[-1]]
                    and missing[ids[:-1]].sum() <= mode["added"] <= missing[ids].sum(),
                    qid,
                )
            else:
                check(
                    counts == cold[ids].tolist()
                    and mode["added"] == missing[ids].sum(),
                    qid,
                )
        for k in KS:
            check(
                m[f"multi{k}"]["blocks"] == order[:k]
                and m[f"random{k}"]["blocks"] == perm[:k]
                and m[f"volume{k}"]["restored"] == m[f"multi{k}"]["restored"],
                qid,
            )
        check(
            not m["resident"]["blocks"]
            and m["first3"]["blocks"] == rankings[f"L{layers[0]}"][:3]
            and m["oracle24"]["blocks"] == oracle(order, missing)
            and len(m["oracle_all"]["blocks"]) == 3
            and m["oracle_all"]["added"] == int(missing[oracle(pool, missing)].sum()),
            qid,
        )
        check(
            bool(m["oracle24"]["added"]) == bool(m["multi24"]["added"])
            and m["multi3"]["added"]
            <= m["oracle24"]["added"]
            <= m["oracle_all"]["added"],
            qid,
        )


def load_checkpoint(root, g, cfg):
    name = g["video"]
    data = json.loads((root / "videos" / (name + ".json")).read_text())
    path = root / "scores" / (name + ".npz")
    check(sha256(path) == data["scores_sha256"], str(path))
    with np.load(path, allow_pickle=False) as arrays:
        validate(data, cfg, g, arrays)
        for i, r in enumerate(data["records"]):
            missing = arrays[f"{i}_missing"]
            r["curves"] = {
                key: np.cumsum(missing[ids]) for key, ids in r["ranking"].items()
            }
    return data


def latency(times):
    return [median(times), sorted(times)[math.ceil(0.95 * len(times)) - 1]]


def report(root):
    cfg = json.loads((root / "manifest.json").read_text())
    check(cfg.get("study") == STUDY, "wrong experiment")
    videos = [
        load_checkpoint(root, g, cfg)
        for g in cfg["groups"]
        if (root / "videos" / (g["video"] + ".json")).exists()
    ]
    rows = [r for v in videos for r in v["records"]]
    complete = len(videos) == len(cfg["groups"])
    lines = [
        f"LVBench P0 {'完成' if complete else '进行中'} {len(videos)}/{len(cfg['groups'])}视频 {len(rows)}/{sum(len(g['ids']) for g in cfg['groups'])}题 W90 只增不减 {cfg['codec']} seed={cfg['seed']}"
    ]
    if not rows:
        print(lines[0])
        return
    layers = videos[0]["layers"]
    check(
        all(v["layers"] == layers for v in videos)
        and len({r["question_id"] for r in rows}) == len(rows),
        "mixed checkpoints",
    )
    perf = {
        "hours": sum(v["seconds"] for v in videos) / 3600,
        "gpu_GiB": max(v["peak_bytes"] for v in videos) / 2**30,
        "host_kv_GiB": max(v["archive_bytes"] for v in videos) / 2**30,
        "index_MiB": max(v["index_bytes"] for v in videos) / 2**20,
        "probe_p50_ms": median(r["probe_ms"] for r in rows),
        "rank_p50_ms": median(r["rank_ms"] for r in rows),
        "probe_disagreements": sum(
            r["probe_prediction"] != r["modes"]["resident"]["prediction"] for r in rows
        ),
    }
    lines.append(
        "累计 {hours:.2f}h GPU峰值 {gpu_GiB:.2f}GiB CPU归档 {host_kv_GiB:.2f}GiB GPU索引 {index_MiB:.1f}MiB".format(
            **perf
        )
    )
    lines.append(
        "C3 各层及组合 新命中率% @1/3/6/12/24 | 新增覆盖@3%  L为模型层号(从0起)"
    )
    retrieval = {}
    combos = combinations(layers)
    # Clustered paired Hit@3 comparisons use exactly the same questions as QA.
    indicators = [
        {
            "video": r["video"],
            "answer": True,
            "modes": {
                name: {"prediction": bool(r["curves"][name][2])} for name in combos
            },
        }
        for r in rows
    ]
    for name, ix in combos.items():
        curves = np.stack([r["curves"][name] for r in rows])
        hits = [float((curves[:, k - 1] > 0).mean() * 100) for k in (1, *KS)]
        coverage = float(
            np.mean(
                curves[:, 2] / [r["modes"]["resident"]["evidence_tokens"] for r in rows]
            )
            * 100
        )
        retrieval[name] = {
            "layers": [layers[j] for j in ix],
            "hits_pct": hits,
            "coverage3_pct": coverage,
            "vs_multi3": contrast(indicators, [name], ["multi"], cfg["seed"]),
        }
        lines.append(
            name + " " + " ".join(f"{v:.2f}" for v in hits) + f" | {coverage:.2f}"
        )
    for name in (f"L{layers[0]}", "all"):
        stat = retrieval[name]["vs_multi3"]
        ci = stat["ci95"]
        band = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "—"
        lines.append(
            f"新命中@3 multi→{name} Δ{stat['delta_pp']:+.2f}pp {band} 赢/输={stat['wins']}/{stat['losses']}"
        )
    lines.append(
        "C4/C5 方法 正确 准确率% 新命中% 覆盖% 平均新增行 回答KV/H2D均值MiB 组装+回答P50/P95ms 含探测与排序P50/P95ms"
    )
    methods = {}
    for name in MODES:
        modes = [r["modes"][name] for r in rows]
        correct = sum(
            r["answer"] == m["prediction"] for r, m in zip(rows, modes, strict=True)
        )
        ms = latency([m["answer_ms"] for m in modes])
        total = None
        if name.startswith("multi"):
            total = latency(
                [
                    m["answer_ms"] + r["probe_ms"] + r["rank_ms"]
                    for r, m in zip(rows, modes, strict=True)
                ]
            )
        elif name == "resident":
            total = ms
        measured = {
            "correct": correct,
            "accuracy": 100 * correct / len(rows),
            "new_hit_pct": 100 * mean(m["added"] > 0 for m in modes),
            "coverage_pct": 100
            * mean(m["after"] / m["evidence_tokens"] for m in modes),
            "restored": mean(m["restored"] for m in modes),
            "kv": mean(
                r["modes"][name]["past_tokens"] * v["kv_row_bytes"]
                for v in videos
                for r in v["records"]
            )
            / 2**20,
            "h2d": mean(m["bytes"] for m in modes) / 2**20,
            "answer_ms": ms,
            "total_ms": total,
        }
        methods[name] = measured
        line = (
            name
            + " {correct} {accuracy:.2f} {new_hit_pct:.2f} {coverage_pct:.2f} {restored:.1f} {kv:.1f}/{h2d:.1f}".format(
                **measured
            )
        )
        lines.append(
            line
            + f" {ms[0]:.1f}/{ms[1]:.1f} "
            + (f"{total[0]:.1f}/{total[1]:.1f}" if total else "—")
        )
    lines.append(
        "探测/排序P50 {probe_p50_ms:.1f}/{rank_p50_ms:.1f}ms 探测与独立驻留改选 {probe_disagreements} 题".format(
            **perf
        )
    )
    lines.append("准确率后者减前者 pp [视频聚类95%CI] 赢/输按后者，首行为主对照")
    pairs = {}

    def compare(left, right, subset=rows, prefix=""):
        key = prefix + left + "→" + right
        if not subset:
            lines.append(key + " n=0")
            return
        pair = contrast(subset, [right], [left], cfg["seed"])
        pairs[key] = pair
        ci = pair["ci95"]
        band = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "—"
        lines.append(
            key
            + f" n={len(subset)} Δ{pair['delta_pp']:+.2f} {band} {pair['wins']}/{pair['losses']}"
        )

    for k in KS:
        compare("resident", f"multi{k}")
    for k in KS:
        compare(f"random{k}", f"multi{k}")
        compare(f"volume{k}", f"multi{k}")
    compare("first3", "multi3")
    compare("multi3", "multi24")
    compare("resident", "oracle24")
    compare("multi3", "oracle24")
    compare("multi24", "oracle24")
    compare("oracle24", "oracle_all")
    compare("resident", "oracle_all")
    potential = [
        r
        for r in rows
        if r["modes"]["multi24"]["added"] and not r["modes"]["multi3"]["added"]
    ]
    compare("multi3", "oracle24", potential, "仅4–24位命中 ")
    compare("resident", "multi24", potential, "仅4–24位命中 ")
    compare("resident", "multi3", [r for r in rows if r["gap"] > 600], "间隔>600秒 ")
    lines.extend(
        [
            "random 同块数，volume 同新增行数。oracle24 在 Multi 前24中选3块最大化标注补回行数，oracle_all 从全历史选3块。",
            "标注重排只给出覆盖上限。总时延按题累加实测阶段，不含共享视频接入。子组为事后描述。",
        ]
    )
    summary = {
        "complete": complete,
        "fingerprint": cfg["fingerprint"],
        "videos": len(videos),
        "n": len(rows),
        "performance": perf,
        "retrieval": retrieval,
        "methods": methods,
        "paired": pairs,
        "rank4_24": len(potential),
    }
    stem = "report" if complete else "partial"
    text = "\n".join(lines) + "\n"
    atomic(
        root / (stem + ".json"),
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2),
    )
    atomic(root / (stem + ".txt"), text)
    print(text, end="")
    return summary
