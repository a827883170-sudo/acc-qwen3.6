"""Validate and summarize paired OVO-S-Bench experiments without loading the model."""

import json
import math
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile

import numpy as np

from repro.quality import compare

WINDOWS = {16384: 90, 2048: 11, 8192: 44}
BLOCK_K = 3
PROTECTED = 5
SWEEP = (0, 1, 3, 6, 12)
MODES = (
    "recent",
    "deltas",
    "recent_event",
    "deltas_random",
    "deltas_event",
    "deltas_oracle",
    "oracle_reset",
)
BINS = ((90, 300), (300, 600), (600, math.inf))


def event_name(k):
    if k == 0:
        return "deltas"
    return "deltas_event" if k == BLOCK_K else f"deltas_event_k{k}"


def validate(data, ids, budget):
    rows = data["records"]
    window = WINDOWS[budget]
    if sorted(r["question_id"] for r in rows) != sorted(ids):
        raise ValueError("Unexpected questions in study checkpoint")
    expected = set(MODES)
    if window == 90:
        expected.update(map(event_name, SWEEP))
    for row in rows:
        modes = row["modes"]
        if row["window"] != budget or row["gap"] <= 90 or set(modes) != expected:
            raise ValueError(f"Incomplete study for {row['question_id']}")
        for name, m in modes.items():
            if (
                len(m["logits"]) != row["options"]
                or m["prediction"] not in list("ABCD"[: row["options"]])
                or not all(math.isfinite(x) for x in m["logits"])
            ):
                raise ValueError("Invalid option scores")
            if name == "oracle_reset":
                if (
                    len(m["frames"]) != window
                    or m["frames"] != sorted(set(m["frames"]))
                    or m["frames"][-1] >= row["at"]
                ):
                    raise ValueError("Invalid Oracle Reset input")
                continue
            base = modes["recent" if name.startswith("recent") else "deltas"]
            if (
                m["before"] != base["after"]
                or m["after"] != m["before"] + m["added"] - m["lost"]
                or not 0 <= m["after"] <= m["evidence_tokens"]
                or m["added"] > m["restored"]
            ):
                raise ValueError("Inconsistent evidence accounting")
            k = 0 if name in ("recent", "deltas") else BLOCK_K
            if "_k" in name:
                k = int(name.rsplit("_k", 1)[1])
            if (
                len(m["blocks"]) != k
                or len(set(m["blocks"])) != k
                or any(j < 0 or 2 * j + 2 > row["at"] for j in m["blocks"])
            ):
                raise ValueError("Invalid Top-K selection")
        if window == 90:
            order = modes[event_name(max(SWEEP))]["blocks"]
            if any(modes[event_name(k)]["blocks"] != order[:k] for k in SWEEP):
                raise ValueError("K sweep did not share one ranking")


def metrics(rows, name):
    modes = [r["modes"][name] for r in rows]
    times = sorted(m["query_ms"] for m in modes)
    result = {
        "correct": sum(
            m["prediction"] == r["answer"] for m, r in zip(modes, rows, strict=True)
        ),
        "query_ms_p50": median(times),
        "query_ms_p95": times[math.ceil(0.95 * len(times)) - 1],
    }
    result["accuracy_pct"] = 100 * result["correct"] / len(rows)
    if name != "oracle_reset":
        result.update(
            resident_hit_pct=100 * mean(m["after"] > 0 for m in modes),
            coverage_pct=100 * mean(m["after"] / m["evidence_tokens"] for m in modes),
            new_hit_pct=100 * mean(m["added"] > 0 for m in modes),
            lost_pct=100 * mean(m["lost"] / m["evidence_tokens"] for m in modes),
            restored_mean=mean(m["restored"] for m in modes),
            h2d_MiB_mean=mean(m["bytes"] for m in modes) / 2**20,
        )
    return result


def atomic(path, text):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        f.write(text)
    Path(f.name).replace(path)


def window_effect(small, large, seed):
    """Paired change in the accuracy gain of restoring three DeltaS blocks."""

    def gain(row):
        def correct(name):
            return int(row["modes"][name]["prediction"] == row["answer"])

        return correct("deltas_event") - correct("deltas")

    reference = {r["question_id"]: r for r in small}
    if (
        len(reference) != len(small)
        or len(small) != len(large)
        or set(reference) != {r["question_id"] for r in large}
    ):
        raise ValueError("Different question sets across windows")
    clusters = {}
    for row in large:
        other = reference[row["question_id"]]
        if (other["video"], other["answer"]) != (row["video"], row["answer"]):
            raise ValueError("Mismatched video or answer across windows")
        cluster = clusters.setdefault(row["video"], [0, 0])
        cluster[0] += gain(row) - gain(other)
        cluster[1] += 1
    values = np.asarray(list(clusters.values()))
    interval = None
    if len(values) > 1:
        rng = np.random.default_rng(seed)
        sampled = values[rng.integers(len(values), size=(2000, len(values)))].sum(
            axis=1
        )
        interval = np.quantile(
            100 * sampled[:, 0] / sampled[:, 1], [0.025, 0.975]
        ).tolist()
    return {
        "delta_points": 100 * int(values[:, 0].sum()) / len(large),
        "video_ci95": interval,
        "questions": len(large),
        "videos": len(values),
    }


def append_group(lines, block, window, seed, label, subset, comparisons):
    if not subset:
        return
    values = {m: metrics(subset, m) for m in subset[0]["modes"]}
    pairs = {}
    block["groups"][label] = {
        "questions": len(subset),
        "methods": values,
        "paired": pairs,
    }
    lines.append(
        f"{label} n={len(subset)} "
        + " ".join(f"{values[m]['accuracy_pct']:.2f}" for m in MODES)
    )

    def paired(a, b):
        test = compare(subset, a, b, seed)
        test.pop("disagreements")
        pairs[f"{a}_to_{b}"] = test
        ci = test["paired_video_bootstrap_95pct"]
        bounds = f"[{ci[0]:+.1f},{ci[1]:+.1f}]" if ci else "[单视频]"
        return (
            f"{test['delta_points']:+.2f}{bounds} "
            f"赢/输{test['only_candidate_correct']}/{test['only_baseline_correct']}"
        )

    for title, a, b in comparisons:
        lines.append(f"  {title} {paired(a, b)}")
    if label != "all":
        base, event = values["deltas"], values["deltas_event"]
        lines.append(
            f"  D→D+E 证据覆盖{base['coverage_pct']:.1f}%→{event['coverage_pct']:.1f}% "
            f"新命中{event['new_hit_pct']:.1f}% 查询P50 {base['query_ms_p50']:.1f}→{event['query_ms_p50']:.1f}ms"
        )
        return
    lines.append(
        "  方法 | 证据覆盖% 新命中% 证据移出% 平均换入token H2D_MiB 查询P50/P95ms"
    )
    for name in MODES:
        m = values[name]
        audit = (
            (
                f"{m['coverage_pct']:.2f} {m['new_hit_pct']:.2f} {m['lost_pct']:.2f} {m['restored_mean']:.1f} "
                f"{m['h2d_MiB_mean']:.1f}"
            )
            if name != "oracle_reset"
            else "— — — — —"
        )
        lines.append(
            f"  {name} {audit} {m['query_ms_p50']:.1f}/{m['query_ms_p95']:.1f}"
        )
    if window == 90:
        none = sum(r["modes"]["deltas"]["after"] == 0 for r in subset)
        full = sum(
            r["modes"]["deltas"]["after"] == r["modes"]["deltas"]["evidence_tokens"]
            for r in subset
        )
        block["retention"] = {
            "none": none,
            "partial": len(subset) - none - full,
            "full": full,
        }
        lines.append(
            f"  D 换入前区间证据 全无/部分/完整={none}/{len(subset) - none - full}/{full}题"
        )
        lines.append("  D+E 扫描 K 准确率% 证据覆盖% 新命中% 平均换入token P50ms ΔvsD")
        for k in SWEEP:
            name = event_name(k)
            m = values[name]
            delta = paired("deltas", name) if k else "基线"
            lines.append(
                f"  {k} {m['accuracy_pct']:.2f} {m['coverage_pct']:.2f} {m['new_hit_pct']:.2f} "
                f"{m['restored_mean']:.1f} {m['query_ms_p50']:.1f} {delta}"
            )


def report(out):
    config = json.loads((out / "manifest.json").read_text())
    if config.get("study") != "ovos-deltas-v1":
        raise ValueError("Choose an OVO-S DeltaS study directory")
    total = sum(map(len, config["ids"]))
    lines = [
        f"OVO-S L2 gap>90s | {total}题 {len(config['ids'])}视频 | 576×320 1FPS 两帧/块 保护{PROTECTED}帧 seed={config['seed']}",
        "R=Recent D=DeltaS E=Event Rand=随机 O=标注 Reset=标注重算",
        "K3 准确率% 顺序 R D R+E D+Rand D+E D+O Reset | Δ为后者减前者pp [视频聚类95%CI]",
    ]
    summary = {}
    all_rows = {}
    complete = True
    for budget, window in WINDOWS.items():
        videos = []
        for i, ids in enumerate(config["ids"]):
            path = out / f"w{window}" / f"{i:04d}.json"
            if path.exists():
                data = json.loads(path.read_text())
                validate(data, ids, budget)
                videos.append(data)
        rows = [r for v in videos for r in v["records"]]
        all_rows[window] = rows
        complete &= len(rows) == total
        if not rows:
            lines.append(f"W{window} 0/{total}")
            continue
        block = summary[str(window)] = {
            "videos": len(videos),
            "questions": len(rows),
            "peak_gpu_GiB": max(v["peak_GiB"] for v in videos),
            "peak_archive_GiB": max(max(v["archive"].values()) for v in videos) / 2**30,
            "seconds": sum(v["seconds"] for v in videos),
            "groups": {},
        }
        lines.append(
            f"W{window} {budget} token 视频{len(videos)} 题{len(rows)}/{total} "
            f"GPU峰值{block['peak_gpu_GiB']:.2f}GiB CPU归档{block['peak_archive_GiB']:.2f}GiB"
        )

        main = ("D→D+E", "deltas", "deltas_event")
        append_group(
            lines,
            block,
            window,
            config["seed"],
            "all",
            rows,
            [
                main,
                ("R→D", "recent", "deltas"),
                ("R→R+E", "recent", "recent_event"),
                ("R+E→D+E", "recent_event", "deltas_event"),
                ("Rand→E", "deltas_random", "deltas_event"),
                ("D→D+O", "deltas", "deltas_oracle"),
                ("E→O", "deltas_event", "deltas_oracle"),
            ],
        )
        if window == 90:
            for a, b in BINS:
                label = f"({a},{b}]s" if b != math.inf else f">{a}s"
                append_group(
                    lines,
                    block,
                    window,
                    config["seed"],
                    label,
                    [r for r in rows if a < r["gap"] <= b],
                    [main],
                )
    if complete:
        effects = {}
        for w in (11, 44):
            effect = window_effect(all_rows[w], all_rows[90], config["seed"])
            effects[f"{w}_to_90"] = effect
            ci = effect["video_ci95"]
            bounds = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "[单视频]"
            lines.append(
                f"换入净收益变化 (D+E−D)@90 − (D+E−D)@{w} = {effect['delta_points']:+.2f}pp {bounds}"
            )
        summary["window_effects"] = effects
    lines.append(
        "覆盖=标注区间内常驻token比例的逐题均值，新命中=至少恢复一个标注token的题占比。"
    )
    lines.append(
        "完成" if complete else "部分结果，各窗口进度不同，完成后再跨窗口比较。"
    )
    text = "\n".join(lines) + "\n"
    if complete:
        atomic(
            out / "report.json",
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        )
        atomic(out / "report.txt", text)
    print(text, end="")
