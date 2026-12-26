"""Validate and summarize P1-2 from checkpoints, without CUDA or video files."""

import json
import math
from statistics import mean, median

from lvbench_answer_report import contrast
from lvbench_p0_report import atomic, latency
from lvbench_p12_policy import (
    CAP,
    FRAME,
    NAMES,
    PHASES,
    SINK,
    SMALL,
    WIDTHS,
    arms,
    digest,
    protected,
)

STUDY = "lvbench-p12-retention-v1"


def validate(data, cfg, g, phase):
    rows = data["records"]
    hot = data["hot"]
    size = data["kv_row_bytes"]
    budget = CAP if phase == "matrix" else SMALL
    clock = SINK + g["at"] * FRAME
    if not (
        data["fingerprint"] == cfg["fingerprint"]
        and data["phase"] == phase
        and len(data["source"]) == 64
        and len(hot) == budget
        and hot == sorted(set(hot))
        and protected(clock).issubset(hot)
        and 0 <= hot[0] <= hot[-1] < clock
        and size > 0
        and data["archive_bytes"] % size == 0
        and 0 <= data["ingest_peak"] <= data["peak_bytes"]
        and 0 < data["ingest_seconds"] <= data["seconds"] < math.inf
        and [r["question_id"] for r in rows] == g["ids"]
    ):
        raise ValueError(f"Invalid {phase} video {g['video']}")
    if phase == "recent" and hot[SINK:] != list(range(clock - SMALL + SINK, clock)):
        raise ValueError("Recent did not keep the true tail")
    base = "B0" if phase == "matrix" else phase
    for r in rows:
        m = r["modes"]
        start, end = r["evidence"]
        if not (
            r["video"] == g["video"]
            and r["at"] == g["at"]
            and r["answer"] in list("ABCD")
            and r["gap"] == g["at"] - end > 90
            and 0 <= start < end
            and set(m) == set(arms(phase))
        ):
            raise ValueError("Incomplete question or arms")
        if phase == "matrix" and not all(
            0 <= r[k] < math.inf
            for k in ("probe_ms", "local_ms", "tile_ms", "block_ms")
        ):
            raise ValueError("Bad probe timings")
        for name, (b, w) in arms(phase).items():
            v = m[name]
            n = v["restored"]
            logits = v["logits"]
            anchor = m[f"B1_{w}"] if phase == "matrix" and w else v
            if not (
                0 <= n <= 192 * w
                and v["bytes"] == n * size <= data["archive_bytes"]
                and v["removed"] == (n if b >= 2 else 0)
                and v["past_tokens"] == budget + n - v["removed"]
                and (phase == "matrix" and b == 1 or v["past_tokens"] <= CAP)
                and v["evidence_tokens"] == (end - start) * FRAME
                and 0 <= v["before"] == m[base]["after"] <= v["evidence_tokens"]
                and 0 <= v["lost"] <= min(v["before"], v["removed"])
                and 0 <= v["image_added"] <= v["added"] <= n
                and v["after"]
                == v["before"] + v["added"] - v["lost"]
                <= v["evidence_tokens"]
                and all(
                    v[k] == anchor[k]
                    for k in ("cold_hash", "restored", "image_added", "added")
                )
                and len(logits) == 4
                and all(map(math.isfinite, logits))
                and v["prediction"] == "ABCD"[logits.index(max(logits))]
                and 0 <= v["peak_bytes"] <= data["peak_bytes"]
                and 0 <= v["plan_ms"] < math.inf
                and 0 <= v["h2d_ms"] <= v["prepare_ms"] <= v["answer_ms"] < math.inf
                and math.isclose(
                    v["answer_ms"], v["prepare_ms"] + v["forward_ms"], abs_tol=1e-5
                )
            ):
                raise ValueError(
                    f"Bad {phase} {r['question_id']} {name} counts, timing or logits"
                )
        if m[base]["view_hash"] != digest(hot):
            raise ValueError("Resident view changed")
        if phase == "matrix" and data["hot_changed"] == 0:
            for w in WIDTHS:
                if m[f"B1_{w}"]["restored"] != r["reference"][f"cold_{w}"]:
                    raise ValueError("Reference count changed on identical H")


def stats(rows, key, method):
    values = [r["modes"][key] for r in rows]
    right = sum(
        v["prediction"] == r["answer"] for r, v in zip(rows, values, strict=True)
    )
    score_key = {
        5: "block_ms",
        6: "tile_ms",
        7: "local_ms",
        8: "local_ms",
        9: "local_ms",
    }.get(method)
    # With query taps and frozen targets supplied, charge the measured extra work.
    # The joint mass + deletion kernel is charged in full to both consumers.
    read = latency(
        [
            v["answer_ms"] + v["plan_ms"] + (r[score_key] if score_key else 0.0)
            for r, v in zip(rows, values, strict=True)
        ]
    )
    return dict(
        read_ms=read,
        correct=right,
        accuracy=100 * right / len(rows),
        hit=100 * mean(v["image_added"] > 0 for v in values),
        coverage=100 * mean(v["after"] / v["evidence_tokens"] for v in values),
        lost=100 * mean(v["lost"] / v["evidence_tokens"] for v in values),
        removed=mean(v["removed"] for v in values),
        kv=mean(
            v["past_tokens"] * r["unit"] for r, v in zip(rows, values, strict=True)
        ),
        h2d=mean(v["bytes"] for v in values) / 2**20,
        **{
            k: latency([v[k] for v in values])
            for k in ("plan_ms", "h2d_ms", "answer_ms", "forward_ms")
        },
    )


def pairs(phase):
    if phase != "matrix":
        return [(phase, phase + "_44")]
    result = []
    for w in WIDTHS:

        def name(i, w=w):
            return f"B{i}_{w}" if i else "B0"

        result.extend(
            (name(i), name(j))
            for i, j in [
                (2, 8),
                (4, 8),
                (2, 9),
                (4, 9),
                (3, 8),
                (5, 6),
                (7, 8),
                (8, 9),
                (0, 1),
                (0, 8),
                (0, 9),
                (1, 8),
                (1, 9),
                (3, 5),
                (3, 6),
                (3, 7),
            ]
        )
    return result + [("B8_20", "B8_44"), ("B9_20", "B9_44")]


def report(root):
    cfg = json.loads((root / "manifest.json").read_text())
    if cfg.get("study") != STUDY:
        raise ValueError("Expected a P1-2 run")
    counts = {}
    metrics = {}
    by_id = {}
    sources = {}
    details = {}
    lines = []
    comparisons = {}

    def compare(rows, left, right):
        c = contrast(rows, [right], [left], cfg["seed"])
        ci = c["ci95"]
        interval = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "[—]"
        comparisons[f"{left}->{right}"] = c
        lines.append(
            f"{left}→{right} n={len(rows)} {c['delta_pp']:+.2f} {interval} {c['wins']}/{c['losses']}"
        )

    for phase in PHASES:
        videos = []
        rows = []
        for g in cfg["groups"]:
            path = root / phase / (g["video"] + ".json")
            if not path.exists():
                continue
            d = json.loads(path.read_text())
            validate(d, cfg, g, phase)
            if sources.setdefault(g["video"], d["source"]) != d["source"]:
                raise ValueError("Mixed P1-1 sources")
            videos.append(d)
            for r in d["records"]:
                r["unit"] = d["kv_row_bytes"] / 2**20
                joined = by_id.setdefault(
                    r["question_id"],
                    {
                        "video": r["video"],
                        "answer": r["answer"],
                        "reference": r["reference"],
                        "modes": {},
                    },
                )
                if any(joined[k] != r[k] for k in ("video", "answer", "reference")):
                    raise ValueError("Mismatched paired questions")
                joined["modes"].update(r["modes"])
                rows.append(r)
        counts[phase] = len(videos)
        if not rows:
            continue
        total = sum(d["seconds"] for d in videos) / 3600
        ing = sum(d["ingest_seconds"] for d in videos) / 3600
        gpu = max(d["peak_bytes"] for d in videos) / 2**30
        peak = max(d["ingest_peak"] for d in videos) / 2**30
        cpu = max(d["archive_bytes"] for d in videos) / 2**20
        details[phase] = {
            "n": len(rows),
            "hours": total,
            "ingest_hours": ing,
            "gpu_GiB": gpu,
            "ingest_GiB": peak,
            "archive_MiB": cpu,
        }
        lines.append(
            f"{phase} 视频 {len(videos)}/{len(cfg['groups'])} 题 {len(rows)} 接入/阶段耗时 {ing:.2f}/{total:.2f}h GPU接入/阶段峰值 {peak:.2f}/{gpu:.2f}GiB 预选归档峰值 {cpu:.1f}MiB"
        )
        if phase == "matrix":
            drift = {
                k: sum(r["modes"][k]["prediction"] != r["reference"][k] for r in rows)
                for k in ("B0", "B1_44", "B1_20")
            }
            timing = {
                k: median(r[k] for r in rows)
                for k in ("probe_ms", "block_ms", "tile_ms", "local_ms")
            }
            changed = sum(d["hot_changed"] > 0 for d in videos)
            details[phase].update(
                drift=drift, timing=timing, hot_changed_videos=changed
            )
            lines.append(f"相对P1-1 热集变化视频 {changed} 改选 {drift}")
            lines.append(
                "探测/块评分/区域评分/质量与代价联合计算 P50ms "
                + " / ".join(f"{v:.2f}" for v in timing.values())
            )
        lines.append(
            "方法 正确 准确率% 图像新命中% 覆盖% 损失% 移出行均值 KV/H2D均值MiB 规划/回传/前向P50ms 组装含前向P50ms 读出P50/P95ms"
        )
        for key, (b, w) in arms(phase).items():
            m = metrics[key] = stats(rows, key, b)
            label = f"{key}.{NAMES[b]}" if phase == "matrix" else key
            lines.append(
                f"{label} {m['correct']} {m['accuracy']:.2f} {m['hit']:.2f} {m['coverage']:.2f} {m['lost']:.2f} {m['removed']:.1f} {m['kv']:.1f}/{m['h2d']:.1f} {m['plan_ms'][0]:.1f}/{m['h2d_ms'][0]:.1f}/{m['forward_ms'][0]:.1f} {m['answer_ms'][0]:.1f} {m['read_ms'][0]:.1f}/{m['read_ms'][1]:.1f}"
            )
        for a, b in pairs(phase):
            compare(rows, a, b)
    for a, b in (
        ("recent_44", "B2_44"),
        ("recent_44", "B8_44"),
        ("deltas_44", "B4_44"),
        ("deltas_44", "B8_44"),
        ("recent_44", "deltas_44"),
    ):
        paired = [r for r in by_id.values() if a in r["modes"] and b in r["modes"]]
        if paired:
            compare(paired, a, b)
    complete = all(n == len(cfg["groups"]) for n in counts.values())
    title = "完成" if complete else "部分"
    lines[:0] = [
        f"LVBench P1-2 {title} seed={cfg['seed']} {counts}",
        "后者减前者 pp [视频配对95%区间] 赢/输。主比较 B2、B4→B8 每帧44行，未校正多重比较。",
    ]
    lines.extend(
        [
            "B1全追加，B2–9回答前16383行。独立小窗7935行，追加同一目标，与热集重叠时留空。",
            "预选归档仅计目标KV。阶段耗时不含解码与视觉编码。读出含驻留评分、规划、组装回传和前向，不含共享探测与冻结检索。B7–9均计联合计算。",
        ]
    )
    stem = "report" if complete else "partial"
    text = "\n".join(lines) + "\n"
    atomic(
        root / (stem + ".json"),
        json.dumps(
            {
                "complete": complete,
                "counts": counts,
                "details": details,
                "methods": metrics,
                "comparisons": comparisons,
            },
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        ),
    )
    atomic(root / (stem + ".txt"), text)
    print(text, end="")
