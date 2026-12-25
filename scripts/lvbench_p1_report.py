"""Offline validation and paired P1-1 report for the LVBench spatial sweep."""

import itertools
import json
import math
from statistics import mean

import numpy as np
from lvbench_answer_report import contrast
from lvbench_p0_report import atomic, latency
from lvbench_spatial import ARMS, BUDGET, DEPTHS, FRAME, POLICIES, WIDTHS, decode_order

STUDY = "lvbench-p1-spatial-v1"


def validate(data, cfg, g):
    rows = data["records"]
    cold = data["cold"]
    size = data["kv_row_bytes"]
    hot = data["hot"]
    sink = cfg["sink"]
    clock = sink + g["at"] * FRAME
    if (
        len(hot) != sink + 90 * FRAME
        or hot != sorted(set(hot))
        or hot[:sink] != list(range(sink))
        or hot[-5 * FRAME :] != list(range(clock - 5 * FRAME, clock))
    ):
        raise ValueError("Corrupt W90 row set")
    expected = (
        2 * FRAME
        - np.bincount(
            (np.asarray(hot[sink:]) - sink) // (2 * FRAME), minlength=len(cold)
        )[: len(cold)]
    )
    if not (
        data["fingerprint"] == cfg["fingerprint"]
        and [r["question_id"] for r in rows] == g["ids"]
        and len(cold) == g["at"] // 2
        and expected.tolist() == cold
        and sum(cold) == (g["at"] - 90) * FRAME
        and data["archive_bytes"] == sum(cold) * size
        and size > 0
        and data["region_bytes"] > 0
    ):
        raise ValueError(f"Invalid P1 video {g['video']}")
    for r in rows:
        qid = r["question_id"]
        m = r["modes"]
        ids = r["top"]
        start, end = r["evidence"]
        width = (end - start) * FRAME
        if not (
            set(m) == set(ARMS)
            and r["video"] == g["video"]
            and r["at"] == g["at"]
            and r["answer"] in list("ABCD")
            and 0 <= start < end
            and r["gap"] == g["at"] - end > 90
            and len(ids) == len(set(ids)) == 192
            and all(0 <= b < len(cold) and cold[b] > 0 for b in ids)
            and 0 <= r["probe_ms"] < math.inf
            and 0 <= r["rank_ms"] < math.inf
        ):
            raise ValueError(f"Invalid P1 question {qid}")
        for name, (k, per, policy) in ARMS.items():
            v = m[name]
            logits = v["logits"]
            counts = v["counts"]
            n = v["restored"]
            if not (
                len(counts) == k
                and sum(counts) == n
                and all(0 <= c <= cold[b] for b, c in zip(ids[:k], counts, strict=True))
                and v["bytes"] == n * size
                and v["removed"] == v["lost"] == 0
                and v["past_tokens"] == cfg["sink"] + 90 * FRAME + n
                and 0 <= v["before"] == m["resident"]["after"]
                and v["evidence_tokens"] == width
                and v["after"] == v["before"] + v["added"] <= width
                and 0 <= v["image_added"] <= v["added"] <= n
                and v["added"] - v["image_added"] <= 2 * (end - start)
                and len(logits) == 4
                and all(map(math.isfinite, logits))
                and v["prediction"] == "ABCD"[logits.index(max(logits))]
                and 0 <= v["peak_bytes"] <= data["peak_bytes"]
                and 0 <= v["select_ms"] < math.inf
                and 0 <= v["plan_ms"] < math.inf
                and 0 <= v["h2d_ms"] <= v["prepare_ms"] <= v["answer_ms"] < math.inf
                and math.isclose(
                    v["prepare_ms"] + v["forward_ms"], v["answer_ms"], abs_tol=1e-5
                )
            ):
                raise ValueError(f"Bad P1 counts, logits or timing {qid}/{name}")
            if policy == "full":
                if counts != [cold[b] for b in ids[:k]]:
                    raise ValueError("Incomplete additive baseline")
            elif not per:
                if n != BUDGET:
                    raise ValueError("Unmatched H2D rows")
            elif any(c > 2 * per for c in counts):
                raise ValueError("Excess spatial rows")
        for k in DEPTHS:
            for p in POLICIES:
                decode_order(r["orders"][f"{p}{k}"], k)
                chain = [m[f"{p}{k}_{w}"] for w in WIDTHS] + [m[f"multi{k}"]]
                for a, b in itertools.pairwise(chain):
                    if (
                        a["image_added"] > b["image_added"]
                        or a["added"] > b["added"]
                        or any(
                            x > y for x, y in zip(a["counts"], b["counts"], strict=True)
                        )
                    ):
                        raise ValueError("Non-nested spatial selection")
                if m[f"equal_{p}{k}"]["counts"] != m[f"equal_random{k}"]["counts"]:
                    raise ValueError("Unequal per-block quotas")


def metrics(rows, key, unit):
    modes = [r["modes"][key] for r in rows]
    correct = sum(
        v["prediction"] == r["answer"] for v, r in zip(modes, rows, strict=True)
    )
    total = [
        v["answer_ms"]
        + v["select_ms"]
        + v["plan_ms"]
        + (0 if key == "resident" else r["probe_ms"] + r["rank_ms"])
        for v, r in zip(modes, rows, strict=True)
    ]
    return {
        "correct": correct,
        "accuracy_pct": 100 * correct / len(rows),
        "hit_pct": 100 * mean(v["added"] > 0 for v in modes),
        "image_hit_pct": 100 * mean(v["image_added"] > 0 for v in modes),
        "coverage_pct": 100 * mean(v["after"] / v["evidence_tokens"] for v in modes),
        "blocks": mean(sum(n > 0 for n in v["counts"]) for v in modes),
        "rows": mean(v["restored"] for v in modes),
        "kv_MiB": unit * mean(v["past_tokens"] for v in modes),
        "h2d_MiB": unit * mean(v["restored"] for v in modes),
        "peak_GiB": max(v["peak_bytes"] for v in modes) / 2**30,
        "total_ms": latency(total),
        "select_plan_ms": latency([v["select_ms"] + v["plan_ms"] for v in modes]),
        **{
            field: latency([v[field] for v in modes])
            for field in ("h2d_ms", "prepare_ms", "forward_ms", "answer_ms")
        },
    }


def report(out):
    cfg = json.loads((out / "manifest.json").read_text())
    if cfg["study"] != STUDY or cfg["matched_rows"] != BUDGET:
        raise ValueError("Expected a P1 spatial directory")
    videos, rows = [], []
    for g in cfg["groups"]:
        path = out / "videos" / (g["video"] + ".json")
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        validate(data, cfg, g)
        for r in data["records"]:
            r.pop("orders")
        videos.append(data)
        rows.extend(data["records"])
    n = len(rows)
    complete = len(videos) == len(cfg["groups"])
    lines = [
        f"LVBench P1-1 {'完成' if complete else '进行中'} {len(videos)}/{len(cfg['groups'])}视频 {n}/{sum(len(g['ids']) for g in cfg['groups'])}题 W90 native seed={cfg['seed']}"
    ]
    if not n:
        print(lines[0])
        return
    layout = {(v["kv_row_bytes"], v["middle"]) for v in videos}
    if len(layout) != 1 or len({r["question_id"] for r in rows}) != n:
        raise ValueError("Inconsistent model or duplicate question")
    size, mid = layout.pop()
    perf = {
        "hours": sum(v["seconds"] for v in videos) / 3600,
        "peak_GiB": max(v["peak_bytes"] for v in videos) / 2**30,
        "archive_GiB": max(v["archive_bytes"] for v in videos) / 2**30,
        "regions_MiB": max(v["region_bytes"] for v in videos) / 2**20,
        "block_index_MiB": max(v["index_bytes"] for v in videos) / 2**20,
        "probe_rank_ms": latency([r["probe_ms"] + r["rank_ms"] for r in rows]),
    }
    lines.extend(
        [
            f"累计 {perf['hours']:.2f}h GPU峰值 {perf['peak_GiB']:.2f}GiB CPU归档 {perf['archive_GiB']:.2f}GiB L{mid}区域索引 {perf['regions_MiB']:.1f}MiB 探测排序P50 {perf['probe_rank_ms'][0]:.1f}ms",
            "方法 正确 准确率% 图像新命中% 覆盖% 实补块数 回传/回答KV均值MiB 选区规划/回传/前向P50ms 总P50/P95ms",
        ]
    )
    methods = {key: metrics(rows, key, size / 2**20) for key in ARMS}
    for key, a in methods.items():
        lines.append(
            f"{key} {a['correct']} {a['accuracy_pct']:.2f} {a['image_hit_pct']:.2f} {a['coverage_pct']:.2f} {a['blocks']:.1f} "
            f"{a['h2d_MiB']:.1f}/{a['kv_MiB']:.1f} {a['select_plan_ms'][0]:.1f}/{a['h2d_ms'][0]:.1f}/{a['forward_ms'][0]:.1f} "
            f"{a['total_ms'][0]:.1f}/{a['total_ms'][1]:.1f}"
        )
    lines.append("后者减前者 pp [视频配对95%区间] 赢/输。主比较为首行，其余探索性")
    pairs = {}

    def compare(left, right, show=True):
        name = f"{left}→{right}"
        pairs[name] = c = contrast(rows, [right], [left], cfg["seed"])
        interval = c["ci95"]
        ci = f"[{interval[0]:+.2f},{interval[1]:+.2f}]" if interval else "单视频"
        if show:
            lines.append(f"{name} {c['delta_pp']:+.2f} {ci} {c['wins']}/{c['losses']}")

    compare("equal_dense", "equal_query96")
    compare("multi96", "equal_query96")
    compare("multi96", "equal_diverse96")
    compare("multi96", "equal_query192")
    for k in DEPTHS:
        for policy in POLICIES:
            if (policy, k) != ("query", 96):
                compare("equal_dense", f"equal_{policy}{k}", policy != "random")
        for a, b in (("random", "query"), ("uniform", "query"), ("query", "diverse")):
            compare(f"equal_{a}{k}", f"equal_{b}{k}")
        for w in WIDTHS:
            for policy in POLICIES:
                key = f"{policy}{k}_{w}"
                compare(
                    f"multi{k}",
                    key,
                    policy in ("query", "diverse") and (k == 96 or w == 20),
                )
                compare(
                    "multi24",
                    key,
                    policy == "query" and (k, w) in ((96, 44), (192, 20)),
                )
            for a, b in (
                ("random", "query"),
                ("uniform", "query"),
                ("query", "diverse"),
            ):
                compare(f"{a}{k}_{w}", f"{b}{k}_{w}", False)
    for p in POLICIES:
        compare(f"equal_{p}96", f"equal_{p}192", p in ("query", "diverse"))
        compare("multi96", f"{p}192_92", p == "query")
        compare(f"{p}96_92", f"{p}192_44", p == "query")
    compare("resident", "multi96")
    compare("multi24", "multi96")
    lines.extend(
        [
            f"equal逐题补回{BUDGET}行。dense按Multi排名集中恢复，其余按帧分配。均不移出W90。",
            "图像新命中排除边界符。覆盖含边界符。总时延按题累加探测排序、选区规划和组装回答，不含视频接入。",
        ]
    )
    result = {
        "complete": complete,
        "n": n,
        "videos": len(videos),
        "middle": mid,
        "performance": perf,
        "methods": methods,
        "comparisons": pairs,
    }
    name = "report" if complete else "partial"
    atomic(
        out / (name + ".json"),
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
    )
    atomic(out / (name + ".txt"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return result
