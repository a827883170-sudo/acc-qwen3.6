"""Paired P1-2 audit and P1-3A factorial contrasts. No model or video required."""

import itertools
import json
import math
from statistics import mean

import lvbench_p12_report as previous
from lvbench_answer_report import contrast
from lvbench_p0_report import atomic, latency
from lvbench_p12_policy import CAP, FRAME, SINK, SMALL, digest, protected
from lvbench_p13a_views import PREFIX, TAILS, ablations, decode_target, target_view

LEGACY = "lvbench-p13a-v1"
STUDY = "lvbench-p13a-e0-v2"
CUBE = ["".join(x) for x in itertools.product("DR", repeat=3)]


def correct(r, k):
    return r["modes"][k]["prediction"] == r["answer"]


def delta(rows, pos, neg, seed, scale=1):
    result = contrast(rows, pos, neg, seed)
    result["delta_pp"] /= scale
    interval = result["ci95"]
    if interval:
        result["ci95"] = [v / scale for v in interval]
    return result


def shapley(rows, j, seed):
    # Average marginal change over all six orders DDD -> RRR, per question.
    pos, neg = [], []
    for order in itertools.permutations(range(3)):
        x = list("DDD")
        for i in order:
            if i == j:
                neg.append("".join(x))
            x[i] = "R"
            if i == j:
                pos.append("".join(x))
                break
    return delta(rows, pos, neg, seed, 6)


def describe(c):
    interval = c["ci95"]
    ci = "—" if not interval else f"{interval[0]:+.2f},{interval[1]:+.2f}"
    return f"{c['delta_pp']:+.2f} [{ci}] {c['wins']}/{c['losses']}"


def basic(rows, seed, lines, effects):
    for a, b in (("D0", "R0"), ("Dfull", "Rfull"), ("R0", "Rfull"), ("D0", "Dfull")):
        c = delta(rows, [b], [a], seed)
        effects[a + "->" + b] = c
        lines.append(f"{a}→{b} {describe(c)}")
    c = delta(rows, ["Rfull", "D0"], ["Dfull", "R0"], seed)
    effects["interaction"] = c
    lines.append(f"恢复增益之差 (Rfull−R0)−(Dfull−D0) {describe(c)}")
    for s in "DR":
        base = s + "0"
        change = s + "full"
        rescued = sum(not correct(r, base) and correct(r, change) for r in rows)
        lost = sum(correct(r, base) and not correct(r, change) for r in rows)
        n = sum(correct(r, base) for r in rows)
        lines.append(
            f"{s} 召回前后 {n}→{n + rescued - lost} 纠错 {rescued}/{len(rows) - n} 破坏 {lost}/{n}"
        )


def save(root, name, lines, data):
    root.mkdir(exist_ok=True, parents=True)
    text = "\n".join(lines) + "\n"
    atomic(
        root / (name + ".json"),
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2),
    )
    atomic(root / (name + ".txt"), text)
    print(text, end="")


def audit(root, out):
    cfg = json.loads((root / "manifest.json").read_text())
    if cfg["study"] != previous.STUDY:
        raise ValueError("Expected P1-2 directory")
    rows = []
    for g in cfg["groups"]:
        streams = []
        for phase in ("deltas", "recent"):
            path = root / phase / (g["video"] + ".json")
            d = json.loads(path.read_text())
            previous.validate(d, cfg, g, phase)
            streams.append(d)
        if streams[0]["source"] != streams[1]["source"]:
            raise ValueError("Changed frozen targets")
        for d, r in zip(*(s["records"] for s in streams), strict=True):
            if any(
                d[k] != r[k]
                for k in (
                    "question_id",
                    "reference",
                    "answer",
                    "evidence",
                    "prompt",
                    "video",
                )
            ):
                raise ValueError("Mismatched P1-2 items")
            m = {
                "D0": d["modes"]["deltas"],
                "Dfull": d["modes"]["deltas_44"],
                "R0": r["modes"]["recent"],
                "Rfull": r["modes"]["recent_44"],
            }
            rows.append(
                {
                    "question_id": r["question_id"],
                    "video": r["video"],
                    "answer": r["answer"],
                    "modes": m,
                }
            )
    seed = cfg["seed"]
    lines = [
        f"P1-2 配对审计 {len(cfg['groups'])} 视频 {len(rows)} 题 · 0=未召回 full=相同W90目标 · 后者减前者 pp [视频配对95%区间] 正/负题数"
    ]
    effects = {}
    basic(rows, seed, lines, effects)
    videos = {}
    for row in rows:
        name = row["video"]
        videos[name] = (
            videos.get(name, 0) + correct(row, "Rfull") - correct(row, "Dfull")
        )
    lines.append(
        f"召回后按视频净正确数 R占优/相同/D占优 {sum(n > 0 for n in videos.values())}/{sum(n == 0 for n in videos.values())}/{sum(n < 0 for n in videos.values())} 单视频净差范围 [{min(videos.values()):+},{max(videos.values()):+}]"
    )
    lines.append("按召回前答题情况分层 · 召回后 D/R 正确数 R独赢/独输 净题数（描述性）")
    strata = {}
    for name, a, b in (
        ("都错", False, False),
        ("都对", True, True),
        ("仅D对", True, False),
        ("仅R对", False, True),
    ):
        subset = [r for r in rows if correct(r, "D0") == a and correct(r, "R0") == b]
        if not subset:
            continue
        x, y = [sum(correct(r, k) for r in subset) for k in ("Dfull", "Rfull")]
        c = delta(subset, ["Rfull"], ["Dfull"], seed)
        strata[name] = c
        lines.append(
            f"{name} n={len(subset)} {x}/{y} {c['wins']}/{c['losses']} 净{y - x:+}"
        )
    lines.append("W90目标有图像行补回的分组，按双方均命中/均未命中划分，事后描述")
    for flag in (True, False):
        subset = [
            r
            for r in rows
            if all(
                (r["modes"][k]["image_added"] > 0) == flag for k in ("Dfull", "Rfull")
            )
        ]
        if subset:
            lines.append(
                f"{'均命中' if flag else '均未命中'} n={len(subset)} Dfull→Rfull {describe(delta(subset, ['Rfull'], ['Dfull'], seed))}"
            )
    for s in "DR":
        overlap = mean(192 * 44 - r["modes"][s + "full"]["restored"] for r in rows)
        lines.append(
            f"{s} 目标8448行中已驻留均值 {overlap:.1f} 行 追加后均值 {CAP - overlap:.1f} 行"
        )
    lines.append(
        "按题等权，按视频重采样4000次。仅凭这些记录无法区分驻留行、KV内容与GDN。"
    )
    save(out, "audit", lines, {"effects": effects, "strata": strata})


def check_views(r, hot, clock, unit, online):
    """Reconstruct absolute row sets on CPU when saving, resuming and reporting."""
    target = decode_target(r, clock)
    modes = r["modes"]

    def check(key, s, ids):
        v = modes[key]
        restored = len(set(ids).difference(hot[s]))
        if not (
            v["view_hash"] == digest(ids)
            and v["past_tokens"] == len(ids)
            and v["restored"] == restored
            and v["bytes"] == restored * unit
            and v["removed"] == SMALL + restored - len(ids)
        ):
            raise ValueError(
                f"Incorrect KV rows or transfer for {key} {r['question_id']}"
            )

    evidence = target_view(target, clock)
    for s in "DR":
        check("G0-" + s, s, PREFIX)
        if modes["G0-" + s]["after"] != 0:
            raise ValueError("G0 contains visual evidence")
        for state in "DR":
            check(f"E0-{s}{state}", s, evidence)
        check(s + "full", s, sorted(target | hot[s]))
        if online:
            own = decode_target(r["own"][s], clock)
            check("Eself-" + s, s, target_view(own, clock))
            check(s + "self", s, sorted(own | hot[s]))
            v = modes["Eself-" + s]
            if not (
                v["retrieval_ms"] == modes[s + "self"]["retrieval_ms"]
                and math.isclose(v["query_ms"], v["answer_ms"] + v["retrieval_ms"])
            ):
                raise ValueError("Self branches must share retrieval")
    for n in TAILS:
        ids = target_view(target, clock, n)
        for s in "DR":
            check(f"T{n}-{s}", s, ids)


def summarize_views(rows, seed, online, unit, lines, effects, pair):
    lines.extend(
        [
            "E0 仅固定目标，两个字母依次为 KV、GDN 来源。G0 无视觉 KV，仍保留前缀、GDN 和卷积。T 加最近完整帧。",
            "分支 正确 准确率% 回答前行数均值 KV/H2D均值MiB 组装含回答P50/P95ms（不含检索）",
        ]
    )
    keys = ["G0-D", "G0-R", "E0-DD", "E0-DR", "E0-RD", "E0-RR", "Dfull", "Rfull"]
    if online:
        keys += ["Eself-D", "Eself-R", "Dself", "Rself"]
    keys += [f"T{n}-{s}" for n in TAILS for s in "DR"]
    metrics = {}
    for key in keys:
        values = [r["modes"][key] for r in rows]
        count = sum(correct(r, key) for r in rows)
        m = metrics[key] = {
            "correct": count,
            "accuracy_pct": 100 * count / len(rows),
            "rows": mean(v["past_tokens"] for v in values),
            "kv_MiB": mean(v["past_tokens"] for v in values) * unit / 2**20,
            "h2d_MiB": mean(v["bytes"] for v in values) / 2**20,
            "answer_ms": latency([v["answer_ms"] for v in values]),
        }
        if "query_ms" in values[0]:
            m["query_ms"] = latency([v["query_ms"] for v in values])
        lines.append(
            f"{key} {count} {m['accuracy_pct']:.2f} {m['rows']:.1f} {m['kv_MiB']:.1f}/{m['h2d_MiB']:.1f} {m['answer_ms'][0]:.1f}/{m['answer_ms'][1]:.1f}"
        )
    lines.append("主对照 加回各自驻留行。负值表示此次加入降低准确率。")
    pair("E0-DD", "Dfull")
    pair("E0-RR", "Rfull")
    effects["hot_interaction"] = delta(
        rows, ["Rfull", "E0-DD"], ["Dfull", "E0-RR"], seed
    )
    lines.append("加回驻留行的收益差 R−D " + describe(effects["hot_interaction"]))
    pair("G0-D", "G0-R")
    for s in "DR":
        base = "E0-" + s + s
        pair("G0-" + s, base)
        pair(base, s + "common")
    pair("E0-DD", "E0-RR")
    for s in "DR":
        pair("E0-D" + s, "E0-R" + s)
        pair("E0-" + s + "D", "E0-" + s + "R")
    if online:
        for s in "DR":
            pair("Eself-" + s, s + "self")
            pair("E0-" + s + s, "Eself-" + s)
        pair("Eself-D", "Eself-R")
    lines.append("最近帧曲线 相对同轨迹0帧，重叠行已去重。D轨迹从归档补齐近期缺失行。")
    for n in TAILS:
        for s in "DR":
            pair("E0-" + s + s, f"T{n}-{s}")
    return metrics


def validate(d, cfg, g):
    online = cfg["online"]
    names = set(CUBE) | {s + k for s in "DR" for k in ("0", "full", "common")}
    if cfg["study"] == STUDY:
        names.update(ablations(online))
        if d["kv_row_bytes"] <= 0:
            raise ValueError("Invalid KV row size")
    if online:
        names.update(("Dself", "Rself"))
    if (
        d["fingerprint"] != cfg["fingerprint"]
        or len(d["source"]) != 64
        or [r["question_id"] for r in d["records"]] != g["ids"]
    ):
        raise ValueError("Stale or incomplete P1-3A checkpoint")
    clock = SINK + FRAME * g["at"]
    for s in "DR":
        hot = d["hot"][s]
        if (
            len(hot) != SMALL
            or hot != sorted(set(hot))
            or not protected(clock).issubset(hot)
            or hot[0] != 0
            or hot[-1] != clock - 1
        ):
            raise ValueError("Invalid small stream")
        if s == "R" and hot[SINK:] != list(range(clock - SMALL + SINK, clock)):
            raise ValueError("Not a Recent stream")
    resident = {s: set(d["hot"][s]) for s in "DR"}
    for r in d["records"]:
        m = r["modes"]
        if (
            set(m) != names
            or r["video"] != g["video"]
            or r["at"] != g["at"]
            or r["answer"] not in list("ABCD")
        ):
            raise ValueError("Mismatched question or arms")
        for k, v in m.items():
            logits = v["logits"]
            if not (
                len(logits) == 4
                and all(map(math.isfinite, logits))
                and v["prediction"] == "ABCD"[logits.index(max(logits))]
                and 0 < v["past_tokens"] == SMALL + v["restored"] - v["removed"] <= CAP
                and 0 <= v["answer_ms"] < math.inf
                and 0
                <= v["after"]
                == v["before"] + v["added"] - v["lost"]
                <= v["evidence_tokens"]
            ):
                raise ValueError(f"Invalid counts or logits {k}")
        for s in "DR":
            if (
                m[s + "0"]["view_hash"] != digest(d["hot"][s])
                or m[s + "full"]["removed"]
                or m[s + "full"]["restored"] > 8448
            ):
                raise ValueError("Incorrect baseline or union")
            if online:
                v = m[s + "self"]
                blocks = r["own"][s]["blocks"]
                if not (
                    len(set(blocks)) == len(blocks) == 96
                    and 0 <= min(blocks) <= max(blocks) < g["at"] // 2
                    and v["removed"] == 0
                    and 0 <= v["restored"] <= 8448
                    and v["answer_ms"] <= v["query_ms"] < math.inf
                ):
                    raise ValueError("Bad self retrieval")
            if len({m[k]["view_hash"] for k in CUBE if k[-1] == s}) != 1:
                raise ValueError("Changed mask during intervention")
        if cfg["study"] == STUDY:
            check_views(r, resident, clock, d["kv_row_bytes"], online)
        sizes = {m[k]["past_tokens"] for k in CUBE}
        if (
            sizes != {min(m[s + "full"]["past_tokens"] for s in "DR")}
            or m["Dcommon"]["view_hash"] != m["Rcommon"]["view_hash"]
        ):
            raise ValueError("Mismatched row counts or common control")


def report(root):
    cfg = json.loads((root / "manifest.json").read_text())
    if cfg["study"] not in (STUDY, LEGACY):
        raise ValueError("Expected P1-3A")
    videos = []
    for g in cfg["groups"]:
        path = root / "videos" / (g["video"] + ".json")
        if path.exists():
            d = json.loads(path.read_text())
            validate(d, cfg, g)
            videos.append(d)
    if not videos:
        print("尚无已完成视频")
        return
    complete = len(videos) == len(cfg["groups"])
    rows = [r for d in videos for r in d["records"]]
    seed = cfg["seed"]
    lines = [
        f"P1-3A 视频 {len(videos)}/{len(cfg['groups'])} 题 {len(rows)} seed={seed} · D=DeltaS R=Recent · pp [视频配对95%区间] 正/负题数",
        f"峰值GPU {max(d['peak_bytes'] for d in videos) / 2**30:.2f}GiB 单流CPU归档 {max(d['stats'][s]['archive'] for s in 'DR' for d in videos) / 2**30:.2f}GiB",
        "0=自身驻留 full=固定W90目标追加 common=共同驻留行与固定目标并集 self=各自检索",
        "三字母依次为 KV来源、GDN及卷积来源、驻留行选择。三字母分支同题等长。",
    ]
    effects = {}

    def pair(a, b):
        c = delta(rows, [b], [a], seed)
        effects[a + "->" + b] = c
        lines.append(f"{a}→{b} {describe(c)}")

    basic(rows, seed, lines, effects)
    if cfg["online"]:
        for s in "DR":
            values = [r["modes"][s + "self"] for r in rows]
            hits = mean(v["added"] > 0 for v in values)
            times = latency([v["query_ms"] for v in values])
            drift = sum(
                v["probe"] != r["modes"][s + "0"]["prediction"]
                for v, r in zip(values, rows, strict=True)
            )
            lines.append(
                f"{s}self 正确{sum(correct(r, s + 'self') for r in rows)} 准确率{100 * mean(correct(r, s + 'self') for r in rows):.2f}% 标注新命中{100 * hits:.2f}% 含检索P50/P95 {times[0]:.1f}/{times[1]:.1f}ms 探测改选{drift}"
            )
        lines.append(
            f"两路自身Top96块/目标行重合 {100 * mean(r['block_overlap'] for r in rows):.2f}%/{100 * mean(r['target_overlap'] for r in rows):.2f}%"
        )
        pair("Dself", "Rself")
        pair("Dfull", "Dself")
        pair("Rfull", "Rself")
        effects["retrieval"] = delta(rows, ["Rself", "Dfull"], ["Dself", "Rfull"], seed)
        lines.append("改为自身检索后 R−D 差值变化 " + describe(effects["retrieval"]))
    metrics = {}
    if cfg["study"] == STUDY:
        units = {d["kv_row_bytes"] for d in videos}
        if len(units) != 1:
            raise ValueError("KV geometry changed between videos")
        metrics = summarize_views(
            rows, seed, cfg["online"], units.pop(), lines, effects, pair
        )
    lines.append(
        "等长对照准确率% "
        + " ".join(f"{k}={100 * mean(correct(r, k) for r in rows):.2f}" for k in CUBE)
    )
    lines.append(
        f"平均行数 Dfull/Rfull/等长/共同 {mean(r['modes']['Dfull']['past_tokens'] for r in rows):.1f}/{mean(r['modes']['Rfull']['past_tokens'] for r in rows):.1f}/{mean(r['modes']['DDD']['past_tokens'] for r in rows):.1f}/{mean(r['modes']['Dcommon']['past_tokens'] for r in rows):.1f}"
    )
    pair("DDD", "RRR")
    for s in "DR":
        pair(s + "full", s * 3)
        pair(s + "common", s + s + "D")
        pair(s + "common", s + s + "R")
        pair(s + s + "D", s + s + "R")
    lines.append("等长 RRR−DDD 按六种替换顺序平均分解，三项之和等于总差值")
    for j, label in enumerate(("KV内容", "GDN及卷积", "驻留行选择")):
        effects[label] = shapley(rows, j, seed)
        lines.append(label + " " + describe(effects[label]))
    lines.append(
        "混合状态仅做干预诊断。分解按约定分配交互作用。区间按视频重采样4000次，未校正多重比较。"
    )
    save(
        root,
        "report" if complete else "partial",
        lines,
        {
            "complete": complete,
            "effects": effects,
            "questions": len(rows),
            "views": metrics,
        },
    )
