"""Run video-free controls for OVO-S and LVBench on the existing local data."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ovos_study_report import WINDOWS, atomic, validate

from repro.quality import compare

LETTERS = "ABCD"


def study(root):
    """Read the old checkpoints without running any model or modifying the study."""
    cfg = json.loads((root / "manifest.json").read_text())
    if cfg.get("study") != "ovos-deltas-v1" or not cfg.get("ids"):
        raise ValueError("Expected an OVO-S DeltaS study")
    windows = {}
    for budget, window in sorted(WINDOWS.items()):
        rows = []
        for i, ids in enumerate(cfg["ids"]):
            data = json.loads((root / f"w{window}/{i:04d}.json").read_text())
            validate(data, ids, budget)
            rows.extend(data["records"])
        index = {r["question_id"]: r for r in rows}
        if not rows or len(index) != len(rows):
            raise ValueError("Empty or duplicate questions")
        windows[window] = index
    fields = ("video", "at", "prompt", "options", "answer", "evidence")
    for index in windows.values():
        for qid, ref in windows[11].items():
            if any(index[qid][f] != ref[f] for f in fields):
                raise ValueError(f"Inconsistent OVO-S question {qid}")
    return cfg, windows


def correct(row, mode):
    return row["modes"][mode]["prediction"] == row["answer"]


def audit(windows):
    """Stratify the observed K=3 changes. A temporal overlap is not a causal label."""
    rows = list(windows[11].values())
    counts = dict(sorted(Counter(r["options"] for r in rows).items()))
    lines = [
        (
            f"OVO-S {len(rows)}题 {len({r['video'] for r in rows})}视频 选项数→题量 {counts} "
            f"均匀随机期望 {100 * mean(1 / r['options'] for r in rows):.2f}%"
        ),
        "各组准确率%  R=Recent D=DeltaS E=D+Event O=D+标注换入",
        "D→E 赢/输按 E 计。新增指换回至少一行标注区间 KV。",
    ]
    for window, index in windows.items():
        group = list(index.values())
        for n in [None, *counts]:
            part = [r for r in group if n is None or r["options"] == n]
            accs = " ".join(
                f"{100 * mean(correct(r, m) for r in part):.2f}"
                for m in ("recent", "deltas", "deltas_event", "deltas_oracle")
            )
            lines.append(
                f"W{window} {str(n) + '选1' if n else '全体'} n={len(part)} R/D/E/O {accs}"
            )

        def changes(part):
            diff = [
                int(correct(r, "deltas_event")) - int(correct(r, "deltas"))
                for r in part
            ]
            return f"{len(part)}题 赢/输={diff.count(1)}/{diff.count(-1)}"

        hits = [r for r in group if r["modes"]["deltas_event"]["added"]]
        misses = [r for r in group if not r["modes"]["deltas_event"]["added"]]
        lost = [r for r in group if r["modes"]["deltas_event"]["lost"]]
        upper = mean(correct(r, "deltas") or correct(r, "deltas_event") for r in group)
        lines.append(
            f"  新增 {changes(hits)}，无新增 {changes(misses)}，有移出 {changes(lost)}，D/E事后上限 {100 * upper:.2f}%"
        )
    lines.append(
        "移出组与前两组可重叠。上限事后逐题选 D 或 E，仅衡量拒绝原版换入的空间。"
    )
    return lines


def choices(row):
    """Preserve original wording and delimiters, changing only the positions of options."""
    n = row["options"]
    stem, *lines, instruction = row["prompt"].rsplit("\n", n + 1)
    if n not in (2, 3, 4) or len(lines) != n or row["answer"] not in list(LETTERS[:n]):
        raise ValueError(f"Invalid choices for {row['question_id']}")
    labels = [f"({c}) " if lines[0].startswith("(") else f"{c}. " for c in LETTERS[:n]]
    if any(
        not line.startswith(label) for label, line in zip(labels, lines, strict=True)
    ):
        raise ValueError(f"Unexpected option format for {row['question_id']}")
    values = [line[len(label) :] for label, line in zip(labels, lines, strict=True)]
    if not all(s.strip() for s in values):
        raise ValueError("Empty option")
    return stem, labels, values, instruction


def rotations(row):
    stem, labels, values, instruction = choices(row)
    n = len(values)
    for k in range(n):
        order = [(i + k) % n for i in range(n)]
        rotated = [label + values[i] for label, i in zip(labels, order, strict=True)]
        yield (
            "\n".join([stem, *rotated, instruction]),
            "".join(LETTERS[i] for i in order),
        )


def probe(row, predict):
    # Every rotation sees the same empty visual context. Translate its output
    # back to an original option ID before comparing across permutations.
    values = [s.strip() for s in choices(row)[2]]
    gold = row["answer"]
    runs = []
    for prompt, order in rotations(row):
        output = predict(prompt, len(order))
        slot = output["prediction"]
        original = order[LETTERS.index(slot)]
        runs.append(
            {
                "order": order,
                "slot": slot,
                "original": original,
                "logits": output["logits"],
            }
        )
    return {
        "question_id": row["question_id"],
        "video": row["video"],
        "answer": gold,
        "duplicate": len(set(values)) < len(values),
        "ambiguous_gold": values.count(values[LETTERS.index(gold)]) > 1,
        "runs": runs,
    }


def text_report(records):
    clean = [r for r in records if not r["duplicate"]]
    ambiguous = [r["question_id"] for r in records if r["ambiguous_gold"]]
    lines = [
        f"纯文本 {len(records)}题 选项重复 {len(records) - len(clean)}题 标准答案文字重复 {ambiguous}",
        "逐题等权，单位%  原序正确 / 各顺序平均正确 / 每次都正确 / 始终选同一原选项 / 始终选同一字母",
    ]
    groups = [("全部", records)]
    if len(clean) < len(records):
        groups.append(("选项互异", clean))
    counts = sorted({len(r["runs"]) for r in clean})
    if len(counts) > 1:
        groups.extend(
            (f"{n}选1", [r for r in clean if len(r["runs"]) == n]) for n in counts
        )
    for label, subset in groups:
        if not subset:
            continue
        stats = []
        for r in subset:
            runs = r["runs"]
            hits = [x["original"] == r["answer"] for x in runs]
            stats.append(
                (
                    hits[0],
                    mean(hits),
                    all(hits),
                    len({x["original"] for x in runs}) == 1,
                    len({x["slot"] for x in runs}) == 1,
                )
            )
        numbers = " ".join(f"{100 * mean(col):.2f}" for col in zip(*stats, strict=True))
        lines.append(f"{label} n={len(subset)} {numbers}")
    lines.append("每个选项轮流出现在每个位置各一次。重复选项按原编号计。")
    return lines


def paired(windows, records, seed):
    lookup = {r["question_id"]: r["runs"][0]["original"] for r in records}
    lines = ["原序纯文本→视频分支 Δpp [按视频聚类95%区间] 视频分支独赢/独输题数"]
    for w, index in windows.items():
        rows = [
            dict(r, modes={**r["modes"], "text": {"prediction": lookup[key]}})
            for key, r in index.items()
        ]
        fields = []
        for label, mode in (("R", "recent"), ("D", "deltas"), ("E", "deltas_event")):
            test = compare(rows, "text", mode, seed)
            ci = test["paired_video_bootstrap_95pct"]
            bounds = f"[{ci[0]:+.1f},{ci[1]:+.1f}]" if ci else ""
            fields.append(
                f"{label} {test['delta_points']:+.2f}{bounds} {test['only_candidate_correct']}/{test['only_baseline_correct']}"
            )
        lines.append(f"W{w} " + "  ".join(fields))
    lines.append("Recent 仍保留历史 GDN，差值不能归因于最后几帧。")
    return lines


def evaluate(model_path, rows):
    import torch
    from deltas_stream import load
    from history_memory import Experiment

    from repro.run import positions

    with torch.inference_mode():
        net, tok, _ = load(model_path)
        ids = tok.encode("<|im_start|>user\n", return_tensors="pt").to(net.device)
        prefix = net.get_input_embeddings()(ids), positions(ids, 0)
        # Use the exact same empty-video reset and chat template as LVBench.
        args = SimpleNamespace(budgets=[2048], short=2048, topk=3, seed=7)
        exp = Experiment(net, tok, prefix, 182, args)
        labels = exp.labels

        def predict(prompt, n):
            exp.labels = labels[:n]
            return exp.reset([], prompt)

        results = []
        for i, row in enumerate(rows, 1):
            results.append(probe(row, predict))
            if i % 25 == 0 or i == len(rows):
                print(f"  Text only {i}/{len(rows)}", flush=True)
        return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("audit", "ovos", "lvbench"), nargs="?", default="ovos"
    )
    p.add_argument("--study", type=Path, default=Path("results/ovos-deltas"))
    p.add_argument(
        "--dataset",
        type=Path,
        default=os.getenv("LVBENCH_DIR", str(Path.home() / "jiasu/LVBench")),
    )
    p.add_argument("--model", default=os.getenv("MODEL_DIR"))
    p.add_argument("--out", type=Path, default=Path("results/memory-probe"))
    args = p.parse_args()
    if args.action == "lvbench":
        from lvbench import questions

        rows = [r for group in questions(args.dataset) for r in group]
        lines = ["LVBench 纯文本对照"]
        model = args.model or str(Path.home() / "HERMES/models/Qwen3.5-4B")
    else:
        cfg, windows = study(args.study)
        rows = list(windows[11].values())
        lines = audit(windows)
        model = args.model or cfg.get("model")
        if (
            args.action == "ovos"
            and Path(model).resolve() != Path(cfg["model"]).resolve()
        ):
            raise ValueError(
                "For paired predictions use the same model as the OVO-S study."
            )
    args.out.mkdir(exist_ok=True, parents=True)
    if args.action != "audit":
        print(
            f"{args.action} · {len(rows)} questions · {sum(r['options'] for r in rows)} prompts · {model}"
        )
        records = evaluate(model, rows)
        lines.extend(text_report(records))
        if args.action == "ovos":
            lines.extend(paired(windows, records, cfg["seed"]))
        data = {"model": model, "source": args.action, "records": records}
        atomic(
            args.out / f"{args.action}.json",
            json.dumps(data, ensure_ascii=False, allow_nan=False),
        )
    text = "\n".join(lines) + "\n"
    atomic(args.out / f"{args.action}.txt", text)
    print(text, end="")


if __name__ == "__main__":
    main()
