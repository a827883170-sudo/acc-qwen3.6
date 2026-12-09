"""Offline analysis of paired StreamingBench predictions, including older JSONL files."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(records, baseline, candidate, seed):
    clusters = {}
    gains = losses = changed = 0
    examples = []
    for row in records:
        a = row["modes"][baseline]
        b = row["modes"][candidate]
        gain = int(b["prediction"] == row["answer"]) - int(a["prediction"] == row["answer"])
        cluster = clusters.setdefault(row["video"], [0, 0])
        cluster[0] += gain
        cluster[1] += 1
        gains += gain > 0
        losses += gain < 0
        if a["prediction"] != b["prediction"]:
            changed += 1
            examples.append(dict(question_id=row["question_id"], gold=row["answer"],
                                 expired=row["expired"], window=row["window"],
                                 predictions=[a["prediction"], b["prediction"]],
                                 top_two_margins=[m.get("top_two_logit_margin") for m in (a,b)]))
    # Resample entire videos; keep each selected video's questions together.
    data = np.asarray(list(clusters.values()))
    ci = None
    if len(data) >= 2:
        rng = np.random.default_rng(seed)
        boot = []
        for _ in range(20):
            draws = rng.integers(len(data), size=(100, len(data)))
            totals = data[draws].sum(axis=1)
            boot.extend(100 * totals[:, 0] / totals[:, 1])
        ci = np.quantile(boot, [.025, .975]).tolist()
    return dict(questions=len(records), videos=len(data), changed_choices=changed,
                only_candidate_correct=gains, only_baseline_correct=losses,
                delta_points=100*(gains-losses)/len(records), paired_video_bootstrap_95pct=ci,
                disagreements=examples)


def paired_report(records, seed=7):
    if not records or len({r["question_id"] for r in records}) != len(records):
        raise ValueError("Expected nonempty records with unique question IDs")
    return {f"{a}_to_{b}": compare(records, a, b, seed)
            for a,b in (("carry","tree"), ("scan","tree"), ("tree","tree_fill"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="+")
    args = parser.parse_args()
    from .benchmark import summarize, paired_expiry_results
    records, reports = [], []
    for path in args.input:
        with path.open() as src:
            rows = [json.loads(line) for line in src if line.strip()]
        if not rows or "summary" not in rows[-1]:
            parser.error(f"Incomplete run: {path}")
        report = rows.pop()
        if len(rows) != report["summary"]["tree"]["questions"]:
            parser.error(f"Question count mismatch: {path}")
        records.extend(rows)
        reports.append(report)
    first = reports[0]
    if len(reports) > 1 or first.get("shards", 1) > 1:
        keys = ("shards", "selection_count", "selection_hash", "window", "model")
        if not all(k in first for k in keys) or any(any(r.get(k) != first[k] for k in keys) for r in reports):
            parser.error("Shard configuration mismatch")
        if sorted(r["shard"] for r in reports) != list(range(first["shards"])) or len(records) != first["selection_count"]:
            parser.error("Missing or repeated shards")
    print(json.dumps(dict(summary=summarize(records), paired=paired_report(records),
                          expiry_bins=paired_expiry_results(records)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
