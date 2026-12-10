#!/usr/bin/env python3
"""Print a read-only snapshot of completed full_stream checkpoints."""
import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def percentiles(values):
    ordered = sorted(values)
    if not ordered:
        return None, None
    return statistics.median(ordered), ordered[math.ceil(.95 * len(ordered)) - 1]


def summarize(window, split, sessions, modes):
    records = [row for session in sessions for row in session["records"]]
    proactive = split.startswith("Proactive_Output")
    for mode in modes:
        answers = [row["modes"][mode] for row in records]
        if proactive:
            wins = [a["timing_error_s"] is not None and abs(a["timing_error_s"]) <= 4 for a in answers]
            kl = None
        else:
            wins = [a["prediction"] == r["answer"] for a, r in zip(answers, records)]
            kl = statistics.mean(a["kl"] for a in answers)
        query = percentiles([t for a in answers for t in a["query_ms"]])
        perf = [s["performance"][mode] for s in sessions]
        blocks = [t for p in perf for t in p["eviction_block_ms"]]
        ingest = percentiles(blocks)
        peak = max((p["peak_bytes"] for p in perf if p["peak_bytes"] is not None), default=None)
        yield {"W": window, "split": split, "mode": mode, "videos": len({r["video"] for r in records}),
               "questions": len(records), "correct": sum(wins), "score_pct": 100*sum(wins)/len(wins),
               "mean_KL": kl, "query_p50_ms": query[0], "query_p95_ms": query[1],
               "evictions": len(blocks), "block_p50_ms": ingest[0], "block_p95_ms": ingest[1],
               "peak_GiB": None if peak is None else peak/2**30,
               "replay_s": sum(p["total_ms"] for p in perf)/1000}


def snapshot(root):
    manifest = json.loads((root/"manifest.json").read_text())
    modes = manifest["modes"]
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')}  {root}", file=sys.stderr)
    log = root/"run.log"
    if log.exists():
        with log.open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell()-16384))
            lines = f.read().decode(errors="replace").splitlines()
        if lines:
            print("最新日志:", lines[-1], file=sys.stderr)
    for window in manifest["windows"]:
        by_split = defaultdict(list)
        seen = set()
        directory = root/f"w{window}"
        files = sorted(p for p in directory.glob("*.json") if re.fullmatch(r"\d+-\d+\.json", p.name))
        for path in files:
            try:
                session = json.loads(path.read_text())
                records = session["records"]
                split = records[0]["split"]
                if set(session["performance"]) != set(modes):
                    raise ValueError("performance modes mismatch")
                for row in records:
                    key = split, row["question_id"]
                    if (key in seen or row["window"] != window or row["split"] != split
                            or set(row["modes"]) != set(modes)):
                        raise ValueError(f"Inconsistent or duplicate record {key}")
                    seen.add(key)
                by_split[split].append(session)
            except (ValueError, KeyError, IndexError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
        print(f"W={window}: {len(files)} 个已完成检查点，{len(seen)} 条已落盘题目记录", file=sys.stderr)
        for split, sessions in by_split.items():
            yield from summarize(window, split, sessions, modes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="run directory containing manifest.json and w*/")
    parser.add_argument("--csv", action="store_true", help="write CSV to stdout")
    args = parser.parse_args()
    try:
        rows = list(snapshot(args.root))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    if not rows:
        print("等待第一个完整检查点。", file=sys.stderr)
        return
    keys = list(rows[0])
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
        return
    for window, split in dict.fromkeys((r["W"],r["split"]) for r in rows):
        subset = [r for r in rows if (r["W"],r["split"]) == (window,split)]
        metric = "4 秒内触发率" if split.startswith("Proactive_Output") else "选择题准确率"
        print(f"\nW={window}  {split}  {subset[0]['videos']} 个视频  {metric}")
        cols = keys[2:3]+keys[4:]
        cells = [[f"{v:.4g}" if isinstance(v,float) else ("—" if v is None else str(v))
                  for v in (r[k] for k in cols)] for r in subset]
        widths = [max(map(len,column)) for column in zip(cols,*cells)]
        for line in [cols,*cells]:
            print("  ".join(v.rjust(w) for v,w in zip(line,widths)))


if __name__ == "__main__":
    main()
