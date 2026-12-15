"""Fetch the pinned OVO-S-Bench L2 cold-evidence subset and verify the media."""

import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections import defaultdict

REPO = "JoeLeelyf/OVO-S-Bench"
BASE = f"https://modelscope.cn/datasets/{REPO}/resolve/master/"
TREE = (
    f"https://modelscope.cn/api/v1/datasets/{REPO}/repo/tree"
    "?Revision=master&Root=&Recursive=True&PageNumber=1&PageSize=500"
)
PARQUET = "ovo_s_bench.parquet"
ANNOTATION = [
    37183375,
    "a0f9cb712a92dadeb77b7437352205c19014e340ccacebc08cb5569314ca5875",
]
# Hash of the sorted {video_path: [size, sha256]} mapping for the 57 selected videos.
INDEX_SHA = "ffd62ef551202d08ae9f647c7397944cace7af52cb95bc3faa32394b633ca5c7"
CURL = [
    "curl",
    "-fsSL",
    "--http1.1",
    "--retry",
    "4",
    "--connect-timeout",
    "30",
    "--speed-limit",
    "1024",
    "--speed-time",
    "120",
]


def verify(path, spec):
    size, digest = spec
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"{path}: missing or wrong size (expected {size} bytes)")
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(
            f"{path}: SHA256 mismatch. Move the bad file aside and retry download."
        )


def fetch(root, name, spec, download):
    path = root / name
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        stalls = 0
        while True:
            start = tmp.stat().st_size if tmp.exists() else 0
            if start >= spec[0]:
                break
            progress = ["--no-silent", "--progress-bar"] if sys.stderr.isatty() else []
            args = [*CURL, *progress, "-o", str(tmp), BASE + name]
            result = subprocess.run([*args, "-C", "-"], check=False)
            if result.returncode == 33:  # some mirrors ignore a range request
                result = subprocess.run(args, check=False)
            if result.returncode not in (0, 18, 28, 35, 52, 55, 56, 92):
                result.check_returncode()
            stop = tmp.stat().st_size if tmp.exists() else 0
            if stop >= spec[0]:
                break
            # Large files may be interrupted many times by a proxy with a hard time limit.
            stalls = 0 if stop > start else stalls + 1
            if stalls >= 5:
                raise RuntimeError(
                    f"No download progress on {name}. Rerun to resume {tmp}"
                )
            print(f"Resuming {name} at {stop}/{spec[0]} bytes", flush=True)
            time.sleep(2**stalls)
        verify(tmp, spec)
        tmp.replace(path)
    else:
        verify(path, spec)
    return path


def questions(annotations):
    groups = defaultdict(list)
    seen = set()
    for row in annotations:
        if row["level"] != 2:
            continue
        path = row["video_path"]
        if not re.fullmatch(r"[\w-]+/[\w.-]+\.mp4", path):
            raise ValueError(f"Unexpected source path {path}")
        fields = zip(
            row["query_times"], row["evidence_times"], row["answers"], strict=True
        )
        for i, (q, (start, end), answer) in enumerate(fields):
            gap = round(q - end, 6)
            if gap <= 11:
                continue
            qid = f"{row['id']}_q{i}"
            options = row["options"]
            letters = "".join(x[0] for x in options)
            if (
                qid in seen
                or not 0 <= start <= end < q
                or letters not in ("AB", "ABC", "ABCD")
                or answer not in list(letters)
            ):
                raise ValueError(f"Invalid or duplicate L2 cold query {qid}")
            seen.add(qid)
            stem = row["question"].strip()
            prompt = "\n".join(
                [
                    stem,
                    *(f"{k}. {s}" for k, s in options),
                    "Answer with one letter (" + ", ".join(letters) + ").",
                ]
            )
            groups[path].append(
                {
                    "question_id": qid,
                    "video": path,
                    "task": row["task_type_name"],
                    "query_time": q,
                    "at": math.floor(q),
                    "evidence": [start, end],
                    "gap": gap,
                    "stem": stem,
                    "prompt": prompt,
                    "options": len(options),
                    "answer": answer,
                }
            )
    return groups


def index(root, groups, online):
    cache = root / "ovos-l2-files.json"
    if cache.exists():
        files = json.loads(cache.read_text())
    elif online:
        listing = json.loads(subprocess.check_output([*CURL, TREE]))["Data"]["Files"]
        entries = {r["Path"]: r for r in listing}
        files = {
            p: [entries["videos/" + p][k] for k in ("Size", "Sha256")] for p in groups
        }
    else:
        raise FileNotFoundError(
            "Run download once to cache the ModelScope file hashes."
        )
    encoded = json.dumps(files, sort_keys=True)
    if (
        set(files) != set(groups)
        or hashlib.sha256(encoded.encode()).hexdigest() != INDEX_SHA
    ):
        raise ValueError("Media inventory differs from the pinned OVO-S-Bench release")
    if not cache.exists():
        temp = cache.with_suffix(".tmp")
        temp.write_text(encoded)
        temp.replace(cache)
    return files


def prepare(args):
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise SystemExit(
            "Install the annotation reader with python -m pip install pyarrow"
        ) from error
    download = args.action in ("download", "all")
    online = args.action == "plan" or download
    root = args.dataset
    parquet = fetch(root, PARQUET, ANNOTATION, online)
    groups = questions(pq.read_table(parquet, filters=[("level", "=", 2)]).to_pylist())
    files = index(root, groups, online)
    selected = []
    for path in sorted(groups, key=lambda p: (files[p][0], p)):
        rows = [r for r in groups[path] if r["gap"] > args.min_gap]
        if rows:
            selected.append(sorted(rows, key=lambda r: (r["at"], r["question_id"])))
    if (
        not selected
        or args.videos is not None
        and not 1 <= args.videos <= len(selected)
    ):
        raise ValueError(f"Invalid selection ({len(selected)} videos available)")
    selected = selected[: args.videos]
    paths = [g[0]["video"] for g in selected]
    size = sum(files[p][0] for p in paths)
    print(
        f"L2 gap>{args.min_gap}s  {len(selected)} videos, {sum(map(len, selected))} queries, "
        f"{sum(r['gap'] > 90 for g in selected for r in g)} beyond 90s, {size / 2**30:.3f} GiB "
        f"video, {sum(g[-1]['at'] for g in selected)} sampled frames",
        flush=True,
    )
    if args.action != "plan":
        for i, path in enumerate(paths, 1):
            if download or i == 1 or i % 10 == 0:
                print(
                    f"[{i}/{len(paths)}] {path} ({files[path][0] / 2**20:.1f} MiB)",
                    flush=True,
                )
            fetch(root, "videos/" + path, files[path], download)
        print("Verified annotations and video SHA256.", flush=True)
    return selected
