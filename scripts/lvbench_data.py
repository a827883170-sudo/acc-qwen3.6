"""Prepare the fixed LVBench 846-question subset on Linux without GPU dependencies."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
import zlib
from pathlib import Path

ANNOTATION = "zai-org/LVBench/resolve/0caedb92002cc268bad486449e551c76f0485670/video_info.meta.jsonl"
META_SHA = "a3042f766f568d457e2a91a30cdcf32a886c5421226eefa98a006ffaae038d8f"
MEDIA = (
    "lmms-eval/LVBench/resolve/a2ee023e44e4bc39c5f66442d63fee365370b4de/video_chunks"
)
# SHA-256 of the previous CSV's sorted key,uid pairs (one per line).
IDS_SHA = "570c37aaa15cd96504db3813f2248fd926495285530f60ae001671c0c7705977"
OUTPUT_HASHES = {
    "lvbench-846.csv": "45421d5ec937e6ab516a9597d3ae193381921636a1e49d33b8f115b1d636d41a",
    "lvbench-846.jsonl": "911849329344f2d493206f5c56f8f22ef7e7b2b40290bdde864a57dd8642a917",
}
GIB = 1 << 30
BUFFER = 4 << 20


def subset(raw):
    """Select by declared duration, not by a decoder-dependent frame count."""
    if hashlib.sha256(raw).hexdigest() != META_SHA:
        raise ValueError("Unexpected LVBench annotation SHA-256. Check HF_ENDPOINT.")
    rows = select_rows(raw)
    ids = "".join(f"{r['key']},{r['uid']}\n" for r in rows)
    if len(rows) != 846 or hashlib.sha256(ids.encode()).hexdigest() != IDS_SHA:
        raise ValueError("Selected IDs differ from lvbench-846.csv")
    return rows


def select_rows(raw):
    rows = []
    for line in raw.splitlines():
        record = json.loads(line)
        key = record["key"]
        duration = record["video_info"]["duration_minutes"] * 60
        at = int(duration)
        for q in record["qa"]:
            match = re.fullmatch(r"(\d+):(\d+)-(\d+):(\d+)", q["time_reference"])
            if not match:
                continue
            a, b, c, d = map(int, match.groups())
            start, end = a * 60 + b, c * 60 + d
            if max(b, d) >= 60 or not 1 <= end - start <= 60 or at - end <= 90:
                continue
            rows.append(
                {
                    "key": key,
                    "uid": str(q["uid"]),
                    "video_duration_meta_s": round(duration, 4),
                    "query_full_seconds": at,
                    "ref_start_s": start,
                    "ref_end_s": end,
                    "ref_duration_s": end - start,
                    "gap_to_full_seconds_s": at - end,
                    "reference_class": "short",
                    "question_type": "|".join(q["question_type"]),
                    "video": key + ".mp4",
                    "question": q["question"],
                    "answer": q["answer"],
                    "time_reference": q["time_reference"],
                }
            )
    rows.sort(key=lambda x: (x["key"], int(x["uid"])))
    return rows


def annotation_files(rows):
    output = io.StringIO(newline="")
    columns = [
        k for k in rows[0] if k not in {"video", "question", "answer", "time_reference"}
    ]
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    records = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return {
        "lvbench-846.csv": output.getvalue().encode("utf-8-sig"),
        "lvbench-846.jsonl": records.encode("utf-8"),
    }


def curl():
    return [
        "curl",
        "-q",
        "--fail",
        "--location",
        "--show-error",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "1024",
        "--speed-time",
        "120",
    ]


def annotations(root, endpoint, names, check):
    folder = root / "annotations"
    if check or all((folder / name).is_file() for name in OUTPUT_HASHES):
        for name, expected in OUTPUT_HASHES.items():
            path = folder / name
            if sha256(path) != expected:
                raise ValueError(
                    f"Unexpected contents in {path}. Move aside and rerun."
                )
        rows = [
            json.loads(line)
            for line in (folder / "lvbench-846.jsonl").read_bytes().splitlines()
        ]
    else:
        raw = subprocess.check_output(
            [*curl(), "--silent", "--retry", "4", f"{endpoint}/datasets/{ANNOTATION}"]
        )
        rows = subset(raw)
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in annotation_files(rows).items():
            path = folder / name
            if hashlib.sha256(data).hexdigest() != OUTPUT_HASHES[name]:
                raise ValueError(f"Unexpected annotation data for {name}")
            if path.exists() and path.read_bytes() != data:
                raise ValueError(
                    f"Unexpected contents in {path}. Move aside and rerun."
                )
            if not path.exists():
                tmp = path.with_name("." + name + ".part")
                tmp.write_bytes(data)
                tmp.replace(path)
    if {r["video"] for r in rows} != names or len(rows) != 846:
        raise ValueError("Annotation/video mismatch")
    print(
        "Verified annotations for 846 questions across 103 videos (765 gaps over 600 s)."
    )


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(BUFFER), b""):
            h.update(buf)
    return h.hexdigest()


def fetch(path, spec, url):
    """Reuse a partial archive, refreshing the signed redirect on each retry."""
    size = spec["size"]
    stalls = 0
    restart = False
    while True:
        offset = path.stat().st_size if path.exists() else 0
        if offset >= size:
            if offset == size and sha256(path) == spec["sha256"]:
                return
            if restart:
                raise ValueError(
                    f"Bad SHA-256 for {path}. Check HF_ENDPOINT and retry."
                )
            print(f"Discarding damaged temporary archive {path.name} and retrying")
            path.unlink()
            restart = True
            continue
        print(f"Downloading {path.name} from {offset / GIB:.2f}/{size / GIB:.2f} GiB")
        args = [
            *curl(),
            "--progress-bar" if sys.stderr.isatty() else "--silent",
            "--output",
            str(path),
        ]
        if offset:
            args.extend(["--continue-at", "-"])
        status = subprocess.run([*args, url], check=False).returncode
        if status == 33 and offset and not restart:
            print("Server refused Range. Restarting this temporary archive.")
            path.unlink()
            restart = True
            continue
        if status not in (0, 18, 22, 28, 35, 52, 55, 56, 92):
            raise RuntimeError(f"curl exited {status} downloading {url}")
        new_size = path.stat().st_size if path.exists() else 0
        if new_size >= size:
            continue
        stalls = 0 if new_size > offset else stalls + 1
        if stalls >= 5:
            raise RuntimeError(f"Download stalled on {url}. Rerun to resume.")
        time.sleep(2**stalls)


def existing_ok(path, expected):
    if not path.exists():
        return False
    if path.is_file() and path.stat().st_size == expected[0]:
        crc = 0
        with path.open("rb") as stream:
            for buf in iter(lambda: stream.read(BUFFER), b""):
                crc = zlib.crc32(buf, crc)
        if f"{crc:08x}" == expected[1]:
            return True
    raise ValueError(
        f"Existing video differs from pinned media: {path}. Move aside and rerun."
    )


def extract(archive, folder, files, missing):
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(files):
            raise ValueError(f"Unexpected ZIP members in {archive}")
        for name in missing:
            info = z.getinfo(name)
            if [info.file_size, f"{info.CRC:08x}"] != files[name]:
                raise ValueError(f"Unexpected ZIP metadata for {name}")
            print(f"  Extracting {name} ({info.file_size / GIB:.2f} GiB)")
            # Read to EOF so ZipExtFile checks the member CRC before publication.
            tmp = folder / ("." + name + ".part")
            try:
                with z.open(info) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, BUFFER)
                    if dst.tell() != info.file_size:
                        raise ValueError(f"Truncated ZIP member {name}")
                tmp.replace(folder / name)
            finally:
                tmp.unlink(missing_ok=True)


def prepare(root, specs, endpoint, check):
    names = [name for item in specs for name in item["files"]]
    if (
        len(set(names)) != 103
        or len(names) != 103
        or any(not re.fullmatch(r"[A-Za-z0-9_-]{11}\.mp4", n) for n in names)
        or any(
            not re.fullmatch(r"videos_chunk_\d{3}\.zip", item["name"]) for item in specs
        )
    ):
        raise ValueError("Invalid LVBench media manifest")
    folder = root / "videos"
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
    annotations(root, endpoint, set(names), check)
    count = 0
    for i, item in enumerate(specs, 1):
        files = item["files"]
        name = item["name"]
        print(f"[{i}/{len(specs)}] {name} · verifying {len(files)} video(s)")
        missing = [n for n in files if not existing_ok(folder / n, files[n])]
        part = root / ".lvbench-cache" / (name + ".part")
        if missing:
            if check:
                raise ValueError(f"Missing videos: {missing}")
            part.parent.mkdir(exist_ok=True)
            offset = part.stat().st_size if part.exists() else 0
            required = sum(files[n][0] for n in missing) + max(0, item["size"] - offset)
            if shutil.disk_usage(root).free < required:
                raise RuntimeError(
                    f"{root} needs {required / GIB:.2f} GiB free for {name}"
                )
            fetch(part, item, f"{endpoint}/datasets/{MEDIA}/{name}")
            extract(part, folder, files, missing)
        if not check:
            part.unlink(missing_ok=True)
        count += len(files)
        print(f"  Verified {count}/{len(names)} videos")
    print(f"Ready: {count} videos, 846 questions in {root}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        type=Path,
        default=os.environ.get("LVBENCH_DIR", str(Path.home() / "jiasu" / "LVBench")),
    )
    p.add_argument(
        "--check", action="store_true", help="Verify local files without network"
    )
    p.add_argument(
        "--annotations-only", action="store_true", help="Prepare the 846 questions only"
    )
    args = p.parse_args()
    specs = json.loads(Path(__file__).with_name("lvbench_archives.json").read_text())
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    root = args.dataset.expanduser().resolve()
    print(f"LVBench 846 · {root}")
    if not args.check:
        root.mkdir(parents=True, exist_ok=True)
    # Prevent two processes from appending to the same .part file.
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.annotations_only:
            annotations(
                root, endpoint, {n for item in specs for n in item["files"]}, args.check
            )
        else:
            prepare(root, specs, endpoint, args.check)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        zipfile.BadZipFile,
    ) as exc:
        sys.exit(f"LVBench preparation failed: {exc}")
