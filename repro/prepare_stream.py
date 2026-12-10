"""Fetch missing published StreamingBench archives and annotations into the local layout."""

import argparse
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from .stream_data import REVISION, SPLITS, normalize, read_dataset, video_index


def copy_new(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            shutil.copyfileobj(source, out)
            out.close()
            os.link(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    from huggingface_hub import HfApi, hf_hub_download

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    a = p.parse_args()
    repo = "mjuicem/StreamingBench"

    def fetch(name, directory=None):
        return Path(
            hf_hub_download(repo, name, repo_type="dataset", revision=REVISION, local_dir=directory)
        )

    annotations = a.dataset / "annotations"
    for split in (*SPLITS, "Proactive_Output_50"):
        name = split + ".csv"
        with fetch("StreamingBench/" + name).open("rb") as f:
            copy_new(f, annotations / name)
    index = video_index(a.dataset)
    for name in HfApi().list_repo_files(repo, repo_type="dataset", revision=REVISION):
        if not name.endswith(".zip"):
            continue
        family, lo, hi = re.fullmatch(r"(.+?)(?:_(\d+)-(\d+))?\.zip", name).groups()
        aliases = {
            normalize(family),
            {
                "Real-Time Visual Understanding": "real",
                "Sequential Question Answering": "sqa",
                "Proactive Output": "proactive",
            }.get(family),
        }

        present = {number for key, number in index if key in aliases}

        if all(n in present for n in range(int(lo or 1), int(hi or 50) + 1)):
            continue
        print(f"Preparing {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=a.dataset) as staging:
            local = a.dataset / name
            archive_path = local if local.is_file() else fetch(name, staging)
            with zipfile.ZipFile(archive_path) as archive:
                for entry in archive.infolist():
                    m = re.search(r"(?:^|/)sample_(\d+)/video\.mp4$", entry.filename, re.IGNORECASE)
                    if not m or "__MACOSX/" in entry.filename or int(m[1]) in present:
                        continue
                    dest = a.dataset / family.replace(" ", "_") / f"sample_{int(m[1])}" / "video.mp4"
                    with archive.open(entry) as f:
                        copy_new(f, dest)
    groups = read_dataset(a.dataset, annotations)
    print(f"Ready: {len({v for _, v in groups})} videos")


if __name__ == "__main__":
    main()
