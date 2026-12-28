"""Exact absolute row sets for the history-only and recent-tail ablations."""

import base64
import zlib

import numpy as np
from lvbench_p12_policy import FRAME, SINK, SMALL, digest

TAILS = (1, 5, 10, 20, 40)
TARGET_ROWS = 96 * 2 * 44
PREFIX = list(range(SINK))


def encode_target(target):
    # Save only the distinct target rows, not a copy of each full answer mask.
    gaps = np.diff(sorted(target), prepend=0).astype("<u4")
    return base64.b64encode(zlib.compress(gaps.tobytes())).decode("ascii")


def decode_target(record, clock):
    data = zlib.decompress(base64.b64decode(record["target_gaps"], validate=True))
    gaps = np.frombuffer(data, dtype="<u4")
    ids = gaps.cumsum().tolist()
    if (
        len(ids) != TARGET_ROWS
        or not gaps.all()
        or ids[0] < SINK
        or ids[-1] >= clock
        or digest(ids) != record["target_hash"]
    ):
        raise ValueError("Corrupt Query96 target")
    return set(ids)


def target_view(target, clock, frames=0):
    """Pin only the text prefix, the target (including hot fragments) and the true tail."""
    if frames not in (0, *TAILS) or frames * FRAME > SMALL - SINK:
        raise ValueError("Unsupported tail length")
    if len(target) != TARGET_ROWS or min(target) < SINK or max(target) >= clock:
        raise ValueError("Invalid Query96 rows")
    return PREFIX + sorted(target.union(range(clock - frames * FRAME, clock)))


def ablations(online):
    names = {f"E0-{k}{g}" for k in "DR" for g in "DR"}
    for s in "DR":
        names.add("G0-" + s)
        names.update(f"T{n}-{s}" for n in TAILS)
        if online:
            names.add("Eself-" + s)
    return names
