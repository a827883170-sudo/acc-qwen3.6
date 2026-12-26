"""Absolute-row plans for frozen Query96 targets. No annotations enter ranking."""

import hashlib
import random

import numpy as np
from lvbench_spatial import FRAME, TILES, decode_order, plan

SINK = 3
CAP = SINK + 90 * FRAME
WIDTHS = (44, 20)
SMALL = CAP - 192 * 44
PHASES = ("matrix", "recent", "deltas")
NAMES = (
    "resident",
    "append",
    "latest",
    "random",
    "delta4",
    "block",
    "tile",
    "mass",
    "value",
    "value4",
)
TILE_ID = np.arange(FRAME)
TILE_ID[TILES] = np.arange(30)[:, None]
TILE_ID[[0, -1]] = [30, 31]


def arms(phase):
    if phase == "matrix":
        return {
            "B0": (0, 0),
            **{f"B{b}_{w}": (b, w) for w in WIDTHS for b in range(1, 10)},
        }
    if phase not in PHASES:
        raise ValueError(phase)
    return {phase: (0, 0), phase + "_44": (1, 44)}


def digest(ids):
    return hashlib.sha256(np.asarray(sorted(ids), dtype="<i8").tobytes()).hexdigest()


def frozen(row, hot):
    top = row["top"][:96]
    order = decode_order(row["orders"]["query96"], 96)
    targets = {}
    for w in WIDTHS:
        # A synthetic prefix-only cache returns C including already resident fragments.
        ids, _ = plan(np.arange(SINK), SINK, top, order, w)
        c = set(ids[SINK:])
        union, counts = plan(np.asarray(hot), SINK, top, order, w)
        if (
            len(c) != 192 * w
            or union != sorted(c.union(hot))
            or counts != row["modes"][f"query96_{w}"]["counts"]
        ):
            raise ValueError("P1-1 target rows or block counts disagree")
        targets[w] = c
    return targets


def protected(clock):
    return set(range(SINK)) | set(range(clock - 5 * FRAME, clock))


def tiles(hot):
    """Map each surviving image fragment to one tile. Delimiters are singletons."""
    frame, offset = np.divmod(np.asarray(hot[SINK:]) - SINK, FRAME)
    _, inverse, counts = np.unique(
        frame * 32 + TILE_ID[offset], return_inverse=True, return_counts=True
    )
    inverse = inverse.reshape(-1)
    order = inverse.argsort(kind="stable")
    start = np.cumsum(counts) - counts
    columns = np.arange(6)
    padded = np.where(
        columns < counts[:, None],
        order[np.minimum(start[:, None] + columns, len(order) - 1)] + SINK,
        -1,
    )
    return padded, np.r_[np.full(SINK, -1), inverse]


def choose(h, c, method, scores, seed, qid, groups):
    from deltas_stream import selection

    if method == 0:
        return h.hot
    if method == 1:
        return sorted(c.union(h.hot))
    must = protected(h.clock) | c
    free = CAP - len(must)
    eligible = [j for j, i in enumerate(h.hot) if i not in must]
    if not 0 <= free <= len(eligible) or len(h.hot) != CAP:
        raise ValueError("Infeasible W90 intervention")
    if method == 2:
        pick = eligible[len(eligible) - free :]
    elif method in (4, 9):
        # Same time bins and redistribution of unfilled quotas as ingestion.
        priorities = h.priority if method == 4 else scores[8]
        take = selection(
            [h.times[j] for j in eligible],
            [priorities[j] for j in eligible],
            free,
            0,
            0,
            4,
            "deltas",
        )
        pick = [eligible[i] for i in take]
    elif method == 3:
        rng = random.Random(f"P12:{seed}:{qid}")
        keys = [rng.random() for _ in range(int(groups.max()) + 1)]
        pick = sorted(eligible, key=lambda i: keys[groups[i]], reverse=True)[:free]
    elif method == 5:
        # C6 ranked complete blocks by relevance. Within a block it used
        # the original DeltaS priority, including its seeded tie breaker.
        pick = sorted(
            eligible, key=lambda j: (scores[5][j], h.priority[j]), reverse=True
        )[:free]
    elif 6 <= method <= 8:
        pick = sorted(eligible, key=scores[method].__getitem__, reverse=True)[:free]
    else:
        raise ValueError(method)
    result = sorted(must.union(h.hot[j] for j in pick))
    if len(result) != CAP or set(result).difference(h.hot) != c.difference(h.hot):
        raise ValueError("Changed cold rows or budget")
    return result
