"""Label-free spatial plans for LVBench P1-1. All IDs are absolute stream rows."""

import base64

import numpy as np

FRAME = 182
BUDGET = 7680
POLICIES = ("random", "uniform", "query", "diverse")
DEPTHS = (96, 192)
WIDTHS = (20, 44, 92)
FULL = (24, 96, 192)
# Row-major image after spatial merging. Reserve offsets 0 and 181 for delimiters.
TILES = np.arange(1, 181).reshape(5, 2, 6, 3).transpose(0, 2, 1, 3).reshape(30, 6)
ARMS = {
    "resident": (0, 0, "full"),
    **{f"multi{k}": (k, 182, "full") for k in FULL},
    **{f"{p}{k}_{w}": (k, w, p) for k in DEPTHS for w in WIDTHS for p in POLICIES},
    "equal_dense": (192, 0, "dense"),
    **{f"equal_{p}{k}": (k, 0, p) for k in DEPTHS for p in POLICIES},
}


def quotas(counts, dense, budget=BUDGET):
    """Equal cold rows. Dense fills the shortest feasible prefix, sparse water-fills."""
    if budget <= 0 or counts.sum() < budget:
        raise ValueError("Insufficient cold rows for matched intervention")
    if dense:
        # Every partially read frame needs both delimiters and one content row.
        end = int(np.searchsorted(np.cumsum(counts), budget)) + 1
        minimum = np.minimum(counts[:end], 3)
        extra = counts[:end] - minimum
        remaining = budget - int(minimum.sum())
        if remaining < 0:
            raise ValueError("Cannot protect frame delimiters at this budget")
        prior = np.cumsum(extra) - extra
        out = np.zeros_like(counts)
        out[:end] = minimum + np.clip(remaining - prior, 0, extra)
        return out
    if budget < 3 * len(counts):
        raise ValueError("Insufficient per-frame quota")
    lo, hi = 0, FRAME
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if np.minimum(counts, mid).sum() <= budget:
            lo = mid
        else:
            hi = mid - 1
    out = np.minimum(counts, lo)
    out[np.flatnonzero(counts > lo)[: budget - int(out.sum())]] += 1
    return out


def plan(hot, sink, blocks, order, width, *, dense=False):
    """Select from a ranked block prefix. Return the temporal union and per-block cold counts."""
    frames = (np.asarray(blocks)[:, None] * 2 + np.arange(2)).reshape(-1)
    starts = sink + frames * FRAME
    if order.shape != (len(frames), 30):
        raise ValueError("Wrong tile order shape")
    offsets = TILES[order].reshape(len(frames), 180)
    offsets = np.column_stack(
        (np.zeros(len(frames), dtype=int), np.full(len(frames), 181), offsets)
    )
    ids = starts[:, None] + offsets
    # Membership in the resident set, including fragments of partially evicted frames.
    slots = np.searchsorted(hot, ids)
    cold = hot[np.minimum(slots, len(hot) - 1)] != ids
    if width:
        chosen = cold & (np.arange(FRAME) < width)
    else:
        limits = quotas(cold.sum(axis=1), dense)
        chosen = cold & (cold.cumsum(axis=1) <= limits[:, None])
    extra = ids[chosen]
    counts = chosen.reshape(len(blocks), 2 * FRAME).sum(1)
    if not width and len(extra) != BUDGET:
        raise ValueError("Unmatched cold-row budget")
    return np.sort(np.concatenate((hot, extra))).tolist(), counts.tolist()


def encode_order(order):
    return base64.b64encode(order.astype(np.uint8).tobytes()).decode("ascii")


def decode_order(text, k):
    order = np.frombuffer(
        base64.b64decode(text, validate=True), dtype=np.uint8
    ).reshape(k * 2, 30)
    if not (np.sort(order, axis=1) == np.arange(30)).all():
        raise ValueError("Bad saved spatial order")
    return order
