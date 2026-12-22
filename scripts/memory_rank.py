"""Label-free temporal retrieval and routing. Only question/video scores enter here."""

import numpy as np

SHORTLIST = 96
WINDOWS = (90, 44, 22, 11)
METHODS = ("random", "mean", "visual", "local", "token", "head", "multi", "fusion")
CUTOFFS = (1, 3, 6, 12, 24)
# Fixed before the experiment. These are shift percentiles, not probabilities of correctness.
THRESHOLDS = (0.05, 0.15, 0.35)


def z(values):
    x = np.asarray(values, dtype=np.float64)
    if not np.isfinite(x).all() or not x.size:
        raise ValueError("Empty or non-finite scores")
    return np.clip((x - x.mean()) / max(x.std(), 1e-7), -6, 6)


def best(scores, ids):
    # Stable absolute-time tie break, including on different hardware.
    return ids[np.lexsort((ids, -scores[ids]))]


def smooth(x):
    padded = np.pad(x, 1, mode="edge")
    return 0.6 * x + 0.2 * (padded[:-2] + padded[2:])


def coarse(scores):
    language = smooth(z(0.35 * z(scores["mean"]) + 0.65 * z(scores["local"])))
    image = smooth(z(scores["visual"]))
    return language, image, 0.6 * language + 0.4 * image


def shortlist(scores, cold):
    ids = np.flatnonzero(cold > 0)
    if len(ids) < 3:
        raise ValueError("Need at least three complete blocks with cold KV")
    return best(coarse(scores)[2], ids)[:SHORTLIST]


def shift_tail(language, image, eligible, winner):
    """Compare the winning agreement with the best chance alignment on shifted videos."""
    value = min(language[winner], image[winner])
    if value <= 0 or len(eligible) < 8:
        return 1.0
    shifts = np.unique(
        np.linspace(1, len(image) - 1, min(127, len(image) - 1), dtype=int)
    )
    # Only the strongest language peaks could equal or exceed this threshold.
    peaks = eligible[language[eligible] >= value]
    null = image[(peaks[None, :] + shifts[:, None]) % len(image)]
    return float((1 + np.count_nonzero(null.max(axis=1) >= value)) / (1 + len(shifts)))


def route(scores, cold, weights=(0.5, 0.25, 0.25)):
    """Rank a common shortlist. A small shift-tail and resident advantage permit compression."""
    eligible = np.flatnonzero(cold > 0)
    short = scores["short"]
    if (
        len(eligible) < 3
        or not np.array_equal(short, shortlist(scores, cold))
        or len(scores["token"]) != len(short)
        or len(scores["head"]) != len(short)
    ):
        raise ValueError("Inconsistent retrieval shortlist")
    language, image, context = coarse(scores)
    w = np.asarray(weights, dtype=float)
    if w.shape != (3,) or not np.isfinite(w).all() or w.min() < 0 or not w.sum():
        raise ValueError("Expected three nonnegative weights with positive sum")
    fine = (
        w
        @ np.stack([z(context[short]), z(scores["token"]), z(scores["head"])])
        / w.sum()
    )
    order = short[np.lexsort((short, -fine))]
    tail = shift_tail(language, image, eligible, order[0])
    k = sum(tail <= t for t in THRESHOLDS)
    return order, tail, k, context


def orders(scores, cold):
    pool = np.flatnonzero(cold > 0)
    result = {
        name: best(scores[name], pool) for name in ("mean", "visual", "local", "multi")
    }
    short = scores["short"]
    for name in ("token", "head"):
        result[name] = short[np.lexsort((short, -scores[name]))]
    result["fusion"] = route(scores, cold)[0]
    return result


def recall(ranking, available, total):
    """Recoverable overlap per K; only for scoring after retrieval is complete."""
    found = np.cumsum(available[np.asarray(ranking, dtype=int)])
    return {str(k): int(found[k - 1]) / total for k in CUTOFFS if k <= len(found)}
