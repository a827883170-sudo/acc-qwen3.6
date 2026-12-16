"""Bidirectional admission over a fixed Mean-QK retrieval order."""

import math
from collections import Counter
from types import SimpleNamespace

from ovos_study import target


def plan(history, top, scores, sink, protect, block, margin):
    """Return one budget-preserving proposal per prefix plus the best prefix length.

    A score describes a whole event on either side of the PCIe link. Count its
    utility once per *changed* row. Replan each prefix against the original cache:
    events can already be partly resident, so marginal transfer sizes differ.
    """
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Expected a finite non-negative cosine margin")
    if len(set(top)) != len(top) or not 0 < protect <= len(history.hot) - sink:
        raise ValueError("Invalid candidate list or protection count")
    if len(scores) != len(history.events) or not all(map(math.isfinite, scores)):
        raise ValueError("Expected one finite score per event")

    def event(i):
        return (i - sink) // block

    # Use the same protection and packing rule as Event. Among removable
    # residents, evict from the least relevant events first. DeltaS breaks ties.
    hot = set(history.hot)
    protected = set(history.hot[:sink] + history.hot[-protect:])
    view = SimpleNamespace(
        hot=history.hot,
        events=history.events,
        priority=[
            (scores[event(i)] if i >= sink else 0.0, priority)
            for i, priority in zip(history.hot, history.priority, strict=True)
        ],
    )
    targets, trace = [history.hot], []
    best, best_value = 0, 0.0
    for k, j in enumerate(top, 1):
        e = history.events[j]
        if e.start != sink + block * j or e.stop - e.start != block:
            raise ValueError("Expected a complete two-frame candidate")
        ids = target(view, top[:k], sink, protect)
        new = set(ids)
        incoming, outgoing = new - hot, hot - new
        if (
            not incoming
            or len(incoming) != len(outgoing)
            or not protected <= new
            or not all(i in history.location for i in incoming)
        ):
            raise ValueError("Invalid exchange or unarchived row")
        added = Counter(map(event, incoming))
        removed = Counter(map(event, outgoing))
        value_in = math.fsum(n * scores[t] for t, n in added.items())
        value_out = math.fsum(n * scores[t] for t, n in removed.items())
        count = len(incoming)
        value = value_in - value_out - margin * count
        trace.append(
            {
                "k": k,
                "rows": count,
                "mean_in": value_in / count,
                "mean_out": value_out / count,
                "net": value,
                "incoming": sorted(added.items()),
                "outgoing": sorted(removed.items()),
            }
        )
        targets.append(ids)
        # Zero and smaller prefixes win ties, including all-equal scores.
        if value > best_value + 1e-10:
            best, best_value = k, value
    return targets, trace, best
