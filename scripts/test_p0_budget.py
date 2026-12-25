"""Paired C6/C7 diagnostics on synthetic, deliberately skewed timings."""

import unittest

from diagnose_p0_budget import KS, costs, partition, summarize


def example(i, a, b, prep, h2d):
    views = {}
    for k in KS:
        views[f"multi{k}"] = {
            "prediction": "A" if k >= 96 else "B",
            "added": a if k < 96 else b,
            "prepare_ms": prep,
            "h2d_ms": h2d,
            "forward_ms": 5,
            "answer_ms": prep + 5,
        }
    views["resident"] = dict(views["multi24"], added=0)
    c6 = {
        k: dict(views["multi24"], lost=i % 2)
        for k in (
            "resident",
            "full",
            "random_swap",
            "reverse_swap",
            "deltas_swap",
            "query_swap",
        )
    }
    return {
        "video": str(i // 2),
        "answer": "A",
        "modes": views,
        "c6": c6,
        "rank_ms": 1,
        "probe_ms": 9,
    }


class BudgetTest(unittest.TestCase):
    def test_groups(self):
        rows = [
            example(i, a, b, 10, 4)
            for i, (a, b) in enumerate(((0, 1), (1, 2), (1, 1), (0, 0)))
        ]
        self.assertEqual(
            [len(s) for s in partition(rows, "multi24", "multi96").values()], [1] * 4
        )
        result, _ = summarize(rows, 7, True)
        self.assertEqual(result["paired"]["resident→multi96"]["wins"], 4)
        self.assertEqual(result["paired"]["full→query_swap 无移出"]["n"], 2)
        self.assertEqual(result["paired"]["multi96→multi192"]["delta_pp"], 0)
        result, _ = summarize(rows, 7, False)
        self.assertNotIn("full→query_swap", result["paired"])

    def test_timings(self):
        rows = [
            example(0, 0, 0, 100, 90),
            example(1, 0, 1, 20, 1),
            example(2, 1, 1, 12, 10),
        ]
        self.assertEqual(costs(rows, "multi96")["other_prepare"][0], 10)
        self.assertEqual(costs(rows, "multi96")["without_h2d"][0], 25)
        self.assertEqual(costs(rows, "resident")["probe_rank"][0], 0)
