import unittest
from .quality import paired_report


class QualityTests(unittest.TestCase):
    def test_cluster_weighting(self):
        rows = []
        for i, (video, carry, tree) in enumerate([("v1","B","A"), ("v1","C","A"), ("v2","A","D")]):
            modes = {k: {"prediction": v} for k,v in
                     [("carry",carry), ("tree",tree), ("scan",tree), ("tree_fill",tree)]}
            rows.append(dict(question_id=i, video=video, answer="A", expired=4, window=3, modes=modes))
        report = paired_report(rows)["carry_to_tree"]
        self.assertEqual(report["only_candidate_correct"], 2)
        self.assertEqual(report["only_baseline_correct"], 1)
        self.assertAlmostEqual(report["delta_points"], 100/3)
        self.assertEqual(report["paired_video_bootstrap_95pct"], [-100., 100.])
        self.assertIsNone(report["disagreements"][0]["top_two_margins"][0])
        with self.assertRaises(ValueError):
            paired_report(rows + rows)
