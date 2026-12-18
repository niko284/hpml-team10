"""Small CPU-only tests for the 32K concurrency campaign."""
import collections
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts/sim"))

import scaling


class ScalingTest(unittest.TestCase):
    def test_grid(self):
        jobs = scaling.plan()
        self.assertEqual(len(jobs), 3960)
        self.assertEqual(sum(j["phase"] == 0 for j in jobs.values()), 12)
        cells = collections.defaultdict(set)
        for job in jobs.values():
            self.assertGreater(job["blocks"] * 32, 32768)
            if job["device"] == "v5e":
                self.assertLessEqual(job["blocks"], 1591)
            if job["series"] == "extended":
                self.assertIn(job["device"], ("v6e", "a100"))
            cells[tuple(job[k] for k in ("device", "source", "n", "agents", "blocks", "seed"))].add(job["policy"])
        for policies in cells.values():
            self.assertEqual(policies, set(scaling.POLICIES))

    def test_policy_distinctions(self):
        def config(name):
            return scaling.policy_config(Path("test"), "l4", name, 123.)[1]["continuum"]
        self.assertEqual(config("cost")["ttl"], "cost")
        self.assertEqual(config("cost_release")["kappa"], 2)
        self.assertEqual(config("pins_first")["pin_release"], "before_preempt")
        self.assertEqual(config("paper_ttl")["batch"], "zero")
        self.assertEqual(config("paper_ttl")["profile"], config("dist")["profile"])
        self.assertNotEqual(config("cost")["profile"], config("dist")["profile"])

    def test_pairing(self):
        with patch.dict(os.environ, OUT="test", SHOW="test"):
            import scaling_report as report
        rows = [dict(series="core", device="l4", source="gaia", n=48, agents=16, kv_tokens=50912,
                     seed=0, workload=sig, policy=policy, jct_mean=jct)
                for sig, policy, jct in [("X", "cost", 100), ("X", "dist", 90), ("Y", "dist", 90)]]
        report.pair(rows)
        self.assertAlmostEqual(rows[1]["gain_pct_vs_cost"], 10.)
        self.assertEqual(rows[2]["gain_pct_vs_cost"], "")
        self.assertEqual(report.aggregate(rows), [])


if __name__ == "__main__":
    unittest.main()
