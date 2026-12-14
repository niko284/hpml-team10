"""Test the 16K comparison without credentials or accelerators."""
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import matched as m
from matched_fit import capture_sizes, validate_table


class MatchedTest(unittest.TestCase):
    def test_v6e_extension_is_separate(self):
        done = {m.key(d, p, 1): True for d in m.ORIGINAL_TARGETS for p in m.POLICIES}
        self.assertEqual(len(list(m.plan("l4", [2], m.POLICIES, done))), 8)
        with self.assertRaisesRegex(ValueError, "round 1"):
            list(m.plan("v6e", [2], m.POLICIES, done))
        self.assertEqual(m.config("v6e", "baseline_c16")["device"], "v6e-1")
        self.assertEqual(m.settings("v6e", "cost")["profile"], "/data/profiles/v6e-1.json")
        with patch.object(m.hw.subprocess, "Popen") as monitor:
            with m.hw.utilization(None, "v6e"):
                monitor.assert_not_called()

    def test_clean_vm_claim(self):
        with TemporaryDirectory() as tmp, patch.object(m.hw, "ROOT", Path("/data/src/hpml-team10")), \
                patch.object(m.hw, "RESULTS", Path(tmp) / "results/runs"), \
                patch.dict(m.os.environ, ACCELERATOR="v5litepod-1"), patch.object(m.hw, "run") as run:
            m.claim("test1", "v5e")
            self.assertIn("--if-generation-match=0", run.call_args.args[0])
            with self.assertRaises(FileExistsError):
                m.claim("test1", "v5e")

    def test_balanced_grid_and_barrier(self):
        done = {}
        for target in m.TARGETS:
            first = list(m.plan(target, [1], m.POLICIES, done))
            self.assertEqual(len(first), 8)
            with self.assertRaisesRegex(ValueError, "round 1"):
                list(m.plan(target, [2], m.POLICIES, done))
            for p, r in first:
                done[m.key(target, p, r)] = True
        for target in m.TARGETS:
            later = list(m.plan(target, [1, 2, 3], m.POLICIES, done))
            self.assertEqual(set(later), {(p, r) for r in (2, 3) for p in m.POLICIES})
            self.assertEqual(len(later), 16)
            for rounds in ([2, 2], [4], [0]):
                with self.assertRaises(ValueError):
                    list(m.plan(target, rounds, m.POLICIES, done))

    def test_calibration_and_measured_controls(self):
        for target in m.TARGETS:
            measured = m.config(target, "baseline_c16")
            self.assertEqual(measured["requests"], 536)
            self.assertEqual(measured["args"]["gap_seed"], 0)
            self.assertEqual(measured["args"]["gap_cap"], 60)
            self.assertEqual(measured["args"]["block_size"] * 1591, 50912)
            self.assertEqual(m.flags_for(target, "baseline"), m.BASE)
            self.assertEqual(m.settings(target, "cost")["ttl"], "cost")
            for seed in m.CAL:
                a = m.config(target, "fit", seed)
                self.assertNotEqual(a["args"]["seed"], 0)
                self.assertEqual(a["trace_sha256"], measured["trace_sha256"])
                self.assertEqual(a["args"]["max_context"], 16384)

    def test_table_dimensions_and_bad_fit(self):
        t = dict(L=list(range(128, 16385, 128)), B=list(range(17)),
                 meta=dict(units="seconds", max_num_batched_tokens=2048),
                 cost=[[1.0] * 17 for _ in range(128)])
        validate_table(t)
        for value in (0, -1, float("nan"), float("inf")):
            t["cost"][0][0] = value
            with self.assertRaises(ValueError):
                validate_table(t)

    def test_capture_sizes(self):
        self.assertEqual(capture_sizes("'cudagraph_capture_sizes': []\n"
                                       "'cudagraph_capture_sizes': [1, 2, 4]"), (1, 2, 4))
        with self.assertRaises(ValueError):
            capture_sizes("'cudagraph_capture_sizes': []")
