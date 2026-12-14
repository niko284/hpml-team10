"""Exercise the split checks without requiring cloud logs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sim"))
from calibrate_l4 import check_inputs


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def add_run(self, index, source, tag, group):
        digest = f"{index:016x}" + "0" * 48
        folder = self.root / group / digest[:16]
        (folder / "replay").mkdir(parents=True)
        args = dict(source=source, tag=tag, block_size=32, max_context=32768,
                    seed=int(group == "calib"))
        info = dict(accelerator="nvidia-l4", base_image_digest="image", vllm_fork_commit="engine",
                    serve_args="--no-async-scheduling --max-num-seqs 256 --max-num-batched-tokens 2048 --kv-cache-dtype fp8".split())
        (folder / "server.log").write_text('{"cudagraph_capture_sizes": [1, 2]}')
        (folder / "run_info.json").write_text(json.dumps(info))
        (folder / "complete.json").write_text(json.dumps(dict(source=digest, validated_requests=1)))
        (folder / "replay/summary.json").write_text(json.dumps(dict(args=args, requests_ok=1, requests_failed=0)))

    def test_partial_requires_both_fits_and_distinct_validation(self):
        def partial():
            return check_inputs(self.root, allow_partial_validation=True)

        self.add_run(1, "swebench", "baseline_c6_s1", "calib")
        with self.assertRaisesRegex(ValueError, "missing calib"):
            partial()
        self.add_run(2, "gaia", "continuum_c12_s1", "calib")
        with self.assertRaisesRegex(ValueError, "missing exp1"):
            partial()
        self.add_run(3, "swebench", "baseline_c5_s0", "exp1")
        with self.assertRaisesRegex(ValueError, "missing exp1"):
            check_inputs(self.root)
        self.assertEqual(partial()["held_out_count"], 1)
        self.assertEqual(len(partial()["missing_held_out"]), 11)
        self.add_run(4, "swebench", "baseline_c5_s0", "exp1")
        with self.assertRaises(KeyError):
            partial()
