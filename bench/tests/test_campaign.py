"""Offline checks for the hardware campaign. Run from the repository root."""
import argparse
import asyncio
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import campaign
from catalog import check_hardware
from audit_campaign import audit
import replay
import tpu_bucket_bench as bucket
from sim.timing import Padding
from sim.validate import check_workload, run_identity


class CampaignTests(unittest.TestCase):
    def test_smoke_context_respects_server_limit(self):
        self.assertEqual(campaign.smoke_context([]), 16384)
        self.assertEqual(campaign.smoke_context(("--max-model-len", "32768")), 16384)
        for _, row, cfg in campaign.select("l4", ["test_experiment"], 1)[0]:
            flags = campaign.geometry(campaign.server_flags(row, cfg))
            self.assertEqual(campaign.smoke_context(flags), 8192)
            self.assertEqual(cfg["args"]["max_context"], 8192)

    def test_catalog_requires_measured_device_and_full_count(self):
        cfg = dict(device="rtx5080", planned_requests=8, requests=7,
                   sessions=2, trace_sha256="trace")
        info = dict(accelerator="nvidia-l4", dev=True, vllm_fork_commit="engine")
        meta = dict(source="test", validated_requests=8)
        data = dict(requests_failed=0, requests_ok=8, sessions=2,
                    manifest={"trace": {"sha256_content": "trace"}})
        check_hardware(cfg, info, meta, data)
        with self.assertRaises(ValueError):
            check_hardware(cfg, dict(info, accelerator="rtx5080"), meta, data)
        with self.assertRaises(ValueError):
            check_hardware(cfg, info, dict(meta, validated_requests=7), dict(data, requests_ok=7))

    def test_observed_graph_sizes(self):
        pad = Padding(dict(kind="cuda_graph", capture_sizes=[1, 2, 256, 272, 512]))
        self.assertEqual(pad.pad(257, 3), ("graph", 272, 3))
        self.assertEqual(pad.pad(513, 3), ("eager", 513, 3))
        with self.assertRaises(ValueError):
            Padding(dict(kind="cuda_graph", capture_sizes=[2, 1]))

    def test_partition_and_flags(self):
        parser = replay.workload_args(argparse.ArgumentParser())
        parser.add_argument("--settle", type=float)
        all_ids = set()
        for target, count in (("v5e", 56), ("l4", 56), ("a100", 11)):
            workers = campaign.select(target, None, 4)
            self.assertEqual(sum(map(len, workers)), count)
            for jobs in workers:
                for _, row, cfg in jobs:
                    key = row["summary_sha256"][:16]
                    self.assertNotIn(key, all_ids)
                    all_ids.add(key)
                    self.assertTrue(cfg["trace_sha256"])
                    cli = campaign.replay_flags(cfg["args"])
                    parsed = parser.parse_args([*cli, "--out", "unused"])
                    self.assertEqual(parsed.block_size, cfg["args"]["block_size"])
                    if cfg.get("original_policy_settings", {}).get("VLLM_CONTINUUM_COST_TABLE"):
                        with self.assertRaisesRegex(ValueError, "calibrated"):
                            campaign.server_flags(row, cfg)
                        continue
                    flags = campaign.server_flags(row, cfg)
                    base = campaign.geometry(flags)
                    self.assertIn("--max-model-len", base)
                    if "--block-size" in base:
                        self.assertEqual(int(base[base.index("--block-size") + 1]), parsed.block_size)
                    if parsed.gap_model != "trace":
                        self.assertTrue((campaign.BENCH / parsed.gap_model).is_file())
        self.assertEqual(len(all_ids), 123)

    def test_no_unknown_defaults(self):
        with self.assertRaises(ValueError):
            campaign.server_flags({"suite": "unknown"}, {"serve_args": []})

    def test_validation_identity(self):
        for _, row, cfg in campaign.select("v5e", ["tpu_val"], 1)[0]:
            policy, conc = run_identity(row["summary_sha256"][:16], cfg)
            self.assertIn(policy, ("baseline", "continuum", "always_hold"))
            self.assertIn(conc, (5, 10))
        with self.assertRaises(ValueError):
            run_identity("hash", {"args": {"tag": "baseline_c5_s0", "concurrency": 10}})

    def test_validation_rejects_stale_results(self):
        real = dict(args=dict(seed=1), sessions=2, requests_failed=0, requests_ok=12,
                    kv_capacity_tokens=4096, manifest={"trace": {"sha256_content": "hash"}})
        check_workload(real, dict(real))
        for changes in (dict(requests_failed=1), dict(requests_ok=11), dict(args=dict(seed=2)),
                        dict(manifest={"trace": {"sha256_content": "old"}})):
            with self.assertRaises(ValueError):
                check_workload(real, {**real, **changes})

    def test_legacy_tpu_settings(self):
        for _, row, cfg in campaign.select("v5e", ["tpu_calib", "tpu_val"], 1)[0]:
            flags = campaign.geometry(campaign.server_flags(row, cfg, 64))
            self.assertIn("--no-async-scheduling", flags)
            self.assertEqual(flags[flags.index("--max-num-seqs") + 1], "64")
            self.assertEqual(flags[flags.index("--block-size") + 1], "16")

    def test_audit_checks_raw_logs(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "replay").mkdir()
            files = {
                "complete.json": dict(source="id", validated_requests=1),
                "origin.json": dict(summary_sha256="id"),
                "run_info.json": dict(accelerator="nvidia-l4", dev=True, vllm_fork_commit="engine",
                                      base_image_digest="image", hpml_team10_commit="project"),
                "replay/summary.json": dict(requests_ok=1, requests_failed=0, sessions=1,
                                            manifest={"trace": {"sha256_content": "trace"}}),
                "replay/requests.jsonl": dict(job_id="j", turn=0, e2e=1, ttft=0.25, output_tokens=4,
                                              cached_tokens=0, prompt_tokens=100),
                "replay/sessions.jsonl": dict(job_id="j", turns=1, planned_turns=1),
            }
            for path, obj in files.items():
                (folder / path).write_text(json.dumps(obj))
            cfg = dict(requests=1, sessions=1, trace_sha256="trace")
            self.assertEqual(audit(folder, "l4", "id", cfg)["missing_ttft"], 0)
            (folder / "replay/requests.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "truncated"):
                audit(folder, "l4", "id", cfg)


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_largest_bucket_is_concurrent(self):
        # No server response until the entire batch has arrived.
        n = max(bucket.DECODE_N)
        ready = asyncio.Event()
        jobs = set()

        async def handler(request):
            body = await request.json()
            jobs.add(body["job_id"])
            if len(jobs) == n:
                ready.set()
            await ready.wait()
            usage = dict(prompt_tokens=len(body["prompt"]), completion_tokens=1)
            return web.Response(text="data: " + json.dumps(dict(usage=usage)) + "\n\n")

        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        async with TestServer(app) as server, ClientSession(connector=bucket.trial_connector()) as http:
            args = SimpleNamespace(seed=1, model="Qwen3-4B", decode_tokens=1,
                                   base_url=str(server.make_url("/")).rstrip("/"))
            client = bucket.Client(http, args, io.StringIO())
            await asyncio.wait_for(client.decode_trial(n, 128, 0), timeout=15)
            self.assertEqual(client.count, 130)

    async def test_streaming_usage(self):
        async def completion(request):
            body = await request.json()
            self.assertEqual(body["job_id"], "j")
            self.assertTrue(body["stream_options"]["include_usage"])
            usage = dict(prompt_tokens=len(body["prompt"]), completion_tokens=2)
            chunks = [{"choices": [{"text": "hello"}]}, {"choices": [], "usage": usage}]
            data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
            return web.Response(text=data + "data: [DONE]\n\n", content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/completions", completion)
        async with TestClient(TestServer(app)) as client:
            args = SimpleNamespace(model="Qwen3-4B", base_url="")
            _, ttft, _, usage = await replay.complete(client, args, [1], 2, "j", True, "")
            self.assertIsNotNone(ttft)
            self.assertEqual(usage["completion_tokens"], 2)
            with self.assertRaisesRegex(RuntimeError, "unexpected token counts"):
                await replay.complete(client, args, [1], 4, "j", True, "")
