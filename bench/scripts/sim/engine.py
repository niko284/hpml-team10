"""Simulated vLLM engine core: the real scheduler on a simulated clock.

What runs for real (from the Team10 scheduler built with patches/team10.patch):
  - vllm.v1.core.sched.scheduler.Scheduler: admission, chunked prefill, preemption, and
    Continuum's pinning / TTL / job-level FCFS (--scheduling-policy continuum), including the
    project's policy settings (scripts/policies.py);
  - KVCacheManager / BlockPool: block allocation, prefix-cache hashing (sha256, like the server),
    LRU eviction of free blocks;
  - Request, stop checks (max_tokens with ignore_eos), Continuum's ToolCallEstimator.

What is replaced:
  - the model runner: every scheduled request whose prefill is complete "samples" one token
    (partial prefill chunks sample nothing, as in GPUModelRunner);
  - time: the `time` module seen by the scheduler and Continuum's estimator reads the simulated
    clock, and each step advances it by the fitted TimingModel (scripts/sim/timing.py).

Server configuration defaults to scripts/experiment.sh / exp1's engine log: block size 32, 2243 GPU
blocks (71,776 tokens, FP8 KV), max_model_len 32768, chunked prefill with
max_num_batched_tokens=2048, max_num_seqs=256, prefix caching on. Use the measured geometry for each device.
"""

import types


class SimClock:
    def __init__(self, t=1000.0):
        self.t = t

    def time(self):
        return self.t


class SimEngine:
    def __init__(self, sched_policy, model="Qwen/Qwen3-4B", num_blocks=2243, block_size=32,
                 max_model_len=32768, max_num_batched_tokens=2048, max_num_seqs=256,
                 hash_algo="sha256", kv_cache_dtype="fp8"):
        import torch
        from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
        from vllm.utils.hashing import get_hash_fn_by_name
        from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
        from vllm.v1.core import estimate_with_func
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
        from vllm.v1.core.sched import scheduler as sched_mod
        from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
        from vllm.v1.structured_output import StructuredOutputManager

        self.clock = SimClock()
        fake_time = types.SimpleNamespace(time=self.clock.time, monotonic=self.clock.time)
        sched_mod.time = fake_time            # pins, TTL expiry, event timestamps
        estimate_with_func.time = fake_time   # learned tool latencies, recorder

        scheduler_config = SchedulerConfig(
            max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=max_model_len, enable_chunked_prefill=True, policy=sched_policy[0], async_scheduling=False, is_encoder_decoder=False)
        model_config = ModelConfig(model=model, skip_tokenizer_init=True, dtype="bfloat16", seed=0, max_model_len=max_model_len)
        cache_config = CacheConfig(block_size=block_size, gpu_memory_utilization=0.9,
                                   cache_dtype=kv_cache_dtype, enable_prefix_caching=True,
                                   prefix_caching_hash_algo=hash_algo)
        cache_config.num_gpu_blocks = num_blocks
        vllm_config = VllmConfig(scheduler_config=scheduler_config, model_config=model_config,
                                 cache_config=cache_config, additional_config=sched_policy[1])
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["layer"], FullAttentionSpec(
                block_size=block_size, num_kv_heads=8, head_size=128,   # Qwen3-4B: 8 KV heads x 128; the dtype only sizes pages
                dtype=torch.float8_e4m3fn if kv_cache_dtype.startswith("fp8") else torch.bfloat16))])
        register_all_kvcache_specs(vllm_config)
        self.cached = {}
        self.scheduler = sched_mod.Scheduler(block_size=block_size,
            vllm_config=vllm_config, kv_cache_config=kv_cache_config, log_stats=True,
            structured_output_manager=StructuredOutputManager(vllm_config))

        hash_fn = get_hash_fn_by_name(hash_algo)
        init_none_hash(hash_fn)
        self.block_hasher = get_request_block_hasher(block_size, hash_fn)
        self.block_size = block_size
        self.eos = model_config.hf_config.eos_token_id if hasattr(model_config.hf_config, "eos_token_id") else None
        self._sp = __import__("vllm.sampling_params", fromlist=["SamplingParams"]).SamplingParams
        from vllm.v1.engine import EngineCoreEventType
        from vllm.v1.outputs import ModelRunnerOutput
        self._MRO = ModelRunnerOutput
        self._PREEMPTED = EngineCoreEventType.PREEMPTED
        self.counters = {"prefix_cache_queries": 0, "prefix_cache_hits": 0, "num_preemptions": 0,
                         "prompt_tokens": 0, "generation_tokens": 0, "request_success": 0}

    def make_request(self, request_id, job_id, prompt_ids, max_tokens, is_last, tool, arrival_time):
        from vllm.v1.request import Request
        sp = self._sp(max_tokens=max_tokens, min_tokens=max_tokens, ignore_eos=True, temperature=0.0,
                      extra_args=dict(job_id=job_id, is_last_step=is_last, this_func_call=tool))
        return Request(request_id=request_id, prompt_token_ids=prompt_ids,
                       sampling_params=sp, pooling_params=None, arrival_time=arrival_time,
                       block_hasher=self.block_hasher)

    def add_request(self, req):
        self.scheduler.add_request(req)

    def has_requests(self):
        return self.scheduler.has_requests()

    def schedule(self):
        """schedule() at the current clock. Returns (scheduler_output, batch, info) where batch is
        [(num_scheduled, num_computed_before, num_tokens)] as in the engine step log."""
        s = self.scheduler
        n_wait, n_pin = len(s.waiting), len(getattr(s, "pinned_requests", ()))
        out = s.schedule()
        batch = []
        for rid, n in out.num_scheduled_tokens.items():
            r = s.requests[rid]
            batch.append((n, r.num_computed_tokens - n, r.num_tokens))
        new_blocks = sum(len(r.prompt_token_ids) // self.block_size for r in out.scheduled_new_reqs)
        info = {"n_waiting_before": n_wait, "n_pinned_before": n_pin, "new_prompt_blocks": new_blocks}
        return out, batch, info

    def update(self, out):
        """Fake model runner + update_from_output at the current clock. Returns the outputs:
        [(request_id, num_new_tokens, finished, num_cached_tokens)]."""
        s = self.scheduler
        req_ids = list(out.num_scheduled_tokens)
        sampled = []
        for rid in req_ids:
            r = s.requests[rid]
            # partial prefills sample nothing (GPUModelRunner discards their token)
            sampled.append([0] if r.num_computed_tokens >= r.num_tokens else [])
        mro = self._MRO(req_ids=req_ids, req_id_to_index={r: i for i, r in enumerate(req_ids)},
                        sampled_token_ids=sampled, logprobs=None, prompt_logprobs_dict={},
                        pooler_output=[])
        eco = s.update_from_output(out, mro)
        res = []
        for outs in eco.values():
            if outs.scheduler_stats is not None:
                pcs = outs.scheduler_stats.prefix_cache_stats
                self.counters["prefix_cache_queries"] += pcs.queries
                self.counters["prefix_cache_hits"] += pcs.hits
            for o in outs.outputs:
                for ev in (o.events or ()):
                    if ev.type == self._PREEMPTED:
                        self.counters["num_preemptions"] += 1
                fin = o.finish_reason is not None
                if o.prefill_stats is not None:
                    self.cached[o.request_id] = o.prefill_stats.num_cached_tokens
                res.append((o.request_id, len(o.new_token_ids), fin, self.cached.get(o.request_id, 0)))
                if fin:
                    self.cached.pop(o.request_id, None)
                self.counters["generation_tokens"] += len(o.new_token_ids)
                if fin:
                    self.counters["request_success"] += 1
        return res

    def state(self):
        s = self.scheduler
        return (s.kv_cache_manager.block_pool.get_num_free_blocks(), len(getattr(s, "pinned_requests", ())),
                len(s.waiting), len(s.running))

    def cost_ttl_stats(self):
        ct = getattr(self.scheduler.tool_call_estimator, "cost_ttl", None)
        return ct.stats() if ct is not None else None

    def continuum_event_counts(self):
        c = {}
        if self.scheduler.continuum_recorder is None:
            return c
        for hist in self.scheduler.continuum_recorder.job_id_to_history.values():
            for e in hist:
                for k in e:
                    if k not in ("prompt_length", "hit_length"):
                        c[k] = c.get(k, 0) + 1
        return c

    def next_pin_expiry(self, after):
        ends = [e for _, e in getattr(self.scheduler, "pinned_requests", ()) if e > after]
        return min(ends) if ends else None
