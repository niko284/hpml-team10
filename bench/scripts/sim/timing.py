"""Timing model of the Qwen3-4B serving stack, fitted separately for each accelerator.

The simulator runs vLLM's real scheduler and KV-cache manager; only *time* is modeled:

  engine step   = schedule (CPU) + execute (GPU forward + sampling) + update_from_output (CPU)
                  + gap before the next step (output queue, input processing)
  frontend      = client send -> request added to the engine (HTTP, JSON, request setup, hashing)
                  engine emits a token -> client receives it (detokenize, stream; the first chunk
                  also echoes prompt_token_ids, so it grows with the prompt)

Every component is a linear model over the features below, fitted by scripts/sim/fit_timing.py on
calibration runs with the engine step log (patches/continuum-step-log.patch) and stored as JSON
(data/sim/timing_rtx5080.json, data/sim/timing_tpu_*.json). The feature functions here are the
single definition used by both the fit and the simulator.

The accelerator enters through its padding rule (`Padding`), stored in the model JSON as
"padding" (absent = the RTX 5080's CUDA-graph rule, for models fitted before this field existed):
  cuda_graph  batches of <= 512 tokens run the captured CUDA graph of the next size up; larger
              batches run eagerly, unpadded. Two coefficient sets: "graph" and "eager".
  tpu         vLLM's TPU runner (vllm/v1/worker/tpu_model_runner.py) pads the step's token count
              to the next of its compiled token buckets (16, 32, ..., up to max_num_batched_tokens;
              VLLM_TPU_BUCKET_PADDING_GAP > 0 makes them linear past the gap) and the request count
              to max(8, next power of 2), capped at max_num_seqs. One coefficient set: "xla".
"pad_requests": false leaves the request count unpadded (for coefficients fitted without request
padding, which can't be extrapolated to padded counts).
Which coefficient set times a step is the spec's "regimes" rule, [[max padded tokens, name], ...]
(first match; null = no limit), defaulting to the above. scripts/sim/tpu_padding_profile.py uses
it to time TPU-padded steps with a GPU model's two sets.
"""

import bisect
import json

# vLLM's piecewise CUDA-graph capture sizes on the RTX 5080 server (from the engine config log):
# batches of <= 512 tokens run the captured graph for the next size up; larger ones run eagerly.
CAPTURE_SIZES = [1, 2, 4] + list(range(8, 513, 8))
MAX_CAPTURE = CAPTURE_SIZES[-1]

TPU_MIN_TOKENS = 16    # tpu_model_runner: _get_token_paddings(min_token_size=16, ...)
TPU_MIN_REQS = 8       # tpu_model_runner: MIN_NUM_SEQS


def tpu_token_buckets(max_num_batched_tokens, padding_gap=0):
    """Same list as tpu_model_runner._get_token_paddings(16, max_num_batched_tokens, padding_gap)."""
    out, num = [], TPU_MIN_TOKENS
    if padding_gap == 0:
        while True:
            out.append(num)
            if num >= max_num_batched_tokens:
                return out
            num *= 2
    while num <= padding_gap:
        out.append(num)
        num *= 2
    num //= 2
    while num < max_num_batched_tokens:
        num += padding_gap
        out.append(num)
    return out


def tpu_padded_reqs(n, max_num_seqs):
    """tpu_model_runner._get_padded_num_reqs_with_upper_limit."""
    res = TPU_MIN_REQS if n <= TPU_MIN_REQS else 1 << (n - 1).bit_length()
    return min(res, max(max_num_seqs, TPU_MIN_REQS))


def tpu_padding_spec(max_num_batched_tokens, max_num_seqs, padding_gap=0):
    """The model JSON's "padding" for vLLM's TPU runner, with the token buckets it implies."""
    return {"kind": "tpu", "max_num_batched_tokens": max_num_batched_tokens,
            "max_num_seqs": max_num_seqs, "bucket_padding_gap": padding_gap,
            "token_buckets": tpu_token_buckets(max_num_batched_tokens, padding_gap)}


DEFAULT_REGIMES = {"cuda_graph": [[MAX_CAPTURE, "graph"], [None, "eager"]], "tpu": [[None, "xla"]]}


class Padding:
    """The accelerator's batch padding rule. spec: the model JSON's "padding" dict (or None)."""

    def __init__(self, spec=None):
        spec = dict(spec or {"kind": "cuda_graph"})
        self.spec = spec
        self.kind = spec["kind"]
        if self.kind not in DEFAULT_REGIMES:
            raise ValueError(f"unknown padding kind {self.kind!r}")
        if self.kind == "cuda_graph":
            self.capture = spec.get("capture_sizes", CAPTURE_SIZES)
            if not self.capture or sorted(set(self.capture)) != self.capture or self.capture[0] <= 0:
                raise ValueError("invalid CUDA graph sizes")
            spec.setdefault("regimes", [[self.capture[-1], "graph"], [None, "eager"]])
        if self.kind == "tpu":
            self.buckets = spec.get("token_buckets") or tpu_token_buckets(
                spec["max_num_batched_tokens"], spec.get("bucket_padding_gap", 0))
            self.max_num_seqs = spec.get("max_num_seqs", 256)
            self.pad_requests = spec.get("pad_requests", True)
        self.rule = spec.get("regimes", DEFAULT_REGIMES[self.kind])
        self.regimes = tuple(name for _, name in self.rule)

    def pad(self, T, n_reqs):
        """(regime, padded token count, padded request count) of a step."""
        if self.kind == "cuda_graph":
            Tpad = self.capture[bisect.bisect_left(self.capture, T)] if T <= self.capture[-1] else T
            Rpad = n_reqs
        else:
            i = bisect.bisect_left(self.buckets, T)
            Tpad = self.buckets[i] if i < len(self.buckets) else T
            Rpad = tpu_padded_reqs(n_reqs, self.max_num_seqs) if self.pad_requests else n_reqs
        regime = next(name for limit, name in self.rule if limit is None or Tpad <= limit)
        return regime, Tpad, Rpad


CUDA_GRAPH = Padding()


def exec_features(batch, padding=CUDA_GRAPH):
    """batch: [(num_scheduled_tokens, num_computed_tokens_before, num_tokens), ...].
    Returns (regime, feature vector) for the execute (accelerator) time."""
    T = 0
    n_dec = 0
    attn_pre = 0.0   # prefill query x key pairs (causal within the chunk), in M
    kv_dec = 0       # decode: KV tokens read, in k
    for n, c, _ in batch:
        T += n
        if n == 1:
            n_dec += 1
            kv_dec += c + 1
        else:
            attn_pre += n * (c + n / 2)
    regime, Tpad, Rpad = padding.pad(T, len(batch))
    return regime, [1.0, Tpad / 1e3, attn_pre / 1e6, kv_dec / 1e3, Rpad / 10]


# reqs_10: request count, padded as the runner pads it (unpadded on the GPU)
EXEC_FEATURES = ["const", "tokens_padded_k", "prefill_attn_Mpairs", "decode_kv_k", "reqs_10"]


def sched_features(n_scheduled, n_waiting, n_pinned, new_prompt_blocks):
    """schedule() CPU time: scans of the running / waiting / pinned lists (counts before the step;
    n_scheduled stands in for running) and prefix-cache lookups of newly admitted prompts."""
    return [1.0, n_scheduled / 10, n_waiting / 10, n_pinned / 10, new_prompt_blocks / 1e3]


SCHED_FEATURES = ["const", "scheduled_10", "waiting_10", "pinned_10", "new_prompt_kblocks"]


def update_features(n_scheduled, n_finished):
    return [1.0, n_scheduled / 10, n_finished]


UPDATE_FEATURES = ["const", "scheduled_10", "finished"]


def gap_features(n_added, added_prompt_tokens):
    """Time from the end of update_from_output to the next schedule(): output queue, and requests
    added in between (the request's block hashes are computed in the engine's input thread)."""
    return [1.0, n_added, added_prompt_tokens / 1e4]


GAP_FEATURES = ["const", "added", "added_prompt_10k"]


def _dot(c, x):
    return max(0.0, sum(a * b for a, b in zip(c, x)))


class TimingModel:
    def __init__(self, path):
        m = json.load(open(path))
        self.meta = m.get("meta", {})
        self.padding = Padding(m.get("padding"))
        self.exec = m["exec"]            # {regime: coef}: "graph"/"eager" (GPU) or "xla" (TPU)
        self.sched = m["sched"]
        self.update = m["update"]
        self.gap = m["gap"]
        self.fe = m["frontend"]          # {"in": [a, b_per_10k], "first": [...], "last": [...]}

    def exec_time(self, batch):
        regime, x = exec_features(batch, self.padding)
        return _dot(self.exec[regime], x)

    def sched_time(self, *a):
        return _dot(self.sched, sched_features(*a))

    def update_time(self, *a):
        return _dot(self.update, update_features(*a))

    def gap_time(self, *a):
        return _dot(self.gap, gap_features(*a))

    def frontend_in(self, prompt_len):
        a, b = self.fe["in"]
        return a + b * prompt_len / 1e4

    def frontend_first(self, prompt_len):
        a, b = self.fe["first"]
        return a + b * prompt_len / 1e4

    def frontend_last(self, prompt_len):
        a, b = self.fe["last"]
        return a + b * prompt_len / 1e4
