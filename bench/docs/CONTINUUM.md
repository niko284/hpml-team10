# Continuum: public code vs. paper, and our patch

Fork: github.com/Hanchenli/vllm-continuum @ `316a587` ("preview" release). It is vLLM v0.10.2 plus
Python-only changes. A tree diff shows `csrc/`, `cmake/`, `CMakeLists.txt` and `requirements/` are
byte-identical to the v0.10.2 tag.

## Where the code lives

- `vllm/v1/core/estimate_with_func.py`: `ToolCallEstimator` (TTL decision), `ToolCallParser`,
  `Continuum_Recorder` (writes `scheduler_timestamps`).
- `vllm/v1/core/sched/scheduler.py`: pins a finished request's blocks in `_free_blocks`. It unpins on
  TTL expiry or when the same `job_id` returns.
- `vllm/v1/core/sched/request_queue.py`, `vllm/config/scheduler.py`: `--scheduling-policy continuum`.
- Request fields `job_id`, `is_last_step`, `this_func_call`: top-level in the `/v1/completions` and
  `/v1/chat/completions` JSON body.

## Behavior of the public code

- **The TTL is a fixed 2 s** (`FIXED_THRESHOLD_CONTINUUM`). A request is pinned for 2 s if its tool's
  running-average latency is ≤ 2 s or unknown, otherwise it isn't pinned. There is no turn-count or
  latency-distribution TTL as described in the paper.
- **The tool name is parsed from the model output.** It needs exactly one ` ```bash ` block
  (mini-swe-agent format), keyed by the command's first word. Otherwise there's no pin. A trace replay
  generates filler tokens, so without our patch Continuum would never pin and would silently behave like
  the baseline.
- **TTL expiry is checked at the start of each scheduler step.** On an idle engine a pin can outlive its
  TTL until the next request arrives. This is harmless without load; under load steps run continuously.
- **Learned tool latencies live in server memory**, so `sweep.sh` restarts the server for every run.

## Our changes

A client-supplied `this_func_call` takes precedence over parsing the output; `""` means "no tool call
this turn" (no pin). The replayer sends the tool the original agent actually called next. mini-swe-agent
(Continuum's own harness) never sets the field, so its behavior is unchanged.

The RTX 5080 pilot applied this as a patch to vllm-continuum @ `316a587` (diff sha256 `0a8d2a8b…`).
All later runs use the team's vLLM fork (branch `team10`: upstream vLLM `7b77ed5` + a port of Continuum
including this change and fixes for crashes in the original); `CONTINUUM_PORT.md` in the fork lists every
difference from the public code.
