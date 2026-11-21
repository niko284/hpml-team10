"""Smoke test for a running vLLM / vllm-continuum server.

Simulates one agent job: turn 1 asks for a single ```bash``` tool call, we
"run the tool" by sleeping, then turn 2 resends the full history. Prints
latency per turn and the server's prefix-cache counters so we can see whether
turn 2 reused turn 1's KV cache.

Continuum only pins a request's KV cache when (a) the request carries a job_id,
(b) is_last_step is false, and (c) the output contains exactly one ```bash```
block (its ToolCallParser). This script satisfies all three.
"""

import argparse
import re
import time

import requests

SYSTEM = (
    "You are a coding agent. Every reply must contain exactly one tool call, "
    "formatted as a markdown code block tagged bash, and nothing else."
)


def prefix_cache_counters(base_url: str) -> dict[str, float]:
    text = requests.get(f"{base_url}/metrics", timeout=10).text
    out = {}
    for name in ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total"):
        m = re.search(rf"^{name}{{[^}}]*}} ([0-9.e+]+)$", text, re.M)
        out[name.split(":")[1]] = float(m.group(1)) if m else float("nan")
    return out


def chat(base_url, model, messages, job_id, is_last_step, max_tokens):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        # Qwen3 thinking mode would spend the token budget on <think>.
        "chat_template_kwargs": {"enable_thinking": False},
        "job_id": job_id,
        "is_last_step": is_last_step,
    }
    t0 = time.perf_counter()
    r = requests.post(f"{base_url}/v1/chat/completions", json=body, timeout=300)
    r.raise_for_status()
    dt = time.perf_counter() - t0
    data = r.json()
    return data["choices"][0]["message"]["content"], data["usage"], dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--job-id", default="smoke-job-0")
    p.add_argument("--tool-seconds", type=float, default=1.0,
                   help="simulated tool latency; Continuum pins for 2s")
    args = p.parse_args()

    # Long-ish shared context so a prefix hit vs. miss is visible.
    context = "Repository file listing:\n" + "\n".join(
        f"src/module_{i}/file_{j}.py" for i in range(40) for j in range(10))
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": context + "\n\nFind the file that defines `parse_config`."},
    ]

    before = prefix_cache_counters(args.base_url)
    out1, usage1, dt1 = chat(args.base_url, args.model, messages, args.job_id, False, 64)
    print(f"turn 1: {dt1:.3f}s prompt={usage1['prompt_tokens']} out={usage1['completion_tokens']}")
    print(f"  output: {out1!r}")
    print(f"  bash blocks parsed: {len(re.findall(r'```bash\s*\n(.*?)\n```', out1, re.S))} (Continuum needs exactly 1)")

    time.sleep(args.tool_seconds)  # the "tool call"

    mid = prefix_cache_counters(args.base_url)
    messages += [
        {"role": "assistant", "content": out1},
        {"role": "user", "content": "Tool output:\nsrc/module_7/file_3.py:12: def parse_config(path):\nNow finish."},
    ]
    out2, usage2, dt2 = chat(args.base_url, args.model, messages, args.job_id, True, 64)
    after = prefix_cache_counters(args.base_url)
    print(f"turn 2: {dt2:.3f}s prompt={usage2['prompt_tokens']} out={usage2['completion_tokens']}")

    q = after["prefix_cache_queries_total"] - mid["prefix_cache_queries_total"]
    h = after["prefix_cache_hits_total"] - mid["prefix_cache_hits_total"]
    print(f"turn 2 prefix cache: {h:.0f}/{q:.0f} tokens hit ({h / q:.1%})" if q else "no prefix-cache metrics")
    print(f"totals since start: {before} -> {after}")


if __name__ == "__main__":
    main()
