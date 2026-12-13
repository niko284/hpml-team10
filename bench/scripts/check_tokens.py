"""Run identical greedy two-turn probes on each policy, comparing within one device."""
import json
import sys
import urllib.request
from pathlib import Path


def probe():
    outputs = []
    for job in range(3):
        prompt = list(range(1000 + job * 512, 1256 + job * 512))
        for turn in range(2):
            body = dict(model="Qwen3-4B", prompt=prompt, max_tokens=16, min_tokens=16,
                        ignore_eos=True, temperature=0, return_token_ids=True,
                        job_id=f"check-{job}", is_last_step=bool(turn),
                        this_func_call="" if turn else "ls")
            req = urllib.request.Request("http://localhost:8000/v1/completions",
                                         json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as response:
                data = json.load(response)
            tokens = data["choices"][0]["token_ids"]
            if len(tokens) != 16 or data["usage"]["prompt_tokens"] != len(prompt):
                raise RuntimeError("inconsistent token counts")
            if turn and data["usage"]["prompt_tokens_details"]["cached_tokens"] <= 0:
                raise RuntimeError("prefix not reused")
            outputs.append(tokens)
            prompt = prompt + tokens + [101, 102]
    return outputs


if __name__ == "__main__":
    out = Path(sys.argv[1])
    result = probe()
    out.write_text(json.dumps(result))
    if len(sys.argv) > 2 and json.loads(Path(sys.argv[2]).read_text()) != result:
        raise SystemExit("greedy token IDs differ from baseline")
    print("passed six requests including three cached returns")
