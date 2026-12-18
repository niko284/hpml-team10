"""Compare the proposed job with the frozen physical run records before launching servers."""

import tempfile
from pathlib import Path


def validate(app, which, cfg):
    codex = which == "codex"
    check = app.check
    refs = [
        r
        for r in app.read(app.ROOT / "comparisons.json")
        if r["args"]["source"] == which
    ]
    expected = (
        {
            ("a100", p, 1)
            for p in (
                "baseline",
                "always_hold",
                "continuum",
                "paper_ttl",
                "cost_release",
            )
        }
        if codex
        else {
            (d, p, r)
            for d in ("l4", "v5e", "v6e")
            for p in app.matched.POLICIES
            for r in (1, 2, 3)
        }
    )
    check(
        {(r["device"], r["policy"], r["repeat"]) for r in refs} == expected
        and len(refs) == len(expected),
        "Incomplete reference panel",
    )
    args = dict(
        cfg["args"],
        session_rate=None,
        base_url="http://localhost:8000",
        model="Qwen3-4B",
    )
    base = app.flags(which, {})
    cap = int(base[base.index("--num-gpu-blocks-override") + 1]) * int(
        base[base.index("--block-size") + 1]
    )
    check(
        "--scheduler-reserve-full-isl" in base and "--no-async-scheduling" not in base,
        "Wrong admission/scheduling",
    )
    invariant = app.gpu_environment(which).get("VLLM_BATCH_INVARIANT") == "1"
    for ref in refs:
        label = ref["source"]
        check(
            ref["args"] == args and ref["trace"] == cfg["trace_sha256"],
            f"Replay inputs differ from {label}",
        )
        check(
            ref["gap"] == (None if codex else app.sha(app.BENCH / app.GAP)),
            f"Gap hash mismatch for {label}",
        )
        check(
            ref["kv"] == cap
            and all(ref[k] == cfg[k] for k in ["requests", "prompt", "output"]),
            f"Wrong geometry for {label}",
        )
        flags = ref["server_args"]
        if "--scheduling-policy" in flags:
            flags = flags[: flags.index("--scheduling-policy")]
        check(base[: len(flags)] == flags, f"Base server flags differ from {label}")
        if ref["device"] in ("l4", "a100"):
            check(invariant == ref["batch_invariant"], f"GPU mode differs from {label}")
    if codex:
        check(
            set(app.plan(which)) == {(p, 1) for p in ("bnow", "ema", "dist")},
            "Unexpected Codex policy list",
        )
        for p, b in [("bnow", "now"), ("ema", "ema"), ("dist", "dist")]:
            opt = app.options(which, p, None)
            check(
                opt
                == dict(
                    ttl="table",
                    profile=str(app.ROOT / "codex_table.json"),
                    batch=b,
                    halflife=10,
                ),
                "Invalid Codex policy",
            )
    else:
        check(
            set(app.plan(which)) == {(p, r) for _, p, r in expected},
            "Wrong matched policy list",
        )
        # Device-specific numerical costs must be fit on the new A100. Check the policy
        # configuration using each reference's own throughput in place of the new fit.
        with tempfile.TemporaryDirectory() as tmp:
            cal = Path(tmp)
            for ref in refs:
                original = ref["policy_config"]
                if not original:
                    check(ref["policy"] == "baseline", "Missing config")
                app.write(
                    cal / "fit.json", {"prefill_tps": original.get("prefill_tps")}
                )
                trial = app.options(which, ref["policy"], cal)
                for key, value in trial.items():
                    if key in ("history", "profile"):
                        check(
                            original[key]
                            and Path(value).name == Path(original[key]).name
                            or (
                                key == "profile"
                                and ref["policy"] == "cost"
                                and original[key]
                            ),
                            "Wrong policy input",
                        )
                    else:
                        check(
                            original[key] == value,
                            f"Policy mismatch in {ref['source']} for {key}",
                        )
    app.say(
        f"Verified workload and settings against {len(refs)} archived hardware runs. KV capacity {cap:,}."
    )
