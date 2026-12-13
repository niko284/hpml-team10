"""Policy names from continuum_gpu a7e4e8e mapped to the unified scheduler."""
from pathlib import Path

BATCH = {"paper_ttl": "zero", "bnow": "now", "ema": "ema", "dist": "dist"}
POLICIES = ("baseline", "continuum", "always_hold", "cost_release", *BATCH)


def configure_policy(policy, pin_ttl=None, kappa=None, prefill_tps=None,
                     cost_table=None, b_halflife=None):
    if policy not in POLICIES:
        raise ValueError(policy)
    if policy == "baseline":
        return "fcfs", {}
    if policy == "continuum":
        cfg = dict(ttl="static", static_ttl=2 if pin_ttl is None else pin_ttl)
    elif policy == "cost_release":
        if prefill_tps is None:
            raise ValueError("cost_release requires --prefill-tps")
        cfg = dict(ttl=policy, kappa=1 if kappa is None else kappa, prefill_tps=prefill_tps)
    elif policy in BATCH:
        if not cost_table or not Path(cost_table).is_file():
            raise ValueError("provide a calibrated --cost-table")
        cfg = dict(ttl="table", profile=str(Path(cost_table).resolve()), batch=BATCH[policy],
                   halflife=20 if b_halflife is None else b_halflife)
    else:
        cfg = dict(ttl=policy)
    return "continuum", {"continuum": cfg}
