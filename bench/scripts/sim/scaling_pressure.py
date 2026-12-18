"""Choose pressure controls by seed-0 Continuum TTL alone, then assess seeds 2 and 3."""
import time
from collections import defaultdict

from scaling_report import OUT, SHOW, load, publish

TARGET = {"l4": 2.918, "v5e": 2.863, "a100": 2.760, "v6e": 2.720}


def controls(plan, rows):
    cells = defaultdict(dict)
    measured = {}
    for name, j in plan.items():
        if j["policy"] != "cost":
            continue
        cell = tuple(j[k] for k in ("device", "source", "series", "agents"))
        tokens = j["blocks"] * 32
        if j["seed"] == 0:
            cells[cell][tokens] = name
        if name in rows:
            measured[cell, tokens, j["seed"]] = rows[name]["pressure_mean"]
    selected = []
    for cell, options in sorted(cells.items()):
        if any(k not in rows for k in options.values()):
            continue
        device, source, series, agents = cell
        target = TARGET[device]
        best = min(options, key=lambda t: (abs(measured[cell, t, 0] - target), t))
        pilot = measured[cell, best, 0]
        checks = [measured.get((cell, best, s)) for s in (2, 3)]
        selected.append(dict(device=device, source=source, series=series, agents=agents,
            tested_KV=" / ".join(map(str, sorted(options))), target=target, KV_tokens=best,
            pilot_pressure=pilot, pilot_within_10pct=abs(pilot / target - 1) <= 0.1,
            seed2_pressure=checks[0], seed3_pressure=checks[1],
            both_within_10pct=all(abs(p / target - 1) <= .1 for p in checks)
            if None not in checks else "pending"))
    return selected


def main():
    plan = load(OUT / "plan.json")
    refs = {k for k, j in plan.items() if j["policy"] == "cost"}
    rows = {}
    while True:
        for path in (OUT / "ok").glob("*-cost.json"):
            if path.stem in refs and path.stem not in rows:
                rows[path.stem] = load(path)
        anchors = [dict(device=r["device"], source=r["source"], tokens=r["kv_tokens"],
                        pressure=r["pressure_mean"], target=TARGET[r["device"]],
                        return_B=r["return_B"], decode_B=r["decode_B"],
                        status="within 10%" if abs(r["pressure_mean"] / TARGET[r["device"]] - 1) <= .1
                        else "above" if r["pressure_mean"] > TARGET[r["device"]] else "below")
                   for _, r in sorted(rows.items()) if r["phase"] == 0]
        publish("pilot_pressure.csv", anchors)
        publish("pressure_controls.csv", controls(plan, rows))
        if rows.keys() == refs or (OUT / "STOP").exists() or any((OUT / "failed").glob("*.json")):
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
