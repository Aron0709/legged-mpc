"""Turn ``results/grid.json`` into the Markdown tables used in the README.

    python scripts/make_tables.py results/grid.json > results/tables.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ORDER = ("rl_flat", "rl_rough", "mpc_nominal", "mpc_aware")


def fmt(x: float | None, nd: int = 3) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def main() -> None:
    grid = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "results/grid.json").read_text())
    summ = grid["summary"]
    n = grid["meta"]["trials"]
    payloads = sorted({s["payload_kg"] for s in summ})
    frictions = sorted({s["friction"] for s in summ}, reverse=True)
    ctrls = [c for c in ORDER if any(s["controller"] == c for s in summ)]
    by = {(s["controller"], s["payload_kg"], s["friction"]): s for s in summ}

    print(f"### Falls (out of {n})\n")
    print("| controller | " + " | ".join(f"{p:g} kg, μ {f:g}" for p in payloads
                                         for f in frictions) + " |")
    print("|---|" + "---|" * (len(payloads) * len(frictions)))
    for c in ctrls:
        cells = [str(by[(c, p, f)]["falls"]) for p in payloads for f in frictions]
        print(f"| {c} | " + " | ".join(cells) + " |")

    print("\n### Per-cell detail\n")
    print("| payload | μ | controller | falls | vel. error (m/s) | v / cmd | slip events / 10 s "
          "| slip distance (m) | trunk height (m) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for p in payloads:
        for f in frictions:
            for c in ctrls:
                s = by[(c, p, f)]
                err = ("–" if s["vel_error_mean"] is None else
                       f"{s['vel_error_mean']:.3f} ± {s['vel_error_std']:.3f}")
                print(f"| {p:g} kg | {f:g} | {c} | {s['falls']}/{s['trials']} | {err} | "
                      f"{fmt(s['mean_vx_over_cmd'], 2)} | {s['slip_events_per_10s']:.0f} | "
                      f"{s['slip_distance_m']:.2f} | {fmt(s['mean_height'])} |")


if __name__ == "__main__":
    main()
