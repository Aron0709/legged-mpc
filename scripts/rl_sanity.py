"""Check that porting the PPO policy into this sim did not break it.

quadruped-rl trained with a 4 ms physics step, MuJoCo position actuators (PD inside the
integrator) and an effective foot/floor friction of 1.0 (floor default) scaled by U(0.5, 1.25).
This project runs everything at 1 ms with the PD law evaluated in Python. This script runs the
policy at 4 ms and 1 ms on the same seeds and reports falls / velocity error / v/cmd.

    python scripts/rl_sanity.py --trials 10 --out results/rl_sanity.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from legged_mpc.evaluate import RL_RUNS
from legged_mpc.model import SimConfig, load_model
from legged_mpc.rl_policy import RLController, load_policy
from legged_mpc.sim import EpisodeConfig, run_episode


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--rl-dir", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("results/rl_sanity.json"))
    args = p.parse_args(argv)
    import torch

    torch.set_num_threads(1)
    rows = []
    for name, run in RL_RUNS.items():
        policy = load_policy(args.rl_dir / run)
        for dt in (0.004, 0.001):
            for mu in (1.0, 0.6):
                model = load_model(SimConfig(timestep=dt, friction=mu))
                ctrl = RLController(model, policy)
                rs = [run_episode(model, ctrl, s, EpisodeConfig()) for s in
                      range(1000, 1000 + args.trials)]
                ok = [r for r in rs if not r.fell]
                row = {"policy": name, "timestep": dt, "friction": mu, "trials": len(rs),
                       "falls": len(rs) - len(ok),
                       "vel_error": float(np.mean([r.vel_error for r in ok])) if ok else None,
                       "v_over_cmd": float(np.mean([r.mean_vx / r.command_vx for r in ok]))
                       if ok else None}
                print(row, flush=True)
                rows.append(row)
    args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
