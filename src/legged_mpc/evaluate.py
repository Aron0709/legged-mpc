"""Seeded evaluation grid: payload x friction x controller.

Controllers:
    mpc_nominal  convex MPC that believes the nominal mass (12.74 kg) and mu = 0.6
    mpc_aware    the same MPC given the true total mass and the true friction coefficient
    rl_flat      PPO policy ``go1_ppo`` from quadruped-rl (flat ground, mild randomization)
    rl_rough     PPO policy ``go1_rough_s0`` from quadruped-rl (rough terrain + pushes)

Every (controller, payload, friction, seed) episode uses the same seed -> same command and
initial joint noise, so the controllers see identical trials.

Example:
    python -m legged_mpc.evaluate --trials 20 --workers 2 --out results/grid.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from legged_mpc.controller import ControllerConfig, MPCController
from legged_mpc.model import SimConfig, load_model, total_mass
from legged_mpc.sim import Controller, EpisodeConfig, run_episode

PAYLOADS = (0.0, 3.0, 6.0)
FRICTIONS = (0.6, 0.3, 0.2)
CONTROLLERS = ("mpc_nominal", "mpc_aware", "rl_flat", "rl_rough")
NOMINAL_MU = 0.6
DEFAULT_RL_DIR = Path("models")
RL_RUNS = {"rl_flat": "go1_ppo", "rl_rough": "go1_rough_s0"}


@dataclass(frozen=True)
class Cell:
    controller: str
    payload_kg: float
    friction: float


def make_controller(name: str, model: Any, sim: SimConfig, rl_dir: Path) -> Controller:
    if name.startswith("mpc"):
        cfg = ControllerConfig()
        if name == "mpc_aware":
            cfg.mpc.mu = sim.friction
            return MPCController(model, cfg, model_mass=total_mass(model))
        cfg.mpc.mu = NOMINAL_MU
        return MPCController(model, cfg, model_mass=total_mass(model) - sim.payload_kg)
    if name in RL_RUNS:
        from legged_mpc.rl_policy import RLController, load_policy

        return RLController(model, load_policy(rl_dir / RL_RUNS[name]))
    raise ValueError(f"unknown controller {name!r}")


def run_cell(cell: Cell, seeds: list[int], ep: EpisodeConfig, rl_dir: Path) -> list[dict[str, Any]]:
    sim = SimConfig(friction=cell.friction, payload_kg=cell.payload_kg)
    model = load_model(sim)
    ctrl = make_controller(cell.controller, model, sim, rl_dir)
    out = []
    for s in seeds:
        r = run_episode(model, ctrl, s, ep).to_dict()
        r.update(controller=cell.controller, payload_kg=cell.payload_kg, friction=cell.friction)
        out.append(r)
    return out


def _worker(args: tuple[Cell, list[int], EpisodeConfig, Path]) -> list[dict[str, Any]]:
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    return run_cell(*args)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per cell: falls, velocity error (non-fallen and all), slip events per 10 s."""
    cells: dict[tuple[str, float, float], list[dict[str, Any]]] = {}
    for r in rows:
        cells.setdefault((r["controller"], r["payload_kg"], r["friction"]), []).append(r)
    out = []
    for (c, p, f), rs in cells.items():
        falls = sum(r["fell"] for r in rs)
        ok = [r for r in rs if not r["fell"]]
        dur = np.array([r["fall_time"] for r in rs])
        slips = np.array([r["slip_events"] for r in rs]) / dur * 10.0
        out.append({
            "controller": c, "payload_kg": p, "friction": f, "trials": len(rs),
            "falls": falls,
            "vel_error_mean": float(np.mean([r["vel_error"] for r in ok])) if ok else None,
            "vel_error_std": float(np.std([r["vel_error"] for r in ok])) if ok else None,
            "mean_vx_over_cmd": float(np.mean([r["mean_vx"] / r["command_vx"] for r in ok]))
            if ok else None,
            "slip_events_per_10s": float(np.mean(slips)),
            "slip_distance_m": float(np.mean([r["slip_distance"] for r in rs])),
            "mean_height": float(np.mean([r["mean_height"] for r in ok])) if ok else None,
        })
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--controllers", nargs="+", default=list(CONTROLLERS))
    p.add_argument("--payloads", nargs="+", type=float, default=list(PAYLOADS))
    p.add_argument("--frictions", nargs="+", type=float, default=list(FRICTIONS))
    p.add_argument("--rl-dir", type=Path, default=DEFAULT_RL_DIR,
                   help="directory with the go1_ppo / go1_rough_s0 run folders")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("results/grid.json"))
    args = p.parse_args(argv)

    ep = EpisodeConfig(seconds=args.seconds)
    seeds = list(range(args.seed0, args.seed0 + args.trials))
    jobs = [(Cell(c, pl, f), seeds, ep, args.rl_dir)
            for c in args.controllers for pl in args.payloads for f in args.frictions]
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    if args.workers > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(args.workers) as pool:
            for res in pool.imap_unordered(_worker, jobs):
                rows.extend(res)
                print(f"[{time.time() - t0:6.0f}s] {res[0]['controller']} payload "
                      f"{res[0]['payload_kg']} mu {res[0]['friction']}: "
                      f"{sum(r['fell'] for r in res)}/{len(res)} falls", flush=True)
    else:
        for job in jobs:
            res = _worker(job)
            rows.extend(res)
            print(f"[{time.time() - t0:6.0f}s] {job[0]}: "
                  f"{sum(r['fell'] for r in res)}/{len(res)} falls", flush=True)
    summary = summarize(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"trials": args.trials, "seed0": args.seed0, "episode": ep.__dict__,
            "wall_seconds": time.time() - t0, "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}
    args.out.write_text(json.dumps({"meta": meta, "summary": summary, "episodes": rows},
                                   indent=1))
    for s in sorted(summary, key=lambda r: (r["payload_kg"], -r["friction"], r["controller"])):
        print(s)


if __name__ == "__main__":
    main()
