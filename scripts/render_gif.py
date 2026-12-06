"""Render the before-vs-after GIF: the old controller (left) and the new one (right), same trial.

Selection rule (deterministic, documented in the README), applied to ``results/grid.json``:
  1. Cell: among the edge-case cells (payload > 0 or friction < 0.6), take the one with the
     largest (falls_old - falls_new); ties -> heavier payload, then lower friction.
  2. Seed: the lowest seed in that cell where the old controller fell and the new one did not.
     If there is none, the lowest seed with the largest (vel_error_old - vel_error_new).
The episode is replayed with the same seed (so the same command and initial joint noise).

    python scripts/render_gif.py --old rl_flat --new mpc_aware --out media/before_after.gif
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np

from legged_mpc.evaluate import make_controller
from legged_mpc.model import SimConfig, load_model
from legged_mpc.sim import EpisodeConfig, run_episode


def pick(grid: dict[str, Any], old: str, new: str) -> tuple[float, float, int, str]:
    summ = {(s["controller"], s["payload_kg"], s["friction"]): s for s in grid["summary"]}
    cells = sorted({(p, f) for (_, p, f) in summ if p > 0 or f < 0.6})
    best = max(cells, key=lambda c: (summ[(old, *c)]["falls"] - summ[(new, *c)]["falls"],
                                     c[0], -c[1]))
    eps = {(r["controller"], r["seed"]): r for r in grid["episodes"]
           if (r["payload_kg"], r["friction"]) == best}
    seeds = sorted({s for (_, s) in eps})
    fell = [s for s in seeds if eps[(old, s)]["fell"] and not eps[(new, s)]["fell"]]
    if fell:
        return best[0], best[1], fell[0], "old fell, new did not"

    def gap(s: int) -> float:
        a, b = eps[(old, s)]["vel_error"], eps[(new, s)]["vel_error"]
        return float(a - b)

    seed = max(seeds, key=lambda s: (gap(s), -s))
    return best[0], best[1], seed, "no seed where only the old one fell; largest error gap"


def frames_for(name: str, payload: float, mu: float, seed: int, seconds: float, rl_dir: Path,
               size: tuple[int, int], fps: int) -> tuple[list[np.ndarray], bool]:
    sim = SimConfig(friction=mu, payload_kg=payload)
    model = load_model(sim)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, size[1])
    model.vis.global_.offheight = max(model.vis.global_.offheight, size[0])
    ctrl = make_controller(name, model, sim, rl_dir)
    renderer = mujoco.Renderer(model, height=size[0], width=size[1])
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.6, 120.0, -15.0
    every = int(round(1.0 / (fps * model.opt.timestep)))
    frames: list[np.ndarray] = []

    def on_step(data: mujoco.MjData, k: int) -> None:
        if k % every == 0:
            cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.25]
            renderer.update_scene(data, cam)
            frames.append(renderer.render().copy())

    r = run_episode(model, ctrl, seed, EpisodeConfig(seconds=seconds), on_step=on_step)
    renderer.close()
    while len(frames) < int(seconds * fps):  # freeze the last frame after a fall
        frames.append(frames[-1])
    return frames, r.fell


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", type=Path, default=Path("results/grid.json"))
    p.add_argument("--old", default="rl_flat")
    p.add_argument("--new", default="mpc_aware")
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--rl-dir", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("media/before_after.gif"))
    args = p.parse_args(argv)

    grid = json.loads(args.grid.read_text())
    payload, mu, seed, why = pick(grid, args.old, args.new)
    print(f"cell payload {payload} kg, mu {mu}, seed {seed} ({why})")
    size = (240, 320)
    left, fell_old = frames_for(args.old, payload, mu, seed, args.seconds, args.rl_dir, size,
                                args.fps)
    right, fell_new = frames_for(args.new, payload, mu, seed, args.seconds, args.rl_dir, size,
                                 args.fps)
    print(f"{args.old} fell: {fell_old}, {args.new} fell: {fell_new}")
    sep = np.full((size[0], 4, 3), 255, dtype=np.uint8)
    out = [np.concatenate([a, sep, b], axis=1) for a, b in zip(left, right, strict=False)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, out[::2], duration=2.0 / args.fps, loop=0)
    meta = {"payload_kg": payload, "friction": mu, "seed": seed, "rule": why,
            "old": args.old, "new": args.new, "old_fell": fell_old, "new_fell": fell_new}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
