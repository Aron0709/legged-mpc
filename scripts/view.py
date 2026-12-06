"""Live MuJoCo viewer: the Go1 trotting under the convex MPC (or the PPO baseline).

On macOS the passive viewer needs ``mjpython`` (ships with the mujoco wheel):
    mjpython scripts/view.py                                   # MPC, nominal conditions
    mjpython scripts/view.py --payload 6 --friction 0.2        # MPC that knows mass and mu
    mjpython scripts/view.py --controller mpc_nominal --friction 0.2
    mjpython scripts/view.py --controller rl_flat --payload 6
    python scripts/view.py ...                                 # Linux / Windows
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from legged_mpc.evaluate import CONTROLLERS, make_controller
from legged_mpc.model import SimConfig, load_model
from legged_mpc.sim import reset_state


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--controller", default="mpc_aware", choices=CONTROLLERS)
    p.add_argument("--payload", type=float, default=0.0, help="extra trunk mass (kg)")
    p.add_argument("--friction", type=float, default=0.6)
    p.add_argument("--command", type=float, default=0.5, help="forward speed (m/s)")
    p.add_argument("--seconds", type=float, default=10.0, help="episode length")
    p.add_argument("--rl-dir", type=Path, default=Path("models"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import mujoco.viewer

    sim = SimConfig(friction=args.friction, payload_kg=args.payload)
    model = load_model(sim)
    data = mujoco.MjData(model)
    ctrl = make_controller(args.controller, model, sim, args.rl_dir)
    cmd = np.array([args.command, 0.0])
    dt = model.opt.timestep
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 2.0, -15.0, 120.0
        episode = 0
        while viewer.is_running():
            reset_state(model, data, np.random.default_rng(args.seed + episode), 0.05)
            ctrl.reset()
            print(f"episode {episode}: {args.controller}, payload {args.payload} kg, "
                  f"mu {args.friction}, command {args.command} m/s", flush=True)
            t_end = args.seconds
            while viewer.is_running() and data.time < t_end:
                t0 = time.perf_counter()
                for _ in range(10):  # 10 physics steps (10 ms) per frame
                    mujoco.mj_step1(model, data)
                    data.ctrl[:] = ctrl(data, cmd, 0.0)
                    mujoco.mj_step2(model, data)
                if data.qpos[2] < 0.15:
                    print("  fell", flush=True)
                    break
                with viewer.lock():
                    viewer.cam.lookat[:] = data.qpos[:3]
                viewer.sync()
                time.sleep(max(0.0, 10 * dt - (time.perf_counter() - t0)))
            episode += 1


if __name__ == "__main__":
    main()
