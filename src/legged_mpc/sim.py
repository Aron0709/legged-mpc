"""Episode runner and metrics shared by every controller.

A controller is any callable ``(data, v_cmd_body, yaw_rate) -> tau[12]`` with a ``reset()``;
it is called once per 1 kHz physics step between ``mj_step1`` and ``mj_step2``, so it sees
kinematics that are consistent with the current state.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import mujoco
import numpy as np
from numpy.typing import NDArray

from legged_mpc.model import DEFAULT_POSE, RobotIds, robot_ids

FloatArray = NDArray[np.float64]


class Controller(Protocol):
    def reset(self) -> None: ...

    def __call__(self, data: mujoco.MjData, v_cmd_body: FloatArray,
                 yaw_rate: float = 0.0) -> FloatArray: ...


@dataclass
class EpisodeConfig:
    seconds: float = 10.0
    warmup: float = 2.0  # velocity error is measured after this
    cmd_range: tuple[float, float] = (0.3, 0.8)  # forward speed command, m/s
    reset_noise: float = 0.05  # rad, uniform on every joint
    min_height: float = 0.15  # trunk origin height (m) below which the robot has fallen
    min_upright: float = 0.5  # cos(tilt) below this is a fall (~60 deg)
    slip_speed: float = 0.1  # m/s, sliding speed at a foot's contact point counted as slipping
    slip_min_ms: int = 20  # a slip event must last this many consecutive physics steps (20 ms)


@dataclass
class EpisodeResult:
    seed: int
    command_vx: float
    fell: bool
    fall_time: float  # s, = seconds if no fall
    vel_error: float  # mean |v_xy(body) - cmd| after warm-up, until the end or the fall
    mean_vx: float
    slip_events: int
    slip_distance: float  # m, contact-point travel while sliding faster than slip_speed
    mean_height: float
    max_tilt_deg: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def foot_contacts(data: mujoco.MjData, ids: RobotIds) -> NDArray[np.bool_]:
    contact = np.zeros(4, dtype=bool)
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 == ids.floor_geom or c.geom2 == ids.floor_geom:
            other = c.geom2 if c.geom1 == ids.floor_geom else c.geom1
            hit = np.nonzero(ids.foot_geoms == other)[0]
            if hit.size:
                contact[hit[0]] = True
    return contact


def foot_slip_speeds(model: mujoco.MjModel, data: mujoco.MjData, ids: RobotIds,
                     jac: FloatArray | None = None) -> FloatArray:
    """Horizontal speed of the foot's material point at the floor contact, NaN if no contact.

    This is the actual sliding speed: a foot sphere that rolls without slipping has zero speed
    at its contact point even though its centre moves.
    """
    jac = np.zeros((3, model.nv)) if jac is None else jac
    out = np.full(4, np.nan)
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 != ids.floor_geom and c.geom2 != ids.floor_geom:
            continue
        other = c.geom2 if c.geom1 == ids.floor_geom else c.geom1
        hit = np.nonzero(ids.foot_geoms == other)[0]
        if not hit.size:
            continue
        mujoco.mj_jac(model, data, jac, None, c.pos, int(model.geom_bodyid[other]))
        out[hit[0]] = float(np.linalg.norm((jac @ data.qvel)[:2]))
    return out


def reset_state(model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator,
                noise: float) -> None:
    ids = robot_ids(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = ids.home_qpos
    data.qpos[7:] = DEFAULT_POSE + rng.uniform(-noise, noise, 12)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def run_episode(model: mujoco.MjModel, controller: Controller, seed: int,
                cfg: EpisodeConfig | None = None, command_vx: float | None = None,
                on_step: Callable[[mujoco.MjData, int], None] | None = None) -> EpisodeResult:
    """Run one seeded episode. ``on_step(data, k)`` is called after every physics step."""
    cfg = cfg or EpisodeConfig()
    rng = np.random.default_rng(seed)
    vx_cmd = float(rng.uniform(*cfg.cmd_range)) if command_vx is None else command_vx
    data = mujoco.MjData(model)
    reset_state(model, data, rng, cfg.reset_noise)
    controller.reset()
    ids = robot_ids(model)
    cmd = np.array([vx_cmd, 0.0])
    dt = model.opt.timestep
    n_steps = int(round(cfg.seconds / dt))
    warm = int(round(cfg.warmup / dt))
    jac = np.zeros((3, model.nv))
    slip_run = np.zeros(4, dtype=int)
    slip_events = 0
    slip_distance = 0.0
    vel_err: list[float] = []
    vxs: list[float] = []
    heights: list[float] = []
    max_tilt = 0.0
    fell, fall_time = False, cfg.seconds
    for k in range(n_steps):
        mujoco.mj_step1(model, data)
        data.ctrl[:] = controller(data, cmd, 0.0)
        mujoco.mj_step2(model, data)
        if on_step is not None:
            on_step(data, k)
        rot = data.xmat[ids.trunk].reshape(3, 3)
        upright = float(rot[2, 2])
        max_tilt = max(max_tilt, float(np.degrees(np.arccos(np.clip(upright, -1.0, 1.0)))))
        if data.qpos[2] < cfg.min_height or upright < cfg.min_upright:
            fell, fall_time = True, (k + 1) * dt
            break
        # Slip detection: sliding speed of the contact point of each foot on the floor.
        speeds = foot_slip_speeds(model, data, ids, jac)
        slipping = np.nan_to_num(speeds, nan=0.0) > cfg.slip_speed
        for leg in range(4):
            if slipping[leg]:
                slip_run[leg] += 1
                if slip_run[leg] == cfg.slip_min_ms:
                    slip_events += 1
                slip_distance += speeds[leg] * dt
            else:
                slip_run[leg] = 0
        if k >= warm:
            v_body = rot.T @ data.qvel[0:3]
            vel_err.append(float(np.hypot(v_body[0] - vx_cmd, v_body[1])))
            vxs.append(float(v_body[0]))
            heights.append(float(data.qpos[2]))
    return EpisodeResult(
        seed=seed,
        command_vx=vx_cmd,
        fell=fell,
        fall_time=fall_time,
        vel_error=float(np.mean(vel_err)) if vel_err else float("nan"),
        mean_vx=float(np.mean(vxs)) if vxs else float("nan"),
        slip_events=slip_events,
        slip_distance=slip_distance,
        mean_height=float(np.mean(heights)) if heights else float("nan"),
        max_tilt_deg=max_tilt,
    )
