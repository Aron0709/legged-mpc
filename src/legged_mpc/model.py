"""Loading and configuring the MuJoCo Menagerie Go1 for torque control.

The Menagerie file is used unchanged (fetched by ``scripts/fetch_model.sh``). Everything this
project changes (timestep, actuator type, friction, payload) is applied in Python at load time.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

LEG_NAMES = ("FR", "FL", "RR", "RL")
HIP_BODIES = ("FR_hip", "FL_hip", "RR_hip", "RL_hip")
DEFAULT_POSE = np.array([0.0, 0.9, -1.8] * 4)
TORQUE_LIMIT = np.array([23.7, 23.7, 35.55] * 4)


def menagerie_dir() -> Path:
    """Directory that holds the fetched ``mujoco_menagerie`` checkout.

    ``MENAGERIE_DIR`` overrides the default ``<repo>/third_party/mujoco_menagerie``.
    """
    env = os.environ.get("MENAGERIE_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"


def scene_path() -> Path:
    path = menagerie_dir() / "unitree_go1" / "scene.xml"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/fetch_model.sh to fetch the pinned Go1 model."
        )
    return path


@dataclass
class SimConfig:
    """Physics settings shared by every controller in the comparison."""

    timestep: float = 0.001  # 1 kHz torque loop
    friction: float = 0.6  # Coulomb friction coefficient between feet and floor
    payload_kg: float = 0.0  # extra mass rigidly attached at the trunk centre of mass
    payload_size: tuple[float, float, float] = (0.15, 0.10, 0.05)  # box, for its own inertia
    impratio: float = 1.0  # same contact settings the RL policy was trained with


def load_model(cfg: SimConfig | None = None) -> mujoco.MjModel:
    """Load the Go1 scene with torque actuators, a uniform friction and an optional payload."""
    cfg = cfg or SimConfig()
    model = mujoco.MjModel.from_xml_path(str(scene_path()))
    model.opt.timestep = cfg.timestep
    model.opt.impratio = cfg.impratio
    # Position servos -> direct torque motors: ctrl is the joint torque, clipped by ctrlrange.
    model.actuator_gainprm[:, :] = 0.0
    model.actuator_gainprm[:, 0] = 1.0
    model.actuator_biasprm[:, :] = 0.0
    model.actuator_ctrlrange[:, 0] = -TORQUE_LIMIT
    model.actuator_ctrlrange[:, 1] = TORQUE_LIMIT
    model.actuator_ctrllimited[:] = 1
    # MuJoCo uses the max of the two geoms' friction, so set every geom (floor and feet).
    model.geom_friction[:, 0] = cfg.friction
    if cfg.payload_kg > 0.0:
        add_payload(model, cfg.payload_kg, cfg.payload_size)
    return model


def add_payload(model: mujoco.MjModel, mass: float, size: tuple[float, float, float]) -> None:
    """Rigidly add a box of ``mass`` kg at the trunk's centre of mass.

    MuJoCo stores the trunk inertia as a diagonal in its principal frame (``body_iquat``), so
    the box inertia (given in the trunk frame) is rotated into that frame and its diagonal added.
    The off-diagonal remainder is < 1e-6 kg m^2 for the Go1 and is dropped.
    """
    trunk = model.body("trunk").id
    a, b, c = size
    box = np.diag(mass / 12.0 * np.array([b * b + c * c, a * a + c * c, a * a + b * b]))
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.body_iquat[trunk])
    rot_m = rot.reshape(3, 3)  # principal frame -> trunk frame
    model.body_mass[trunk] += mass
    model.body_inertia[trunk] += np.diag(rot_m.T @ box @ rot_m)
    # Recompute derived constants (body_subtreemass etc.). Without this, data.subtree_com
    # divides by the *old* subtree mass and the CoM comes out ~50% too high with 6 kg.
    mujoco.mj_setConst(model, mujoco.MjData(model))


@dataclass
class RobotIds:
    trunk: int
    floor_geom: int
    foot_geoms: NDArray[np.int_]
    foot_sites: NDArray[np.int_]
    hip_bodies: NDArray[np.int_]
    leg_dofs: NDArray[np.int_]  # (4, 3) qvel indices of each leg's joints
    home_qpos: FloatArray


def robot_ids(model: mujoco.MjModel) -> RobotIds:
    leg_dofs = np.array([[6 + 3 * i + j for j in range(3)] for i in range(4)])
    return RobotIds(
        trunk=model.body("trunk").id,
        floor_geom=model.geom("floor").id,
        foot_geoms=np.array([model.geom(n).id for n in LEG_NAMES]),
        foot_sites=np.array([model.site(n).id for n in LEG_NAMES]),
        hip_bodies=np.array([model.body(n).id for n in HIP_BODIES]),
        leg_dofs=leg_dofs,
        home_qpos=model.key("home").qpos.copy(),
    )


def total_mass(model: mujoco.MjModel) -> float:
    return float(model.body_mass[1:].sum())


def composite_inertia(model: mujoco.MjModel, qpos: FloatArray) -> tuple[float, FloatArray]:
    """Mass and body-frame inertia of the whole robot about its CoM, frozen at ``qpos``.

    This is the single-rigid-body approximation used by the convex MPC: the legs are lumped
    into the trunk at the given (standing) configuration.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qpos[:3] = 0.0
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    mass = total_mass(model)
    com = data.subtree_com[1].copy()
    inertia = np.zeros((3, 3))
    for b in range(1, model.nbody):
        m = model.body_mass[b]
        rot = data.ximat[b].reshape(3, 3)  # inertial (principal) frame -> world
        inertia += rot @ np.diag(model.body_inertia[b]) @ rot.T
        r = data.xipos[b] - com
        inertia += m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    return mass, inertia
