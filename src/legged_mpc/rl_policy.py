"""Run a PPO policy from the quadruped-rl project in this project's torque-controlled sim.

The policy was trained in ``quadruped_rl.env.Go1WalkEnv``: 50 Hz joint-position targets
``q* = q_default + 0.3 a`` tracked by a PD law ``tau = 35 (q* - q) - 0.5 qd`` inside MuJoCo.
Here the same PD law is evaluated in Python at every 1 kHz physics step and sent as a torque, so
the RL policy and the MPC run in exactly the same physics. The 48-d observation is rebuilt
exactly as in ``Go1WalkEnv._obs``.

Loading needs the optional ``rl`` extra (stable-baselines3 + torch).
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray

from legged_mpc.model import DEFAULT_POSE, TORQUE_LIMIT

FloatArray = NDArray[np.float64]
Policy = Callable[[NDArray[np.float32]], NDArray[np.float32]]

KP, KD, ACTION_SCALE = 35.0, 0.5, 0.3
POLICY_DT = 0.02
# ctrlrange of the stock Menagerie position actuators (abduction, hip, knee).
TARGET_LOW = np.array([-0.863, -0.686, -2.818] * 4)
TARGET_HIGH = np.array([0.863, 4.501, -0.888] * 4)


def load_policy(run: Path) -> Policy:
    """Load ``policy.zip`` + ``vecnormalize.pkl`` as a deterministic obs -> action function."""
    from stable_baselines3 import PPO

    model = PPO.load(run / "policy.zip", device="cpu")
    with open(run / "vecnormalize.pkl", "rb") as f:
        vecnorm = pickle.load(f)  # noqa: S301 - our own file
    mean, var = vecnorm.obs_rms.mean, vecnorm.obs_rms.var
    clip, eps = vecnorm.clip_obs, vecnorm.epsilon

    def policy(obs: NDArray[np.float32]) -> NDArray[np.float32]:
        norm = np.clip((obs - mean) / np.sqrt(var + eps), -clip, clip).astype(np.float32)
        action, _ = model.predict(norm, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    return policy


def build_obs(model: mujoco.MjModel, data: mujoco.MjData, prev_action: FloatArray,
              command_vx: float) -> NDArray[np.float32]:
    rot = data.xmat[model.body("trunk").id].reshape(3, 3)
    lin_body = rot.T @ data.qvel[0:3]
    ang_body = data.qvel[3:6]
    grav = rot.T @ np.array([0.0, 0.0, -1.0])
    qpos = data.qpos[7:] - DEFAULT_POSE
    qvel = data.qvel[6:] * 0.05
    cmd = np.array([command_vx, 0.0, 0.0])
    return np.concatenate([lin_body * 2.0, ang_body * 0.25, grav, qpos, qvel, prev_action,
                           cmd]).astype(np.float32)


class RLController:
    """Wraps a policy into the same per-physics-step torque interface as the MPC controller."""

    def __init__(self, model: mujoco.MjModel, policy: Policy) -> None:
        self.model = model
        self.policy = policy
        self.decimation = int(round(POLICY_DT / model.opt.timestep))
        self.reset()

    def reset(self) -> None:
        self._k = 0
        self.prev_action = np.zeros(12)
        self.target = DEFAULT_POSE.copy()

    def __call__(self, data: mujoco.MjData, v_cmd_body: FloatArray,
                 yaw_rate: float = 0.0) -> FloatArray:
        if self._k % self.decimation == 0:
            obs = build_obs(self.model, data, self.prev_action, float(v_cmd_body[0]))
            action = np.clip(np.asarray(self.policy(obs), dtype=np.float64), -1.0, 1.0)
            self.target = np.clip(DEFAULT_POSE + ACTION_SCALE * action, TARGET_LOW, TARGET_HIGH)
            self.prev_action = action
        self._k += 1
        tau = KP * (self.target - data.qpos[7:]) - KD * data.qvel[6:]
        out: FloatArray = np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)
        return out
