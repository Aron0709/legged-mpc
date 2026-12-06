"""Trotting controller: convex MPC for stance legs, Raibert footholds + Cartesian PD for swing.

Rates: the MPC is solved every ``mpc.dt`` (33 Hz by default); leg torques are recomputed every
physics step (1 kHz) from the latest MPC forces (stance, tau = -J^T f) and the swing PD law.
State estimation is not modelled: the controller reads the true base state from MuJoCo.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np
from numpy.typing import NDArray

from legged_mpc.model import DEFAULT_POSE, TORQUE_LIMIT, RobotIds, composite_inertia, robot_ids
from legged_mpc.mpc import ConvexMPC, MPCConfig, rot_z

FloatArray = NDArray[np.float64]

# Trot: diagonal pairs FR+RL and FL+RR half a cycle apart.
TROT_OFFSETS = np.array([0.0, 0.5, 0.5, 0.0])


@dataclass
class Gait:
    period: float = 0.30
    duty: float = 0.5
    offsets: FloatArray = field(default_factory=lambda: TROT_OFFSETS.copy())

    def phase(self, t: float) -> FloatArray:
        """Per-leg phase in [0, 1); stance is phase < duty."""
        out: FloatArray = np.mod(t / self.period + self.offsets, 1.0)
        return out

    def stance(self, t: float) -> NDArray[np.bool_]:
        return self.phase(t) < self.duty

    def swing_progress(self, t: float) -> FloatArray:
        """Swing progress in [0, 1] (meaningless for stance legs)."""
        ph = self.phase(t)
        out: FloatArray = np.clip((ph - self.duty) / (1.0 - self.duty), 0.0, 1.0)
        return out

    @property
    def stance_time(self) -> float:
        return self.period * self.duty

    @property
    def swing_time(self) -> float:
        return self.period * (1.0 - self.duty)


@dataclass
class ControllerConfig:
    mpc: MPCConfig = field(default_factory=MPCConfig)
    gait: Gait = field(default_factory=Gait)
    body_height: float = 0.27
    stand_time: float = 0.3  # all four feet down before the trot starts
    swing_height: float = 0.08
    raibert_k: float = 0.03  # foothold feedback on the velocity error (s)
    swing_kp: FloatArray = field(default_factory=lambda: np.array([500.0, 500.0, 500.0]))
    swing_kd: FloatArray = field(default_factory=lambda: np.array([12.0, 12.0, 12.0]))
    stance_kd_foot: float = 10.0  # N s/m, Cartesian damping on stance-foot velocity
    compensate_joint_friction: bool = True
    accel_limit: float = 1.0  # m/s^2, the velocity reference is ramped from 0 after standing
    touchdown_depth: float = 0.005  # swing targets end slightly below the ground
    swing_xy_window: tuple[float, float] = (0.0, 1.0)  # fraction of swing with xy motion


def smoothstep(s: float) -> tuple[float, float]:
    """Cubic 3s^2 - 2s^3 and its derivative."""
    return 3 * s * s - 2 * s ** 3, 6 * s - 6 * s * s


class MPCController:
    """Velocity-tracking trot. ``mass`` / ``mu`` in the MPC config are the controller's model."""

    def __init__(self, model: mujoco.MjModel, cfg: ControllerConfig | None = None,
                 model_mass: float | None = None) -> None:
        self.cfg = cfg or ControllerConfig()
        self.model = model
        self.ids: RobotIds = robot_ids(model)
        nominal_qpos = self.ids.home_qpos.copy()
        nominal_qpos[7:] = DEFAULT_POSE
        mass, inertia = composite_inertia(model, nominal_qpos)
        self.cfg.mpc.mass = mass if model_mass is None else model_mass
        self.cfg.mpc.inertia_body = inertia
        self.mpc = ConvexMPC(self.cfg.mpc)
        # Nominal footprint (xy in the trunk frame) from the standing pose.
        data = mujoco.MjData(model)
        data.qpos[:] = nominal_qpos
        data.qpos[:3] = 0.0
        mujoco.mj_forward(model, data)
        self.foot_nominal = data.site_xpos[self.ids.foot_sites][:, :2].copy()
        self.foot_radius = float(model.geom_size[self.ids.foot_geoms[0], 0])
        self._jac = np.zeros((3, model.nv))
        self.reset()

    def reset(self) -> None:
        self.t = 0.0
        self._next_mpc = 0.0
        self.forces = np.zeros((4, 3))
        self.forces[:, 2] = self.cfg.mpc.mass * 9.81 / 4
        self._was_stance = np.ones(4, dtype=bool)
        self._liftoff = np.zeros((4, 3))
        self._yaw_des: float | None = None
        self.n_qp_fail = 0
        self.mpc.reset()

    # ----------------------------------------------------------------- helpers
    def _contact_plan(self, t: float) -> NDArray[np.bool_]:
        if t < self.cfg.stand_time:
            return np.ones(4, dtype=bool)
        return self.cfg.gait.stance(t - self.cfg.stand_time)

    def _swing_progress(self, t: float) -> FloatArray:
        return self.cfg.gait.swing_progress(t - self.cfg.stand_time)

    def _state(self, data: mujoco.MjData) -> FloatArray:
        quat = data.qpos[3:7]
        w, x, y, z = quat
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        rot = data.xmat[self.ids.trunk].reshape(3, 3)
        omega_world = rot @ data.qvel[3:6]
        com = data.subtree_com[1]
        com_vel = data.qvel[0:3]  # trunk origin velocity, close enough to the CoM's
        return np.concatenate([[roll, pitch, yaw], com, omega_world, com_vel, [-9.81]])

    def foothold(self, data: mujoco.MjData, leg: int, v_cmd_world: FloatArray,
                 time_to_touchdown: float) -> FloatArray:
        """Raibert heuristic: hip position at touchdown + v T_stance / 2 + k (v - v_cmd)."""
        g = self.cfg.gait
        yaw = float(self._state(data)[2])
        v = data.qvel[0:3]
        base = data.qpos[0:3]
        hip = base + rot_z(yaw) @ np.array([*self.foot_nominal[leg], 0.0])
        p = hip + v * time_to_touchdown + v_cmd_world * g.stance_time / 2.0
        p[:2] += self.cfg.raibert_k * (v[:2] - v_cmd_world[:2])
        p[2] = self.foot_radius - self.cfg.touchdown_depth
        return p

    # ---------------------------------------------------------------- MPC tick
    def _run_mpc(self, data: mujoco.MjData, v_cmd_body: FloatArray, yaw_rate: float) -> None:
        cfg = self.cfg
        n, dt = cfg.mpc.horizon, cfg.mpc.dt
        x0 = self._state(data)
        if self._yaw_des is None:
            self._yaw_des = float(x0[2])
        v_world = rot_z(float(x0[2])) @ np.array([v_cmd_body[0], v_cmd_body[1], 0.0])
        x_ref = np.zeros((n, 13))
        for k in range(n):
            tk = (k + 1) * dt
            x_ref[k, 2] = self._yaw_des + yaw_rate * tk
            x_ref[k, 3:5] = x0[3:5] + v_world[:2] * tk
            x_ref[k, 5] = cfg.body_height
            x_ref[k, 8] = yaw_rate
            x_ref[k, 9:11] = v_world[:2]
            x_ref[k, 12] = -9.81
        feet_now = data.site_xpos[self.ids.foot_sites].copy()
        com = x0[3:6]
        contacts = np.zeros((n, 4), dtype=bool)
        feet_rel = np.zeros((n, 4, 3))
        planned = feet_now.copy()
        stance_prev = self._contact_plan(self.t)
        for k in range(n):
            tk = self.t + k * dt
            c = self._contact_plan(tk)
            for leg in range(4):
                if c[leg] and not stance_prev[leg]:  # predicted touchdown: use the foothold
                    planned[leg] = self.foothold(data, leg, v_world, tk - self.t)
            contacts[k] = c
            stance_prev = c
            com_k = com + v_world * (k * dt)
            feet_rel[k] = planned - com_k
        self.forces = self.mpc.solve(x0, x_ref, feet_rel, contacts)
        if self.mpc.last_status not in ("solved", "solved inaccurate"):
            self.n_qp_fail += 1
        self._yaw_des += yaw_rate * dt

    # -------------------------------------------------------------- 1 kHz loop
    def __call__(self, data: mujoco.MjData, v_cmd_body: FloatArray,
                 yaw_rate: float = 0.0) -> FloatArray:
        """Return the 12 joint torques for the current physics step."""
        cfg = self.cfg
        ramp = max(0.0, self.t - cfg.stand_time) * cfg.accel_limit
        speed = float(np.linalg.norm(v_cmd_body))
        if speed > ramp:
            v_cmd_body = v_cmd_body * (ramp / speed)
        if self.t >= self._next_mpc - 1e-9:
            self._run_mpc(data, v_cmd_body, yaw_rate)
            self._next_mpc += cfg.mpc.dt
        stance = self._contact_plan(self.t)
        progress = self._swing_progress(self.t)
        yaw = float(self._state(data)[2])
        v_world = rot_z(yaw) @ np.array([v_cmd_body[0], v_cmd_body[1], 0.0])
        tau = np.zeros(12)
        g = cfg.gait
        for leg in range(4):
            dofs = self.ids.leg_dofs[leg]
            mujoco.mj_jacSite(self.model, data, self._jac, None, int(self.ids.foot_sites[leg]))
            j_leg = self._jac[:, dofs]
            if stance[leg]:
                # tau = -J^T f + h_leg: the bias term carries the leg's own weight and Coriolis
                # forces, so the force reaching the ground is f rather than f + J^-T h_leg.
                # Cartesian damping on the stance foot's world velocity (zero when it sticks)
                # resists sliding, as in the MIT Cheetah stance leg command.
                v_foot = self._jac @ data.qvel
                tau[3 * leg:3 * leg + 3] = (-j_leg.T @ (self.forces[leg] + cfg.stance_kd_foot
                                                        * v_foot) + data.qfrc_bias[dofs])
            else:
                if self._was_stance[leg]:
                    self._liftoff[leg] = data.site_xpos[self.ids.foot_sites[leg]].copy()
                s = float(progress[leg])
                t_left = (1.0 - s) * g.swing_time
                target = self.foothold(data, leg, v_world, t_left)
                p0 = self._liftoff[leg]
                # Horizontal motion starts after the foot has cleared the ground and ends just
                # before touchdown, so the foot neither drags at lift-off nor lands sliding.
                a, b = cfg.swing_xy_window
                sxy = float(np.clip((s - a) / (b - a), 0.0, 1.0))
                h, dh = smoothstep(sxy)
                dh = dh / (b - a) if a < s < b else 0.0
                p_des = p0 + (target - p0) * h
                v_des = (target - p0) * dh / g.swing_time
                if s < 0.5:
                    z, dz = smoothstep(2 * s)
                    p_des[2] = p0[2] + cfg.swing_height * z
                    v_des[2] = cfg.swing_height * dz * 2 / g.swing_time
                else:
                    z, dz = smoothstep(2 * s - 1)
                    p_des[2] = p0[2] + cfg.swing_height + (target[2] - p0[2]
                                                           - cfg.swing_height) * z
                    v_des[2] = (target[2] - p0[2] - cfg.swing_height) * dz * 2 / g.swing_time
                p = data.site_xpos[self.ids.foot_sites[leg]]
                v = self._jac @ data.qvel
                force = cfg.swing_kp * (p_des - p) + cfg.swing_kd * (v_des - v)
                tau[3 * leg:3 * leg + 3] = j_leg.T @ force + data.qfrc_bias[dofs]
        if cfg.compensate_joint_friction:
            # Menagerie's Go1 has viscous damping (2 Nms/rad) and Coulomb friction loss (0.2 Nm)
            # in every joint. Uncompensated, the damping alone eats ~5 Nm at the hip during a
            # 0.5 m/s stance sweep, so the realised ground force falls well short of the MPC's.
            qd = data.qvel[6:]
            tau += self.model.dof_damping[6:] * qd + self.model.dof_frictionloss[6:] * np.tanh(
                qd / 0.05)
        self._was_stance = stance
        self.t += self.model.opt.timestep
        out: FloatArray = np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)
        return out
