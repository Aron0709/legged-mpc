"""Convex MPC on single-rigid-body dynamics (Di Carlo et al., IROS 2018, MIT Cheetah 3).

State (13): roll, pitch, yaw, position (3), angular velocity in world (3), linear velocity (3),
and a constant gravity state. Inputs: the ground reaction force on each of the 4 feet (world).

Following the paper, the dynamics are linearised by (1) the small roll/pitch approximation, so
Theta_dot = Rz(yaw)^T omega, (2) a world-frame inertia that only rotates with yaw, and (3) fixed
foot lever arms r_i over each step of the horizon. With those, x_{k+1} = A x_k + B_k u_k is
linear and the problem is a QP:

    min  sum_k ||x_{k+1} - x_ref,k+1||_Q^2 + alpha ||u_k||^2
    s.t. fz in [0, f_max] for feet in stance, u = 0 for feet in swing,
         |fx| <= mu fz, |fy| <= mu fz      (friction pyramid)

The horizon is condensed (forces are the only decision variables) and solved with OSQP. The
sparsity pattern never changes, so OSQP is set up once and only its numbers are updated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import osqp
import scipy.sparse as sp
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
NX = 13
GRAVITY = 9.81


def skew(v: FloatArray) -> FloatArray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rot_z(yaw: float) -> FloatArray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class MPCConfig:
    horizon: int = 10
    dt: float = 0.03  # 33 Hz
    mass: float = 12.7  # kg, what the controller *believes*
    inertia_body: FloatArray = field(default_factory=lambda: np.diag([0.07, 0.26, 0.28]))
    mu: float = 0.6  # friction coefficient used in the cone constraints
    # MuJoCo's Go1 uses an elliptic (circular) friction cone. The 4-sided pyramid
    # |fx|, |fy| <= mu fz contains force directions up to sqrt(2) mu, outside the true cone;
    # inner_pyramid uses mu / sqrt(2) so every feasible force is inside the real cone.
    inner_pyramid: bool = True
    f_max: float = 180.0  # N, per foot (knee torque limit / lever arm)
    # Q weights: roll pitch yaw, x y z, wx wy wz, vx vy vz, g. Started from the MIT Cheetah 3
    # values (0.25 0.25 10 2 2 50 0 0 0.3 0.2 0.2 0.1); roll/pitch and velocity raised (see README).
    q_weights: FloatArray = field(
        default_factory=lambda: np.array(
            [5.0, 5.0, 10.0, 2.0, 2.0, 50.0, 0.2, 0.2, 0.3, 1.0, 1.0, 0.5, 0.0]
        )
    )
    alpha: float = 1e-6  # force regularisation (MIT uses 4e-5; too strong for a 12.7 kg robot)


def continuous_ab(yaw: float, feet_rel: FloatArray, mass: float,
                  inertia_body: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Continuous-time SRB matrices. ``feet_rel`` (4, 3): foot positions minus the CoM, world."""
    rz = rot_z(yaw)
    ac = np.zeros((NX, NX))
    ac[0:3, 6:9] = rz.T
    ac[3:6, 9:12] = np.eye(3)
    ac[11, 12] = 1.0
    inertia_world = rz @ inertia_body @ rz.T
    inv_i = np.linalg.inv(inertia_world)
    bc = np.zeros((NX, 12))
    for i in range(4):
        bc[6:9, 3 * i:3 * i + 3] = inv_i @ skew(feet_rel[i])
        bc[9:12, 3 * i:3 * i + 3] = np.eye(3) / mass
    return ac, bc


def discretize(ac: FloatArray, bc: FloatArray, dt: float) -> tuple[FloatArray, FloatArray]:
    """Exact zero-order-hold discretisation. Ac^3 = 0 and Ac^2 Bc = 0 for this model, so the
    matrix exponential series terminates: A = I + Ac dt + Ac^2 dt^2/2, B = (I dt + Ac dt^2/2) Bc.
    """
    eye = np.eye(NX)
    a = eye + ac * dt + ac @ ac * (dt * dt / 2.0)
    b = (eye * dt + ac * (dt * dt / 2.0)) @ bc
    return a, b


def friction_constraints(mu: float, horizon: int) -> sp.csc_matrix:
    """Rows per foot and step: fz, fx - mu fz, fx + mu fz, fy - mu fz, fy + mu fz."""
    block = np.array([
        [0.0, 0.0, 1.0],
        [1.0, 0.0, -mu],
        [1.0, 0.0, mu],
        [0.0, 1.0, -mu],
        [0.0, 1.0, mu],
    ])
    return sp.csc_matrix(sp.block_diag([block] * (4 * horizon)))


class ConvexMPC:
    """Condensed convex MPC. Call :meth:`solve` at the MPC rate."""

    def __init__(self, cfg: MPCConfig | None = None) -> None:
        self.cfg = cfg or MPCConfig()
        n = self.cfg.horizon
        self.nu = 12 * n
        self._q_diag = np.tile(self.cfg.q_weights, n)
        mu = self.cfg.mu / np.sqrt(2.0) if self.cfg.inner_pyramid else self.cfg.mu
        self._a_con = friction_constraints(mu, n)
        # Fixed dense upper-triangular pattern for P, so values can be updated in place.
        rows, cols = np.triu_indices(self.nu)
        order = np.lexsort((rows, cols))  # column-major, as CSC expects
        self._p_rows, self._p_cols = rows[order], cols[order]
        indptr = np.concatenate([[0], np.cumsum(np.bincount(self._p_cols, minlength=self.nu))])
        self._p_pattern = (self._p_rows.astype(np.int32), indptr.astype(np.int32))
        self._solver: osqp.OSQP | None = None
        self.last_status = ""
        self.last_forces = np.zeros((n, 4, 3))

    def reset(self) -> None:
        """Drop the OSQP instance (and its warm start) so episodes are independent."""
        self._solver = None
        self.last_forces = np.zeros((self.cfg.horizon, 4, 3))

    def _p_csc(self, p: FloatArray) -> sp.csc_matrix:
        vals = p[self._p_rows, self._p_cols]
        return sp.csc_matrix((vals, *self._p_pattern), shape=(self.nu, self.nu))

    def build_qp(self, x0: FloatArray, x_ref: FloatArray, feet_rel: FloatArray,
                 contacts: NDArray[np.bool_]) -> tuple[FloatArray, FloatArray, FloatArray,
                                                       FloatArray]:
        """Return (P, q, l, u) of the condensed QP.

        x_ref: (N, 13) reference for x_1..x_N. feet_rel: (N, 4, 3) lever arms per step.
        contacts: (N, 4) planned stance flags.
        """
        cfg = self.cfg
        n = cfg.horizon
        yaw = float(x0[2])
        a_mats, b_mats = [], []
        for k in range(n):
            ac, bc = continuous_ab(yaw, feet_rel[k], cfg.mass, cfg.inertia_body)
            a, b = discretize(ac, bc, cfg.dt)
            a_mats.append(a)
            b_mats.append(b)
        # Aqp: stacked state propagation; Bqp: lower block-triangular input map.
        aqp = np.zeros((NX * n, NX))
        bqp = np.zeros((NX * n, self.nu))
        phi = np.eye(NX)
        for k in range(n):
            phi = a_mats[k] @ phi
            aqp[NX * k:NX * (k + 1)] = phi
        for j in range(n):
            blk = b_mats[j]
            bqp[NX * j:NX * (j + 1), 12 * j:12 * (j + 1)] = blk
            for k in range(j + 1, n):
                blk = a_mats[k] @ blk
                bqp[NX * k:NX * (k + 1), 12 * j:12 * (j + 1)] = blk
        lq = self._q_diag
        p = 2.0 * (bqp.T @ (lq[:, None] * bqp)) + 2.0 * cfg.alpha * np.eye(self.nu)
        err = aqp @ x0 - x_ref.reshape(-1)
        q = 2.0 * bqp.T @ (lq * err)
        # Bounds per (step, foot): fz in [0, fmax*c]; cone rows <= 0 / >= 0.
        lo = np.zeros((n, 4, 5))
        hi = np.zeros((n, 4, 5))
        c = contacts.astype(float)
        hi[:, :, 0] = cfg.f_max * c
        lo[:, :, 1] = -np.inf
        hi[:, :, 2] = np.inf
        lo[:, :, 3] = -np.inf
        hi[:, :, 4] = np.inf
        return p, q, lo.reshape(-1), hi.reshape(-1)

    def solve(self, x0: FloatArray, x_ref: FloatArray, feet_rel: FloatArray,
              contacts: NDArray[np.bool_]) -> FloatArray:
        """Solve and return the first step's forces (4, 3), world frame, acting on the robot."""
        p, q, lo, hi = self.build_qp(x0, x_ref, feet_rel, contacts)
        p_csc = self._p_csc(p)
        if self._solver is None:
            self._solver = osqp.OSQP()
            self._solver.setup(p_csc, q, self._a_con, lo, hi, verbose=False, polishing=False,
                               eps_abs=1e-7, eps_rel=1e-7, max_iter=4000, warm_starting=True)
        else:
            self._solver.update(Px=p_csc.data, q=q, l=lo, u=hi)
        res = self._solver.solve(raise_error=False)
        self.last_status = str(res.info.status)
        if res.x is None or not np.all(np.isfinite(res.x)):
            return self.last_forces[0] if self.last_forces.size else np.zeros((4, 3))
        self.last_forces = res.x.reshape(self.cfg.horizon, 4, 3)
        forces: FloatArray = self.last_forces[0].copy()
        return forces
