"""Unit tests of the convex MPC: discretisation, QP structure and constraints."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from legged_mpc.mpc import NX, ConvexMPC, MPCConfig, continuous_ab, discretize, skew

FEET = np.array([[0.19, -0.13, -0.27], [0.19, 0.13, -0.27],
                 [-0.19, -0.13, -0.27], [-0.19, 0.13, -0.27]])
INERTIA = np.diag([0.13, 0.39, 0.42])


def standing_state(z: float = 0.27) -> np.ndarray:
    x = np.zeros(NX)
    x[5] = z
    x[12] = -9.81
    return x


def test_skew_is_cross_product() -> None:
    a, b = np.array([1.0, -2.0, 0.5]), np.array([0.3, 0.7, -1.1])
    np.testing.assert_allclose(skew(a) @ b, np.cross(a, b))


def test_discretization_matches_matrix_exponential() -> None:
    ac, bc = continuous_ab(0.4, FEET, 12.7, INERTIA)
    dt = 0.03
    a, b = discretize(ac, bc, dt)
    # Exact ZOH via the augmented matrix exponential.
    m = np.zeros((NX + 12, NX + 12))
    m[:NX, :NX], m[:NX, NX:] = ac, bc
    e = expm(m * dt)
    np.testing.assert_allclose(a, e[:NX, :NX], atol=1e-12)
    np.testing.assert_allclose(b, e[:NX, NX:], atol=1e-12)


def _solve(mpc: ConvexMPC, contacts: np.ndarray, x0: np.ndarray | None = None) -> np.ndarray:
    n = mpc.cfg.horizon
    x0 = standing_state() if x0 is None else x0
    x_ref = np.tile(standing_state(), (n, 1))
    feet = np.tile(FEET, (n, 1, 1))
    return mpc.solve(x0, x_ref, feet, contacts)


@pytest.mark.parametrize("mass", [12.7, 18.7])
def test_standing_forces_support_the_weight(mass: float) -> None:
    mpc = ConvexMPC(MPCConfig(mass=mass, inertia_body=INERTIA))
    f = _solve(mpc, np.ones((10, 4), dtype=bool))
    assert mpc.last_status == "solved"
    assert f[:, 2].sum() == pytest.approx(mass * 9.81, rel=0.05)
    np.testing.assert_allclose(f[:, 2], mass * 9.81 / 4, rtol=0.1)
    assert np.abs(f[:, :2]).max() < 1.0


def test_swing_feet_get_zero_force_and_cone_holds() -> None:
    mu = 0.2
    cfg = MPCConfig(mass=12.7, inertia_body=INERTIA, mu=mu)
    mpc = ConvexMPC(cfg)
    contacts = np.zeros((10, 4), dtype=bool)
    contacts[:, [0, 3]] = True  # FR + RL in stance (a trot pair)
    x0 = standing_state()
    x0[9] = -0.5  # moving backwards, ref wants 0: needs forward traction
    f = _solve(mpc, contacts, x0)
    np.testing.assert_allclose(f[[1, 2]], 0.0, atol=1e-3)
    all_f = mpc.last_forces.reshape(-1, 3)
    mu_eff = mu / np.sqrt(2.0)  # inner pyramid
    tol = 1e-3
    assert np.all(np.abs(all_f[:, 0]) <= mu_eff * all_f[:, 2] + tol)
    assert np.all(np.abs(all_f[:, 1]) <= mu_eff * all_f[:, 2] + tol)
    # Inner pyramid => inside the true (circular) cone.
    assert np.all(np.hypot(all_f[:, 0], all_f[:, 1]) <= mu * all_f[:, 2] + tol)
    assert f[0, 0] > 0.5 and f[3, 0] > 0.5  # pushes forward
    assert np.all(all_f[:, 2] <= cfg.f_max + tol)


def test_pitch_error_produces_restoring_moment() -> None:
    mpc = ConvexMPC(MPCConfig(mass=12.7, inertia_body=INERTIA))
    x0 = standing_state()
    x0[1] = 0.1  # nose down
    f = _solve(mpc, np.ones((10, 4), dtype=bool), x0)
    moment_y = sum(np.cross(FEET[i], f[i])[1] for i in range(4))
    assert moment_y < 0.0  # negative pitch moment lifts the nose
