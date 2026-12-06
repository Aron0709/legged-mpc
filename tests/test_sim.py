"""Integration tests: the model, the payload, the trot and the episode runner."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from legged_mpc.controller import Gait, MPCController
from legged_mpc.evaluate import make_controller, summarize
from legged_mpc.model import SimConfig, composite_inertia, load_model, robot_ids, total_mass
from legged_mpc.sim import EpisodeConfig, foot_slip_speeds, reset_state, run_episode

MODELS = Path(__file__).resolve().parents[1] / "models"


def test_payload_changes_mass_and_com_consistently() -> None:
    base = load_model(SimConfig())
    heavy = load_model(SimConfig(payload_kg=6.0))
    assert total_mass(heavy) == pytest.approx(total_mass(base) + 6.0)
    # Regression: without mj_setConst the subtree CoM was scaled by the old subtree mass.
    for m in (base, heavy):
        d = mujoco.MjData(m)
        reset_state(m, d, np.random.default_rng(0), 0.0)
        manual = (m.body_mass[1:, None] * d.xipos[1:]).sum(0) / m.body_mass[1:].sum()
        np.testing.assert_allclose(d.subtree_com[1], manual, atol=1e-9)
    _, inertia = composite_inertia(heavy, robot_ids(heavy).home_qpos)
    assert np.all(np.linalg.eigvalsh(inertia) > 0)


def test_friction_is_applied_to_every_geom() -> None:
    m = load_model(SimConfig(friction=0.2))
    assert np.allclose(m.geom_friction[:, 0], 0.2)


def test_gait_is_a_trot() -> None:
    g = Gait()
    for t in np.linspace(0, 1, 37):
        s = g.stance(t)
        assert s[0] == s[3] and s[1] == s[2] and s[0] != s[1]


def test_slip_speed_is_near_zero_when_standing_still() -> None:
    m = load_model(SimConfig())
    d = mujoco.MjData(m)
    reset_state(m, d, np.random.default_rng(0), 0.0)
    ctrl = MPCController(m)
    ctrl.cfg.stand_time = 10.0  # never start trotting
    for _ in range(500):
        mujoco.mj_step1(m, d)
        d.ctrl[:] = ctrl(d, np.zeros(2))
        mujoco.mj_step2(m, d)
    speeds = foot_slip_speeds(m, d, robot_ids(m))
    assert np.all(np.isfinite(speeds))
    assert np.all(speeds < 0.01)


@pytest.mark.parametrize("payload,mu", [(0.0, 0.6), (6.0, 0.2)])
def test_mpc_trots_and_tracks_velocity(payload: float, mu: float) -> None:
    sim = SimConfig(friction=mu, payload_kg=payload)
    m = load_model(sim)
    ctrl = make_controller("mpc_aware", m, sim, MODELS)
    assert isinstance(ctrl, MPCController)
    r = run_episode(m, ctrl, seed=0, cfg=EpisodeConfig(seconds=4.0), command_vx=0.5)
    assert not r.fell
    assert r.vel_error < 0.15
    assert ctrl.n_qp_fail == 0


def test_episode_is_deterministic_and_summary_counts() -> None:
    sim = SimConfig()
    m = load_model(sim)
    ctrl = make_controller("mpc_nominal", m, sim, MODELS)
    cfg = EpisodeConfig(seconds=1.5, warmup=0.5)
    a = run_episode(m, ctrl, seed=3, cfg=cfg)
    b = run_episode(m, ctrl, seed=3, cfg=cfg)
    assert a == b
    rows = [dict(a.to_dict(), controller="mpc_nominal", payload_kg=0.0, friction=0.6)] * 2
    (s,) = summarize(rows)
    assert s["trials"] == 2 and s["falls"] == 0


@pytest.mark.skipif(not (MODELS / "go1_ppo" / "policy.zip").exists(), reason="no RL model")
def test_rl_policy_walks_in_the_torque_sim() -> None:
    pytest.importorskip("stable_baselines3")
    sim = SimConfig()
    m = load_model(sim)
    ctrl = make_controller("rl_flat", m, sim, MODELS)
    r = run_episode(m, ctrl, seed=0, cfg=EpisodeConfig(seconds=3.0), command_vx=0.6)
    assert not r.fell
    assert r.mean_vx > 0.3
