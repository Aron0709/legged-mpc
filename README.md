# legged-mpc

**Convex model-predictive control (MIT Cheetah 3 style) for a Unitree Go1 trotting in MuJoCo, compared
head-to-head with the PPO policies from [quadruped-rl](https://github.com/Aron0709/quadruped-rl) under two
edge cases: a heavy payload on the trunk and slippery ground.**

![Before vs after: MPC with the nominal friction cone (left) falls on μ = 0.2; the same MPC with the true μ (right) keeps trotting](media/before_after.gif)

*Left: `mpc_nominal` (cone built for μ = 0.6). Right: `mpc_aware` (cone built for the true μ = 0.2). Same
seed (1000, command 0.3–0.8 m/s drawn from it), same physics, 6 s. Chosen by the rule in
[`render_gif.py`](scripts/render_gif.py): the edge-case cell with the largest fall gap, then the lowest seed
where the old controller fell and the new one did not.*

**Headline (30 seeded trials per cell, 10 s each, 1,080 episodes):**

- **Slippery ground is where the model matters.** At μ = 0.2 the MPC whose friction cone assumes μ = 0.6 falls
  in **30/30** trials (13/30 with 3 kg, 18/30 with 6 kg). The same MPC with the true μ in its cone falls in
  **0/30** in every cell, including 6 kg + μ = 0.2.
- **The payload mattered less than I expected for the MPC.** Ignoring 6 kg (47 % of the robot's mass)
  never made it fall. It makes the trunk sag 2 cm (0.262 vs 0.282 m) and adds a little velocity error
  (0.032 vs 0.029 m/s). Replanning at 33 Hz absorbs most of the mismatch.
- **The RL policy did *not* fail.** I expected the PPO policies to break outside their training range
  (μ ≥ 0.5, payload ≤ +1.5 kg). They did not: **0 falls in all 540 RL episodes**, including 6 kg on μ = 0.2. What
  degrades is tracking and posture. At 6 kg the flat policy reaches 77–82 % of the commanded speed with a
  0.11–0.13 m/s error (MPC: 96–99 %, 0.03 m/s), and its trunk drops from 0.253 m to 0.231 m. Its feet slide 3×
  as far as the MPC's (12.3 m vs 4.1 m per 10 s at 6 kg, μ = 0.2). So the honest summary is: "RL is old and fails"
  is **not** what happened. Both families survive; the model-based controller tracks much better, and *it* is
  the one that fails when its model (the friction cone) is wrong.

![RL (left) vs MPC (right) with 6 kg on μ = 0.2: both survive](media/rl_vs_mpc.gif)

*Left: `rl_flat`; right: `mpc_aware`; 6 kg, μ = 0.2, seed 1017. Same rule as above: no seed has the RL
policy falling, so the rule falls back to the largest velocity-error gap.*

## What is in here

| piece | file | what it does |
|---|---|---|
| Convex MPC | [`mpc.py`](src/legged_mpc/mpc.py) | single-rigid-body model, 10-step horizon at 33 Hz (dt = 30 ms), condensed QP solved with OSQP |
| Trot controller | [`controller.py`](src/legged_mpc/controller.py) | gait clock, Raibert footholds, swing Cartesian PD, stance torque mapping τ = −Jᵀf, 1 kHz |
| Model | [`model.py`](src/legged_mpc/model.py) | loads the pinned Menagerie Go1, switches actuators to torque, sets friction and payload |
| Episode runner | [`sim.py`](src/legged_mpc/sim.py) | seeded episodes, fall / velocity-error / slip metrics |
| RL baseline | [`rl_policy.py`](src/legged_mpc/rl_policy.py) | runs the quadruped-rl PPO policies in the *same* 1 kHz torque sim |
| Evaluation grid | [`evaluate.py`](src/legged_mpc/evaluate.py) | payload × friction × controller × seeds, two worker processes |

```mermaid
flowchart LR
    subgraph MPC["33 Hz: convex MPC (OSQP)"]
        REF["reference: v_cmd, yaw, height 0.27 m"]
        SRB["SRB dynamics, 10 x 30 ms<br/>mass + inertia (nominal or true)"]
        CONE["friction pyramid mu/sqrt(2)<br/>0 <= fz <= 180 N, swing feet f = 0"]
    end
    subgraph LEG["1 kHz: leg control"]
        ST["stance: tau = -J^T (f + 10 v_foot) + h(q, qd)"]
        SW["swing: Raibert foothold, cubic trajectory,<br/>Cartesian PD + h(q, qd)"]
        FR["joint damping / friction-loss feed-forward"]
    end
    GAIT["trot clock, 0.30 s period, duty 0.5"]
    SIM["MuJoCo Go1 (Menagerie), 1 ms step"]
    GAIT --> MPC
    GAIT --> LEG
    REF --> SRB --> CONE -->|"ground forces f"| ST
    ST --> SIM
    SW --> SIM
    FR --> SIM
    SIM -->|"true base state + joint state"| MPC
    SIM --> LEG
```

## How it works

**Single-rigid-body MPC** (Di Carlo, Wensing, Katz, Bledt, Kim, IROS 2018). The robot is lumped into one
rigid body with the composite mass and inertia of the Go1 in its standing pose (12.74 kg; inertia computed
from the Menagerie bodies about the whole-robot CoM). The 13-d state is roll, pitch, yaw, CoM position,
world angular velocity, CoM velocity and a constant gravity state; the inputs are the 4 ground reaction
forces. Following the paper, the dynamics are made linear by (1) small roll/pitch, so Θ̇ ≈ Rz(ψ)ᵀω,
(2) a world inertia that only rotates with yaw, and (3) foot lever arms fixed per horizon step (the current
stance feet, and the Raibert foothold for feet predicted to touch down inside the horizon). For this model
Ac³ = 0 and Ac²Bc = 0, so the zero-order-hold discretisation is exact with two terms (a unit test checks it
against `scipy.linalg.expm`). The horizon is condensed (forces are the only decision variables: 4 × 3 × 10 =
120) and the QP is

  min Σₖ ‖xₖ₊₁ − x_ref‖²_Q + α‖uₖ‖²  s.t. 0 ≤ fz ≤ 180 N (stance), f = 0 (swing), |fx|, |fy| ≤ μ̂ fz.

The constraint matrix never changes, and P is stored with a fixed dense upper-triangular pattern, so OSQP is
set up once per episode and only its numbers are updated at every solve.

**Friction cone.** The Menagerie Go1 uses MuJoCo's *elliptic* (circular) friction cone. The usual
4-sided pyramid |fx|, |fy| ≤ μ fz lets the tangential force reach √2 μ fz along the diagonals, i.e.
outside the real cone. The MPC therefore uses the inner pyramid μ̂ = μ/√2, which is always inside it.

**Stance legs** map the MPC force through the leg Jacobian: τ = −Jᵀ(f + K_d v_foot) + h(q, q̇), where h is
MuJoCo's bias force for that leg (its own weight and Coriolis terms), and K_d = 10 N·s/m damps the foot's
world velocity (zero for a foot that sticks; it resists sliding, like the stance damping in the MIT Cheetah
code). **Swing legs** follow a cubic trajectory from the lift-off point to a Raibert foothold
(hip at touchdown + v·T_stance/2 + 0.03 s·(v − v_cmd)), apex 8 cm, with a Cartesian PD (500 N/m, 12 N·s/m)
plus h(q, q̇). The Menagerie joints have 2 N·m·s/rad viscous damping and 0.2 N·m friction loss; the
controller feeds both forward. **Gait:** trot, 0.30 s period, duty 0.5, after 0.3 s of standing; the
velocity reference is ramped at 1 m/s².

**State estimation is not modelled**: the controller reads the true base pose and velocity from MuJoCo
(the RL policy also reads the true base velocity). That is a real simplification compared with hardware.

**The two MPC variants** differ only in what they are told:

| | mass in the model | μ in the cone |
|---|---|---|
| `mpc_nominal` | 12.74 kg (ignores the payload) | 0.6 (the nominal floor) |
| `mpc_aware` | 12.74 kg + payload | the true μ |

**The RL baselines** are the released PPO policies from quadruped-rl, copied unchanged into
[`models/`](models): `go1_ppo` (flat ground, friction scale U(0.5, 1.25), trunk mass +U(−0.5, 1.5) kg) and
`go1_rough_s0` (fine-tuned on slopes, stairs, rough ground and pushes). They output 50 Hz joint targets
q* = q₀ + 0.3a; here the same PD law τ = 35(q* − q) − 0.5q̇ is evaluated at 1 kHz and sent as torque, so
both controller families run in exactly the same physics, with the same torque limits (23.7 / 35.55 N·m).

**Did the port break the RL policy?** I checked by running it at its training timestep (4 ms) and at 1 ms on the same 10 seeds
([`rl_sanity.py`](scripts/rl_sanity.py), [`results/rl_sanity.json`](results/rl_sanity.json)):

| policy | μ | 4 ms: falls / vel. err / v÷cmd | 1 ms: falls / vel. err / v÷cmd |
|---|---|---|---|
| rl_flat | 1.0 (training nominal) | 0/10 / 0.088 / 0.92 | 0/10 / 0.090 / 0.90 |
| rl_flat | 0.6 | 0/10 / 0.079 / 0.97 | 0/10 / 0.080 / 0.96 |
| rl_rough | 1.0 | 0/10 / 0.127 / 0.72 | 0/10 / 0.129 / 0.71 |
| rl_rough | 0.6 | 0/10 / 0.108 / 0.78 | 0/10 / 0.111 / 0.77 |

The 1 ms torque-loop port changes the numbers by ≤ 0.003 m/s, so the comparison is not handicapping the policy.
The under-tracking of `rl_rough` was already there in quadruped-rl.

## Evaluation protocol

- 9 cells: payload {0, 3, 6} kg × friction μ {0.6, 0.3, 0.2}, 4 controllers, **30 seeds per cell** (1000–1029).
  Every controller sees the same seeds, and each seed fixes the forward-speed command ~U(0.3, 0.8) m/s and the
  initial joint noise U(±0.05) rad.
- Payload: a rigid box added at the trunk's centre of mass (mass + box inertia). Friction: μ is set on every
  geom, because MuJoCo uses the larger of the two contacting geoms' values.
- Physics: 1 ms step, Menagerie contact settings except `impratio = 1` (what the RL policies were trained with).
  Episodes last 10 s.
- **Fall**: trunk origin below 0.15 m or tilt above 60°. **Velocity error**: mean ‖v_xy(body) − (v_cmd, 0)‖ from
  t = 2 s on, over non-fallen episodes. **Slip event**: a foot's contact point sliding faster than 0.1 m/s for
  ≥ 20 ms (counted per 10 s). **Slip distance**: the contact-point travel while sliding faster than 0.1 m/s, per
  episode.
- Compute: 2 worker processes, `OMP_NUM_THREADS=2`, 35 min wall time on an Apple-silicon laptop shared with
  other jobs. One MPC solve (120 variables, 200 constraints) takes 4.8 ms median and 8.5 ms at the 99th percentile; a 10 s
  episode simulates in ~4.8 s of wall time, single process.
- Raw episodes: [`results/grid.json`](results/grid.json). Tables: [`results/tables.md`](results/tables.md).

## Results

### Falls (out of 30)

| controller | 0 kg, μ 0.6 | 0 kg, μ 0.3 | 0 kg, μ 0.2 | 3 kg, μ 0.6 | 3 kg, μ 0.3 | 3 kg, μ 0.2 | 6 kg, μ 0.6 | 6 kg, μ 0.3 | 6 kg, μ 0.2 |
|---|---|---|---|---|---|---|---|---|---|
| rl_flat | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rl_rough | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mpc_nominal | 0 | 0 | 30 | 0 | 0 | 13 | 0 | 0 | 18 |
| mpc_aware | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Per-cell detail

| payload | μ | controller | falls | vel. error (m/s) | v / cmd | slip events / 10 s | slip distance (m) | trunk height (m) |
|---|---|---|---|---|---|---|---|---|
| 0 kg | 0.6 | rl_flat | 0/30 | 0.085 ± 0.014 | 0.95 | 146 | 6.47 | 0.253 |
| 0 kg | 0.6 | rl_rough | 0/30 | 0.125 ± 0.033 | 0.77 | 209 | 8.72 | 0.236 |
| 0 kg | 0.6 | mpc_nominal | 0/30 | 0.036 ± 0.009 | 0.97 | 212 | 2.89 | 0.290 |
| 0 kg | 0.6 | mpc_aware | 0/30 | 0.036 ± 0.009 | 0.97 | 212 | 2.89 | 0.290 |
| 0 kg | 0.3 | rl_flat | 0/30 | 0.077 ± 0.013 | 0.93 | 154 | 8.27 | 0.252 |
| 0 kg | 0.3 | rl_rough | 0/30 | 0.099 ± 0.036 | 0.84 | 280 | 11.82 | 0.232 |
| 0 kg | 0.3 | mpc_nominal | 0/30 | 0.038 ± 0.012 | 0.96 | 301 | 4.00 | 0.290 |
| 0 kg | 0.3 | mpc_aware | 0/30 | 0.038 ± 0.012 | 0.96 | 282 | 3.56 | 0.290 |
| 0 kg | 0.2 | rl_flat | 0/30 | 0.082 ± 0.014 | 0.88 | 166 | 9.78 | 0.250 |
| 0 kg | 0.2 | rl_rough | 0/30 | 0.106 ± 0.036 | 0.81 | 247 | 14.44 | 0.232 |
| 0 kg | 0.2 | mpc_nominal | 30/30 | – | – | 276 | 5.03 | – |
| 0 kg | 0.2 | mpc_aware | 0/30 | 0.041 ± 0.015 | 0.94 | 335 | 4.34 | 0.290 |
| 3 kg | 0.6 | rl_flat | 0/30 | 0.093 ± 0.027 | 0.88 | 134 | 8.02 | 0.243 |
| 3 kg | 0.6 | rl_rough | 0/30 | 0.144 ± 0.050 | 0.73 | 178 | 9.20 | 0.227 |
| 3 kg | 0.6 | mpc_nominal | 0/30 | 0.033 ± 0.009 | 0.97 | 201 | 2.85 | 0.276 |
| 3 kg | 0.6 | mpc_aware | 0/30 | 0.031 ± 0.008 | 0.99 | 202 | 2.89 | 0.285 |
| 3 kg | 0.3 | rl_flat | 0/30 | 0.089 ± 0.024 | 0.88 | 136 | 9.46 | 0.242 |
| 3 kg | 0.3 | rl_rough | 0/30 | 0.108 ± 0.044 | 0.83 | 231 | 12.28 | 0.223 |
| 3 kg | 0.3 | mpc_nominal | 0/30 | 0.035 ± 0.012 | 0.96 | 228 | 3.34 | 0.275 |
| 3 kg | 0.3 | mpc_aware | 0/30 | 0.033 ± 0.011 | 0.97 | 258 | 3.42 | 0.285 |
| 3 kg | 0.2 | rl_flat | 0/30 | 0.101 ± 0.024 | 0.83 | 143 | 10.89 | 0.241 |
| 3 kg | 0.2 | rl_rough | 0/30 | 0.112 ± 0.046 | 0.80 | 209 | 15.00 | 0.223 |
| 3 kg | 0.2 | mpc_nominal | 13/30 | 0.039 ± 0.006 | 0.96 | 282 | 3.79 | 0.274 |
| 3 kg | 0.2 | mpc_aware | 0/30 | 0.035 ± 0.013 | 0.96 | 324 | 4.19 | 0.284 |
| 6 kg | 0.6 | rl_flat | 0/30 | 0.131 ± 0.044 | 0.78 | 110 | 11.34 | 0.231 |
| 6 kg | 0.6 | rl_rough | 0/30 | 0.161 ± 0.060 | 0.69 | 150 | 9.72 | 0.218 |
| 6 kg | 0.6 | mpc_nominal | 0/30 | 0.032 ± 0.009 | 0.98 | 207 | 2.96 | 0.262 |
| 6 kg | 0.6 | mpc_aware | 0/30 | 0.029 ± 0.007 | 0.99 | 209 | 2.98 | 0.282 |
| 6 kg | 0.3 | rl_flat | 0/30 | 0.111 ± 0.039 | 0.82 | 118 | 11.21 | 0.233 |
| 6 kg | 0.3 | rl_rough | 0/30 | 0.120 ± 0.056 | 0.80 | 140 | 12.53 | 0.213 |
| 6 kg | 0.3 | mpc_nominal | 0/30 | 0.036 ± 0.013 | 0.96 | 215 | 3.32 | 0.261 |
| 6 kg | 0.3 | mpc_aware | 0/30 | 0.030 ± 0.010 | 0.98 | 228 | 3.37 | 0.281 |
| 6 kg | 0.2 | rl_flat | 0/30 | 0.125 ± 0.034 | 0.77 | 124 | 12.28 | 0.232 |
| 6 kg | 0.2 | rl_rough | 0/30 | 0.117 ± 0.056 | 0.80 | 191 | 15.22 | 0.214 |
| 6 kg | 0.2 | mpc_nominal | 18/30 | 0.040 ± 0.010 | 0.95 | 249 | 3.35 | 0.261 |
| 6 kg | 0.2 | mpc_aware | 0/30 | 0.033 ± 0.012 | 0.96 | 309 | 4.11 | 0.281 |

**Reading the tables honestly**

- `mpc_nominal` and `mpc_aware` are the same controller at 0 kg, μ = 0.6, so their rows match exactly
  (a useful consistency check). They differ only by μ at 0 kg, and only by mass at μ = 0.6.
- Failure mode of the wrong cone: the nominal MPC asks for tangential forces up to 0.6/√2 · fz ≈ 0.42 fz on a
  floor that gives 0.2 fz. The feet slide and the legs splay, and the trunk drops below 0.15 m. Median fall time is 8.4 s at 0 kg
  (bimodal: a quarter of the runs fall within 1.7 s, the rest late in the episode) and 2.2 s / 1.9 s with
  3 / 6 kg.  I did **not** investigate why the
  payload cells (13/30, 18/30) fall less often than 0 kg (30/30). A plausible but untested guess: the nominal-mass
  model under-asks for force with a payload, which also lowers the tangential demand.
- **Slip events vs slip distance disagree.** The MPC has *more* slip events (it makes many short slides at
  touchdown and lift-off, 0.15 s swings) but its feet slide roughly a third to a half as far as the RL policies'. I report both. I
  trust the distance more, because the event count is dominated by brief touchdown transients.
- The MPC's velocity tracking benefits from things the RL policy does not get: a velocity ramp, the
  trot schedule, and a reference trajectory. Both read the true base velocity. The RL policies under-track on
  nominal ground too (0.95 / 0.77 of the command), as reported in quadruped-rl.
- Fall rate does not separate the RL policies from anything here. Their PD stance is very forgiving (the
  quadruped-rl README notes that even random actions never tipped the robot over).

## What failed and how I fixed it

These all happened while building this, in this order. Numbers come from the tuning runs (4–6 seeds,
6–10 s episodes), not from the final grid.

1. **The first trot pitched nose-down by ~10° and never recovered.** The MPC kept asking for more pitch-up
   moment that never arrived. Comparing commanded and measured contact forces showed the stance feet
   delivered only ~1.4 N of the ~19.5 N forward force the MPC asked for. Cause: the Menagerie Go1 has
   2 N·m·s/rad viscous damping in every joint, which costs ~5 N·m at the hip during a 0.5 m/s stance
   sweep. Fix: feed the joint damping and friction loss forward.
2. **τ = −Jᵀf alone ignores the legs' own weight.** In a standing test with constant commanded forces equal
   to the weight, the trunk climbed from 0.272 m to 0.306 m in 0.3 s, because the bias term was missing from the
   torque. Fix: τ = −Jᵀf + h(q, q̇). After both fixes the realised forward force was ~65–90 % of the command in a standing test
   (the rest goes into accelerating the leg links), which the 33 Hz replanning absorbs.
3. **Every payload run fell, including the MPC that "knew" the mass (3 kg: 4/4, 6 kg: 4/4).** The robot
   sagged right from the first step. The MPC's first solve with 6 kg gave ~0 N of total vertical force,
   because it believed the CoM was at 0.378 m (12 cm too high). Cause: I added the payload by editing
   `model.body_mass`, but `data.subtree_com` divides by `body_subtreemass`, a constant MuJoCo only computes
   when the model is compiled. Fix: `mj_setConst` after changing the mass, plus a regression test
   that recomputes the CoM by hand. Afterwards: 0/4 falls at 3 and 6 kg.
4. **On μ = 0.2 even the friction-aware MPC fell in 4/4 runs within ~1.5 s.** Two causes:
   - With the plain pyramid |fx|, |fy| ≤ μfz, the commanded tangential/normal ratio reached 0.42 (99th
     percentile) at μ = 0.3. That is √2·μ, outside MuJoCo's elliptic cone, so feet slid. Fix: inner pyramid μ/√2.
   - Stance legs were pure force sources with no feedback, so once a foot began to slide nothing stopped it.
     The legs splayed and the trunk dropped below 0.15 m. Fix: 10 N·s/m Cartesian damping on the stance foot's velocity.
   Together these took μ = 0.2 from 4/4 falls to 0/4 (and 6 kg + μ = 0.2 from 4/4 to 0/4). I did not ablate
   which of the two matters more.
5. **Starting at full speed dragged the feet.** The velocity reference was applied during the 0.3 s
   stand, so the MPC accelerated the body over planted feet. The rear feet ended up 0.41 m behind the
   trunk when the trot began. Fix: a 1 m/s² ramp that starts only when the trot starts.
6. **The MIT Cheetah 3 cost weights did not transfer as-is.** With roll/pitch weights of 0.25 and
   α = 4e-5, the 12.7 kg Go1 held a several-degree pitch offset. I raised roll/pitch to 5 and velocity to 1, and lowered α to 1e-6.
   These changes were made together with fixes 1–2, so I cannot say how much each one contributed.
7. **A swing-trajectory "improvement" made things worse.** I tried delaying the swing's horizontal motion
   until the foot had cleared the ground, to reduce scuffing. At μ = 0.6 it produced the first fall on
   nominal ground (1/4). Reverted.
8. **Episodes were not reproducible.** OSQP warm-starts from the previous solve, and the solver was reused
   across episodes, so results depended on episode order (a determinism test caught a 1e-5 difference). Fix: reset the solver each episode.
9. **The first slip metric measured the wrong thing.** It used the foot-sphere centre speed, which also
   counts rolling. It now uses the velocity of the foot's material point at the contact (`mj_jac` at the
   contact position), i.e. actual sliding.


## What I did not get to

- **State estimation.** Both controllers read the true base state. A Kalman filter on IMU + leg kinematics is
  the obvious next step and would likely hurt the MPC more on μ = 0.2 (stance-foot slip corrupts leg odometry).
- **Ablations** of the two low-friction fixes (inner pyramid vs stance-foot damping) and of the cost weights.
  The tuning runs used 4–6 seeds; the final grid only covers the final configuration.
- **Online friction / mass estimation.** `mpc_aware` is *told* the true μ and mass. A real "aware" controller would
  have to estimate them; that is the interesting follow-up.
- **Harsher cases that might separate RL from MPC**: lateral pushes on ice, μ = 0.1, speeds > 0.8 m/s, turning.
- Only one trot timing (0.30 s, duty 0.5) and one MPC rate (33 Hz) were evaluated.

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,rl]"          # rl = stable-baselines3 + torch, only for the PPO baseline
./scripts/fetch_model.sh             # Go1 from mujoco_menagerie @ 526cc49 into third_party/
pytest -q
OMP_NUM_THREADS=2 python -m legged_mpc.evaluate --trials 30 --workers 2 --out results/grid.json
python scripts/make_tables.py results/grid.json > results/tables.md
python scripts/rl_sanity.py --trials 10
python scripts/render_gif.py --old rl_flat --new mpc_aware --out media/before_after.gif
mjpython scripts/view.py --payload 6 --friction 0.2          # live viewer (python on Linux)
```

## Licence

Code: MIT ([LICENSE](LICENSE)). The Unitree Go1 model and meshes come from
[google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3-Clause,
© Unitree Robotics); they are **not** redistributed here. `scripts/fetch_model.sh` fetches them at the pinned
commit `526cc497b73413ecd990200b926be9357c6e6b26` into the git-ignored `third_party/`, where the licence file
sits next to the model. The PPO policies in `models/` come from quadruped-rl (MIT, same author).
