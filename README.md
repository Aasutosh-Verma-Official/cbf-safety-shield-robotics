# Time-Varying Control Barrier Function (CBF-QP) Safety Shield for AI Robot Planners

A reproducible safety-critical control framework in Python and zero-dependency C99 that wraps a noisy or hallucinating AI/LLM mobile robot planner and enforces **0 collisions** against static obstacles, crossing moving obstacles, and workspace geofence walls under hard actuator limits.

![Showcase Trajectory and Barrier Forward Invariance](outputs/fig1_cbf_trajectories_and_barriers.png)

---

## Project Overview (STAR Summary)

- **Situation:** Learned robot planners and LLM/VLM-based navigation policies can output useful high-level paths, but they still make unsafe mistakes. They can hallucinate shortcuts through obstacles, miss fast-moving pedestrians, or emit noisy velocity commands that violate hardware limits.
- **Task:** Build a lightweight, mathematically grounded safety filter that sits between any untrusted nominal planner and the robot's low-level motor controller. It must preserve the planner's intent in free space while guaranteeing zero collisions in cluttered, dynamic scenes, and it must run fast enough for real-time embedded hardware.
- **Action:** Formulated a Time-Varying Control Barrier Function Quadratic Program (**CBF-QP**) over a shifted lookahead point on a 2D differential-drive unicycle robot. Implemented a deterministic 3-variable Primal Active-Set QP solver in both Python and zero-dependency C99 (zero `malloc`, static workspace only), and benchmarked it across 100 deterministic randomized scenarios against three baselines (Unshielded AI Planner, Artificial Potential Field, and Static-Only CBF-QP).
- **Result:** Across 100 cluttered scenarios with static obstacles and 2 to 3 crossing dynamic obstacles, the Full Time-Varying CBF-QP reduced collisions from **97/100 (97.0%)** down to **0/100 (0.0%)**, raised collision-free goal completion from **3.0%** to **82.0%**, and maintained strictly positive physical surface clearance (**+0.0033 m** worst-case). The matching C99 filter runs in **0.20 us/step mean** (**0.43 us p99**) with **2.22e-16** max control error against Python.

---

## Plain-English Technical Guide (PEEL)

### 1. Why a Shifted Lookahead Point?
- **Point:** A standard differential-drive robot cannot push sideways directly, which makes a standard distance barrier lose angular-velocity control authority.
- **Evidence:** For a unicycle state `x = [px, py, theta]` with control `u = [v, omega]`, the center position `[px, py]` only depends on `v` in its first time derivative, not on `omega`.
- **Explain:** By tracking a **shifted lookahead point** `p_L = [px + l*cos(theta), py + l*sin(theta)]` located `l = 0.20 m` ahead of the robot center, its velocity is `dp_L/dt = J(theta) u`, where `J(theta) = [[cos(theta), -l*sin(theta)], [sin(theta), l*cos(theta)]]`. Because `det(J(theta)) = l > 0`, `J(theta)` is always invertible, giving both `v` and `omega` direct relative-degree-1 authority over every obstacle and wall constraint.
- **Link:** By the triangle inequality (`||p_L - p|| = l`), keeping `p_L` at least `R_eff = R_robot + l + margin` away from every obstacle center guarantees that the physical robot body stays at least `margin` meters clear of every obstacle surface.

### 2. Control Barrier Functions, Lie Derivatives, and Forward Invariance
- **Point:** A **Control Barrier Function (CBF)** turns collision avoidance into a single linear inequality on the robot's velocity command at every control step.
- **Evidence:** For each circular obstacle `i` at position `o_i(t)` with velocity `v_{o,i}` and radius `r_i`, we define the safety margin function:
  `h_i(x, t) = ||p_L(x) - o_i(t)||^2 - (R_eff + r_i)^2`
  The safe set is every state where `h_i(x, t) >= 0`.
- **Explain:** **Forward invariance** means that if the robot starts safe (`h_i >= 0`) and always picks a control `u` satisfying `dh_i/dt >= -alpha * h_i(x, t)` (for a positive decay rate `alpha > 0`), then `h_i(x, t)` can never cross below zero. Expanding `dh_i/dt` gives two terms:
  - **Lie derivative (`L_g h_i u`):** `2 (p_L - o_i)^T J(theta) u`, which measures how fast the robot's own velocity command `u` pushes `p_L` away from the obstacle.
  - **Time-varying term (`dh_i/dt_partial`):** `-2 (p_L - o_i)^T v_{o,i}`, which accounts for the obstacle moving toward or away from the robot.
- **Link:** In the 100-scenario ablation below, dropping `dh_i/dt_partial` (Static-Only CBF-QP) causes **10/100 collisions** against moving pedestrians, while keeping it achieves **0/100 collisions**.

### 3. Minimal-Intervention Quadratic Programming (QP)
- **Point:** Instead of replacing the AI planner, the safety shield solves a small convex **Quadratic Program (QP)** at 50 Hz that finds the closest safe command `u*` to the planner's nominal command `u_nom`.
- **Evidence:** At every timestep, the filter solves:
  `min_{v, omega, delta}  0.5 * w_v * (v - v_nom)^2 + 0.5 * w_omega * (omega - w_ref)^2 + p_slack * delta^2`
  subject to hard actuator limits (`v in [-0.60, 1.50] m/s`, `omega in [-2.60, 2.60] rad/s`), `delta >= 0`, four workspace geofence wall CBFs, and all obstacle CBFs.
- **Explain:** When `u_nom` is already safe in free space, the solver returns `u* = u_nom` in 0 iterations with zero modification. When an obstacle or wall threatens safety, the QP bends `u*` just enough to keep `h_min >= 0`. A small tangential yaw bias on `w_ref` in the objective (never relaxing any barrier constraint) prevents symmetric head-on deadlocks.
- **Link:** Figure 2 shows this minimal-intervention behavior across the showcase episode, including an AI hallucination window around `t = 9.6 s`.

![Minimal Intervention Controls](outputs/fig2_minimal_intervention_and_controls.png)

---

## 100-Scenario Stress Benchmark Results

All four controllers were evaluated on the same 100 deterministic randomized scenarios (`seed=42`, `dt=0.02 s` / 50 Hz, 12 m x 8 m geofenced workspace, 4 to 5 static obstacles, 2 to 3 crossing dynamic obstacles at 0.36 to 0.50 m/s, plus intermittent AI hallucination shortcuts and policy noise).

| Controller | Collisions (/100) | Collision Rate | Safe Goal Success | Worst-Case Clearance | Intervention Rate | Mean Solve Time (Python) | p99 Solve Time (Python) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unshielded AI Planner** | 97 / 100 | 97.0% | 3.0% | -0.8431 m | 0.0% | 0.6 us | 1.0 us |
| **APF Reactive Baseline** | 1 / 100 | 1.0% | 33.0% | -0.4421 m | 85.3% | 11.2 us | 19.7 us |
| **Static-Only CBF-QP** (no `dh/dt`) | 10 / 100 | 10.0% | 77.0% | -0.2384 m | 57.3% | 114.9 us | 267.7 us |
| **Full Time-Varying CBF-QP Shield** | **0 / 100** | **0.0%** | **82.0%** | **+0.0033 m** | **57.8%** | **120.7 us** | **274.0 us** |

![100-Scenario Benchmark Comparison](outputs/fig3_benchmark_100_scenarios.png)

---

## Zero-Dependency Embedded C99 Real-Time Filter

The `c_shield/` directory contains a standalone C99 implementation (`cbf_shield.h`, `cbf_shield.c`) using only `<math.h>`, `<stdint.h>`, and `<stddef.h>`, with static pre-allocated memory and zero dynamic allocation.

| Metric | Verified Value |
| :--- | :--- |
| Compiler flags | `gcc -O3 -Wall -Wextra -Werror -std=c99` (0 warnings) |
| Object code size (`cbf_shield.o`) | `7,029 bytes` `.text`, `0 bytes` `.data`, `0 bytes` `.bss` |
| Static RAM footprint | `1,496 bytes` total (`CbfWorkspace` 1,312 B + params/output 184 B) |
| Per-step solve latency (632 closed-loop steps) | **0.20 us mean**, **0.13 us p50**, **0.43 us p99** |
| Max Python-vs-C99 parity error (`|v_c - v_py|`) | **2.22e-16 m/s** |
| Max Python-vs-C99 parity error (`|w_c - w_py|`) | **3.89e-16 rad/s** |
| Max barrier value parity error (`|h_c - h_py|`) | **0.00e+00** |

---

## Repository Structure

```text
cbf-safety-shield-robotics/
├── src/cbf_shield/
│   ├── dynamics.py        # Unicycle RK4 kinematics, lookahead p_L, Jacobian J(theta), clearance
│   ├── cbf_qp.py          # Time-varying CBF constraints & exact 3D Primal Active-Set QP solver
│   ├── planners.py        # Hallucinating AI/LLM planner & reactive APF baseline
│   └── scenarios.py       # 100-scenario generator, showcase scene, closed-loop runner
├── c_shield/
│   ├── cbf_shield.h       # Zero-dependency C99 public API
│   ├── cbf_shield.c       # Zero-malloc C99 CBF-QP filter implementation
│   ├── test_cbf_parity.c  # Closed-loop Python parity & latency benchmark
│   └── Makefile
├── scripts/
│   ├── run_benchmark.py   # Runs 100-scenario benchmark & exports parity CSV
│   └── generate_visuals.py# Renders 3x 300 DPI figures & 720p split-screen MP4
├── tests/
│   └── test_cbf_shield.py # 18 pytest tests (Lie derivatives, SciPy KKT optimality, C99 parity)
├── outputs/               # Benchmark JSON, 300 DPI PNGs, and 720p demo video
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
# 1. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the 100-scenario stress benchmark (generates outputs/benchmark_summary.json & parity CSV)
python scripts/run_benchmark.py

# 3. Build and verify the zero-dependency C99 filter against Python
cd c_shield && make all && make size && ./test_cbf_parity ../outputs/parity_episode.csv && cd ..

# 4. Run all 18 unit, KKT optimality, forward-invariance, and C99 parity tests
pytest -v

# 5. Regenerate all 300 DPI figures and the 720p split-screen demo video
python scripts/generate_visuals.py
```

---

## License

MIT License. Copyright (c) 2026 Aasutosh Verma.
