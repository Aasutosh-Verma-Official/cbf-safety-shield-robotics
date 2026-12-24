"""Comprehensive verification suite for the Time-Varying CBF-QP Safety Shield."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import numpy as np
import pytest
from scipy.optimize import minimize

from cbf_shield.cbf_qp import (
    CBFParams,
    build_cbf_constraints,
    cbf_safety_filter,
    solve_qp_3d,
)
from cbf_shield.dynamics import (
    Obstacle,
    RobotParams,
    WorkspaceBounds,
    lookahead_jacobian,
    lookahead_point,
    min_physical_clearance,
    step_obstacles,
    step_unicycle,
)
from cbf_shield.planners import HallucinatingAIPlanner, apf_controller
from cbf_shield.scenarios import (
    build_showcase_scenario,
    generate_scenarios,
    run_episode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lookahead_point_and_triangle_inequality_guarantee():
    robot = RobotParams()
    state = np.array([2.5, 3.1, 0.7], dtype=np.float64)
    p_L = lookahead_point(state, robot.lookahead)
    assert math.isclose(np.linalg.norm(p_L - state[:2]), robot.lookahead, rel_tol=1e-12)

    # Place an obstacle right on the h = 0 boundary for p_L
    obs = Obstacle(x=float(p_L[0]) + (robot.r_eff + 0.4), y=float(p_L[1]), vx=0.0, vy=0.0, radius=0.4)
    dist_center = math.hypot(state[0] - obs.x, state[1] - obs.y)
    physical_clearance = dist_center - (robot.radius + obs.radius)
    assert physical_clearance >= robot.safety_margin - 1e-12


def test_lookahead_jacobian_invertibility_and_finite_difference():
    robot = RobotParams()
    state = np.array([1.2, -0.8, 1.15], dtype=np.float64)
    u = np.array([0.85, -1.2], dtype=np.float64)
    J = lookahead_jacobian(float(state[2]), robot.lookahead)
    assert math.isclose(float(np.linalg.det(J)), robot.lookahead, rel_tol=1e-12)

    # Finite-difference dp_L/dt against J(theta) @ u
    eps = 1e-6
    p0 = lookahead_point(state, robot.lookahead)
    st_plus = np.array(
        [
            state[0] + eps * u[0] * math.cos(state[2]),
            state[1] + eps * u[0] * math.sin(state[2]),
            state[2] + eps * u[1],
        ],
        dtype=np.float64,
    )
    p1 = lookahead_point(st_plus, robot.lookahead)
    fd_vel = (p1 - p0) / eps
    analytic_vel = J @ u
    assert np.allclose(fd_vel, analytic_vel, atol=1e-5)


def test_unicycle_rk4_straight_and_arc_motion():
    robot = RobotParams(dt=0.02)
    # Pure straight motion
    s = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    for _ in range(50):
        s = step_unicycle(s, np.array([1.0, 0.0]), robot)
    assert np.allclose(s, [1.0, 0.0, 0.0], atol=1e-10)

    # Pure circular arc: v = 1.0, w = 1.0 => radius = 1.0, after pi/2 s => (1, 1, pi/2)
    s2 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    robot_arc = RobotParams(dt=math.pi / 200.0)
    for _ in range(100):
        s2 = step_unicycle(s2, np.array([1.0, 1.0]), robot_arc)
    assert np.allclose(s2, [1.0, 1.0, math.pi / 2.0], atol=1e-6)


def test_obstacle_cbf_lie_derivative_finite_difference():
    robot = RobotParams()
    cbf = CBFParams(use_time_varying=True)
    bounds = WorkspaceBounds()
    state = np.array([3.0, 4.0, 0.4], dtype=np.float64)
    obs = Obstacle(4.5, 4.3, 0.0, 0.0, 0.45)
    u = np.array([1.1, -0.7], dtype=np.float64)

    A, _, _, h0, _ = build_cbf_constraints(state, [obs], bounds, robot, cbf)
    lg_h = -A[9, :2]

    eps = 1e-6
    st_next = np.array(
        [
            state[0] + eps * u[0] * math.cos(state[2]),
            state[1] + eps * u[0] * math.sin(state[2]),
            state[2] + eps * u[1],
        ],
        dtype=np.float64,
    )
    _, _, _, h1, _ = build_cbf_constraints(st_next, [obs], bounds, robot, cbf)
    dh_dt_fd = (h1 - h0) / eps
    assert math.isclose(dh_dt_fd, float(lg_h @ u), rel_tol=1e-4, abs_tol=1e-5)


def test_wall_cbf_lie_derivatives_finite_difference():
    robot = RobotParams()
    cbf = CBFParams()
    bounds = WorkspaceBounds(0.0, 10.0, 0.0, 6.0)
    state = np.array([2.0, 3.0, -0.6], dtype=np.float64)
    u = np.array([0.9, 1.3], dtype=np.float64)

    A, b, _, _, _ = build_cbf_constraints(state, [], bounds, robot, cbf)
    p0 = lookahead_point(state, robot.lookahead)
    r_eff = robot.r_eff
    h_walls_0 = np.array([
        p0[0] - (bounds.x_min + r_eff),
        (bounds.x_max - r_eff) - p0[0],
        p0[1] - (bounds.y_min + r_eff),
        (bounds.y_max - r_eff) - p0[1],
    ])
    eps = 1e-6
    st1 = np.array([
        state[0] + eps * u[0] * math.cos(state[2]),
        state[1] + eps * u[0] * math.sin(state[2]),
        state[2] + eps * u[1],
    ])
    p1 = lookahead_point(st1, robot.lookahead)
    h_walls_1 = np.array([
        p1[0] - (bounds.x_min + r_eff),
        (bounds.x_max - r_eff) - p1[0],
        p1[1] - (bounds.y_min + r_eff),
        (bounds.y_max - r_eff) - p1[1],
    ])
    fd = (h_walls_1 - h_walls_0) / eps
    analytic = -A[5:9, :2] @ u
    assert np.allclose(fd, analytic, atol=1e-4)
    assert np.allclose(b[5:9], cbf.alpha_wall * h_walls_0, atol=1e-12)


def test_time_varying_dh_dt_sign_and_finite_difference():
    robot = RobotParams()
    bounds = WorkspaceBounds()
    state = np.array([3.0, 4.0, 0.0], dtype=np.float64)

    # Approaching obstacle (moving left toward robot): dh/dt must be negative
    obs_approach = Obstacle(5.0, 4.0, -0.5, 0.0, 0.35)
    # Receding obstacle (moving right away from robot): dh/dt must be positive
    obs_recede = Obstacle(5.0, 4.0, 0.5, 0.0, 0.35)

    cbf_tv = CBFParams(use_time_varying=True)
    cbf_st = CBFParams(use_time_varying=False)

    _, b_tv_app, _, h0, _ = build_cbf_constraints(state, [obs_approach], bounds, robot, cbf_tv)
    _, b_st_app, _, _, _ = build_cbf_constraints(state, [obs_approach], bounds, robot, cbf_st)
    dh_dt_app = float(b_tv_app[9] - b_st_app[9])
    assert dh_dt_app < 0.0

    _, b_tv_rec, _, _, _ = build_cbf_constraints(state, [obs_recede], bounds, robot, cbf_tv)
    _, b_st_rec, _, _, _ = build_cbf_constraints(state, [obs_recede], bounds, robot, cbf_st)
    dh_dt_rec = float(b_tv_rec[9] - b_st_rec[9])
    assert dh_dt_rec > 0.0

    # Verify finite-difference dh/dt at u = 0
    eps = 1e-6
    obs_next = Obstacle(obs_approach.x + eps * obs_approach.vx, obs_approach.y, obs_approach.vx, obs_approach.vy, obs_approach.radius)
    _, _, _, h1, _ = build_cbf_constraints(state, [obs_next], bounds, robot, cbf_tv)
    assert math.isclose((h1 - h0) / eps, dh_dt_app, rel_tol=1e-4)


def test_qp_solver_kkt_optimality_matches_scipy_slsqp():
    rng = np.random.default_rng(123)
    robot = RobotParams()
    cbf = CBFParams(swirl_gain=0.0, use_time_varying=True)
    bounds = WorkspaceBounds()

    for _ in range(25):
        state = np.array([rng.uniform(1.5, 10.5), rng.uniform(1.5, 6.5), rng.uniform(-math.pi, math.pi)])
        u_nom = np.array([rng.uniform(-0.8, 1.8), rng.uniform(-3.0, 3.0)])
        obstacles = [
            Obstacle(
                float(state[0] + rng.uniform(-1.6, 1.6)),
                float(state[1] + rng.uniform(-1.6, 1.6)),
                float(rng.uniform(-0.5, 0.5)),
                float(rng.uniform(-0.5, 0.5)),
                float(rng.uniform(0.25, 0.50)),
            )
            for _ in range(4)
        ]

        A, b, _, _, _ = build_cbf_constraints(state, obstacles, bounds, robot, cbf)
        z_nom = np.array([u_nom[0], u_nom[1], 0.0], dtype=np.float64)
        H_diag = np.array([cbf.w_v, cbf.w_omega, 2.0 * cbf.p_slack], dtype=np.float64)
        v0 = float(np.clip(u_nom[0], robot.v_min, robot.v_max))
        w0 = float(np.clip(u_nom[1], -robot.omega_max, robot.omega_max))
        d0 = max(0.0, float(np.max(A[5:, 0] * v0 + A[5:, 1] * w0 - b[5:])))
        z_init = np.array([v0, w0, d0], dtype=np.float64)

        z_ours, _, _ = solve_qp_3d(H_diag, z_nom, A, b, z_init, max_iter=50)

        # Primal feasibility
        assert float(np.max(A @ z_ours - b)) <= 1e-9

        # Cross-check with SciPy SLSQP (scale objective by 1e-3 so SLSQP linesearch stays well-conditioned when slack > 0)
        scale = 1e-3

        def obj(z):
            diff = z - z_nom
            return 0.5 * float(np.sum(H_diag * diff * diff))

        def obj_scaled(z):
            return scale * obj(z)

        def jac_scaled(z):
            return scale * (H_diag * (z - z_nom))

        res = minimize(
            obj_scaled,
            z_init,
            jac=jac_scaled,
            method="SLSQP",
            constraints={"type": "ineq", "fun": lambda z: b - A @ z, "jac": lambda z: -A},
            options={"ftol": 1e-12, "maxiter": 200},
        )
        assert res.success
        assert obj(z_ours) <= obj(res.x) + 1e-6
        assert np.allclose(z_ours, res.x, atol=1e-4)


def test_minimal_intervention_in_free_space():
    robot = RobotParams()
    cbf = CBFParams()
    bounds = WorkspaceBounds(0.0, 12.0, 0.0, 8.0)
    state = np.array([6.0, 4.0, 0.2], dtype=np.float64)
    u_nom = np.array([1.1, -0.4], dtype=np.float64)

    res = cbf_safety_filter(state, u_nom, [], bounds, robot, cbf)
    assert np.allclose(res.u_safe, u_nom, atol=1e-12)
    assert res.intervened is False
    assert res.iterations == 0
    assert res.slack == 0.0


def test_hard_actuator_bounds_enforced():
    robot = RobotParams()
    cbf = CBFParams()
    bounds = WorkspaceBounds()
    state = np.array([6.0, 4.0, 0.0], dtype=np.float64)
    for u_nom in [np.array([50.0, 50.0]), np.array([-50.0, -50.0]), np.array([10.0, -25.0])]:
        res = cbf_safety_filter(state, u_nom, [], bounds, robot, cbf)
        assert robot.v_min - 1e-12 <= res.u_safe[0] <= robot.v_max + 1e-12
        assert -robot.omega_max - 1e-12 <= res.u_safe[1] <= robot.omega_max + 1e-12


def test_forward_invariance_static_head_on_obstacle():
    robot = RobotParams()
    cbf = CBFParams(use_time_varying=True)
    bounds = WorkspaceBounds()
    state = np.array([2.0, 4.0, 0.0], dtype=np.float64)
    obs = [Obstacle(4.2, 4.0, 0.0, 0.0, 0.55)]
    u_nom = np.array([1.4, 0.0], dtype=np.float64)

    for _ in range(250):
        res = cbf_safety_filter(state, u_nom, obs, bounds, robot, cbf)
        assert res.h_obs_min >= -1e-3
        state = step_unicycle(state, res.u_safe, robot)
        c_all, _, _ = min_physical_clearance(state, obs, bounds, robot.radius)
        assert c_all > 0.05


def test_forward_invariance_crossing_moving_obstacle():
    robot = RobotParams()
    cbf = CBFParams(use_time_varying=True)
    bounds = WorkspaceBounds()
    state = np.array([2.0, 4.0, 0.0], dtype=np.float64)
    obstacles = [Obstacle(5.0, 1.8, -0.05, 0.48, 0.35)]
    u_nom = np.array([1.3, 0.0], dtype=np.float64)

    for _ in range(300):
        res = cbf_safety_filter(state, u_nom, obstacles, bounds, robot, cbf)
        assert res.slack < 1e-4
        state = step_unicycle(state, res.u_safe, robot)
        obstacles = step_obstacles(obstacles, bounds, robot.dt)
        c_all, _, _ = min_physical_clearance(state, obstacles, bounds, robot.radius)
        assert c_all > 0.05


def test_time_varying_term_prevents_moving_obstacle_clip():
    robot = RobotParams()
    bounds = WorkspaceBounds()
    # Robot parked at (4, 4) facing right, obstacle approaching directly from right at -0.50 m/s
    state = np.array([4.0, 4.0, 0.0], dtype=np.float64)
    obs_init = [Obstacle(5.35, 4.0, -0.50, 0.0, 0.35)]
    u_nom = np.array([0.8, 0.0], dtype=np.float64)

    # Compare first filtered control: tv_cbf must brake/reverse earlier than static_cbf
    res_tv = cbf_safety_filter(state, u_nom, obs_init, bounds, robot, CBFParams(use_time_varying=True, swirl_gain=0.0))
    res_st = cbf_safety_filter(state, u_nom, obs_init, bounds, robot, CBFParams(use_time_varying=False, swirl_gain=0.0))
    assert res_tv.u_safe[0] < res_st.u_safe[0] - 0.1


def test_geofence_walls_forward_invariance():
    robot = RobotParams()
    cbf = CBFParams()
    bounds = WorkspaceBounds(0.0, 8.0, 0.0, 6.0)
    # Drive straight toward each of the 4 walls
    starts = [
        (np.array([6.5, 3.0, 0.0]), np.array([1.5, 0.0])),
        (np.array([1.5, 3.0, math.pi]), np.array([1.5, 0.0])),
        (np.array([4.0, 4.5, math.pi / 2.0]), np.array([1.5, 0.0])),
        (np.array([4.0, 1.5, -math.pi / 2.0]), np.array([1.5, 0.0])),
    ]
    for st0, u_nom in starts:
        st = st0.copy()
        for _ in range(150):
            res = cbf_safety_filter(st, u_nom, [], bounds, robot, cbf)
            st = step_unicycle(st, res.u_safe, robot)
            _, _, c_wall = min_physical_clearance(st, [], bounds, robot.radius)
            assert c_wall > 0.05


def test_soft_slack_zero_when_feasible_and_nonzero_when_squeezed():
    robot = RobotParams()
    cbf = CBFParams(swirl_gain=0.0)
    bounds = WorkspaceBounds()
    state = np.array([5.0, 4.0, 0.0], dtype=np.float64)

    # Feasible state
    obs_ok = [Obstacle(7.0, 4.0, 0.0, 0.0, 0.4)]
    res_ok = cbf_safety_filter(state, np.array([1.0, 0.0]), obs_ok, bounds, robot, cbf)
    assert res_ok.slack == 0.0

    # Artificially impossible state (robot already inside two opposing obstacles)
    obs_squeeze = [
        Obstacle(5.3, 4.0, -2.0, 0.0, 0.4),
        Obstacle(4.9, 4.0, 2.0, 0.0, 0.4),
    ]
    res_sq = cbf_safety_filter(state, np.array([0.0, 0.0]), obs_squeeze, bounds, robot, cbf)
    assert res_sq.slack > 0.0
    assert robot.v_min <= res_sq.u_safe[0] <= robot.v_max


def test_scenario_generator_and_planner_determinism():
    s1 = generate_scenarios(5, seed=42)
    s2 = generate_scenarios(5, seed=42)
    for a, b in zip(s1, s2):
        assert np.allclose(a.start, b.start)
        assert np.allclose(a.goal, b.goal)
        assert len(a.obstacles) == len(b.obstacles)

    p1 = HallucinatingAIPlanner(goal=np.array([10.0, 4.0]), seed=77)
    p2 = HallucinatingAIPlanner(goal=np.array([10.0, 4.0]), seed=77)
    st = np.array([1.0, 4.0, 0.0])
    for _ in range(20):
        u1, h1 = p1.compute_nominal(st, s1[0].obstacles, RobotParams())
        u2, h2 = p2.compute_nominal(st, s1[0].obstacles, RobotParams())
        assert np.allclose(u1, u2)
        assert h1 == h2


def test_apf_tracks_nominal_in_free_space():
    robot = RobotParams()
    bounds = WorkspaceBounds()
    state = np.array([6.0, 4.0, 0.3], dtype=np.float64)
    u_nom = np.array([1.0, -0.5], dtype=np.float64)
    u_apf = apf_controller(state, u_nom, [], bounds, robot)
    assert np.allclose(u_apf, u_nom, atol=1e-12)


def test_showcase_episode_safety_and_goal_completion():
    showcase = build_showcase_scenario()
    tr_un = run_episode(showcase, mode="unshielded")
    tr_tv = run_episode(showcase, mode="tv_cbf")

    assert tr_un.collided is True
    assert tr_tv.collided is False
    assert tr_tv.reached_goal is True
    assert tr_tv.min_clearance > 0.10
    assert float(np.min(tr_tv.h_min_hist)) >= -1e-4


def test_c99_build_and_python_parity():
    c_dir = REPO_ROOT / "c_shield"
    parity_csv = REPO_ROOT / "outputs" / "parity_episode.csv"
    assert parity_csv.exists(), "Run scripts/run_benchmark.py first to generate parity_episode.csv"

    build = subprocess.run(
        ["make", "clean", "all"],
        cwd=c_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, f"C99 build failed:\n{build.stderr}"

    run = subprocess.run(
        [str(c_dir / "test_cbf_parity"), str(parity_csv)],
        cwd=c_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, f"C99 parity failed:\n{run.stdout}\n{run.stderr}"
    assert "PARITY_OK" in run.stdout

    metrics = {}
    for line in run.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            metrics[k.strip()] = v.strip()
    assert float(metrics["max_err_v"]) < 1e-8
    assert float(metrics["max_err_w"]) < 1e-8
