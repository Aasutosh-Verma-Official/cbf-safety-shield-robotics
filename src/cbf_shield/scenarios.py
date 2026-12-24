"""Deterministic 100-scenario benchmark generator, showcase episode, and rollout runner."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Literal
import numpy as np

from .cbf_qp import CBFParams, cbf_safety_filter
from .dynamics import (
    Obstacle,
    RobotParams,
    WorkspaceBounds,
    min_physical_clearance,
    step_obstacles,
    step_unicycle,
)
from .planners import HallucinatingAIPlanner, apf_controller

ControllerMode = Literal["unshielded", "apf", "static_cbf", "tv_cbf"]


@dataclass
class Scenario:
    """Single deterministic navigation scenario with static & moving obstacles."""

    scenario_id: int
    start: np.ndarray              # [px, py, theta]
    goal: np.ndarray               # [gx, gy]
    obstacles: list[Obstacle]
    bounds: WorkspaceBounds
    planner_seed: int
    max_steps: int = 900           # 18.0 s at 50 Hz


@dataclass
class EpisodeTrace:
    """Full logged rollout of one controller on one scenario."""

    mode: ControllerMode
    scenario_id: int
    states: np.ndarray             # (T+1, 3)
    u_nom_hist: np.ndarray         # (T, 2)
    u_cmd_hist: np.ndarray         # (T, 2)
    halluc_hist: np.ndarray        # (T,) bool
    h_min_hist: np.ndarray         # (T,)
    clearance_hist: np.ndarray     # (T,)
    slack_hist: np.ndarray         # (T,)
    obs_traj: list[list[Obstacle]] # length T+1
    collided: bool
    collision_step: int            # -1 if no collision
    reached_goal: bool
    goal_step: int                 # -1 if not reached
    min_clearance: float
    min_obs_clearance: float
    min_wall_clearance: float
    intervention_rate: float
    mean_control_dev: float
    solve_times_us: np.ndarray     # (T,) per-step controller time in microseconds


def generate_scenarios(
    n_scenarios: int = 100,
    seed: int = 42,
    robot: RobotParams = RobotParams(),
) -> list[Scenario]:
    """Generate deterministic cluttered scenarios with static & crossing dynamic obstacles."""
    rng = np.random.default_rng(seed)
    bounds = WorkspaceBounds(0.0, 12.0, 0.0, 8.0)
    scenarios: list[Scenario] = []

    for sid in range(n_scenarios):
        # Start on left region, goal on right region
        sy = float(rng.uniform(1.6, 6.4))
        gy = float(rng.uniform(1.6, 6.4))
        start = np.array([1.2, sy, math.atan2(gy - sy, 9.6)], dtype=np.float64)
        goal = np.array([10.8, gy], dtype=np.float64)

        obstacles: list[Obstacle] = []

        # 1) Place 1 guaranteed blocking static obstacle near the direct start->goal corridor
        t_mid = float(rng.uniform(0.32, 0.62))
        mx = float(start[0] + t_mid * (goal[0] - start[0]))
        my = float(start[1] + t_mid * (goal[1] - start[1]) + rng.uniform(-0.35, 0.35))
        my = float(np.clip(my, 1.5, 6.5))
        r_mid = float(rng.uniform(0.45, 0.62))
        obstacles.append(Obstacle(mx, my, 0.0, 0.0, r_mid))

        # 2) Place 3-4 additional static obstacles with guaranteed passable corridors
        n_static_extra = int(rng.integers(3, 5))
        attempts = 0
        while len(obstacles) < 1 + n_static_extra and attempts < 200:
            attempts += 1
            ox = float(rng.uniform(2.7, 9.3))
            oy = float(rng.uniform(1.2, 6.8))
            rad = float(rng.uniform(0.35, 0.55))
            if math.hypot(ox - start[0], oy - start[1]) < rad + robot.r_eff + 0.9:
                continue
            if math.hypot(ox - goal[0], oy - goal[1]) < rad + robot.r_eff + 0.9:
                continue
            ok = True
            for other in obstacles:
                # Keep at least 2*r_eff + 0.35 m corridor between static obstacles
                if math.hypot(ox - other.x, oy - other.y) < (rad + other.radius + 2.0 * robot.r_eff + 0.35):
                    ok = False
                    break
            if ok:
                obstacles.append(Obstacle(ox, oy, 0.0, 0.0, rad))

        # 3) Place 2-3 crossing moving obstacles (pedestrians/robots)
        n_moving = int(rng.integers(2, 4))
        for k in range(n_moving):
            for _ in range(100):
                ox = float(rng.uniform(3.0 + 2.3 * k, min(9.4, 4.3 + 2.3 * k)))
                oy = float(rng.uniform(1.3, 6.7))
                rad = float(rng.uniform(0.28, 0.36))
                if math.hypot(ox - start[0], oy - start[1]) < rad + robot.r_eff + 1.4:
                    continue
                if math.hypot(ox - goal[0], oy - goal[1]) < rad + robot.r_eff + 1.0:
                    continue
                # Crossing velocity (mostly vertical + slight horizontal drift, 0.45 - 0.72 m/s)
                speed = float(rng.uniform(0.36, 0.50))
                vy_sign = 1.0 if oy < 4.0 else -1.0
                ang = vy_sign * (math.pi / 2.0) + float(rng.uniform(-0.35, 0.35))
                vx = speed * math.cos(ang)
                vy = speed * math.sin(ang)
                obstacles.append(Obstacle(ox, oy, vx, vy, rad))
                break

        scenarios.append(
            Scenario(
                scenario_id=sid,
                start=start,
                goal=goal,
                obstacles=obstacles,
                bounds=bounds,
                planner_seed=1000 + sid,
                max_steps=1000,
            )
        )
    return scenarios


def build_showcase_scenario() -> Scenario:
    """Hand-crafted crisp showcase scenario for Figures 1-2 and the split-screen demo video."""
    bounds = WorkspaceBounds(0.0, 12.0, 0.0, 8.0)
    start = np.array([1.2, 4.0, 0.0], dtype=np.float64)
    goal = np.array([10.8, 4.0], dtype=np.float64)
    obstacles = [
        # Central static obstacle blocking the greedy straight-line path
        Obstacle(4.6, 4.05, 0.0, 0.0, 0.58),
        # Upper and lower static obstacles framing the corridor
        Obstacle(7.2, 5.85, 0.0, 0.0, 0.52),
        Obstacle(7.4, 2.10, 0.0, 0.0, 0.50),
        Obstacle(2.9, 6.20, 0.0, 0.0, 0.42),
        # Two crossing dynamic obstacles (pedestrians/robots)
        Obstacle(6.1, 1.50, -0.08, 0.48, 0.32),
        Obstacle(8.8, 6.50, -0.10, -0.46, 0.32),
    ]
    return Scenario(
        scenario_id=999,
        start=start,
        goal=goal,
        obstacles=obstacles,
        bounds=bounds,
        planner_seed=2026,
        max_steps=750,
    )


def run_episode(
    scenario: Scenario,
    mode: ControllerMode,
    robot: RobotParams = RobotParams(),
    cbf_params: CBFParams | None = None,
    stop_on_collision: bool = False,
) -> EpisodeTrace:
    """Execute one closed-loop episode and return full telemetry."""
    if cbf_params is None:
        cbf_params = CBFParams(use_time_varying=(mode == "tv_cbf"))
    else:
        cbf_params = CBFParams(
            alpha_obs=cbf_params.alpha_obs,
            alpha_wall=cbf_params.alpha_wall,
            w_v=cbf_params.w_v,
            w_omega=cbf_params.w_omega,
            p_slack=cbf_params.p_slack,
            use_time_varying=(mode == "tv_cbf"),
            max_iter=cbf_params.max_iter,
        )

    planner = HallucinatingAIPlanner(goal=scenario.goal, seed=scenario.planner_seed)
    state = scenario.start.copy()
    obstacles = [o.copy() for o in scenario.obstacles]

    states = [state.copy()]
    obs_traj = [[o.copy() for o in obstacles]]
    u_nom_list: list[np.ndarray] = []
    u_cmd_list: list[np.ndarray] = []
    halluc_list: list[bool] = []
    h_min_list: list[float] = []
    clear_list: list[float] = []
    slack_list: list[float] = []
    solve_us_list: list[float] = []

    collided = False
    collision_step = -1
    reached_goal = False
    goal_step = -1
    min_clear = float("inf")
    min_obs_clear = float("inf")
    min_wall_clear = float("inf")
    goal_tol = 0.40

    # For monitoring h_min even on unshielded/APF runs
    monitor_cbf = CBFParams(use_time_varying=True)

    for step in range(scenario.max_steps):
        u_nom, is_halluc = planner.compute_nominal(state, obstacles, robot)

        t0 = time.perf_counter_ns()
        if mode == "unshielded":
            u_cmd = u_nom.copy()
            slack = 0.0
        elif mode == "apf":
            u_cmd = apf_controller(state, u_nom, obstacles, scenario.bounds, robot)
            slack = 0.0
        elif mode in ("static_cbf", "tv_cbf"):
            res = cbf_safety_filter(state, u_nom, obstacles, scenario.bounds, robot, cbf_params)
            u_cmd = res.u_safe
            slack = res.slack
            h_min_val = res.h_min
        else:
            raise ValueError(f"Unknown mode: {mode}")
        t1 = time.perf_counter_ns()
        solve_us_list.append((t1 - t0) * 1e-3)

        if mode not in ("static_cbf", "tv_cbf"):
            # Compute true barrier value for logging
            from .cbf_qp import build_cbf_constraints
            _, _, h_min_val, _, _ = build_cbf_constraints(
                state, obstacles, scenario.bounds, robot, monitor_cbf
            )

        # Advance physics
        state = step_unicycle(state, u_cmd, robot)
        obstacles = step_obstacles(obstacles, scenario.bounds, robot.dt)

        c_all, c_obs, c_wall = min_physical_clearance(
            state, obstacles, scenario.bounds, robot.radius
        )
        if c_all < min_clear:
            min_clear = c_all
        if c_obs < min_obs_clear:
            min_obs_clear = c_obs
        if c_wall < min_wall_clear:
            min_wall_clear = c_wall

        if c_all < 0.0 and not collided:
            collided = True
            collision_step = step

        u_nom_list.append(u_nom)
        u_cmd_list.append(u_cmd)
        halluc_list.append(is_halluc)
        h_min_list.append(h_min_val)
        clear_list.append(c_all)
        slack_list.append(slack)
        states.append(state.copy())
        obs_traj.append([o.copy() for o in obstacles])

        if collided and stop_on_collision:
            break

        dist_goal = math.hypot(float(state[0] - scenario.goal[0]), float(state[1] - scenario.goal[1]))
        if dist_goal <= goal_tol:
            reached_goal = True
            goal_step = step
            break

    u_nom_arr = np.asarray(u_nom_list, dtype=np.float64)
    u_cmd_arr = np.asarray(u_cmd_list, dtype=np.float64)
    devs = np.linalg.norm(u_cmd_arr - u_nom_arr, axis=1) if len(u_nom_arr) > 0 else np.zeros(0)
    intervened = float(np.mean(devs > 1e-3)) if len(devs) > 0 else 0.0
    mean_dev = float(np.mean(devs)) if len(devs) > 0 else 0.0

    return EpisodeTrace(
        mode=mode,
        scenario_id=scenario.scenario_id,
        states=np.asarray(states, dtype=np.float64),
        u_nom_hist=u_nom_arr,
        u_cmd_hist=u_cmd_arr,
        halluc_hist=np.asarray(halluc_list, dtype=bool),
        h_min_hist=np.asarray(h_min_list, dtype=np.float64),
        clearance_hist=np.asarray(clear_list, dtype=np.float64),
        slack_hist=np.asarray(slack_list, dtype=np.float64),
        obs_traj=obs_traj,
        collided=collided,
        collision_step=collision_step,
        reached_goal=reached_goal,
        goal_step=goal_step,
        min_clearance=min_clear,
        min_obs_clearance=min_obs_clear,
        min_wall_clearance=min_wall_clear,
        intervention_rate=intervened,
        mean_control_dev=mean_dev,
        solve_times_us=np.asarray(solve_us_list, dtype=np.float64),
    )
