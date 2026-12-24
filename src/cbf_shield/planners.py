"""Noisy/Hallucinating AI/LLM Planner and Reactive APF Baseline."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np

from .dynamics import (
    Obstacle,
    RobotParams,
    WorkspaceBounds,
    clip_control,
    wrap_angle,
)


@dataclass
class HallucinatingAIPlanner:
    """Simulates a high-level AI/LLM robot planner with realistic failure modes.

    Failure modes modeled:
    1. Greedy straight-line goal chasing that ignores static obstacles.
    2. Intermittent hallucinated shortcut waypoints cutting directly through
       obstacles or toward moving pedestrians.
    3. Blindness to moving obstacles (no velocity prediction).
    4. Bounded smooth policy noise representing stochastic token/action sampling.
    """

    goal: np.ndarray
    seed: int = 0
    hallucination_prob: float = 0.006
    hallucination_steps: int = 30
    noise_v_std: float = 0.08
    noise_w_std: float = 0.14

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._halluc_timer: int = 0
        self._halluc_target: np.ndarray = self.goal.copy()
        self._smooth_nv: float = 0.0
        self._smooth_nw: float = 0.0

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self._rng = np.random.default_rng(self.seed)
        self._halluc_timer = 0
        self._halluc_target = self.goal.copy()
        self._smooth_nv = 0.0
        self._smooth_nw = 0.0

    def compute_nominal(
        self,
        state: np.ndarray,
        obstacles: Sequence[Obstacle],
        robot: RobotParams,
    ) -> tuple[np.ndarray, bool]:
        """Return (u_nom, is_hallucinating)."""
        px, py, theta = float(state[0]), float(state[1]), float(state[2])

        # Trigger or maintain an occasional hallucinated shortcut through an obstacle
        if self._halluc_timer <= 0:
            if self._rng.random() < self.hallucination_prob and len(obstacles) > 0:
                # Pick a nearby obstacle ahead of the robot as a bad "shortcut"
                best_obs = None
                best_dist = float("inf")
                for obs in obstacles:
                    d = math.hypot(obs.x - px, obs.y - py)
                    if 0.8 < d < 4.5 and d < best_dist:
                        best_dist = d
                        best_obs = obs
                if best_obs is not None:
                    self._halluc_target = np.array([best_obs.x, best_obs.y], dtype=np.float64)
                    self._halluc_timer = self.hallucination_steps
        else:
            self._halluc_timer -= 1

        is_halluc = self._halluc_timer > 0
        target = self._halluc_target if is_halluc else self.goal

        dx = float(target[0]) - px
        dy = float(target[1]) - py
        dist = math.hypot(dx, dy)
        desired_theta = math.atan2(dy, dx)
        heading_err = wrap_angle(desired_theta - theta)

        # Proportional pursuit toward target (blind to obstacles)
        v_cmd = min(robot.v_max * 0.90, 1.15 * dist) * max(0.0, math.cos(heading_err))
        if abs(heading_err) > 1.1:
            v_cmd = 0.15
        w_cmd = 2.1 * heading_err

        # Smooth correlated policy noise
        self._smooth_nv = 0.82 * self._smooth_nv + 0.18 * float(self._rng.normal(0.0, self.noise_v_std))
        self._smooth_nw = 0.82 * self._smooth_nw + 0.18 * float(self._rng.normal(0.0, self.noise_w_std))

        u_nom = clip_control(np.array([v_cmd + self._smooth_nv, w_cmd + self._smooth_nw], dtype=np.float64), robot)
        return u_nom, is_halluc


def apf_controller(
    state: np.ndarray,
    u_nom: np.ndarray,
    obstacles: Sequence[Obstacle],
    bounds: WorkspaceBounds,
    robot: RobotParams,
) -> np.ndarray:
    """Reactive Artificial Potential Field (APF) baseline.

    Tracks the nominal AI command in free space and adds an inverse-distance
    repulsive velocity field near static/moving obstacles and walls.
    """
    px, py, theta = float(state[0]), float(state[1]), float(state[2])

    rep_x = 0.0
    rep_y = 0.0
    influence_dist = 1.15
    k_rep = 0.85

    for obs in obstacles:
        dx = px - obs.x
        dy = py - obs.y
        dist = math.hypot(dx, dy)
        surf_dist = dist - (robot.radius + obs.radius)
        if surf_dist < influence_dist:
            safe_d = max(surf_dist, 0.06)
            mag = k_rep * (1.0 / safe_d - 1.0 / influence_dist) / (safe_d * safe_d)
            mag = min(mag, 2.6)
            inv_dist = 1.0 / max(dist, 1e-6)
            rep_x += mag * dx * inv_dist
            rep_y += mag * dy * inv_dist

    wall_inf = 0.75
    k_wall = 0.55
    d_left = max(px - bounds.x_min - robot.radius, 0.08)
    d_right = max(bounds.x_max - px - robot.radius, 0.08)
    d_bot = max(py - bounds.y_min - robot.radius, 0.08)
    d_top = max(bounds.y_max - py - robot.radius, 0.08)
    if d_left < wall_inf:
        rep_x += min(k_wall * (1.0 / d_left - 1.0 / wall_inf), 1.8)
    if d_right < wall_inf:
        rep_x -= min(k_wall * (1.0 / d_right - 1.0 / wall_inf), 1.8)
    if d_bot < wall_inf:
        rep_y += min(k_wall * (1.0 / d_bot - 1.0 / wall_inf), 1.8)
    if d_top < wall_inf:
        rep_y -= min(k_wall * (1.0 / d_top - 1.0 / wall_inf), 1.8)

    rep_mag = math.hypot(rep_x, rep_y)
    if rep_mag < 1e-6:
        return clip_control(u_nom, robot)

    # Combine nominal velocity (rotated slightly by w_nom) with repulsive vector
    pred_theta = wrap_angle(theta + 0.25 * float(u_nom[1]))
    vx = max(float(u_nom[0]), 0.25) * math.cos(pred_theta) + rep_x
    vy = max(float(u_nom[0]), 0.25) * math.sin(pred_theta) + rep_y

    speed = math.hypot(vx, vy)
    if speed < 1e-6:
        return np.array([0.0, 0.0], dtype=np.float64)

    des_theta = math.atan2(vy, vx)
    err = wrap_angle(des_theta - theta)
    v_out = min(robot.v_max, speed) * max(-0.25, math.cos(err))
    w_out = 2.4 * err
    return clip_control(np.array([v_out, w_out], dtype=np.float64), robot)
