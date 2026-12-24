"""2D nonholonomic unicycle dynamics and shifted lookahead point kinematics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class RobotParams:
    """Physical and actuator parameters for the differential-drive mobile robot."""

    radius: float = 0.25          # Physical robot radius R_robot [m]
    lookahead: float = 0.20       # Shifted lookahead offset l [m]
    safety_margin: float = 0.14   # Extra geometric buffer [m]
    v_min: float = -0.60          # Min linear velocity [m/s]
    v_max: float = 1.50           # Max linear velocity [m/s]
    omega_max: float = 2.60       # Max angular velocity [rad/s]
    dt: float = 0.02              # Control timestep [s] (50 Hz)

    @property
    def r_eff(self) -> float:
        """Effective radius around the shifted lookahead point p_L.

        Because ||p_L - p|| = l, enforcing ||p_L - o|| >= R_robot + l + margin + r_obs
        guarantees ||p - o|| >= R_robot + margin + r_obs by the triangle inequality.
        """
        return self.radius + self.lookahead + self.safety_margin


@dataclass
class Obstacle:
    """Static or constant-velocity circular obstacle that bounces off workspace walls."""

    x: float
    y: float
    vx: float
    vy: float
    radius: float

    def copy(self) -> "Obstacle":
        return Obstacle(self.x, self.y, self.vx, self.vy, self.radius)

    @property
    def is_moving(self) -> bool:
        return (self.vx * self.vx + self.vy * self.vy) > 1e-12


@dataclass(frozen=True)
class WorkspaceBounds:
    """Axis-aligned rectangular geofence [x_min, x_max] x [y_min, y_max]."""

    x_min: float = 0.0
    x_max: float = 12.0
    y_min: float = 0.0
    y_max: float = 8.0


def wrap_angle(angle: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def lookahead_point(state: np.ndarray, lookahead: float) -> np.ndarray:
    """Compute shifted lookahead point p_L = [px + l*cos(theta), py + l*sin(theta)]."""
    px, py, theta = float(state[0]), float(state[1]), float(state[2])
    return np.array(
        [px + lookahead * math.cos(theta), py + lookahead * math.sin(theta)],
        dtype=np.float64,
    )


def lookahead_jacobian(theta: float, lookahead: float) -> np.ndarray:
    """Compute 2x2 invertible Jacobian J(theta) such that dp_L/dt = J(theta) @ [v, omega]^T."""
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, -lookahead * s], [s, lookahead * c]], dtype=np.float64)


def clip_control(u: np.ndarray, params: RobotParams) -> np.ndarray:
    """Clamp control u = [v, omega] to hard actuator box bounds."""
    return np.array(
        [
            float(np.clip(u[0], params.v_min, params.v_max)),
            float(np.clip(u[1], -params.omega_max, params.omega_max)),
        ],
        dtype=np.float64,
    )


def step_unicycle(state: np.ndarray, u: np.ndarray, params: RobotParams) -> np.ndarray:
    """Advance unicycle state [px, py, theta] by dt using RK4 integration."""
    u_c = clip_control(u, params)
    v, w = float(u_c[0]), float(u_c[1])
    dt = params.dt

    def deriv(s: np.ndarray) -> np.ndarray:
        return np.array([v * math.cos(float(s[2])), v * math.sin(float(s[2])), w], dtype=np.float64)

    k1 = deriv(state)
    k2 = deriv(state + 0.5 * dt * k1)
    k3 = deriv(state + 0.5 * dt * k2)
    k4 = deriv(state + dt * k3)
    nxt = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    nxt[2] = wrap_angle(float(nxt[2]))
    return nxt


def step_obstacles(obstacles: Sequence[Obstacle], bounds: WorkspaceBounds, dt: float) -> list[Obstacle]:
    """Advance moving obstacles by dt, reflecting cleanly off workspace walls."""
    updated: list[Obstacle] = []
    wall_pad = 0.65
    for obs in obstacles:
        if not obs.is_moving:
            updated.append(obs.copy())
            continue
        nx = obs.x + obs.vx * dt
        ny = obs.y + obs.vy * dt
        nvx = obs.vx
        nvy = obs.vy
        if nx - obs.radius < bounds.x_min + wall_pad:
            nx = bounds.x_min + wall_pad + obs.radius
            nvx = abs(nvx)
        elif nx + obs.radius > bounds.x_max - wall_pad:
            nx = bounds.x_max - wall_pad - obs.radius
            nvx = -abs(nvx)
        if ny - obs.radius < bounds.y_min + wall_pad:
            ny = bounds.y_min + wall_pad + obs.radius
            nvy = abs(nvy)
        elif ny + obs.radius > bounds.y_max - wall_pad:
            ny = bounds.y_max - wall_pad - obs.radius
            nvy = -abs(nvy)
        updated.append(Obstacle(nx, ny, nvx, nvy, obs.radius))
    return updated


def min_physical_clearance(
    state: np.ndarray,
    obstacles: Sequence[Obstacle],
    bounds: WorkspaceBounds,
    robot_radius: float,
) -> tuple[float, float, float]:
    """Return (min_overall_clearance, min_obstacle_clearance, min_wall_clearance) in meters.

    A negative clearance indicates physical penetration (collision).
    """
    px, py = float(state[0]), float(state[1])
    obs_clear = float("inf")
    for obs in obstacles:
        dist = math.hypot(px - obs.x, py - obs.y)
        c = dist - (robot_radius + obs.radius)
        if c < obs_clear:
            obs_clear = c

    wall_clear = min(
        px - bounds.x_min - robot_radius,
        bounds.x_max - px - robot_radius,
        py - bounds.y_min - robot_radius,
        bounds.y_max - py - robot_radius,
    )
    return min(obs_clear, wall_clear), obs_clear, wall_clear
