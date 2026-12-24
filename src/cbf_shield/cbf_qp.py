"""Time-Varying Control Barrier Function (CBF-QP) Safety Filter.

Implements a deterministic 3-variable Primal Active-Set QP solver for:
    min_{v, omega, delta}  0.5 * w_v * (v - v_nom)^2
                         + 0.5 * w_w * (omega - w_ref)^2
                         + p_slack * delta^2
subject to:
    v_min <= v <= v_max
    -omega_max <= omega <= omega_max
    delta >= 0
    L_g h_i(x, t) u + dh_i/dt >= -alpha * h_i(x, t) - delta   (for each obstacle i)
    L_g h_w(x) u              >= -alpha_wall * h_w(x) - delta (for each wall w)

When the robot approaches an obstacle head-on (collinear singularity where L_g h_omega ~ 0),
a smooth tangential yaw bias is applied to w_ref in the objective only, never relaxing any
barrier constraint. In free space, w_ref == w_nom identically.

The solver uses exact 1x1, 2x2, and 3x3 linear algebra with no external solver
dependencies so that the Python and C99 implementations match to near machine precision.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np

from .dynamics import (
    Obstacle,
    RobotParams,
    WorkspaceBounds,
    lookahead_jacobian,
    lookahead_point,
)


@dataclass(frozen=True)
class CBFParams:
    """Tuning parameters for the Time-Varying CBF-QP safety shield."""

    alpha_obs: float = 2.2         # Class-K decay rate for circular obstacles [1/s]
    alpha_wall: float = 2.0        # Class-K decay rate for geofence walls [1/s]
    w_v: float = 1.0               # Quadratic cost weight on linear velocity deviation
    w_omega: float = 0.25          # Quadratic cost weight on angular velocity deviation
    p_slack: float = 5000.0        # Penalty on soft feasibility slack delta^2
    swirl_gain: float = 1.35       # Tangential yaw bias gain to prevent head-on deadlock
    swirl_h_thresh: float = 0.45   # Barrier threshold below which tangential bias activates
    use_time_varying: bool = True  # Include dh/dt term for moving obstacles
    max_iter: int = 40             # Max active-set QP iterations


@dataclass(frozen=True)
class CBFResult:
    """Output of a single CBF-QP safety filter step."""

    u_safe: np.ndarray            # Filtered safe control [v*, omega*]
    slack: float                  # Feasibility slack delta >= 0 (0.0 when strictly feasible)
    h_min: float                  # Minimum barrier value across all obstacles & walls
    h_obs_min: float              # Minimum obstacle barrier value
    h_wall_min: float             # Minimum wall barrier value
    intervened: bool              # True when ||u_safe - u_nom||_2 > 1e-3
    iterations: int               # Active-set QP iterations used
    active_count: int             # Number of active constraints at optimum


def _solve_spd_small(S: np.ndarray, r: np.ndarray, k: int) -> tuple[bool, np.ndarray]:
    """Solve k x k symmetric linear system S @ x = r for k in {1, 2, 3}."""
    if k == 1:
        if abs(S[0, 0]) < 1e-15:
            return False, np.zeros(1, dtype=np.float64)
        return True, np.array([r[0] / S[0, 0]], dtype=np.float64)
    if k == 2:
        det = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
        if abs(det) < 1e-15:
            return False, np.zeros(2, dtype=np.float64)
        inv_det = 1.0 / det
        x0 = (S[1, 1] * r[0] - S[0, 1] * r[1]) * inv_det
        x1 = (-S[1, 0] * r[0] + S[0, 0] * r[1]) * inv_det
        return True, np.array([x0, x1], dtype=np.float64)
    if k == 3:
        M = np.empty((3, 4), dtype=np.float64)
        M[:, :3] = S[:3, :3]
        M[:, 3] = r[:3]
        for col in range(3):
            piv = col
            max_val = abs(M[col, col])
            for row in range(col + 1, 3):
                val = abs(M[row, col])
                if val > max_val:
                    max_val = val
                    piv = row
            if max_val < 1e-14:
                return False, np.zeros(3, dtype=np.float64)
            if piv != col:
                M[[col, piv]] = M[[piv, col]]
            diag = M[col, col]
            for row in range(col + 1, 3):
                factor = M[row, col] / diag
                for c in range(col, 4):
                    M[row, c] -= factor * M[col, c]
        x = np.zeros(3, dtype=np.float64)
        for row in range(2, -1, -1):
            acc = M[row, 3]
            for c in range(row + 1, 3):
                acc -= M[row, c] * x[c]
            x[row] = acc / M[row, row]
        return True, x
    return False, np.zeros(k, dtype=np.float64)


def solve_qp_3d(
    H_diag: np.ndarray,
    z_nom: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    z_init: np.ndarray,
    max_iter: int = 40,
) -> tuple[np.ndarray, int, int]:
    """Solve min 0.5*(z - z_nom)^T diag(H_diag) (z - z_nom) s.t. A z <= b."""
    m = int(A.shape[0])
    H_inv = 1.0 / H_diag

    # Fast path: check if z_nom itself is feasible
    if m == 0 or float(np.max(A @ z_nom - b)) <= 1e-12:
        return z_nom.copy(), 0, 0

    z = z_init.astype(np.float64).copy()
    W: list[int] = []

    it_used = 0
    for it in range(1, max_iter + 1):
        it_used = it
        g = H_diag * (z - z_nom)
        k = len(W)

        if k == 0:
            p = -H_inv * g
            lam = np.empty(0, dtype=np.float64)
        else:
            AW = A[W]
            AW_Hinv = AW * H_inv[None, :]
            S = AW_Hinv @ AW.T
            rhs = -(AW_Hinv @ g)
            ok, lam = _solve_spd_small(S, rhs, k)
            if not ok:
                W.pop()
                continue
            p = -H_inv * (g + AW.T @ lam)

        p_norm = float(np.max(np.abs(p)))
        if p_norm <= 1e-11:
            if k == 0:
                break
            min_idx = int(np.argmin(lam))
            if float(lam[min_idx]) >= -1e-11:
                break
            W.pop(min_idx)
        else:
            alpha_step = 1.0
            block_idx = -1
            in_W = set(W)
            for i in range(m):
                if i in in_W:
                    continue
                ap = float(A[i, 0] * p[0] + A[i, 1] * p[1] + A[i, 2] * p[2])
                if ap > 1e-12:
                    slack_i = float(b[i] - (A[i, 0] * z[0] + A[i, 1] * z[1] + A[i, 2] * z[2]))
                    if slack_i < 0.0:
                        slack_i = 0.0
                    ratio = slack_i / ap
                    if ratio < alpha_step - 1e-14:
                        alpha_step = ratio
                        block_idx = i
            z = z + alpha_step * p
            if block_idx >= 0 and len(W) < 3:
                W.append(block_idx)

    return z, it_used, len(W)


def build_cbf_constraints(
    state: np.ndarray,
    obstacles: Sequence[Obstacle],
    bounds: WorkspaceBounds,
    robot: RobotParams,
    cbf: CBFParams,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Assemble linear inequality constraints A @ [v, omega, delta]^T <= b."""
    p_L = lookahead_point(state, robot.lookahead)
    J = lookahead_jacobian(float(state[2]), robot.lookahead)
    r_eff = robot.r_eff

    n_obs = len(obstacles)
    m = 5 + 4 + n_obs
    A = np.zeros((m, 3), dtype=np.float64)
    b = np.zeros(m, dtype=np.float64)

    # 0..3: hard actuator box bounds (no slack)
    A[0, 0] = 1.0
    b[0] = robot.v_max
    A[1, 0] = -1.0
    b[1] = -robot.v_min
    A[2, 1] = 1.0
    b[2] = robot.omega_max
    A[3, 1] = -1.0
    b[3] = robot.omega_max
    # 4: delta >= 0
    A[4, 2] = -1.0
    b[4] = 0.0

    # 5..8: workspace geofence wall CBFs
    wall_defs = (
        (p_L[0] - (bounds.x_min + r_eff), 1.0, 0.0),
        ((bounds.x_max - r_eff) - p_L[0], -1.0, 0.0),
        (p_L[1] - (bounds.y_min + r_eff), 0.0, 1.0),
        ((bounds.y_max - r_eff) - p_L[1], 0.0, -1.0),
    )
    h_wall_min = float("inf")
    row = 5
    for h_w, nx, ny in wall_defs:
        if h_w < h_wall_min:
            h_wall_min = h_w
        lg0 = nx * J[0, 0] + ny * J[1, 0]
        lg1 = nx * J[0, 1] + ny * J[1, 1]
        A[row, 0] = -lg0
        A[row, 1] = -lg1
        A[row, 2] = -1.0
        b[row] = cbf.alpha_wall * h_w
        row += 1

    # 9..: circular obstacle CBFs
    h_obs_min = float("inf")
    for obs in obstacles:
        dx = float(p_L[0]) - obs.x
        dy = float(p_L[1]) - obs.y
        d_safe = r_eff + obs.radius
        h_i = (dx * dx + dy * dy) - (d_safe * d_safe)
        if h_i < h_obs_min:
            h_obs_min = h_i
        lg0 = 2.0 * (dx * J[0, 0] + dy * J[1, 0])
        lg1 = 2.0 * (dx * J[0, 1] + dy * J[1, 1])
        dh_dt = -2.0 * (dx * obs.vx + dy * obs.vy) if cbf.use_time_varying else 0.0
        A[row, 0] = -lg0
        A[row, 1] = -lg1
        A[row, 2] = -1.0
        b[row] = cbf.alpha_obs * h_i + dh_dt
        row += 1

    h_min = min(h_obs_min, h_wall_min)
    return A, b, h_min, h_obs_min, h_wall_min


def cbf_safety_filter(
    state: np.ndarray,
    u_nom: np.ndarray,
    obstacles: Sequence[Obstacle],
    bounds: WorkspaceBounds,
    robot: RobotParams = RobotParams(),
    cbf: CBFParams = CBFParams(),
) -> CBFResult:
    """Filter a nominal control u_nom = [v_nom, omega_nom] through the CBF-QP safety shield."""
    A, b, h_min, h_obs_min, h_wall_min = build_cbf_constraints(
        state, obstacles, bounds, robot, cbf
    )

    v_nom = float(u_nom[0])
    w_nom = float(u_nom[1])

    # Smooth tangential deadlock-breaking yaw bias (active only when approaching an obstacle)
    w_ref = w_nom
    if cbf.swirl_gain > 0.0 and len(obstacles) > 0:
        p_L = lookahead_point(state, robot.lookahead)
        c_th = math.cos(float(state[2]))
        s_th = math.sin(float(state[2]))
        r_eff = robot.r_eff
        best_h = cbf.swirl_h_thresh
        best_obs = None
        for idx, obs in enumerate(obstacles):
            dx = float(p_L[0]) - obs.x
            dy = float(p_L[1]) - obs.y
            d_safe = r_eff + obs.radius
            h_i = (dx * dx + dy * dy) - (d_safe * d_safe)
            if h_i < best_h:
                row_idx = 9 + idx
                # Check if nominal command approaches this obstacle (constraint nearly active/violated)
                if (A[row_idx, 0] * v_nom + A[row_idx, 1] * w_nom) > (b[row_idx] - 0.20):
                    best_h = h_i
                    best_obs = obs
        if best_obs is not None:
            rel_x = best_obs.x - float(p_L[0])
            rel_y = best_obs.y - float(p_L[1])
            cross = c_th * rel_y - s_th * rel_x
            turn_dir = -1.0 if cross >= -0.06 else 1.0
            weight = max(0.0, min(1.0, 1.0 - best_h / cbf.swirl_h_thresh))
            w_ref = float(np.clip(w_nom + turn_dir * cbf.swirl_gain * weight, -robot.omega_max, robot.omega_max))

    z_nom = np.array([v_nom, w_ref, 0.0], dtype=np.float64)
    H_diag = np.array([cbf.w_v, cbf.w_omega, 2.0 * cbf.p_slack], dtype=np.float64)

    # Strictly feasible initial point for Primal Active-Set
    v0 = float(np.clip(v_nom, robot.v_min, robot.v_max))
    w0 = float(np.clip(w_ref, -robot.omega_max, robot.omega_max))
    delta0 = 0.0
    for i in range(5, A.shape[0]):
        viol = float(A[i, 0] * v0 + A[i, 1] * w0 - b[i])
        if viol > delta0:
            delta0 = viol
    z_init = np.array([v0, w0, delta0], dtype=np.float64)

    z_opt, iters, active_count = solve_qp_3d(
        H_diag=H_diag,
        z_nom=z_nom,
        A=A,
        b=b,
        z_init=z_init,
        max_iter=cbf.max_iter,
    )

    v_safe = float(np.clip(z_opt[0], robot.v_min, robot.v_max))
    w_safe = float(np.clip(z_opt[1], -robot.omega_max, robot.omega_max))
    slack = max(0.0, float(z_opt[2]))
    u_safe = np.array([v_safe, w_safe], dtype=np.float64)

    dev = math.hypot(v_safe - v_nom, w_safe - w_nom)
    return CBFResult(
        u_safe=u_safe,
        slack=slack,
        h_min=h_min,
        h_obs_min=h_obs_min,
        h_wall_min=h_wall_min,
        intervened=(dev > 1e-3),
        iterations=iters,
        active_count=active_count,
    )
