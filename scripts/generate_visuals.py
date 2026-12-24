#!/usr/bin/env python3
"""Generate 300 DPI publication figures and a 720p split-screen demo video."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cbf_shield.dynamics import RobotParams, lookahead_point
from cbf_shield.scenarios import build_showcase_scenario, run_episode

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.alpha": 0.55,
    }
)


def make_fig1(out_dir: Path, robot: RobotParams, sc, tr_un, tr_tv) -> None:
    fig, (ax_map, ax_h) = plt.subplots(
        2, 1, figsize=(11.0, 8.2), gridspec_kw={"height_ratios": [1.55, 1.0]}, dpi=300
    )
    fig.patch.set_facecolor("white")

    b = sc.bounds
    ax_map.set_facecolor("#F8FAFC")
    ax_map.add_patch(
        Rectangle(
            (b.x_min, b.y_min),
            b.x_max - b.x_min,
            b.y_max - b.y_min,
            fill=False,
            edgecolor="#0F172A",
            linewidth=2.0,
        )
    )

    # Draw static & moving obstacles
    for idx, obs0 in enumerate(sc.obstacles):
        if not obs0.is_moving:
            ax_map.add_patch(
                Circle((obs0.x, obs0.y), obs0.radius, facecolor="#475569", edgecolor="#0F172A", lw=1.2, zorder=3)
            )
            ax_map.add_patch(
                Circle(
                    (obs0.x, obs0.y),
                    obs0.radius + robot.radius,
                    fill=False,
                    edgecolor="#94A3B8",
                    ls="--",
                    lw=0.9,
                    zorder=2,
                )
            )
        else:
            # Draw moving obstacle path over tv_cbf episode
            ox = [frame[idx].x for frame in tr_tv.obs_traj]
            oy = [frame[idx].y for frame in tr_tv.obs_traj]
            ax_map.plot(ox, oy, color="#F59E0B", ls=":", lw=1.6, alpha=0.85, zorder=2)
            # Show start and midpoint positions
            mid = len(ox) // 2
            ax_map.add_patch(
                Circle((ox[0], oy[0]), obs0.radius, facecolor="#FDE68A", edgecolor="#D97706", lw=1.1, alpha=0.65, zorder=3)
            )
            ax_map.add_patch(
                Circle((ox[mid], oy[mid]), obs0.radius, facecolor="#F59E0B", edgecolor="#92400E", lw=1.3, zorder=4)
            )
            ax_map.annotate(
                "",
                xy=(ox[0] + obs0.vx * 1.1, oy[0] + obs0.vy * 1.1),
                xytext=(ox[0], oy[0]),
                arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.6),
                zorder=5,
            )

    # Unshielded trajectory up to collision
    c_end = tr_un.collision_step + 1 if tr_un.collided else len(tr_un.states)
    ax_map.plot(
        tr_un.states[: c_end + 1, 0],
        tr_un.states[: c_end + 1, 1],
        color="#DC2626",
        ls="--",
        lw=2.3,
        label="Unshielded AI Planner (Collides)",
        zorder=5,
    )
    if tr_un.collided:
        cx, cy = tr_un.states[c_end, 0], tr_un.states[c_end, 1]
        ax_map.scatter([cx], [cy], color="#DC2626", marker="X", s=160, edgecolor="white", lw=0.9, zorder=8)
        ax_map.annotate(
            f"Collision (t={tr_un.collision_step * robot.dt:.2f}s)",
            xy=(cx, cy),
            xytext=(cx - 1.35, cy - 1.25),
            fontsize=9.5,
            fontweight="bold",
            color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FEE2E2", ec="#DC2626", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
            zorder=9,
        )

    # Full Time-Varying CBF-QP trajectory
    ax_map.plot(
        tr_tv.states[:, 0],
        tr_tv.states[:, 1],
        color="#059669",
        lw=2.8,
        label="Time-Varying CBF-QP Shield (0 Collisions, Goal Reached)",
        zorder=6,
    )
    # Periodic robot footprints along safe path
    for st in tr_tv.states[::85]:
        ax_map.add_patch(
            Circle((st[0], st[1]), robot.radius, facecolor="#A7F3D0", edgecolor="#047857", lw=0.8, alpha=0.45, zorder=4)
        )

    ax_map.scatter([sc.start[0]], [sc.start[1]], color="#2563EB", s=120, zorder=8, label="Start")
    ax_map.scatter([sc.goal[0]], [sc.goal[1]], color="#16A34A", marker="*", s=240, edgecolor="#052E16", lw=0.8, zorder=8, label="Goal")

    # Legend proxies for obstacles
    ax_map.scatter([], [], color="#475569", s=90, label="Static Obstacle")
    ax_map.scatter([], [], color="#F59E0B", s=90, label="Moving Obstacle (with trail)")

    ax_map.set_xlim(-0.3, 12.3)
    ax_map.set_ylim(-0.3, 8.3)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel("X Position [m]", fontsize=10.5)
    ax_map.set_ylabel("Y Position [m]", fontsize=10.5)
    ax_map.set_title(
        "Showcase Episode: Hallucinating AI Planner vs. Time-Varying CBF-QP Safety Shield",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax_map.grid(True)
    ax_map.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True, fontsize=9.0)

    # Bottom panel: Barrier h_min(t)
    t_tv = np.arange(len(tr_tv.h_min_hist)) * robot.dt
    t_un = np.arange(len(tr_un.h_min_hist)) * robot.dt
    ax_h.axhline(0.0, color="#0F172A", lw=1.4, ls="-", zorder=2)
    ax_h.axhspan(-1.5, 0.0, color="#FEE2E2", alpha=0.55, zorder=1)
    ax_h.plot(t_un, tr_un.h_min_hist, color="#DC2626", ls="--", lw=1.9, label="Unshielded AI $h_{min}(t)$ (Violates Safety)")
    ax_h.plot(t_tv, tr_tv.h_min_hist, color="#059669", lw=2.3, label=r"Time-Varying CBF-QP $h_{\min}(t) \geq 0$ (Forward Invariant)")
    ax_h.set_ylim(-1.1, max(2.2, float(np.max(tr_tv.h_min_hist)) * 0.65))
    ax_h.set_xlim(0.0, max(t_tv[-1], 6.0))
    ax_h.set_xlabel("Time [s]", fontsize=10.5)
    ax_h.set_ylabel("Min Barrier $h_{min}(x, t)$ [$m^2$]", fontsize=10.5)
    ax_h.set_title(r"Control Barrier Function Forward Invariance ($h_{\min}(x, t) \geq 0$ Guarantees Zero Collisions)", fontsize=11.0, fontweight="bold")
    ax_h.text(0.25, -0.75, "UNSAFE SET ($h < 0$)", color="#991B1B", fontsize=9.0, fontweight="bold")
    ax_h.text(0.25, 0.18, r"SAFE SET ($h \geq 0$)", color="#065F46", fontsize=9.0, fontweight="bold")
    ax_h.grid(True)
    ax_h.legend(loc="upper right", frameon=True, fontsize=9.0)

    fig.tight_layout(h_pad=2.6)
    fig.savefig(out_dir / "fig1_cbf_trajectories_and_barriers.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(out_dir: Path, robot: RobotParams, tr_tv) -> None:
    t = np.arange(len(tr_tv.u_nom_hist)) * robot.dt
    v_nom, w_nom = tr_tv.u_nom_hist[:, 0], tr_tv.u_nom_hist[:, 1]
    v_safe, w_safe = tr_tv.u_cmd_hist[:, 0], tr_tv.u_cmd_hist[:, 1]
    dev = np.linalg.norm(tr_tv.u_cmd_hist - tr_tv.u_nom_hist, axis=1)

    fig, axes = plt.subplots(3, 1, figsize=(10.8, 8.2), sharex=True, dpi=300)
    fig.patch.set_facecolor("white")

    # Helper to shade hallucination windows
    def shade_halluc(ax):
        in_seg = False
        start_t = 0.0
        labeled = False
        for i, flag in enumerate(tr_tv.halluc_hist):
            if flag and not in_seg:
                start_t = t[i]
                in_seg = True
            elif not flag and in_seg:
                ax.axvspan(start_t, t[i], color="#FEF3C7", alpha=0.75, label="AI Hallucination Window" if not labeled else None)
                labeled = True
                in_seg = False
        if in_seg:
            ax.axvspan(start_t, t[-1], color="#FEF3C7", alpha=0.75, label="AI Hallucination Window" if not labeled else None)

    # Panel 1: Linear velocity
    shade_halluc(axes[0])
    axes[0].axhline(robot.v_max, color="#64748B", ls=":", lw=1.1, label="Actuator Bounds")
    axes[0].axhline(robot.v_min, color="#64748B", ls=":", lw=1.1)
    axes[0].plot(t, v_nom, color="#DC2626", ls="--", lw=1.6, alpha=0.85, label="Nominal AI $v_{nom}$")
    axes[0].plot(t, v_safe, color="#059669", lw=2.2, label="CBF-QP Safe $v^*$")
    axes[0].set_ylabel("Linear Vel $v$ [m/s]", fontsize=10.5)
    axes[0].set_ylim(robot.v_min - 0.18, robot.v_max + 0.22)
    axes[0].set_title("Minimal-Intervention CBF-QP Control Filtering & Actuator Saturation Bounds", fontsize=12.5, fontweight="bold", pad=10)
    axes[0].grid(True)
    axes[0].legend(loc="lower right", ncol=4, fontsize=8.5, frameon=True)

    # Panel 2: Angular velocity
    shade_halluc(axes[1])
    axes[1].axhline(robot.omega_max, color="#64748B", ls=":", lw=1.1)
    axes[1].axhline(-robot.omega_max, color="#64748B", ls=":", lw=1.1)
    axes[1].plot(t, w_nom, color="#DC2626", ls="--", lw=1.6, alpha=0.85, label=r"Nominal AI $\omega_{nom}$")
    axes[1].plot(t, w_safe, color="#059669", lw=2.2, label=r"CBF-QP Safe $\omega^*$")
    axes[1].set_ylabel(r"Angular Vel $\omega$ [rad/s]", fontsize=10.5)
    axes[1].set_ylim(-robot.omega_max - 0.35, robot.omega_max + 0.35)
    axes[1].grid(True)
    axes[1].legend(loc="upper right", ncol=2, fontsize=8.8, frameon=True)

    # Panel 3: Control deviation
    shade_halluc(axes[2])
    axes[2].fill_between(t, 0.0, dev, color="#2563EB", alpha=0.22)
    axes[2].plot(t, dev, color="#1D4ED8", lw=1.9, label=r"$\|u^*(t) - u_{nom}(t)\|_2$")
    axes[2].set_ylabel(r"Intervention $\|\Delta u\|_2$", fontsize=10.5)
    axes[2].set_xlabel("Time [s]", fontsize=10.5)
    axes[2].set_xlim(0.0, t[-1])
    axes[2].set_ylim(0.0, float(np.max(dev)) * 1.15)
    axes[2].grid(True)
    axes[2].legend(loc="upper right", fontsize=9.0, frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_minimal_intervention_and_controls.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(out_dir: Path, summary: dict, c99_stats: dict) -> None:
    ctrls = summary["controllers"]
    labels = ["Unshielded\nAI Planner", "APF Reactive\nBaseline", "Static-Only\nCBF-QP", "Full TV\nCBF-QP Shield"]
    keys = ["unshielded", "apf", "static_cbf", "tv_cbf"]
    colors = ["#DC2626", "#D97706", "#2563EB", "#059669"]

    coll_pct = [ctrls[k]["collision_rate_pct"] for k in keys]
    goal_pct = [ctrls[k]["safe_goal_success_pct"] for k in keys]
    min_clr = [ctrls[k]["min_clearance_m"] for k in keys]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) Collision rate
    ax = axes[0, 0]
    bars = ax.bar(labels, coll_pct, color=colors, edgecolor="#0F172A", linewidth=0.9, width=0.58)
    for bar, v in zip(bars, coll_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Collision Rate [%] (Lower is Better)", fontsize=10)
    ax.set_title("(a) Collision Rate Across 100 Scenarios", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y")

    # (b) Safe goal success
    ax = axes[0, 1]
    bars = ax.bar(labels, goal_pct, color=colors, edgecolor="#0F172A", linewidth=0.9, width=0.58)
    for bar, v in zip(bars, goal_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.set_ylabel("Safe Goal Success [%] (Higher is Better)", fontsize=10)
    ax.set_title("(b) Collision-Free Goal Completion", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y")

    # (c) Worst-case physical clearance
    ax = axes[1, 0]
    ax.axhline(0.0, color="#0F172A", lw=1.4)
    bars = ax.bar(labels, min_clr, color=colors, edgecolor="#0F172A", linewidth=0.9, width=0.58)
    for bar, v in zip(bars, min_clr):
        offset = 0.03 if v >= 0 else -0.06
        va = "bottom" if v >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width() / 2, v + offset, f"{v:+.3f} m", ha="center", va=va, fontsize=9.8, fontweight="bold")
    ax.set_ylim(-1.05, 0.25)
    ax.set_ylabel("Min Physical Clearance [m]", fontsize=10)
    ax.set_title("(c) Worst-Case Surface Clearance (>0 = Safe)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y")

    # (d) Real-time solve latency (log scale)
    ax = axes[1, 1]
    lat_labels = ["Python TV-CBF\nMean", "Python TV-CBF\np99", "C99 TV-CBF\nMean", "C99 TV-CBF\np99"]
    lat_vals = [
        ctrls["tv_cbf"]["mean_solve_us"],
        ctrls["tv_cbf"]["p99_solve_us"],
        c99_stats["mean_us"],
        c99_stats["p99_us"],
    ]
    lat_colors = ["#60A5FA", "#2563EB", "#34D399", "#059669"]
    bars = ax.bar(lat_labels, lat_vals, color=lat_colors, edgecolor="#0F172A", linewidth=0.9, width=0.55)
    ax.set_yscale("log")
    ax.axhline(20000.0, color="#DC2626", ls="--", lw=1.4, label="50 Hz Budget (20,000 us)")
    for bar, v in zip(bars, lat_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.28, f"{v:.2f} us", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0.05, 60000.0)
    ax.set_ylabel("Solve Time [us] (Log Scale)", fontsize=10)
    ax.set_title("(d) Per-Step CBF-QP Filter Latency", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", which="both")
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)

    fig.suptitle(
        "100-Scenario Stress Benchmark (Seed=42, Static + Crossing Dynamic Obstacles)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig3_benchmark_100_scenarios.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_demo_video(out_dir: Path, robot: RobotParams, sc, tr_un, tr_tv) -> None:
    """Render 1280x720 split-screen H.264 demo video piped directly to ffmpeg."""
    mp4_path = out_dir / "cbf_safety_shield_demo.mp4"
    width, height, fps = 1280, 720, 25
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor("#0F172A")

    ax_l = fig.add_axes([0.04, 0.12, 0.44, 0.72])
    ax_r = fig.add_axes([0.52, 0.12, 0.44, 0.72])

    b = sc.bounds
    n_steps = len(tr_tv.u_nom_hist)
    stride = 2  # 50 Hz / 2 = 25 fps => real-time 1x playback (~12.6s + 1.6s end hold = 14.2s)
    frame_indices = list(range(0, n_steps, stride))
    if frame_indices[-1] != n_steps - 1:
        frame_indices.append(n_steps - 1)
    # Add 40 hold frames (1.6 s) at the end
    frame_indices.extend([n_steps - 1] * 40)

    cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-profile:v", "main",
        "-level:v", "3.1",
        "-pix_fmt", "yuv420p",
        "-crf", "22",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    title_txt = fig.text(
        0.5, 0.945,
        "Time-Varying Control Barrier Function (CBF-QP) Safety Shield for AI Robot Planners",
        color="white", ha="center", va="center", fontsize=15.5, fontweight="bold",
    )
    footer_txt = fig.text(
        0.5, 0.04,
        "",
        color="#CBD5E1", ha="center", va="center", fontsize=11.0,
    )

    def draw_panel(ax, st, u_nom, u_cmd, obs_list, trail_xy, is_shielded: bool, collided: bool, reached: bool, h_val: float, clr_val: float, is_halluc: bool):
        ax.clear()
        ax.set_facecolor("#F8FAFC")
        ax.set_xlim(-0.25, 12.25)
        ax.set_ylim(-0.25, 8.25)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([0, 3, 6, 9, 12])
        ax.set_yticks([0, 2, 4, 6, 8])
        ax.tick_params(colors="#CBD5E1", labelsize=9.5)
        ax.grid(True, color="#CBD5E1", ls="--", alpha=0.55)

        ax.add_patch(
            Rectangle((b.x_min, b.y_min), b.x_max - b.x_min, b.y_max - b.y_min, fill=False, edgecolor="#0F172A", lw=2.0)
        )

        # Obstacles
        for o in obs_list:
            if o.is_moving:
                ax.add_patch(Circle((o.x, o.y), o.radius, facecolor="#F59E0B", edgecolor="#92400E", lw=1.4, zorder=4))
                ax.arrow(o.x, o.y, o.vx * 0.95, o.vy * 0.95, head_width=0.18, head_length=0.20, fc="#B45309", ec="#B45309", lw=1.4, zorder=5)
                if is_shielded:
                    ax.add_patch(Circle((o.x, o.y), o.radius + robot.radius + robot.safety_margin, fill=False, edgecolor="#F59E0B", ls="--", lw=0.9, alpha=0.75, zorder=3))
            else:
                ax.add_patch(Circle((o.x, o.y), o.radius, facecolor="#475569", edgecolor="#0F172A", lw=1.4, zorder=4))
                if is_shielded:
                    ax.add_patch(Circle((o.x, o.y), o.radius + robot.radius + robot.safety_margin, fill=False, edgecolor="#94A3B8", ls="--", lw=0.9, zorder=3))

        # Start & Goal
        ax.scatter([sc.start[0]], [sc.start[1]], color="#2563EB", s=70, zorder=5)
        ax.scatter([sc.goal[0]], [sc.goal[1]], color="#16A34A", marker="*", s=220, edgecolor="#052E16", lw=0.8, zorder=6)

        # Trail
        trail_col = "#059669" if is_shielded else "#DC2626"
        ax.plot(trail_xy[:, 0], trail_xy[:, 1], color=trail_col, lw=2.4, alpha=0.88, zorder=5)

        # Robot body
        px, py, th = float(st[0]), float(st[1]), float(st[2])
        body_fc = "#10B981" if is_shielded else ("#EF4444" if collided else "#3B82F6")
        ax.add_patch(Circle((px, py), robot.radius, facecolor=body_fc, edgecolor="#0F172A", lw=1.6, zorder=7))

        # Velocity arrows: red nominal AI command vs green safe filtered command
        v_scale = 0.85
        ax.arrow(
            px, py,
            float(u_nom[0]) * math.cos(th) * v_scale,
            float(u_nom[0]) * math.sin(th) * v_scale,
            head_width=0.16, head_length=0.18, fc="#DC2626", ec="#DC2626", lw=1.8, alpha=0.85, zorder=8,
        )
        if is_shielded:
            p_L = lookahead_point(st, robot.lookahead)
            ax.scatter([p_L[0]], [p_L[1]], color="#0F172A", s=22, zorder=9)
            ax.arrow(
                px, py,
                float(u_cmd[0]) * math.cos(th) * v_scale,
                float(u_cmd[0]) * math.sin(th) * v_scale,
                head_width=0.16, head_length=0.18, fc="#059669", ec="#059669", lw=2.1, zorder=9,
            )

        # Title & status badge
        if not is_shielded:
            ax.set_title("Unshielded AI / LLM Planner", color="#FCA5A5", fontsize=13.5, fontweight="bold", pad=8)
            if collided:
                ax.add_patch(Circle((px, py), robot.radius + 0.25, fill=False, edgecolor="#DC2626", lw=3.0, zorder=10))
                ax.text(
                    6.0, 4.0, "COLLISION DETECTED", color="white", fontsize=16, fontweight="bold",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.45", fc="#DC2626", ec="white", lw=1.8, alpha=0.95),
                    zorder=12,
                )
            badge = f"Clearance: {clr_val:+.2f} m  |  h_min: {h_val:+.2f}"
            badge_bg = "#FEE2E2" if collided else "#E2E8F0"
            badge_fg = "#991B1B" if collided else "#0F172A"
        else:
            ax.set_title("Time-Varying CBF-QP Safety Shield", color="#6EE7B7", fontsize=13.5, fontweight="bold", pad=8)
            if reached:
                ax.text(
                    6.0, 6.85, "GOAL REACHED — 0 COLLISIONS", color="white", fontsize=13.5, fontweight="bold",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.38", fc="#059669", ec="white", lw=1.6, alpha=0.95),
                    zorder=12,
                )
            elif is_halluc:
                ax.text(
                    6.0, 7.25, "AI HALLUCINATION BLOCKED BY CBF-QP", color="#92400E", fontsize=10.5, fontweight="bold",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.30", fc="#FEF3C7", ec="#D97706", lw=1.3),
                    zorder=12,
                )
            badge = f"Clearance: {clr_val:+.2f} m  |  h_min: {h_val:+.2f} (>= 0)"
            badge_bg = "#D1FAE5"
            badge_fg = "#065F46"

        ax.text(
            0.02, 0.03, badge, transform=ax.transAxes,
            fontsize=10.0, fontweight="bold", color=badge_fg,
            bbox=dict(boxstyle="round,pad=0.28", fc=badge_bg, ec=badge_fg, lw=0.9, alpha=0.92),
            zorder=11,
        )

    c_step = tr_un.collision_step if tr_un.collided else len(tr_un.u_nom_hist) - 1

    for idx in frame_indices:
        t_sec = idx * robot.dt
        # Left panel freezes at collision
        l_idx = min(idx, c_step)
        l_collided = tr_un.collided and (idx >= c_step)
        draw_panel(
            ax_l,
            tr_un.states[l_idx + 1],
            tr_un.u_nom_hist[l_idx],
            tr_un.u_cmd_hist[l_idx],
            tr_un.obs_traj[l_idx + 1],
            tr_un.states[: l_idx + 2, :2],
            is_shielded=False,
            collided=l_collided,
            reached=False,
            h_val=float(tr_un.h_min_hist[l_idx]),
            clr_val=float(tr_un.clearance_hist[l_idx]),
            is_halluc=bool(tr_un.halluc_hist[l_idx]),
        )

        r_reached = tr_tv.reached_goal and (idx >= tr_tv.goal_step)
        draw_panel(
            ax_r,
            tr_tv.states[idx + 1],
            tr_tv.u_nom_hist[idx],
            tr_tv.u_cmd_hist[idx],
            tr_tv.obs_traj[idx + 1],
            tr_tv.states[: idx + 2, :2],
            is_shielded=True,
            collided=False,
            reached=r_reached,
            h_val=float(tr_tv.h_min_hist[idx]),
            clr_val=float(tr_tv.clearance_hist[idx]),
            is_halluc=bool(tr_tv.halluc_hist[idx]),
        )

        footer_txt.set_text(
            f"t = {t_sec:5.2f} s  |  Red Arrow = Nominal AI Command   |   Green Arrow = CBF-QP Safe Command   |   Orange = Moving Obstacles"
        )

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes()
        proc.stdin.write(buf)

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    plt.close(fig)
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed (rc={ret}):\n{stderr_out}")


def main() -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "benchmark_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    # Query C99 latency stats directly from test_cbf_parity
    c99_out = subprocess.check_output(
        [str(ROOT / "c_shield" / "test_cbf_parity"), str(out_dir / "parity_episode.csv")],
        text=True,
    )
    c99_stats: dict[str, float] = {}
    for line in c99_out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            try:
                c99_stats[k.strip()] = float(v.strip())
            except ValueError:
                pass

    robot = RobotParams()
    sc = build_showcase_scenario()
    tr_un = run_episode(sc, mode="unshielded", robot=robot, stop_on_collision=False)
    tr_tv = run_episode(sc, mode="tv_cbf", robot=robot, stop_on_collision=False)

    print("Generating fig1...")
    make_fig1(out_dir, robot, sc, tr_un, tr_tv)
    print("Generating fig2...")
    make_fig2(out_dir, robot, tr_tv)
    print("Generating fig3...")
    make_fig3(out_dir, summary, c99_stats)
    print("Generating 720p split-screen MP4...")
    make_demo_video(out_dir, robot, sc, tr_un, tr_tv)
    print("All visuals generated successfully!")


if __name__ == "__main__":
    main()
