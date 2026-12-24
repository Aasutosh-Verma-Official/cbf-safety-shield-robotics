#!/usr/bin/env python3
"""Run the 100-scenario head-to-head CBF Safety Shield benchmark and export parity data."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cbf_shield.cbf_qp import CBFParams, cbf_safety_filter
from cbf_shield.dynamics import RobotParams
from cbf_shield.scenarios import (
    ControllerMode,
    build_showcase_scenario,
    generate_scenarios,
    run_episode,
)


def main() -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    robot = RobotParams()
    scenarios = generate_scenarios(n_scenarios=100, seed=42, robot=robot)
    modes: list[ControllerMode] = ["unshielded", "apf", "static_cbf", "tv_cbf"]

    summary: dict[str, object] = {
        "n_scenarios": len(scenarios),
        "seed": 42,
        "dt_s": robot.dt,
        "robot_params": {
            "radius_m": robot.radius,
            "lookahead_m": robot.lookahead,
            "safety_margin_m": robot.safety_margin,
            "r_eff_m": robot.r_eff,
            "v_min_mps": robot.v_min,
            "v_max_mps": robot.v_max,
            "omega_max_radps": robot.omega_max,
        },
        "controllers": {},
    }

    controllers_dict: dict[str, dict[str, object]] = {}
    for mode in modes:
        traces = [run_episode(sc, mode=mode, robot=robot, stop_on_collision=False) for sc in scenarios]
        n = len(traces)
        n_coll = sum(1 for tr in traces if tr.collided)
        n_goal_safe = sum(1 for tr in traces if tr.reached_goal and not tr.collided)
        n_goal_any = sum(1 for tr in traces if tr.reached_goal)
        min_clear = float(min(tr.min_clearance for tr in traces))
        mean_min_clear = float(np.mean([tr.min_clearance for tr in traces]))
        inter_rate = float(np.mean([tr.intervention_rate for tr in traces]))
        mean_dev = float(np.mean([tr.mean_control_dev for tr in traces]))
        max_slack = float(max(float(np.max(tr.slack_hist)) if len(tr.slack_hist) else 0.0 for tr in traces))
        all_times = np.concatenate([tr.solve_times_us for tr in traces if len(tr.solve_times_us) > 0])
        mean_us = float(np.mean(all_times))
        p99_us = float(np.percentile(all_times, 99))

        controllers_dict[mode] = {
            "collisions": n_coll,
            "collision_rate_pct": round(100.0 * n_coll / n, 2),
            "safe_goal_success_count": n_goal_safe,
            "safe_goal_success_pct": round(100.0 * n_goal_safe / n, 2),
            "goal_reached_any_pct": round(100.0 * n_goal_any / n, 2),
            "min_clearance_m": round(min_clear, 4),
            "mean_episode_min_clearance_m": round(mean_min_clear, 4),
            "intervention_rate_pct": round(100.0 * inter_rate, 2),
            "mean_control_deviation": round(mean_dev, 4),
            "max_slack": round(max_slack, 6),
            "mean_solve_us": round(mean_us, 2),
            "p99_solve_us": round(p99_us, 2),
        }
        print(
            f"[{mode:10s}] collisions={n_coll:3d}/100 ({100*n_coll/n:5.1f}%) | "
            f"safe_goal={n_goal_safe:3d}/100 | min_clear={min_clear:+.4f} m | "
            f"intervene={100*inter_rate:5.1f}% | max_slack={max_slack:.5f} | "
            f"solve={mean_us:6.1f} us (p99 {p99_us:6.1f} us)"
        )

    summary["controllers"] = controllers_dict

    # Also check showcase scenario
    showcase = build_showcase_scenario()
    sc_un = run_episode(showcase, mode="unshielded", robot=robot, stop_on_collision=False)
    sc_tv = run_episode(showcase, mode="tv_cbf", robot=robot, stop_on_collision=False)
    print(
        f"[SHOWCASE  ] unshielded: collided={sc_un.collided} (step {sc_un.collision_step}), "
        f"min_clear={sc_un.min_clearance:+.4f} m | "
        f"tv_cbf: collided={sc_tv.collided}, reached_goal={sc_tv.reached_goal} (step {sc_tv.goal_step}), "
        f"min_clear={sc_tv.min_clearance:+.4f} m, min_h={float(np.min(sc_tv.h_min_hist)):+.4f}"
    )

    summary["showcase"] = {
        "unshielded_collided": sc_un.collided,
        "unshielded_collision_step": sc_un.collision_step,
        "unshielded_min_clearance_m": round(sc_un.min_clearance, 4),
        "tv_cbf_collided": sc_tv.collided,
        "tv_cbf_reached_goal": sc_tv.reached_goal,
        "tv_cbf_goal_step": sc_tv.goal_step,
        "tv_cbf_min_clearance_m": round(sc_tv.min_clearance, 4),
        "tv_cbf_min_h": round(float(np.min(sc_tv.h_min_hist)), 4),
        "tv_cbf_intervention_rate_pct": round(100.0 * sc_tv.intervention_rate, 2),
    }

    with open(out_dir / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Export full showcase episode (state, u_nom, obstacles, Python u_safe) for C99 parity verification
    cbf_params = CBFParams(use_time_varying=True)
    parity_path = out_dir / "parity_episode.csv"
    with open(parity_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        n_obs = len(showcase.obstacles)
        header = ["step", "px", "py", "theta", "v_nom", "w_nom", "v_py", "w_py", "slack_py", "h_min_py", "n_obs"]
        for k in range(n_obs):
            header.extend([f"ox{k}", f"oy{k}", f"vx{k}", f"vy{k}", f"r{k}"])
        writer.writerow(header)

        for step in range(len(sc_tv.u_nom_hist)):
            st = sc_tv.states[step]
            un = sc_tv.u_nom_hist[step]
            obs_list = sc_tv.obs_traj[step]
            res = cbf_safety_filter(st, un, obs_list, showcase.bounds, robot, cbf_params)
            row = [
                step,
                f"{st[0]:.17g}",
                f"{st[1]:.17g}",
                f"{st[2]:.17g}",
                f"{un[0]:.17g}",
                f"{un[1]:.17g}",
                f"{res.u_safe[0]:.17g}",
                f"{res.u_safe[1]:.17g}",
                f"{res.slack:.17g}",
                f"{res.h_min:.17g}",
                len(obs_list),
            ]
            for o in obs_list:
                row.extend([
                    f"{o.x:.17g}",
                    f"{o.y:.17g}",
                    f"{o.vx:.17g}",
                    f"{o.vy:.17g}",
                    f"{o.radius:.17g}",
                ])
            writer.writerow(row)
    print(f"Saved {out_dir / 'benchmark_summary.json'} and {parity_path} ({len(sc_tv.u_nom_hist)} steps)")


if __name__ == "__main__":
    main()
