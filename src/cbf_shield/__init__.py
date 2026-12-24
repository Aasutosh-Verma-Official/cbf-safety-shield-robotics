"""Time-Varying Control Barrier Function (CBF-QP) Safety Shield for Mobile Robots."""

from .dynamics import RobotParams, Obstacle, WorkspaceBounds, lookahead_point, lookahead_jacobian, step_unicycle, min_physical_clearance
from .cbf_qp import CBFParams, CBFResult, solve_qp_3d, cbf_safety_filter
from .planners import HallucinatingAIPlanner, apf_controller
from .scenarios import Scenario, generate_scenarios, build_showcase_scenario, run_episode

__all__ = [
    "RobotParams",
    "Obstacle",
    "WorkspaceBounds",
    "lookahead_point",
    "lookahead_jacobian",
    "step_unicycle",
    "min_physical_clearance",
    "CBFParams",
    "CBFResult",
    "solve_qp_3d",
    "cbf_safety_filter",
    "HallucinatingAIPlanner",
    "apf_controller",
    "Scenario",
    "generate_scenarios",
    "build_showcase_scenario",
    "run_episode",
]
