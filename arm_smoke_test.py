"""Run `python arm_smoke_test.py`; no display or planner required."""
import numpy as np
from arm_scene import ArmScene, START, GOAL
from starter import load

scene = ArmScene()
assert scene.config_free(START) and scene.config_free(GOAL)
assert not scene.config_free((0.0, 0.0))
assert not scene.config_free((3.0, 0.0))
assert not scene.edge_free(START, GOAL)
assert scene.edge_free(START, (-1.1, 0.1))
assert np.allclose(scene.arm_points((0, 0)), [[0, 0], [.5, 0], [.9, 0]])
timing = load("speed_limits")
assert scene.edge_free(timing["q_start_rad"], timing["q_goal_rad"])
assert np.isclose(np.linalg.norm(np.subtract(timing["q_goal_rad"], timing["q_start_rad"])), timing["s_rad"][-1])
scene_b = ArmScene("B")
assert scene_b.config_free(START) and scene_b.config_free(GOAL)
assert scene.config_free((.65, 0.0)) and not scene_b.config_free((.65, 0.0))
print("Arm smoke tests passed for both scenes.")
