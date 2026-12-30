import sys
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "src")
)

from build_robot import build_robot
from build_scene import add_random_fruit_scene
from scene_randomizer import SceneRandomizer
from robot_controller import RobotController
from inverse_kinematics import InverseKinematics
from motion_planner import MotionPlanner


fruits = SceneRandomizer(42).generate(10)

model, data = build_robot(
    scene_builder=lambda spec:
        add_random_fruit_scene(spec, fruits)
)

robot = RobotController(model, data)

ik = InverseKinematics(model)

target_position = np.array([
    0.265,
    -0.515,
    0.40
])

target_rotation = np.array([
    [1,  0,  0],
    [0, -1,  0],
    [0,  0, -1]
])

with mujoco.viewer.launch_passive(
    model, data
) as viewer:

    planner = MotionPlanner(
        robot,
        ik,
        viewer
    )

    planner.wait(2.0)

    success = planner.move_rrt(
        target_position,
        target_rotation
    )

    print("\n===== RRT TEST RESULT =====")

    print("Success:", success)

    while viewer.is_running():

        planner.step()