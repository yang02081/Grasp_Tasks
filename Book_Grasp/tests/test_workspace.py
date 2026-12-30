import sys
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_robot import build_robot
from robot_controller import RobotController
from inverse_kinematics import InverseKinematics
from placement_planner import PlacementPlanner
from build_scene import RANDOM_BIN_MAP
from grasp_planner import GraspPlanner


model, data = build_robot()

robot = RobotController(model, data)
ik = InverseKinematics(model)

placement = PlacementPlanner(RANDOM_BIN_MAP)
grasp = GraspPlanner(robot)

mujoco.mj_forward(model, data)

default_rotation = np.array([
    [1,  0,  0],
    [0, -1,  0],
    [0,  0, -1]
])

# 香蕉长轴沿世界X轴
banana_rotation = grasp.get_banana_rotation(
    np.eye(3)
)

total = 0
passed = 0

for fruit_type, offsets in placement.slots.items():

    center = np.array(
        RANDOM_BIN_MAP[fruit_type]
    )

    if fruit_type == "banana":
        rotation = banana_rotation
    else:
        rotation = default_rotation

    for i, offset in enumerate(offsets):

        xy = center + np.array(offset)

        # 分别检查运输与释放高度
        for z in [0.30, 0.24]:

            target = np.array([
                xy[0], xy[1], z
            ])

            # 测试1：完整位姿IK
            q_pose, pose_success = ik.solve(
                data,
                target_position=target,
                target_rotation=rotation,
                max_iterations=500
            )

            # 测试2：仅位置IK
            q_pos, position_success = ik.solve(
                data,
                target_position=target,
                target_rotation=None,
                max_iterations=500
            )

            total += 1
            passed += int(pose_success)

            print(
                fruit_type,
                f"slot={i+1}",
                f"height={z}",
                f"target={target}",
                f"Pose={'PASS' if pose_success else 'FAIL'}",
                f"Position={'PASS' if position_success else 'FAIL'}"
            )

print("\n===== Workspace Result =====")

print(f"Passed: {passed}/{total}")