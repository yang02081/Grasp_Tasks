import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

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

# 香蕉长轴沿世界X轴
banana_rotation = grasp.get_banana_rotation(
    np.eye(3)
)

# 候选倾斜角度
angles = [
    0,
    5, -5,
    10, -10,
    15, -15,
    20, -20,
    25, -25,
    30, -30,
    40, -40,
    45, -45,
    60, -60
]

total = 0
passed = 0

print("\n===== Banana Orientation Test =====")

for i, offset in enumerate(
    placement.slots["banana"]
):

    xy = (
        np.array(RANDOM_BIN_MAP["banana"])
        + np.array(offset)
    )

    print("\n" + "=" * 50)
    print(f"Banana slot {i+1}")
    print("XY position:", xy)
    print("=" * 50)

    total += 1

    candidates = []

    for angle in angles:

        for axis in ["x", "y"]:

            R_adjust = Rotation.from_euler(
                axis,
                angle,
                degrees=True
            ).as_matrix()

            R_target = (
                R_adjust @ banana_rotation
            )

            # 同时检查运输高度与释放高度
            transfer_target = np.array([
                xy[0], xy[1], 0.30
            ])

            release_target = np.array([
                xy[0], xy[1], 0.24
            ])

            q_transfer, transfer_success = ik.solve(
                data,
                target_position=transfer_target,
                target_rotation=R_target,
                max_iterations=500
            )

            if not transfer_success:
                continue

            # 从运输位姿继续求解释放位姿
            plan_data = mujoco.MjData(model)
            plan_data.qpos[:] = data.qpos

            plan_data.qpos[
                robot.qpos_ids
            ] = q_transfer

            q_release, release_success = ik.solve(
                plan_data,
                target_position=release_target,
                target_rotation=R_target,
                max_iterations=500
            )

            if not release_success:
                continue

            candidates.append({
                "axis": axis,
                "angle": angle,
                "rotation": R_target
            })

            print(
                f"PASS: axis={axis}, "
                f"angle={angle:>4} deg"
            )

    if candidates:

        best = min(
            candidates,
            key=lambda x: abs(x["angle"])
        )

        passed += 1

        print("\nBest candidate:")
        print("Axis:", best["axis"])
        print("Angle:", best["angle"])
        print("Rotation matrix:")
        print(best["rotation"])

    else:

        print("\nNo feasible orientation found")


print("\n===== Final Result =====")

print(
    f"Feasible banana slots: "
    f"{passed}/{total}"
)

print(
    f"Total reachable endpoint poses: "
    f"{16 + 2 * passed}/24"
)