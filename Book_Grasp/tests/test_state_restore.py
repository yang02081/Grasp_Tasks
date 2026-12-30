import sys
import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "src")
)

from build_robot import build_robot
from build_scene import add_random_fruit_scene

from robot_controller import RobotController
from inverse_kinematics import InverseKinematics
from motion_planner import MotionPlanner

from camera import RGBDCamera
from perception import FruitPerception
from vision_task_planner import VisionTaskPlanner

from state_manager import StateManager


# ==============================
# 1. 命令行参数
# ==============================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--seed",
    type=int,
    default=42
)

args = parser.parse_args()

seed = args.seed


# ==============================
# 2. 加载Task 1实验信息
# ==============================

manager = StateManager(ROOT)

fruits = manager.load_fruits(seed)

saved_target = manager.load_first_target(seed)

task1_result = manager.load_task1_result(seed)

if not task1_result["task_success"]:

    raise RuntimeError(
        "Task 1 reference trial was unsuccessful"
    )


# ==============================
# 3. 重建相同仿真模型
# ==============================

model, data = build_robot(
    scene_builder=lambda spec:
        add_random_fruit_scene(spec, fruits)
)

robot = RobotController(model, data)

ik = InverseKinematics(model)

planner = MotionPlanner(
    robot,
    ik,
    viewer=None
)

task = VisionTaskPlanner(robot)


# ==============================
# 4. 恢复初始状态
# ==============================

manager.restore_state(
    model,
    data,
    seed
)

initial_time = float(data.time)

print("\n===== Restored Fruit Positions =====")

for fruit in fruits:

    name = fruit["name"]

    body_id = model.body(name).id

    position = data.xpos[
        body_id
    ].copy()

    print(
        name,
        np.round(position, 6)
    )


# ==============================
# 5. 初始化视觉系统
# ==============================

camera = RGBDCamera(model, data)

perception = FruitPerception(camera)

output_dir = (
    ROOT
    / "results"
    / "dynamic_sorting"
    / f"seed_{seed}"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

observation_q = np.deg2rad([
    90, -90, 90, -90, -90, 0
])


try:

    # ==============================
    # 6. 移动至相同观测姿态
    # ==============================

    print("\n===== Observation Pose =====")

    success = planner.move_to_joint_pose(
        observation_q
    )

    if not success:

        raise RuntimeError(
            "Observation motion failed"
        )

    planner.wait(0.5)


    # ==============================
    # 7. RGB-D视觉识别
    # ==============================

    rgb, depth = camera.capture()

    detections, annotated, masks = (
        perception.detect(rgb, depth)
    )

    print("\n===== Vision Detection =====")

    print(
        "Detected fruits:",
        len(detections)
    )

    cv2.imwrite(
        str(
            output_dir
            / "restored_scene_detection.png"
        ),
        annotated
    )

    if not detections:

        raise RuntimeError(
            "No fruit detected"
        )


    # ==============================
    # 8. 自主选择首个抓取目标
    # ==============================

    target = task.select_target(
        detections
    )

    if target is None:

        raise RuntimeError(
            "Target selection failed"
        )

    target_position = np.asarray(
        target["position"]
    )

    target_type = target["type"]

    # 仿真物体关联，仅用于评价
    candidates = [

        fruit["name"]

        for fruit in fruits

        if fruit["type"] == target_type
    ]

    if not candidates:

        raise RuntimeError(
            "No associated simulation object"
        )

    selected_name = min(

        candidates,

        key=lambda name: np.linalg.norm(

            data.xpos[
                model.body(name).id
            ][:2]

            - target_position[:2]
        )
    )

    association_error = np.linalg.norm(

        data.xpos[
            model.body(selected_name).id
        ][:2]

        - target_position[:2]
    )

    if association_error > 0.05:

        raise RuntimeError(
            "Simulation object association failed"
        )


    # ==============================
    # 9. 对比Task 1首个目标
    # ==============================

    saved_position = np.asarray(
        saved_target["vision_position"]
    )

    position_error = np.linalg.norm(
        target_position
        - saved_position
    )

    yaw_delta = (
        float(target["yaw"])
        - saved_target["vision_yaw"]
    )

    yaw_error = abs(
        np.rad2deg(
            (yaw_delta + np.pi / 2)
            % np.pi
            - np.pi / 2
        )
    )

    same_target = (
        selected_name
        == saved_target["object_name"]
        == task1_result["first_target"]
    )

    same_type = (
        target_type
        == saved_target["fruit_type"]
    )

    restore_success = (
        len(detections) == 10
        and same_target
        and same_type
        and position_error < 0.001
        and yaw_error < 0.5
    )


    # ==============================
    # 10. 输出实验结果
    # ==============================

    print("\n===== RESTORE VERIFICATION =====")

    print("Seed:", seed)

    print(
        "Initial simulation time:",
        initial_time
    )

    print(
        "Detected fruits:",
        len(detections)
    )

    print(
        "Task 1 first target:",
        saved_target["object_name"]
    )

    print(
        "Restored first target:",
        selected_name
    )

    print(
        "Same target:",
        same_target
    )

    print(
        "Same fruit type:",
        same_type
    )

    print(
        "Task 1 vision position:",
        saved_position
    )

    print(
        "Restored vision position:",
        target_position
    )

    print(
        f"Vision position difference: "
        f"{position_error * 1000:.6f} mm"
    )

    print(
        f"Vision yaw difference: "
        f"{yaw_error:.6f} deg"
    )

    print(
        "Restore verification success:",
        restore_success
    )

    if not restore_success:

        raise RuntimeError(
            "Restore verification failed"
        )

finally:

    camera.close()