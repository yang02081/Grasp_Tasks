import sys
import json
import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np
import matplotlib.pyplot as plt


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

from state_manager import StateManager
from disturbance_manager import DisturbanceManager


# ==============================
# 1. 参数设置
# ==============================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--seed",
    type=int,
    default=42
)

args = parser.parse_args()

seed = args.seed

# 独立扰动随机种子
disturbance_seed = 10000 + seed


# ==============================
# 2. 恢复Task 1场景
# ==============================

manager = StateManager(ROOT)

fruits = manager.load_fruits(seed)

first_target = manager.load_first_target(seed)

object_name = first_target["object_name"]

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

manager.restore_state(
    model,
    data,
    seed
)


# ==============================
# 3. 初始化视觉系统
# ==============================

camera = RGBDCamera(model, data)

perception = FruitPerception(camera)

observation_q = np.deg2rad([
    90, -90, 90, -90, -90, 0
])

disturbance = DisturbanceManager(
    model,
    data,
    seed=disturbance_seed,
    displacement=0.05
)


# ==============================
# 4. 输出目录
# ==============================

output_dir = (
    ROOT
    / "results"
    / "disturbance_test"
    / f"seed_{seed}"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


def snapshot_fruits():

    mujoco.mj_forward(model, data)

    return {

        fruit["name"]: {

            "position": data.xpos[
                model.body(fruit["name"]).id
            ].copy(),

            "quaternion": data.xquat[
                model.body(fruit["name"]).id
            ].copy()
        }

        for fruit in fruits
    }


try:

    # ==============================
    # 5. 移动至观测姿态
    # ==============================

    if not planner.move_to_joint_pose(
        observation_q
    ):

        raise RuntimeError(
            "Observation motion failed"
        )

    planner.wait(0.5)


    # ==============================
    # 6. 扰动前观测
    # ==============================

    print("\n===== BEFORE DISTURBANCE =====")

    rgb_before, depth_before = (
        camera.capture()
    )

    detections_before, annotated_before, _ = (
        perception.detect(
            rgb_before,
            depth_before
        )
    )

    print(
        "Detected fruits:",
        len(detections_before)
    )

    cv2.imwrite(
        str(output_dir / "before_rgb.png"),
        cv2.cvtColor(
            rgb_before,
            cv2.COLOR_RGB2BGR
        )
    )

    cv2.imwrite(
        str(output_dir / "before_detection.png"),
        annotated_before
    )

    np.save(
        output_dir / "before_depth.npy",
        depth_before
    )

    before = snapshot_fruits()


    # ==============================
    # 7. 环境施加扰动
    # ==============================

    disturbance.apply_disturbance(
        object_name,
        fruits
    )

    after = snapshot_fruits()


    # ==============================
    # 8. 真实位移验证
    # ==============================

    actual_delta = (
        after[object_name]["position"]
        - before[object_name]["position"]
    )

    displacement_mm = (
        np.linalg.norm(actual_delta) * 1000
    )

    quaternion_error = np.linalg.norm(

        after[object_name]["quaternion"]

        - before[object_name]["quaternion"]
    )

    other_errors = []

    for fruit in fruits:

        name = fruit["name"]

        if name == object_name:
            continue

        error = np.linalg.norm(

            after[name]["position"]

            - before[name]["position"]
        )

        other_errors.append(error)

    max_other_error = max(
        other_errors,
        default=0.0
    )

    print("\n===== DISTURBANCE VERIFICATION =====")

    print("Target:", object_name)

    print(
        f"Actual displacement: "
        f"{displacement_mm:.6f} mm"
    )

    print(
        f"Vertical displacement: "
        f"{actual_delta[2] * 1000:.6f} mm"
    )

    print(
        "Quaternion error:",
        quaternion_error
    )

    print(
        f"Maximum other fruit displacement: "
        f"{max_other_error * 1000:.6f} mm"
    )

    disturbance_success = (

        abs(displacement_mm - 50.0) < 1e-6

        and abs(actual_delta[2]) < 1e-10

        and quaternion_error < 1e-10

        and max_other_error < 1e-10
    )

    print(
        "Disturbance success:",
        disturbance_success
    )


    # ==============================
    # 9. 扰动后重新视觉识别
    # ==============================

    print("\n===== AFTER DISTURBANCE =====")

    rgb_after, depth_after = (
        camera.capture()
    )

    detections_after, annotated_after, _ = (
        perception.detect(
            rgb_after,
            depth_after
        )
    )

    print(
        "Detected fruits:",
        len(detections_after)
    )

    cv2.imwrite(
        str(output_dir / "after_rgb.png"),
        cv2.cvtColor(
            rgb_after,
            cv2.COLOR_RGB2BGR
        )
    )

    cv2.imwrite(
        str(output_dir / "after_detection.png"),
        annotated_after
    )

    np.save(
        output_dir / "after_depth.npy",
        depth_after
    )


    # ==============================
    # 10. 保存实验数据
    # ==============================

    report = disturbance.record.copy()

    report.update({

        "scene_seed": seed,

        "detected_before":
            len(detections_before),

        "detected_after":
            len(detections_after),

        "quaternion_error":
            float(quaternion_error),

        "max_other_fruit_displacement_mm":
            float(max_other_error * 1000),

        "disturbance_success":
            bool(disturbance_success)
    })

    with open(
        output_dir / "disturbance_result.json",
        "w"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )


    # ==============================
    # 11. 扰动前后图像对比
    # ==============================

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 6)
    )

    axes[0].imshow(

        cv2.cvtColor(
            annotated_before,
            cv2.COLOR_BGR2RGB
        )
    )

    axes[0].set_title(
        f"Before Disturbance | {object_name}"
    )

    axes[1].imshow(

        cv2.cvtColor(
            annotated_after,
            cv2.COLOR_BGR2RGB
        )
    )

    axes[1].set_title(
        f"After Disturbance | "
        f"{displacement_mm:.1f} mm"
    )

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        output_dir / "disturbance_comparison.png",
        dpi=200
    )

    plt.close(fig)

    print("\n===== FINAL RESULT =====")

    print("Seed:", seed)

    print("Target:", object_name)

    print(
        "Disturbance success:",
        disturbance_success
    )

    print("Results saved:", output_dir)

    if not disturbance_success:

        raise RuntimeError(
            "Disturbance verification failed"
        )

finally:

    camera.close()