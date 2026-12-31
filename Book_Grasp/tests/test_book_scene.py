import sys
import time
import json
import argparse

from pathlib import Path

import numpy as np
import cv2

import mujoco
import mujoco.viewer


# ==========================================
# 1. 项目路径
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src")
)


from build_robot import build_robot

from robot_controller import RobotController

from inverse_kinematics import InverseKinematics

from motion_planner import MotionPlanner

from camera import RGBDCamera

from build_book_scene import (
    add_book_scene,
    TABLE_HEIGHT
)

from book_models import BOOK_CONFIGS

from drawer_models import DRAWER_CONFIG


# ==========================================
# 2. 命令行参数
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--headless",
    action="store_true"
)

args = parser.parse_args()


# ==========================================
# 3. 输出目录
# ==========================================

output_dir = (

    ROOT
    / "results"
    / "book_scene_test"
)

output_dir.mkdir(

    parents=True,

    exist_ok=True
)


# ==========================================
# 4. 构建完整机器人场景
# ==========================================

model, data = build_robot(

    scene_builder=add_book_scene
)


robot = RobotController(model, data)

ik = InverseKinematics(model)


# ==========================================
# 5. 定义场景对象
# ==========================================

BOOK_NAMES = [

    "book_small",

    "book_medium",

    "book_large"
]

DRAWER_LEVELS = [

    "top",

    "middle",

    "bottom"
]


observation_q = np.deg2rad([

    90,

    -90,

    90,

    -90,

    -90,

    0
])


# ==========================================
# 6. 模型维度检查
# ==========================================

def check_model_dimensions():

    print("\n===== MODEL DIMENSIONS =====")

    print("Number of bodies:", model.nbody)

    print("Number of joints:", model.njnt)

    print("Model nq:", model.nq)

    print("Model nv:", model.nv)

    print("Model nu:", model.nu)

    success = bool(

        model.nq == 38

        and model.nv == 35

        and model.nu == 7
    )

    print(
        "Model dimensions correct:",
        success
    )

    return success


# ==========================================
# 7. 检查书本稳定性
# ==========================================

def check_books():

    mujoco.mj_forward(model, data)

    print("\n===== BOOK STATE CHECK =====")

    results = []

    for name in BOOK_NAMES:

        book_type = name.replace(
            "book_", ""
        )

        config = BOOK_CONFIGS[book_type]

        body_id = model.body(name).id

        position = (
            data.xpos[body_id].copy()
        )

        rotation = (

            data.xmat[body_id]

            .reshape(3, 3)
        )

        expected_z = (

            TABLE_HEIGHT

            + config["thickness"] / 2.0
        )

        height_error = abs(

            position[2]

            - expected_z
        )

        tilt = np.rad2deg(

            np.arccos(

                np.clip(

                    rotation[2, 2],

                    -1.0,

                    1.0
                )
            )
        )

        joint_id = model.joint(

            f"{name}_freejoint"

        ).id

        dof_id = int(

            model.jnt_dofadr[joint_id]
        )

        velocity = (

            data.qvel[

                dof_id:dof_id + 6

            ].copy()
        )

        linear_speed = np.linalg.norm(

            velocity[:3]
        )

        angular_speed = np.linalg.norm(

            velocity[3:]
        )

        table_geom = model.geom(

            "work_table"

        ).id

        book_geom = model.geom(

            f"{name}_collision"

        ).id

        table_contact = any(

            {

                int(data.contact[i].geom1),

                int(data.contact[i].geom2)

            } == {

                table_geom,

                book_geom
            }

            for i in range(data.ncon)
        )

        success = bool(

            height_error < 0.001

            and tilt < 1.0

            and linear_speed < 0.001

            and angular_speed < 0.01

            and table_contact
        )

        print("\nBook:", name)

        print("Position:", position)

        print(
            "Height error (mm):",
            height_error * 1000
        )

        print(
            "Tilt angle (deg):",
            tilt
        )

        print(
            "Linear speed (m/s):",
            linear_speed
        )

        print(
            "Angular speed (rad/s):",
            angular_speed
        )

        print(
            "Table contact:",
            table_contact
        )

        print(
            "Stability success:",
            success
        )

        results.append({

            "name": name,

            "position":
                position.tolist(),

            "height_error_mm":
                float(height_error * 1000),

            "tilt_deg":
                float(tilt),

            "linear_speed_m_s":
                float(linear_speed),

            "angular_speed_rad_s":
                float(angular_speed),

            "table_contact":
                bool(table_contact),

            "success":
                success
        })

    return results


# ==========================================
# 8. 检查抽屉初始状态
# ==========================================

def check_drawers():

    print("\n===== DRAWER STATE CHECK =====")

    results = []

    for level in DRAWER_LEVELS:

        joint_name = (
            f"{level}_drawer_slide"
        )

        joint_id = model.joint(

            joint_name

        ).id

        qpos_id = int(

            model.jnt_qposadr[joint_id]
        )

        dof_id = int(

            model.jnt_dofadr[joint_id]
        )

        position = float(

            data.qpos[qpos_id]
        )

        velocity = float(

            data.qvel[dof_id]
        )

        handle_site_id = model.site(

            f"{level}_drawer_handle_site"

        ).id

        placement_site_id = model.site(

            f"{level}_drawer_placement_site"

        ).id

        handle_position = (

            data.site_xpos[handle_site_id]

            .copy()
        )

        placement_position = (

            data.site_xpos[placement_site_id]

            .copy()
        )

        closed = bool(

            abs(position) < 0.001
        )

        stable = bool(

            abs(velocity) < 0.001
        )

        print("\nDrawer:", level)

        print(

            "Slide position (mm):",

            position * 1000
        )

        print(

            "Slide velocity (m/s):",

            velocity
        )

        print(

            "Handle position:",

            handle_position
        )

        print(

            "Placement position:",

            placement_position
        )

        print("Closed:", closed)

        print("Stable:", stable)

        results.append({

            "drawer": level,

            "slide_position_mm":
                position * 1000,

            "slide_velocity_m_s":
                velocity,

            "handle_position":
                handle_position.tolist(),

            "placement_position":
                placement_position.tolist(),

            "closed":
                closed,

            "stable":
                stable,

            "success":
                bool(closed and stable)
        })

    return results


# ==========================================
# 9. 保存相机图像
# ==========================================

def save_camera_images(camera_name):

    print(
        "\nCapturing camera:",
        camera_name
    )

    camera = RGBDCamera(

        model,

        data,

        camera_name=camera_name,

        width=640,

        height=480
    )

    try:

        rgb, depth = camera.capture()

        rgb_path = (

            output_dir

            / f"{camera_name}_rgb.png"
        )

        depth_path = (

            output_dir

            / f"{camera_name}_depth.npy"
        )

        preview_path = (

            output_dir

            / f"{camera_name}_depth.png"
        )

        rgb_success = cv2.imwrite(

            str(rgb_path),

            cv2.cvtColor(

                rgb,

                cv2.COLOR_RGB2BGR
            )
        )

        np.save(

            depth_path,

            depth
        )

        depth_preview = cv2.normalize(

            depth,

            None,

            0,

            255,

            cv2.NORM_MINMAX
        ).astype(np.uint8)

        depth_preview = cv2.applyColorMap(

            depth_preview,

            cv2.COLORMAP_TURBO
        )

        depth_success = cv2.imwrite(

            str(preview_path),

            depth_preview
        )

        success = bool(

            rgb_success

            and depth_success

            and np.all(np.isfinite(depth))

            and np.all(depth > 0)
        )

        print("RGB shape:", rgb.shape)

        print("Depth shape:", depth.shape)

        print(

            "Depth range (m):",

            np.min(depth),

            np.max(depth)
        )

        print("Camera capture success:", success)

        return success

    finally:

        camera.close()


# ==========================================
# 10. 完整场景测试
# ==========================================

def run_tests(viewer=None):

    planner = MotionPlanner(

        robot,

        ik,

        viewer
    )

    # 初始稳定

    planner.wait(2.0)

    dimensions_success = (

        check_model_dimensions()
    )

    # 保存书本初始位置

    initial_book_positions = {}

    for name in BOOK_NAMES:

        body_id = model.body(name).id

        initial_book_positions[name] = (

            data.xpos[body_id].copy()
        )

    # ======================================
    # 移动至观察姿态
    # ======================================

    print("\n===== OBSERVATION MOTION =====")

    observation_success = bool(

        planner.move_to_joint_pose(

            observation_q
        )
    )

    planner.wait(0.5)

    print(

        "Observation motion success:",

        observation_success
    )

    # ======================================
    # 检查书本是否被意外移动
    # ======================================

    print("\n===== BOOK DISPLACEMENT CHECK =====")

    maximum_book_displacement = 0.0

    for name in BOOK_NAMES:

        body_id = model.body(name).id

        displacement = np.linalg.norm(

            data.xpos[body_id]

            - initial_book_positions[name]
        )

        maximum_book_displacement = max(

            maximum_book_displacement,

            displacement
        )

        print(

            name,

            "displacement (mm):",

            displacement * 1000
        )

    displacement_success = bool(

        maximum_book_displacement < 0.001
    )

    # ======================================
    # 检查场景物理稳定性
    # ======================================

    book_results = check_books()

    drawer_results = check_drawers()

    books_success = all(

        result["success"]

        for result in book_results
    )

    drawers_success = all(

        result["success"]

        for result in drawer_results
    )

    # ======================================
    # 保存视觉数据
    # ======================================

    overhead_success = save_camera_images(

        "overhead_camera"
    )

    side_success = save_camera_images(

        "side_camera"
    )

    # ======================================
    # 综合判断
    # ======================================

    test_success = bool(

        dimensions_success

        and observation_success

        and displacement_success

        and books_success

        and drawers_success

        and overhead_success

        and side_success
    )

    report = {

        "model_nq": int(model.nq),

        "model_nv": int(model.nv),

        "model_nu": int(model.nu),

        "dimensions_success":
            dimensions_success,

        "observation_success":
            observation_success,

        "maximum_book_displacement_mm":
            float(maximum_book_displacement * 1000),

        "book_displacement_success":
            displacement_success,

        "books":
            book_results,

        "drawers":
            drawer_results,

        "overhead_camera_success":
            overhead_success,

        "side_camera_success":
            side_success,

        "test_success":
            test_success
    }

    with open(

        output_dir / "result.json",

        "w"

    ) as f:

        json.dump(

            report,

            f,

            indent=4
        )

    print("\n===== FINAL RESULT =====")

    print(

        "Model dimensions correct:",

        dimensions_success
    )

    print(

        "Observation motion success:",

        observation_success
    )

    print(

        "All books stable:",

        books_success
    )

    print(

        "All drawers closed and stable:",

        drawers_success
    )

    print(

        "Maximum book displacement (mm):",

        maximum_book_displacement * 1000
    )

    print(

        "Overhead camera success:",

        overhead_success
    )

    print(

        "Side camera success:",

        side_success
    )

    print("Test success:", test_success)

    print("Results saved:", output_dir)

    return test_success


# ==========================================
# 11. 执行测试
# ==========================================

if args.headless:

    test_success = run_tests()

else:

    with mujoco.viewer.launch_passive(

        model,

        data

    ) as viewer:

        viewer.cam.lookat[:] = [

            0.45,

            -0.05,

            0.25
        ]

        viewer.cam.distance = 1.45

        viewer.cam.azimuth = 135

        viewer.cam.elevation = -35

        test_success = run_tests(viewer)

        while viewer.is_running():

            viewer.sync()

            time.sleep(0.02)


if not test_success:

    raise RuntimeError(

        "Book scene integration test failed"
    )