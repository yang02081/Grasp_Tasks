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

from build_scene import (
    add_3_fruit_scene,
    FRUIT_BIN_MAP
)

from robot_controller import RobotController
from inverse_kinematics import InverseKinematics
from motion_planner import MotionPlanner
from grasp_controller import GraspController


# =========================
# 初始化
# =========================

model, data = build_robot(
    scene_builder=add_3_fruit_scene
)

robot = RobotController(model, data)

ik = InverseKinematics(model)

home_q = robot.get_joint_positions()

fruit_names = [
    "apple_0",
    "orange_0",
    "banana_0"
]


# =========================
# 放置成功检测
# =========================

def verify_sorting(object_name, fruit_type):

    mujoco.mj_forward(model, data)

    body_id = model.body(object_name).id

    position = data.xpos[body_id].copy()

    bin_name = f"{fruit_type}_bin"

    bottom_id = model.geom(
        f"{bin_name}_bottom"
    ).id

    bottom_position = data.geom_xpos[
        bottom_id
    ]

    bottom_size = model.geom_size[
        bottom_id
    ]

    # 检查水果是否接触正确收纳框底板
    bottom_contact = False

    for contact in data.contact[:data.ncon]:

        g1 = int(contact.geom1)
        g2 = int(contact.geom2)

        b1 = model.geom_bodyid[g1]
        b2 = model.geom_bodyid[g2]

        if (
            (g1 == bottom_id and b2 == body_id)
            or
            (g2 == bottom_id and b1 == body_id)
        ):
            bottom_contact = True
            break

    # 获取水果的水平边界
    bounds_min = np.full(2, np.inf)
    bounds_max = np.full(2, -np.inf)

    for gid in range(model.ngeom):

        if model.geom_bodyid[gid] != body_id:
            continue

        # 忽略装饰性几何体
        if (
            model.geom_contype[gid] == 0
            and model.geom_conaffinity[gid] == 0
        ):
            continue

        center = data.geom_xpos[gid]
        size = model.geom_size[gid]

        R = data.geom_xmat[
            gid
        ].reshape(3, 3)

        geom_type = model.geom_type[gid]

        if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:

            extent = np.full(2, size[0])

        elif geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:

            extent = np.sqrt(
                np.sum(
                    (R[:2, :] * size)**2,
                    axis=1
                )
            )

        elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:

            extent = (
                size[0]
                + np.abs(R[:2, 2]) * size[1]
            )

        else:

            raise ValueError(
                "Unsupported fruit geometry"
            )

        bounds_min = np.minimum(
            bounds_min,
            center[:2] - extent
        )

        bounds_max = np.maximum(
            bounds_max,
            center[:2] + extent
        )

    # 收纳框内边界，扣除5mm侧壁厚度
    inner_min = (
        bottom_position[:2]
        - bottom_size[:2]
        + 0.005
    )

    inner_max = (
        bottom_position[:2]
        + bottom_size[:2]
        - 0.005
    )

    inside = (
        np.all(bounds_min >= inner_min)
        and
        np.all(bounds_max <= inner_max)
    )

    print("\n===== Sorting Verification =====")

    print("Object:", object_name)
    print("Target bin:", bin_name)
    print("Final position:", position)
    print("Entire fruit inside bin:", inside)
    print("Bottom contact:", bottom_contact)

    return bool(inside and bottom_contact)


# =========================
# 自动分类任务
# =========================

with mujoco.viewer.launch_passive(
    model, data
) as viewer:

    planner = MotionPlanner(
        robot, ik, viewer
    )

    grasp = GraspController(
        robot, planner
    )

    planner.wait(2.0)

    results = {}

    start_time = data.time

    for object_name in fruit_names:

        fruit_type = object_name.split("_")[0]

        print("\n" + "=" * 50)
        print("Sorting:", object_name)
        print("=" * 50)

        fruit_start_time = data.time

        # 抓取水果
        pick_success = grasp.pick(
            object_name
        )

        if not pick_success:

            results[object_name] = False

            print("Pick failed:", object_name)
            print("Stopping test for debugging")

            break

        # 放入对应收纳框
        bin_position = FRUIT_BIN_MAP[
            fruit_type
        ]

        place_success = grasp.place(
            bin_position
        )

        if not place_success:

            results[object_name] = False

            print("Place motion failed")
            break

        planner.wait(2.0)

        # 验证是否放置成功
        success = verify_sorting(
            object_name,
            fruit_type
        )

        results[object_name] = success

        elapsed = (
            data.time - fruit_start_time
        )

        print(
            f"{object_name}: "
            f"success={success}, "
            f"time={elapsed:.2f}s"
        )

        if not success:
            break

        # 返回初始姿态
        planner.move_joints(
            home_q,
            duration=3.0
        )

    # =========================
    # 最终统计
    # =========================

    total_time = data.time - start_time

    success_count = sum(
        results.values()
    )

    task_success = (
        success_count == len(fruit_names)
    )

    print("\n===== FINAL RESULT =====")

    for name in fruit_names:

        print(
            name,
            results.get(name, "Not attempted")
        )

    print(
        f"Sorted fruits: "
        f"{success_count}/{len(fruit_names)}"
    )

    print("Task success:", task_success)

    print(
        f"Simulation time: "
        f"{total_time:.2f}s"
    )

    while viewer.is_running():

        planner.step()