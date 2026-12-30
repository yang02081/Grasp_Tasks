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
    add_task1_scene,
    BIN_POSITION,
    BIN_WIDTH,
    BIN_LENGTH,
    BIN_BOTTOM_THICKNESS,
    BIN_WALL_THICKNESS,
    TABLE_HEIGHT,
    APPLE_RADIUS
)

from robot_controller import RobotController
from inverse_kinematics import InverseKinematics
from motion_planner import MotionPlanner
from grasp_controller import GraspController


# 1. 加载完整场景
model, data = build_robot(
    scene_builder=add_task1_scene
)

# 2. 初始化机器人控制模块
robot = RobotController(model, data)

ik = InverseKinematics(model)

home_q = robot.get_joint_positions()

apple_id = model.body("apple_0").id


def verify_placement():

    mujoco.mj_forward(model, data)

    position = data.xpos[apple_id].copy()

    x, y, z = position

    bin_x, bin_y = BIN_POSITION

    # 检查苹果是否完整位于框内
    margin_x = (
        BIN_LENGTH / 2
        - BIN_WALL_THICKNESS
        - APPLE_RADIUS
    )

    margin_y = (
        BIN_WIDTH / 2
        - BIN_WALL_THICKNESS
        - APPLE_RADIUS
    )

    inside_x = (
        abs(x - bin_x) < margin_x
    )

    inside_y = (
        abs(y - bin_y) < margin_y
    )

    expected_z = (
        TABLE_HEIGHT
        + BIN_BOTTOM_THICKNESS
        + APPLE_RADIUS
    )

    inside_z = (
        abs(z - expected_z) < 0.015
    )

    # 确认苹果与收纳框底板接触
    apple_geom = model.geom(
        "apple_0_geom"
    ).id

    bottom_geom = model.geom(
        "apple_bin_bottom"
    ).id

    bottom_contact = any(
        {int(c.geom1), int(c.geom2)}
        == {apple_geom, bottom_geom}
        for c in data.contact[:data.ncon]
    )

    print("\n===== Placement Verification =====")

    print("Final apple position:", position)

    print("Inside X:", inside_x)
    print("Inside Y:", inside_y)
    print("Inside Z:", inside_z)
    print("Bottom contact:", bottom_contact)

    return (
        inside_x
        and inside_y
        and inside_z
        and bottom_contact
    )


with mujoco.viewer.launch_passive(
    model, data
) as viewer:

    planner = MotionPlanner(
        robot, ik, viewer
    )

    grasp = GraspController(
        robot, planner
    )

    # 等待苹果稳定
    planner.wait(2.0)

    # 记录仿真开始时间
    start_time = data.time

    # 执行抓取
    pick_success = grasp.pick("apple_0")

    task_success = False

    if pick_success:

        place_success = grasp.place(
            BIN_POSITION
        )

        if place_success:

            planner.wait(2.0)

            task_success = verify_placement()

            if task_success:

                print("\nReturning home")

                planner.move_joints(
                    home_q,
                    duration=3.0
                )

    elapsed_time = data.time - start_time

    print("\n===== Task Result =====")

    print("Pick success:", pick_success)

    print("Task success:", task_success)

    print(
        f"Simulation time: "
        f"{elapsed_time:.2f} s"
    )

    while viewer.is_running():

        planner.step()