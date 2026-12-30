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
    add_random_fruit_scene,
    RANDOM_BIN_MAP
)

from scene_randomizer import SceneRandomizer
from placement_planner import PlacementPlanner
from task_planner import TaskPlanner

from robot_controller import RobotController
from inverse_kinematics import InverseKinematics
from motion_planner import MotionPlanner
from grasp_controller import GraspController


# =========================
# 初始化
# =========================

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42

randomizer = SceneRandomizer(seed)

fruits = randomizer.generate(10)

model, data = build_robot(
    scene_builder=lambda spec:
        add_random_fruit_scene(spec, fruits)
)

robot = RobotController(model, data)

ik = InverseKinematics(model)

home_q = robot.get_joint_positions()

fruit_names = [
    fruit["name"]
    for fruit in fruits
]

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

    task = TaskPlanner(
        robot, fruits
    )

    placement = PlacementPlanner(
        RANDOM_BIN_MAP
    )

    planner.wait(2.0)

    start_time = data.time

    results = {}

    while not task.is_finished():

        object_name = task.select_target()

        if object_name is None:
            break

        fruit_type = (
            task.fruits[object_name]["type"]
        )

        print("\n" + "=" * 50)

        print("Target:", object_name)

        print(
            "Remaining:",
            len(task.pending)
        )

        print("=" * 50)

        # 1. 抓取
        pick_success = grasp.pick(
            object_name
        )

        if not pick_success:

            task.mark_failure(object_name)

            results[object_name] = False

            print("Pick failed. Stopping test.")

            break

        # 2. 香蕉放置方向调整
        if fruit_type == "banana":

            aligned = (
                grasp.align_banana_for_placement(
                    object_name
                )
            )

            if not aligned:

                task.mark_failure(object_name)

                results[object_name] = False

                print("Banana alignment failed")

                break

        # 3. 获取放置位置
        bin_position = (
            placement.get_next_position(
                fruit_type
            )
        )

        print("Placement slot:", bin_position)

        # 4. 放置
        place_success = grasp.place(
            bin_position,
            fruit_type=fruit_type,
            object_name=object_name
        )

        if not place_success:

            task.mark_failure(object_name)

            results[object_name] = False

            print("Place failed")

            break

        planner.wait(2.0)

        # 5. 验证分类结果
        success = verify_sorting(
            object_name,
            fruit_type
        )

        results[object_name] = success

        if success:

            task.mark_success(
                object_name
            )

            placement.confirm_placement(
                fruit_type
            )

        else:

            task.mark_failure(
                object_name
            )

            print("Verification failed")

            break

        print(
            "Completed:",
            len(task.completed),
            "/ 10"
        )

    # =========================
    # 最终验证
    # =========================

    planner.wait(2.0)

    final_results = {}

    for fruit in fruits:

        name = fruit["name"]

        final_results[name] = verify_sorting(
            name,
            fruit["type"]
        )

    success_count = sum(
        final_results.values()
    )

    elapsed = data.time - start_time

    print("\n===== FINAL RESULT =====")

    print("Seed:", seed)

    print(
        "First target:",
        task.first_target
    )

    for name, success in final_results.items():

        print(name, success)

    print(
        f"Sorted fruits: "
        f"{success_count}/10"
    )

    print(
        "Task success:",
        success_count == 10
    )

    print(
        f"Simulation time: "
        f"{elapsed:.2f} s"
    )

    while viewer.is_running():

        planner.step()