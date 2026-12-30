import sys
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import argparse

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
from robot_controller import RobotController
from inverse_kinematics import InverseKinematics
from motion_planner import MotionPlanner
from grasp_controller import GraspController
from placement_planner import PlacementPlanner

from camera import RGBDCamera
from perception import FruitPerception
from sorting_evaluator import verify_sorting

parser = argparse.ArgumentParser()

parser.add_argument(
    "--seed",
    type=int,
    default=42
)

parser.add_argument(
    "--fruit",
    choices=["apple", "orange", "banana"],
    default="apple"
)

args = parser.parse_args()

seed = args.seed
target_type = args.fruit

fruits = SceneRandomizer(seed).generate(10)

model, data = build_robot(
    scene_builder=lambda spec:
        add_random_fruit_scene(spec, fruits)
)

robot = RobotController(model, data)

ik = InverseKinematics(model)

observation_q = np.deg2rad([
    90, -90, 90, -90, -90, 0
])

camera = RGBDCamera(model, data)

perception = FruitPerception(camera)

placement = PlacementPlanner(
    RANDOM_BIN_MAP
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

    try:

        planner.wait(2.0)

        # =========================
        # 1. 移动至观测姿态
        # =========================

        print("\n===== Observation =====")

        from collision_checker import CollisionChecker
        from rrt_connect import RRTConnect

        checker = CollisionChecker(robot)

        joint_limits = model.jnt_range[
            robot.joint_ids
        ].copy()

        rrt = RRTConnect(
            checker,
            joint_limits
        )

        path = rrt.plan(
            robot.get_joint_positions(),
            observation_q
        )

        if path is None:
            raise RuntimeError(
                "Observation path planning failed"
            )

        for q in path[1:]:

            planner.move_joints(
                q,
                duration=2.0
            )

        planner.wait(1.0)

        # =========================
        # 2. RGB-D视觉识别
        # =========================

        rgb, depth = camera.capture()

        detections, annotated, masks = (
            perception.detect(rgb, depth)
        )

        print(
            "Detected fruits:",
            len(detections)
        )

        targets = [
            d for d in detections
            if d["type"] == target_type
        ]

        if not targets:
            raise RuntimeError(
                f"No {target_type} detected"
            )

        # =========================
        # 3. 根据视觉位置选择目标
        # =========================

        tcp = robot.get_tcp_position()

        target = min(
            targets,
            key=lambda d: np.linalg.norm(
                d["position"] - tcp
            )
        )

        print("\n===== Selected Target =====")

        print("Type:", target["type"])

        print(
            "Vision position:",
            target["position"]
        )

        # =========================
        # 4. 仿真物体关联
        # 仅用于当前过渡版本的
        # 接触检测和碰撞模型
        # =========================

        candidates = [
            f["name"]
            for f in fruits
            if f["type"] == target_type
        ]

        mujoco.mj_forward(model, data)

        object_name = min(
            candidates,
            key=lambda name: np.linalg.norm(
                data.xpos[
                    model.body(name).id
                ][:2]
                - target["position"][:2]
            )
        )

        print(
            "Associated simulation object:",
            object_name
        )

        # =========================
        # 5. 视觉引导抓取
        # =========================

        pick_success = grasp.pick(
            object_name,
            detection=target
        )

        print(
            "\nVision pick success:",
            pick_success
        )

        # =========================
        # 6. 放置
        # =========================

        place_success = False

        if pick_success:

            alignment_success = True

            # 香蕉需要调整放置方向
            if target_type == "banana":

                alignment_success = (
                    grasp.align_banana_for_placement(
                        object_name
                    )
                )

                print(
                    "Banana alignment success:",
                    alignment_success
                )

            if alignment_success:

                bin_position = (
                    placement.get_next_position(
                        target_type
                    )
                )

                place_success = grasp.place(
                    bin_position,
                    fruit_type=target_type,
                    object_name=object_name
                )

        print(
            "Vision place motion success:",
            place_success
        )

        sorting_success = False

        if place_success:

            planner.wait(2.0)

            sorting_success = verify_sorting(
                model,
                data,
                object_name,
                target_type
            )

        print("\n===== FINAL RESULT =====")

        print("Perception mode: Vision")
        print("Fruit type:", target_type)
        print("Pick success:", pick_success)
        print("Place motion success:", place_success)
        print("Sorting success:", sorting_success)

        while viewer.is_running():
            planner.step()

    finally:

        camera.close()