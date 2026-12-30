import sys
import json
import time
import argparse
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer
import numpy as np
from contextlib import nullcontext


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
from perception_manager import PerceptionManager
from vision_task_planner import VisionTaskPlanner

from sorting_evaluator import verify_sorting


# =========================
# 命令行参数
# =========================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--seed",
    type=int,
    default=42
)

parser.add_argument(
    "--headless",
    action="store_true",
    help="Run without interactive viewer"
)

args = parser.parse_args()

seed = args.seed


# =========================
# 初始化仿真环境
# =========================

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

perception_manager = PerceptionManager(
    model,
    data,
    camera=camera,
    perception=perception
)

placement = PlacementPlanner(
    RANDOM_BIN_MAP
)

task = VisionTaskPlanner(robot)

results = {}

grasp_order = []

first_target = None

failure_reason = None


# =========================
# 实验输出目录
# =========================

output_dir = (
    ROOT
    / "results"
    / "vision_sorting"
    / f"seed_{seed}"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# =========================
# 仿真物体关联
# =========================
def snapshot_fruit_positions():

    mujoco.mj_forward(model, data)

    return {
        fruit["name"]:
            data.xpos[
                model.body(fruit["name"]).id
            ].copy()

        for fruit in fruits
    }


def diagnose_displacement(
    before,
    target_name,
    stage,
    threshold=0.005
):

    after = snapshot_fruit_positions()

    for name in before:

        if name == target_name:
            continue

        delta = after[name] - before[name]

        displacement = np.linalg.norm(delta)

        if displacement > threshold:

            print(
                f"[WARNING] Non-target fruit moved"
            )

            print("Stage:", stage)
            print("Fruit:", name)
            print("Before:", before[name])
            print("After:", after[name])

            print(
                "Displacement:",
                round(displacement * 1000, 2),
                "mm"
            )

def associate_object(detection):

    """
    过渡版本：
    将视觉检测结果关联到MuJoCo物体ID。

    仅用于物理接触验证、
    碰撞模型及最终评价。
    """

    mujoco.mj_forward(model, data)

    candidates = [

        fruit["name"]

        for fruit in fruits

        if (
            fruit["type"] == detection["type"]
            and
            fruit["name"] not in task.completed
        )
    ]

    if not candidates:

        return None

    distances = []

    for name in candidates:

        body_id = model.body(name).id

        actual_position = data.xpos[
            body_id
        ]

        distance = np.linalg.norm(
            actual_position[:2]
            - detection["position"][:2]
        )

        distances.append(distance)

    index = int(np.argmin(distances))

    # 防止错误关联
    if distances[index] > 0.05:

        print("Object association failed")

        return None

    return candidates[index]


# =========================
# 主任务流程
# =========================

viewer_context = (
    nullcontext(None)
    if args.headless
    else mujoco.viewer.launch_passive(model, data)
)

with viewer_context as viewer:

    planner = MotionPlanner(
        robot,
        ik,
        viewer
    )

    grasp = GraspController(
        robot,
        planner
    )

    try:

        planner.wait(2.0)

        # ==================================
        # Save initial simulation state
        # ==================================

        mujoco.mj_forward(model, data)

        state_spec = mujoco.mjtState.mjSTATE_INTEGRATION

        state = np.zeros(
            mujoco.mj_stateSize(model, state_spec),
            dtype=np.float64
        )

        mujoco.mj_getState(
            model,
            data,
            state,
            state_spec
        )

        np.savez_compressed(
            output_dir / "initial_state.npz",
            state=state,
            state_spec=int(state_spec),
            seed=seed,
            nq=model.nq,
            nv=model.nv,
            nu=model.nu
        )

        print("Initial simulation state saved")

        # ==================================
        # Save initial fruit configuration
        # ==================================

        def json_converter(obj):

            if isinstance(obj, np.ndarray):
                return obj.tolist()

            if isinstance(obj, np.generic):
                return obj.item()

            raise TypeError(
                f"Unsupported type: {type(obj)}"
            )

        with open(
            output_dir / "initial_fruits.json",
            "w"
        ) as f:

            json.dump(
                fruits,
                f,
                indent=4,
                default=json_converter
            )

        print("Initial fruit configuration saved")

        start_time = float(data.time)

        wall_start = time.perf_counter()

        while not task.is_finished(10):

            cycle = len(task.completed) + 1

            print("\n" + "=" * 60)

            print(
                f"VISION SORTING CYCLE "
                f"{cycle}/10"
            )

            print("=" * 60)

            fruit_start = float(data.time)

            # =====================
            # 1. 返回观测姿态
            # =====================

            print("\n[1] Observation pose")

            if not planner.move_to_joint_pose(
                observation_q
            ):

                failure_reason = (
                    "Observation motion failed"
                )

                break

            planner.wait(0.5)

            # =====================
            # 2. 获取RGB-D图像
            # =====================

            print("\n[2] RGB-D perception")

            rgb, depth = camera.capture()

            detections, annotated, masks = (
                perception.detect(rgb, depth)
            )

            print(
                "Detected fruits:",
                len(detections)
            )

            cv2.imwrite(
                str(
                    output_dir
                    / f"cycle_{cycle:02d}_detection.png"
                ),
                annotated
            )

            if not detections:

                failure_reason = (
                    "No remaining fruit detected"
                )

                break

            # =====================
            # 3. 自主目标选择
            # =====================

            target = task.select_target(
                detections
            )

            fruit_type = target["type"]

            object_name = associate_object(
                target
            )

            if object_name is None:

                failure_reason = (
                    "Object association failed"
                )

                break

            if first_target is None:

                first_target = object_name

                first_target_info = {

                    "seed": seed,

                    "object_name": object_name,

                    "fruit_type": target["type"],

                    "vision_position": np.asarray(
                        target["position"]
                    ).tolist(),

                    "vision_yaw": float(
                        target["yaw"]
                    ),

                    "simulation_time": float(
                        data.time
                    )
                }

                with open(
                    output_dir / "first_target.json",
                    "w"
                ) as f:

                    json.dump(
                        first_target_info,
                        f,
                        indent=4
                    )

                print("First target saved:", object_name)

            grasp_order.append(object_name)

            print("Selected target:", object_name)

            # =====================
            # 4. 视觉引导抓取
            # =====================

            print("\n[3] Vision-guided pick")

            before_pick = snapshot_fruit_positions()

            pick_success = grasp.pick(
                object_name,
                detection=target
            )

            diagnose_displacement(
                before_pick,
                object_name,
                "Pick"
            )

            if not pick_success:

                results[object_name] = False

                failure_reason = "Pick failed"

                break

            # =====================
            # 5. 香蕉放置方向调整
            # =====================

            if fruit_type == "banana":

                aligned = (
                    grasp.align_banana_for_placement(
                        object_name
                    )
                )

                if not aligned:

                    results[object_name] = False

                    failure_reason = (
                        "Banana alignment failed"
                    )

                    break

            # =====================
            # 6. 分配收纳位置
            # =====================

            bin_position = (
                placement.get_next_position(
                    fruit_type
                )
            )

            print(
                "Placement slot:",
                bin_position
            )

            # =====================
            # 7. 运输及放置
            # =====================

            print("\n[4] Place")

            before_place = snapshot_fruit_positions()

            place_success = grasp.place(
                bin_position,
                fruit_type=fruit_type,
                object_name=object_name
            )

            diagnose_displacement(
                before_place,
                object_name,
                "Place"
            )

            if not place_success:

                results[object_name] = False

                failure_reason = "Place failed"

                break

            planner.wait(2.0)

            # =====================
            # 8. 分类验证
            # =====================

            success = verify_sorting(
                model,
                data,
                object_name,
                fruit_type
            )

            results[object_name] = bool(success)

            if not success:

                failure_reason = (
                    "Sorting verification failed"
                )

                break

            task.mark_success(
                object_name
            )

            placement.confirm_placement(
                fruit_type
            )

            elapsed = data.time - fruit_start

            print(
                f"Cycle time: {elapsed:.2f} s"
            )

            print(
                "Completed:",
                len(task.completed),
                "/ 10"
            )

        # =====================
        # 最终完整任务验证
        # =====================

        planner.wait(2.0)

        final_results = {}

        for fruit in fruits:

            name = fruit["name"]

            success = verify_sorting(
                model,
                data,
                name,
                fruit["type"]
            )

            final_results[name] = bool(success)

        success_count = sum(
            final_results.values()
        )

        elapsed = float(
            data.time - start_time
        )

        wall_elapsed = (
            time.perf_counter() - wall_start
        )

        task_success = (
            success_count == 10
        )

        print("\n===== FINAL RESULT =====")

        print("Perception mode: Vision")

        print("Seed:", seed)

        print("First target:", first_target)

        print("Grasp order:", grasp_order)

        for name, success in final_results.items():

            print(name, success)

        print(
            f"Sorted fruits: "
            f"{success_count}/10"
        )

        print("Task success:", task_success)

        print(
            f"Simulation time: "
            f"{elapsed:.2f} s"
        )

        print(
            f"Wall-clock time: "
            f"{wall_elapsed:.2f} s"
        )

        print(
            "Failure reason:",
            failure_reason
        )

        # =====================
        # 保存实验结果
        # =====================

        report = {

            "mode": "vision",

            "seed": seed,

            "first_target": first_target,

            "grasp_order": grasp_order,

            "results": final_results,

            "sorted_count": success_count,

            "task_success": task_success,

            "simulation_time": elapsed,

            "wall_clock_time": wall_elapsed,

            "failure_reason": failure_reason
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

        print(
            "Result saved:",
            output_dir / "result.json"
        )

        while viewer is not None and viewer.is_running():
            planner.step()

    finally:

        camera.close()