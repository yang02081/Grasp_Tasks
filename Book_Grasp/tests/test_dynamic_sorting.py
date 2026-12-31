import sys
import json
import argparse

from pathlib import Path
from contextlib import nullcontext

import cv2
import mujoco
import mujoco.viewer
import numpy as np

import time


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "src")
)

from build_robot import build_robot
from build_scene import add_random_fruit_scene

from robot_controller import RobotController
from inverse_kinematics import InverseKinematics
from motion_planner import MotionPlanner
from grasp_planner import GraspPlanner

from camera import RGBDCamera
from perception import FruitPerception

from state_manager import StateManager
from disturbance_manager import DisturbanceManager

from target_tracker import TargetTracker
from motion_monitor import MotionMonitor

from vision_task_planner import VisionTaskPlanner
from grasp_controller import GraspController
from dynamic_grasp_controller import DynamicGraspController

from placement_planner import PlacementPlanner

from sorting_evaluator import verify_sorting

from build_scene import RANDOM_BIN_MAP


# ==========================
# 1. 命令行参数
# ==========================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--seed",
    type=int,
    default=42
)

parser.add_argument(
    "--headless",
    action="store_true"
)

parser.add_argument(
    "--no-disturbance",
    action="store_true"
)

args = parser.parse_args()

if args.no_disturbance:

    parser.error(
        "Task 2 requires a disturbance. "
        "Do not use --no-disturbance."
    )

seed = args.seed


# ==========================
# 2. 恢复Task 1场景
# ==========================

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

manager.restore_state(
    model,
    data,
    seed
)


# ==========================
# 3. 初始化模块
# ==========================

camera = RGBDCamera(model, data)

perception = FruitPerception(camera)

task = VisionTaskPlanner(robot)

grasp_planner = GraspPlanner(robot)

tracker = TargetTracker(
    movement_threshold=0.010,
    max_match_distance=0.080
)

monitor = MotionMonitor(
    camera,
    perception,
    tracker,
    observation_interval=0.1,
    max_tracking_failures=3
)

disturbance = DisturbanceManager(
    model,
    data,
    seed=10000 + seed,
    displacement=0.05
)

observation_q = np.deg2rad([
    90, -90, 90, -90, -90, 0
])


# ==========================
# 4. 实验输出目录
# ==========================

experiment_name = (
    "static"
    if args.no_disturbance
    else "dynamic"
)

output_dir = (
    ROOT
    / "results"
    / "dynamic_sorting"
    / f"seed_{seed}"
    / experiment_name
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================
# 5. 独立环境扰动接口
# ==========================

motion_start_time = None


def environment_callback(current_time):

    if args.no_disturbance:
        return

    if motion_start_time is None:
        return

    if disturbance.triggered:
        return

    elapsed = (
        current_time
        - motion_start_time
    )

    # 运动开始后0.3秒施加扰动
    if elapsed >= 0.3:

        disturbance.apply_disturbance(
            object_name,
            fruits
        )


# ==========================
# 6. Viewer设置
# ==========================

viewer_context = (

    nullcontext(None)

    if args.headless

    else mujoco.viewer.launch_passive(
        model,
        data
    )
)

def associate_object(detection, completed_objects):

    """
    将视觉检测结果与MuJoCo水果对象关联。

    真实仿真位置仅用于确定对象身份，
    不作为抓取位置输入。
    """

    fruit_type = detection["type"]

    vision_position = np.asarray(
        detection["position"]
    )

    mujoco.mj_forward(model, data)

    best_name = None

    best_distance = np.inf

    for fruit in fruits:

        name = fruit["name"]

        if name in completed_objects:
            continue

        if fruit["type"] != fruit_type:
            continue

        body_id = model.body(name).id

        actual_position = (
            data.xpos[body_id].copy()
        )

        distance = np.linalg.norm(

            actual_position[:2]

            - vision_position[:2]
        )

        if distance < best_distance:

            best_distance = distance

            best_name = name

    # 最大允许关联距离：50 mm
    if best_distance > 0.05:

        return None

    return best_name

with viewer_context as viewer:

    planner = MotionPlanner(
        robot,
        ik,
        viewer
    )

    grasp_controller = GraspController(
        robot,
        planner
    )

    placement_planner = PlacementPlanner(RANDOM_BIN_MAP)

    # ==========================
    # 完整分类任务状态
    # ==========================

    completed_objects = set()

    grasp_order = []

    sorting_results = []

    failure_reason = None

    dynamic_controller = DynamicGraspController(
        robot=robot,
        planner=planner,
        camera=camera,
        perception=perception,
        tracker=tracker,
        grasp_planner=grasp_planner,
        grasp_controller=grasp_controller
    )

    try:

        # ==========================
        # 完整任务计时
        # ==========================

        task_start_sim_time = float(
            data.time
        )

        task_start_wall_time = (
            time.perf_counter()
        )

        # ==========================
        # 7. 初始视觉观测
        # ==========================

        print("\n===== INITIAL OBSERVATION =====")

        if not planner.move_to_joint_pose(
            observation_q
        ):

            raise RuntimeError(
                "Observation pose motion failed"
            )

        planner.wait(0.5)

        rgb, depth = camera.capture()

        detections, annotated, _ = (
            perception.detect(
                rgb,
                depth
            )
        )

        cv2.imwrite(
            str(
                output_dir
                / "initial_detection.png"
            ),
            annotated
        )

        print(
            "Detected fruits:",
            len(detections)
        )

        target = task.select_target(
            detections
        )

        if target is None:

            raise RuntimeError(
                "No target selected"
            )

        # 验证首个视觉目标与Task 1一致
        selected_name = associate_object(
            target,
            completed_objects
        )

        print("\n===== FIRST TARGET VERIFICATION =====")

        print(
            "Task 1 first target:",
            object_name
        )

        print(
            "Task 2 selected target:",
            selected_name
        )

        if selected_name != object_name:

            raise RuntimeError(
                "Task 2 first target does not "
                "match Task 1"
            )

        first_target_match = True

        grasp_order.append(
            selected_name
        )

        tracker.initialize(
            detections,
            target
        )

        # ==========================
        # 8. 生成原始抓取位姿
        # ==========================

        grasp_position, grasp_rotation = (
            grasp_planner.plan_from_detection(
                target
            )
        )

        pregrasp_position = (
            grasp_position.copy()
        )

        pregrasp_position[2] = 0.30

        print(
            "Original grasp position:",
            grasp_position
        )

        print(
            "Original pre-grasp position:",
            pregrasp_position
        )

        # ==========================
        # 9. 执行动态预抓取运动
        # ==========================

        print("\n===== MONITORED PRE-GRASP =====")

        monitor.reset()

        motion_start_time = float(
            data.time
        )

        motion_result = (
            planner.move_rrt_monitored(
                pregrasp_position,
                grasp_rotation,
                monitor=monitor,
                environment_callback=environment_callback
            )
        )

        print("\n===== MOTION DEBUG =====")

        print("Motion result:", motion_result)

        print(
            "Monitor update count:",
            len(monitor.history)
        )

        print(
            "Last tracking result:",
            monitor.last_tracking_result
        )

        print(
            "Current TCP:",
            robot.get_tcp_position()
        )

        print(
            "Target TCP:",
            pregrasp_position
        )

        print(
            "TCP position error (mm):",
            np.linalg.norm(
                robot.get_tcp_position()
                - pregrasp_position
            ) * 1000
        )

        # ==========================
        # 10. 停止效果检查
        # ==========================

        if motion_result["interrupted"]:

            q_at_interrupt = (
                robot.get_joint_positions().copy()
            )

            tcp_at_interrupt = (
                robot.get_tcp_position().copy()
            )

            planner.wait(0.5)

            q_after_hold = (
                robot.get_joint_positions().copy()
            )

            tcp_after_hold = (
                robot.get_tcp_position().copy()
            )

            stopping_joint_motion = np.max(

                np.abs(
                    q_after_hold - q_at_interrupt
                )
            )

            stopping_tcp_motion = np.linalg.norm(

                tcp_after_hold

                - tcp_at_interrupt
            )

            stopping_speed = np.max(

                np.abs(
                    robot.get_joint_velocities()
                )
            )

        else:

            stopping_joint_motion = None

            stopping_tcp_motion = None

            stopping_speed = None


        # ==========================
        # 11. 保存停止后的视觉图像
        # ==========================

        rgb_after, depth_after = (
            camera.capture()
        )

        _, annotated_after, _ = (
            perception.detect(
                rgb_after,
                depth_after
            )
        )

        cv2.imwrite(
            str(
                output_dir
                / "final_detection.png"
            ),
            annotated_after
        )

        # ==========================
        # 11.1 动态抓取恢复
        # ==========================

        recovery_result = None

        placement_success = False

        sorting_success = False

        if (
            not args.no_disturbance

            and motion_result["interrupted"]

            and monitor.interrupt_reason
                == "Target displacement detected"
        ):

            recovery_result = (
                dynamic_controller.recover_and_pick(
                    object_name,
                    monitor
                )
            )

            # 保存重新观测时的视觉图像
            if (
                dynamic_controller.last_annotated_image
                is not None
            ):

                cv2.imwrite(

                    str(
                        output_dir
                        / "reacquired_detection.png"
                    ),

                    dynamic_controller.last_annotated_image
                )

            # ==========================
            # 11.2 抓取成功后执行分类
            # ==========================

            if recovery_result["grasp_success"]:

                fruit_type = target["type"]

                print("\n===== DYNAMIC PLACEMENT =====")

                print("Fruit:", object_name)

                print("Fruit type:", fruit_type)

                # 香蕉放置姿态调整
                banana_alignment_success = True

                if fruit_type == "banana":

                    alignment_result = (
                        grasp_controller
                        .align_banana_for_placement(
                            object_name
                        )
                    )

                    if alignment_result is not None:

                        banana_alignment_success = (
                            bool(alignment_result)
                        )

                if banana_alignment_success:

                    bin_position = (
                        placement_planner.get_next_position(
                            fruit_type
                        )
                    )

                    print(
                        "Placement target:",
                        bin_position
                    )

                    placement_success = bool(

                        grasp_controller.place(

                            bin_position,

                            fruit_type=fruit_type,

                            object_name=object_name
                        )
                    )

                    if placement_success:

                        planner.wait(2.0)

                        sorting_success = bool(

                            verify_sorting(

                                model,

                                data,

                                object_name,

                                fruit_type
                            )
                        )

                        if sorting_success:

                            placement_planner.confirm_placement(
                                fruit_type
                            )

                print(
                    "Placement success:",
                    placement_success
                )

                print(
                    "Sorting verification success:",
                    sorting_success
                )

        # ==========================
        # 11.3 记录首个动态水果结果
        # ==========================

        first_object_success = bool(

            disturbance.triggered

            and motion_result["interrupted"]

            and monitor.interrupt_reason
                == "Target displacement detected"

            and recovery_result is not None

            and recovery_result.get(
                "reacquisition_success",
                False
            )

            and recovery_result.get(
                "grasp_success",
                False
            )

            and placement_success

            and sorting_success
        )

        sorting_results.append({

            "cycle": 1,

            "object_name": object_name,

            "fruit_type": target["type"],

            "mode": "dynamic",

            "success": first_object_success
        })

        if first_object_success:

            completed_objects.add(
                object_name
            )

            task.mark_success(
                object_name
            )

            print(
                "\nFirst dynamic fruit "
                "successfully sorted"
            )

        else:

            failure_reason = (
                "First dynamic fruit sorting failed"
            )

        print(
            f"Sorted fruits: "
            f"{len(completed_objects)}/10"
        )

        # ==========================
        # 11.4 剩余水果正常分类
        # ==========================

        for cycle in range(2, 11):

            if failure_reason is not None:
                break

            print(
                f"\n{'=' * 50}"
            )

            print(
                f"SORTING CYCLE {cycle}/10"
            )

            print(
                f"{'=' * 50}"
            )

            cycle_start_sim_time = float(
                data.time
            )

            cycle_start_wall_time = (
                time.perf_counter()
            )

            # ==========================
            # A. 返回观测姿态
            # ==========================

            observation_success = (
                planner.move_to_joint_pose(
                    observation_q
                )
            )

            if not observation_success:

                failure_reason = (
                    f"Cycle {cycle}: "
                    "Observation motion failed"
                )

                break

            planner.wait(0.5)

            # ==========================
            # B. RGB-D视觉识别
            # ==========================

            rgb_cycle, depth_cycle = (
                camera.capture()
            )

            detections_cycle, annotated_cycle, _ = (
                perception.detect(

                    rgb_cycle,

                    depth_cycle
                )
            )

            cv2.imwrite(

                str(
                    output_dir
                    / f"cycle_{cycle:02d}_detection.png"
                ),

                annotated_cycle
            )

            print(
                "Detected fruits:",
                len(detections_cycle)
            )

            print(
                "Expected remaining fruits:",
                10 - len(completed_objects)
            )

            # ==========================
            # C. 自主选择下一个目标
            # ==========================

            if not detections_cycle:

                failure_reason = (
                    f"Cycle {cycle}: "
                    "No remaining fruit detected"
                )

                break

            next_target = task.select_target(
                detections_cycle
            )

            if next_target is None:

                failure_reason = (
                    f"Cycle {cycle}: "
                    "Target selection failed"
                )

                break

            next_object_name = associate_object(

                next_target,

                completed_objects
            )

            if next_object_name is None:

                failure_reason = (
                    f"Cycle {cycle}: "
                    "Object association failed"
                )

                break

            fruit_type = next_target["type"]

            grasp_order.append(
                next_object_name
            )

            print(
                "Selected fruit:",
                next_object_name
            )

            print(
                "Vision position:",
                next_target["position"]
            )

            cycle_result = {

                "cycle": cycle,

                "object_name":
                    next_object_name,

                "fruit_type":
                    fruit_type,

                "mode":
                    "normal",

                "vision_position":

                    np.asarray(
                        next_target["position"]
                    ).tolist(),

                "grasp_success": False,

                "placement_success": False,

                "sorting_success": False,

                "success": False
            }

            sorting_results.append(
                cycle_result
            )

            # ==========================
            # D. 正常视觉抓取
            # ==========================

            grasp_success = bool(

                grasp_controller.pick(

                    next_object_name,

                    detection=next_target
                )
            )

            cycle_result["grasp_success"] = (
                grasp_success
            )

            if not grasp_success:

                failure_reason = (
                    f"Cycle {cycle}: "
                    f"Grasp failed for "
                    f"{next_object_name}"
                )

                break

            # ==========================
            # E. 香蕉放置方向调整
            # ==========================

            if fruit_type == "banana":

                alignment_result = (

                    grasp_controller
                    .align_banana_for_placement(
                        next_object_name
                    )
                )

                if (
                    alignment_result is not None
                    and not bool(alignment_result)
                ):

                    failure_reason = (
                        f"Cycle {cycle}: "
                        "Banana alignment failed"
                    )

                    break

            # ==========================
            # F. 获取空闲放置位置
            # ==========================

            next_bin_position = (

                placement_planner.get_next_position(
                    fruit_type
                )
            )

            print(
                "Placement position:",
                next_bin_position
            )

            # ==========================
            # G. 执行放置
            # ==========================

            next_placement_success = bool(

                grasp_controller.place(

                    next_bin_position,

                    fruit_type=fruit_type,

                    object_name=next_object_name
                )
            )

            cycle_result["placement_success"] = (
                next_placement_success
            )

            if not next_placement_success:

                failure_reason = (
                    f"Cycle {cycle}: "
                    f"Placement failed for "
                    f"{next_object_name}"
                )

                break

            planner.wait(2.0)

            # ==========================
            # H. 验证分类结果
            # ==========================

            next_sorting_success = bool(

                verify_sorting(

                    model,

                    data,

                    next_object_name,

                    fruit_type
                )
            )

            cycle_result["sorting_success"] = (
                next_sorting_success
            )

            if not next_sorting_success:

                failure_reason = (
                    f"Cycle {cycle}: "
                    f"Sorting verification failed "
                    f"for {next_object_name}"
                )

                break

            # ==========================
            # I. 更新任务状态
            # ==========================

            completed_objects.add(
                next_object_name
            )

            task.mark_success(
                next_object_name
            )

            placement_planner.confirm_placement(
                fruit_type
            )

            cycle_result["success"] = True

            cycle_result["simulation_time_s"] = (

                float(data.time)

                - cycle_start_sim_time
            )

            cycle_result["wall_clock_time_s"] = (

                time.perf_counter()

                - cycle_start_wall_time
            )

            print(
                f"Cycle {cycle} successful"
            )

            print(
                f"Sorted fruits: "
                f"{len(completed_objects)}/10"
            )

        # ==========================
        # 11.5 最终全局分类验证
        # ==========================

        print(
            "\n===== FINAL SORTING VERIFICATION ====="
        )

        planner.wait(2.0)

        mujoco.mj_forward(
            model,
            data
        )

        final_verification = {}

        sorted_count = 0

        for fruit in fruits:

            name = fruit["name"]

            fruit_type = fruit["type"]

            correct = bool(

                verify_sorting(

                    model,

                    data,

                    name,

                    fruit_type
                )
            )

            final_verification[name] = correct

            if correct:

                sorted_count += 1

            print(

                f"{name:15s}",

                "PASS" if correct else "FAIL"
            )

        if (
            sorted_count != 10
            and failure_reason is None
        ):

            failure_reason = (
                "Final global sorting "
                "verification failed"
            )

        task_success = bool(

            first_object_success

            and first_target_match

            and len(completed_objects) == 10

            and sorted_count == 10

            and failure_reason is None
        )

        # ==========================
        # 完整任务结束计时
        # ==========================

        simulation_time = (

            float(data.time)

            - task_start_sim_time
        )

        wall_clock_time = (

            time.perf_counter()

            - task_start_wall_time
        )

        print(
            "\n===== COMPLETE TASK RESULT ====="
        )

        print("Seed:", seed)

        print("First target:", object_name)

        print(
            "Grasp order:",
            grasp_order
        )

        print(
            "Completed objects:",
            len(completed_objects)
        )

        print(
            f"Final sorted count: "
            f"{sorted_count}/10"
        )

        print(
            "Task success:",
            task_success
        )

        print(
            f"Simulation time: "
            f"{simulation_time:.2f} s"
        )

        print(
            f"Wall-clock time: "
            f"{wall_clock_time:.2f} s"
        )

        print(
            "Failure reason:",
            failure_reason
        )

        # ==========================
        # 11.6 保存最终分类图像
        # ==========================

        rgb_sorted, depth_sorted = (
            camera.capture()
        )

        cv2.imwrite(

            str(
                output_dir
                / "final_sorting_rgb.png"
            ),

            cv2.cvtColor(
                rgb_sorted,
                cv2.COLOR_RGB2BGR
            )
        )

        # ==========================
        # 12. 计算实验指标
        # ==========================

        detection_latency = None

        estimated_displacement = None

        tracking_result = (
            monitor.last_tracking_result
        )

        if tracking_result is not None:

            estimated_displacement = (
                tracking_result.get(
                    "displacement_xy_mm"
                )
            )

        if (
            disturbance.record is not None
            and monitor.interrupt_time is not None
            and monitor.interrupt_reason
                == "Target displacement detected"
        ):

            detection_latency = (

                monitor.interrupt_time

                - disturbance.record[
                    "simulation_time"
                ]
            )

        # ==========================
        # 13. 判断成功
        # ==========================

        test_success = task_success


        print("\n===== FINAL RESULT =====")

        print("Seed:", seed)

        print("Expected target:", object_name)

        print(
            "Experiment:",
            experiment_name
        )

        print(
            "Disturbance applied:",
            disturbance.triggered
        )

        print(
            "Motion interrupted:",
            motion_result["interrupted"]
        )

        print(
            "Interrupt reason:",
            monitor.interrupt_reason
        )

        print(
            "Estimated displacement (mm):",
            estimated_displacement
        )

        print(
            "Detection latency (s):",
            detection_latency
        )

        print(
            "Stopping joint motion (deg):",
            None if stopping_joint_motion is None
            else np.rad2deg(stopping_joint_motion)
        )

        print(
            "Stopping TCP motion (mm):",
            None if stopping_tcp_motion is None
            else stopping_tcp_motion * 1000
        )

        print(
            "Maximum joint speed after hold (rad/s):",
            stopping_speed
        )

        print(
            "Target reacquisition success:",

            None if recovery_result is None

            else recovery_result[
                "reacquisition_success"
            ]
        )

        print(
            "Dynamic grasp success:",

            None if recovery_result is None

            else recovery_result["grasp_success"]
        )

        print(
            "Recovery failure reason:",

            None if recovery_result is None

            else recovery_result["failure_reason"]
        )

        print(
            "Recovery simulation time (s):",

            None if recovery_result is None

            else recovery_result.get(
                "recovery_sim_time_s"
            )
        )

        print(
            "Recovery wall-clock time (s):",

            None if recovery_result is None

            else recovery_result.get(
                "recovery_wall_time_s"
            )
        )

        print(
            "Placement success:",
            placement_success
        )

        print(
            "Sorting verification success:",
            sorting_success
        )

        print(
            "Test success:",
            test_success
        )


        # ==========================
        # 14. 保存实验结果
        # ==========================

        report = {

            "seed": seed,

            "target": object_name,

            "experiment": experiment_name,

            "disturbance_applied":
                disturbance.triggered,

            "disturbance_record":
                disturbance.record,

            "motion_interrupted":
                motion_result["interrupted"],

            "interrupt_reason":
                monitor.interrupt_reason,

            "estimated_displacement_mm":
                estimated_displacement,

            "detection_latency_s":
                detection_latency,

            "stopping_joint_motion_deg":

                None
                if stopping_joint_motion is None
                else float(
                    np.rad2deg(stopping_joint_motion)
                ),

            "stopping_tcp_motion_mm":

                None
                if stopping_tcp_motion is None
                else float(
                    stopping_tcp_motion * 1000
                ),

            "maximum_joint_speed_after_hold":

                None
                if stopping_speed is None
                else float(stopping_speed),

            "test_success":
                bool(test_success),

            "monitor_history":
                monitor.history
        }

        report.update({

            "recovery_result":
                recovery_result,

            "placement_success":
                bool(placement_success),

            "sorting_success":
                bool(sorting_success)
        })

        # ==========================
        # 完整任务二结果
        # ==========================

        task1_result = manager.load_task1_result(
            seed
        )

        task1_simulation_time = float(

            task1_result["simulation_time"]
        )

        task1_wall_clock_time = float(

            task1_result["wall_clock_time"]
        )

        simulation_time_difference = (

            simulation_time

            - task1_simulation_time
        )

        simulation_time_increase_percent = (

            simulation_time_difference

            / task1_simulation_time

            * 100.0
        )

        report.update({

            "mode":
                "dynamic_vision",

            "first_target":
                object_name,

            "first_target_match":
                bool(first_target_match),

            "first_object_success":
                bool(first_object_success),

            "grasp_order":
                grasp_order,

            "completed_objects":
                sorted(completed_objects),

            "sorted_count":
                int(sorted_count),

            "task_success":
                bool(task_success),

            "simulation_time":
                float(simulation_time),

            "wall_clock_time":
                float(wall_clock_time),

            "failure_reason":
                failure_reason,

            "results":
                sorting_results,

            "final_verification":
                final_verification,

            "task1_simulation_time":
                task1_simulation_time,

            "task1_wall_clock_time":
                task1_wall_clock_time,

            "simulation_time_difference":

                float(
                    simulation_time_difference
                ),

            "simulation_time_increase_percent":

                float(
                    simulation_time_increase_percent
                )
        })

        print(
            "\n===== TASK 1 VS TASK 2 ====="
        )

        print(
            f"Task 1 simulation time: "
            f"{task1_simulation_time:.2f} s"
        )

        print(
            f"Task 2 simulation time: "
            f"{simulation_time:.2f} s"
        )

        if task_success:

            print(
                f"Time difference: "
                f"{simulation_time_difference:.2f} s"
            )

            print(
                f"Time increase: "
                f"{simulation_time_increase_percent:.2f}%"
            )

        else:

            print(
                "Task 2 failed. "
                "Completion time comparison is invalid."
            )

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
            "Results saved:",
            output_dir
        )

        # ==========================
        # 保持最终仿真画面
        # ==========================

        while (
            viewer is not None
            and viewer.is_running()
        ):

            try:

                planner.step()

            except RuntimeError as e:

                if str(e) == "Viewer closed":

                    print(
                        "Viewer closed normally."
                    )

                    break

                else:

                    raise

        if not test_success:

            raise RuntimeError(
                "Motion interruption test failed"
            )

        print(
            "Motion execution success:",
            motion_result["success"]
        )

        print(
            "Motion execution reason:",
            motion_result.get("reason")
        )

        print(
            "Final TCP position error (mm):",
            motion_result.get("position_error_mm")
        )

        print(
            "Final TCP rotation error (deg):",
            motion_result.get("rotation_error_deg")
        )

    finally:

        camera.close()