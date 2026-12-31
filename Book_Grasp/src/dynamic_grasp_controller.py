import copy
import time
import numpy as np


class DynamicGraspController:

    def __init__(
        self,
        robot,
        planner,
        camera,
        perception,
        tracker,
        grasp_planner,
        grasp_controller
    ):

        self.robot = robot
        self.planner = planner

        self.camera = camera
        self.perception = perception
        self.tracker = tracker

        self.grasp_planner = grasp_planner
        self.grasp_controller = grasp_controller

        self.data = robot.data

        self.last_annotated_image = None

        self.last_result = None

    def reacquire_target(
        self,
        attempts=5,
        interval=0.1
    ):

        """
        机械臂停止后，重新获取视觉目标。

        不读取水果的真实仿真位置。
        """

        print("\n===== TARGET REACQUISITION =====")

        for attempt in range(attempts):

            print(
                f"Observation attempt "
                f"{attempt + 1}/{attempts}"
            )

            rgb, depth = self.camera.capture()

            detections, annotated, _ = (
                self.perception.detect(
                    rgb,
                    depth
                )
            )

            self.last_annotated_image = (
                annotated.copy()
            )

            result = self.tracker.update(
                detections
            )

            if result["tracking_success"]:

                target = copy.deepcopy(
                    result["target"]
                )

                print(
                    "Target reacquisition successful"
                )

                print(
                    "Updated target type:",
                    target["type"]
                )

                print(
                    "Updated target position:",
                    target["position"]
                )

                print(
                    "Updated target yaw (deg):",
                    np.rad2deg(target["yaw"])
                )

                return target

            if attempt < attempts - 1:

                self.planner.wait(interval)

        print("Target reacquisition failed")

        return None

    def recover_and_pick(
        self,
        object_name,
        monitor
    ):

        """
        从运动中断后的状态恢复抓取。

        object_name:
            仅供已有抓取控制器进行
            接触和抓取结果验证。

        抓取位置和姿态来自视觉检测。
        """

        start_sim_time = float(
            self.data.time
        )

        start_wall_time = time.perf_counter()

        result = {

            "object_name": object_name,

            "recovery_success": False,

            "reacquisition_success": False,

            "grasp_success": False,

            "failure_reason": None
        }

        self.last_result = result

        # ==========================
        # 1. 检查运动是否已经中断
        # ==========================

        if not monitor.interrupted:

            result["failure_reason"] = (
                "Original motion was not interrupted"
            )

            return result

        if monitor.interrupt_reason != (
            "Target displacement detected"
        ):

            result["failure_reason"] = (
                "Target displacement not confirmed"
            )

            return result

        # ==========================
        # 2. 保存当前机器人状态
        # ==========================

        recovery_start_q = (
            self.robot.get_joint_positions().copy()
        )

        recovery_start_tcp = (
            self.robot.get_tcp_position().copy()
        )

        result["recovery_start_q"] = (
            recovery_start_q.tolist()
        )

        result["recovery_start_tcp"] = (
            recovery_start_tcp.tolist()
        )

        print("\n===== DYNAMIC GRASP RECOVERY =====")

        print(
            "Recovery start TCP:",
            recovery_start_tcp
        )

        print(
            "Recovery start joint angles (deg):",
            np.rad2deg(recovery_start_q)
        )

        # ==========================
        # 3. 保存原始视觉抓取位姿
        # ==========================

        original_detection = (
            self.tracker.reference_detections[
                self.tracker.target_index
            ]
        )

        original_position, original_rotation = (
            self.grasp_planner.plan_from_detection(
                original_detection
            )
        )

        # ==========================
        # 4. 重新视觉观测
        # ==========================

        reacquisition_start = (
            time.perf_counter()
        )

        updated_target = self.reacquire_target()

        result["reacquisition_wall_time_s"] = (
            time.perf_counter()
            - reacquisition_start
        )

        if updated_target is None:

            result["failure_reason"] = (
                "Target reacquisition failed"
            )

            return result

        result["reacquisition_success"] = True

        # ==========================
        # 5. 更新抓取位姿
        # ==========================

        updated_position, updated_rotation = (
            self.grasp_planner.plan_from_detection(
                updated_target
            )
        )

        updated_pregrasp = (
            updated_position.copy()
        )

        updated_pregrasp[2] = 0.30

        grasp_position_change = (

            updated_position

            - original_position
        )

        grasp_position_change_mm = (

            np.linalg.norm(
                grasp_position_change[:2]
            ) * 1000
        )

        result.update({

            "original_grasp_position":
                original_position.tolist(),

            "updated_target_position":
                updated_target["position"].tolist(),

            "updated_target_yaw":
                float(updated_target["yaw"]),

            "updated_grasp_position":
                updated_position.tolist(),

            "updated_grasp_rotation":
                updated_rotation.tolist(),

            "updated_pregrasp_position":
                updated_pregrasp.tolist(),

            "grasp_position_change_mm":
                float(grasp_position_change_mm)
        })

        print("\n===== UPDATED GRASP PLAN =====")

        print(
            "Original grasp position:",
            original_position
        )

        print(
            "Updated grasp position:",
            updated_position
        )

        print(
            "Updated pre-grasp position:",
            updated_pregrasp
        )

        print(
            f"Horizontal grasp position change: "
            f"{grasp_position_change_mm:.3f} mm"
        )

        # ==========================
        # 6. 从当前状态重新规划并抓取
        # ==========================

        print("\n===== ONLINE REPLANNING =====")

        print(
            "Replanning from current robot state"
        )

        pick_start_sim_time = float(
            self.data.time
        )

        pick_start_wall_time = (
            time.perf_counter()
        )

        # 复用Task 1的抓取控制器
        # 其内部会重新执行：
        # 1. 打开夹爪
        # 2. 根据最新视觉结果生成抓取位姿
        # 3. 多初值IK
        # 4. RRT预抓取规划
        # 5. 下降
        # 6. 闭合夹爪
        # 7. 抬升及抓取验证

        grasp_success = bool(

            self.grasp_controller.pick(

                object_name,

                detection=updated_target
            )
        )

        result["replanned_pick_sim_time_s"] = (

            float(self.data.time)

            - pick_start_sim_time
        )

        result["replanned_pick_wall_time_s"] = (

            time.perf_counter()

            - pick_start_wall_time
        )

        result["grasp_success"] = (
            grasp_success
        )

        result["recovery_success"] = (
            grasp_success
        )

        result["recovery_sim_time_s"] = (

            float(self.data.time)

            - start_sim_time
        )

        result["recovery_wall_time_s"] = (

            time.perf_counter()

            - start_wall_time
        )

        if not grasp_success:

            result["failure_reason"] = (
                "Replanned grasp failed"
            )

        print("\n===== RECOVERY RESULT =====")

        print(
            "Target reacquisition success:",
            result["reacquisition_success"]
        )

        print(
            "Replanned grasp success:",
            grasp_success
        )

        print(
            "Recovery simulation time:",
            result["recovery_sim_time_s"]
        )

        print(
            "Recovery wall-clock time:",
            result["recovery_wall_time_s"]
        )

        return result