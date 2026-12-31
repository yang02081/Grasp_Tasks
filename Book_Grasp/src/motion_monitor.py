import numpy as np


class MotionMonitor:

    def __init__(
        self,
        camera,
        perception,
        tracker,
        observation_interval=0.1,
        max_tracking_failures=3
    ):

        self.camera = camera
        self.perception = perception
        self.tracker = tracker

        self.observation_interval = float(
            observation_interval
        )

        self.max_tracking_failures = int(
            max_tracking_failures
        )

        self.reset()

    def reset(self):

        self.last_observation_time = None

        self.tracking_failures = 0

        self.interrupted = False

        self.interrupt_reason = None

        self.interrupt_time = None

        self.updated_target = None

        self.last_tracking_result = None

        self.history = []

    def update(self, simulation_time):

        """
        根据视觉反馈判断是否需要中断当前运动。

        返回：
        True  -> 停止运动
        False -> 继续运动
        """

        if self.interrupted:

            return True

        # 控制视觉检查频率
        if self.last_observation_time is not None:

            elapsed = (
                simulation_time
                - self.last_observation_time
            )

            if elapsed < self.observation_interval:

                return False

        self.last_observation_time = (
            float(simulation_time)
        )

        # RGB-D重新观测
        rgb, depth = self.camera.capture()

        detections, _, _ = (
            self.perception.detect(
                rgb,
                depth
            )
        )

        # 更新视觉目标
        result = self.tracker.update(
            detections
        )

        self.last_tracking_result = result

        # 记录每次视觉检查
        record = {

            "simulation_time":
                float(simulation_time),

            "detected_count":
                len(detections),

            "tracking_success":
                bool(result["tracking_success"]),

            "moved":
                result["moved"],

            "displacement_mm":
                result.get("displacement_xy_mm")
        }

        self.history.append(record)

        # ===========================
        # 1. 处理目标追踪失败
        # ===========================

        if not result["tracking_success"]:

            self.tracking_failures += 1

            print(
                "[MONITOR] Tracking failure:",
                self.tracking_failures
            )

            if (
                self.tracking_failures
                >= self.max_tracking_failures
            ):

                self.interrupted = True

                self.interrupt_reason = (
                    "Target tracking lost"
                )

                self.interrupt_time = float(
                    simulation_time
                )

                print(
                    "[MONITOR] Motion interrupted: "
                    "Target tracking lost"
                )

                return True

            return False

        # 成功识别后清除连续失败次数
        self.tracking_failures = 0

        # ===========================
        # 2. 检测目标位置变化
        # ===========================

        if result["moved"]:

            self.interrupted = True

            self.interrupt_reason = (
                "Target displacement detected"
            )

            self.interrupt_time = float(
                simulation_time
            )

            self.updated_target = result["target"]

            print("\n===== MOTION INTERRUPTION =====")

            print(
                "Reason:",
                self.interrupt_reason
            )

            print(
                "Simulation time:",
                self.interrupt_time
            )

            print(
                "Estimated displacement:",
                result["displacement_xy_mm"],
                "mm"
            )

            print(
                "Updated target:",
                self.updated_target["position"]
            )

            return True

        return False