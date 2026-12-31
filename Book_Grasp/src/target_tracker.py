import copy
import numpy as np

from scipy.optimize import linear_sum_assignment


class TargetTracker:

    def __init__(
        self,
        movement_threshold=0.010,
        max_match_distance=0.080
    ):

        # 目标移动超过10 mm时触发重规划
        self.movement_threshold = movement_threshold

        # 最大允许关联距离：80 mm
        self.max_match_distance = max_match_distance

        self.reference_detections = None

        self.target_index = None

        self.target_type = None

        self.reference_position = None

        self.reference_yaw = None

    def initialize(self, detections, target):

        """
        保存扰动前的完整视觉观测及抓取目标。
        """

        if not detections:

            raise RuntimeError(
                "No detections for tracker initialization"
            )

        # 保存独立副本，避免原始检测数据被修改
        self.reference_detections = copy.deepcopy(
            detections
        )

        indices = [

            i for i, detection in enumerate(detections)

            if detection["detection_id"]
            == target["detection_id"]
        ]

        if len(indices) != 1:

            raise RuntimeError(
                "Cannot identify initial tracking target"
            )

        self.target_index = indices[0]

        self.target_type = target["type"]

        self.reference_position = np.asarray(
            target["position"],
            dtype=float
        ).copy()

        self.reference_yaw = float(
            target["yaw"]
        )

        print("\n===== TARGET TRACKER INITIALIZED =====")

        print("Target type:", self.target_type)

        print(
            "Reference position:",
            self.reference_position
        )

        print(
            "Reference yaw:",
            np.rad2deg(self.reference_yaw)
        )

    @staticmethod
    def yaw_difference(yaw1, yaw2):

        """
        计算具有180度对称性的角度误差。
        """

        delta = yaw1 - yaw2

        return abs(
            (delta + np.pi / 2)
            % np.pi
            - np.pi / 2
        )

    def calculate_cost(
        self,
        reference,
        current
    ):

        """
        结合空间距离、尺寸和方向计算关联代价。
        """

        reference_position = np.asarray(
            reference["position"]
        )

        current_position = np.asarray(
            current["position"]
        )

        distance = np.linalg.norm(

            current_position[:2]

            - reference_position[:2]
        )

        if distance > self.max_match_distance:

            return np.inf

        cost = distance

        # 优先保持静止水果的关联关系
        if distance > self.movement_threshold:

            cost += 0.020

        # 苹果和橙子：尺寸辅助匹配
        reference_diameter = reference.get(
            "diameter"
        )

        current_diameter = current.get(
            "diameter"
        )

        if (
            reference_diameter is not None
            and current_diameter is not None
        ):

            diameter_difference = abs(

                reference_diameter

                - current_diameter
            )

            cost += 0.5 * diameter_difference

        # 香蕉：长轴方向辅助匹配
        if reference["type"] == "banana":

            yaw_error = self.yaw_difference(

                reference["yaw"],

                current["yaw"]
            )

            cost += 0.01 * yaw_error

        return float(cost)

    def associate(self, current_detections):

        """
        对相同类别的水果进行全局一对一匹配。
        """

        matches = {}

        if self.reference_detections is None:

            raise RuntimeError(
                "Target tracker not initialized"
            )

        for fruit_type in [
            "apple",
            "orange",
            "banana"
        ]:

            reference_indices = [

                i for i, detection
                in enumerate(self.reference_detections)

                if detection["type"] == fruit_type
            ]

            current_indices = [

                i for i, detection
                in enumerate(current_detections)

                if detection["type"] == fruit_type
            ]

            if not reference_indices:

                continue

            # 当前阶段要求完整观测
            # 数量不一致时不强行匹配
            if (
                len(reference_indices)
                != len(current_indices)
            ):

                print(
                    f"Association failed: "
                    f"{fruit_type} count changed"
                )

                continue

            n = len(reference_indices)

            cost_matrix = np.full(
                (n, n),
                np.inf
            )

            for i, ref_index in enumerate(
                reference_indices
            ):

                for j, cur_index in enumerate(
                    current_indices
                ):

                    reference = (
                        self.reference_detections[
                            ref_index
                        ]
                    )

                    current = current_detections[
                        cur_index
                    ]

                    cost_matrix[i, j] = (
                        self.calculate_cost(
                            reference,
                            current
                        )
                    )

            try:

                rows, cols = (
                    linear_sum_assignment(
                        cost_matrix
                    )
                )

            except ValueError:

                print(
                    f"Association infeasible: "
                    f"{fruit_type}"
                )

                continue

            # 检查目标关联是否存在近似等价的解
            if self.target_index in reference_indices:

                target_row = reference_indices.index(
                    self.target_index
                )

                assignment = dict(zip(rows, cols))

                target_col = assignment[target_row]

                best_cost = cost_matrix[
                    rows, cols
                ].sum()

                alternative = cost_matrix.copy()

                alternative[
                    target_row, target_col
                ] = np.inf

                try:

                    alt_rows, alt_cols = (
                        linear_sum_assignment(
                            alternative
                        )
                    )

                    alt_cost = alternative[
                        alt_rows, alt_cols
                    ].sum()

                    if alt_cost - best_cost < 0.005:

                        print(
                            "Ambiguous target association"
                        )

                        continue

                except ValueError:

                    # 不存在其他完整可行的匹配
                    pass

            for row, col in zip(rows, cols):

                ref_index = reference_indices[row]

                cur_index = current_indices[col]

                matches[ref_index] = (
                    current_detections[cur_index]
                )

        return matches

    def update(self, current_detections):

        """
        更新目标位置并检测目标是否移动。
        """

        matches = self.associate(
            current_detections
        )

        if self.target_index not in matches:

            print("Tracking target lost")

            return {

                "tracking_success": False,

                "moved": None,

                "target": None
            }

        target = matches[self.target_index]

        current_position = np.asarray(
            target["position"]
        ).copy()

        displacement_vector = (

            current_position

            - self.reference_position
        )

        displacement_xy = np.linalg.norm(
            displacement_vector[:2]
        )

        displacement_3d = np.linalg.norm(
            displacement_vector
        )

        moved = (
            displacement_xy
            > self.movement_threshold
        )

        yaw_error = self.yaw_difference(

            target["yaw"],

            self.reference_yaw
        )

        print("\n===== TARGET TRACKING =====")

        print("Target type:", target["type"])

        print(
            "Reference position:",
            self.reference_position
        )

        print(
            "Current position:",
            current_position
        )

        print(
            "Displacement vector:",
            displacement_vector
        )

        print(
            f"XY displacement: "
            f"{displacement_xy * 1000:.3f} mm"
        )

        print(
            f"3D displacement: "
            f"{displacement_3d * 1000:.3f} mm"
        )

        print(
            f"Yaw change: "
            f"{np.rad2deg(yaw_error):.3f} deg"
        )

        print("Target moved:", moved)

        return {

            "tracking_success": True,

            "target": copy.deepcopy(target),

            "moved": bool(moved),

            "reference_position":
                self.reference_position.copy(),

            "current_position":
                current_position,

            "displacement_vector":
                displacement_vector,

            "displacement_xy_mm":
                float(displacement_xy * 1000),

            "displacement_3d_mm":
                float(displacement_3d * 1000),

            "yaw_change_deg":
                float(np.rad2deg(yaw_error))
        }