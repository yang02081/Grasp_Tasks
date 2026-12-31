import mujoco
import numpy as np

from scipy.optimize import linear_sum_assignment


class PerceptionEvaluator:

    def __init__(self, model, data):

        self.model = model
        self.data = data

    def get_ground_truth(self, fruits):

        mujoco.mj_forward(
            self.model,
            self.data
        )

        ground_truth = []

        for fruit in fruits:

            name = fruit["name"]

            body_id = self.model.body(name).id

            position = (
                self.data.xpos[body_id].copy()
            )

            rotation = (
                self.data.xmat[body_id]
                .reshape(3, 3)
                .copy()
            )

            yaw = np.arctan2(
                rotation[1, 0],
                rotation[0, 0]
            )

            ground_truth.append({

                "name": name,

                "type": fruit["type"],

                "position": position,

                "yaw": yaw
            })

        return ground_truth

    def match_detections(
        self,
        detections,
        ground_truth,
        max_match_distance=0.08
    ):

        matches = []

        # 对每一种水果独立进行匹配
        for fruit_type in [
            "apple",
            "orange",
            "banana"
        ]:

            detected = [
                d for d in detections
                if d["type"] == fruit_type
            ]

            actual = [
                g for g in ground_truth
                if g["type"] == fruit_type
            ]

            if not detected or not actual:
                continue

            # 构建距离代价矩阵
            cost = np.zeros(
                (len(detected), len(actual))
            )

            for i, detection in enumerate(detected):

                for j, gt in enumerate(actual):

                    cost[i, j] = np.linalg.norm(
                        detection["position"][:2]
                        - gt["position"][:2]
                    )

            # Hungarian Algorithm
            rows, cols = linear_sum_assignment(cost)

            for i, j in zip(rows, cols):

                if cost[i, j] > max_match_distance:
                    continue

                matches.append(
                    (detected[i], actual[j])
                )

        return matches

    def evaluate(self, detections, fruits):

        ground_truth = self.get_ground_truth(
            fruits
        )

        matches = self.match_detections(
            detections,
            ground_truth
        )

        results = []

        print("\n===== Perception Evaluation =====")

        for detection, gt in matches:

            error = (
                detection["position"]
                - gt["position"]
            )

            xy_error = np.linalg.norm(
                error[:2]
            )

            error_3d = np.linalg.norm(
                error
            )

            yaw_error = None

            if gt["type"] == "banana":

                delta = (
                    detection["yaw"]
                    - gt["yaw"]
                )

                # 考虑180度方向对称性
                delta = (
                    (delta + np.pi / 2)
                    % np.pi
                    - np.pi / 2
                )

                yaw_error = abs(
                    np.rad2deg(delta)
                )

            result = {

                "name": gt["name"],

                "type": gt["type"],

                "vision_position":
                    detection["position"].copy(),

                "ground_truth":
                    gt["position"].copy(),

                "error_xyz_mm":
                    error * 1000,

                "xy_error_mm":
                    xy_error * 1000,

                "error_3d_mm":
                    error_3d * 1000,

                "yaw_error_deg":
                    yaw_error
            }

            results.append(result)

            print(f"\nObject: {gt['name']}")

            print(
                "Vision:",
                np.round(
                    detection["position"], 5
                )
            )

            print(
                "Ground Truth:",
                np.round(
                    gt["position"], 5
                )
            )

            print(
                "XYZ error (mm):",
                np.round(error * 1000, 3)
            )

            print(
                f"XY error: "
                f"{xy_error * 1000:.3f} mm"
            )

            print(
                f"3D error: "
                f"{error_3d * 1000:.3f} mm"
            )

            if yaw_error is not None:

                print(
                    f"Yaw error: "
                    f"{yaw_error:.3f} deg"
                )

        # =========================
        # 整体统计
        # =========================

        print("\n===== Evaluation Summary =====")

        print("Ground truth fruits:", len(fruits))

        print("Detected fruits:", len(detections))

        print("Matched fruits:", len(results))

        print(
            "Unmatched detections:",
            len(detections) - len(results)
        )

        print(
            "Unmatched ground truth:",
            len(fruits) - len(results)
        )

        if not results:
            return results

        errors_3d = np.array([
            r["error_3d_mm"]
            for r in results
        ])

        errors_xy = np.array([
            r["xy_error_mm"]
            for r in results
        ])

        errors_xyz = np.array([
            r["error_xyz_mm"]
            for r in results
        ])

        yaw_errors = [
            r["yaw_error_deg"]
            for r in results
            if r["yaw_error_deg"] is not None
        ]

        print(
            "Mean absolute XYZ error (mm):",
            np.mean(
                np.abs(errors_xyz),
                axis=0
            )
        )

        print(
            f"Mean XY error: "
            f"{np.mean(errors_xy):.3f} mm"
        )

        print(
            f"Mean 3D error: "
            f"{np.mean(errors_3d):.3f} mm"
        )

        print(
            f"3D RMSE: "
            f"{np.sqrt(np.mean(errors_3d**2)):.3f} mm"
        )

        print(
            f"Maximum 3D error: "
            f"{np.max(errors_3d):.3f} mm"
        )

        if yaw_errors:

            print(
                f"Mean banana yaw error: "
                f"{np.mean(yaw_errors):.3f} deg"
            )

            print(
                f"Maximum banana yaw error: "
                f"{np.max(yaw_errors):.3f} deg"
            )

        return results