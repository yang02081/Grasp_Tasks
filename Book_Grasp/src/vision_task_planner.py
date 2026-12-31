import numpy as np


class VisionTaskPlanner:

    def __init__(self, robot):

        self.robot = robot

        self.completed = []

        self.first_target = None

    def select_target(self, detections):

        if not detections:

            return None

        tcp = self.robot.get_tcp_position()

        scores = []

        for detection in detections:

            position = np.asarray(
                detection["position"]
            )

            distance = np.linalg.norm(
                position - tcp
            )

            scores.append(distance)

        index = int(np.argmin(scores))

        target = detections[index]

        print("\n===== Vision Target Selection =====")

        print("Available targets:", len(detections))

        print("Selected type:", target["type"])

        print(
            "Selected position:",
            target["position"]
        )

        print(
            "Distance to TCP:",
            scores[index]
        )

        if self.first_target is None:

            self.first_target = {
                "type": target["type"],
                "position": target["position"].copy(),
                "yaw": target["yaw"]
            }

        return target

    def mark_success(self, object_name):

        if object_name not in self.completed:

            self.completed.append(object_name)

    def is_finished(self, expected_count=10):

        return len(self.completed) >= expected_count