import mujoco
import numpy as np


class PerceptionManager:

    def __init__(
        self,
        model,
        data,
        camera=None,
        perception=None
    ):

        self.model = model
        self.data = data

        self.camera = camera
        self.perception = perception

    def observe_ground_truth(self, fruits):

        mujoco.mj_forward(
            self.model,
            self.data
        )

        observations = []

        for fruit in fruits:

            body_id = self.model.body(
                fruit["name"]
            ).id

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

            observations.append({
                "name": fruit["name"],
                "type": fruit["type"],
                "position": position,
                "yaw": float(yaw)
            })

        return observations

    def observe_vision(self):

        if (
            self.camera is None
            or self.perception is None
        ):
            raise RuntimeError(
                "Vision system not initialized"
            )

        rgb, depth = self.camera.capture()

        detections, annotated, masks = (
            self.perception.detect(rgb, depth)
        )

        return detections

    def observe(
        self,
        mode="ground_truth",
        fruits=None
    ):

        if mode == "ground_truth":

            return self.observe_ground_truth(
                fruits
            )

        elif mode == "vision":

            return self.observe_vision()

        else:

            raise ValueError(
                f"Unknown mode: {mode}"
            )