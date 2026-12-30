import mujoco
import numpy as np


class RGBDCamera:

    def __init__(
        self,
        model,
        data,
        camera_name="overhead_camera",
        width=640,
        height=480
    ):

        self.model = model
        self.data = data

        self.camera_name = camera_name

        self.width = width
        self.height = height

        self.camera_id = model.camera(
            camera_name
        ).id

        self.renderer = mujoco.Renderer(
            model,
            height=height,
            width=width
        )

        # 计算相机内参
        fovy = np.deg2rad(
            model.cam_fovy[self.camera_id]
        )

        self.fy = (
            height / 2
            / np.tan(fovy / 2)
        )

        self.fx = self.fy

        self.cx = (width - 1) / 2
        self.cy = (height - 1) / 2

    def capture(self):

        mujoco.mj_forward(
            self.model, self.data
        )

        # RGB图像
        self.renderer.disable_depth_rendering()

        self.renderer.update_scene(
            self.data,
            camera=self.camera_name
        )

        rgb = self.renderer.render().copy()

        # 深度图像
        self.renderer.enable_depth_rendering()

        self.renderer.update_scene(
            self.data,
            camera=self.camera_name
        )

        depth = self.renderer.render().copy()

        self.renderer.disable_depth_rendering()

        return rgb, depth

    def get_intrinsics(self):

        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ])

    def get_extrinsics(self):

        position = self.data.cam_xpos[
            self.camera_id
        ].copy()

        rotation = self.data.cam_xmat[
            self.camera_id
        ].reshape(3, 3).copy()

        return position, rotation

    def pixel_to_world(self, u, v, depth):

        # OpenCV风格的相机坐标
        x = (u - self.cx) * depth / self.fx

        y = (v - self.cy) * depth / self.fy

        z = depth

        # 转换至MuJoCo相机坐标系
        camera_point = np.array([
            x,
            -y,
            -z
        ])

        camera_position, camera_rotation = (
            self.get_extrinsics()
        )

        # 相机坐标系 → 世界坐标系
        world_point = (
            camera_position
            + camera_rotation @ camera_point
        )

        return world_point

    def close(self):

        self.renderer.close()