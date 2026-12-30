import mujoco
import numpy as np


class GraspPlanner:

    def __init__(self, robot):

        self.robot = robot
        self.model = robot.model
        self.data = robot.data

        # 默认向下抓取姿态
        self.default_rotation = np.array([
            [1,  0,  0],
            [0, -1,  0],
            [0,  0, -1]
        ])

        # 不同水果的抓取高度偏移
        self.grasp_offsets = {
            "apple": 0.0,
            "orange": 0.0,
            "banana": 0.005
        }

    def get_fruit_type(self, object_name):

        return object_name.split("_")[0]

    def get_object_pose(self, object_name):

        mujoco.mj_forward(
            self.model, self.data
        )

        body_id = self.model.body(
            object_name
        ).id

        position = self.data.xpos[
            body_id
        ].copy()

        rotation = self.data.xmat[
            body_id
        ].reshape(3, 3).copy()

        return position, rotation

    def get_closing_axis_local(self):

        # 读取左右夹指的位置
        left_id = self.model.body(
            "gripper_left_pad"
        ).id

        right_id = self.model.body(
            "gripper_right_pad"
        ).id

        left_pos = self.data.xpos[left_id]
        right_pos = self.data.xpos[right_id]

        # 两夹指之间的方向
        closing_world = left_pos - right_pos

        tcp_rotation = (
            self.robot.get_tcp_rotation()
        )

        # 转换到TCP局部坐标系
        closing_local = (
            tcp_rotation.T @ closing_world
        )

        # 只保留局部XY平面分量
        closing_local[2] = 0

        norm = np.linalg.norm(closing_local)

        if norm < 1e-6:
            raise RuntimeError(
                "Cannot determine gripper closing axis"
            )

        return closing_local / norm

    def get_banana_rotation(
        self,
        object_rotation
    ):

        # 香蕉模型的局部X轴为长轴
        long_axis = (
            object_rotation[:, 0].copy()
        )

        # 投影到桌面XY平面
        long_axis[2] = 0

        norm = np.linalg.norm(long_axis)

        if norm < 1e-6:
            raise RuntimeError(
                "Invalid banana orientation"
            )

        long_axis /= norm

        # 计算与香蕉长轴垂直的方向
        short_axis = np.array([
            -long_axis[1],
             long_axis[0],
             0
        ])

        # 获取夹爪真实闭合方向
        closing_local = (
            self.get_closing_axis_local()
        )

        # 默认姿态下的闭合方向
        closing_world = (
            self.default_rotation
            @ closing_local
        )

        current_angle = np.arctan2(
            closing_world[1],
            closing_world[0]
        )

        desired_angle = np.arctan2(
            short_axis[1],
            short_axis[0]
        )

        yaw = desired_angle - current_angle

        # 两指夹持具有180度方向对称性
        # 选择相对默认姿态较小的旋转角
        yaw = (
            (yaw + np.pi / 2) % np.pi
            - np.pi / 2
        )

        c = np.cos(yaw)
        s = np.sin(yaw)

        Rz = np.array([
            [c, -s, 0],
            [s,  c, 0],
            [0,  0, 1]
        ])

        grasp_rotation = (
            Rz @ self.default_rotation
        )

        print(
            "Banana yaw adjustment:",
            np.rad2deg(yaw),
            "deg"
        )

        return grasp_rotation

    def plan(self, object_name):

        fruit_type = self.get_fruit_type(
            object_name
        )

        position, rotation = (
            self.get_object_pose(object_name)
        )

        grasp_position = position.copy()

        grasp_position[2] += (
            self.grasp_offsets[fruit_type]
        )

        if fruit_type == "banana":

            grasp_rotation = (
                self.get_banana_rotation(rotation)
            )

        else:

            grasp_rotation = (
                self.default_rotation.copy()
            )

        return grasp_position, grasp_rotation

    def plan_from_detection(self, detection):

        fruit_type = detection["type"]

        grasp_position = np.array(
            detection["position"],
            dtype=float
        ).copy()

        grasp_position[2] += (
            self.grasp_offsets[fruit_type]
        )

        if fruit_type == "banana":

            yaw = detection["yaw"]

            c = np.cos(yaw)
            s = np.sin(yaw)

            object_rotation = np.array([
                [c, -s, 0],
                [s,  c, 0],
                [0,  0, 1]
            ])

            grasp_rotation = (
                self.get_banana_rotation(
                    object_rotation
                )
            )

        else:

            grasp_rotation = (
                self.default_rotation.copy()
            )

        print("\n===== Vision Grasp Plan =====")

        print("Fruit type:", fruit_type)

        print(
            "Estimated grasp position:",
            grasp_position
        )

        print(
            "Estimated yaw:",
            np.rad2deg(detection["yaw"])
        )

        print("Grasp rotation:")
        print(grasp_rotation)

        return grasp_position, grasp_rotation