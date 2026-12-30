import mujoco
import numpy as np


class DisturbanceManager:

    def __init__(
        self,
        model,
        data,
        seed,
        displacement=0.05
    ):

        self.model = model
        self.data = data

        self.seed = int(seed)

        self.rng = np.random.default_rng(
            self.seed
        )

        self.displacement = float(displacement)

        # 每轮任务只允许扰动一次
        self.triggered = False

        # 实验记录
        self.record = None

        # 工作台范围
        self.table_x_range = (0.20, 0.90)
        self.table_y_range = (-0.60, 0.45)

        # 水果操作区域
        # 避免扰动进入收纳框
        self.workspace_y_min = -0.12

    def get_free_joint(self, object_name):

        """
        获取水果对应的自由关节。
        """

        body_id = self.model.body(
            object_name
        ).id

        joint_start = int(
            self.model.body_jntadr[body_id]
        )

        joint_count = int(
            self.model.body_jntnum[body_id]
        )

        for joint_id in range(
            joint_start,
            joint_start + joint_count
        ):

            if (
                self.model.jnt_type[joint_id]
                == mujoco.mjtJoint.mjJNT_FREE
            ):

                return joint_id

        raise RuntimeError(
            f"No free joint found for {object_name}"
        )

    def get_fruit_position(self, object_name):

        joint_id = self.get_free_joint(
            object_name
        )

        qpos_addr = int(
            self.model.jnt_qposadr[joint_id]
        )

        return self.data.qpos[
            qpos_addr:qpos_addr + 3
        ].copy()

    def get_bounding_radius(self, fruit):

        """
        使用保守的水果水平包围半径。
        """

        fruit_type = fruit["type"]

        scale = float(
            fruit.get("scale", 1.0)
        )

        base_radius = {
            "apple": 0.030,
            "orange": 0.028,
            "banana": 0.079
        }

        return base_radius[fruit_type] * scale

    def is_valid_position(
        self,
        object_name,
        candidate_position,
        fruits
    ):

        """
        检查扰动后的目标是否：
        1. 仍然位于桌面；
        2. 没有进入收纳框区域；
        3. 没有与其他水果发生几何重叠。
        """

        target_fruit = next(
            f for f in fruits
            if f["name"] == object_name
        )

        radius = self.get_bounding_radius(
            target_fruit
        )

        x, y = candidate_position[:2]

        margin = 0.005

        # 检查桌面X边界
        if (
            x - radius - margin
            < self.table_x_range[0]
        ):
            return False

        if (
            x + radius + margin
            > self.table_x_range[1]
        ):
            return False

        # 检查桌面Y边界
        if (
            y + radius + margin
            > self.table_y_range[1]
        ):
            return False

        # 避免进入收纳框方向
        if (
            y - radius - margin
            < self.workspace_y_min
        ):
            return False

        # 检查其他水果
        for fruit in fruits:

            name = fruit["name"]

            if name == object_name:
                continue

            other_position = (
                self.get_fruit_position(name)
            )

            other_radius = (
                self.get_bounding_radius(fruit)
            )

            distance = np.linalg.norm(
                candidate_position[:2]
                - other_position[:2]
            )

            min_distance = (
                radius
                + other_radius
                + margin
            )

            if distance < min_distance:

                return False

        return True

    def generate_displacement(
        self,
        object_name,
        fruits,
        max_attempts=500
    ):

        """
        随机生成有效的5 cm水平位移。
        """

        position = self.get_fruit_position(
            object_name
        )

        for attempt in range(max_attempts):

            theta = self.rng.uniform(
                0.0,
                2.0 * np.pi
            )

            delta = self.displacement * np.array([
                np.cos(theta),
                np.sin(theta),
                0.0
            ])

            candidate_position = position + delta

            if self.is_valid_position(
                object_name,
                candidate_position,
                fruits
            ):

                return delta, theta

        raise RuntimeError(
            f"No valid 5 cm disturbance direction "
            f"found for {object_name}"
        )

    def apply_disturbance(
        self,
        object_name,
        fruits
    ):

        """
        对指定水果施加一次随机水平扰动。

        注意：
        该函数属于环境模块，
        不应将真实扰动结果提供给抓取控制器。
        """

        if self.triggered:

            raise RuntimeError(
                "Disturbance has already been applied"
            )

        mujoco.mj_forward(
            self.model,
            self.data
        )

        joint_id = self.get_free_joint(
            object_name
        )

        qpos_addr = int(
            self.model.jnt_qposadr[joint_id]
        )

        dof_addr = int(
            self.model.jnt_dofadr[joint_id]
        )

        old_position = self.data.qpos[
            qpos_addr:qpos_addr + 3
        ].copy()

        old_quaternion = self.data.qpos[
            qpos_addr + 3:qpos_addr + 7
        ].copy()

        delta, theta = (
            self.generate_displacement(
                object_name,
                fruits
            )
        )

        new_position = old_position + delta

        # 修改水果的位置
        self.data.qpos[
            qpos_addr:qpos_addr + 3
        ] = new_position

        # 保持水果原有姿态
        self.data.qpos[
            qpos_addr + 3:qpos_addr + 7
        ] = old_quaternion

        # 清除目标水果速度
        # 避免瞬时扰动附带额外滚动速度
        self.data.qvel[
            dof_addr:dof_addr + 6
        ] = 0.0

        # 清除目标水果的旧求解器热启动状态
        self.data.qacc_warmstart[
            dof_addr:dof_addr + 6
        ] = 0.0

        # 更新仿真状态
        mujoco.mj_forward(
            self.model,
            self.data
        )

        actual_position = (
            self.get_fruit_position(
                object_name
            )
        )

        actual_delta = (
            actual_position - old_position
        )

        actual_distance = np.linalg.norm(
            actual_delta
        )

        self.triggered = True

        # 保存真实扰动信息，仅用于实验评价
        self.record = {

            "object_name": object_name,

            "disturbance_seed": self.seed,

            "simulation_time": float(
                self.data.time
            ),

            "old_position":
                old_position.tolist(),

            "new_position":
                actual_position.tolist(),

            "displacement_vector":
                actual_delta.tolist(),

            "direction_deg": float(
                np.rad2deg(theta)
            ),

            "displacement_m": float(
                actual_distance
            ),

            "displacement_mm": float(
                actual_distance * 1000
            )
        }

        print("\n===== ENVIRONMENT DISTURBANCE =====")

        print("Object:", object_name)

        print("Old position:", old_position)

        print("New position:", actual_position)

        print("Displacement vector:", actual_delta)

        print(
            f"Direction: "
            f"{np.rad2deg(theta):.3f} deg"
        )

        print(
            f"Displacement: "
            f"{actual_distance * 1000:.3f} mm"
        )

        print(
            "Simulation time:",
            self.data.time
        )