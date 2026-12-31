import mujoco
import numpy as np
from grasp_planner import GraspPlanner
from scipy.spatial.transform import Rotation

class GraspController:

    def __init__(self, robot, planner):

        self.robot = robot
        self.planner = planner
        self.grasp_planner = GraspPlanner(robot)

        self.model = robot.model
        self.data = robot.data

        self.grasp_rotation = np.array([
            [1,  0,  0],
            [0, -1,  0],
            [0,  0, -1]
        ])

    def get_object_position(self, object_name):

        body_id = self.model.body(
            object_name
        ).id

        return self.data.xpos[body_id].copy()

    def get_gripper_contacts(self, object_name):

        object_id = self.model.body(
            object_name
        ).id

        left_contact = False
        right_contact = False

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            body1 = self.model.geom_bodyid[
                contact.geom1
            ]

            body2 = self.model.geom_bodyid[
                contact.geom2
            ]

            if body1 == object_id:
                other_body = body2

            elif body2 == object_id:
                other_body = body1

            else:
                continue

            body_name = self.model.body(
                other_body
            ).name

            if body_name in (
                "gripper_left_pad",
                "gripper_left_silicone_pad"
            ):
                left_contact = True

            if body_name in (
                "gripper_right_pad",
                "gripper_right_silicone_pad"
            ):
                right_contact = True

        return left_contact, right_contact

    def verify_grasp(
        self,
        object_name,
        initial_height
    ):

        position = self.get_object_position(
            object_name
        )

        height_gain = (
            position[2] - initial_height
        )

        left, right = self.get_gripper_contacts(
            object_name
        )

        print(
            f"Object height gain: "
            f"{height_gain * 1000:.2f} mm"
        )

        print("Left finger contact:", left)
        print("Right finger contact:", right)

        # 苹果被抬升至少8cm，
        # 且与两侧夹指存在接触
        return (
            height_gain > 0.08
            and left
            and right
        )

    def pick(self, 
             object_name,
             detection=None):
        mujoco.mj_forward(
            self.model, self.data
        )

        initial_position = (
            self.get_object_position(object_name)
        )

        initial_height = initial_position[2]

        print(f"\n===== PICK {object_name} =====")

        # 1. 打开夹爪
        self.robot.open_gripper()
        self.planner.wait(1.0)

        # 2. 计算自适应抓取位姿
        if detection is None:

            print("Perception mode: Ground Truth")

            grasp_position, self.grasp_rotation = (
                self.grasp_planner.plan(
                    object_name
                )
            )

        else:

            print("Perception mode: Vision")

            grasp_position, self.grasp_rotation = (
                self.grasp_planner.plan_from_detection(
                    detection
                )
            )

        print("Grasp position:", grasp_position)

        print("Grasp rotation:")
        print(self.grasp_rotation)

        # 3. 设置预抓取位置
        pre_grasp = grasp_position.copy()
        pre_grasp[2] = 0.30

        print("\n[1] RRT Pre-grasp")

        if not self.planner.move_rrt(
            pre_grasp,
            self.grasp_rotation
        ):
            print("Collision-free pre-grasp planning failed")
            return False

        # 4. 垂直下降
        print("\n[2] Approach")

        if not self.planner.move_cartesian(
            grasp_position,
            self.grasp_rotation,
            duration=3.0
        ):
            print("Approach failed")
            return False

        # 5. 闭合夹爪
        print("\n[3] Closing gripper")

        self.robot.close_gripper()
        self.planner.wait(2.0)

        left, right = self.get_gripper_contacts(
            object_name
        )

        print("Left contact:", left)
        print("Right contact:", right)

        # 6. 抬升至运输高度
        lift_position = grasp_position.copy()
        lift_position[2] = 0.30

        print("\n[4] Lift")

        if not self.planner.move_cartesian(
            lift_position,
            self.grasp_rotation,
            duration=3.0
        ):
            print("Lift motion failed")
            return False

        # 7. 验证抓取
        print("\n[5] Verify grasp")

        success = self.verify_grasp(
            object_name,
            initial_height
        )

        print("Pick success:", success)

        return success

    def place(
        self,
        bin_position,
        fruit_type=None,
        object_name=None
    ):

        print("\n===== PLACE =====")

        x, y = bin_position

        # =========================
        # 1. 自适应放置姿态
        # =========================

        if fruit_type == "banana":

            target_rotation = (
                self.find_placement_orientation(
                    bin_position
                )
            )

            if target_rotation is None:

                print(
                    "Placement orientation failed"
                )

                return False

        else:

            target_rotation = (
                self.grasp_rotation.copy()
            )

        # =========================
        # 2. 运输
        # =========================

        transfer_position = np.array([
            x, y, 0.30
        ])

        print("\n[1] RRT Transfer")

        if not self.planner.move_rrt(
            transfer_position,
            target_rotation,
            held_object=object_name
        ):

            print("RRT Transfer failed")

            return False

        # =========================
        # 3. 下降至释放位置
        # =========================

        release_position = np.array([
            x, y, 0.24
        ])

        print("\n[2] Release position")

        if not self.planner.move_cartesian(
            release_position,
            target_rotation,
            duration=2.0
        ):

            print("Release motion failed")

            return False

        # =========================
        # 4. 打开夹爪
        # =========================

        print("\n[3] Open gripper")

        self.robot.open_gripper()

        self.planner.wait(2.0)

        # =========================
        # 5. 撤离收纳框
        # =========================

        print("\n[4] Retreat")

        return self.planner.move_cartesian(
            transfer_position,
            target_rotation,
            duration=2.0
        )

    def align_banana_for_placement(self, object_name):

        mujoco.mj_forward(
            self.model, self.data
        )

        body_id = self.model.body(
            object_name
        ).id

        object_rotation = (
            self.data.xmat[body_id]
            .reshape(3, 3)
        )

        # 香蕉的局部X轴为长轴
        long_axis = object_rotation[:, 0]

        current_yaw = np.arctan2(
            long_axis[1],
            long_axis[0]
        )

        # 让香蕉长轴沿世界X轴排列
        target_yaw = 0.0

        delta_yaw = target_yaw - current_yaw

        # 选择最小旋转方向
        delta_yaw = (
            (delta_yaw + np.pi / 2)
            % np.pi
            - np.pi / 2
        )

        c = np.cos(delta_yaw)
        s = np.sin(delta_yaw)

        Rz = np.array([
            [c, -s, 0],
            [s,  c, 0],
            [0,  0, 1]
        ])

        target_rotation = (
            Rz @ self.robot.get_tcp_rotation()
        )

        position = self.robot.get_tcp_position()

        success = self.planner.move_cartesian(
            position,
            target_rotation,
            duration=3.0
        )

        if success:

            self.grasp_rotation = target_rotation

        return success

    def find_placement_orientation(
        self,
        bin_position,
        transfer_height=0.30,
        release_height=0.24
    ):

        x, y = bin_position

        transfer_target = np.array([
            x, y, transfer_height
        ])

        release_target = np.array([
            x, y, release_height
        ])

        # 使用已经完成香蕉方向调整后的姿态
        base_rotation = self.grasp_rotation.copy()

        ik = self.planner.ik

        angles = [
            0,
            -5, 5,
            -10, 10,
            -15, 15,
            -20, 20,
            -25, 25,
            -30, 30,
            -35, 35,
            -40, 40,
            -45, 45,
            -50, 50,
            -60, 60
        ]

        print("\n===== Adaptive Placement Orientation =====")

        print("Target position:", bin_position)

        for angle in angles:

            # 优先检查绕Y轴，再检查绕X轴
            for axis in ["y", "x"]:

                R_adjust = Rotation.from_euler(
                    axis,
                    angle,
                    degrees=True
                ).as_matrix()

                R_target = (
                    R_adjust @ base_rotation
                )

                # 1. 检查运输位置
                q_transfer, transfer_success = ik.solve(
                    self.data,
                    target_position=transfer_target,
                    target_rotation=R_target,
                    max_iterations=500
                )

                if not transfer_success:
                    continue

                # 2. 使用运输位置作为释放位置的IK初值
                plan_data = mujoco.MjData(
                    self.model
                )

                plan_data.qpos[:] = self.data.qpos

                plan_data.qpos[
                    self.robot.qpos_ids
                ] = q_transfer

                # 3. 检查释放位置
                q_release, release_success = ik.solve(
                    plan_data,
                    target_position=release_target,
                    target_rotation=R_target,
                    max_iterations=500
                )

                if not release_success:
                    continue

                print("Feasible orientation found")

                print("Rotation axis:", axis)
                print("Tilt angle:", angle, "deg")

                print("Target rotation:")
                print(R_target)

                return R_target

        print("No feasible placement orientation")

        return None