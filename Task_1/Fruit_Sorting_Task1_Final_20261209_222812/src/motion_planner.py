import time

import mujoco
import numpy as np

from scipy.spatial.transform import Rotation, Slerp
from collision_checker import CollisionChecker
from rrt_connect import RRTConnect


class MotionPlanner:

    def __init__(self, robot, ik, viewer=None):

        self.robot = robot
        self.ik = ik

        self.model = robot.model
        self.data = robot.data

        self.viewer = viewer

    def step(self):

        start = time.perf_counter()

        self.robot.step()

        if self.viewer is not None:

            if not self.viewer.is_running():
                raise RuntimeError("Viewer closed")

            self.viewer.sync()

            remaining = (
                self.model.opt.timestep
                - (time.perf_counter() - start)
            )

            if remaining > 0:
                time.sleep(remaining)

    def wait(self, duration):

        steps = max(
            1,
            int(duration / self.model.opt.timestep)
        )

        for _ in range(steps):
            self.step()

        mujoco.mj_forward(self.model, self.data)

    def move_joints(self, target_q, duration=2.0):

        start_q = self.robot.get_joint_positions()

        target_q = np.asarray(target_q, dtype=float)

        steps = max(
            1,
            int(duration / self.model.opt.timestep)
        )

        for i in range(steps):

            s = (i + 1) / steps

            # 五次多项式插值
            alpha = (
                10 * s**3
                - 15 * s**4
                + 6 * s**5
            )

            q = start_q + alpha * (
                target_q - start_q
            )

            self.robot.set_joint_positions(q)

            self.step()

        self.robot.set_joint_positions(target_q)

        self.wait(1.0)

    def move_cartesian(
        self,
        target_position,
        target_rotation,
        duration=2.0,
        waypoint_spacing=0.01
    ):

        mujoco.mj_forward(
            self.model, self.data
        )

        start_position = (
            self.robot.get_tcp_position()
        )

        start_rotation = (
            self.robot.get_tcp_rotation()
        )

        target_rotation = np.asarray(
            target_rotation, dtype=float
        ).reshape(3, 3)

        rotation_interpolator = Slerp(
            [0, 1],
            Rotation.from_matrix(
                np.stack([
                    start_rotation,
                    target_rotation
                ])
            )
        )

        target_position = np.asarray(
            target_position, dtype=float
        )

        distance = np.linalg.norm(
            target_position - start_position
        )

        # 按距离生成笛卡尔空间路径点
        rotation_distance = np.linalg.norm(
            Rotation.from_matrix(
                target_rotation @ start_rotation.T
            ).as_rotvec()
        )

        num_waypoints = max(
            1,
            int(np.ceil(
                distance / waypoint_spacing
            )),
            int(np.ceil(
                rotation_distance / np.deg2rad(5)
            ))
        )

        # 使用独立状态提前规划完整路径
        plan_data = mujoco.MjData(self.model)

        plan_data.qpos[:] = self.data.qpos
        plan_data.ctrl[:] = self.data.ctrl

        joint_path = [
            self.robot.get_joint_positions()
        ]

        print(
            f"Planning {num_waypoints} waypoints"
        )

        for i in range(1, num_waypoints + 1):

            s = i / num_waypoints

            position = (
                start_position
                + s * (
                    target_position - start_position
                )
            )

            waypoint_rotation = (
                rotation_interpolator(s).as_matrix()
            )

            target_q, success = self.ik.solve(
                plan_data,
                target_position=position,
                target_rotation=waypoint_rotation
            )

            if not success:

                print(
                    f"IK failed at waypoint "
                    f"{i}/{num_waypoints}"
                )

                return False

            joint_path.append(target_q.copy())

            # 使用上一组IK结果作为下一次初值
            plan_data.qpos[
                self.robot.qpos_ids
            ] = target_q

        # 完整路径求解成功后再执行
        joint_path = np.asarray(joint_path)

        # 检查相邻路径点的关节变化
        joint_changes = np.abs(
            np.diff(joint_path, axis=0)
        )

        max_changes = np.max(
            joint_changes,
            axis=0
        )

        print("\n===== Joint Path Diagnosis =====")

        for name, change in zip(
            self.robot.JOINT_NAMES,
            max_changes
        ):

            print(
                f"{name:25s}: "
                f"{np.rad2deg(change):.3f} deg"
            )

        max_jump = np.max(joint_changes)

        print(
            f"Maximum waypoint joint change: "
            f"{np.rad2deg(max_jump):.3f} deg"
        )

        total_steps = max(
            1,
            int(duration / self.model.opt.timestep)
        )

        for i in range(total_steps):

            s = (i + 1) / total_steps

            # 平滑时间参数化
            alpha = (
                10 * s**3
                - 15 * s**4
                + 6 * s**5
            )

            index = alpha * num_waypoints

            lower = min(
                int(index),
                num_waypoints - 1
            )

            upper = lower + 1

            ratio = index - lower

            q = (
                (1 - ratio) * joint_path[lower]
                + ratio * joint_path[upper]
            )

            self.robot.set_joint_positions(q)

            self.step()

        # 保持最终目标
        self.robot.set_joint_positions(
            joint_path[-1]
        )

        self.wait(1.5)

        actual_position = (
            self.robot.get_tcp_position()
        )

        actual_rotation = (
            self.robot.get_tcp_rotation()
        )

        position_error = np.linalg.norm(
            target_position - actual_position
        )

        rotation_error = np.linalg.norm(
            Rotation.from_matrix(
                target_rotation @ actual_rotation.T
            ).as_rotvec()
        )

        print(
            f"Target TCP: {target_position}"
        )

        print(
            f"Actual TCP: {actual_position}"
        )

        print(
            f"Position error: "
            f"{position_error * 1000:.2f} mm"
        )

        print(
            f"Rotation error: "
            f"{np.rad2deg(rotation_error):.2f} deg"
        )

        success = (
            position_error < 0.005
            and rotation_error < 0.05
        )

        if not success:

            self.print_contacts()

            self.print_joint_errors()

        return success

    def print_contacts(self):

        mujoco.mj_forward(
            self.model, self.data
        )

        print("\n===== Collision Diagnosis =====")

        print("Contact count:", self.data.ncon)

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            if geom1 < 0 or geom2 < 0:
                continue

            body1 = self.model.geom_bodyid[geom1]
            body2 = self.model.geom_bodyid[geom2]

            print(
                f"Geom: "
                f"{self.model.geom(geom1).name}"
                f" <--> "
                f"{self.model.geom(geom2).name}"
            )

            print(
                f"Body: "
                f"{self.model.body(body1).name}"
                f" <--> "
                f"{self.model.body(body2).name}"
            )

            print(
                f"Contact distance: "
                f"{contact.dist * 1000:.3f} mm"
            )

    def print_joint_errors(self):

        mujoco.mj_forward(self.model, self.data)

        actual_q = self.robot.get_joint_positions()

        target_q = self.data.ctrl[
            self.robot.actuator_ids
        ].copy()

        velocities = self.robot.get_joint_velocities()

        forces = self.data.actuator_force[
            self.robot.actuator_ids
        ]

        print("\n===== Joint Diagnosis =====")

        for i, name in enumerate(
            self.robot.JOINT_NAMES
        ):

            actuator_id = self.robot.actuator_ids[i]

            error = np.rad2deg(
                actual_q[i] - target_q[i]
            )

            force_min, force_max = (
                self.model.actuator_forcerange[
                    actuator_id
                ]
            )

            force_limited = (
                self.model.actuator_forcelimited[
                    actuator_id
                ]
            )

            saturated = (
                bool(force_limited)
                and (
                    forces[i] <= force_min + 0.01
                    or
                    forces[i] >= force_max - 0.01
                )
            )

            print(f"\nJoint: {name}")

            print(
                f"Target: "
                f"{np.rad2deg(target_q[i]):.3f} deg"
            )

            print(
                f"Actual: "
                f"{np.rad2deg(actual_q[i]):.3f} deg"
            )

            print(f"Error: {error:.3f} deg")

            print(
                f"Velocity: "
                f"{np.rad2deg(velocities[i]):.3f} deg/s"
            )

            print(f"Force: {forces[i]:.3f}")

            print(
                f"Force range: "
                f"[{force_min}, {force_max}]"
            )

            print(f"Saturated: {saturated}")

    def find_collision_free_ik(
        self,
        target_position,
        target_rotation,
        checker,
        attempts=30
    ):

        rng = np.random.default_rng(42)

        joint_limits = self.model.jnt_range[
            self.robot.joint_ids
        ].copy()

        current_q = self.robot.get_joint_positions()

        home_q = np.deg2rad([
            0, -90, 90, -90, -90, 0
        ])

        initial_guesses = [
            current_q,
            home_q,
            np.deg2rad([
                -90, -90, 90, -90, -90, 0
            ]),
            np.deg2rad([
                0, -60, -90, 60, 90, 0
            ])
        ]

        for _ in range(attempts):

            q = rng.uniform(
                joint_limits[:, 0],
                joint_limits[:, 1]
            )

            initial_guesses.append(q)

        solutions = []

        plan_data = mujoco.MjData(self.model)

        for initial_q in initial_guesses:

            plan_data.qpos[:] = self.data.qpos

            plan_data.qpos[
                self.robot.qpos_ids
            ] = np.clip(
                initial_q,
                joint_limits[:, 0],
                joint_limits[:, 1]
            )

            q, success = self.ik.solve(
                plan_data,
                target_position,
                target_rotation,
                max_iterations=500
            )

            if not success:
                continue

            if not checker.is_valid(q):

                print(
                    "IK solution rejected:",
                    checker.last_collision
                )

                continue

            solutions.append(q.copy())

        # 优先选择距离当前关节配置最近的解
        solutions.sort(
            key=lambda q: np.linalg.norm(
                q - current_q
            )
        )

        print(
            "Collision-free IK solutions:",
            len(solutions)
        )

        return solutions

    def move_rrt(
        self,
        target_position,
        target_rotation,
        held_object=None
    ):

        mujoco.mj_forward(
            self.model, self.data
        )

        print("\n===== RRT Motion Planning =====")

        checker = CollisionChecker(
            self.robot,
            held_object=held_object
        )

        start_q = self.robot.get_joint_positions()

        if not checker.is_valid(start_q):

            print(
                "Invalid start configuration:",
                checker.last_collision
            )

            return False

        # 1. 搜索无碰撞IK解
        solutions = self.find_collision_free_ik(
            target_position,
            target_rotation,
            checker
        )

        if not solutions:

            print("No collision-free IK solution")

            return False

        joint_limits = self.model.jnt_range[
            self.robot.joint_ids
        ].copy()

        planner = RRTConnect(
            checker,
            joint_limits,
            step_size=0.15,
            max_iterations=2000
        )

        path = None

        # 2. 尝试多个可行目标配置
        for goal_q in solutions:

            path = planner.plan(
                start_q,
                goal_q
            )

            if path is not None:
                break

        if path is None:

            print("No collision-free RRT path")

            return False

        # 3. 执行规划后的关节路径
        print("\nExecuting RRT path")

        for i in range(1, len(path)):

            distance = np.max(
                np.abs(
                    path[i] - path[i - 1]
                )
            )

            # 根据关节运动距离设置执行时间
            duration = max(
                1.0,
                distance / 0.4
            )

            self.move_joints(
                path[i],
                duration=duration
            )

        self.wait(1.5)

        # 4. 验证最终TCP位姿
        actual_position = (
            self.robot.get_tcp_position()
        )

        actual_rotation = (
            self.robot.get_tcp_rotation()
        )

        position_error = np.linalg.norm(
            target_position - actual_position
        )

        rotation_error = np.linalg.norm(
            Rotation.from_matrix(
                target_rotation
                @ actual_rotation.T
            ).as_rotvec()
        )

        print(
            f"RRT position error: "
            f"{position_error * 1000:.2f} mm"
        )

        print(
            f"RRT rotation error: "
            f"{np.rad2deg(rotation_error):.2f} deg"
        )

        success = (
            position_error < 0.005
            and rotation_error < 0.05
        )

        if not success:

            self.print_contacts()

            self.print_joint_errors()

        return success

    def move_to_joint_pose(
        self,
        target_q,
        held_object=None
    ):

        mujoco.mj_forward(
            self.model, self.data
        )

        target_q = np.asarray(
            target_q, dtype=float
        )

        checker = CollisionChecker(
            self.robot,
            held_object=held_object
        )

        joint_limits = self.model.jnt_range[
            self.robot.joint_ids
        ].copy()

        if (
            np.any(target_q < joint_limits[:, 0])
            or
            np.any(target_q > joint_limits[:, 1])
        ):
            print("Target joint pose exceeds limits")
            return False

        rrt = RRTConnect(
            checker,
            joint_limits,
            step_size=0.15,
            max_iterations=2000
        )

        path = rrt.plan(
            self.robot.get_joint_positions(),
            target_q
        )

        if path is None:

            print("Joint pose planning failed")

            return False

        for i in range(1, len(path)):

            distance = np.max(
                np.abs(
                    path[i] - path[i - 1]
                )
            )

            duration = max(
                1.0,
                distance / 0.4
            )

            self.move_joints(
                path[i],
                duration=duration
            )

        self.wait(1.0)

        actual_q = (
            self.robot.get_joint_positions()
        )

        error = np.max(
            np.abs(actual_q - target_q)
        )

        print(
            "Maximum joint pose error:",
            np.rad2deg(error),
            "deg"
        )

        return error < np.deg2rad(1.0)