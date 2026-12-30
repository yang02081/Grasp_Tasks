import mujoco
import numpy as np


class CollisionChecker:

    def __init__(self, robot, held_object=None):

        self.robot = robot
        self.model = robot.model
        self.data = robot.data

        self.check_data = mujoco.MjData(self.model)

        self.robot_bodies = set()

        base_id = self.model.body("base_link").id

        # 获取机器人所有子刚体
        for bid in range(1, self.model.nbody):

            parent = bid

            while parent > 0:

                if parent == base_id:
                    self.robot_bodies.add(bid)
                    break

                parent = self.model.body_parentid[parent]

        self.held_id = None

        self.reference_qpos = self.data.qpos.copy()

        mujoco.mj_forward(self.model, self.data)

        # 记录被抓取水果相对于TCP的位姿
        if held_object is not None:

            self.held_id = self.model.body(
                held_object
            ).id

            tcp_p = robot.get_tcp_position()
            tcp_R = robot.get_tcp_rotation()

            object_p = self.data.xpos[
                self.held_id
            ].copy()

            object_R = self.data.xmat[
                self.held_id
            ].reshape(3, 3).copy()

            self.relative_p = (
                tcp_R.T @ (object_p - tcp_p)
            )

            self.relative_R = tcp_R.T @ object_R

            joint_id = self.model.jnt_bodyid.tolist().index(
                self.held_id
            )

            self.object_qpos_id = (
                self.model.jnt_qposadr[joint_id]
            )

        self.last_collision = None

    def is_valid(self, q):

        self.last_collision = None

        # 恢复环境参考状态
        self.check_data.qpos[:] = self.reference_qpos

        self.check_data.qvel[:] = 0

        # 设置候选机械臂关节配置
        self.check_data.qpos[
            self.robot.qpos_ids
        ] = q

        mujoco.mj_forward(
            self.model,
            self.check_data
        )

        # 如果机器人抓着水果，
        # 让水果在规划状态中跟随TCP
        if self.held_id is not None:

            tcp_id = self.robot.tcp_id

            tcp_p = self.check_data.site_xpos[tcp_id]

            tcp_R = self.check_data.site_xmat[
                tcp_id
            ].reshape(3, 3)

            object_p = (
                tcp_p + tcp_R @ self.relative_p
            )

            object_R = (
                tcp_R @ self.relative_R
            )

            quat = np.zeros(4)

            mujoco.mju_mat2Quat(
                quat,
                object_R.flatten()
            )

            adr = self.object_qpos_id

            self.check_data.qpos[
                adr:adr + 3
            ] = object_p

            self.check_data.qpos[
                adr + 3:adr + 7
            ] = quat

            mujoco.mj_forward(
                self.model,
                self.check_data
            )

        # 检查碰撞
        for contact in self.check_data.contact[
            :self.check_data.ncon
        ]:

            g1 = int(contact.geom1)
            g2 = int(contact.geom2)

            if g1 < 0 or g2 < 0:
                continue

            if contact.dist > 0:
                continue

            b1 = int(self.model.geom_bodyid[g1])
            b2 = int(self.model.geom_bodyid[g2])

            robot1 = b1 in self.robot_bodies
            robot2 = b2 in self.robot_bodies

            held1 = b1 == self.held_id
            held2 = b2 == self.held_id

            name1 = self.model.body(b1).name
            name2 = self.model.body(b2).name

            # 允许夹指与被抓取水果接触
            if (robot1 and held2) or (robot2 and held1):

                robot_name = name1 if robot1 else name2

                if robot_name in (
                    "gripper_left_pad",
                    "gripper_right_pad",
                    "gripper_left_silicone_pad",
                    "gripper_right_silicone_pad"
                ):
                    continue

            # 忽略与机器人及被抓水果无关的接触
            if not (
                robot1 or robot2 or held1 or held2
            ):
                continue

            self.last_collision = (
                name1,
                name2,
                self.model.geom(g1).name,
                self.model.geom(g2).name
            )

            return False

        return True

    def edge_valid(self, q1, q2, resolution=0.025):

        q1 = np.asarray(q1)
        q2 = np.asarray(q2)

        distance = np.max(
            np.abs(q2 - q1)
        )

        steps = max(
            1,
            int(np.ceil(distance / resolution))
        )

        for alpha in np.linspace(
            0, 1, steps + 1
        ):

            q = q1 + alpha * (q2 - q1)

            if not self.is_valid(q):
                return False

        return True