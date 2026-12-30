import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


class InverseKinematics:

    JOINT_NAMES = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint"
    ]

    def __init__(self, model):

        self.model = model

        # 独立的仿真数据，用于IK计算
        self.ik_data = mujoco.MjData(model)

        self.tcp_id = model.site("gripper_pinch").id

        self.joint_ids = np.array([
            model.joint(name).id
            for name in self.JOINT_NAMES
        ])

        self.qpos_ids = model.jnt_qposadr[
            self.joint_ids
        ]

        self.dof_ids = model.jnt_dofadr[
            self.joint_ids
        ]

    def solve(
        self,
        data,
        target_position,
        target_rotation=None,
        max_iterations=200,
        position_tolerance=0.001,
        rotation_tolerance=0.02,
        damping=0.05,
        step_size=0.5
    ):

        target_position = np.asarray(
            target_position, dtype=float
        ).reshape(3)

        if target_rotation is not None:
            target_rotation = np.asarray(
                target_rotation, dtype=float
            ).reshape(3, 3)

        # 复制实际机器人状态
        self.ik_data.qpos[:] = data.qpos
        self.ik_data.qvel[:] = 0

        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros((3, self.model.nv))

        for iteration in range(max_iterations):

            mujoco.mj_forward(
                self.model, self.ik_data
            )

            # 当前TCP位置
            current_position = (
                self.ik_data.site_xpos[self.tcp_id]
            )

            # 位置误差
            pos_error = (
                target_position - current_position
            )

            # 计算TCP雅可比矩阵
            mujoco.mj_jacSite(
                self.model,
                self.ik_data,
                jac_pos,
                jac_rot,
                self.tcp_id
            )

            # 只提取UR5六个关节对应的列
            J_pos = jac_pos[:, self.dof_ids]

            if target_rotation is not None:

                current_rotation = (
                    self.ik_data.site_xmat[
                        self.tcp_id
                    ].reshape(3, 3)
                )

                # 世界坐标系下的旋转误差
                rot_error = Rotation.from_matrix(
                    target_rotation @ current_rotation.T
                ).as_rotvec()

                J_rot = jac_rot[:, self.dof_ids]

                # 位置与姿态联合求解
                J = np.vstack([J_pos, J_rot])

                error = np.concatenate([
                    pos_error,
                    rot_error
                ])

                converged = (
                    np.linalg.norm(pos_error)
                    < position_tolerance
                    and
                    np.linalg.norm(rot_error)
                    < rotation_tolerance
                )

            else:

                # 只控制位置
                J = J_pos
                error = pos_error

                converged = (
                    np.linalg.norm(pos_error)
                    < position_tolerance
                )

            if converged:

                return (
                    self.ik_data.qpos[
                        self.qpos_ids
                    ].copy(),
                    True
                )

            # Damped Least Squares
            dq = J.T @ np.linalg.solve(
                J @ J.T
                + damping**2 * np.eye(J.shape[0]),
                error
            )

            # 限制单次迭代的角度变化
            dq = np.clip(dq, -0.1, 0.1)

            # 更新关节角度
            self.ik_data.qpos[self.qpos_ids] += (
                step_size * dq
            )

            # 关节限位
            for joint_id, qpos_id in zip(
                self.joint_ids,
                self.qpos_ids
            ):

                if self.model.jnt_limited[joint_id]:

                    lower, upper = (
                        self.model.jnt_range[joint_id]
                    )

                    self.ik_data.qpos[qpos_id] = (
                        np.clip(
                            self.ik_data.qpos[qpos_id],
                            lower,
                            upper
                        )
                    )

        # 达到最大迭代次数，未收敛
        return (
            self.ik_data.qpos[self.qpos_ids].copy(),
            False
        )