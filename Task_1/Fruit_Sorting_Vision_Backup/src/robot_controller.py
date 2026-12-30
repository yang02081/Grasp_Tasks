import mujoco
import numpy as np


class RobotController:

    JOINT_NAMES = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint"
    ]

    def __init__(self, model, data):

        self.model = model
        self.data = data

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

        self.actuator_ids = np.array([
            model.actuator(name + "_act").id
            for name in self.JOINT_NAMES
        ])

        self.gripper_id = model.actuator(
            "gripper_fingers_actuator"
        ).id

        self.tcp_id = model.site(
            "gripper_pinch"
        ).id

    def get_joint_positions(self):

        return self.data.qpos[
            self.qpos_ids
        ].copy()

    def get_joint_velocities(self):

        return self.data.qvel[
            self.dof_ids
        ].copy()

    def set_joint_positions(self, q):

        q = np.asarray(q, dtype=float)

        if q.shape != (6,):
            raise ValueError("Expected 6 joint angles")

        self.data.ctrl[self.actuator_ids] = q

    def open_gripper(self):

        self.data.ctrl[self.gripper_id] = 0

    def close_gripper(self):

        self.data.ctrl[self.gripper_id] = 255

    def set_gripper(self, value):

        self.data.ctrl[self.gripper_id] = np.clip(
            value, 0, 255
        )

    def get_tcp_position(self):

        return self.data.site_xpos[
            self.tcp_id
        ].copy()

    def get_tcp_rotation(self):

        return self.data.site_xmat[
            self.tcp_id
        ].reshape(3, 3).copy()

    def step(self):

        mujoco.mj_step(
            self.model,
            self.data
        )