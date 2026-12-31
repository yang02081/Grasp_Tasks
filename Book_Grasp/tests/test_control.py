import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from build_robot import build_robot
from robot_controller import RobotController


model, data = build_robot()

robot = RobotController(model, data)

home_q = robot.get_joint_positions()

start_time = data.time

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        step_start = time.perf_counter()

        t = data.time - start_time

        target = home_q.copy()

        # 0-3秒：保持初始姿态
        if t < 3:

            robot.open_gripper()

        # 3-6秒：底座旋转
        elif t < 6:

            target[0] += np.deg2rad(30)
            robot.open_gripper()

        # 6-9秒：返回初始姿态并闭合夹爪
        elif t < 9:

            robot.close_gripper()

        # 9-12秒：肘关节运动
        elif t < 12:

            target[2] += np.deg2rad(20)
            robot.close_gripper()

        # 12-15秒：返回并打开夹爪
        elif t < 15:

            robot.open_gripper()

        else:

            start_time = data.time

        robot.set_joint_positions(target)

        robot.step()

        viewer.sync()

        remaining = model.opt.timestep - (
            time.perf_counter() - step_start
        )

        if remaining > 0:
            time.sleep(remaining)