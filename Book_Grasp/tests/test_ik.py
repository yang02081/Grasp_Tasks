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
from inverse_kinematics import InverseKinematics


model, data = build_robot()

robot = RobotController(model, data)
ik = InverseKinematics(model)

# 更新机器人运动学状态
mujoco.mj_forward(model, data)

# 获取初始TCP位姿
start_position = robot.get_tcp_position()
start_rotation = robot.get_tcp_rotation()

print("Initial TCP position:", start_position)

print("Initial TCP rotation:")
print(start_rotation)

# 定义多个测试目标
targets = [
    start_position + np.array([0, 0, 0.05]),
    start_position + np.array([0, 0.05, 0.05]),
    start_position + np.array([0, 0.05, 0]),
    start_position
]

with mujoco.viewer.launch_passive(
    model, data
) as viewer:

    robot.open_gripper()

    for target in targets:

        if not viewer.is_running():
            break

        print("\nTarget TCP:", target)

        # 计算逆运动学，保持初始夹爪姿态
        target_q, success = ik.solve(
            data,
            target_position=target,
            target_rotation=start_rotation
        )

        if not success:

            print("IK failed to converge")
            continue

        print("IK successful")

        print(
            "Target joint angles:",
            np.rad2deg(target_q)
        )

        # 当前实际关节角度
        start_q = robot.get_joint_positions()

        # 使用平滑插值执行运动
        duration = 2.0

        steps = max(
            1,
            int(duration / model.opt.timestep)
        )

        for i in range(steps):

            if not viewer.is_running():
                break

            step_start = time.perf_counter()

            s = (i + 1) / steps

            # 五次多项式平滑插值
            alpha = (
                10 * s**3
                - 15 * s**4
                + 6 * s**5
            )

            q = (
                start_q
                + alpha * (target_q - start_q)
            )

            robot.set_joint_positions(q)

            robot.step()

            viewer.sync()

            remaining = (
                model.opt.timestep
                - (time.perf_counter() - step_start)
            )

            if remaining > 0:
                time.sleep(remaining)

        # 保持目标角度，等待机械臂稳定
        robot.set_joint_positions(target_q)

        for _ in range(
            int(1.0 / model.opt.timestep)
        ):

            if not viewer.is_running():
                break

            robot.step()
            viewer.sync()

            time.sleep(model.opt.timestep)

        mujoco.mj_forward(model, data)

        actual_position = robot.get_tcp_position()

        position_error = np.linalg.norm(
            target - actual_position
        )

        print("Actual TCP:", actual_position)

        print(
            f"Execution error: "
            f"{position_error * 1000:.2f} mm"
        )

    print("\nAll target tests finished.")

    # 保持窗口打开
    while viewer.is_running():

        robot.step()
        viewer.sync()

        time.sleep(model.opt.timestep)