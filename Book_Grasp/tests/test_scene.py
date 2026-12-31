import sys
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "src")
)

from build_robot import build_robot
from build_scene import add_task1_scene
from robot_controller import RobotController


# 构建完整场景
model, data = build_robot(
    scene_builder=add_task1_scene
)

robot = RobotController(model, data)

apple_id = model.body("apple_0").id

bin_id = model.site(
    "apple_bin_target"
).id

mujoco.mj_forward(model, data)


print("\n===== Scene Information =====")

print("Bodies:", model.nbody)
print("Joints:", model.njnt)
print("DoF:", model.nv)
print("Actuators:", model.nu)


print("\n===== Object Information =====")

print(
    "Apple position:",
    data.xpos[apple_id]
)

print(
    "Bin target:",
    data.site_xpos[bin_id]
)

print(
    "TCP position:",
    robot.get_tcp_position()
)

print(
    "Apple gravity compensation:",
    model.body_gravcomp[apple_id]
)


# 仿真2秒，等待苹果稳定落到桌面
for _ in range(
    int(2.0 / model.opt.timestep)
):
    mujoco.mj_step(model, data)


mujoco.mj_forward(model, data)


print("\n===== After Settling =====")

print(
    "Apple position:",
    data.xpos[apple_id]
)

print(
    "TCP position:",
    robot.get_tcp_position()
)

print("Contact count:", data.ncon)


# 检查接触物体
for i in range(data.ncon):

    contact = data.contact[i]

    geom1 = model.geom(contact.geom1).name
    geom2 = model.geom(contact.geom2).name

    print(
        geom1,
        "<-->",
        geom2
    )


# 启动仿真窗口
mujoco.viewer.launch(model, data)