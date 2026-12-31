import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_robot import build_robot
from build_scene import add_random_fruit_scene
from scene_randomizer import SceneRandomizer
from robot_controller import RobotController
from camera import RGBDCamera


fruits = SceneRandomizer(42).generate(10)

model, data = build_robot(
    scene_builder=lambda spec:
        add_random_fruit_scene(spec, fruits)
)

robot = RobotController(model, data)

# 等待水果稳定
for _ in range(int(2.0 / model.opt.timestep)):
    mujoco.mj_step(model, data)

# 独立测试状态
test_data = mujoco.MjData(model)
test_data.qpos[:] = data.qpos
test_data.ctrl[:] = data.ctrl

camera = RGBDCamera(model, test_data)

# 候选观测姿态
poses = {
    "Home": [
        0, -90, 90, -90, -90, 0
    ],

    "Observation 1": [
        90, -90, 90, -90, -90, 0
    ],

    "Observation 2": [
        -90, -90, 90, -90, -90, 0
    ],

    "Observation 3": [
        180, -90, 90, -90, -90, 0
    ]
}

fig, axes = plt.subplots(
    2, 2, figsize=(12, 9)
)

output_dir = ROOT / "results" / "images"

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

for ax, (name, angles) in zip(
    axes.flat, poses.items()
):

    q = np.deg2rad(angles)

    test_data.qpos[robot.qpos_ids] = q

    mujoco.mj_forward(model, test_data)

    rgb, depth = camera.capture()

    ax.imshow(rgb)
    ax.set_title(name)
    ax.axis("off")

    filename = name.lower().replace(" ", "_")

    cv2.imwrite(
        str(output_dir / f"{filename}.png"),
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    )

plt.tight_layout()

plt.savefig(
    output_dir / "observation_pose_comparison.png",
    dpi=150
)

camera.close()

plt.show()