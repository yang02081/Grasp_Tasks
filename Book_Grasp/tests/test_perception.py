import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import matplotlib.pyplot as plt
import csv



ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "src")
)

from build_robot import build_robot
from build_scene import add_random_fruit_scene
from scene_randomizer import SceneRandomizer
from robot_controller import RobotController
from camera import RGBDCamera
from perception import FruitPerception
from perception_evaluator import PerceptionEvaluator

seed = (
    int(sys.argv[1])
    if len(sys.argv) > 1
    else 42
)

fruits = SceneRandomizer(seed).generate(10)

model, data = build_robot(
    scene_builder=lambda spec:
        add_random_fruit_scene(spec, fruits)
)

robot = RobotController(model, data)

# 水果自然落到桌面
for _ in range(
    int(2.0 / model.opt.timestep)
):
    mujoco.mj_step(model, data)

# 独立观测状态
test_data = mujoco.MjData(model)

test_data.qpos[:] = data.qpos
test_data.ctrl[:] = data.ctrl

# Observation 1
observation_q = np.deg2rad([
    90, -90, 90, -90, -90, 0
])

test_data.qpos[
    robot.qpos_ids
] = observation_q

mujoco.mj_forward(
    model,
    test_data
)

camera = RGBDCamera(
    model,
    test_data
)

perception = FruitPerception(
    camera
)

rgb, depth = camera.capture()

detections, annotated, masks = (
    perception.detect(rgb, depth)
)

# 视觉定位精度评估
evaluator = PerceptionEvaluator(
    model,
    test_data
)

evaluation_results = evaluator.evaluate(
    detections,
    fruits
)

# =========================
# 输出检测结果
# =========================

print("\n===== Vision Detection =====")

counts = {
    "apple": 0,
    "orange": 0,
    "banana": 0
}

for detection in detections:

    fruit_type = detection["type"]

    counts[fruit_type] += 1

    print(
        f"ID: {detection['detection_id']}"
    )

    print("Type:", fruit_type)

    print(
        "Position:",
        np.round(
            detection["position"], 5
        )
    )

    print(
        "Yaw:",
        round(
            np.rad2deg(detection["yaw"]),
            2
        ),
        "deg"
    )

    print(
        "Diameter:",
        detection["diameter"]
    )

    print(
        "Contour area:",
        detection["area"]
    )

    print("-" * 35)

print("\n===== Detection Summary =====")

for fruit_type, count in counts.items():

    print(
        f"{fruit_type}: {count}"
    )

print(
    "Total detected:",
    len(detections)
)



# =========================
# 保存检测结果
# =========================

output_dir = (
    ROOT / "results" / "images"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

cv2.imwrite(
    str(
        output_dir
        / f"seed{seed}_detection.png"
    ),
    annotated
)

for name, mask in masks.items():

    cv2.imwrite(
        str(
            output_dir
            / f"seed{seed}_{name}_mask.png"
        ),
        mask
    )

csv_path = (
    output_dir
    / f"seed{seed}_perception_errors.csv"
)

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Object",
        "Type",
        "X_Error_mm",
        "Y_Error_mm",
        "Z_Error_mm",
        "XY_Error_mm",
        "3D_Error_mm",
        "Yaw_Error_deg"
    ])

    for result in evaluation_results:

        writer.writerow([
            result["name"],
            result["type"],
            *result["error_xyz_mm"],
            result["xy_error_mm"],
            result["error_3d_mm"],
            result["yaw_error_deg"]
        ])

print("Evaluation saved:", csv_path)

# =========================
# 可视化
# =========================

fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 9)
)

axes[0, 0].imshow(rgb)
axes[0, 0].set_title("Original RGB")

axes[0, 1].imshow(
    masks["workspace"],
    cmap="gray"
)
axes[0, 1].set_title("Workspace Filter")

axes[0, 2].imshow(
    cv2.cvtColor(
        annotated,
        cv2.COLOR_BGR2RGB
    )
)
axes[0, 2].set_title("Fruit Detection")

axes[1, 0].imshow(
    masks["apple"],
    cmap="gray"
)
axes[1, 0].set_title("Apple Mask")

axes[1, 1].imshow(
    masks["orange"],
    cmap="gray"
)
axes[1, 1].set_title("Orange Mask")

axes[1, 2].imshow(
    masks["banana"],
    cmap="gray"
)
axes[1, 2].set_title("Banana Mask")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    output_dir
    / f"seed{seed}_perception.png",
    dpi=150
)

camera.close()

plt.show()