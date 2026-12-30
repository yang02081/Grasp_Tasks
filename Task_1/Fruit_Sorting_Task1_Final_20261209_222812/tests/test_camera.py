import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "src")
)

from build_robot import build_robot
from build_scene import add_random_fruit_scene
from scene_randomizer import SceneRandomizer
from camera import RGBDCamera


# 使用已经成功的Seed 42
fruits = SceneRandomizer(42).generate(10)

model, data = build_robot(
    scene_builder=lambda spec:
        add_random_fruit_scene(spec, fruits)
)


# 等待水果稳定
for _ in range(
    int(2.0 / model.opt.timestep)
):

    mujoco.mj_step(model, data)


camera = RGBDCamera(
    model,
    data,
    width=640,
    height=480
)


rgb, depth = camera.capture()


print("\n===== Camera Information =====")

print("RGB shape:", rgb.shape)

print("Depth shape:", depth.shape)

print("\nCamera intrinsics:")
print(camera.get_intrinsics())

print("\nCamera extrinsics:")
print(camera.get_extrinsics())

print("\nDepth range:")
print("Min:", np.min(depth))
print("Max:", np.max(depth))


# 保存图片
output_dir = ROOT / "results" / "images"

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


cv2.imwrite(
    str(output_dir / "seed42_rgb.png"),
    cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )
)


np.save(
    output_dir / "seed42_depth.npy",
    depth
)


# 显示RGB和深度图
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.imshow(rgb)
plt.title("RGB Image")
plt.axis("off")


plt.subplot(1, 2, 2)

plt.imshow(depth, cmap="viridis")
plt.title("Depth Image")
plt.colorbar(label="Depth (m)")
plt.axis("off")


plt.tight_layout()

plt.savefig(
    output_dir / "seed42_rgbd.png",
    dpi=150
)

camera.close()

plt.show()