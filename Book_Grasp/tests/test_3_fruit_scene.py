import sys
from pathlib import Path

import mujoco
import mujoco.viewer


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "src")
)

from build_robot import build_robot
from build_scene import add_3_fruit_scene


model, data = build_robot(
    scene_builder=add_3_fruit_scene
)

# 等待水果在桌面上稳定
for _ in range(
    int(2.0 / model.opt.timestep)
):

    mujoco.mj_step(model, data)


mujoco.mj_forward(model, data)

print("\n===== Scene Information =====")

print("Bodies:", model.nbody)
print("Joints:", model.njnt)
print("DoF:", model.nv)
print("Actuators:", model.nu)


print("\n===== Fruit Positions =====")

fruit_names = [
    "apple_0",
    "orange_0",
    "banana_0"
]

for name in fruit_names:

    body_id = model.body(name).id

    print(
        name,
        data.xpos[body_id]
    )

    print(
        "Gravity compensation:",
        model.body_gravcomp[body_id]
    )


print("\n===== Contacts =====")

for contact in data.contact[:data.ncon]:

    print(
        model.geom(contact.geom1).name,
        "<-->",
        model.geom(contact.geom2).name
    )


mujoco.viewer.launch(model, data)