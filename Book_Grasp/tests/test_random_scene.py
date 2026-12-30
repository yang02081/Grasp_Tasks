import sys
import json
from pathlib import Path

import mujoco
import mujoco.viewer


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "src")
)

from build_robot import build_robot

from build_scene import (
    add_random_fruit_scene
)

from scene_randomizer import SceneRandomizer


# 可以通过命令行指定随机种子
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42

randomizer = SceneRandomizer(seed)

fruits = randomizer.generate(10)


# 构建随机场景
model, data = build_robot(
    scene_builder=lambda spec:
        add_random_fruit_scene(spec, fruits)
)


# 等待水果稳定
for _ in range(
    int(2.0 / model.opt.timestep)
):

    mujoco.mj_step(model, data)


mujoco.mj_forward(model, data)


print("\n===== Random Scene =====")

print("Seed:", seed)

print("Number of fruits:", len(fruits))


for fruit in fruits:

    body_id = model.body(
        fruit["name"]
    ).id

    fruit["settled_position"] = (
        data.xpos[body_id].tolist()
    )

    fruit["settled_quaternion"] = (
        data.xquat[body_id].tolist()
    )

    print(
        fruit["name"],
        "scale =", round(fruit["scale"], 3),
        "position =", fruit["settled_position"]
    )


# 保存初始场景
output_dir = (
    ROOT
    / "results"
    / "initial_conditions"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_file = (
    output_dir
    / f"scene_{seed}.json"
)

initial_state = {

    "seed": seed,

    "fruits": fruits,

    "qpos": data.qpos.tolist(),

    "qvel": data.qvel.tolist(),

    "ctrl": data.ctrl.tolist(),

    "act": data.act.tolist(),

    "time": float(data.time)
}

with open(output_file, "w") as f:

    json.dump(
        initial_state,
        f,
        indent=4
    )

print("\nSaved scene:", output_file)

print("\nBodies:", model.nbody)
print("Joints:", model.njnt)
print("DoF:", model.nv)
print("Actuators:", model.nu)


mujoco.viewer.launch(model, data)