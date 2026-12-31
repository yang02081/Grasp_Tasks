import sys
import time
import argparse

from pathlib import Path

import numpy as np

import mujoco
import mujoco.viewer


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src")
)

from book_models import (
    BOOK_CONFIGS,
    add_test_books
)


# ==========================================
# 命令行参数
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--headless",
    action="store_true"
)

args = parser.parse_args()


# ==========================================
# 1. 创建基础测试场景
# ==========================================

xml = """
<mujoco model="book_model_test">

    <option
        timestep="0.002"
        gravity="0 0 -9.81"
        impratio="10"
        cone="elliptic"
    />

    <worldbody>

        <light
            pos="0.5 0 1.5"
            dir="0 0 -1"
            diffuse="0.9 0.9 0.9"
        />

        <geom
            name="floor"
            type="plane"
            size="2 2 0.1"
            rgba="0.35 0.35 0.35 1"
        />

        <geom
            name="work_table"
            type="box"
            pos="0.55 -0.075 0.05"
            size="0.35 0.525 0.05"
            rgba="0.55 0.45 0.35 1"
            friction="1.0 0.005 0.0001"
        />

        <camera
            name="overhead_camera"
            pos="0.55 -0.075 1.25"
            quat="1 0 0 0"
            fovy="60"
        />

    </worldbody>

</mujoco>
"""


spec = mujoco.MjSpec.from_string(xml)


# ==========================================
# 2. 添加三本书
# ==========================================

TABLE_HEIGHT = 0.10

books = add_test_books(

    spec,

    table_height=TABLE_HEIGHT
)


# ==========================================
# 3. 编译MuJoCo模型
# ==========================================

model = spec.compile()

data = mujoco.MjData(model)

mujoco.mj_forward(
    model,
    data
)


print("\n===== BOOK MODEL INFORMATION =====")

print("Number of books:", len(books))

print("Model nq:", model.nq)

print("Model nv:", model.nv)

print("Model nu:", model.nu)


# ==========================================
# 4. 输出书本属性
# ==========================================

for book in books:

    print("\nBook:", book["name"])

    print(
        "Size (mm):",
        np.array([

            book["length"],

            book["width"],

            book["thickness"]

        ]) * 1000
    )

    print(
        "Cover area (cm^2):",
        book["area"] * 10000
    )

    print(
        "Configured mass (kg):",
        book["mass"]
    )

    body_id = model.body(
        book["name"]
    ).id

    print(
        "Compiled mass (kg):",
        model.body_mass[body_id]
    )


# ==========================================
# 5. 物理稳定性评价
# ==========================================

def evaluate_stability():

    mujoco.mj_forward(model, data)

    print("\n===== BOOK STABILITY TEST =====")

    all_success = True

    for book in books:

        name = book["name"]

        body_id = model.body(name).id

        position = data.xpos[body_id].copy()

        rotation = data.xmat[
            body_id
        ].reshape(3, 3)

        velocity = data.cvel[body_id].copy()

        angular_speed = np.linalg.norm(
            velocity[:3]
        )

        linear_speed = np.linalg.norm(
            velocity[3:]
        )

        expected_z = (

            TABLE_HEIGHT

            + book["thickness"] / 2.0
        )

        height_error = abs(

            position[2] - expected_z
        )

        # 检查书本是否水平

        vertical_alignment = np.clip(

            rotation[2, 2],

            -1.0,

            1.0
        )

        tilt_deg = np.rad2deg(

            np.arccos(
                vertical_alignment
            )
        )

        # 检查书本质量

        mass_error = abs(

            model.body_mass[body_id]

            - book["mass"]
        )

        # 检查书本与桌面的接触

        table_geom_id = model.geom(
            "work_table"
        ).id

        book_geom_id = model.geom(
            f"{name}_collision"
        ).id

        table_contact = False

        for i in range(data.ncon):

            contact = data.contact[i]

            geom_pair = {

                int(contact.geom1),

                int(contact.geom2)
            }

            if geom_pair == {

                table_geom_id,

                book_geom_id
            }:

                table_contact = True

                break

        # 验收条件

        success = bool(

            height_error < 0.001

            and tilt_deg < 1.0

            and linear_speed < 0.001

            and angular_speed < 0.01

            and mass_error < 1e-6

            and table_contact
        )

        print("\nBook:", name)

        print(
            "Final position:",
            position
        )

        print(
            "Height error (mm):",
            height_error * 1000
        )

        print(
            "Tilt angle (deg):",
            tilt_deg
        )

        print(
            "Linear speed (m/s):",
            linear_speed
        )

        print(
            "Angular speed (rad/s):",
            angular_speed
        )

        print(
            "Table contact:",
            table_contact
        )

        print(
            "Mass error (kg):",
            mass_error
        )

        print(
            "Stability success:",
            success
        )

        all_success = (
            all_success and success
        )

    print("\n===== FINAL RESULT =====")

    print(
        "All books stable:",
        all_success
    )

    return all_success


# ==========================================
# 6. 仿真运行
# ==========================================

settling_time = 3.0

steps = int(

    np.ceil(

        settling_time
        / model.opt.timestep
    )
)


if args.headless:

    for _ in range(steps):

        mujoco.mj_step(
            model,
            data
        )

    test_success = evaluate_stability()

else:

    with mujoco.viewer.launch_passive(

        model,

        data

    ) as viewer:

        viewer.cam.lookat[:] = [

            0.55,

            0.20,

            0.10
        ]

        viewer.cam.distance = 0.9

        viewer.cam.azimuth = 90

        viewer.cam.elevation = -55

        for _ in range(steps):

            if not viewer.is_running():

                raise RuntimeError(
                    "Viewer closed before test completed"
                )

            mujoco.mj_step(
                model,
                data
            )

            viewer.sync()

            time.sleep(
                model.opt.timestep
            )

        test_success = evaluate_stability()

        # 保持最终画面，不再推进物理仿真

        while viewer.is_running():

            viewer.sync()

            time.sleep(0.02)


if not test_success:

    raise RuntimeError(
        "Book stability test failed"
    )