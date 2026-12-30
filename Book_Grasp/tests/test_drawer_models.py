import sys
import time
import json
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

from drawer_models import (
    DRAWER_CONFIG,
    DRAWER_LEVELS,
    add_drawer_cabinet
)


# ==========================================
# 1. 命令行参数
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--headless",
    action="store_true"
)

args = parser.parse_args()


# ==========================================
# 2. 输出目录
# ==========================================

output_dir = (
    ROOT
    / "results"
    / "drawer_model_test"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 3. 创建基础仿真场景
# ==========================================

xml = """
<mujoco model="drawer_model_test">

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
        />

    </worldbody>

</mujoco>
"""


spec = mujoco.MjSpec.from_string(xml)


# ==========================================
# 4. 添加三层抽屉柜
# ==========================================

add_drawer_cabinet(

    spec,

    position=[
        0.55,
        -0.43,
        0.10
    ]
)


model = spec.compile()

data = mujoco.MjData(model)

mujoco.mj_forward(
    model,
    data
)


# ==========================================
# 5. 获取抽屉关节索引
# ==========================================

LEVELS = [
    "top",
    "middle",
    "bottom"
]

joint_ids = {}

qpos_ids = {}

dof_ids = {}


for level in LEVELS:

    joint_name = (
        f"{level}_drawer_slide"
    )

    joint_id = model.joint(
        joint_name
    ).id

    joint_ids[level] = joint_id

    qpos_ids[level] = int(
        model.jnt_qposadr[joint_id]
    )

    dof_ids[level] = int(
        model.jnt_dofadr[joint_id]
    )


# ==========================================
# 6. 读取抽屉状态
# ==========================================

def get_drawer_position(level):

    return float(
        data.qpos[qpos_ids[level]]
    )


def get_drawer_velocity(level):

    return float(
        data.qvel[dof_ids[level]]
    )


def get_all_drawer_positions():

    return {

        level: get_drawer_position(level)

        for level in LEVELS
    }


def print_drawer_states():

    for level in LEVELS:

        print(

            f"{level:8s}: "

            f"{get_drawer_position(level) * 1000:.3f} mm"
        )


# ==========================================
# 7. 仿真推进
# ==========================================

def step_simulation(
    duration,
    viewer=None
):

    steps = int(

        np.ceil(

            duration

            / model.opt.timestep
        )
    )

    for _ in range(steps):

        if (
            viewer is not None
            and not viewer.is_running()
        ):

            raise RuntimeError(
                "Viewer closed before test completed"
            )

        mujoco.mj_step(
            model,
            data
        )

        if viewer is not None:

            viewer.sync()

            time.sleep(
                model.opt.timestep
            )

    mujoco.mj_forward(
        model,
        data
    )


# ==========================================
# 8. 对单个抽屉施加测试外力
# ==========================================

def apply_drawer_force(
    level,
    force,
    duration,
    viewer=None
):

    data.qfrc_applied[:] = 0.0

    data.qfrc_applied[
        dof_ids[level]
    ] = force

    try:

        step_simulation(

            duration,

            viewer
        )

    finally:

        # 测试完成后撤销所有外力

        data.qfrc_applied[:] = 0.0


# ==========================================
# 9. 检查其他抽屉是否受到影响
# ==========================================

def check_other_drawers(
    target_level,
    reference
):

    errors = []

    for level in LEVELS:

        if level == target_level:
            continue

        error = abs(

            get_drawer_position(level)

            - reference[level]
        )

        errors.append(error)

    return max(
        errors,
        default=0.0
    )


# ==========================================
# 10. 单个抽屉完整开关测试
# ==========================================

def test_drawer(
    level,
    viewer=None
):

    print("\n" + "=" * 50)

    print(
        f"TESTING {level.upper()} DRAWER"
    )

    print("=" * 50)

    travel = DRAWER_CONFIG["travel"]

    reference = get_all_drawer_positions()

    initial_position = (
        get_drawer_position(level)
    )

    # ======================================
    # A. 初始关闭状态
    # ======================================

    initial_closed = bool(

        abs(initial_position) < 0.001
    )

    print(
        "Initial position (mm):",
        initial_position * 1000
    )

    print(
        "Initially closed:",
        initial_closed
    )

    # ======================================
    # B. 施加正向外力，拉开抽屉
    # ======================================

    print("\n--- OPENING ---")

    apply_drawer_force(

        level=level,

        force=3.0,

        duration=1.5,

        viewer=viewer
    )

    maximum_open_position = (
        get_drawer_position(level)
    )

    print(
        "Position under force (mm):",
        maximum_open_position * 1000
    )

    # 撤销外力后等待稳定

    step_simulation(
        1.0,
        viewer
    )

    open_position = (
        get_drawer_position(level)
    )

    open_velocity = (
        get_drawer_velocity(level)
    )

    open_success = bool(

        abs(open_position - travel)
        < 0.003
    )

    stable_open = bool(

        abs(open_velocity)
        < 0.001
    )

    open_limit_success = bool(

        maximum_open_position
        <= travel + 0.003
    )

    other_error_open = (
        check_other_drawers(
            level,
            reference
        )
    )

    print(
        "Stable open position (mm):",
        open_position * 1000
    )

    print(
        "Open velocity (m/s):",
        open_velocity
    )

    print(
        "Opening success:",
        open_success
    )

    print(
        "Open stability:",
        stable_open
    )

    print(
        "Opening limit success:",
        open_limit_success
    )

    print(
        "Other drawer displacement (mm):",
        other_error_open * 1000
    )

    print("\nCurrent drawer positions:")

    print_drawer_states()

    # 保持打开状态，便于观察

    step_simulation(
        1.0,
        viewer
    )

    open_drift = abs(

        get_drawer_position(level)

        - open_position
    )

    stable_open = bool(

        stable_open

        and open_drift < 0.001
    )

    # ======================================
    # C. 施加反向外力，关闭抽屉
    # ======================================

    print("\n--- CLOSING ---")

    apply_drawer_force(

        level=level,

        force=-3.0,

        duration=1.5,

        viewer=viewer
    )

    minimum_close_position = (
        get_drawer_position(level)
    )

    step_simulation(
        1.0,
        viewer
    )

    close_position = (
        get_drawer_position(level)
    )

    close_velocity = (
        get_drawer_velocity(level)
    )

    close_success = bool(

        abs(close_position)
        < 0.001
    )

    stable_closed = bool(

        abs(close_velocity)
        < 0.001
    )

    close_limit_success = bool(

        minimum_close_position >= -0.003
    )

    other_error_close = (
        check_other_drawers(
            level,
            reference
        )
    )

    independence_success = bool(

        max(
            other_error_open,
            other_error_close
        ) < 0.001
    )

    print(
        "Final close position (mm):",
        close_position * 1000
    )

    print(
        "Close velocity (m/s):",
        close_velocity
    )

    print(
        "Closing success:",
        close_success
    )

    print(
        "Closed stability:",
        stable_closed
    )

    print(
        "Closing limit success:",
        close_limit_success
    )

    print(
        "Independent motion:",
        independence_success
    )

    print("\nCurrent drawer positions:")

    print_drawer_states()

    # ======================================
    # D. 综合成功判断
    # ======================================

    success = bool(

        initial_closed

        and open_success

        and stable_open

        and open_limit_success

        and close_success

        and stable_closed

        and close_limit_success

        and independence_success
    )

    result = {

        "drawer": level,

        "initial_closed":
            initial_closed,

        "opening_success":
            open_success,

        "open_position_mm":
            open_position * 1000,

        "open_velocity_m_s":
            open_velocity,

        "open_drift_mm":
            open_drift * 1000,

        "open_limit_success":
            open_limit_success,

        "stable_open":
            stable_open,

        "closing_success":
            close_success,

        "close_position_mm":
            close_position * 1000,

        "close_velocity_m_s":
            close_velocity,

        "close_limit_success":
            close_limit_success,

        "stable_closed":
            stable_closed,

        "other_drawer_displacement_mm":
            max(
                other_error_open,
                other_error_close
            ) * 1000,

        "independence_success":
            independence_success,

        "success":
            success
    }

    print(
        f"\n{level.upper()} DRAWER SUCCESS:",
        success
    )

    return result


# ==========================================
# 11. 完整测试流程
# ==========================================

def run_tests(viewer=None):

    print("\n===== DRAWER MODEL INFORMATION =====")

    print("Model nq:", model.nq)

    print("Model nv:", model.nv)

    print("Model nu:", model.nu)

    print("Number of drawers:", len(LEVELS))

    mass_success = True

    for level in LEVELS:

        body_id = model.body(
            f"{level}_drawer"
        ).id

        mass = float(
            model.body_mass[body_id]
        )

        mass_error = abs(

            mass

            - DRAWER_CONFIG["mass"]
        )

        mass_success = bool(

            mass_success

            and mass_error < 1e-6
        )

        print(
            f"{level} drawer mass (kg):",
            mass
        )

    # 初始稳定

    step_simulation(
        2.0,
        viewer
    )

    print("\n===== INITIAL DRAWER STATES =====")

    print_drawer_states()

    results = []

    # 每次只测试一个抽屉

    for level in LEVELS:

        result = test_drawer(

            level,

            viewer
        )

        results.append(result)

    # ======================================
    # 最终全局状态验证
    # ======================================

    final_positions = (
        get_all_drawer_positions()
    )

    all_closed = bool(

        all(

            abs(position) < 0.001

            for position
            in final_positions.values()
        )
    )

    dimensions_success = bool(

        model.nq == 3

        and model.nv == 3

        and model.nu == 0
    )

    test_success = bool(

        all(

            result["success"]

            for result in results
        )

        and all_closed

        and mass_success

        and dimensions_success
    )

    print("\n===== FINAL RESULT =====")

    print("Top drawer:", results[0]["success"])

    print("Middle drawer:", results[1]["success"])

    print("Bottom drawer:", results[2]["success"])

    print("Mass verification:", mass_success)

    print(
        "Model dimensions correct:",
        dimensions_success
    )

    print("All drawers closed:", all_closed)

    print("Test success:", test_success)

    report = {

        "model_nq": int(model.nq),

        "model_nv": int(model.nv),

        "model_nu": int(model.nu),

        "mass_success": mass_success,

        "drawers": results,

        "final_positions_mm": {

            level: position * 1000

            for level, position
            in final_positions.items()
        },

        "all_drawers_closed": all_closed,

        "test_success": test_success
    }

    with open(

        output_dir / "result.json",

        "w"

    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    print(
        "Results saved:",
        output_dir
    )

    return test_success


# ==========================================
# 12. 执行程序
# ==========================================

if args.headless:

    test_success = run_tests()

else:

    with mujoco.viewer.launch_passive(

        model,

        data

    ) as viewer:

        viewer.cam.lookat[:] = [

            0.55,

            -0.32,

            0.25
        ]

        viewer.cam.distance = 0.85

        viewer.cam.azimuth = 90

        viewer.cam.elevation = -20

        test_success = run_tests(
            viewer
        )

        # 保持最终画面
        # 不再推进仿真时间

        while viewer.is_running():

            viewer.sync()

            time.sleep(0.02)


if not test_success:

    raise RuntimeError(
        "Drawer model test failed"
    )