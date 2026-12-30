from pathlib import Path
import sys

import numpy as np
import mujoco

from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_robot import build_robot
from build_book_scene import add_book_scene


# ==========================================
# 1. Build model
# ==========================================

model, data = build_robot(
    scene_builder=add_book_scene
)

# 独立的诊断数据，不修改实际仿真状态
test_data = mujoco.MjData(model)
test_data.qpos[:] = data.qpos

mujoco.mj_forward(model, test_data)


# ==========================================
# 2. Robot configuration
# ==========================================

JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint"
]

joint_ids = np.array([
    model.joint(name).id
    for name in JOINT_NAMES
])

qpos_ids = model.jnt_qposadr[joint_ids]

lower = np.where(
    model.jnt_limited[joint_ids],
    model.jnt_range[joint_ids, 0],
    -2 * np.pi
)

upper = np.where(
    model.jnt_limited[joint_ids],
    model.jnt_range[joint_ids, 1],
    2 * np.pi
)

tcp_id = model.site("gripper_pinch").id

home_q = data.qpos[qpos_ids].copy()

observation_q = np.deg2rad([
    90, -90, 90, -90, -90, 0
])

rng = np.random.default_rng(42)

LEVELS = ["top", "middle", "bottom"]


# ==========================================
# 3. Detect gripper closing axis
# ==========================================

left_id = model.body("gripper_left_pad").id
right_id = model.body("gripper_right_pad").id

pad_direction = (
    test_data.xpos[left_id]
    - test_data.xpos[right_id]
)

tcp_rotation = (
    test_data.site_xmat[tcp_id]
    .reshape(3, 3)
)

local_direction = tcp_rotation.T @ pad_direction

closing_axis = int(
    np.argmax(np.abs(local_direction[:2]))
)

print("\n===== Gripper Configuration =====")
print("Local pad direction:", local_direction)
print("Closing axis:", ["X", "Y"][closing_axis])


# ==========================================
# 4. Generate target rotation
# ==========================================

def normalize(v):

    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def make_grasp_rotation(
    approach_direction,
    close_direction
):

    z = normalize(approach_direction)

    closing = np.asarray(
        close_direction,
        dtype=float
    )

    # 确保闭合方向与接近方向垂直
    closing = closing - np.dot(closing, z) * z
    closing = normalize(closing)

    if closing_axis == 0:

        x = closing
        y = normalize(np.cross(z, x))

    else:

        y = closing
        x = normalize(np.cross(y, z))

    return np.column_stack([x, y, z])


# ==========================================
# 5. Independent IK diagnostic
# ==========================================

def solve_pose(
    target_pos,
    target_rot,
    scene_qpos
):

    def residual(q):

        test_data.qpos[:] = scene_qpos
        test_data.qpos[qpos_ids] = q

        mujoco.mj_kinematics(model, test_data)

        actual_pos = (
            test_data.site_xpos[tcp_id].copy()
        )

        actual_rot = (
            test_data.site_xmat[tcp_id]
            .reshape(3, 3)
        )

        pos_error = actual_pos - target_pos

        rot_error = Rotation.from_matrix(
            target_rot @ actual_rot.T
        ).as_rotvec()

        return np.concatenate([
            pos_error,
            0.15 * rot_error
        ])

    seeds = [
        home_q,
        observation_q
    ]

    for _ in range(12):

        seeds.append(
            rng.uniform(lower, upper)
        )

    best_q = None
    best_score = np.inf
    best_position_error = np.inf
    best_rotation_error = np.inf

    for seed in seeds:

        seed = np.clip(
            seed,
            lower + 1e-8,
            upper - 1e-8
        )

        result = least_squares(
            residual,
            seed,
            bounds=(lower, upper),
            max_nfev=200,
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8
        )

        error = residual(result.x)

        position_error = (
            np.linalg.norm(error[:3]) * 1000
        )

        rotation_error = np.rad2deg(
            np.linalg.norm(error[3:] / 0.15)
        )

        score = (
            position_error / 5.0
            + rotation_error / 2.0
        )

        if score < best_score:

            best_score = score
            best_q = result.x.copy()

            best_position_error = position_error
            best_rotation_error = rotation_error

        if (
            position_error <= 5.0
            and rotation_error <= 2.0
        ):

            return (
                True,
                result.x.copy(),
                position_error,
                rotation_error
            )

    return (
        False,
        best_q,
        best_position_error,
        best_rotation_error
    )


# ==========================================
# 6. Test helper
# ==========================================

results = []


def test_pose(
    name,
    position,
    rotation,
    scene_qpos
):

    success, q, pos_error, rot_error = solve_pose(
        position,
        rotation,
        scene_qpos
    )

    results.append({
        "name": name,
        "success": bool(success),
        "position_error": pos_error,
        "rotation_error": rot_error
    })

    status = "PASS" if success else "FAIL"

    print(
        f"{name:35s} "
        f"{status:5s} | "
        f"Position: {pos_error:8.3f} mm | "
        f"Rotation: {rot_error:8.3f} deg"
    )

    if not success:

        print("  Target:", position)

    return success


# ==========================================
# 7. Set drawer configurations
# ==========================================

def drawer_configuration(open_level=None):

    qpos = data.qpos.copy()

    for level in LEVELS:

        joint = model.joint(
            f"{level}_drawer_slide"
        )

        address = model.jnt_qposadr[joint.id]

        if level == open_level:

            qpos[address] = 0.19

        else:

            qpos[address] = 0.0

    return qpos


def update_scene(qpos):

    test_data.qpos[:] = qpos
    test_data.qvel[:] = 0

    mujoco.mj_forward(model, test_data)


closed_scene = drawer_configuration()


# ==========================================
# 8. Book grasp workspace
# ==========================================

print("\n===== Book Grasp Workspace =====")

BOOK_NAMES = [
    "book_small",
    "book_medium",
    "book_large"
]

for name in BOOK_NAMES:

    update_scene(closed_scene)

    geom_id = model.geom(
        f"{name}_collision"
    ).id

    position = (
        test_data.geom_xpos[geom_id].copy()
    )

    book_rot = (
        test_data.geom_xmat[geom_id]
        .reshape(3, 3)
        .copy()
    )

    # 沿书本局部 Y 方向夹紧短边
    rotation = make_grasp_rotation(
        approach_direction=[0, 0, -1],
        close_direction=book_rot[:, 1]
    )

    pregrasp = position + np.array([
        0, 0, 0.10
    ])

    grasp = position.copy()

    test_pose(
        f"{name}_pregrasp",
        pregrasp,
        rotation,
        closed_scene
    )

    test_pose(
        f"{name}_grasp",
        grasp,
        rotation,
        closed_scene
    )


# ==========================================
# 9. Drawer handle workspace
# ==========================================

print("\n===== Drawer Handle Workspace =====")

handle_rotation = make_grasp_rotation(
    approach_direction=[0, -1, 0],
    close_direction=[0, 0, 1]
)

for level in LEVELS:

    handle_id = model.site(
        f"{level}_drawer_handle_site"
    ).id

    # ----- Closed drawer -----

    update_scene(closed_scene)

    closed_handle = (
        test_data.site_xpos[handle_id].copy()
    )

    closed_pregrasp = closed_handle + np.array([
        0, 0.08, 0
    ])

    test_pose(
        f"{level}_closed_pregrasp",
        closed_pregrasp,
        handle_rotation,
        closed_scene
    )

    test_pose(
        f"{level}_closed_handle",
        closed_handle,
        handle_rotation,
        closed_scene
    )

    # ----- Open drawer -----

    opened_scene = drawer_configuration(
        open_level=level
    )

    update_scene(opened_scene)

    opened_handle = (
        test_data.site_xpos[handle_id].copy()
    )

    opened_retreat = opened_handle + np.array([
        0, 0.08, 0
    ])

    test_pose(
        f"{level}_opened_handle",
        opened_handle,
        handle_rotation,
        opened_scene
    )

    test_pose(
        f"{level}_opened_retreat",
        opened_retreat,
        handle_rotation,
        opened_scene
    )

def main():

    results = {}

    for book_name in BOOK_NAMES:

        results[book_name] = test_book(
            book_name
        )

    print("\n===== FINAL RESULT =====")

    passed = 0

    for book_name, result in results.items():

        print("\n", book_name.upper())

        print("-" * 40)

        for key, value in result.items():

            if key == "joint_path":

                continue

            print(f"{key}: {value}")

        if result["success"]:

            passed += 1

    print("\n===== SUMMARY =====")

    print(

        f"Passed books: {passed}/{len(BOOK_NAMES)}"

    )

    print(

        "Workspace test success:",

        passed == len(BOOK_NAMES)

    )


if __name__ == "__main__":

    main()