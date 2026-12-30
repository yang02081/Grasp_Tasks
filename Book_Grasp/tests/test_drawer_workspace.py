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
# 5. Collision detection
# ==========================================

COLLISION_TOL = 0.0001

ARM_BODY_NAMES = {
    "base",
    "base_link",
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "ee_link",
    "tool0"
}

PAD_BODY_NAMES = {
    "gripper_left_pad",
    "gripper_right_pad",
    "gripper_left_silicone_pad",
    "gripper_right_silicone_pad"
}


def is_robot_body(name):

    return (
        name in ARM_BODY_NAMES
        or name.startswith("gripper_")
    )


def check_collision(
    scene_qpos,
    robot_q,
    target_level,
    allow_handle_contact=False
):

    test_data.qpos[:] = scene_qpos
    test_data.qpos[qpos_ids] = robot_q
    test_data.qvel[:] = 0

    mujoco.mj_forward(model, test_data)

    target_handle = (
        f"{target_level}_drawer_handle"
    )

    for i in range(test_data.ncon):

        contact = test_data.contact[i]

        # 忽略无明显穿透的接触
        if contact.dist >= -COLLISION_TOL:

            continue

        geom1 = contact.geom1
        geom2 = contact.geom2

        body1 = model.geom_bodyid[geom1]
        body2 = model.geom_bodyid[geom2]

        geom1_name = model.geom(geom1).name
        geom2_name = model.geom(geom2).name

        body1_name = model.body(body1).name
        body2_name = model.body(body2).name

        robot1 = is_robot_body(body1_name)
        robot2 = is_robot_body(body2_name)

        # 忽略与机器人无关的接触
        if not robot1 and not robot2:

            continue

        # 允许夹指与当前操作把手接触
        if allow_handle_contact:

            if (
                geom1_name == target_handle
                and body2_name in PAD_BODY_NAMES
            ):

                continue

            if (
                geom2_name == target_handle
                and body1_name in PAD_BODY_NAMES
            ):

                continue

        return False, {
            "body1": body1_name,
            "body2": body2_name,
            "geom1": geom1_name,
            "geom2": geom2_name,
            "distance_mm": contact.dist * 1000
        }

    return True, None

# ==========================================
# 6. Continuous IK
# ==========================================

def solve_ik(
    target_pos,
    target_rot,
    scene_qpos,
    initial_q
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

    initial_q = np.clip(
        initial_q,
        lower + 1e-8,
        upper - 1e-8
    )

    result = least_squares(
        residual,
        initial_q,
        bounds=(lower, upper),
        max_nfev=200,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8
    )

    error = residual(result.x)

    pos_error = (
        np.linalg.norm(error[:3]) * 1000
    )

    rot_error = np.rad2deg(
        np.linalg.norm(error[3:] / 0.15)
    )

    success = (
        pos_error <= 5.0
        and rot_error <= 2.0
    )

    return (
        success,
        result.x.copy(),
        pos_error,
        rot_error
    )

# ==========================================
# 7. Drawer path generation
# ==========================================

DRAWER_TRAVEL = 0.19
PREGRASP_DISTANCE = 0.08
CARTESIAN_STEP = 0.005
MAX_JOINT_CHANGE = 8.0

LEVELS = [
    "top",
    "middle",
    "bottom"
]


def get_scene_qpos(level, displacement):

    scene_qpos = data.qpos.copy()

    for current_level in LEVELS:

        joint_id = model.joint(
            f"{current_level}_drawer_slide"
        ).id

        address = model.jnt_qposadr[joint_id]

        if current_level == level:

            scene_qpos[address] = displacement

        else:

            scene_qpos[address] = 0.0

    return scene_qpos


def generate_drawer_path(
    level,
    pitch_deg=0.0,
    flip=False
    ):

    scene_qpos = get_scene_qpos(
        level,
        0.0
    )

    test_data.qpos[:] = scene_qpos

    mujoco.mj_forward(model, test_data)

    handle_id = model.site(
        f"{level}_drawer_handle_site"
    ).id

    closed_handle = (
        test_data.site_xpos[handle_id].copy()
    )

    direction = np.array([
        0.0, 1.0, 0.0
    ])

    pitch = np.deg2rad(pitch_deg)

    approach_direction = np.array([
        0.0,
        -np.cos(pitch),
        -np.sin(pitch)
    ])

    close_direction = np.array([
        0.0,
        0.0,
        1.0
    ])

    if flip:

        close_direction *= -1

    rotation = make_grasp_rotation(
        approach_direction=approach_direction,
        close_direction=close_direction
    )

    # 夹爪预抓取和撤离方向
    retreat_direction = -approach_direction

    waypoints = []

    # 1. Approach handle

    n = int(np.ceil(
        PREGRASP_DISTANCE / CARTESIAN_STEP
    ))

    for offset in np.linspace(
        PREGRASP_DISTANCE,
        0,
        n + 1
    ):

        waypoints.append({
            "stage": "Approach",
            "position": (
                closed_handle
                + retreat_direction * offset
            ),
            "rotation": rotation,
            "drawer": 0.0,
            "allow_contact": offset <= 0.01
        })

    # 2. Pull drawer

    n = int(np.ceil(
        DRAWER_TRAVEL / CARTESIAN_STEP
    ))

    for displacement in np.linspace(
        0,
        DRAWER_TRAVEL,
        n + 1
    )[1:]:

        waypoints.append({
            "stage": "Pull",
            "position": (
                closed_handle
                + direction * displacement
            ),
            "rotation": rotation,
            "drawer": displacement,
            "allow_contact": True
        })

    # 3. Retreat

    opened_handle = (
        closed_handle
        + direction * DRAWER_TRAVEL
    )

    n = int(np.ceil(
        PREGRASP_DISTANCE / CARTESIAN_STEP
    ))

    for offset in np.linspace(
        0,
        PREGRASP_DISTANCE,
        n + 1
    )[1:]:

        waypoints.append({
            "stage": "Retreat",
            "position": (
                opened_handle
                + retreat_direction * offset
            ),
            "rotation": rotation,
            "drawer": DRAWER_TRAVEL,
            "allow_contact": offset <= 0.01
        })

    return waypoints

# ==========================================
# 8. Interpolated collision detection
# ==========================================

def check_segment(
    level,
    q_start,
    q_end,
    drawer_start,
    drawer_end,
    allow_handle_contact
):

    joint_change = np.max(
        np.abs(np.rad2deg(q_end - q_start))
    )

    drawer_change = abs(
        drawer_end - drawer_start
    )

    n = max(
        1,
        int(np.ceil(joint_change / 1.0)),
        int(np.ceil(drawer_change / 0.002))
    )

    for alpha in np.linspace(
        0,
        1,
        n + 1
    ):

        q = (
            (1 - alpha) * q_start
            + alpha * q_end
        )

        displacement = (
            (1 - alpha) * drawer_start
            + alpha * drawer_end
        )

        scene_qpos = get_scene_qpos(
            level,
            displacement
        )

        valid, collision = check_collision(
            scene_qpos,
            q,
            level,
            allow_handle_contact
        )

        if not valid:

            return False, collision

    return True, None

# ==========================================
# 9. Test one trajectory
# ==========================================

def test_trajectory(
    level,
    waypoints,
    seed,
    path_out=None
):

    if path_out is not None:

        path_out.clear()

    previous_q = None
    previous_drawer = 0.0

    max_pos_error = 0.0
    max_rot_error = 0.0
    max_joint_change = 0.0

    for i, waypoint in enumerate(waypoints):

        scene_qpos = get_scene_qpos(
            level,
            waypoint["drawer"]
        )

        initial_q = (
            seed
            if previous_q is None
            else previous_q
        )

        success, q, pos_error, rot_error = solve_ik(
            waypoint["position"],
            waypoint["rotation"],
            scene_qpos,
            initial_q
        )

        if not success:

            return {
                "success": False,
                "passed": i,
                "stage": waypoint["stage"],
                "reason": "IK failed",
                "position_error_mm": pos_error,
                "rotation_error_deg": rot_error
            }

        max_pos_error = max(
            max_pos_error,
            pos_error
        )

        max_rot_error = max(
            max_rot_error,
            rot_error
        )

        valid, collision = check_collision(
            scene_qpos,
            q,
            level,
            waypoint["allow_contact"]
        )

        if not valid:

            return {
                "success": False,
                "passed": i,
                "stage": waypoint["stage"],
                "reason": "Collision detected",
                "collision": collision
            }

        if previous_q is not None:

            joint_change = np.max(
                np.abs(
                    np.rad2deg(q - previous_q)
                )
            )

            max_joint_change = max(
                max_joint_change,
                joint_change
            )

            if joint_change > MAX_JOINT_CHANGE:

                return {
                    "success": False,
                    "passed": i,
                    "stage": waypoint["stage"],
                    "reason": "Joint discontinuity",
                    "joint_change_deg": joint_change
                }

            valid, collision = check_segment(
                level,
                previous_q,
                q,
                previous_drawer,
                waypoint["drawer"],
                waypoint["allow_contact"]
                or waypoints[i - 1]["allow_contact"]
            )

            if not valid:

                return {
                    "success": False,
                    "passed": i,
                    "stage": waypoint["stage"],
                    "reason": (
                        "Interpolated path collision"
                    ),
                    "collision": collision
                }

        if path_out is not None:

            path_out.append(q.copy())

        previous_q = q.copy()

        previous_drawer = waypoint["drawer"]

    return {
        "success": True,
        "passed": len(waypoints),
        "max_position_error_mm": max_pos_error,
        "max_rotation_error_deg": max_rot_error,
        "max_joint_change_deg": max_joint_change
    }

# ==========================================
# 10. Multi-start trajectory search
# ==========================================

def test_drawer(level):

    print("\n" + "=" * 50)
    print(f"Testing {level.upper()} drawer")
    print("=" * 50)

    # 已通过的抽屉继续使用原来的姿态
    if level != "bottom":

        orientations = [
            (0, False)
        ]

    else:

        orientations = [
            (30, False),
            (30, True),

            (27.5, False),
            (27.5, True),

            (32.5, False),
            (32.5, True),

            (25, False),
            (25, True),

            (35, False),
            (35, True),

            (37.5, False),
            (37.5, True),

            (40, False),
            (40, True),

            (45, False),
            (45, True),

            (50, False),
            (50, True)
        ]

    seeds = [
        home_q,
        observation_q
    ]

    for _ in range(20):

        seeds.append(
            rng.uniform(lower, upper)
        )

    best_result = None

    for pitch_deg, flip in orientations:

        print("\n===== Orientation Candidate =====")

        print("Pitch:", pitch_deg)
        print("Flip:", flip)

        waypoints = generate_drawer_path(
            level,
            pitch_deg=pitch_deg,
            flip=flip
        )

        for i, seed in enumerate(seeds):

            result = test_trajectory(
                level,
                waypoints,
                seed
            )

            result["pitch_deg"] = pitch_deg
            result["flip"] = flip

            print(
                f"Candidate {i + 1}/{len(seeds)}: "
                f"{result['passed']}/{len(waypoints)}"
            )

            if result["success"]:

                print("\nTrajectory found")
                print(result)

                return result

            # 输出所有失败构型的具体原因
            print(
                "Reason:",
                result.get("reason")
            )

            if "collision" in result:

                print(
                    "Collision:",
                    result["collision"]
                )

            if (
                best_result is None
                or result["passed"]
                > best_result["passed"]
            ):

                best_result = result

    print("\nNo valid trajectory found")
    print("Best candidate:", best_result)

    return best_result


# ==========================================
# 11. Run all tests
# ==========================================

if __name__ == "__main__":
    
    results = {}

    for level in LEVELS:

        results[level] = test_drawer(level)


    print("\n===== FINAL RESULT =====")

    passed = 0

    for level, result in results.items():

        success = result["success"]

        if success:

            passed += 1

        print(f"\n{level.upper()} drawer")

        for key, value in result.items():

            print(f"{key}: {value}")


    print("\n===== SUMMARY =====")

    print(f"Passed drawers: {passed}/3")

    print("Test success:", passed == 3)