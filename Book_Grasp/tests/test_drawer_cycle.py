import argparse
import time

from contextlib import nullcontext

import numpy as np
import mujoco
import mujoco.viewer

import test_drawer_workspace as ws


parser = argparse.ArgumentParser()

parser.add_argument(
    "--headless",
    action="store_true"
)

parser.add_argument(
    "--level",
    choices=["top", "middle", "bottom"],
    default="top"
)

parser.add_argument(
    "--pitch",
    type=float,
    default=None
)

parser.add_argument(
    "--flip",
    action="store_true"
)

parser.add_argument(
    "--duration",
    type=float,
    default=0.15
)

parser.add_argument(
    "--pad-friction",
    type=float,
    default=None
)

args = parser.parse_args()

if args.level == "bottom" and args.pitch is None:

    parser.error(
        "Please specify the verified bottom drawer pitch"
    )

if args.duration <= 0:

    parser.error(
        "Duration must be positive"
    )


# ==========================================
# 1. Configuration
# ==========================================

LEVEL = args.level

PITCH_DEG = (
    args.pitch
    if args.pitch is not None
    else 0.0
)

FLIP = args.flip

WAYPOINT_DURATION = args.duration

OPEN_THRESHOLD = 0.18
CLOSED_THRESHOLD = 0.005

model = ws.model
data = ws.data

# ==========================================
# Gripper pad friction optimization
# ==========================================

PAD_GEOM_NAMES = [
    "gripper_right_pad1",
    "gripper_right_pad2",
    "gripper_left_pad1",
    "gripper_left_pad2"
]

if args.pad_friction is not None:

    print("\n===== GRIPPER FRICTION ADJUSTMENT =====")

    for name in PAD_GEOM_NAMES:

        geom_id = model.geom(name).id

        old_friction = (
            model.geom_friction[geom_id].copy()
        )

        model.geom_friction[geom_id, 0] = (
            args.pad_friction
        )

        print(
            name,
            old_friction,
            "->",
            model.geom_friction[geom_id]
        )

# ===

qpos_ids = ws.qpos_ids
tcp_id = ws.tcp_id

dt = model.opt.timestep


actuator_ids = np.array([

    model.actuator(
        name + "_act"
    ).id

    for name in ws.JOINT_NAMES

])


gripper_id = model.actuator(
    "gripper_fingers_actuator"
).id

gripper_open = model.actuator_ctrlrange[
    gripper_id, 0
]

gripper_close = model.actuator_ctrlrange[
    gripper_id, 1
]


drawer_id = model.joint(
    f"{LEVEL}_drawer_slide"
).id

drawer_qpos_id = model.jnt_qposadr[
    drawer_id
]


handle_geom_id = model.geom(
    f"{LEVEL}_drawer_handle"
).id

print("\n===== FRICTION CONFIGURATION =====")

for i in range(model.ngeom):

    geom_name = model.geom(i).name

    body_id = model.geom_bodyid[i]

    body_name = model.body(body_id).name

    if (
        "gripper_left_pad" in body_name
        or "gripper_right_pad" in body_name
        or "silicone_pad" in body_name
        or geom_name == f"{LEVEL}_drawer_handle"
    ):

        print("\nGeom:", geom_name)

        print("Body:", body_name)

        print(
            "Friction:",
            model.geom_friction[i]
        )

        print(
            "Priority:",
            model.geom_priority[i]
        )

        print(
            "Contact dimension:",
            model.geom_condim[i]
        )

print("\n===== CONFIGURATION =====")

print("Drawer:", LEVEL)
print("Pitch:", PITCH_DEG)
print("Flip:", FLIP)

print(
    "Gripper control range:",
    gripper_open,
    gripper_close
)

print("Simulation timestep:", dt)

# ==========================================
# 2. Generate trajectory
# ==========================================

print("\n===== TRAJECTORY PLANNING =====")


waypoints = ws.generate_drawer_path(
    LEVEL,
    pitch_deg=PITCH_DEG,
    flip=FLIP
)

seeds = [
    ws.home_q,
    ws.observation_q
]

for _ in range(20):

    seeds.append(

        ws.rng.uniform(
            ws.lower,
            ws.upper
        )

    )


joint_path = []

planning_success = False


for i, seed in enumerate(seeds):

    result = ws.test_trajectory(
        LEVEL,
        waypoints,
        seed,
        path_out=joint_path
    )

    print(
        f"Candidate {i + 1}: "
        f"{result['passed']}/{len(waypoints)}"
    )

    if result["success"]:

        planning_success = True

        break


if not planning_success:

    raise RuntimeError(
        "No collision-free drawer trajectory"
    )


print(
    "Trajectory waypoints:",
    len(joint_path)
)

print("Planning success:", planning_success)

# ==========================================
# 3. Motion execution
# ==========================================

viewer = None
step_count = 0


def step():

    global step_count

    mujoco.mj_step(model, data)

    step_count += 1

    if viewer is not None:

        if not viewer.is_running():

            raise RuntimeError(
                "Viewer closed"
            )

        if step_count % 10 == 0:

            viewer.sync()

            time.sleep(10 * dt)


def hold(duration):

    n_steps = int(
        np.ceil(duration / dt)
    )

    for _ in range(n_steps):

        step()


def move_joint(
    target_q,
    duration=WAYPOINT_DURATION
):

    start_q = data.ctrl[
        actuator_ids
    ].copy()

    n_steps = max(
        1,
        int(np.ceil(duration / dt))
    )

    for i in range(n_steps):

        alpha = (i + 1) / n_steps

        command = (
            (1 - alpha) * start_q
            + alpha * target_q
        )

        data.ctrl[
            actuator_ids
        ] = command

        step()


def move_gripper(target, duration=0.5):

    start = data.ctrl[gripper_id]

    n_steps = max(
        1,
        int(np.ceil(duration / dt))
    )

    for i in range(n_steps):

        alpha = (i + 1) / n_steps

        data.ctrl[gripper_id] = (
            (1 - alpha) * start
            + alpha * target
        )

        step()


def get_drawer_position():

    return float(
        data.qpos[drawer_qpos_id]
    )

# ==========================================
# 4. Handle contact verification
# ==========================================

LEFT_PAD_BODIES = {
    "gripper_left_pad",
    "gripper_left_silicone_pad"
}

RIGHT_PAD_BODIES = {
    "gripper_right_pad",
    "gripper_right_silicone_pad"
}


def get_handle_contact():

    mujoco.mj_forward(model, data)

    left_force = 0.0
    right_force = 0.0

    for i in range(data.ncon):

        contact = data.contact[i]

        g1 = contact.geom1
        g2 = contact.geom2

        if g1 == handle_geom_id:

            finger_geom = g2

        elif g2 == handle_geom_id:

            finger_geom = g1

        else:

            continue

        body_id = model.geom_bodyid[
            finger_geom
        ]

        body_name = model.body(
            body_id
        ).name

        force = np.zeros(6)

        mujoco.mj_contactForce(
            model,
            data,
            i,
            force
        )

        normal_force = max(
            0.0,
            float(force[0])
        )

        if body_name in LEFT_PAD_BODIES:

            left_force += normal_force

        if body_name in RIGHT_PAD_BODIES:

            right_force += normal_force

    left_contact = left_force > 0.1

    right_contact = right_force > 0.1

    return (
        left_contact,
        right_contact,
        left_force,
        right_force
    )

# ==========================================
# 5. Execution collision check
# ==========================================

def verify_collision(allow_handle_contact):

    scene_qpos = data.qpos.copy()

    robot_q = data.qpos[
        qpos_ids
    ].copy()

    valid, collision = ws.check_collision(
        scene_qpos,
        robot_q,
        LEVEL,
        allow_handle_contact
    )

    if not valid:

        print("\n===== UNEXPECTED COLLISION =====")

        print(collision)

        raise RuntimeError(
            "Execution collision detected"
        )


def check_other_drawers():

    for level in ["top", "middle", "bottom"]:

        if level == LEVEL:

            continue

        joint_id = model.joint(
            f"{level}_drawer_slide"
        ).id

        address = model.jnt_qposadr[
            joint_id
        ]

        displacement = data.qpos[address]

        if abs(displacement) > CLOSED_THRESHOLD:

            raise RuntimeError(
                f"{level} drawer unexpectedly moved"
            )

# ==========================================
# 6. Physical drawer opening
# ==========================================

def run_test():

    # 本阶段从已经验证无碰撞的预抓取构型开始
    # 仅在仿真初始化时设置一次机械臂关节位置

    data.qpos[qpos_ids] = joint_path[0]

    data.qvel[:] = 0

    data.ctrl[actuator_ids] = joint_path[0]

    data.ctrl[gripper_id] = gripper_open

    mujoco.mj_forward(model, data)

    hold(1.0)

    initial_drawer = get_drawer_position()

    if abs(initial_drawer) > CLOSED_THRESHOLD:

        raise RuntimeError(
            "Target drawer is not initially closed"
        )

    check_other_drawers()

    print("\n===== INITIAL STATE =====")

    print(
        "Drawer position (mm):",
        initial_drawer * 1000
    )

    verify_collision(False)


    # --------------------------------------
    # Stage 1: Approach handle
    # --------------------------------------

    print("\n[1] Approach handle")

    for i, waypoint in enumerate(waypoints):

        if waypoint["stage"] != "Approach":

            continue

        move_joint(joint_path[i])

        verify_collision(
            waypoint["allow_contact"]
        )

    hold(0.5)

    mujoco.mj_forward(model, data)

    approach_index = max(

        i for i, wp in enumerate(waypoints)

        if wp["stage"] == "Approach"

    )

    target_tcp = waypoints[
        approach_index
    ]["position"]

    actual_tcp = data.site_xpos[
        tcp_id
    ].copy()

    position_error = np.linalg.norm(
        actual_tcp - target_tcp
    ) * 1000

    print("Target TCP:", target_tcp)
    print("Actual TCP:", actual_tcp)

    print(
        "TCP position error (mm):",
        position_error
    )

    if position_error > 5.0:

        raise RuntimeError(
            "Handle approach error too large"
        )


    # --------------------------------------
    # Stage 2: Close gripper
    # --------------------------------------

    print("\n[2] Grasp handle")

    move_gripper(
        gripper_close,
        duration=0.8
    )

    hold(0.7)

    left, right, lf, rf = (
        get_handle_contact()
    )

    print("Left contact:", left)
    print("Right contact:", right)

    print("Left force (N):", lf)
    print("Right force (N):", rf)

    grasp_success = left and right

    print(
        "Handle grasp success:",
        grasp_success
    )

    if not grasp_success:

        raise RuntimeError(
            "Failed to grasp handle"
        )

    verify_collision(True)


    # --------------------------------------
    # Stage 3: Pull drawer
    # --------------------------------------

    print("\n[3] Pull drawer")

    max_tracking_error = 0.0

    pull_count = 0

    for i, waypoint in enumerate(waypoints):

        if waypoint["stage"] != "Pull":

            continue

        move_joint(joint_path[i])

        pull_count += 1

        mujoco.mj_forward(model, data)

        actual_drawer = get_drawer_position()

        tracking_error = abs(
            actual_drawer - waypoint["drawer"]
        )

        left, right, lf, rf = get_handle_contact()

        if (
            tracking_error > 0.015
            or not left
            or not right
        ):

            actual_tcp = data.site_xpos[
                tcp_id
            ].copy()

            tcp_error = np.linalg.norm(
                actual_tcp
                - waypoint["position"]
            )

            print("\n[WARNING] Push tracking abnormal")

            print(
                "Target drawer (mm):",
                waypoint["drawer"] * 1000
            )

            print(
                "Actual drawer (mm):",
                actual_drawer * 1000
            )

            print(
                "Drawer tracking error (mm):",
                tracking_error * 1000
            )

            print(
                "TCP tracking error (mm):",
                tcp_error * 1000
            )

            print("Left contact:", left)
            print("Right contact:", right)

            print("Left force (N):", lf)
            print("Right force (N):", rf)

        left, right, lf, rf = get_handle_contact()

        if (
            tracking_error > 0.015
            or not left
            or not right
        ):

            actual_tcp = data.site_xpos[
                tcp_id
            ].copy()

            tcp_error = np.linalg.norm(
                actual_tcp
                - waypoint["position"]
            )

            print("\n[WARNING] Push tracking abnormal")

            print(
                "Target drawer (mm):",
                waypoint["drawer"] * 1000
            )

            print(
                "Actual drawer (mm):",
                actual_drawer * 1000
            )

            print(
                "Drawer tracking error (mm):",
                tracking_error * 1000
            )

            print(
                "TCP tracking error (mm):",
                tcp_error * 1000
            )

            print("Left contact:", left)
            print("Right contact:", right)

            print("Left force (N):", lf)
            print("Right force (N):", rf)

        max_tracking_error = max(
            max_tracking_error,
            tracking_error
        )

        verify_collision(True)

        check_other_drawers()

        if pull_count % 5 == 0:

            print(
                f"Target: "
                f"{waypoint['drawer'] * 1000:.2f} mm | "
                f"Actual: "
                f"{actual_drawer * 1000:.2f} mm"
            )

    hold(0.8)

    opened_position = get_drawer_position()

    left, right, lf, rf = (
        get_handle_contact()
    )

    print(
        "Opened position (mm):",
        opened_position * 1000
    )

    print("Left contact after pull:", left)
    print("Right contact after pull:", right)

    pull_success = (
        opened_position >= OPEN_THRESHOLD
        and left
        and right
    )

    if not pull_success:

        raise RuntimeError(
            "Physical drawer opening failed"
        )


    # --------------------------------------
    # Stage 4: Release handle
    # --------------------------------------

    print("\n[4] Release handle")

    move_gripper(
        gripper_open,
        duration=0.8
    )

    hold(0.5)


    # --------------------------------------
    # Stage 5: Retreat
    # --------------------------------------

    print("\n[5] Retreat")

    for i, waypoint in enumerate(waypoints):

        if waypoint["stage"] != "Retreat":

            continue

        move_joint(joint_path[i])

        verify_collision(
            waypoint["allow_contact"]
        )

    hold(1.0)


    # --------------------------------------
    # Stage 6: Verification
    # --------------------------------------

    final_position = get_drawer_position()

    check_other_drawers()

    left, right, lf, rf = (
        get_handle_contact()
    )

    release_success = (
        not left and not right
    )

    drawer_open_success = (
        final_position >= OPEN_THRESHOLD
    )

    test_success = (

        grasp_success

        and pull_success

        and release_success

        and drawer_open_success

    )


    print("\n===== FINAL RESULT =====")

    print("Drawer:", LEVEL)

    print("Planning success:", planning_success)

    print("Handle grasp success:", grasp_success)

    print("Pull success:", pull_success)

    print("Release success:", release_success)

    print(
        "Initial drawer position (mm):",
        initial_drawer * 1000
    )

    print(
        "Final drawer position (mm):",
        final_position * 1000
    )

    print(
        "Opening distance (mm):",
        (final_position - initial_drawer) * 1000
    )

    print(
        "Maximum drawer tracking error (mm):",
        max_tracking_error * 1000
    )

    print("Other drawers closed:", True)

    print(
        "Drawer open success:",
        drawer_open_success
    )

    print("Test success:", test_success)

    if not test_success:

        raise RuntimeError(
            "Drawer opening test failed"
        )

# ==========================================
# 7. Generate drawer closing trajectory
# ==========================================

def generate_closing_path():

    mujoco.mj_forward(model, data)

    opened_displacement = get_drawer_position()

    if opened_displacement < OPEN_THRESHOLD:

        raise RuntimeError(
            "Drawer is not sufficiently open"
        )

    handle_site_id = model.site(
        f"{LEVEL}_drawer_handle_site"
    ).id

    # 获取当前实际把手位置
    opened_handle = (
        data.site_xpos[handle_site_id].copy()
    )

    direction = np.array([
        0.0, 1.0, 0.0
    ])

    closed_handle = (
        opened_handle
        - direction * opened_displacement
    )

    # 复用开启阶段已经通过验证的姿态
    rotation = waypoints[0]["rotation"].copy()

    retreat_direction = -rotation[:, 2]

    closing_waypoints = []

    # --------------------------------------
    # 1. Approach opened handle
    # --------------------------------------

    n = int(np.ceil(
        ws.PREGRASP_DISTANCE
        / ws.CARTESIAN_STEP
    ))

    for offset in np.linspace(
        ws.PREGRASP_DISTANCE,
        0,
        n + 1
    ):

        closing_waypoints.append({

            "stage": "Approach",

            "position": (
                opened_handle
                + retreat_direction * offset
            ),

            "rotation": rotation,

            "drawer": opened_displacement,

            "allow_contact": offset <= 0.01

        })


    # --------------------------------------
    # 2. Push drawer closed
    # --------------------------------------

    n = int(np.ceil(
        opened_displacement
        / ws.CARTESIAN_STEP
    ))

    for displacement in np.linspace(
        opened_displacement,
        0,
        n + 1
    )[1:]:

        closing_waypoints.append({

            "stage": "Push",

            "position": (
                closed_handle
                + direction * displacement
            ),

            "rotation": rotation,

            "drawer": displacement,

            "allow_contact": True

        })


    # --------------------------------------
    # 3. Retreat
    # --------------------------------------

    n = int(np.ceil(
        ws.PREGRASP_DISTANCE
        / ws.CARTESIAN_STEP
    ))

    for offset in np.linspace(
        0,
        ws.PREGRASP_DISTANCE,
        n + 1
    )[1:]:

        closing_waypoints.append({

            "stage": "Retreat",

            "position": (
                closed_handle
                + retreat_direction * offset
            ),

            "rotation": rotation,

            "drawer": 0.0,

            "allow_contact": offset <= 0.01

        })

    return closing_waypoints


# ==========================================
# 8. Closing trajectory planning
# ==========================================

def plan_closing_trajectory():

    print("\n===== CLOSING TRAJECTORY PLANNING =====")

    closing_waypoints = generate_closing_path()

    current_q = data.qpos[
        qpos_ids
    ].copy()

    closing_joint_path = []

    result = ws.test_trajectory(
        LEVEL,
        closing_waypoints,
        current_q,
        path_out=closing_joint_path
    )

    print("Planning result:", result)

    if not result["success"]:

        raise RuntimeError(
            "Closing trajectory planning failed"
        )

    # 检查当前构型到第一个路径点的连接
    joint_change = np.max(

        np.abs(np.rad2deg(
            closing_joint_path[0] - current_q
        ))

    )

    if joint_change > ws.MAX_JOINT_CHANGE:

        raise RuntimeError(
            "Initial closing joint discontinuity"
        )

    current_drawer = get_drawer_position()

    valid, collision = ws.check_segment(

        LEVEL,

        current_q,

        closing_joint_path[0],

        current_drawer,

        current_drawer,

        False

    )

    if not valid:

        print("Initial path collision:", collision)

        raise RuntimeError(
            "Closing initial connection invalid"
        )


    print(
        "Closing waypoints:",
        len(closing_joint_path)
    )

    print("Closing planning success:", True)

    return (
        closing_waypoints,
        closing_joint_path
    )

# ==========================================
# 9. Physical drawer closing
# ==========================================
def diagnose_handle_slip(
    target_position,
    target_displacement,
    reference_relative
):

    left, right, lf, rf = get_handle_contact()

    handle_site_id = model.site(
        f"{LEVEL}_drawer_handle_site"
    ).id

    handle_position = data.site_xpos[
        handle_site_id
    ].copy()

    tcp_position = data.site_xpos[
        tcp_id
    ].copy()

    tcp_rotation = data.site_xmat[
        tcp_id
    ].reshape(3, 3)

    # 把手中心在夹爪局部坐标系中的位置
    relative_position = (
        tcp_rotation.T
        @ (handle_position - tcp_position)
    )

    relative_change = (
        relative_position
        - reference_relative
    )

    tcp_error = np.linalg.norm(
        tcp_position - target_position
    )

    drawer_error = abs(
        get_drawer_position()
        - target_displacement
    )

    print("\n===== PUSH DIAGNOSIS =====")

    print(
        "Target drawer (mm):",
        target_displacement * 1000
    )

    print(
        "Actual drawer (mm):",
        get_drawer_position() * 1000
    )

    print(
        "Drawer error (mm):",
        drawer_error * 1000
    )

    print(
        "TCP tracking error (mm):",
        tcp_error * 1000
    )

    print(
        "Handle relative position (mm):",
        relative_position * 1000
    )

    print(
        "Handle relative change XYZ (mm):",
        relative_change * 1000
    )

    print(
        "Relative displacement (mm):",
        np.linalg.norm(relative_change) * 1000
    )

    print("Left contact:", left)
    print("Right contact:", right)

    print("Left force (N):", lf)
    print("Right force (N):", rf)


def run_close_test():

    print("\n" + "=" * 50)

    print("PHYSICAL DRAWER CLOSING")

    print("=" * 50)

    initial_position = get_drawer_position()

    print(
        "Initial opened position (mm):",
        initial_position * 1000
    )

    check_other_drawers()

    (
        closing_waypoints,
        closing_joint_path

    ) = plan_closing_trajectory()


    # --------------------------------------
    # Stage 1: Approach opened handle
    # --------------------------------------

    print("\n[1] Approach opened handle")

    for i, waypoint in enumerate(
        closing_waypoints
    ):

        if waypoint["stage"] != "Approach":

            continue

        move_joint(
            closing_joint_path[i]
        )

        verify_collision(
            waypoint["allow_contact"]
        )

    hold(0.5)

    mujoco.mj_forward(model, data)

    approach_index = max(

        i for i, wp in enumerate(
            closing_waypoints
        )

        if wp["stage"] == "Approach"

    )

    target_tcp = closing_waypoints[
        approach_index
    ]["position"]

    actual_tcp = data.site_xpos[
        tcp_id
    ].copy()

    position_error = np.linalg.norm(
        actual_tcp - target_tcp
    ) * 1000

    print(
        "TCP position error (mm):",
        position_error
    )

    if position_error > 5.0:

        raise RuntimeError(
            "Closing approach position error too large"
        )


    # --------------------------------------
    # Stage 2: Re-grasp handle
    # --------------------------------------

    print("\n[2] Re-grasp handle")

    move_gripper(
        gripper_close,
        duration=0.8
    )

    hold(0.7)

    left, right, lf, rf = (
        get_handle_contact()
    )

    print("Left contact:", left)
    print("Right contact:", right)

    print("Left force (N):", lf)
    print("Right force (N):", rf)

    regrasp_success = left and right

    print(
        "Handle re-grasp success:",
        regrasp_success
    )

    if not regrasp_success:

        raise RuntimeError(
            "Failed to re-grasp handle"
        )

    verify_collision(True)

    # Record initial grasp relationship

    mujoco.mj_forward(model, data)

    handle_site_id = model.site(
        f"{LEVEL}_drawer_handle_site"
    ).id

    initial_handle_pos = data.site_xpos[
        handle_site_id
    ].copy()

    initial_tcp_pos = data.site_xpos[
        tcp_id
    ].copy()

    initial_tcp_rot = data.site_xmat[
        tcp_id
    ].reshape(3, 3).copy()

    reference_relative = (

        initial_tcp_rot.T

        @ (
            initial_handle_pos
            - initial_tcp_pos
        )

    )

    print(
        "Initial handle relative position (mm):",
        reference_relative * 1000
    )


    # --------------------------------------
    # Stage 3: Push drawer
    # --------------------------------------

    print("\n[3] Push drawer closed")

    max_tracking_error = 0.0

    push_count = 0

    for i, waypoint in enumerate(
        closing_waypoints
    ):

        if waypoint["stage"] != "Push":

            continue

        move_joint(
            closing_joint_path[i]
        )

        push_count += 1

        mujoco.mj_forward(model, data)

        actual_drawer = get_drawer_position()

        tracking_error = abs(
            actual_drawer
            - waypoint["drawer"]
        )

        diagnose_handle_slip(

            target_position=waypoint["position"],

            target_displacement=waypoint["drawer"],

            reference_relative=reference_relative

        )

        max_tracking_error = max(
            max_tracking_error,
            tracking_error
        )

        verify_collision(True)

        check_other_drawers()

        if push_count % 5 == 0:

            print(

                f"Target: "
                f"{waypoint['drawer'] * 1000:.2f} mm | "

                f"Actual: "
                f"{actual_drawer * 1000:.2f} mm"

            )

    hold(0.8)

    closed_position = get_drawer_position()

    left, right, lf, rf = (
        get_handle_contact()
    )

    push_success = (

        abs(closed_position) <= CLOSED_THRESHOLD

        and left

        and right

    )

    print(
        "Closed position (mm):",
        closed_position * 1000
    )

    print("Left contact after push:", left)
    print("Right contact after push:", right)

    print("Push success:", push_success)

    if not push_success:

        raise RuntimeError(
            "Physical drawer closing failed"
        )


    # --------------------------------------
    # Stage 4: Release handle
    # --------------------------------------

    print("\n[4] Release handle")

    move_gripper(
        gripper_open,
        duration=0.8
    )

    hold(0.5)


    # --------------------------------------
    # Stage 5: Retreat
    # --------------------------------------

    print("\n[5] Retreat")

    for i, waypoint in enumerate(
        closing_waypoints
    ):

        if waypoint["stage"] != "Retreat":

            continue

        move_joint(
            closing_joint_path[i]
        )

        verify_collision(
            waypoint["allow_contact"]
        )

    hold(1.0)


    # --------------------------------------
    # Stage 6: Final verification
    # --------------------------------------

    final_position = get_drawer_position()

    check_other_drawers()

    left, right, lf, rf = (
        get_handle_contact()
    )

    release_success = (
        not left and not right
    )

    drawer_close_success = (
        abs(final_position)
        <= CLOSED_THRESHOLD
    )

    test_success = (

        regrasp_success

        and push_success

        and release_success

        and drawer_close_success

    )


    print("\n===== DRAWER CLOSING RESULT =====")

    print("Drawer:", LEVEL)

    print(
        "Handle re-grasp success:",
        regrasp_success
    )

    print("Push success:", push_success)

    print("Release success:", release_success)

    print(
        "Initial opened position (mm):",
        initial_position * 1000
    )

    print(
        "Final drawer position (mm):",
        final_position * 1000
    )

    print(
        "Closing distance (mm):",
        (initial_position - final_position) * 1000
    )

    print(
        "Maximum drawer tracking error (mm):",
        max_tracking_error * 1000
    )

    print("Other drawers closed:", True)

    print(
        "Drawer close success:",
        drawer_close_success
    )

    print("Test success:", test_success)


    if not test_success:

        raise RuntimeError(
            "Drawer closing test failed"
        )

    return test_success

# ==========================================
# 10. Main
# ==========================================

if __name__ == "__main__":

    context = (

        nullcontext(None)

        if args.headless

        else mujoco.viewer.launch_passive(
            model,
            data
        )

    )

    with context as active_viewer:

        viewer = active_viewer

        # 首先实际打开抽屉
        run_test()

        # 然后实际关闭抽屉
        closing_success = run_close_test()

        print("\n===== COMPLETE DRAWER CYCLE =====")

        print("Drawer:", LEVEL)
        print("Opening success:", True)
        print("Closing success:", closing_success)
        print("Cycle success:", closing_success)

        if viewer is not None:

            print(
                "\nTest finished. "
                "Close viewer to exit."
            )

            while viewer.is_running():

                viewer.sync()

                time.sleep(0.02)