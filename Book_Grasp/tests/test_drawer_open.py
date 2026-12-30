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

args = parser.parse_args()


# ==========================================
# 1. Configuration
# ==========================================

LEVEL = "top"

PITCH_DEG = 0.0
FLIP = False

WAYPOINT_DURATION = 0.15

OPEN_THRESHOLD = 0.18
CLOSED_THRESHOLD = 0.005

model = ws.model
data = ws.data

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
# 7. Main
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

        run_test()

        if viewer is not None:

            print(
                "\nTest finished. "
                "Close viewer to exit."
            )

            while viewer.is_running():

                viewer.sync()

                time.sleep(0.02)