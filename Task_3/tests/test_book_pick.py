from pathlib import Path
import sys

import argparse
import time

from contextlib import nullcontext

import numpy as np
import mujoco
import mujoco.viewer


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))


from build_robot import build_robot

from build_book_scene import add_book_scene

from robot_controller import RobotController

from book_grasp_planner import (

    BookGraspPlanner,

    BOOK_NAMES,

    COLLISION_TOL,

    is_robot_body

)

# ==========================================
# 1. Command line arguments
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(

    "--book",

    choices=["small", "medium", "large"],

    default="small"

)

parser.add_argument(

    "--headless",

    action="store_true"

)

parser.add_argument(

    "--duration",

    type=float,

    default=0.15

)

args = parser.parse_args()


# ==========================================
# 2. Reuse workspace scene
# ==========================================

model, data = build_robot(

    scene_builder=add_book_scene

)

robot = RobotController(model, data)

robot.open_gripper()

# Stabilize scene for one second.

for _ in range(

    int(

        np.ceil(

            1.0 / model.opt.timestep

        )

    )

):

    mujoco.mj_step(model, data)


mujoco.mj_forward(model, data)


# Create independent book grasp planner.

book_planner = BookGraspPlanner(robot)

# Reuse underlying IK and RRT planner.

ik = book_planner.ik

dt = model.opt.timestep

dt = model.opt.timestep

BOOK_NAME = f"book_{args.book}"

WAYPOINT_DURATION = args.duration

if WAYPOINT_DURATION <= 0:

    parser.error("--duration must be positive")

MIN_CONTACT_FORCE = 0.1

MIN_LIFT_HEIGHT = 0.100

MAX_SLIP = 0.005

MAX_RELATIVE_ROTATION = 5.0

HOLD_DURATION = 3.0

MAX_NON_TARGET_MOVEMENT = 0.005

gripper_id = robot.gripper_id

gripper_open = float(

    model.actuator_ctrlrange[gripper_id, 0]

)

gripper_close = float(

    model.actuator_ctrlrange[gripper_id, 1]

)

target_geom_id = model.geom(

    f"{BOOK_NAME}_collision"

).id

book_geom_ids = {

    name: model.geom(f"{name}_collision").id

    for name in BOOK_NAMES

}

LEFT_PAD_BODIES = {

    "gripper_left_pad",

    "gripper_left_silicone_pad"

}

RIGHT_PAD_BODIES = {

    "gripper_right_pad",

    "gripper_right_silicone_pad"

}

PAD_BODIES = (

    LEFT_PAD_BODIES | RIGHT_PAD_BODIES

)

viewer = None

step_count = 0

max_slip = 0.0

max_relative_rotation = 0.0

# ==========================================
# 3. State and contact information
# ==========================================

def get_book_position():

    return data.geom_xpos[

        target_geom_id

    ].copy()


def get_book_rotation():

    return data.geom_xmat[

        target_geom_id

    ].reshape(3, 3).copy()


def get_book_contact():

    mujoco.mj_forward(model, data)

    left_force = 0.0

    right_force = 0.0

    for i in range(data.ncon):

        contact = data.contact[i]

        g1 = int(contact.geom1)

        g2 = int(contact.geom2)

        if g1 == target_geom_id:

            finger_geom = g2

        elif g2 == target_geom_id:

            finger_geom = g1

        else:

            continue

        if finger_geom < 0:

            continue

        body_id = int(

            model.geom_bodyid[finger_geom]

        )

        body_name = model.body(body_id).name

        if body_name not in PAD_BODIES:

            continue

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

        elif body_name in RIGHT_PAD_BODIES:

            right_force += normal_force

    left_contact = (

        left_force > MIN_CONTACT_FORCE

    )

    right_contact = (

        right_force > MIN_CONTACT_FORCE

    )

    return (

        left_contact,

        right_contact,

        left_force,

        right_force

    )


# ==========================================
# 4. Actual execution collision checking
# ==========================================

def verify_collision(

    allow_book_contact=False

):

    mujoco.mj_forward(model, data)

    for i in range(data.ncon):

        contact = data.contact[i]

        if contact.dist >= -COLLISION_TOL:

            continue

        g1 = int(contact.geom1)

        g2 = int(contact.geom2)

        if g1 < 0 or g2 < 0:

            continue

        body1 = model.body(

            int(model.geom_bodyid[g1])

        ).name

        body2 = model.body(

            int(model.geom_bodyid[g2])

        ).name

        robot1 = is_robot_body(body1)

        robot2 = is_robot_body(body2)

        if not (robot1 or robot2):

            continue

        # During grasp and lift, only permit
        # target-book contact with finger pads.

        if allow_book_contact:

            if (

                g1 == target_geom_id

                and body2 in PAD_BODIES

            ):

                continue

            if (

                g2 == target_geom_id

                and body1 in PAD_BODIES

            ):

                continue

        collision = {

            "body1": body1,

            "body2": body2,

            "geom1": model.geom(g1).name,

            "geom2": model.geom(g2).name,

            "distance_mm":

                float(contact.dist * 1000)

        }

        print("\n===== EXECUTION COLLISION =====")

        print(collision)

        raise RuntimeError(

            f"Unexpected collision: {collision}"

        )

# ==========================================
# 5. Simulation execution
# ==========================================

def step():

    global step_count

    if viewer is not None:

        if not viewer.is_running():

            raise RuntimeError("Viewer closed")

    robot.step()

    step_count += 1

    if viewer is not None:

        if step_count % 10 == 0:

            viewer.sync()

            time.sleep(dt * 10)


def hold(

    duration,

    allow_book_contact=False,

    monitor=None

):

    n_steps = int(

        np.ceil(duration / dt)

    )

    for i in range(n_steps):

        step()

        if (

            (i + 1) % 10 == 0

            or i + 1 == n_steps

        ):

            verify_collision(

                allow_book_contact

            )

            if monitor is not None:

                monitor()


def move_joint(

    target_q,

    duration=0.15,

    transfer=False,

    allow_book_contact=False,

    monitor=None

):

    if transfer:

        start_q = robot.get_joint_positions()

    else:

        start_q = data.ctrl[

            robot.actuator_ids

        ].copy()

    target_q = np.asarray(target_q)

    n_steps = max(

        1,

        int(np.ceil(duration / dt))

    )

    for i in range(n_steps):

        alpha = (i + 1) / n_steps

        # Use quintic interpolation for
        # global transfer.

        if transfer:

            alpha = (

                10 * alpha**3

                - 15 * alpha**4

                + 6 * alpha**5

            )

        command = (

            start_q

            + alpha * (target_q - start_q)

        )

        robot.set_joint_positions(command)

        step()

        if (

            (i + 1) % 10 == 0

            or i + 1 == n_steps

        ):

            verify_collision(

                allow_book_contact

            )

            if monitor is not None:

                monitor()


def move_gripper(

    target,

    duration=0.8,

    allow_book_contact=False

):

    start = float(data.ctrl[gripper_id])

    n_steps = max(

        1,

        int(np.ceil(duration / dt))

    )

    for i in range(n_steps):

        alpha = (i + 1) / n_steps

        command = (

            start + alpha * (target - start)

        )

        robot.set_gripper(command)

        step()

        if (

            (i + 1) % 10 == 0

            or i + 1 == n_steps

        ):

            verify_collision(

                allow_book_contact

            )

# ==========================================
# 6. Global joint tracking
# ==========================================

def wait_for_joint_tracking(

    target_q,

    tolerance_deg=0.5,

    timeout=2.0

):

    n_steps = int(np.ceil(timeout / dt))

    for i in range(n_steps + 1):

        actual_q = robot.get_joint_positions()

        error = np.max(

            np.abs(

                np.rad2deg(

                    target_q - actual_q

                )

            )

        )

        if error <= tolerance_deg:

            verify_collision(False)

            return float(error)

        if i == n_steps:

            break

        robot.set_joint_positions(target_q)

        step()

        if (i + 1) % 10 == 0:

            verify_collision(False)

    raise RuntimeError(

        f"Joint tracking timeout: {error:.3f} deg"

    )


# ==========================================
# 7. RRT transfer
# ==========================================

def execute_global_transfer(target_q):

    print("\n===== GLOBAL TRANSFER =====")

    current_q = robot.get_joint_positions()

    # Existing drawer planner requires a level.
    # No drawer contact is allowed in plan_transfer,
    # so use top only as a placeholder.

    path = ik.plan_transfer(

        data.qpos.copy(),

        "top",

        current_q,

        target_q

    )

    if path is None:

        raise RuntimeError(

            "Global transfer planning failed"

        )

    print("Global path nodes:", len(path))

    executed_waypoints = 0

    max_tracking_error = 0.0

    # Reuse previously successful 2-degree
    # global path subdivision.

    for node in path[1:]:

        start_q = robot.get_joint_positions()

        distance = np.max(

            np.abs(node - start_q)

        )

        n = max(

            1,

            int(

                np.ceil(

                    distance / np.deg2rad(2.0)

                )

            )

        )

        for alpha in np.linspace(

            0, 1, n + 1

        )[1:]:

            q = start_q + alpha * (

                node - start_q

            )

            move_joint(

                q,

                duration=0.5,

                transfer=True

            )

            error = wait_for_joint_tracking(q)

            max_tracking_error = max(

                max_tracking_error,

                error

            )

            executed_waypoints += 1

    hold(1.0)

    final_error = np.max(

        np.abs(

            np.rad2deg(

                target_q

                - robot.get_joint_positions()

            )

        )

    )

    print(

        "Executed global waypoints:",

        executed_waypoints

    )

    print(

        "Maximum settled joint error (deg):",

        max_tracking_error

    )

    print(

        "Final joint error (deg):",

        final_error

    )

    if final_error >= 1.0:

        raise RuntimeError(

            "Global transfer tracking failed"

        )

    print("Global transfer success: True")

# ==========================================
# 8. Relative book pose
# ==========================================

def get_relative_book_pose():

    tcp_position = robot.get_tcp_position()

    tcp_rotation = robot.get_tcp_rotation()

    book_position = get_book_position()

    book_rotation = get_book_rotation()

    relative_position = (

        tcp_rotation.T

        @ (book_position - tcp_position)

    )

    relative_rotation = (

        tcp_rotation.T

        @ book_rotation

    )

    return (

        relative_position,

        relative_rotation

    )


def rotation_error_deg(R1, R2):

    relative = R1.T @ R2

    value = np.clip(

        (np.trace(relative) - 1) / 2,

        -1.0,

        1.0

    )

    return float(

        np.rad2deg(np.arccos(value))

    )


def monitor_book_grasp(

    reference_position,

    reference_rotation

):

    global max_slip

    global max_relative_rotation

    position, rotation = get_relative_book_pose()

    slip = np.linalg.norm(

        position - reference_position

    )

    angle = rotation_error_deg(

        reference_rotation,

        rotation

    )

    max_slip = max(max_slip, float(slip))

    max_relative_rotation = max(

        max_relative_rotation,

        angle

    )

    if slip > MAX_SLIP:

        raise RuntimeError(

            f"Book slip detected: {slip * 1000:.3f} mm"

        )

    if angle > MAX_RELATIVE_ROTATION:

        raise RuntimeError(

            f"Book rotation detected: {angle:.3f} deg"

        )


# ==========================================
# 9. TCP pose verification
# ==========================================

def verify_tcp_pose(

    target_position,

    target_rotation

):

    mujoco.mj_forward(model, data)

    position_error = np.linalg.norm(

        robot.get_tcp_position()

        - target_position

    ) * 1000

    angle_error = rotation_error_deg(

        target_rotation,

        robot.get_tcp_rotation()

    )

    print(

        "TCP position error (mm):",

        position_error

    )

    print(

        "TCP rotation error (deg):",

        angle_error

    )

    if position_error > 5.0:

        raise RuntimeError(

            "TCP position error too large"

        )

    if angle_error > 2.0:

        raise RuntimeError(

            "TCP rotation error too large"

        )

    return float(position_error), float(angle_error)

# ==========================================
# 10. Physical book grasp
# ==========================================

def run_test():

    global max_slip

    global max_relative_rotation

    max_slip = 0.0

    max_relative_rotation = 0.0

    initial_positions = {

        name: data.geom_xpos[gid].copy()

        for name, gid in book_geom_ids.items()

    }

    initial_book_height = (

        initial_positions[BOOK_NAME][2]

    )

    print("\n===== BOOK PICK TEST =====")

    print("Target book:", BOOK_NAME)

    print(

        "Initial book position:",

        initial_positions[BOOK_NAME]

    )

    # --------------------------------------
    # 1. Grasp trajectory planning
    # --------------------------------------

    print("\n[1] Grasp planning")

    result = book_planner.test_book(BOOK_NAME)

    if not result["success"]:

        raise RuntimeError(

            f"Grasp planning failed: {result}"

        )

    joint_path = result["joint_path"]

    z_offset = result["z_offset_mm"] / 1000

    flip = result["flip"]

    pose = book_planner.get_grasp_pose(

        BOOK_NAME,

        z_offset,

        flip

    )

    print(

        "Grasp Z offset (mm):",

        z_offset * 1000

    )

    print("Flip:", flip)

    print(

        "Local trajectory waypoints:",

        len(joint_path)

    )

    # --------------------------------------
    # 2. Global transfer
    # --------------------------------------

    print("\n[2] Move to pre-grasp")

    execute_global_transfer(

        joint_path[0]

    )

    verify_tcp_pose(

        pose["pregrasp"],

        pose["rotation"]

    )

    target_movement = np.linalg.norm(

        get_book_position()

        - initial_positions[BOOK_NAME]

    )

    if target_movement > 0.002:

        raise RuntimeError(

            "Target book moved before approach"

        )

    # --------------------------------------
    # 3. Approach book
    # --------------------------------------

    print("\n[3] Approach book")

    for q in joint_path:

        move_joint(

            q,

            duration=WAYPOINT_DURATION,

            allow_book_contact=False

        )

    hold(0.5)

    approach_error, approach_rotation_error = (

        verify_tcp_pose(

            pose["grasp"],

            pose["rotation"]

        )

    )

    # --------------------------------------
    # 4. Close gripper
    # --------------------------------------

    print("\n[4] Close gripper")

    move_gripper(

        gripper_close,

        duration=0.8,

        allow_book_contact=True

    )

    hold(

        0.7,

        allow_book_contact=True

    )

    left, right, lf, rf = get_book_contact()

    print("Left contact:", left)

    print("Right contact:", right)

    print("Left force (N):", lf)

    print("Right force (N):", rf)

    grasp_success = left and right

    print("Grasp success:", grasp_success)

    if not grasp_success:

        raise RuntimeError(

            "Book grasp failed"

        )

    reference_position, reference_rotation = (

        get_relative_book_pose()

    )

    def monitor():

        monitor_book_grasp(

            reference_position,

            reference_rotation

        )

    # --------------------------------------
    # 5. Lift book
    # --------------------------------------

    print("\n[5] Lift book")

    lift_path = joint_path[::-1]

    for q in lift_path:

        move_joint(

            q,

            duration=WAYPOINT_DURATION,

            allow_book_contact=True,

            monitor=monitor

        )

    hold(

        0.8,

        allow_book_contact=True,

        monitor=monitor

    )

    lift_error, lift_rotation_error = (

        verify_tcp_pose(

            pose["lift"],

            pose["rotation"]

        )

    )

    lifted_height = (

        get_book_position()[2]

        - initial_book_height

    )

    print(

        "Book height gain (mm):",

        lifted_height * 1000

    )

    if lifted_height < MIN_LIFT_HEIGHT:

        raise RuntimeError(

            "Book lift height insufficient"

        )

    # --------------------------------------
    # 6. Suspended holding test
    # --------------------------------------

    print("\n[6] Suspended holding test")

    hold_start_height = get_book_position()[2]

    hold(

        HOLD_DURATION,

        allow_book_contact=True,

        monitor=monitor

    )

    hold_end_height = get_book_position()[2]

    height_drop = max(

        0.0,

        hold_start_height - hold_end_height

    )

    left, right, lf, rf = get_book_contact()

    final_height_gain = (

        get_book_position()[2]

        - initial_book_height

    )

    # --------------------------------------
    # 7. Check other books
    # --------------------------------------

    max_other_movement = 0.0

    for name, gid in book_geom_ids.items():

        if name == BOOK_NAME:

            continue

        displacement = np.linalg.norm(

            data.geom_xpos[gid]

            - initial_positions[name]

        )

        max_other_movement = max(

            max_other_movement,

            float(displacement)

        )

        print(

            f"{name} displacement (mm):",

            displacement * 1000

        )

    other_books_stable = (

        max_other_movement

        <= MAX_NON_TARGET_MOVEMENT

    )

    # --------------------------------------
    # 8. Final evaluation
    # --------------------------------------

    holding_success = (

        left

        and right

        and height_drop <= MAX_SLIP

        and max_slip <= MAX_SLIP

        and final_height_gain >= MIN_LIFT_HEIGHT

        and max_relative_rotation

        <= MAX_RELATIVE_ROTATION

    )

    test_success = (

        grasp_success

        and holding_success

        and other_books_stable

    )

    print("\n===== FINAL RESULT =====")

    print("Book:", BOOK_NAME)

    print("Planning success: True")

    print("Global transfer success: True")

    print("Grasp success:", grasp_success)

    print(

        "Approach position error (mm):",

        approach_error

    )

    print(

        "Approach rotation error (deg):",

        approach_rotation_error

    )

    print(

        "Lift position error (mm):",

        lift_error

    )

    print(

        "Lift rotation error (deg):",

        lift_rotation_error

    )

    print(

        "Final book height gain (mm):",

        final_height_gain * 1000

    )

    print(

        "Maximum relative slip (mm):",

        max_slip * 1000

    )

    print(

        "Maximum relative rotation (deg):",

        max_relative_rotation

    )

    print(

        "Height drop during hold (mm):",

        height_drop * 1000

    )

    print("Left contact:", left)

    print("Right contact:", right)

    print("Left force (N):", lf)

    print("Right force (N):", rf)

    print(

        "Holding duration (s):",

        HOLD_DURATION

    )

    print(

        "Holding success:",

        holding_success

    )

    print(

        "Other books stable:",

        other_books_stable

    )

    print("Test success:", test_success)

    if not test_success:

        raise RuntimeError(

            "Book picking verification failed"

        )


# ==========================================
# 11. Main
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

        try:

            run_test()

        except Exception as exc:

            robot.set_joint_positions(

                robot.get_joint_positions()

            )

            print("\n===== TEST FAILED =====")

            print("Failure reason:", exc)

            print("Test success: False")

            raise

        if viewer is not None:

            print(

                "Test finished. Close viewer to exit."

            )

            while viewer.is_running():

                viewer.sync()

                time.sleep(0.02)