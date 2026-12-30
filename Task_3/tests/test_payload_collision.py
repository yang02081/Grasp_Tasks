from pathlib import Path
import sys
import argparse

import numpy as np
import mujoco


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from build_robot import build_robot

from build_book_scene import add_book_scene

from robot_controller import RobotController

from drawer_controller import DrawerController

from book_grasp_controller import BookGraspController

from book_placement_planner import (

    BookPlacementPlanner,

    BOOK_DRAWER_MAP

)

from payload_collision_checker import (

    PayloadCollisionChecker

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

args = parser.parse_args()

BOOK_NAME = f"book_{args.book}"

LEVEL = BOOK_DRAWER_MAP[BOOK_NAME]


# ==========================================
# 2. Initialize scene
# ==========================================

model, data = build_robot(

    scene_builder=add_book_scene

)

robot = RobotController(model, data)

robot.open_gripper()

for _ in range(

    int(np.ceil(1.0 / model.opt.timestep))

):

    robot.step()

mujoco.mj_forward(model, data)

drawer_controller = DrawerController(

    model,

    data,

    robot=robot

)


# ==========================================
# 3. Open target drawer
# ==========================================

drawer_result = (

    drawer_controller.open_drawer(LEVEL)

)

if not drawer_result["success"]:

    raise RuntimeError("Drawer opening failed")


# ==========================================
# 4. Pick target book
# ==========================================

book_controller = BookGraspController(

    model,

    data,

    robot=robot

)

pick_result = book_controller.pick(

    BOOK_NAME

)

if not pick_result["success"]:

    raise RuntimeError("Book pick failed")


# ==========================================
# 5. Initialize payload checker
# ==========================================

checker = PayloadCollisionChecker(

    robot,

    book_controller,

    BOOK_NAME

)

initial_qpos = data.qpos.copy()

initial_qvel = data.qvel.copy()

initial_ctrl = data.ctrl.copy()

initial_time = float(data.time)

current_q = robot.get_joint_positions()

book_geom_id = model.geom(

    f"{BOOK_NAME}_collision"

).id


# ==========================================
# 6. Test actual held configuration
# ==========================================

print("\n===== CURRENT PAYLOAD TEST =====")

current_valid = checker.is_valid(

    current_q

)

print(

    "Current payload configuration valid:",

    current_valid

)

print("Collision:", checker.last_collision)

if not current_valid:

    raise RuntimeError(

        "Actual held configuration rejected"

    )


# ==========================================
# 7. Verify reconstructed book pose
# ==========================================

actual_position = (

    data.geom_xpos[book_geom_id]

    .copy()

)

actual_rotation = (

    data.geom_xmat[book_geom_id]

    .reshape(3, 3).copy()

)

predicted_position = (

    checker.test_data.geom_xpos[book_geom_id]

    .copy()

)

predicted_rotation = (

    checker.test_data.geom_xmat[book_geom_id]

    .reshape(3, 3).copy()

)

position_error = np.linalg.norm(

    actual_position

    - predicted_position

) * 1000

rotation_matrix_error = np.linalg.norm(

    actual_rotation

    - predicted_rotation

)

reconstruction_success = (

    position_error < 0.001

    and rotation_matrix_error < 1e-6

)

print("\n===== PAYLOAD RECONSTRUCTION =====")

print("Actual position:", actual_position)

print("Predicted position:", predicted_position)

print(

    "Reconstruction position error (mm):",

    position_error

)

print(

    "Rotation matrix error:",

    rotation_matrix_error

)

print(

    "Reconstruction success:",

    reconstruction_success

)


# ==========================================
# 8. Intentional collision challenge
# ==========================================

print("\n===== PAYLOAD COLLISION CHALLENGE =====")

# Deliberately place the book inside a
# cabinet wall in the planning data only.

wall_id = model.geom(

    "cabinet_left_wall"

).id

collision_position = (

    checker.test_data.geom_xpos[wall_id]

    .copy()

)

checker._set_book_pose(

    collision_position,

    np.eye(3)

)

mujoco.mj_forward(

    model,

    checker.test_data

)

valid, collision = checker.check_contacts()

challenge_success = (

    not valid

    and collision is not None

    and collision["category"]

    == "payload_environment"

)

print("Injected collision:", collision)

print(

    "Payload collision detected:",

    challenge_success

)

# Restore planning configuration from snapshot.

restored_valid = checker.is_valid(

    current_q

)

print(

    "Planning configuration restored:",

    restored_valid

)


# ==========================================
# 9. Generate placement candidates
# ==========================================

placement_planner = BookPlacementPlanner(

    robot,

    book_controller

)

candidates = (

    placement_planner.generate_candidates(

        BOOK_NAME

    )

)

ik = book_controller.ik

rng = np.random.default_rng(42)

seeds = [

    current_q.copy(),

    ik.home_q.copy(),

    ik.observation_q.copy()

]

for _ in range(10):

    seeds.append(

        rng.uniform(ik.lower, ik.upper)

    )


# ==========================================
# 10. Check placement endpoint with payload
# ==========================================

print("\n===== LOADED PREPLACE IK TEST =====")

valid_candidates = []

snapshot = data.qpos.copy()

for i, candidate in enumerate(candidates):

    print("\n" + "=" * 50)

    print("Candidate:", i + 1)

    print(

        "Orientation:",

        candidate["orientation"]

    )

    print("Yaw:", candidate["yaw_deg"])

    target_position = candidate[

        "tcp_preplace_position"

    ]

    target_rotation = candidate[

        "tcp_preplace_rotation"

    ]

    valid_solution = None

    ik_count = 0

    last_collision = None

    for seed in seeds:

        success, q, pe, re = ik.solve_ik(

            target_position,

            target_rotation,

            snapshot,

            seed

        )

        if not success:

            continue

        ik_count += 1

        if not checker.is_valid(q):

            last_collision = (

                checker.last_collision

            )

            continue

        valid_solution = q.copy()

        print(

            "Position error (mm):",

            pe

        )

        print(

            "Rotation error (deg):",

            re

        )

        print("Payload collision-free: True")

        break

    print("IK solutions found:", ik_count)

    if valid_solution is None:

        print("Candidate success: False")

        print("Last collision:", last_collision)

        continue

    valid_candidates.append({

        "candidate": i + 1,

        "orientation":

            candidate["orientation"],

        "yaw": candidate["yaw_deg"],

        "q": valid_solution

    })

    print("Candidate success: True")


# ==========================================
# 11. Optional direct connection diagnosis
# ==========================================

direct_path_valid = False

if valid_candidates:

    print("\n===== DIRECT PATH DIAGNOSIS =====")

    goal_q = valid_candidates[0]["q"]

    direct_path_valid = checker.edge_valid(

        current_q,

        goal_q

    )

    print(

        "Direct loaded joint path valid:",

        direct_path_valid

    )

    if not direct_path_valid:

        print(

            "Path collision:",

            checker.last_collision

        )

        print(

            "RRT planning required"

        )


# ==========================================
# 12. Verify live simulation state
# ==========================================

live_state_unchanged = (

    np.array_equal(

        data.qpos,

        initial_qpos

    )

    and

    np.array_equal(

        data.qvel,

        initial_qvel

    )

    and

    np.array_equal(

        data.ctrl,

        initial_ctrl

    )

    and

    float(data.time) == initial_time

)

grasp_verification = (

    book_controller.verify_grasp()

)

drawer_open = (

    drawer_controller.is_open(LEVEL)

)


# ==========================================
# 13. Final result
# ==========================================

test_success = bool(

    current_valid

    and reconstruction_success

    and challenge_success

    and restored_valid

    and len(valid_candidates) > 0

    and live_state_unchanged

    and grasp_verification["success"]

    and drawer_open

)

print("\n===== FINAL RESULT =====")

print("Book:", BOOK_NAME)

print("Drawer:", LEVEL)

print(

    "Current payload valid:",

    current_valid

)

print(

    "Payload reconstruction success:",

    reconstruction_success

)

print(

    "Intentional collision detection success:",

    challenge_success

)

print(

    "Planning restoration success:",

    restored_valid

)

print(

    "Valid loaded preplace candidates:",

    f"{len(valid_candidates)}/{len(candidates)}"

)

print(

    "Direct loaded path valid:",

    direct_path_valid

)

print(

    "Live state unchanged:",

    live_state_unchanged

)

print(

    "Book still held:",

    grasp_verification["success"]

)

print(

    "Drawer still open:",

    drawer_open

)

print("Test success:", test_success)

if not test_success:

    raise RuntimeError(

        "Payload collision test failed"

    )