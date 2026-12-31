from pathlib import Path
import sys
import argparse
import json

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


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--book",

        choices=["small", "medium", "large"],

        default="small"

    )

    args = parser.parse_args()

    book_name = f"book_{args.book}"

    level = BOOK_DRAWER_MAP[book_name]

    # ======================================
    # 1. Initialize live scene
    # ======================================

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

    # ======================================
    # 2. Open target drawer
    # ======================================

    drawer_result = (

        drawer_controller.open_drawer(level)

    )

    print(

        "Drawer opening success:",

        drawer_result["success"]

    )

    # ======================================
    # 3. Physically pick book
    # ======================================

    book_controller = BookGraspController(

        model,

        data,

        robot=robot

    )

    pick_result = book_controller.pick(

        book_name

    )

    print(

        "Book pick success:",

        pick_result["success"]

    )

    # ======================================
    # 4. Measured relative book pose
    # ======================================

    print("\n===== RELATIVE BOOK POSE =====")

    relative_position, relative_rotation = (

        book_controller.get_relative_book_pose(

            book_name

        )

    )

    print(

        "Relative position (mm):",

        relative_position * 1000

    )

    print("Relative rotation:")

    print(relative_rotation)

    # ======================================
    # 5. Placement pose planning
    # ======================================

    planner = BookPlacementPlanner(

        robot,

        book_controller

    )

    initial_qpos = data.qpos.copy()

    initial_ctrl = data.ctrl.copy()

    initial_time = float(data.time)

    candidates = planner.generate_candidates(

        book_name

    )

    print("\n===== PLACEMENT CANDIDATES =====")

    passed = 0

    for i, candidate in enumerate(candidates):

        print("\n" + "=" * 50)

        print("Candidate:", i + 1)

        print(

            "Orientation:",

            candidate["orientation"]

        )

        print(

            "Target yaw:",

            candidate["yaw_deg"]

        )

        print(

            "Drawer opening (mm):",

            candidate["drawer_opening_mm"]

        )

        print(

            "Book resting position:",

            candidate["book_resting_position"]

        )

        print(

            "Book near-support position:",

            candidate["book_near_support_position"]

        )

        print(

            "Book preplace position:",

            candidate["book_preplace_position"]

        )

        print(

            "TCP resting position:",

            candidate["tcp_resting_position"]

        )

        print(

            "TCP near-support position:",

            candidate["tcp_near_support_position"]

        )

        print(

            "TCP preplace position:",

            candidate["tcp_preplace_position"]

        )

        print("TCP target rotation:")

        print(

            candidate["tcp_resting_rotation"]

        )

        verification = planner.verify_candidate(

            candidate

        )

        candidate["verification"] = verification

        print(

            "Pose verification:",

            verification

        )

        if verification["success"]:

            passed += 1

    # ======================================
    # 6. Verify simulation state
    # ======================================

    state_unchanged = (

        np.array_equal(

            data.qpos,

            initial_qpos

        )

        and

        np.array_equal(

            data.ctrl,

            initial_ctrl

        )

        and

        float(data.time) == initial_time

    )

    grasp_success = (

        book_controller.verify_grasp()

        ["success"]

    )

    drawer_open = (

        drawer_controller.is_open(level)

    )

    success = bool(

        passed > 0

        and

        passed == len(candidates)

        and

        state_unchanged

        and

        grasp_success

        and

        drawer_open

    )

    print("\n===== FINAL RESULT =====")

    print("Target book:", book_name)

    print("Target drawer:", level)

    print(

        f"Valid placement candidates: "

        f"{passed}/{len(candidates)}"

    )

    print(

        "Preferred orientation:",

        candidates[0]["orientation"]

    )

    print("Live state unchanged:", state_unchanged)

    print("Book still held:", grasp_success)

    print("Drawer still open:", drawer_open)

    print("Test success:", success)

    # ======================================
    # 7. Save result
    # ======================================

    output_dir = (

        ROOT

        / "results"

        / "book_placement_pose"

    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    output_path = (

        output_dir

        / f"{args.book}.json"

    )

    report = {

        "book": book_name,

        "drawer": level,

        "test_success": success,

        "valid_candidates": passed,

        "state_unchanged": state_unchanged,

        "candidates": candidates

    }

    with open(output_path, "w") as f:

        json.dump(

            report,

            f,

            indent=2,

            default=lambda obj:

                obj.tolist()

        )

    print("Results saved:", output_path)

    if not success:

        raise RuntimeError(

            "Placement pose test failed"

        )


if __name__ == "__main__":

    main()