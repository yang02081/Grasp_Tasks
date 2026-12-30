from pathlib import Path
import sys
import argparse
import json
import time

from contextlib import nullcontext

import numpy as np
import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from book_release_controller import BookReleaseController

from build_robot import build_robot

from build_book_scene import add_book_scene

from robot_controller import RobotController

from drawer_controller import DrawerController

from book_grasp_controller import BookGraspController

from book_placement_planner import (

    BookPlacementPlanner,

    BOOK_DRAWER_MAP

)

from book_transport_planner import (

    BookTransportPlanner

)

from book_transport_controller import (

    BookTransportController

)

from book_descent_planner import BookDescentPlanner

from book_descent_controller import BookDescentController


def json_default(obj):

    if isinstance(obj, np.ndarray):

        return obj.tolist()

    if isinstance(obj, np.generic):

        return obj.item()

    raise TypeError(

        f"Cannot serialize {type(obj)}"

    )


def main():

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

    args = parser.parse_args()

    book_name = f"book_{args.book}"

    level = BOOK_DRAWER_MAP[book_name]

    output_dir = (

        ROOT

        / "results"

        / "book_release"

    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    output_path = (

        output_dir / f"{args.book}.json"

    )

    report = {

        "book": book_name,

        "drawer": level,

        "test_success": False

    }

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

    context = (

        nullcontext(None)

        if args.headless

        else mujoco.viewer.launch_passive(

            model,

            data

        )

    )

    wall_start = time.perf_counter()

    with context as viewer:

        try:

            # ==================================
            # 1. Open drawer
            # ==================================

            drawer_controller = DrawerController(

                model,

                data,

                viewer=viewer,

                robot=robot

            )

            drawer_result = (

                drawer_controller.open_drawer(level)

            )

            report["drawer_open"] = drawer_result

            # ==================================
            # 2. Pick book
            # ==================================

            book_controller = BookGraspController(

                model,

                data,

                viewer=viewer,

                robot=robot

            )

            pick_result = (

                book_controller.pick(book_name)

            )

            report["pick"] = pick_result

            # ==================================
            # 3. Initialize placement planner
            # ==================================

            placement_planner = BookPlacementPlanner(

                robot,

                book_controller

            )

            transport_planner = BookTransportPlanner(

                robot,

                book_controller,

                placement_planner

            )

            transport_controller = BookTransportController(

                robot,

                book_controller,

                drawer_controller,

                transport_planner

            )

            # ==================================
            # 4. Execute loaded transport
            # ==================================

            result = transport_controller.transport(

                book_name

            )

            # ==========================================
            # Loaded descent planning
            # ==========================================

            if not result["success"]:

                raise RuntimeError(
                    "Book transport failed"
                )


            descent_planner = BookDescentPlanner(

                robot,

                book_controller
            )


            descent_result = descent_planner.plan(

                book_name,

                result["candidate"]
            )


            print("\n===== DESCENT PLANNING RESULT =====")

            for key, value in descent_result.items():

                if key not in ["path", "candidate"]:

                    print(f"{key}: {value}")


            if not descent_result["success"]:

                raise RuntimeError(
                    "Loaded descent planning failed"
                )

            # ==========================================
            # Physical descent and support verification
            # ==========================================

            descent_controller = BookDescentController(

                robot,

                book_controller
            )


            support_result = descent_controller.descend(

                book_name,

                descent_result
            )


            print("\n===== PHYSICAL SUPPORT TEST =====")

            for key, value in support_result.items():

                print(f"{key}: {value}")


            if not support_result["success"]:

                raise RuntimeError(

                    "Physical book support test failed"
                )

            # ==========================================
            # Book release and empty gripper retreat
            # ==========================================

            release_controller = BookReleaseController(

                robot,

                book_controller,

                descent_controller
            )


            release_result = release_controller.release(

                book_name,

                support_result
            )


            if not release_result["success"]:

                raise RuntimeError(

                    "Book release and retreat failed"
                )

            report["transport"] = result

            report["test_success"] = bool(

                drawer_result["success"]

                and pick_result["success"]

                and result["success"]

            )

            print("\n===== FINAL RESULT =====")

            print("Book:", book_name)

            print("Drawer:", level)

            print(

                "Drawer open success:",

                drawer_result["success"]

            )

            print(

                "Book pick success:",

                pick_result["success"]

            )

            print(

                "Transport success:",

                result["success"]

            )

            print(

                "Planning method:",

                result["planning_method"]

            )

            print(

                "Path nodes:",

                result["path_nodes"]

            )

            print(

                "Selected orientation:",

                result["orientation"]

            )

            print(

                "Target yaw:",

                result["yaw_deg"]

            )

            print(

                "Final pose:",

                result["final_pose"]

            )

            print(

                "Maximum slip (mm):",

                result["maximum_relative_slip_mm"]

            )

            print(

                "Maximum relative rotation (deg):",

                result["maximum_relative_rotation_deg"]

            )

            print(

                "Transport simulation time (s):",

                result["transport_simulation_time_s"]

            )

            print(

                "Book still held:",

                book_controller.verify_grasp()["success"]

            )

            print(

                "Drawer still open:",

                drawer_controller.is_open(level)

            )

            print(

                "Test success:",

                report["test_success"]

            )

        except Exception as exc:

            report["failure_reason"] = str(exc)

            report["test_success"] = False

            print("\n===== TEST FAILED =====")

            print("Failure reason:", exc)

            print("Test success: False")

            raise

        finally:

            report["simulation_time_s"] = float(

                data.time

            )

            report["wall_clock_time_s"] = (

                time.perf_counter() - wall_start

            )

            with open(output_path, "w") as f:

                json.dump(

                    report,

                    f,

                    indent=2,

                    default=json_default

                )

            print("Results saved:", output_path)

        if viewer is not None:

            print(

                "Test finished. Close viewer to exit."

            )

            while viewer.is_running():

                viewer.sync()

                time.sleep(0.02)


if __name__ == "__main__":

    main()