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

from loaded_drawer_controller import LoadedDrawerController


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

        / "loaded_drawer"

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

            if not drawer_result["success"]:

                raise RuntimeError(

                    "Drawer opening failed"
                )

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

            if not pick_result["success"]:

                raise RuntimeError(

                    "Book pick failed"
                )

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

            report["transport"] = result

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

            report["descent_planning"] = {

                key: value

                for key, value in descent_result.items()

                if key not in ["path", "candidate"]
            }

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

            report["support"] = support_result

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

            report["release"] = release_result


            if not release_result["success"]:

                raise RuntimeError(

                    "Book release and retreat failed"
                )

            # ==========================================
            # Close drawer containing the placed book
            # ==========================================

            loaded_drawer_controller = LoadedDrawerController(

                robot,

                book_controller,

                drawer_controller
            )


            loaded_close_result = (

                loaded_drawer_controller.close_loaded_drawer(

                    book_name,

                    release_result["drawer"],

                    release_result
                )
            )

            report["loaded_drawer_close"] = loaded_close_result


            if not loaded_close_result["success"]:

                raise RuntimeError(

                    "Loaded drawer closing failed"
                )

            # ==========================================
            # Final task verification
            # ==========================================

            drawer_closed = drawer_controller.is_closed(

                level
            )

            book_released = (

                book_controller.get_held_book() is None
            )

            book_inside_drawer = (

                loaded_close_result["book_inside_drawer"]
            )

            other_drawers_closed = all(

                drawer_controller.is_closed(other_level)

                for other_level in [

                    "top",

                    "middle",

                    "bottom"

                ]

                if other_level != level
            )

            report["test_success"] = bool(

                drawer_result["success"]

                and pick_result["success"]

                and result["success"]

                and descent_result["success"]

                and support_result["success"]

                and release_result["success"]

                and release_result["release_success"]

                and release_result["retreat_success"]

                and loaded_close_result["success"]

                and drawer_closed

                and book_released

                and book_inside_drawer

                and other_drawers_closed
            )

            report["final_verification"] = {

                "drawer_closed": drawer_closed,

                "book_released": book_released,

                "book_inside_drawer": book_inside_drawer,

                "other_drawers_closed": other_drawers_closed
            }

            # ==========================================
            # Final complete book sorting result
            # ==========================================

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

                "Transport planning method:",

                result["planning_method"]
            )

            print(

                "Transport path nodes:",

                result["path_nodes"]
            )

            print(

                "Descent planning success:",

                descent_result["success"]
            )

            print(

                "Placement orientation:",

                descent_result["orientation"]
            )

            print(

                "Placement yaw (deg):",

                descent_result["yaw_deg"]
            )

            print(

                "Placement Y offset (mm):",

                descent_result.get("y_offset_mm", 0.0)
            )

            print(

                "Physical support success:",

                support_result["success"]
            )

            print(

                "Book release success:",

                release_result["release_success"]
            )

            print(

                "Empty retreat success:",

                release_result["retreat_success"]
            )

            print(

                "Retreat strategy:",

                release_result.get("retreat_strategy")
            )

            print(

                "Loaded drawer close success:",

                loaded_close_result["success"]
            )

            print(

                "Final drawer position (mm):",

                loaded_close_result[
                    "final_drawer_position_mm"
                ]
            )

            print(

                "Final book relative displacement (mm):",

                loaded_close_result[
                    "final_relative_displacement_mm"
                ]
            )

            print(

                "Maximum book relative displacement (mm):",

                loaded_close_result[
                    "maximum_relative_displacement_mm"
                ]
            )

            print(

                "Final book relative rotation (deg):",

                loaded_close_result[
                    "final_relative_rotation_deg"
                ]
            )

            print(

                "Maximum book relative rotation (deg):",

                loaded_close_result[
                    "maximum_relative_rotation_deg"
                ]
            )

            print(

                "Bottom support force (N):",

                loaded_close_result[
                    "support_force_N"
                ]
            )

            print(

                "Support ratio:",

                loaded_close_result[
                    "support_ratio"
                ]
            )

            print(

                "Book inside drawer:",

                book_inside_drawer
            )

            print(

                "Book released:",

                book_released
            )

            print(

                "Drawer closed:",

                drawer_closed
            )

            print(

                "Other drawers closed:",

                other_drawers_closed
            )

            print(

                "Held book:",

                book_controller.get_held_book()
            )

            print(

                "Test success:",

                report["test_success"]
            )

            if not report["test_success"]:

                raise RuntimeError(

                    "Final book sorting verification failed"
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