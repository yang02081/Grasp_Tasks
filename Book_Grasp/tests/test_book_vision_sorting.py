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

sys.path.insert(

    0,

    str(ROOT / "src")
)


from build_robot import build_robot

from build_book_scene import add_book_scene

from robot_controller import RobotController

from book_sorting_controller import (

    BookSortingController
)

from sorting_vision import SortingVision

from test_drawer_camera import (
    set_observation_pose,
    stabilize_scene
)

from book_randomizer import BookRandomizer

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

        "--headless",

        action="store_true"
    )

    parser.add_argument(

        "--order",

        nargs=3,

        choices=[

            "small",

            "medium",

            "large"

        ],

        default=None
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for book layout"
    )

    parser.add_argument(

        "--strategy",

        choices=[
            "fixed",
            "nearest",
            "cost"
        ],

        default="fixed",

        help="Book sorting target selection strategy"

    )
    
    args = parser.parse_args()

    if args.strategy == "fixed":

        if args.order is None:

            args.order = [
                "small",
                "medium",
                "large"
            ]

        if len(set(args.order)) != 3:

            parser.error(

                "--order must contain "
                "small, medium and large exactly once"

            )

        sorting_order = [

            f"book_{name}"

            for name in args.order

        ]

        order_name = "_".join(
            args.order
        )

    else:

        if args.order is not None:

            parser.error(

                "Do not specify --order "
                "with an autonomous strategy"

            )

        sorting_order = None

        order_name = args.strategy

    result_root = (
        ROOT
        / "results"
        / "book_vision_sorting"
    )

    if args.seed is None:

        output_dir = (
            result_root
            / order_name
        )

    else:

        output_dir = (
            result_root
            / f"seed_{args.seed}"
            / order_name
        )

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    output_path = (

        output_dir

        / f"{order_name}.json"
    )

    report = {

        "task": "Task 3 Book Sorting",

        "perception_mode": "Vision",

        "selection_strategy": args.strategy,

        "seed": args.seed,

        "layout_mode": (
            "random"
            if args.seed is not None
            else "fixed"
        ),

        "sorting_order": sorting_order,

        "task_success": False,

        "sorted_books": 0,

        "total_books": 3
    }

    # ==========================================
    # Initialize one shared simulation
    # ==========================================

    # Initialize visual observation pose

    model, data = build_robot(

        scene_builder=add_book_scene
    )
    
    set_observation_pose(

        model,

        data

    )

    # ==========================================
    # Random book layout
    # ==========================================

    random_layout = None

    if args.seed is not None:

        print("\n===== RANDOM BOOK LAYOUT =====")

        print("Random seed:", args.seed)

        randomizer = BookRandomizer(
            model,
            data,
            seed=args.seed
        )

        random_layout = randomizer.randomize()

        print("Randomization completed.")

    else:

        print("\n===== FIXED BOOK LAYOUT =====")

    # ==========================================
    # Physical scene stabilization
    # ==========================================

    print("\n===== SCENE STABILIZATION =====")

    stabilize_scene(
        model,
        data
    )

    print("\n===== INITIAL BOOK STATES =====")

    initial_books = []

    for book_name in [
        "book_small",
        "book_medium",
        "book_large"
    ]:

        geom_id = model.geom(
            f"{book_name}_collision"
        ).id

        position = data.geom_xpos[geom_id].copy()

        rotation = (
            data.geom_xmat[geom_id]
            .reshape(3, 3)
            .copy()
        )

        yaw = float(
            np.arctan2(
                rotation[1, 0],
                rotation[0, 0]
            )
        )

        book_state = {
            "name": book_name,
            "position": position.tolist(),
            "yaw_rad": yaw,
            "yaw_deg": float(np.rad2deg(yaw)),
            "rotation": rotation.tolist()
        }

        initial_books.append(book_state)

        print(
            book_name,
            "position:",
            position,
            "yaw (deg):",
            np.rad2deg(yaw)
        )

    layout_result = {

        "seed": args.seed,

        "layout_mode": (
            "random"
            if args.seed is not None
            else "fixed"
        ),

        "sorting_order": sorting_order,

        "initial_books": initial_books
    }

    with open(
        output_dir / "initial_layout.json",
        "w"
    ) as f:

        json.dump(
            layout_result,
            f,
            indent=4
        )

    print(
        "Initial layout saved:",
        output_dir / "initial_layout.json"
    )

    print("Scene stabilized.")

    robot = RobotController(

        model,

        data
    )

    robot.open_gripper()

    for _ in range(

        int(

            np.ceil(

                1.0 / model.opt.timestep
            )
        )
    ):

        robot.step()

    mujoco.mj_forward(

        model,

        data
    )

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

        sorting_controller = (

            BookSortingController(

                model,

                data,

                robot,

                viewer=viewer
            )
        )

        # ==========================================
        # Initialize dual-camera vision manager
        # ==========================================

        vision = SortingVision(

            model,

            data,

            output_dir=(

                output_dir / "observations"

            )

        )

        try:

            print(

                    "\n===== FULL VISION SORTING ====="

                )

            report["perception_mode"] = "Vision"

            references = sorting_controller.enable_vision(

                vision

            )

            report["closed_visual_references"] = {

                level: position.tolist()

                for level, position

                in references.items()

            }

            sorting_controller.sort_all(

                report,

                order=sorting_order,

                strategy=args.strategy

            )

        except Exception as error:

            report["task_success"] = False

            report["failure_reason"] = str(error)

            raise

        finally:

            report["simulation_time_s"] = float(

                data.time
            )

            report["wall_clock_time_s"] = (

                time.perf_counter()

                - wall_start
            )

            print("\n===== FINAL TASK RESULT =====")

            print("Perception mode:", report["perception_mode"])

            print("Layout mode:", report["layout_mode"])

            print("Seed:", report["seed"])

            print(
                "Selection strategy:",
                report["selection_strategy"]
            )

            print(
                "Sorting order:",
                report["sorting_order"]
            )

            print(
                "Executed order:",
                report.get("executed_order", [])
            )

            print(

                "Sorted books:",

                f"{report['sorted_books']}/3"
            )

            if "books" in report:

                for book_name, book_result in (

                    report["books"].items()

                ):

                    print(

                        book_name,

                        book_result.get(

                            "success",

                            False
                        )
                    )

            print(

                "All drawers closed:",

                report.get(

                    "all_drawers_closed",

                    False
                )
            )

            print(

                "Task success:",

                report["task_success"]
            )

            print(

                "Simulation time (s):",

                report.get(

                    "task_simulation_time_s",

                    data.time
                )
            )

            print(

                "Wall-clock time (s):",

                report["wall_clock_time_s"]
            )

            if not report["task_success"]:

                print(

                    "Failure book:",

                    report.get("failure_book")
                )

                print(

                    "Failure stage:",

                    report.get("failure_stage")
                )

                print(

                    "Failure reason:",

                    report.get("failure_reason")
                )

            with open(

                output_path,

                "w"

            ) as file:

                json.dump(

                    report,

                    file,

                    indent=2,

                    default=json_default
                )

            print(

                "Results saved:",

                output_path
            )

        if viewer is not None:

            print(

                "\nTask finished. "

                "Close viewer to exit."
            )

            while viewer.is_running():

                viewer.sync()

                time.sleep(0.02)


if __name__ == "__main__":

    main()