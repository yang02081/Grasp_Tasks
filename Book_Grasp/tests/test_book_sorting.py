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

        default=[

            "small",

            "medium",

            "large"
        ]
    )

    args = parser.parse_args()

    if len(set(args.order)) != 3:

        parser.error(

            "--order must contain "

            "small, medium and large exactly once"
        )

    sorting_order = [

        f"book_{name}"

        for name in args.order
    ]

    order_name = "_".join(args.order)

    output_dir = (

        ROOT

        / "results"

        / "book_sorting"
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

        "sorting_order": sorting_order,

        "task_success": False,

        "sorted_books": 0,

        "total_books": 3
    }

    # ==========================================
    # Initialize one shared simulation
    # ==========================================

    model, data = build_robot(

        scene_builder=add_book_scene
    )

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

        try:

            sorting_controller.sort_all(

                report,

                order=sorting_order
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

            print(

                "Sorting order:",

                sorting_order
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