from pathlib import Path
import sys
import argparse
import json
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(

    0,

    str(ROOT / "src")

)


from build_robot import build_robot

from build_book_scene import add_book_scene

from robot_controller import RobotController

from sorting_vision import SortingVision

from book_sorting_controller import BookSortingController

from test_drawer_camera import (

    set_observation_pose,

    stabilize_scene

)


def json_converter(value):

    if isinstance(value, np.ndarray):

        return value.tolist()

    if isinstance(value, np.generic):

        return value.item()

    raise TypeError(

        f"Unsupported type: {type(value)}"

    )


def main():

    # ======================================
    # 1. Configuration
    # ======================================

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--book",

        choices=[

            "small",

            "medium",

            "large"

        ],

        default="small"

    )

    args = parser.parse_args()

    book_type = args.book

    book_name = f"book_{book_type}"

    output_dir = (

        ROOT

        / "results"

        / "book_vision_sorting_single"

        / book_type

    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    # ======================================
    # 2. Initialize simulation scene
    # ======================================

    model, data = build_robot(

        scene_builder=add_book_scene

    )

    set_observation_pose(

        model,

        data

    )

    stabilize_scene(

        model,

        data,

        duration=2.0

    )

    robot = RobotController(

        model,

        data

    )

    # ======================================
    # 3. Initialize vision
    # ======================================

    vision = SortingVision(

        model,

        data,

        output_dir=(

            output_dir / "observations"

        )

    )

    # ======================================
    # 4. Initialize sorting controller
    # ======================================

    sorter = BookSortingController(

        model,

        data,

        robot=robot,

        viewer=None

    )

    # ======================================
    # 5. Experiment report
    # ======================================

    report = {

        "book": book_name,

        "perception_mode": "Vision",

        "success": False

    }

    start_time = float(data.time)

    wall_start = time.perf_counter()

    try:

        # Initialize visual closed references.

        references = sorter.enable_vision(

            vision

        )

        report["closed_references"] = {

            level: position.tolist()

            for level, position

            in references.items()

        }

        # ==================================
        # 6. Complete sorting of one book
        # ==================================

        sorter.sort_one(

            book_name,

            report

        )

        if not report.get(

            "success",

            False

        ):

            raise RuntimeError(

                "Single-book vision sorting failed"

            )

    except Exception as exc:

        report["success"] = False

        report["failure_reason"] = str(exc)

        raise

    finally:

        report["total_simulation_time_s"] = (

            float(data.time) - start_time

        )

        report["wall_clock_time_s"] = (

            time.perf_counter() - wall_start

        )

        with open(

            output_dir / "result.json",

            "w"

        ) as f:

            json.dump(

                report,

                f,

                indent=4,

                default=json_converter

            )

        print("\n===== FINAL RESULT =====")

        print("Book:", book_name)

        print("Perception mode: Vision")

        print(

            "Simulation time (s):",

            report["total_simulation_time_s"]

        )

        print(

            "Wall-clock time (s):",

            report["wall_clock_time_s"]

        )

        print(

            "Test success:",

            report["success"]

        )

        print(

            "Results saved:",

            output_dir

        )


if __name__ == "__main__":

    main()