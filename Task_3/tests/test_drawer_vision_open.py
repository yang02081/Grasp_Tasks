from pathlib import Path
import sys
import argparse
import json

import numpy as np
import mujoco
import cv2


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(

    0,

    str(ROOT / "src")

)


from build_robot import build_robot

from build_book_scene import add_book_scene

from robot_controller import RobotController

from drawer_controller import DrawerController

from drawer_perception import DrawerPerception

from drawer_vision_target import DrawerVisionTarget

from camera import RGBDCamera


# Reuse initialization functions from
# the previously successful camera test.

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

        "--level",

        choices=[
            "top",
            "middle",
            "bottom"
        ],

        default="top"

    )

    args = parser.parse_args()

    level = args.level

    output_dir = (

        ROOT

        / "results"

        / "drawer_vision_cycle"

        / level

    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    # ======================================
    # 2. Build simulation scene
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

        data

    )

    robot = RobotController(

        model,

        data

    )

    drawer_controller = DrawerController(

        model,

        data,

        viewer=None,

        robot=robot

    )

    # ======================================
    # 3. Side RGB-D camera
    # ======================================

    camera = RGBDCamera(

        model,

        data,

        camera_name="side_camera",

        width=640,

        height=480

    )

    perception = DrawerPerception(

        camera

    )

    report = {

        "level": level,

        "perception_mode": "Vision",

        "success": False

    }

    try:

        # ==================================
        # 4. Initial visual observation
        # ==================================

        print("\n===== INITIAL OBSERVATION =====")

        rgb, depth = camera.capture()

        detections, annotated, mask = (

            perception.detect(

                rgb,

                depth

            )

        )

        cv2.imwrite(

            str(

                output_dir / "before_open.png"

            ),

            annotated

        )

        cv2.imwrite(

            str(

                output_dir / "before_open_mask.png"

            ),

            mask

        )

        candidates = [

            item

            for item in detections

            if item["level"] == level

        ]

        if len(candidates) != 1:

            raise RuntimeError(

                "Target drawer handle not uniquely detected"

            )

        detection = candidates[0]

        # The scene starts with closed drawers.
        # Save the initial visual reference.

        closed_position = np.asarray(

            detection["position"],

            dtype=float

        ).copy()

        vision_target = DrawerVisionTarget(

            detection,

            closed_position

        )

        # ==================================
        # 5. Initial position evaluation
        # ==================================

        ground_truth = (

            drawer_controller.get_handle_position(

                level

            )

        )

        vision_error = float(

            np.linalg.norm(

                ground_truth

                - vision_target.position

            ) * 1000

        )

        print(

            "Initial handle vision error (mm):",

            vision_error

        )

        report["initial_vision_error_mm"] = (

            vision_error

        )

        report["closed_reference_position"] = (

            closed_position.tolist()

        )

        # ==================================
        # 6. Vision-guided physical opening
        # ==================================

        print("\n===== VISION DRAWER OPENING =====")

        open_result = (

            drawer_controller.open_drawer(

                level,

                vision_target=vision_target

            )

        )

        report["open_result"] = open_result

        if not open_result["success"]:

            raise RuntimeError(

                "Vision-guided drawer opening failed"

            )

        print("\n===== PHYSICAL OPEN RESULT =====")

        print(

            "Opening success:",

            open_result["success"]

        )

        print(

            "Final opening (mm):",

            open_result["final_position_mm"]

        )

        # ==================================
        # 7. Optional post-opening observation
        # ==================================

        rgb, depth = camera.capture()

        after_detections, after_annotated, after_mask = (

            perception.detect(

                rgb,

                depth

            )

        )

        cv2.imwrite(

            str(

                output_dir / "after_open.png"

            ),

            after_annotated

        )

        after_candidates = [

            item

            for item in after_detections

            if item["level"] == level

        ]

        if len(after_candidates) == 1:

            after_target = DrawerVisionTarget(

                after_candidates[0],

                closed_position

            )

            visual_opening_mm = (

                after_target.opening_mm

            )

            physical_opening_mm = (

                drawer_controller.get_drawer_position(

                    level

                ) * 1000

            )

            opening_error = abs(

                visual_opening_mm

                - physical_opening_mm

            )

            report["after_open_observation"] = {

                "detected": True,

                "estimated_opening_mm":
                    visual_opening_mm,

                "actual_opening_mm":
                    physical_opening_mm,

                "opening_error_mm":
                    opening_error,

                "success":
                    bool(opening_error <= 5.0)

            }

        else:

            report["after_open_observation"] = {

                "detected": False,

                "success": False,

                "reason":
                    "Target not visible from retreat pose"

            }

        report["success"] = bool(

            open_result["success"]

        )

    except Exception as exc:

        report["failure_reason"] = str(exc)

        raise

    finally:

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

        print("Drawer:", level)

        print("Perception mode: Vision")

        print(

            "Physical opening test success:",

            report["success"]

        )

        print(

            "Post-opening vision:",

            report.get(

                "after_open_observation"

            )

        )

        print("Results saved:", output_dir)

        camera.close()


if __name__ == "__main__":

    main()