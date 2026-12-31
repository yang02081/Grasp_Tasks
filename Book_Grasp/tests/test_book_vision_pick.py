from pathlib import Path

import sys
import json

import cv2
import numpy as np
import mujoco

import argparse

from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(

    0,

    str(ROOT / "src")
)


from build_robot import build_robot

from build_book_scene import add_book_scene

from robot_controller import RobotController

from camera import RGBDCamera

from book_perception import BookPerception

from book_vision_target import BookVisionTarget

from robot_controller import RobotController

from book_grasp_controller import BookGraspController

from book_randomizer import BookRandomizer


BOOK_NAMES = [

    "book_small",

    "book_medium",

    "book_large"
]


def json_default(obj):

    if isinstance(obj, np.ndarray):

        return obj.tolist()

    if isinstance(obj, np.generic):

        return obj.item()

    raise TypeError(

        f"Cannot serialize {type(obj)}"
    )


# ==========================================
# Ground truth for evaluation only
# ==========================================

def get_ground_truth(model, data):

    ground_truth = []

    for name in BOOK_NAMES:

        geom_id = model.geom(

            f"{name}_collision"

        ).id

        position = (

            data.geom_xpos[geom_id].copy()
        )

        rotation = (

            data.geom_xmat[geom_id]

            .reshape(3, 3).copy()
        )

        yaw = np.arctan2(

            rotation[1, 0],

            rotation[0, 0]
        )

        size = (

            model.geom_size[geom_id]

            * 2.0
        )

        ground_truth.append({

            "name": name,

            "type": name.split("_")[1],

            "position": position,

            "yaw": float(yaw),

            "length": float(size[0]),

            "width": float(size[1]),

            "thickness": float(size[2])
        })

    return ground_truth


# ==========================================
# Evaluate axial orientation error
# ==========================================

def yaw_error_deg(a, b):

    error = (

        (a - b + np.pi / 2)

        % np.pi

        - np.pi / 2
    )

    return float(

        abs(np.rad2deg(error))
    )


# ==========================================
# Detection evaluation
# ==========================================

def evaluate(detections, ground_truth):

    matches = []

    if detections and ground_truth:

        costs = np.zeros((

            len(detections),

            len(ground_truth)
        ))

        for i, detection in enumerate(detections):

            for j, gt in enumerate(ground_truth):

                costs[i, j] = np.linalg.norm(

                    detection["position"]

                    - gt["position"]
                )

        rows, cols = linear_sum_assignment(

            costs
        )

        for i, j in zip(rows, cols):

            if costs[i, j] > 0.030:

                continue

            detection = detections[i]

            gt = ground_truth[j]

            position_error = (

                detection["position"]

                - gt["position"]
            ) * 1000.0

            item = {

                "name": gt["name"],

                "expected_type": gt["type"],

                "detected_type":

                    detection["type"],

                "classification_correct":

                    detection["type"] == gt["type"],

                "position_error_xyz_mm":

                    position_error,

                "position_error_mm": float(

                    np.linalg.norm(position_error)
                ),

                "yaw_error_deg": yaw_error_deg(

                    detection["yaw"],

                    gt["yaw"]
                ),

                "length_error_mm": float(

                    abs(

                        detection["length"]

                        - gt["length"]

                    ) * 1000.0
                ),

                "width_error_mm": float(

                    abs(

                        detection["width"]

                        - gt["width"]

                    ) * 1000.0
                ),

                "thickness_error_mm": float(

                    abs(

                        detection["thickness"]

                        - gt["thickness"]

                    ) * 1000.0
                )
            }

            matches.append(item)

    correct = sum(

        item["classification_correct"]

        for item in matches
    )

    success = bool(

        len(detections) == len(ground_truth)

        and len(matches) == len(ground_truth)

        and correct == len(ground_truth)

        and all(

            item["position_error_mm"] <= 5.0

            and item["yaw_error_deg"] <= 3.0

            and item["length_error_mm"] <= 8.0

            and item["width_error_mm"] <= 6.0

            and item["thickness_error_mm"] <= 3.0

            for item in matches
        )
    )

    summary = {

        "success": success,

        "ground_truth_books":

            len(ground_truth),

        "detected_books":

            len(detections),

        "matched_books":

            len(matches),

        "correctly_classified":

            int(correct),

        "classification_accuracy":

            correct / len(ground_truth),

        "unmatched_detections":

            len(detections) - len(matches),

        "unmatched_ground_truth":

            len(ground_truth) - len(matches),

        "matches": matches
    }

    if matches:

        summary["mean_position_error_mm"] = float(

            np.mean([

                item["position_error_mm"]

                for item in matches
            ])
        )

        summary["max_position_error_mm"] = float(

            np.max([

                item["position_error_mm"]

                for item in matches
            ])
        )

        summary["mean_yaw_error_deg"] = float(

            np.mean([

                item["yaw_error_deg"]

                for item in matches
            ])
        )

        summary["max_yaw_error_deg"] = float(

            np.max([

                item["yaw_error_deg"]

                for item in matches
            ])
        )

    return summary


def main():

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

    parser.add_argument(

        "--seed",

        type=int,

        default=None

    )

    args = parser.parse_args()

    target_type = args.book

    seed = args.seed

    if seed is None:

        output_dir = (

            ROOT

            / "results"

            / "book_vision_pick"

            / "fixed"

            / target_type

        )

    else:

        output_dir = (

            ROOT

            / "results"

            / "book_vision_pick"

            / f"seed_{seed}"

            / target_type

        )


    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    # ==========================================
    # 1. Initialize simulation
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

    # ==========================================
    # Set observation pose for perception test
    # ==========================================

    joint_names = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint"
    ]

    observation_deg = [
        90,
        -90,
        90,
        -90,
        -90,
        0
    ]

    observation_q = np.deg2rad(
        observation_deg
    )

    for name, angle in zip(
        joint_names,
        observation_q
    ):

        joint_id = model.joint(name).id

        qpos_id = model.jnt_qposadr[joint_id]

        dof_id = model.jnt_dofadr[joint_id]

        actuator_id = model.actuator(
            name + "_act"
        ).id

        # 初始化关节位置
        data.qpos[qpos_id] = angle

        # 初始化关节速度
        data.qvel[dof_id] = 0.0

        # 设置对应控制目标
        data.ctrl[actuator_id] = angle

    mujoco.mj_forward(model, data)

    print("\n===== OBSERVATION POSE =====")

    print(
        "Joint angles (deg):",
        observation_deg
    )

    print(
        "TCP position:",
        data.site_xpos[
            model.site("gripper_pinch").id
        ]
    )

    if seed is not None:

        randomizer = BookRandomizer(

            model,

            data,

            seed=seed

        )

        random_layout = randomizer.randomize()

        print("Scene mode: Random")

        print("Seed:", seed)

    else:

        print("Scene mode: Fixed")

    # ==========================================
    # Stabilize scene after randomization
    # ==========================================

    print("\n===== SCENE STABILIZATION =====")

    settle_duration = 2.0

    settle_steps = int(
        np.ceil(
            settle_duration / model.opt.timestep
        )
    )

    for _ in range(settle_steps):

        mujoco.mj_step(model, data)

    mujoco.mj_forward(model, data)

    print("Stabilization duration (s):", settle_duration)

    print("Scene stabilized.")

    # ==========================================
    # 2. Initialize overhead RGB-D camera
    # ==========================================

    camera = RGBDCamera(

        model,

        data,

        camera_name="overhead_camera",

        width=640,

        height=480
    )

    try:

        rgb, depth = camera.capture()

        # ======================================
        # 3. Detect books
        # ======================================

        perception = BookPerception(

            camera
        )

        detections, annotated, mask = (

            perception.detect(

                rgb,

                depth
            )
        )

        print("\n===== BOOK DETECTIONS =====")

        for i, detection in enumerate(

            detections,

            start=1
        ):

            print("\nDetection:", i)

            print(

                "Book type:",

                detection["type"]
            )

            print(

                "Target drawer:",

                detection["drawer"]
            )

            print(

                "Position:",

                detection["position"]
            )

            print(

                "Length (mm):",

                detection["length"] * 1000
            )

            print(

                "Width (mm):",

                detection["width"] * 1000
            )

            print(

                "Thickness (mm):",

                detection["thickness"] * 1000
            )

            print(

                "Yaw (deg):",

                detection["yaw_deg"]
            )

        # ======================================
        # 4. Save visual results
        # ======================================

        cv2.imwrite(

            str(output_dir / "rgb.png"),

            cv2.cvtColor(

                rgb,

                cv2.COLOR_RGB2BGR
            )
        )

        cv2.imwrite(

            str(output_dir / "detections.png"),

            annotated
        )

        cv2.imwrite(

            str(output_dir / "segmentation.png"),

            mask * 255
        )

        np.save(

            output_dir / "depth.npy",

            depth
        )

        # ======================================
        # 5. Independent evaluation
        # ======================================

        ground_truth = get_ground_truth(

            model,

            data
        )

        summary = evaluate(

            detections,

            ground_truth
        )

        print("\n===== PERCEPTION EVALUATION =====")

        for match in summary["matches"]:

            print("\nMatching result:")

            for key, value in match.items():

                print(f"{key}: {value}")

        print("\n===== EVALUATION SUMMARY =====")

        for key, value in summary.items():

            if key != "matches":

                print(f"{key}: {value}")

        report = {

            "detections": detections,

            "ground_truth": ground_truth,

            "evaluation": summary
        }

        with open(

            output_dir / "result.json",

            "w"

        ) as file:

            json.dump(

                report,

                file,

                indent=2,

                default=json_default
            )

        print(

            "\nResults saved:",

            output_dir
        )

        if not summary["success"]:

            raise RuntimeError(

                "Book perception test failed"
            )

        # ==========================================
        # Vision-guided book grasping
        # ==========================================

        print("\n===== VISION-GUIDED BOOK PICK =====")

        # Select target using vision classification

        candidates = [

            detection

            for detection in detections

            if detection["type"] == target_type

        ]

        if len(candidates) != 1:

            raise RuntimeError(

                f"Expected one {target_type} book, "

                f"found {len(candidates)}"

            )

        # Convert visual detection into grasp target

        vision_target = BookVisionTarget(

            candidates[0]

        )

        vision_target.print_information()

        # Reuse the current simulation scene

        robot = RobotController(

            model,

            data

        )

        book_controller = BookGraspController(

            model,

            data,

            robot=robot,

            viewer=None

        )

        # Physically grasp the book using visual pose

        pick_result = book_controller.pick(

            vision_target.book_name,

            vision_target=vision_target

        )

        print("\n===== VISION PICK RESULT =====")

        print("Perception mode: Vision")

        print("Target book:", vision_target.book_name)

        print("Target drawer:", vision_target.drawer)

        print("Estimated position:", vision_target.position)

        print("Estimated yaw (deg):", vision_target.yaw_deg)

        print("Pick result:", pick_result)

        # ==========================================
        # Save vision grasping results
        # ==========================================

        vision_pick_result = {

            "perception_mode": "Vision",

            "target_book": vision_target.book_name,

            "target_drawer": vision_target.drawer,

            "estimated_position": (
                vision_target.position.tolist()
            ),

            "estimated_yaw_deg": float(
                vision_target.yaw_deg
            ),

            "estimated_size_mm": (
                vision_target.size * 1000
            ).tolist(),

            "pick_result": pick_result,

            "success": bool(
                pick_result["success"]
            ),

            "seed": seed,

            "scene_mode": (
                "fixed" if seed is None else "random"
            ),

        }


        def json_converter(value):

            if isinstance(value, np.ndarray):

                return value.tolist()

            if isinstance(value, np.generic):

                return value.item()

            raise TypeError(
                f"Unsupported type: {type(value)}"
            )


        with open(

            output_dir / "pick_result.json",

            "w"

        ) as f:

            json.dump(

                vision_pick_result,

                f,

                indent=4,

                default=json_converter

            )


        print(

            "Vision pick result saved:",

            output_dir / "pick_result.json"

        )

        if not pick_result["success"]:

            raise RuntimeError(

                "Vision-guided book pick failed"

            )

        print("Vision pick success: True")

    finally:

        camera.close()


if __name__ == "__main__":

    main()