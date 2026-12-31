from pathlib import Path
import sys

import numpy as np
import mujoco
import cv2
import json
import argparse


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src")
)

from build_robot import build_robot
from build_book_scene import add_book_scene
from camera import RGBDCamera
from book_perception import BookPerception
from drawer_perception import DrawerPerception


# ==========================================
# 1. Configuration
# ==========================================

CAMERA_NAME = "side_camera"

CAMERA_WIDTH = 640

CAMERA_HEIGHT = 480


JOINT_NAMES = [

    "shoulder_pan_joint",

    "shoulder_lift_joint",

    "elbow_joint",

    "wrist_1_joint",

    "wrist_2_joint",

    "wrist_3_joint"

]


OBSERVATION_DEG = [

    90,

    -90,

    90,

    -90,

    -90,

    0

]


DRAWER_LEVELS = [

    "top",

    "middle",

    "bottom"

]


# Broad cabinet observation region

X_RANGE = [0.38, 0.72]

Y_RANGE = [-0.58, -0.05]

Z_RANGE = [0.12, 0.45]


# ==========================================
# 2. Initialize observation pose
# ==========================================

def set_observation_pose(model, data):

    observation_q = np.deg2rad(
        OBSERVATION_DEG
    )

    for name, angle in zip(
        JOINT_NAMES,
        observation_q
    ):

        joint_id = model.joint(name).id

        qpos_id = model.jnt_qposadr[
            joint_id
        ]

        dof_id = model.jnt_dofadr[
            joint_id
        ]

        actuator_id = model.actuator(
            name + "_act"
        ).id

        data.qpos[qpos_id] = angle

        data.qvel[dof_id] = 0.0

        data.ctrl[actuator_id] = angle

    gripper_id = model.actuator(
        "gripper_fingers_actuator"
    ).id

    data.ctrl[gripper_id] = 0.0

    mujoco.mj_forward(model, data)

    print("\n===== OBSERVATION POSE =====")

    print(
        "Joint angles:",
        OBSERVATION_DEG
    )


# ==========================================
# 3. Stabilize scene
# ==========================================

def stabilize_scene(
    model,
    data,
    duration=2.0
):

    steps = int(

        np.ceil(
            duration / model.opt.timestep
        )

    )

    for _ in range(steps):

        mujoco.mj_step(model, data)

    mujoco.mj_forward(model, data)

    print("\nScene stabilized.")


# ==========================================
# 4. Cabinet region segmentation
# ==========================================

def segment_cabinet(
    depth,
    world_points
):

    x = world_points[:, :, 0]

    y = world_points[:, :, 1]

    z = world_points[:, :, 2]

    mask = (

        np.isfinite(depth)

        & (depth > 0)

        & np.all(
            np.isfinite(world_points),
            axis=2
        )

        & (x >= X_RANGE[0])

        & (x <= X_RANGE[1])

        & (y >= Y_RANGE[0])

        & (y <= Y_RANGE[1])

        & (z >= Z_RANGE[0])

        & (z <= Z_RANGE[1])

    )

    return mask


# ==========================================
# 5. Create depth visualization
# ==========================================

def make_depth_image(depth):

    valid = (

        np.isfinite(depth)

        & (depth > 0)

    )

    depth_image = np.zeros(
        depth.shape,
        dtype=np.uint8
    )

    if np.any(valid):

        depth_min = np.percentile(
            depth[valid],
            2
        )

        depth_max = np.percentile(
            depth[valid],
            98
        )

        normalized = (

            depth[valid] - depth_min

        ) / max(
            depth_max - depth_min,
            1e-6
        )

        depth_image[valid] = (

            np.clip(
                normalized,
                0,
                1
            ) * 255

        ).astype(np.uint8)

    colored = cv2.applyColorMap(

        depth_image,

        cv2.COLORMAP_TURBO

    )

    colored[~valid] = 0

    return colored


# ==========================================
# 6. Ground-truth visibility evaluation
# ==========================================

def evaluate_handle_visibility(
    model,
    data,
    world_points,
    valid_mask
):

    points = world_points[valid_mask]

    results = []

    print("\n===== HANDLE VISIBILITY =====")

    for level in DRAWER_LEVELS:

        geom_name = (
            f"{level}_drawer_handle"
        )

        geom_id = model.geom(
            geom_name
        ).id

        position = (
            data.geom_xpos[geom_id].copy()
        )

        rotation = (

            data.geom_xmat[geom_id]

            .reshape(3, 3)

        )

        half_size = (

            model.geom_size[
                geom_id, :3
            ].copy()

        )

        # Transform measured points into
        # the handle's local coordinate system.

        local_points = (

            points - position

        ) @ rotation

        # Approximate visibility diagnosis.
        # Allow 2 mm boundary tolerance.

        tolerance = 0.002

        inside = np.all(

            np.abs(local_points)

            <= half_size + tolerance,

            axis=1

        )

        point_count = int(
            np.count_nonzero(inside)
        )

        print("\nDrawer:", level)

        print("Handle:", geom_name)

        print(
            "True handle position:",
            position
        )

        print(
            "Handle dimensions (mm):",
            half_size * 2000
        )

        print(
            "Points near handle:",
            point_count
        )

        results.append({

            "level": level,

            "handle_name": geom_name,

            "ground_truth_position":
                position.tolist(),

            "size_mm":
                (half_size * 2000).tolist(),

            "near_handle_points":
                point_count

        })

    return results

def evaluate_drawer_perception(

    model,

    data,

    detections

):

    matches = []

    position_errors = []

    print("\n===== HANDLE POSITION EVALUATION =====")

    for detection in detections:

        level = detection["level"]

        geom_id = model.geom(

            f"{level}_drawer_handle"

        ).id

        ground_truth = (

            data.geom_xpos[geom_id].copy()

        )

        estimated = np.asarray(

            detection["position"],

            dtype=float

        )

        error_xyz = (

            estimated - ground_truth

        ) * 1000

        position_error = float(

            np.linalg.norm(error_xyz)

        )

        position_errors.append(

            position_error

        )

        passed = bool(

            position_error <= 5.0

        )

        print("\nDrawer:", level)

        print(

            "Ground truth:",

            ground_truth

        )

        print(

            "Estimated position:",

            estimated

        )

        print(

            "XYZ error (mm):",

            error_xyz

        )

        print(

            "3D position error (mm):",

            position_error

        )

        print("PASS:", passed)

        matches.append({

            "level": level,

            "estimated_position":
                estimated.tolist(),

            "ground_truth_position":
                ground_truth.tolist(),

            "position_error_xyz_mm":
                error_xyz.tolist(),

            "position_error_mm":
                position_error,

            "success": passed

        })

    detected_levels = {

        item["level"]

        for item in detections

    }

    all_detected = (

        len(detections) == 3

        and detected_levels == {

            "top",

            "middle",

            "bottom"

        }

    )

    all_accurate = (

        len(matches) == 3

        and all(

            item["success"]

            for item in matches

        )

    )

    success = (

        all_detected

        and all_accurate

    )

    mean_error = (

        float(np.mean(position_errors))

        if position_errors

        else None

    )

    max_error = (

        float(np.max(position_errors))

        if position_errors

        else None

    )

    rmse = (

        float(

            np.sqrt(

                np.mean(

                    np.square(
                        position_errors
                    )

                )

            )

        )

        if position_errors

        else None

    )

    return {

        "success": bool(success),

        "detected_handles":
            len(detections),

        "all_handles_detected":
            all_detected,

        "all_positions_accurate":
            all_accurate,

        "mean_position_error_mm":
            mean_error,

        "max_position_error_mm":
            max_error,

        "position_rmse_mm":
            rmse,

        "matches":
            matches

    }

def get_drawer_opening(model, data, level):

    joint_name = (
        f"{level}_drawer_slide"
    )

    joint_id = model.joint(
        joint_name
    ).id

    qpos_id = model.jnt_qposadr[
        joint_id
    ]

    return float(
        data.qpos[qpos_id]
    )

def set_drawer_opening(

    model,

    data,

    level,

    opening_mm

):

    joint_name = (
        f"{level}_drawer_slide"
    )

    joint_id = model.joint(
        joint_name
    ).id

    qpos_id = model.jnt_qposadr[
        joint_id
    ]

    dof_id = model.jnt_dofadr[
        joint_id
    ]

    opening = opening_mm / 1000.0

    lower, upper = (
        model.jnt_range[joint_id]
    )

    if (

        opening < lower - 1e-9

        or opening > upper + 1e-9

    ):

        raise ValueError(

            f"Opening {opening_mm} mm "

            f"outside drawer joint range "

            f"[{lower * 1000}, "

            f"{upper * 1000}] mm"

        )

    data.qpos[qpos_id] = np.clip(

        opening,

        lower,

        upper

    )

    data.qvel[dof_id] = 0.0

    mujoco.mj_forward(

        model,

        data

    )

    print("\n===== DRAWER TEST STATE =====")

    print("Drawer:", level)

    print(

        "Requested opening (mm):",

        opening_mm

    )

    print(

        "Actual opening (mm):",

        data.qpos[qpos_id] * 1000

    )
    
# ==========================================
# 7. Main test
# ==========================================

def main():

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

    parser.add_argument(

        "--opening",

        type=float,

        default=0.0,

        help="Drawer opening distance in mm"

    )

    args = parser.parse_args()

    target_level = args.level

    opening_mm = args.opening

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

    output_dir = (

        ROOT

        / "results"

        / "drawer_state_perception"

        / target_level

        / f"opening_{opening_mm:g}mm"

    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    camera = RGBDCamera(

        model,

        data,

        camera_name=CAMERA_NAME,

        width=CAMERA_WIDTH,

        height=CAMERA_HEIGHT

    )

    try:

        drawer_perception = DrawerPerception(
            camera
        )

        # ======================================
        # 1. Observe the closed reference
        # ======================================

        print("\n===== CLOSED DRAWER OBSERVATION =====")

        closed_rgb, closed_depth = (
            camera.capture()
        )

        closed_detections, closed_annotated, closed_mask = (

            drawer_perception.detect(

                closed_rgb,

                closed_depth

            )

        )

        closed_candidates = [

            item

            for item in closed_detections

            if item["level"] == target_level

        ]

        if len(closed_candidates) != 1:

            raise RuntimeError(

                "Failed to obtain closed handle reference"

            )

        closed_position = np.asarray(

            closed_candidates[0]["position"],

            dtype=float

        ).copy()

        closed_joint_position = (

            get_drawer_opening(

                model,

                data,

                target_level

            )

        )

        if abs(closed_joint_position) > 0.0005:

            raise RuntimeError(

                "Reference drawer is not fully closed"

            )

        print(

            "Closed vision position:",

            closed_position

        )

        cv2.imwrite(

            str(

                output_dir / "closed_reference.png"

            ),

            closed_annotated

        )

        # ======================================
        # 2. Set experimental drawer opening
        # ======================================

        set_drawer_opening(

            model,

            data,

            target_level,

            opening_mm

        )

        # ======================================
        # 3. Capture current drawer state
        # ======================================

        rgb, depth = camera.capture()

        # ==========================================
        # Drawer handle perception
        # ==========================================

        detections, annotated, segmentation = (

            drawer_perception.detect(

                rgb,

                depth

            )

        )

        evaluation = evaluate_drawer_perception(

            model,

            data,

            detections

        )

        # ==========================================
        # Drawer opening estimation
        # ==========================================

        print("\n===== DRAWER OPENING ESTIMATION =====")

        current_candidates = [

            item

            for item in detections

            if item["level"] == target_level

        ]

        state_result = {

            "level": target_level,

            "requested_opening_mm":
                float(opening_mm),

            "closed_reference_position":
                closed_position.tolist(),

            "target_detected": False,

            "estimated_opening_mm": None,

            "actual_opening_mm": None,

            "opening_error_mm": None,

            "target_position_error_mm": None,

            "success": False

        }

        if len(current_candidates) == 1:

            current_detection = (
                current_candidates[0]
            )

            current_position = np.asarray(

                current_detection["position"],

                dtype=float

            )

            # Vision-only opening estimation

            estimated_opening = (

                current_position[1]

                - closed_position[1]

            )

            # Ground truth for evaluation only

            current_joint_position = (

                get_drawer_opening(

                    model,

                    data,

                    target_level

                )

            )

            actual_opening = (

                current_joint_position

                - closed_joint_position

            )

            opening_error = abs(

                estimated_opening

                - actual_opening

            )

            target_matches = [

                item

                for item in evaluation["matches"]

                if item["level"] == target_level

            ]

            position_error = float(

                target_matches[0][

                    "position_error_mm"

                ]

            )

            state_success = bool(

                opening_error * 1000 <= 5.0

                and position_error <= 5.0

            )

            state_result.update({

                "target_detected": True,

                "current_vision_position":
                    current_position.tolist(),

                "estimated_opening_mm":
                    float(estimated_opening * 1000),

                "actual_opening_mm":
                    float(actual_opening * 1000),

                "opening_error_mm":
                    float(opening_error * 1000),

                "target_position_error_mm":
                    position_error,

                "success":
                    state_success

            })

            print(

                "Closed reference:",

                closed_position

            )

            print(

                "Current vision position:",

                current_position

            )

            print(

                "Estimated opening (mm):",

                estimated_opening * 1000

            )

            print(

                "Actual opening (mm):",

                actual_opening * 1000

            )

            print(

                "Opening estimation error (mm):",

                opening_error * 1000

            )

            print(

                "Handle position error (mm):",

                position_error

            )

        else:

            print(

                "Target handle not uniquely detected"

            )

        cv2.imwrite(

            str(

                output_dir / "detections.png"

            ),

            annotated

        )

        cv2.imwrite(

            str(

                output_dir / "handle_segmentation.png"

            ),

            segmentation

        )

        print("\n===== RGB-D CAPTURE =====")

        print("Camera:", CAMERA_NAME)

        print("RGB shape:", rgb.shape)

        print("Depth shape:", depth.shape)

        # Reuse verified depth back-projection

        projector = BookPerception(camera)

        world_points = (
            projector.depth_to_world(depth)
        )

        print(
            "World point cloud shape:",
            world_points.shape
        )

        # Segment broad cabinet region

        cabinet_mask = segment_cabinet(

            depth,

            world_points

        )

        cabinet_points = (

            world_points[cabinet_mask]

        )

        print("\n===== CABINET ROI =====")

        print(
            "Number of points:",
            len(cabinet_points)
        )

        if len(cabinet_points) == 0:

            raise RuntimeError(

                "No valid cabinet points found"

            )

        print(

            "Minimum coordinates:",

            cabinet_points.min(axis=0)

        )

        print(

            "Maximum coordinates:",

            cabinet_points.max(axis=0)

        )

        # ==================================
        # Save RGB image
        # ==================================

        bgr = cv2.cvtColor(

            rgb,

            cv2.COLOR_RGB2BGR

        )

        cv2.imwrite(

            str(output_dir / "rgb.png"),

            bgr

        )

        # ==================================
        # Save depth image
        # ==================================

        depth_image = make_depth_image(
            depth
        )

        cv2.imwrite(

            str(output_dir / "depth.png"),

            depth_image

        )

        # ==================================
        # Save cabinet mask
        # ==================================

        mask_image = (

            cabinet_mask.astype(np.uint8)

            * 255

        )

        cv2.imwrite(

            str(output_dir / "cabinet_mask.png"),

            mask_image

        )

        # ==================================
        # Save masked RGB image
        # ==================================

        cabinet_rgb = np.zeros_like(bgr)

        cabinet_rgb[cabinet_mask] = (
            bgr[cabinet_mask]
        )

        cv2.imwrite(

            str(
                output_dir / "cabinet_rgb.png"
            ),

            cabinet_rgb

        )

        # ==================================
        # Save raw depth and point cloud
        # ==================================

        np.save(

            output_dir / "depth.npy",

            depth

        )

        np.save(

            output_dir / "world_points.npy",

            world_points

        )

        np.save(

            output_dir / "cabinet_points.npy",

            cabinet_points

        )

        # ==================================
        # Evaluation only
        # ==================================

        valid_mask = (

            np.isfinite(depth)

            & (depth > 0)

            & np.all(
                np.isfinite(world_points),
                axis=2
            )

        )

        visibility_results = (
            evaluate_handle_visibility(

                model,

                data,

                world_points,

                valid_mask

            )
        )

        result = {

            "camera": CAMERA_NAME,

            "camera_width": CAMERA_WIDTH,

            "camera_height": CAMERA_HEIGHT,

            "cabinet_points":
                int(len(cabinet_points)),

            "handle_visibility":
                visibility_results

        }

        result["detections"] = [

            {

                key: (

                    value.tolist()

                    if isinstance(value, np.ndarray)

                    else value

                )

                for key, value in detection.items()

            }

            for detection in detections

        ]

        result["evaluation"] = evaluation

        result["drawer_state"] = state_result

        with open(

            output_dir / "result.json",

            "w"

        ) as f:

            json.dump(

                result,

                f,

                indent=4

            )

        print("\n===== DRAWER PERCEPTION RESULT =====")

        print(

            "Detected handles:",

            evaluation["detected_handles"]

        )

        print(

            "Mean position error (mm):",

            evaluation["mean_position_error_mm"]

        )

        print(

            "Maximum position error (mm):",

            evaluation["max_position_error_mm"]

        )

        print(

            "Position RMSE (mm):",

            evaluation["position_rmse_mm"]

        )

        print(

            "Test success:",

            evaluation["success"]

        )

        print("\n===== FINAL STATE RESULT =====")

        for key, value in state_result.items():

            print(f"{key}: {value}")

        experiment_success = bool(

            state_result["success"]

            and (

                opening_mm != 0.0

                or evaluation["success"]

            )

        )

        print(

            "Test success:",

            experiment_success

        )

        if not experiment_success:

            raise RuntimeError(

                "Drawer state perception test failed"

            )

        print("\n===== FINAL RESULT =====")

        print(
            "RGB-D capture success: True"
        )

        print(
            "World point cloud conversion success: True"
        )

        print(
            "Cabinet ROI extraction success: True"
        )

        print("Results saved:", output_dir)

    finally:

        camera.close()


if __name__ == "__main__":

    main()