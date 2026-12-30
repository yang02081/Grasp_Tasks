from pathlib import Path
import sys

import numpy as np
import mujoco
import cv2
import json


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src")
)

from build_robot import build_robot
from build_book_scene import add_book_scene
from camera import RGBDCamera
from book_perception import BookPerception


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


# ==========================================
# 7. Main test
# ==========================================

def main():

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

        / "drawer_camera"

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

        # Capture RGB-D data

        rgb, depth = camera.capture()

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

        with open(

            output_dir / "result.json",

            "w"

        ) as f:

            json.dump(

                result,

                f,

                indent=4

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