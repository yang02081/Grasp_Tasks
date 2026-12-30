import numpy as np
import mujoco

from drawer_path_planner import (
    DrawerPathPlanner,
    ARM_BODY_NAMES
)


BOOK_NAMES = [

    "book_small",

    "book_medium",

    "book_large"

]

GRASP_Z_OFFSETS = [

    0.000,

    0.003,

    0.006,

    0.009,

    0.012,

    0.015

]

PREGRASP_DISTANCE = 0.120

CARTESIAN_STEP = 0.005

MAX_JOINT_CHANGE = 8.0

COLLISION_TOL = 0.0001

MIN_PAD_OVERLAP = 0.002


def is_robot_body(name):

    name = name or ""

    return (

        name in ARM_BODY_NAMES

        or name.startswith("gripper_")

    )


class BookGraspPlanner:

    def __init__(self, robot):

        self.robot = robot

        self.model = robot.model

        self.data = robot.data

        # Reuse the validated IK and
        # global motion planning functions.

        self.ik = DrawerPathPlanner(robot)

        self.test_data = self.ik.test_data

        self.qpos_ids = robot.qpos_ids

        self.home_q = (

            robot.get_joint_positions()

        )

        self.rng = np.random.default_rng(42)

    # ======================================
    # 1. Generate book grasp pose
    # ======================================

    def get_grasp_pose(

        self,

        book_name,

        z_offset=0.0,

        flip=False,

        vision_target=None

    ):

        # ==========================================
        # Ground Truth / Vision perception mode
        # ==========================================

        if vision_target is None:

            # Ground Truth mode

            mujoco.mj_forward(
                self.model,
                self.data
            )

            geom_id = self.model.geom(
                f"{book_name}_collision"
            ).id

            center = (
                self.data.geom_xpos[geom_id]
                .copy()
            )

            rotation = (
                self.data.geom_xmat[geom_id]
                .reshape(3, 3)
                .copy()
            )

            dimensions = (
                self.model.geom_size[geom_id, :3]
                * 2
            )

        else:

            # Vision mode

            if vision_target.book_name != book_name:

                raise ValueError(
                    "Vision target does not match book name"
                )

            center = vision_target.position.copy()

            rotation = vision_target.get_book_rotation()

            dimensions = vision_target.size.copy()

        # Determine short horizontal axis.

        short_axis = int(

            np.argmin(dimensions[:2])

        )

        closing_direction = (

            rotation[:, short_axis]

            .copy()

        )

        closing_direction[2] = 0.0

        closing_direction /= np.linalg.norm(

            closing_direction

        )

        if flip:

            closing_direction *= -1

        # TCP approaches downward.

        approach_direction = np.array([

            0.0,

            0.0,

            -1.0

        ])

        grasp_rotation = (

            self.ik.make_grasp_rotation(

                approach_direction,

                closing_direction

            )

        )

        grasp_position = center.copy()

        grasp_position[2] += z_offset

        pregrasp_position = grasp_position.copy()

        pregrasp_position[2] += PREGRASP_DISTANCE

        return {

            "grasp": grasp_position,

            "pregrasp": pregrasp_position,

            "lift": pregrasp_position.copy(),

            "rotation": grasp_rotation,

            "z_offset": z_offset,

            "flip": flip

        }

        # ======================================
    # 2. Collision checking
    # ======================================

    def check_collision(

        self,

        snapshot,

        q

    ):

        return self.ik.check_collision(

            snapshot,

            q,

            "top",

            False

        )

    # ======================================
    # 3. Interpolated collision checking
    # ======================================

    def check_segment(

        self,

        snapshot,

        q1,

        q2

    ):

        change = np.max(

            np.abs(

                np.rad2deg(q2 - q1)

            )

        )

        n = max(

            1,

            int(np.ceil(change / 0.5))

        )

        for alpha in np.linspace(

            0,

            1,

            n + 1

        ):

            q = q1 + alpha * (q2 - q1)

            valid, collision = (

                self.check_collision(

                    snapshot,

                    q

                )

            )

            if not valid:

                return False, collision

        return True, None

        # ======================================
    # 4. Finger pad overlap verification
    # ======================================

    def check_pad_overlap(self, book_name):

        book_id = self.model.geom(

            f"{book_name}_collision"

        ).id

        book_center = (

            self.test_data.geom_xpos[book_id]

        )

        book_rotation = (

            self.test_data.geom_xmat[book_id]

            .reshape(3, 3)

        )

        half_size = (

            self.model.geom_size[book_id, :3]

        )

        half_z = np.sum(

            np.abs(book_rotation[2, :])

            * half_size

        )

        book_bottom = book_center[2] - half_z

        book_top = book_center[2] + half_z

        overlaps = {}

        for side in ["left", "right"]:

            values = []

            for i in range(self.model.ngeom):

                name = self.model.geom(i).name

                if name not in [

                    f"gripper_{side}_pad1",

                    f"gripper_{side}_pad2"

                ]:

                    continue

                if (

                    self.model.geom_type[i]

                    != mujoco.mjtGeom.mjGEOM_BOX

                ):

                    continue

                R = (

                    self.test_data.geom_xmat[i]

                    .reshape(3, 3)

                )

                pad_half_z = np.sum(

                    np.abs(R[2, :])

                    * self.model.geom_size[i, :3]

                )

                z = self.test_data.geom_xpos[i, 2]

                pad_bottom = z - pad_half_z

                pad_top = z + pad_half_z

                overlap = max(

                    0.0,

                    min(pad_top, book_top)

                    - max(pad_bottom, book_bottom)

                )

                values.append(overlap)

            if not values:

                raise RuntimeError(

                    f"No box-shaped {side} pad found"

                )

            overlaps[side] = max(values)

        success = (

            overlaps["left"] >= MIN_PAD_OVERLAP

            and

            overlaps["right"] >= MIN_PAD_OVERLAP

        )

        return success, overlaps

        # ======================================
    # 5. Continuous grasp trajectory
    # ======================================

    def test_trajectory(

        self,

        book_name,

        pose,

        snapshot,

        initial_q

    ):

        start = pose["pregrasp"]

        end = pose["grasp"]

        rotation = pose["rotation"]

        distance = np.linalg.norm(

            end - start

        )

        n = max(

            1,

            int(

                np.ceil(

                    distance / CARTESIAN_STEP

                )

            )

        )

        waypoints = [

            start + alpha * (end - start)

            for alpha in np.linspace(

                0, 1, n + 1

            )

        ]

        joint_path = []

        q_seed = initial_q.copy()

        max_pe = 0.0

        max_re = 0.0

        max_change = 0.0

        for i, target in enumerate(waypoints):

            success, q, pe, re = (

                self.ik.solve_ik(

                    target,

                    rotation,

                    snapshot,

                    q_seed

                )

            )

            if not success:

                return {

                    "success": False,

                    "passed": i,

                    "reason": "IK failed",

                    "position_error_mm": pe,

                    "rotation_error_deg": re

                }

            valid, collision = (

                self.check_collision(

                    snapshot,

                    q

                )

            )

            if not valid:

                return {

                    "success": False,

                    "passed": i,

                    "reason": "Collision detected",

                    "collision": collision

                }

            if joint_path:

                previous_q = joint_path[-1]

                change = np.max(

                    np.abs(

                        np.rad2deg(

                            q - previous_q

                        )

                    )

                )

                if change > MAX_JOINT_CHANGE:

                    return {

                        "success": False,

                        "passed": i,

                        "reason": "Joint discontinuity",

                        "joint_change_deg":

                            float(change)

                    }

                valid, collision = (

                    self.check_segment(

                        snapshot,

                        previous_q,

                        q

                    )

                )

                if not valid:

                    return {

                        "success": False,

                        "passed": i,

                        "reason": "Interpolated collision",

                        "collision": collision

                    }

                max_change = max(

                    max_change,

                    change

                )

            joint_path.append(q.copy())

            q_seed = q.copy()

            max_pe = max(max_pe, pe)

            max_re = max(max_re, re)

        # Refresh final grasp configuration.

        self.check_collision(

            snapshot,

            joint_path[-1]

        )

        overlap_success, overlap = (

            self.check_pad_overlap(book_name)

        )

        if not overlap_success:

            return {

                "success": False,

                "passed": len(joint_path),

                "reason": "Insufficient pad overlap",

                "left_overlap_mm":

                    overlap["left"] * 1000,

                "right_overlap_mm":

                    overlap["right"] * 1000

            }

        return {

            "success": True,

            "passed": len(joint_path),

            "joint_path": joint_path,

            "max_position_error_mm":

                float(max_pe),

            "max_rotation_error_deg":

                float(max_re),

            "max_joint_change_deg":

                float(max_change),

            "left_overlap_mm":

                float(overlap["left"] * 1000),

            "right_overlap_mm":

                float(overlap["right"] * 1000)

        }

    # ======================================
    # 6. Search feasible book grasp
    # ======================================

    def test_book(self, book_name, vision_target=None):

        if vision_target is None:

            print("Grasp planning mode: Ground Truth")

        else:

            print("Grasp planning mode: Vision")

            print(
                "Vision target position:",
                vision_target.position
            )

            print(
                "Vision target yaw (deg):",
                vision_target.yaw_deg
            )

            print(
                "Vision estimated dimensions (mm):",
                vision_target.size * 1000
            )

        if book_name not in BOOK_NAMES:

            raise ValueError(

                f"Unknown book: {book_name}"

            )

        mujoco.mj_forward(

            self.model,

            self.data

        )

        snapshot = self.data.qpos.copy()

        current_q = (

            self.robot.get_joint_positions()

        )

        seeds = [

            current_q.copy(),

            self.home_q.copy(),

            self.ik.observation_q.copy()

        ]

        rng = np.random.default_rng(42)

        for _ in range(20):

            seeds.append(

                rng.uniform(

                    self.ik.lower,

                    self.ik.upper

                )

            )

        best_failure = None

        for z_offset in GRASP_Z_OFFSETS:

            for flip in [False, True]:

                pose = self.get_grasp_pose(

                    book_name,

                    z_offset,

                    flip,

                    vision_target=vision_target
                )

                print(

                    f"Z offset: {z_offset * 1000:.1f} mm"

                    f" | Flip: {flip}"

                )

                for seed in seeds:

                    result = self.test_trajectory(

                        book_name,

                        pose,

                        snapshot,

                        seed

                    )

                    if result["success"]:

                        result["z_offset_mm"] = (

                            z_offset * 1000

                        )

                        result["flip"] = flip

                        result["grasp_position"] = (

                            pose["grasp"]

                        )

                        result["pregrasp_position"] = (

                            pose["pregrasp"]

                        )

                        print(

                            "Grasp planning success: True"

                        )

                        print(

                            "Waypoints:",

                            len(result["joint_path"])

                        )

                        return result

                    if (

                        best_failure is None

                        or result["passed"]

                        >= best_failure["passed"]

                    ):

                        best_failure = result

        print(

            "Grasp planning success: False"

        )

        print("Best failure:", best_failure)

        return best_failure