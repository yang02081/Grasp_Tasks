import numpy as np
import mujoco

from scipy.spatial.transform import Rotation

from copy import deepcopy

BOOK_DRAWER_MAP = {

    "book_small": "top",

    "book_medium": "middle",

    "book_large": "bottom"

}


PLACEMENT_MARGIN = 0.005

NEAR_SUPPORT_CLEARANCE = 0.003

PREPLACE_DISTANCE = 0.120

CABINET_OVERHEAD_CLEARANCE = 0.050

# ==========================================
# Placement position search
# ==========================================

PLACEMENT_Y_OFFSETS = [

    0.000,

    0.010,

    0.020,

    0.030,

    0.040

]

MIN_PLACEMENT_CLEARANCE_MM = 5.0

class BookPlacementPlanner:

    def __init__(

        self,

        robot,

        book_controller

    ):

        self.robot = robot

        self.model = robot.model

        self.data = robot.data

        self.book_controller = book_controller

        if (

            book_controller.model is not self.model

            or

            book_controller.data is not self.data

        ):

            raise ValueError(

                "Controllers must share model/data"

            )

    # ======================================
    # 1. Rotation around world Z axis
    # ======================================

    @staticmethod
    def rotation_z(yaw_deg):

        yaw = np.deg2rad(yaw_deg)

        c = np.cos(yaw)

        s = np.sin(yaw)

        return np.array([

            [c, -s, 0],

            [s,  c, 0],

            [0,  0, 1]

        ])

    # ======================================
    # 2. Book pose -> TCP pose
    # ======================================

    @staticmethod
    def book_to_tcp_pose(

        book_position,

        book_rotation,

        relative_position,

        relative_rotation

    ):

        tcp_rotation = (

            book_rotation

            @ relative_rotation.T

        )

        tcp_position = (

            book_position

            - tcp_rotation

            @ relative_position

        )

        return tcp_position, tcp_rotation

    # ======================================
    # 3. TCP pose -> book pose
    # ======================================

    @staticmethod
    def tcp_to_book_pose(

        tcp_position,

        tcp_rotation,

        relative_position,

        relative_rotation

    ):

        book_position = (

            tcp_position

            + tcp_rotation

            @ relative_position

        )

        book_rotation = (

            tcp_rotation

            @ relative_rotation

        )

        return book_position, book_rotation


        # ======================================
    # 4. Geometry bounds
    # ======================================

    def get_geom_bounds(self, geom_name):

        geom_id = self.model.geom(

            geom_name

        ).id

        center = (

            self.data.geom_xpos[geom_id]

            .copy()

        )

        rotation = (

            self.data.geom_xmat[geom_id]

            .reshape(3, 3)

        )

        half_size = (

            self.model.geom_size[geom_id, :3]

        )

        world_half_size = (

            np.abs(rotation) @ half_size

        )

        return (

            center - world_half_size,

            center + world_half_size

        )

    # ======================================
    # 5. Cabinet bounds
    # ======================================

    def get_cabinet_bounds(self):

        cabinet_id = self.model.body(

            "drawer_cabinet"

        ).id

        bounds = []

        for i in range(self.model.ngeom):

            if (

                self.model.geom_bodyid[i]

                != cabinet_id

            ):

                continue

            if (

                self.model.geom_type[i]

                != mujoco.mjtGeom.mjGEOM_BOX

            ):

                continue

            name = self.model.geom(i).name

            if name:

                bounds.append(

                    self.get_geom_bounds(name)

                )

        if not bounds:

            raise RuntimeError(

                "Cabinet geometry not found"

            )

        lower = np.min(

            [b[0] for b in bounds],

            axis=0

        )

        upper = np.max(

            [b[1] for b in bounds],

            axis=0

        )

        return lower, upper

    # ======================================
    # 6. Actual drawer region
    # ======================================

    def get_drawer_region(self, level):

        mujoco.mj_forward(

            self.model,

            self.data

        )

        name = f"{level}_drawer"

        joint_id = self.model.joint(

            f"{name}_slide"

        ).id

        qpos_id = (

            self.model.jnt_qposadr[joint_id]

        )

        opening = float(

            self.data.qpos[qpos_id]

        )

        travel = float(

            self.model.jnt_range[joint_id, 1]

        )

        if opening < travel - 0.010 - 1e-9:

            raise RuntimeError(

                f"Drawer not sufficiently open: {level}"

            )

        _, left_upper = self.get_geom_bounds(

            f"{name}_left_wall"

        )

        right_lower, right_upper = (

            self.get_geom_bounds(

                f"{name}_right_wall"

            )

        )

        _, back_upper = self.get_geom_bounds(

            f"{name}_back_wall"

        )

        front_lower, front_upper = (

            self.get_geom_bounds(

                f"{name}_front_panel"

            )

        )

        _, bottom_upper = self.get_geom_bounds(

            f"{name}_bottom"

        )

        _, cabinet_upper = (

            self.get_cabinet_bounds()

        )

        x_min = left_upper[0]

        x_max = right_lower[0]

        y_min = back_upper[1]

        y_max = front_lower[1]

        floor_z = bottom_upper[2]

        rim_z = min(

            left_upper[2],

            right_upper[2],

            back_upper[2],

            front_upper[2]

        )

        exposed_y_min = max(

            y_min,

            cabinet_upper[1]

        )

        return {

            "opening": opening,

            "x_min": x_min,

            "x_max": x_max,

            "y_min": y_min,

            "y_max": y_max,

            "floor_z": floor_z,

            "rim_z": rim_z,

            "exposed_y_min": exposed_y_min,

            "exposed_y_max": y_max,

            "cabinet_top": cabinet_upper[2]

        }

        # ======================================
    # 7. Actual book dimensions
    # ======================================

    def get_book_dimensions(self, book_name):

        geom_id = self.model.geom(

            f"{book_name}_collision"

        ).id

        if (

            self.model.geom_type[geom_id]

            != mujoco.mjtGeom.mjGEOM_BOX

        ):

            raise RuntimeError(

                "Book collision geom must be a box"

            )

        return (

            self.model.geom_size[geom_id, :3]

            * 2

        ).copy()

    # ======================================
    # 8. Placement candidate generation
    # ======================================

    def generate_candidates(self, book_name):

        if (

            self.book_controller.get_held_book()

            != book_name

        ):

            raise RuntimeError(

                "Target book is not held"

            )

        verification = (

            self.book_controller.verify_grasp()

        )

        if not verification["success"]:

            raise RuntimeError(

                "Current book grasp is unstable"

            )

        level = BOOK_DRAWER_MAP[book_name]

        region = self.get_drawer_region(level)

        dimensions = self.get_book_dimensions(

            book_name

        )

        relative_position, relative_rotation = (

            self.book_controller

            .get_relative_book_pose(book_name)

        )

        long_axis = int(

            np.argmax(dimensions[:2])

        )

        # Align the actual local long axis
        # with the requested world direction.

        base_yaw = (

            0.0 if long_axis == 0 else -90.0

        )

        orientations = [

            ("long_x", base_yaw),

            ("long_x", base_yaw + 180.0),

            ("long_y", base_yaw + 90.0),

            ("long_y", base_yaw + 270.0)

        ]

        candidates = []

        for orientation, yaw in orientations:

            book_rotation = self.rotation_z(yaw)

            world_size = (

                np.abs(book_rotation)

                @ dimensions

            )

            x_clearance = (

                region["x_max"]

                - region["x_min"]

                - world_size[0]

            ) / 2

            y_clearance = (

                region["exposed_y_max"]

                - region["exposed_y_min"]

                - world_size[1]

            ) / 2

            vertical_clearance = (

                region["rim_z"]

                - region["floor_z"]

                - dimensions[2]

            )

            if (

                min(x_clearance, y_clearance)

                < PLACEMENT_MARGIN - 1e-9

                or

                vertical_clearance

                < NEAR_SUPPORT_CLEARANCE

            ):

                continue

            # Book center at the exposed-region center

            resting_position = np.array([

                (

                    region["x_min"]

                    + region["x_max"]

                ) / 2,

                (

                    region["exposed_y_min"]

                    + region["exposed_y_max"]

                ) / 2,

                region["floor_z"]

                + dimensions[2] / 2

            ])

            # 3 mm above the supporting floor

            near_support_position = (

                resting_position.copy()

            )

            near_support_position[2] += (

                NEAR_SUPPORT_CLEARANCE

            )

            # Safe pre-placement book-center height

            preplace_position = (

                near_support_position.copy()

            )

            preplace_position[2] = max(

                near_support_position[2]

                + PREPLACE_DISTANCE,

                region["cabinet_top"]

                + CABINET_OVERHEAD_CLEARANCE

                + dimensions[2] / 2

            )

            candidate = {

                "book_name": book_name,

                "drawer": level,

                "orientation": orientation,

                "yaw_deg": yaw,

                "drawer_opening_mm":

                    region["opening"] * 1000,

                "x_clearance_mm":

                    x_clearance * 1000,

                "y_clearance_mm":

                    y_clearance * 1000,

                "book_rotation": book_rotation,

                "relative_position":

                    relative_position.copy(),

                "relative_rotation":

                    relative_rotation.copy(),

                "book_resting_position":

                    resting_position,

                "book_near_support_position":

                    near_support_position,

                "book_preplace_position":

                    preplace_position

            }

            # Convert three book poses
            # into corresponding TCP poses.

            for stage, position in [

                ("resting", resting_position),

                ("near_support", near_support_position),

                ("preplace", preplace_position)

            ]:

                tcp_position, tcp_rotation = (

                    self.book_to_tcp_pose(

                        position,

                        book_rotation,

                        relative_position,

                        relative_rotation

                    )

                )

                candidate[f"tcp_{stage}_position"] = (

                    tcp_position

                )

                candidate[f"tcp_{stage}_rotation"] = (

                    tcp_rotation

                )

            candidates.append(candidate)

        # Prefer Long X and larger clearance

        candidates.sort(

            key=lambda c: (

                c["orientation"] != "long_x",

                -min(

                    c["x_clearance_mm"],

                    c["y_clearance_mm"]

                )

            )

        )

        if not candidates:

            raise RuntimeError(

                "No feasible placement candidate"

            )

        candidates = self.expand_y_offsets(
            candidates
        )

        print("\n===== PLACEMENT POSITION SEARCH =====")

        print(
            "Total placement candidates:",
            len(candidates)
        )

        for i, candidate in enumerate(candidates):

            print(

                f"Candidate {i + 1}: "

                f"orientation={candidate['orientation']} | "

                f"yaw={candidate['yaw_deg']:.1f} deg | "

                f"Y offset={candidate['y_offset_mm']:.1f} mm | "

                f"Y clearance={candidate['y_clearance_mm']:.1f} mm"
            )

        return candidates

        # ======================================
    # 9. Pose conversion verification
    # ======================================

    def verify_candidate(self, candidate):

        results = {}

        relative_position = (

            candidate["relative_position"]

        )

        relative_rotation = (

            candidate["relative_rotation"]

        )

        book_rotation = (

            candidate["book_rotation"]

        )

        for stage in [

            "resting",

            "near_support",

            "preplace"

        ]:

            tcp_position = candidate[

                f"tcp_{stage}_position"

            ]

            tcp_rotation = candidate[

                f"tcp_{stage}_rotation"

            ]

            target_position = candidate[

                f"book_{stage}_position"

            ]

            predicted_position, predicted_rotation = (

                self.tcp_to_book_pose(

                    tcp_position,

                    tcp_rotation,

                    relative_position,

                    relative_rotation

                )

            )

            position_error = np.linalg.norm(

                predicted_position

                - target_position

            ) * 1000

            rotation_error = Rotation.from_matrix(

                book_rotation.T

                @ predicted_rotation

            ).magnitude()

            rotation_error_deg = np.rad2deg(

                rotation_error

            )

            orthogonality_error = np.linalg.norm(

                tcp_rotation.T

                @ tcp_rotation

                - np.eye(3)

            )

            determinant = np.linalg.det(

                tcp_rotation

            )

            success = bool(

                position_error < 1e-6

                and

                rotation_error_deg < 1e-6

                and

                orthogonality_error < 1e-6

                and

                abs(determinant - 1.0) < 1e-6

            )

            results[stage] = {

                "success": success,

                "position_error_mm":

                    float(position_error),

                "rotation_error_deg":

                    float(rotation_error_deg),

                "rotation_determinant":

                    float(determinant)

            }

        return {

            "success": all(

                r["success"]

                for r in results.values()

            ),

            "stages": results

        }

        # ==========================================
    # Expand placement candidates along Y
    # ==========================================

    def expand_y_offsets(self, candidates):

        expanded_candidates = []

        for offset in PLACEMENT_Y_OFFSETS:

            offset_mm = offset * 1000.0

            for candidate in candidates:

                original_clearance = float(

                    candidate["y_clearance_mm"]
                )

                remaining_clearance = (

                    original_clearance
                    - offset_mm
                )

                # Reject positions that leave
                # insufficient geometric clearance.

                if (

                    remaining_clearance

                    < MIN_PLACEMENT_CLEARANCE_MM

                ):

                    continue

                new_candidate = deepcopy(
                    candidate
                )

                # Shift all related book and TCP poses.

                shift = np.array([

                    0.0,

                    offset,

                    0.0

                ])

                position_keys = [

                    "book_resting_position",

                    "book_near_support_position",

                    "book_preplace_position",

                    "tcp_resting_position",

                    "tcp_near_support_position",

                    "tcp_preplace_position"

                ]

                for key in position_keys:

                    new_candidate[key] = (

                        np.asarray(

                            new_candidate[key],

                            dtype=float

                        ).copy()

                        + shift
                    )

                # Save candidate identity.

                new_candidate["y_offset_mm"] = (
                    offset_mm
                )

                new_candidate["y_clearance_mm"] = (
                    remaining_clearance
                )

                expanded_candidates.append(
                    new_candidate
                )

        return expanded_candidates