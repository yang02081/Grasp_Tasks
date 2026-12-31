import numpy as np
import mujoco


# ==========================================
# 1. Randomization configuration
# ==========================================

BOOK_NAMES = [
    "book_small",
    "book_medium",
    "book_large"
]

TABLE_SURFACE_Z = 0.100

X_RANGE = [0.24, 0.86]

Y_RANGE = [0.06, 0.41]

MIN_BOOK_GAP = 0.020

EDGE_MARGIN = 0.010

INITIAL_CLEARANCE = 0.003

MAX_ATTEMPTS = 2000


# ==========================================
# 2. Book randomizer
# ==========================================

class BookRandomizer:

    def __init__(self, model, data, seed=42):

        self.model = model

        self.data = data

        self.seed = seed

        self.rng = np.random.default_rng(seed)

    # ======================================
    # 3. Read book dimensions
    # ======================================

    def get_book_size(self, book_name):

        geom_id = self.model.geom(
            book_name + "_collision"
        ).id

        size = (
            self.model.geom_size[geom_id].copy()
            * 2.0
        )

        return size

    # ======================================
    # 4. Generate random book configurations
    # ======================================

    def sample_layout(self):

        for _ in range(MAX_ATTEMPTS):

            configurations = []

            valid_layout = True

            # Larger books are placed first
            for book_name in reversed(BOOK_NAMES):

                length, width, thickness = (
                    self.get_book_size(book_name)
                )

                radius = 0.5 * np.hypot(
                    length,
                    width
                )

                min_x = (
                    X_RANGE[0]
                    + radius
                    + EDGE_MARGIN
                )

                max_x = (
                    X_RANGE[1]
                    - radius
                    - EDGE_MARGIN
                )

                min_y = (
                    Y_RANGE[0]
                    + radius
                    + EDGE_MARGIN
                )

                max_y = (
                    Y_RANGE[1]
                    - radius
                    - EDGE_MARGIN
                )

                accepted = False

                for _ in range(200):

                    x = self.rng.uniform(
                        min_x,
                        max_x
                    )

                    y = self.rng.uniform(
                        min_y,
                        max_y
                    )

                    yaw = self.rng.uniform(
                        -np.pi,
                        np.pi
                    )

                    position_xy = np.array(
                        [x, y]
                    )

                    collision = False

                    # Reject overlapping books
                    for other in configurations:

                        distance = np.linalg.norm(
                            position_xy
                            - other["position"][:2]
                        )

                        required_distance = (
                            radius
                            + other["radius"]
                            + MIN_BOOK_GAP
                        )

                        if distance < required_distance:

                            collision = True

                            break

                    if collision:

                        continue

                    z = (
                        TABLE_SURFACE_Z
                        + thickness / 2
                        + INITIAL_CLEARANCE
                    )

                    configurations.append({

                        "name": book_name,

                        "position": np.array(
                            [x, y, z]
                        ),

                        "yaw": yaw,

                        "yaw_deg": np.rad2deg(yaw),

                        "radius": radius

                    })

                    accepted = True

                    break

                if not accepted:

                    valid_layout = False

                    break

            if valid_layout:

                return configurations

        raise RuntimeError(
            "Failed to generate random book layout"
        )

    # ======================================
    # 5. Set book free-joint configuration
    # ======================================

    def set_book_pose(
        self,
        book_name,
        position,
        yaw
    ):

        body_id = self.model.body(
            book_name
        ).id

        joint_id = (
            self.model.body_jntadr[body_id]
        )

        if joint_id < 0:

            raise RuntimeError(
                f"No joint found for {book_name}"
            )

        if (
            self.model.jnt_type[joint_id]
            != mujoco.mjtJoint.mjJNT_FREE
        ):

            raise RuntimeError(
                f"{book_name} is not a free body"
            )

        qpos_id = (
            self.model.jnt_qposadr[joint_id]
        )

        dof_id = (
            self.model.jnt_dofadr[joint_id]
        )

        # World position
        self.data.qpos[
            qpos_id:qpos_id + 3
        ] = position

        # Quaternion: w, x, y, z
        quaternion = np.array([

            np.cos(yaw / 2),

            0.0,

            0.0,

            np.sin(yaw / 2)

        ])

        self.data.qpos[
            qpos_id + 3:qpos_id + 7
        ] = quaternion

        # Reset linear and angular velocity
        self.data.qvel[
            dof_id:dof_id + 6
        ] = 0.0

    # ======================================
    # 6. Apply random configuration
    # ======================================

    def randomize(self):

        configurations = self.sample_layout()

        print("\n===== RANDOM BOOK LAYOUT =====")

        print("Seed:", self.seed)

        for config in configurations:

            self.set_book_pose(

                config["name"],

                config["position"],

                config["yaw"]

            )

            print("\nBook:", config["name"])

            print(
                "Position:",
                config["position"]
            )

            print(
                "Yaw (deg):",
                config["yaw_deg"]
            )

        mujoco.mj_forward(
            self.model,
            self.data
        )

        return configurations