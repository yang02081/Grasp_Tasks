import numpy as np
import mujoco

from scipy.spatial.transform import Rotation

from book_grasp_planner import is_robot_body


PAD_BODY_NAMES = {

    "gripper_left_pad",

    "gripper_right_pad",

    "gripper_left_silicone_pad",

    "gripper_right_silicone_pad"

}


COLLISION_TOL = 0.0001

EDGE_RESOLUTION = np.deg2rad(0.5)


class PayloadCollisionChecker:

    def __init__(

        self,

        robot,

        book_controller,

        book_name

    ):

        self.robot = robot

        self.model = robot.model

        self.live_data = robot.data

        self.book_controller = book_controller

        self.book_name = book_name

        if (

            book_controller.model is not self.model

            or

            book_controller.data is not self.live_data

        ):

            raise ValueError(

                "Controllers must share model/data"

            )

        if (

            book_controller.get_held_book()

            != book_name

        ):

            raise RuntimeError(

                f"Book is not held: {book_name}"

            )

        if not (

            book_controller.verify_grasp()["success"]

        ):

            raise RuntimeError(

                "Book grasp verification failed"

            )

        # Independent planning data

        self.test_data = mujoco.MjData(

            self.model

        )

        mujoco.mj_forward(

            self.model,

            self.live_data

        )

        # Preserve actual scene configuration,
        # including the closed fingers and open drawer.

        self.reference_qpos = (

            self.live_data.qpos.copy()

        )

        self.robot_qpos_ids = (

            robot.qpos_ids.copy()

        )

        self.tcp_id = robot.tcp_id

        self.book_body_id = self.model.body(

            book_name

        ).id

        self.book_geom_id = self.model.geom(

            f"{book_name}_collision"

        ).id

        # Identify free joint of the book.

        if self.model.body_jntnum[

            self.book_body_id

        ] != 1:

            raise RuntimeError(

                "Expected one book free joint"

            )

        self.book_joint_id = int(

            self.model.body_jntadr[

                self.book_body_id

            ]

        )

        if (

            self.model.jnt_type[self.book_joint_id]

            != mujoco.mjtJoint.mjJNT_FREE

        ):

            raise RuntimeError(

                "Book must use a free joint"

            )

        if (

            self.model.body_parentid[self.book_body_id]

            != 0

        ):

            raise RuntimeError(

                "Expected book body attached to world"

            )

        self.book_qpos_id = int(

            self.model.jnt_qposadr[

                self.book_joint_id

            ]

        )

        # Measured book geometry pose relative to TCP

        (

            self.relative_position,

            self.relative_rotation

        ) = book_controller.get_relative_book_pose(

            book_name

        )

        # Calculate book geometry pose
        # relative to the book body.

        body_pos = (

            self.live_data.xpos[

                self.book_body_id

            ].copy()

        )

        body_rot = (

            self.live_data.xmat[

                self.book_body_id

            ].reshape(3, 3).copy()

        )

        geom_pos = (

            self.live_data.geom_xpos[

                self.book_geom_id

            ].copy()

        )

        geom_rot = (

            self.live_data.geom_xmat[

                self.book_geom_id

            ].reshape(3, 3).copy()

        )

        self.body_to_geom_position = (

            body_rot.T

            @ (geom_pos - body_pos)

        )

        self.body_to_geom_rotation = (

            body_rot.T @ geom_rot

        )

        self.lower = np.where(

            self.model.jnt_limited[robot.joint_ids],

            self.model.jnt_range[robot.joint_ids, 0],

            -2 * np.pi

        )

        self.upper = np.where(

            self.model.jnt_limited[robot.joint_ids],

            self.model.jnt_range[robot.joint_ids, 1],

            2 * np.pi

        )

        self.last_collision = None

        print("\n===== PAYLOAD CONFIGURATION =====")

        print("Book:", self.book_name)

        print("Free joint qpos address:", self.book_qpos_id)

        print(

            "Relative position (mm):",

            self.relative_position * 1000

        )

        print("Relative rotation:")

        print(self.relative_rotation)

        # ======================================
    # 1. Set hypothetical book geometry pose
    # ======================================

    def _set_book_pose(

        self,

        geom_position,

        geom_rotation

    ):

        # Convert book geometry pose
        # into book body pose.

        body_rotation = (

            geom_rotation

            @ self.body_to_geom_rotation.T

        )

        body_position = (

            geom_position

            - body_rotation

            @ self.body_to_geom_position

        )

        # SciPy quaternion: x, y, z, w
        # MuJoCo quaternion: w, x, y, z

        xyzw = Rotation.from_matrix(

            body_rotation

        ).as_quat()

        wxyz = np.array([

            xyzw[3],

            xyzw[0],

            xyzw[1],

            xyzw[2]

        ])

        addr = self.book_qpos_id

        # Modify only independent test_data.

        self.test_data.qpos[

            addr:addr + 3

        ] = body_position

        self.test_data.qpos[

            addr + 3:addr + 7

        ] = wxyz

    # ======================================
    # 2. Update hypothetical configuration
    # ======================================

    def update_configuration(self, q):

        q = np.asarray(q, dtype=float)

        self.test_data.qpos[:] = (

            self.reference_qpos

        )

        self.test_data.qvel[:] = 0

        # Update the six UR5 joints only.

        self.test_data.qpos[

            self.robot_qpos_ids

        ] = q

        # Compute robot forward kinematics.

        mujoco.mj_kinematics(

            self.model,

            self.test_data

        )

        tcp_position = (

            self.test_data.site_xpos[

                self.tcp_id

            ].copy()

        )

        tcp_rotation = (

            self.test_data.site_xmat[

                self.tcp_id

            ].reshape(3, 3).copy()

        )

        # Predict carried book geometry pose.

        book_position = (

            tcp_position

            + tcp_rotation

            @ self.relative_position

        )

        book_rotation = (

            tcp_rotation

            @ self.relative_rotation

        )

        # Place the book in the hypothetical
        # configuration, not the live scene.

        self._set_book_pose(

            book_position,

            book_rotation

        )

        # Update collision information.

        mujoco.mj_forward(

            self.model,

            self.test_data

        )

        return book_position, book_rotation

        # ======================================
    # 3. Collision diagnosis
    # ======================================

    def check_contacts(self, state=None):

        if state is None:

            state = self.test_data

        self.last_collision = None

        for i in range(state.ncon):

            contact = state.contact[i]

            if contact.dist >= -COLLISION_TOL:

                continue

            g1 = int(contact.geom1)

            g2 = int(contact.geom2)

            if g1 < 0 or g2 < 0:

                continue

            b1 = int(

                self.model.geom_bodyid[g1]

            )

            b2 = int(

                self.model.geom_bodyid[g2]

            )

            body1 = self.model.body(b1).name or ""

            body2 = self.model.body(b2).name or ""

            robot1 = is_robot_body(body1)

            robot2 = is_robot_body(body2)

            payload1 = (

                b1 == self.book_body_id

            )

            payload2 = (

                b2 == self.book_body_id

            )

            # Ignore unrelated environment contacts.

            if not (

                robot1

                or robot2

                or payload1

                or payload2

            ):

                continue

            # Allow target book to contact finger pads.

            if (

                payload1

                and body2 in PAD_BODY_NAMES

            ):

                continue

            if (

                payload2

                and body1 in PAD_BODY_NAMES

            ):

                continue

            # Classify unexpected collision.

            if payload1 or payload2:

                other_is_robot = (

                    robot2 if payload1 else robot1

                )

                if other_is_robot:

                    category = "payload_robot"

                else:

                    category = "payload_environment"

            else:

                category = "robot_collision"

            collision = {

                "category": category,

                "body1": body1,

                "body2": body2,

                "geom1": self.model.geom(g1).name,

                "geom2": self.model.geom(g2).name,

                "distance_mm":

                    float(contact.dist * 1000)

            }

            self.last_collision = collision

            return False, collision

        return True, None

        # ======================================
    # 4. Configuration validity
    # ======================================

    def is_valid(self, q):

        q = np.asarray(q, dtype=float)

        if (

            q.shape != (6,)

            or not np.all(np.isfinite(q))

            or np.any(q < self.lower - 1e-8)

            or np.any(q > self.upper + 1e-8)

        ):

            self.last_collision = {

                "category": "joint_limit",

                "reason": "Invalid joint configuration"

            }

            return False

        self.update_configuration(q)

        valid, collision = self.check_contacts()

        self.last_collision = collision

        return valid

    # ======================================
    # 5. Interpolated edge collision checking
    # ======================================

    def edge_valid(

        self,

        q1,

        q2,

        resolution=EDGE_RESOLUTION

    ):

        q1 = np.asarray(q1, dtype=float)

        q2 = np.asarray(q2, dtype=float)

        resolution = min(

            float(resolution),

            EDGE_RESOLUTION

        )

        if resolution <= 0:

            raise ValueError(

                "Resolution must be positive"

            )

        distance = np.max(

            np.abs(q2 - q1)

        )

        n = max(

            1,

            int(

                np.ceil(

                    distance / resolution

                )

            )

        )

        for alpha in np.linspace(

            0, 1, n + 1

        ):

            q = q1 + alpha * (q2 - q1)

            if not self.is_valid(q):

                return False

        return True