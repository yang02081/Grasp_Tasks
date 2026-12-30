import numpy as np
import mujoco
from book_descent_planner import BookDescentPlanner

from payload_collision_checker import PayloadCollisionChecker

from scipy.spatial.transform import Rotation

from smooth_trajectory import (

    execute_smooth_trajectory

)


class BookTransportController:

    def __init__(

        self,

        robot,

        book_controller,

        drawer_controller,

        transport_planner

    ):

        self.robot = robot

        self.model = robot.model

        self.data = robot.data

        self.book_controller = book_controller

        self.drawer_controller = drawer_controller

        self.transport_planner = transport_planner

        self.descent_planner = BookDescentPlanner(

            robot,

            book_controller
        )

        if (

            book_controller.data is not self.data

            or

            drawer_controller.data is not self.data

            or

            transport_planner.data is not self.data

        ):

            raise ValueError(

                "All controllers must share live data"

            )

        self.dt = float(

            self.model.opt.timestep

        )

        self.max_slip_mm = 0.0

        self.max_relative_rotation_deg = 0.0

    # ======================================
    # 1. Online transport monitoring
    # ======================================

    def monitor_transport(

        self,

        checker,

        level,

        initial_drawer_position

    ):

        mujoco.mj_forward(

            self.model,

            self.data

        )

        # Check the actual physical scene.

        valid, collision = (

            checker.check_contacts(

                state=self.data

            )

        )

        if not valid:

            raise RuntimeError(

                f"Loaded execution collision: {collision}"

            )

        # Verify actual grasp and slip.

        grasp = (

            self.book_controller.verify_grasp()

        )

        if not grasp["success"]:

            raise RuntimeError(

                f"Grasp lost during transport: {grasp}"

            )

        self.max_slip_mm = max(

            self.max_slip_mm,

            grasp["relative_slip_mm"]

        )

        self.max_relative_rotation_deg = max(

            self.max_relative_rotation_deg,

            grasp["relative_rotation_deg"]

        )

        # Verify drawer has not moved.

        current_drawer_position = (

            self.drawer_controller

            .get_drawer_position(level)

        )

        drawer_movement = abs(

            current_drawer_position

            - initial_drawer_position

        )

        if drawer_movement > 0.005:

            raise RuntimeError(

                "Target drawer moved during transport"

            )

        if not self.drawer_controller.is_open(level):

            raise RuntimeError(

                "Target drawer is no longer open"

            )

        for other in ["top", "middle", "bottom"]:

            if other == level:

                continue

            if not self.drawer_controller.is_closed(other):

                raise RuntimeError(

                    f"Non-target drawer moved: {other}"

                )

    # ======================================
    # 2. Loaded joint tracking
    # ======================================

    def wait_for_tracking(

        self,

        target_q,

        monitor,

        tolerance_deg=0.5,

        timeout=2.0

    ):

        n_steps = int(

            np.ceil(timeout / self.dt)

        )

        for i in range(n_steps + 1):

            actual_q = (

                self.robot.get_joint_positions()

            )

            error = np.max(

                np.abs(

                    np.rad2deg(

                        target_q - actual_q

                    )

                )

            )

            if error <= tolerance_deg:

                monitor()

                return float(error)

            if i == n_steps:

                break

            self.robot.set_joint_positions(

                target_q

            )

            self.book_controller._step()

            if (i + 1) % 10 == 0:

                monitor()

        raise RuntimeError(

            f"Loaded joint tracking timeout: {error:.3f} deg"

        )

    # ======================================
    # 3. Loaded stabilization
    # ======================================

    def hold_loaded(

        self,

        duration,

        monitor

    ):

        n_steps = int(

            np.ceil(duration / self.dt)

        )

        for i in range(n_steps):

            self.book_controller._step()

            if (

                (i + 1) % 10 == 0

                or i + 1 == n_steps

            ):

                monitor()

    # ======================================
    # 4. Verify final placement pose
    # ======================================

    def verify_target_pose(self, candidate):

        mujoco.mj_forward(

            self.model,

            self.data

        )

        actual_tcp = (

            self.robot.get_tcp_position()

        )

        actual_tcp_rotation = (

            self.robot.get_tcp_rotation()

        )

        target_tcp = candidate[

            "tcp_preplace_position"

        ]

        target_tcp_rotation = candidate[

            "tcp_preplace_rotation"

        ]

        tcp_position_error = (

            np.linalg.norm(

                actual_tcp - target_tcp

            ) * 1000

        )

        tcp_rotation_error = np.rad2deg(

            Rotation.from_matrix(

                target_tcp_rotation.T

                @ actual_tcp_rotation

            ).magnitude()

        )

        book_name = candidate["book_name"]

        actual_book_position = (

            self.book_controller

            .get_book_position(book_name)

        )

        actual_book_rotation = (

            self.book_controller

            .get_book_rotation(book_name)

        )

        target_book_position = candidate[

            "book_preplace_position"

        ]

        target_book_rotation = candidate[

            "book_rotation"

        ]

        book_position_error = (

            np.linalg.norm(

                actual_book_position

                - target_book_position

            ) * 1000

        )

        book_rotation_error = np.rad2deg(

            Rotation.from_matrix(

                target_book_rotation.T

                @ actual_book_rotation

            ).magnitude()

        )

        success = bool(

            tcp_position_error <= 5.0

            and tcp_rotation_error <= 2.0

            and book_position_error <= 5.0

            and book_rotation_error <= 2.0

        )

        return {

            "success": success,

            "tcp_position_error_mm":

                float(tcp_position_error),

            "tcp_rotation_error_deg":

                float(tcp_rotation_error),

            "book_position_error_mm":

                float(book_position_error),

            "book_rotation_error_deg":

                float(book_rotation_error)

        }

    # ======================================
    # 5. Plan and execute loaded transport
    # ======================================

    def transport(self, book_name):

        if (

            self.book_controller.get_held_book()

            != book_name

        ):

            raise RuntimeError(

                "Target book is not held"

            )

        if self.book_controller.faulted:

            raise RuntimeError(

                "Book controller is faulted"

            )

        if not self.book_controller.verify_grasp()["success"]:

            raise RuntimeError(

                "Initial grasp verification failed"

            )

        self.max_slip_mm = 0.0

        self.max_relative_rotation_deg = 0.0

        try:

            return self._execute(book_name)

        except Exception:

            self.book_controller.faulted = True

            self.robot.set_joint_positions(

                self.robot.get_joint_positions()

            )

            # Do not open the gripper on failure.

            raise

    def _execute(self, book_name):

        # ------------------------------
        # Planning state verification
        # ------------------------------

        initial_qpos = self.data.qpos.copy()

        initial_qvel = self.data.qvel.copy()

        initial_ctrl = self.data.ctrl.copy()

        initial_time = float(self.data.time)

        plan = self.transport_planner.plan(

            book_name

        )

        planning_state_unchanged = bool(

            np.array_equal(

                self.data.qpos,

                initial_qpos

            )

            and

            np.array_equal(

                self.data.qvel,

                initial_qvel

            )

            and

            np.array_equal(

                self.data.ctrl,

                initial_ctrl

            )

            and

            float(self.data.time) == initial_time

        )

        if not planning_state_unchanged:

            raise RuntimeError(

                "Planning modified live simulation state"

            )

        path = plan["path"]

        checker = plan["checker"]

        candidate = plan["candidate"]

        level = candidate["drawer"]

        initial_drawer_position = (

            self.drawer_controller

            .get_drawer_position(level)

        )

        def monitor():

            self.monitor_transport(

                checker,

                level,

                initial_drawer_position

            )

        monitor()

        print("\n===== LOADED TRANSPORT EXECUTION =====")

        print("Book:", book_name)

        print("Target drawer:", level)

        print("Planning method:", plan["method"])

        print(

            "Selected orientation:",

            candidate["orientation"]

        )

        print(

            "Target yaw:",

            candidate["yaw_deg"]

        )

        start_time = float(self.data.time)

        # ------------------------------
        # Smooth loaded movement
        # ------------------------------

        execution_result = (

            execute_smooth_trajectory(

                robot=self.robot,

                path=path,

                step_fn=

                    self.book_controller._step,

                collision_fn=monitor,

                wait_tracking_fn=lambda q:

                    self.wait_for_tracking(

                        q,

                        monitor

                    ),

                dt=self.dt,

                max_velocity=0.25,

                soft_error_deg=0.3,

                hard_error_deg=0.8,

                tracking_timeout=2.0

            )

        )

        # ------------------------------
        # Stabilize above the drawer
        # ------------------------------

        self.hold_loaded(

            1.0,

            monitor

        )

        final_joint_error = np.max(

            np.abs(

                np.rad2deg(

                    path[-1]

                    - self.robot.get_joint_positions()

                )

            )

        )

        if final_joint_error >= 1.0:

            raise RuntimeError(

                "Final loaded joint error too large"

            )

        # ------------------------------
        # Final position verification
        # ------------------------------

        pose_result = (

            self.verify_target_pose(candidate)

        )

        print("\n===== TRANSPORT POSE RESULT =====")

        for key, value in pose_result.items():

            print(f"{key}: {value}")

        if not pose_result["success"]:

            raise RuntimeError(

                "Transport target pose verification failed"

            )

        # ------------------------------
        # Suspended holding verification
        # ------------------------------

        print("\n===== TRANSPORT HOLDING TEST =====")

        self.hold_loaded(

            3.0,

            monitor

        )

        final_pose = (

            self.verify_target_pose(candidate)

        )

        grasp = (

            self.book_controller.verify_grasp()

        )

        drawer_open = (

            self.drawer_controller.is_open(level)

        )

        success = bool(

            final_pose["success"]

            and grasp["success"]

            and drawer_open

        )

        if not success:

            raise RuntimeError(

                "Transport holding verification failed"

            )

        result = {

            "success": True,

            "book": book_name,

            "drawer": level,

            "planning_method": plan["method"],

            "orientation": candidate["orientation"],

            "yaw_deg": float(candidate["yaw_deg"]),

            "path_nodes": len(path),

            "planning_state_unchanged":

                planning_state_unchanged,

            "final_joint_error_deg":

                float(final_joint_error),

            "maximum_relative_slip_mm":

                self.max_slip_mm,

            "maximum_relative_rotation_deg":

                self.max_relative_rotation_deg,

            "transport_simulation_time_s":

                float(self.data.time) - start_time,

            "execution": execution_result,

            "final_pose": final_pose,

            "grasp": grasp,

            "drawer_open": bool(drawer_open),

            "candidate": candidate

        }

        return result