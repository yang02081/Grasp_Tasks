import numpy as np
import mujoco

from scipy.spatial.transform import Rotation

from drawer_path_planner import DrawerPathPlanner
from book_grasp_planner import is_robot_body
from book_placement_planner import BookPlacementPlanner
from payload_collision_checker import PayloadCollisionChecker


DESCENT_DURATION = 0.35

TCP_TRACKING_TOL_MM = 5.0

TCP_TRACKING_TIMEOUT = 1.0

TCP_STABLE_TIME = 0.06

FINE_STEP = 0.0005

MAX_FINE_DISTANCE = 0.008

SUPPORT_RATIO = 0.5

SUPPORT_HOLD_TIME = 0.2

COLLISION_TOL = 0.0001

SUPPORT_PENETRATION_TOL = 0.0007

# ==========================================
# Continuous descent configuration
# ==========================================

CONTINUOUS_DESCENT_DURATION = 0.35

SOFT_TCP_ERROR_MM = 4.0

HARD_TCP_ERROR_MM = 5.0

TRACKING_PAUSE_TIMEOUT = 1.0

MIN_SPEED_SCALE = 0.25

RAMP_WAYPOINTS = 2.0


PAD_BODIES = {

    "gripper_left_pad",

    "gripper_right_pad",

    "gripper_left_silicone_pad",

    "gripper_right_silicone_pad"

}


class BookDescentController:

    def __init__(self, robot, book_controller):

        self.robot = robot

        self.model = robot.model

        self.data = robot.data

        self.book_controller = book_controller

        self.dt = self.model.opt.timestep

        self.ik = DrawerPathPlanner(robot)

        self.placement_planner = BookPlacementPlanner(

            robot,

            book_controller
        )

    # ==========================================
    # 1. Initialize placement configuration
    # ==========================================

    def initialize(self, book_name, candidate):

        self.book_name = book_name

        self.candidate = candidate

        self.level = candidate["drawer"]

        self.book_body_id = self.model.body(
            book_name
        ).id

        self.book_geom_id = self.model.geom(
            f"{book_name}_collision"
        ).id

        self.floor_geom_id = self.model.geom(
            f"{self.level}_drawer_bottom"
        ).id

        self.support_pair = {

            self.book_geom_id,

            self.floor_geom_id
        }

        self.book_mass = float(

            self.model.body_mass[self.book_body_id]
        )

        self.book_weight = (

            self.book_mass

            * abs(self.model.opt.gravity[2])
        )

        self.min_support_force = (

            SUPPORT_RATIO * self.book_weight
        )

        self.max_support_force = max(

            5.0,

            5.0 * self.book_weight
        )

        self.drawer_joint_ids = {

            level: self.model.joint(
                f"{level}_drawer_slide"
            ).id

            for level in ["top", "middle", "bottom"]
        }

        self.initial_drawer_position = (
            self.get_drawer_position(self.level)
        )

        self.peak_support_force = 0.0

        self.max_tcp_error_mm = 0.0

        self.max_pre_settle_error_mm = 0.0

        self.start_time = float(self.data.time)

    # ==========================================
    # 2. Read drawer position
    # ==========================================

    def get_drawer_position(self, level):

        joint_id = self.drawer_joint_ids[level]

        qpos_id = self.model.jnt_qposadr[joint_id]

        return float(self.data.qpos[qpos_id])

    # ==========================================
    # 3. Read actual bottom support force
    # ==========================================

    def get_support(self):

        total_force = 0.0

        count = 0

        max_penetration = 0.0

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            pair = {

                int(contact.geom1),

                int(contact.geom2)
            }

            if pair != self.support_pair:

                continue

            if contact.efc_address < 0:

                continue

            force = np.zeros(6)

            mujoco.mj_contactForce(

                self.model,

                self.data,

                i,

                force
            )

            normal = np.asarray(
                contact.frame
            ).reshape(3, 3)[0].copy()

            # Orient normal from the bottom
            # toward the book.

            if int(contact.geom1) == self.book_geom_id:

                normal = -normal

            # Count upward supporting contacts only.

            if normal[2] <= 0.8:

                continue

            vertical_force = max(

                0.0,

                float(force[0] * normal[2])
            )

            if vertical_force <= 1e-6:

                continue

            total_force += vertical_force

            count += 1

            max_penetration = max(

                max_penetration,

                -float(contact.dist)
            )

        return {

            "contact": count > 0,

            "contact_count": count,

            "support_force_N": total_force,

            "support_ratio": (
                total_force / self.book_weight
            ),

            "penetration_mm": (
                max_penetration * 1000.0
            ),

            "supported": bool(

                count > 0

                and total_force >= self.min_support_force

                and total_force <= self.max_support_force
            )
        }

        # ==========================================
    # 4. Collision detection with support
    # ==========================================

    def check_collision(

        self,

        state,

        allow_support=False,

        support_penetration_tol=SUPPORT_PENETRATION_TOL
    ):

        for i in range(state.ncon):

            contact = state.contact[i]

            if contact.dist >= -COLLISION_TOL:

                continue

            g1 = int(contact.geom1)

            g2 = int(contact.geom2)

            b1 = int(self.model.geom_bodyid[g1])

            b2 = int(self.model.geom_bodyid[g2])

            name1 = self.model.body(b1).name

            name2 = self.model.body(b2).name

            robot1 = is_robot_body(name1)

            robot2 = is_robot_body(name2)

            book1 = b1 == self.book_body_id

            book2 = b2 == self.book_body_id

            # Ignore unrelated environment contacts.

            if not (

                robot1 or robot2

                or book1 or book2

            ):

                continue

            # Allow intended book-pad contacts.

            if book1 and name2 in PAD_BODIES:

                continue

            if book2 and name1 in PAD_BODIES:

                continue

            # Allow only the designated bottom support.

            if (

                allow_support

                and {g1, g2} == self.support_pair

            ):

                normal = np.asarray(
                    contact.frame
                ).reshape(3, 3)[0].copy()

                if g1 == self.book_geom_id:

                    normal = -normal

                if (

                    contact.dist
                    >= -support_penetration_tol

                    and normal[2] > 0.8

                ):

                    continue

            return {

                "body1": name1,

                "body2": name2,

                "geom1": self.model.geom(g1).name,

                "geom2": self.model.geom(g2).name,

                "distance_mm": float(
                    contact.dist * 1000
                )
            }

        return None

        # ==========================================
    # 5. Actual book pose and bottom clearance
    # ==========================================

    def get_book_state(self):

        position = self.data.geom_xpos[
            self.book_geom_id
        ].copy()

        rotation = self.data.geom_xmat[
            self.book_geom_id
        ].reshape(3, 3).copy()

        half_size = self.model.geom_size[
            self.book_geom_id
        ].copy()

        # World-frame bounding box half extents.

        world_half_size = (

            np.abs(rotation) @ half_size
        )

        bottom_z = (

            position[2] - world_half_size[2]
        )

        floor_z = (

            self.data.geom_xpos[self.floor_geom_id, 2]

            + self.model.geom_size[
                self.floor_geom_id, 2
            ]
        )

        return {

            "position": position,

            "rotation": rotation,

            "half_extents": world_half_size,

            "bottom_z": bottom_z,

            "floor_z": floor_z,

            "clearance_mm": float(

                (bottom_z - floor_z) * 1000.0
            )
        }

        # ==========================================
    # 6. Runtime monitoring
    # ==========================================

    def monitor(self, allow_support=True):

        collision = self.check_collision(

            self.data,

            allow_support=allow_support
        )

        if collision is not None:

            raise RuntimeError(

                f"Execution collision: {collision}"
            )

        grasp = self.book_controller.verify_grasp()

        if not grasp["success"]:

            raise RuntimeError(

                f"Book grasp became unstable: {grasp}"
            )

        drawer_position = self.get_drawer_position(
            self.level
        )

        if drawer_position < 0.180:

            raise RuntimeError(
                "Target drawer is no longer open"
            )

        drawer_change = abs(

            drawer_position

            - self.initial_drawer_position
        )

        if drawer_change > 0.005:

            raise RuntimeError(
                "Target drawer unexpectedly moved"
            )

        for level in ["top", "middle", "bottom"]:

            if level == self.level:

                continue

            if abs(
                self.get_drawer_position(level)
            ) > 0.005:

                raise RuntimeError(

                    f"Non-target drawer moved: {level}"
                )

        support = self.get_support()

        self.peak_support_force = max(

            self.peak_support_force,

            support["support_force_N"]
        )

        if (

            support["support_force_N"]

            > self.max_support_force

        ):

            raise RuntimeError(

                "Excessive bottom support force: "

                f"{support['support_force_N']:.3f} N"
            )

        return support

    # ==========================================
    # Continuous loaded descent execution
    # ==========================================

    def execute_continuous_descent(

        self,

        path

    ):

        print("\n===== CONTINUOUS BOOK DESCENT =====")

        path = np.asarray(path, dtype=float)

        num_segments = len(path) - 1

        if num_segments <= 0:

            raise RuntimeError(
                "Invalid descent path"
            )

        # Independent kinematic state.

        test_data = mujoco.MjData(
            self.model
        )

        test_data.qpos[:] = self.data.qpos

        qpos_ids = self.robot.qpos_ids

        tcp_id = self.robot.tcp_id

        progress = 0.0

        tcp_error = 0.0

        max_tracking_error = 0.0

        paused_time = 0.0

        slowdown_steps = 0

        pause_steps = 0

        control_steps = 0

        last_reported_waypoint = 0

        start_time = float(self.data.time)

        nominal_time = (

            num_segments

            * CONTINUOUS_DESCENT_DURATION
        )

        max_execution_time = (

            6.0 * nominal_time + 3.0
        )

        while progress < num_segments:

            # ==================================
            # A. Adaptive speed adjustment
            # ==================================

            if tcp_error > HARD_TCP_ERROR_MM:

                speed_scale = 0.0

                paused_time += self.dt

                pause_steps += 1

                if (

                    paused_time

                    > TRACKING_PAUSE_TIMEOUT

                ):

                    raise RuntimeError(

                        "Continuous descent tracking timeout: "

                        f"{tcp_error:.3f} mm"
                    )

            else:

                paused_time = 0.0

                if tcp_error > SOFT_TCP_ERROR_MM:

                    ratio = (

                        tcp_error

                        - SOFT_TCP_ERROR_MM

                    ) / (

                        HARD_TCP_ERROR_MM

                        - SOFT_TCP_ERROR_MM
                    )

                    speed_scale = max(

                        MIN_SPEED_SCALE,

                        1.0 - ratio
                    )

                    slowdown_steps += 1

                else:

                    speed_scale = 1.0

            # ==================================
            # B. Start/end speed ramp
            # ==================================

            ramp_up = np.clip(

                progress / RAMP_WAYPOINTS,

                0.2,

                1.0
            )

            ramp_down = np.clip(

                (num_segments - progress)

                / RAMP_WAYPOINTS,

                0.2,

                1.0
            )

            ramp_scale = min(

                ramp_up,

                ramp_down
            )

            # ==================================
            # C. Advance continuous path
            # ==================================

            progress += (

                self.dt

                / CONTINUOUS_DESCENT_DURATION

                * speed_scale

                * ramp_scale
            )

            progress = min(

                progress,

                float(num_segments)
            )

            segment_index = min(

                int(np.floor(progress)),

                num_segments - 1
            )

            alpha = (

                progress - segment_index
            )

            # Linear interpolation between
            # collision-checked joint waypoints.

            target_q = (

                (1.0 - alpha)

                * path[segment_index]

                + alpha

                * path[segment_index + 1]
            )

            # ==================================
            # D. Compute commanded TCP position
            # ==================================

            test_data.qpos[qpos_ids] = target_q

            mujoco.mj_kinematics(

                self.model,

                test_data
            )

            target_tcp = (

                test_data.site_xpos[tcp_id].copy()
            )

            # ==================================
            # E. Execute control command
            # ==================================

            self.robot.set_joint_positions(

                target_q
            )

            self.book_controller._step()

            control_steps += 1

            # Preserve runtime collision,
            # grasp and support monitoring.

            support = self.monitor(

                allow_support=True
            )

            # ==================================
            # F. Stop upon bottom support
            # ==================================

            if (

                support["support_force_N"]

                >= 0.05 * self.book_weight

            ):

                self.robot.set_joint_positions(

                    self.robot.get_joint_positions()
                )

                print(

                    "Bottom support detected "

                    "during continuous descent"
                )

                return {

                    "success": True,

                    "contact_detected": True,

                    "executed_waypoints":

                        int(np.floor(progress)),

                    "max_tracking_error_mm":

                        max_tracking_error,

                    "slowdown_steps":

                        slowdown_steps,

                    "pause_steps":

                        pause_steps,

                    "control_steps":

                        control_steps
                }

            # ==================================
            # G. Update actual tracking error
            # ==================================

            actual_tcp = (

                self.robot.get_tcp_position()
            )

            tcp_error = float(

                np.linalg.norm(

                    actual_tcp - target_tcp

                ) * 1000.0
            )

            max_tracking_error = max(

                max_tracking_error,

                tcp_error
            )

            # ==================================
            # H. Progress logging
            # ==================================

            completed = int(

                np.floor(progress)
            )

            if completed > last_reported_waypoint:

                last_reported_waypoint = completed

                book_state = (

                    self.get_book_state()
                )

                print(

                    f"Descent {completed}/{num_segments} | "

                    f"TCP error: {tcp_error:.3f} mm | "

                    f"Speed: {speed_scale:.2f} | "

                    f"Clearance: "

                    f"{book_state['clearance_mm']:.3f} mm"
                )

            if (

                self.data.time - start_time

                > max_execution_time

            ):

                raise RuntimeError(

                    "Continuous descent execution timeout"
                )

        return {

            "success": True,

            "contact_detected": False,

            "executed_waypoints":

                num_segments,

            "max_tracking_error_mm":

                max_tracking_error,

            "slowdown_steps":

                slowdown_steps,

            "pause_steps":

                pause_steps,

            "control_steps":

                control_steps
        }
    
    # ==========================================
    # 7. Execute one descent segment
    # ==========================================

    def move_joint(

        self,

        target_q,

        duration=DESCENT_DURATION

    ):

        start_q = (
            self.robot.get_joint_positions().copy()
        )

        target_q = np.asarray(
            target_q,
            dtype=float
        )

        steps = max(

            1,

            int(np.ceil(duration / self.dt))
        )

        for i in range(1, steps + 1):

            alpha = i / steps

            q = (

                (1.0 - alpha) * start_q

                + alpha * target_q
            )

            self.robot.set_joint_positions(q)

            self.book_controller._step()

            support = self.monitor(
                allow_support=True
            )

            # Stop downward motion as soon
            # as measurable support appears.

            if (

                support["support_force_N"]

                >= 0.05 * self.book_weight

            ):

                self.robot.set_joint_positions(

                    self.robot.get_joint_positions()
                )

                return True

        return False

    # ==========================================
    # Wait for descent tracking convergence
    # ==========================================

    def wait_for_tracking(

        self,

        target_q,

        target_tcp,

        timeout=TCP_TRACKING_TIMEOUT

    ):

        target_q = np.asarray(
            target_q,
            dtype=float
        )

        target_tcp = np.asarray(
            target_tcp,
            dtype=float
        )

        # Keep the original target command.
        # Do not replace it with the actual position.

        self.robot.set_joint_positions(
            target_q
        )

        stable_time = 0.0

        max_error = 0.0

        steps = max(

            1,

            int(np.ceil(timeout / self.dt))
        )

        for _ in range(steps):

            self.book_controller._step()

            support = self.monitor(
                allow_support=True
            )

            # Actual TCP position.

            actual_tcp = (
                self.robot.get_tcp_position()
            )

            error_vector = (

                target_tcp - actual_tcp
            )

            tcp_error = float(

                np.linalg.norm(
                    error_vector
                ) * 1000.0
            )

            max_error = max(

                max_error,

                tcp_error
            )

            # If bottom contact occurs during waiting,
            # stop motion and enter support verification.

            if (

                support["support_force_N"]

                >= 0.05 * self.book_weight

            ):

                self.robot.set_joint_positions(

                    self.robot.get_joint_positions()
                )

                return {

                    "success": True,

                    "contact_detected": True,

                    "position_error_mm": tcp_error,

                    "max_error_mm": max_error
                }

            # Tracking success requires a stable period.

            if tcp_error <= TCP_TRACKING_TOL_MM:

                stable_time += self.dt

                if stable_time >= TCP_STABLE_TIME:

                    return {

                        "success": True,

                        "contact_detected": False,

                        "position_error_mm": tcp_error,

                        "max_error_mm": max_error
                    }

            else:

                stable_time = 0.0

        # ======================================
        # Tracking timeout diagnosis
        # ======================================

        actual_q = (
            self.robot.get_joint_positions()
        )

        joint_error_deg = np.rad2deg(

            target_q - actual_q
        )

        print("\n===== DESCENT TRACKING TIMEOUT =====")

        print("Target TCP:", target_tcp)

        print("Actual TCP:", actual_tcp)

        print(

            "XYZ error (mm):",

            error_vector * 1000.0
        )

        print(

            "TCP error (mm):",

            tcp_error
        )

        print(

            "Target joint angles (deg):",

            np.rad2deg(target_q)
        )

        print(

            "Actual joint angles (deg):",

            np.rad2deg(actual_q)
        )

        print(

            "Joint errors (deg):",

            joint_error_deg
        )

        print(

            "Maximum joint error (deg):",

            np.max(
                np.abs(joint_error_deg)
            )
        )

        return {

            "success": False,

            "contact_detected": False,

            "position_error_mm": tcp_error,

            "max_error_mm": max_error
        }
    
    # ==========================================
    # 8. Hold and verify stable support
    # ==========================================

    def hold_and_verify_support(

        self,

        timeout=0.5

    ):

        current_q = (
            self.robot.get_joint_positions().copy()
        )

        self.robot.set_joint_positions(current_q)

        stable_time = 0.0

        steps = max(

            1,

            int(np.ceil(timeout / self.dt))
        )

        for _ in range(steps):

            self.book_controller._step()

            support = self.monitor(
                allow_support=True
            )

            if support["supported"]:

                stable_time += self.dt

                if stable_time >= SUPPORT_HOLD_TIME:

                    return True

            else:

                stable_time = 0.0

        return False

        # ==========================================
    # 9. Fine descent path validation
    # ==========================================

    def check_fine_segment(

        self,

        checker,

        q_start,

        q_end

    ):

        if (

            np.any(q_end < checker.lower)

            or np.any(q_end > checker.upper)

        ):

            return False

        max_change = np.max(

            np.abs(
                np.rad2deg(q_end - q_start)
            )
        )

        num_steps = max(

            1,

            int(np.ceil(max_change / 0.5))
        )

        for alpha in np.linspace(

            0.0,

            1.0,

            num_steps + 1

        ):

            q = (

                (1.0 - alpha) * q_start

                + alpha * q_end
            )

            # Update only the independent
            # planning configuration.

            checker.update_configuration(q)

            collision = self.check_collision(

                checker.test_data,

                allow_support=True
            )

            if collision is not None:

                print(

                    "Fine descent collision:",

                    collision
                )

                return False

        return True

        # ==========================================
    # 10. Fine descent
    # ==========================================

    def fine_descent(self):

        print("\n===== FINE DESCENT =====")

        checker = PayloadCollisionChecker(

            self.robot,

            self.book_controller,

            self.book_name
        )

        tcp_target = (
            self.robot.get_tcp_position().copy()
        )

        tcp_rotation = (
            self.robot.get_tcp_rotation().copy()
        )

        max_steps = int(

            np.ceil(

                MAX_FINE_DISTANCE / FINE_STEP
            )
        )

        for i in range(max_steps):

            # Preserve XY and orientation.
            # Lower the TCP along world Z.

            tcp_target[2] -= FINE_STEP

            current_q = (

                self.robot.get_joint_positions().copy()
            )

            snapshot = self.data.qpos.copy()

            success, q, pe, re = self.ik.solve_ik(

                tcp_target,

                tcp_rotation,

                snapshot,

                current_q
            )

            if (

                not success

                or pe > 1.0

                or re > 1.0

            ):

                raise RuntimeError(

                    f"Fine descent IK failed: "

                    f"PE={pe:.3f}, RE={re:.3f}"
                )

            if not self.check_fine_segment(

                checker,

                current_q,

                q

            ):

                raise RuntimeError(
                    "Fine descent path is invalid"
                )

            self.move_joint(

                q,

                duration=0.30
            )

            supported = (
                self.hold_and_verify_support()
            )

            book_state = self.get_book_state()

            support = self.get_support()

            print(

                f"Step {i + 1}/{max_steps} | "

                f"Clearance: "

                f"{book_state['clearance_mm']:.3f} mm | "

                f"Support: "

                f"{support['support_force_N']:.3f} N"
            )

            if supported:

                return True

        return False

        # ==========================================
    # 11. Verify supported book pose
    # ==========================================

    def verify_supported_pose(self):

        state = self.get_book_state()

        support = self.get_support()

        region = (
            self.placement_planner.get_drawer_region(
                self.level
            )
        )

        position = state["position"]

        half_size = state["half_extents"]

        x_min = position[0] - half_size[0]

        x_max = position[0] + half_size[0]

        y_min = position[1] - half_size[1]

        y_max = position[1] + half_size[1]

        inside_drawer = bool(

            x_min >= region["x_min"]

            and x_max <= region["x_max"]

            and y_min >= region["y_min"]

            and y_max <= region["y_max"]
        )

        desired_position = np.asarray(

            self.candidate["book_resting_position"]
        )

        desired_rotation = np.asarray(

            self.candidate["book_rotation"]
        )

        xy_error = float(

            np.linalg.norm(

                position[:2]

                - desired_position[:2]

            ) * 1000.0
        )

        rotation_error = float(

            np.rad2deg(

                Rotation.from_matrix(

                    desired_rotation

                    @ state["rotation"].T

                ).magnitude()
            )
        )

        success = bool(

            support["supported"]

            and inside_drawer

            and xy_error <= 5.0

            and rotation_error <= 3.0

            and abs(state["clearance_mm"]) <= 1.0
        )

        return {

            "success": success,

            "inside_drawer": inside_drawer,

            "book_xy_error_mm": xy_error,

            "book_rotation_error_deg": rotation_error,

            "bottom_clearance_mm":
                state["clearance_mm"],

            "support_force_N":
                support["support_force_N"],

            "support_ratio":
                support["support_ratio"],

            "support_contact_count":
                support["contact_count"],

            "support_penetration_mm":
                support["penetration_mm"]
        }
    
        # ==========================================
    # 12. Main descent execution
    # ==========================================

    def descend(self, book_name, descent_result):

        if not descent_result["success"]:

            raise RuntimeError(
                "Descent planning was not successful"
            )

        if self.book_controller.get_held_book() != book_name:

            raise RuntimeError(
                "Expected book is not held"
            )

        self.initialize(

            book_name,

            descent_result["candidate"]
        )

        print("\n===== PHYSICAL BOOK DESCENT =====")

        print("Book:", book_name)

        print("Target drawer:", self.level)

        print(
            "Book weight (N):",
            self.book_weight
        )

        print(
            "Minimum support force (N):",
            self.min_support_force
        )

        print(
            "Maximum support force (N):",
            self.max_support_force
        )

        path = descent_result["path"]

        supported = False

        executed_waypoints = 0

        try:

            checker = PayloadCollisionChecker(

                self.robot,

                self.book_controller,

                book_name
            )

            # ==================================
            # A. Execute continuous descent
            # ==================================

            continuous_result = (

                self.execute_continuous_descent(

                    path
                )
            )

            executed_waypoints = (

                continuous_result["executed_waypoints"]
            )

            if continuous_result["contact_detected"]:

                supported = (

                    self.hold_and_verify_support()
                )

            else:

                # ==================================
                # Settle only at final waypoint
                # ==================================

                final_q = np.asarray(

                    path[-1],

                    dtype=float
                )

                checker.update_configuration(

                    final_q
                )

                target_tcp = (

                    checker.test_data.site_xpos[

                        self.robot.tcp_id

                    ].copy()
                )

                initial_tcp_error = float(

                    np.linalg.norm(

                        self.robot.get_tcp_position()

                        - target_tcp

                    ) * 1000.0
                )

                tracking_result = self.wait_for_tracking(

                    final_q,

                    target_tcp
                )

                self.max_pre_settle_error_mm = max(

                    self.max_pre_settle_error_mm,

                    initial_tcp_error
                )

                if tracking_result["contact_detected"]:

                    supported = (

                        self.hold_and_verify_support()
                    )

                else:

                    self.max_tcp_error_mm = max(

                        self.max_tcp_error_mm,

                        tracking_result["position_error_mm"]
                    )

                    if not tracking_result["success"]:

                        raise RuntimeError(

                            "Final continuous descent "

                            "tracking failed"
                        )

            # ==================================
            # B. Near-support verification
            # ==================================

            print("\n===== NEAR SUPPORT =====")

            book_state = self.get_book_state()

            print(

                "Bottom clearance (mm):",

                book_state["clearance_mm"]
            )

            if not supported:

                supported = (

                    self.hold_and_verify_support()
                )

            # ==================================
            # C. Fine descent
            # ==================================

            if not supported:

                supported = self.fine_descent()

            if not supported:

                raise RuntimeError(
                    "Stable bottom support not detected"
                )

            # ==================================
            # D. Final supported pose validation
            # ==================================

            verification = (
                self.verify_supported_pose()
            )

            if not verification["success"]:

                raise RuntimeError(

                    f"Support verification failed: "

                    f"{verification}"
                )

            result = {

                "success": True,

                "book": book_name,

                "drawer": self.level,

                "orientation":
                    self.candidate["orientation"],

                "yaw_deg":
                    self.candidate["yaw_deg"],

                "y_offset_mm":
                    self.candidate.get(
                        "y_offset_mm",
                        0.0
                    ),

                "executed_waypoints":
                    executed_waypoints,

                "max_tcp_error_mm":
                    self.max_tcp_error_mm,

                "peak_support_force_N":
                    self.peak_support_force,

                "book_weight_N":
                    self.book_weight,

                "simulation_time_s":
                    float(
                        self.data.time - self.start_time
                    ),

                "gripper_released": False,

                "held_book":
                    self.book_controller.get_held_book(),

                "max_pre_settle_error_mm":
                    self.max_pre_settle_error_mm,

                "execution_mode":

                    "continuous_adaptive",

                "continuous_tracking_error_mm":

                    continuous_result[
                        "max_tracking_error_mm"
                    ],

                "slowdown_steps":

                    continuous_result[
                        "slowdown_steps"
                    ],

                "pause_steps":

                    continuous_result[
                        "pause_steps"
                    ],

                "control_steps":

                    continuous_result[
                        "control_steps"
                    ]
            }

            result.update(verification)

            print("\n===== BOOK SUPPORT RESULT =====")

            for key, value in result.items():

                print(f"{key}: {value}")

            return result

        except Exception:

            # Stop arm movement without
            # automatically releasing the book.

            self.robot.set_joint_positions(

                self.robot.get_joint_positions()
            )

            self.book_controller.faulted = True

            raise