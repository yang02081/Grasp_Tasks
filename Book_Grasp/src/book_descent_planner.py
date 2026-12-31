import numpy as np

from scipy.spatial.transform import Rotation

from drawer_path_planner import DrawerPathPlanner
from book_placement_planner import BookPlacementPlanner
from payload_collision_checker import PayloadCollisionChecker


CARTESIAN_STEP = 0.005

MAX_POSITION_ERROR_MM = 1.0

MAX_ROTATION_ERROR_DEG = 1.0

MAX_JOINT_CHANGE_DEG = 5.0


class BookDescentPlanner:

    def __init__(self, robot, book_controller):

        self.robot = robot
        self.model = robot.model
        self.data = robot.data

        self.book_controller = book_controller

        self.ik = DrawerPathPlanner(robot)

        self.placement_planner = BookPlacementPlanner(
            robot,
            book_controller
        )

    # ==========================================
    # 1. Book pose -> TCP pose
    # ==========================================

    @staticmethod
    def book_to_tcp(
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
            - tcp_rotation @ relative_position
        )

        return tcp_position, tcp_rotation

    # ==========================================
    # 2. Generate vertical descent waypoints
    # ==========================================

    def generate_waypoints(
        self,
        current_book_position,
        candidate
    ):

        current_book_position = np.asarray(
            current_book_position,
            dtype=float
        )

        target_position = np.asarray(
            candidate["book_near_support_position"],
            dtype=float
        )

        target_rotation = np.asarray(
            candidate["book_rotation"],
            dtype=float
        )

        # First align XY at the current height.

        aligned_position = current_book_position.copy()

        aligned_position[:2] = target_position[:2]

        descent_distance = (
            aligned_position[2]
            - target_position[2]
        )

        if descent_distance <= 0:

            raise RuntimeError(
                "Invalid descent height"
            )

        num_steps = max(
            1,
            int(
                np.ceil(
                    descent_distance
                    / CARTESIAN_STEP
                )
            )
        )

        waypoints = [

            {
                "stage": "Align",
                "position": aligned_position.copy(),
                "rotation": target_rotation.copy()
            }

        ]

        # Then move vertically downward.

        for alpha in np.linspace(
            0.0,
            1.0,
            num_steps + 1
        )[1:]:

            position = (
                (1.0 - alpha) * aligned_position
                + alpha * target_position
            )

            waypoints.append({

                "stage": "Descend",

                "position": position.copy(),

                "rotation": target_rotation.copy()
            })

        return waypoints

    # ==========================================
    # 3. Generate loaded descent path
    # ==========================================

    def plan(self, book_name, transport_candidate):

        grasp_result = (
            self.book_controller.verify_grasp()
        )

        if not grasp_result["success"]:

            raise RuntimeError(
                "Book grasp is not stable"
            )

        print("\n===== LOADED DESCENT PLANNING =====")

        print("Book:", book_name)

        # Save the actual simulation state.

        snapshot = self.data.qpos.copy()

        velocity_snapshot = self.data.qvel.copy()

        ctrl_snapshot = self.data.ctrl.copy()

        time_snapshot = float(self.data.time)

        current_q = (
            self.robot.get_joint_positions().copy()
        )

        # Recalculate placement candidates
        # using the actual drawer state.

        candidates = (
            self.placement_planner.generate_candidates(
                book_name
            )
        )

        candidate = next(

            (

                c for c in candidates

                if c["orientation"]
                == transport_candidate["orientation"]

                and np.isclose(

                    c["yaw_deg"],

                    transport_candidate["yaw_deg"]
                )

                and np.isclose(

                    c.get("y_offset_mm", 0.0),

                    transport_candidate.get(
                        "y_offset_mm",
                        0.0
                    )
                )

            ),

            None
        )

        if candidate is None:

            raise RuntimeError(
                "Previous placement orientation "
                "is no longer available"
            )

        checker = PayloadCollisionChecker(
            self.robot,
            self.book_controller,
            book_name
        )

        if not checker.is_valid(current_q):

            raise RuntimeError(
                "Invalid initial loaded configuration: "
                f"{checker.last_collision}"
            )

        current_book_position = (
            self.data.geom_xpos[
                checker.book_geom_id
            ].copy()
        )

        relative_position = (
            checker.relative_position.copy()
        )

        relative_rotation = (
            checker.relative_rotation.copy()
        )

        waypoints = self.generate_waypoints(
            current_book_position,
            candidate
        )

        print(
            "Orientation:",
            candidate["orientation"]
        )

        print(
            "Current book position:",
            current_book_position
        )

        print(
            "Target book position:",
            candidate["book_near_support_position"]
        )

        print(
            "Number of waypoints:",
            len(waypoints)
        )

        path = [current_q.copy()]

        max_position_error = 0.0

        max_rotation_error = 0.0

        max_joint_change = 0.0

        # ======================================
        # 4. IK and payload collision checks
        # ======================================

        for i, waypoint in enumerate(waypoints):

            tcp_position, tcp_rotation = (
                self.book_to_tcp(

                    waypoint["position"],

                    waypoint["rotation"],

                    relative_position,

                    relative_rotation
                )
            )

            success, q, pe, re = self.ik.solve_ik(

                tcp_position,

                tcp_rotation,

                snapshot,

                path[-1]
            )

            if (

                not success

                or pe > MAX_POSITION_ERROR_MM

                or re > MAX_ROTATION_ERROR_DEG

            ):

                raise RuntimeError(

                    f"IK failed at waypoint {i}: "

                    f"position={pe:.3f} mm, "

                    f"rotation={re:.3f} deg"
                )

            joint_change = float(

                np.max(

                    np.abs(

                        np.rad2deg(
                            q - path[-1]
                        )
                    )
                )
            )

            if joint_change > MAX_JOINT_CHANGE_DEG:

                raise RuntimeError(

                    f"Joint discontinuity at {i}: "

                    f"{joint_change:.3f} deg"
                )

            if not checker.is_valid(q):

                raise RuntimeError(

                    f"Payload collision at waypoint {i}: "

                    f"{checker.last_collision}"
                )

            if not checker.edge_valid(path[-1], q):

                raise RuntimeError(

                    f"Interpolated collision at {i}: "

                    f"{checker.last_collision}"
                )

            path.append(q.copy())

            max_position_error = max(
                max_position_error,
                pe
            )

            max_rotation_error = max(
                max_rotation_error,
                re
            )

            max_joint_change = max(
                max_joint_change,
                joint_change
            )

            print(

                f"{waypoint['stage']:8s} "

                f"{i + 1:3d}/{len(waypoints)} "

                f"PE={pe:.4f} mm "

                f"RE={re:.4f} deg "

                f"Collision=PASS"
            )

        # ======================================
        # 5. Verify final predicted book pose
        # ======================================

        if not checker.is_valid(path[-1]):

            raise RuntimeError(
                "Invalid final configuration"
            )

        predicted_position = (
            checker.test_data.geom_xpos[
                checker.book_geom_id
            ].copy()
        )

        predicted_rotation = (
            checker.test_data.geom_xmat[
                checker.book_geom_id
            ].reshape(3, 3).copy()
        )

        target_position = np.asarray(
            candidate["book_near_support_position"]
        )

        target_rotation = np.asarray(
            candidate["book_rotation"]
        )

        final_position_error = float(

            np.linalg.norm(
                predicted_position - target_position
            ) * 1000
        )

        final_rotation_error = float(

            np.rad2deg(

                Rotation.from_matrix(

                    target_rotation
                    @ predicted_rotation.T

                ).magnitude()
            )
        )

        # ======================================
        # 6. Verify live simulation unchanged
        # ======================================

        state_unchanged = bool(

            np.array_equal(
                self.data.qpos,
                snapshot
            )

            and np.array_equal(
                self.data.qvel,
                velocity_snapshot
            )

            and np.array_equal(
                self.data.ctrl,
                ctrl_snapshot
            )

            and self.data.time == time_snapshot
        )

        result = {

            "success": bool(

                state_unchanged

                and final_position_error <= 1.0

                and final_rotation_error <= 1.0
            ),

            "book": book_name,

            "drawer": candidate["drawer"],

            "orientation": candidate["orientation"],

            "yaw_deg": candidate["yaw_deg"],

            "path": path,

            "candidate": candidate,

            "waypoints": len(waypoints),

            "max_position_error_mm": max_position_error,

            "max_rotation_error_deg": max_rotation_error,

            "max_joint_change_deg": max_joint_change,

            "final_book_position_error_mm":
                final_position_error,

            "final_book_rotation_error_deg":
                final_rotation_error,

            "live_state_unchanged": state_unchanged,

            "y_offset_mm": candidate.get(
                "y_offset_mm",
                0.0
            ),

            "y_clearance_mm": candidate[
                "y_clearance_mm"
            ]
        }

        print(

            "Placement Y offset (mm):",

            candidate.get("y_offset_mm", 0.0)
        )

        return result

    # ==========================================
    # Pre-check descent before loaded transport
    # ==========================================

    def check_from_goal(

        self,

        book_name,

        goal_q,

        candidate,

        checker=None

    ):

        if checker is None:

            checker = PayloadCollisionChecker(

                self.robot,

                self.book_controller,

                book_name
            )

        snapshot = self.data.qpos.copy()

        goal_q = np.asarray(
            goal_q,
            dtype=float
        ).copy()

        # Reconstruct the predicted preplace state.

        if not checker.is_valid(goal_q):

            return {

                "success": False,

                "passed": 0,

                "reason": "Invalid preplace pose",

                "collision": checker.last_collision
            }

        # Read predicted book position,
        # not the current live book position.

        book_position = (

            checker.test_data.geom_xpos[
                checker.book_geom_id
            ].copy()
        )

        relative_position = (
            checker.relative_position.copy()
        )

        relative_rotation = (
            checker.relative_rotation.copy()
        )

        waypoints = self.generate_waypoints(

            book_position,

            candidate
        )

        previous_q = goal_q.copy()

        path = [goal_q.copy()]

        for i, waypoint in enumerate(waypoints):

            tcp_position, tcp_rotation = (

                self.book_to_tcp(

                    waypoint["position"],

                    waypoint["rotation"],

                    relative_position,

                    relative_rotation
                )
            )

            success, q, pe, re = self.ik.solve_ik(

                tcp_position,

                tcp_rotation,

                snapshot,

                previous_q
            )

            if (

                not success

                or pe > MAX_POSITION_ERROR_MM

                or re > MAX_ROTATION_ERROR_DEG

            ):

                return {

                    "success": False,

                    "passed": i,

                    "reason": "Descent IK failed",

                    "position_error_mm": pe,

                    "rotation_error_deg": re
                }

            joint_change = float(

                np.max(

                    np.abs(

                        np.rad2deg(
                            q - previous_q
                        )
                    )
                )
            )

            if joint_change > MAX_JOINT_CHANGE_DEG:

                return {

                    "success": False,

                    "passed": i,

                    "reason": "Joint discontinuity",

                    "joint_change_deg": joint_change
                }

            if not checker.is_valid(q):

                return {

                    "success": False,

                    "passed": i,

                    "reason": "Descent collision",

                    "collision": checker.last_collision
                }

            if not checker.edge_valid(previous_q, q):

                return {

                    "success": False,

                    "passed": i,

                    "reason": "Interpolated descent collision",

                    "collision": checker.last_collision
                }

            path.append(q.copy())

            previous_q = q.copy()

        return {

            "success": True,

            "passed": len(waypoints),

            "waypoints": len(waypoints),

            "path": path
        }