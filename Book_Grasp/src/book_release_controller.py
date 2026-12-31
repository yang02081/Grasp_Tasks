import numpy as np
import mujoco

from scipy.spatial.transform import Rotation

from drawer_path_planner import DrawerPathPlanner
from book_grasp_planner import is_robot_body


RELEASE_DURATION = 2.0

RELEASE_SETTLE_TIMEOUT = 3.0

STABLE_TIME = 0.2

RETREAT_STEP = 0.005

RETREAT_DURATION = 0.35

MIN_SUPPORT_RATIO = 0.8

MAX_SUPPORT_RATIO = 1.2

MAX_BOOK_XY_MOVEMENT_MM = 3.0

MAX_BOOK_ROTATION_CHANGE_DEG = 3.0

RELEASE_TRANSIENT_PENETRATION_TOL = 0.0008

RELEASE_STABLE_PENETRATION_TOL = 0.0007

# ==========================================
# Segmented retreat search configuration
# ==========================================

RETREAT_INITIAL_LIFTS = [

    0.030,

    0.040,

    0.050,

    0.060,

    0.020,

    0.080

]


RETREAT_Y_OFFSETS = [

    0.010,

    0.020,

    0.030,

    0.040,

    0.050

]


# Try full opening first.
# If unavailable, try smaller opening motions.

OPENING_FRACTIONS = [

    1.0,

    0.75,

    0.50,

    0.25

]


class BookReleaseController:

    def __init__(

        self,

        robot,

        book_controller,

        descent_controller

    ):

        self.robot = robot

        self.model = robot.model

        self.data = robot.data

        self.bc = book_controller

        self.dc = descent_controller

        self.dt = self.model.opt.timestep

        self.ik = DrawerPathPlanner(robot)

        self.qpos_ids = robot.qpos_ids

        self.actuator_ids = robot.actuator_ids

        self.gripper_id = self.bc.gripper_id

        self.gripper_open = float(
            self.bc.gripper_open
        )

        self.tcp_id = robot.tcp_id

        self.state_spec = (
            mujoco.mjtState.mjSTATE_INTEGRATION
        )

    # ==========================================
    # 1. Save complete simulation state
    # ==========================================

    def get_state(self, state):

        state_size = mujoco.mj_stateSize(

            self.model,

            self.state_spec
        )

        snapshot = np.zeros(state_size)

        mujoco.mj_getState(

            self.model,

            state,

            snapshot,

            self.state_spec
        )

        return snapshot

    # ==========================================
    # 2. Create independent simulation data
    # ==========================================

    def create_test_data(self, snapshot):

        test_data = mujoco.MjData(
            self.model
        )

        mujoco.mj_setState(

            self.model,

            test_data,

            snapshot,

            self.state_spec
        )

        mujoco.mj_forward(

            self.model,

            test_data
        )

        return test_data

    # ==========================================
    # 3. Check book-robot contact
    # ==========================================

    def has_robot_book_contact(self, state):

        for i in range(state.ncon):

            contact = state.contact[i]

            g1 = int(contact.geom1)

            g2 = int(contact.geom2)

            b1 = int(self.model.geom_bodyid[g1])

            b2 = int(self.model.geom_bodyid[g2])

            name1 = self.model.body(b1).name

            name2 = self.model.body(b2).name

            book1 = b1 == self.book_body_id

            book2 = b2 == self.book_body_id

            robot1 = is_robot_body(name1)

            robot2 = is_robot_body(name2)

            if not (

                (book1 and robot2)

                or (book2 and robot1)

            ):

                continue

            if contact.dist <= 0.0:

                return True

            if contact.efc_address >= 0:

                force = np.zeros(6)

                mujoco.mj_contactForce(

                    self.model,

                    state,

                    i,

                    force
                )

                if force[0] > 0.01:

                    return True

        return False

    # ==========================================
    # 4. Read bottom support force
    # ==========================================

    def get_support(self, state):

        support_force = 0.0

        contact_count = 0

        for i in range(state.ncon):

            contact = state.contact[i]

            pair = {

                int(contact.geom1),

                int(contact.geom2)
            }

            if pair != self.dc.support_pair:

                continue

            if contact.efc_address < 0:

                continue

            force = np.zeros(6)

            mujoco.mj_contactForce(

                self.model,

                state,

                i,

                force
            )

            normal = np.asarray(

                contact.frame

            ).reshape(3, 3)[0].copy()

            if int(contact.geom1) == self.book_geom_id:

                normal = -normal

            if normal[2] <= 0.8:

                continue

            vertical_force = max(

                0.0,

                float(force[0] * normal[2])
            )

            if vertical_force > 1e-6:

                support_force += vertical_force

                contact_count += 1

        return {

            "support_force_N": support_force,

            "support_ratio": (

                support_force / self.dc.book_weight
            ),

            "support_contact_count":
                contact_count
        }

    # ==========================================
    # 5. Verify book geometry
    # ==========================================

    def get_book_metrics(self, state):

        position = state.geom_xpos[
            self.book_geom_id
        ].copy()

        rotation = state.geom_xmat[
            self.book_geom_id
        ].reshape(3, 3).copy()

        half_size = self.model.geom_size[
            self.book_geom_id
        ]

        world_half_size = (

            np.abs(rotation) @ half_size
        )

        floor_z = (

            state.geom_xpos[
                self.dc.floor_geom_id, 2
            ]

            + self.model.geom_size[
                self.dc.floor_geom_id, 2
            ]
        )

        bottom_z = (

            position[2] - world_half_size[2]
        )

        inside = bool(

            position[0] - world_half_size[0]
            >= self.region["x_min"]

            and position[0] + world_half_size[0]
            <= self.region["x_max"]

            and position[1] - world_half_size[1]
            >= self.region["y_min"]

            and position[1] + world_half_size[1]
            <= self.region["y_max"]
        )

        displacement = float(

            np.linalg.norm(

                position - self.reference_position

            ) * 1000.0
        )

        xy_movement = float(

            np.linalg.norm(

                position[:2]

                - self.reference_position[:2]

            ) * 1000.0
        )

        rotation_change = float(

            np.rad2deg(

                Rotation.from_matrix(

                    rotation

                    @ self.reference_rotation.T

                ).magnitude()
            )
        )

        desired_position = np.asarray(

            self.dc.candidate["book_resting_position"]
        )

        desired_rotation = np.asarray(

            self.dc.candidate["book_rotation"]
        )

        placement_xy_error = float(

            np.linalg.norm(

                position[:2]

                - desired_position[:2]

            ) * 1000.0
        )

        placement_rotation_error = float(

            np.rad2deg(

                Rotation.from_matrix(

                    desired_rotation @ rotation.T

                ).magnitude()
            )
        )

        return {

            "inside_drawer": inside,

            "book_displacement_mm":
                displacement,

            "book_xy_movement_mm":
                xy_movement,

            "book_rotation_change_deg":
                rotation_change,

            "placement_xy_error_mm":
                placement_xy_error,

            "placement_rotation_error_deg":
                placement_rotation_error,

            "bottom_clearance_mm":

                float(
                    (bottom_z - floor_z) * 1000.0
                )
        }

    # ==========================================
    # 6. Runtime collision and stability checks
    # ==========================================

    def monitor(

        self,

        state,

        require_detached=False,

        allow_transient_support=False

    ):

        if allow_transient_support:

            penetration_tol = (
                RELEASE_TRANSIENT_PENETRATION_TOL
            )

        else:

            penetration_tol = (
                RELEASE_STABLE_PENETRATION_TOL
            )

        collision = self.dc.check_collision(

            state,

            allow_support=True,

            support_penetration_tol=penetration_tol
        )

        if collision is not None:

            support = self.get_support(state)

            metrics = self.get_book_metrics(state)

            print("\n===== RELEASE COLLISION DIAGNOSIS =====")

            print("Collision:", collision)

            print(
                "Simulation time (s):",
                state.time
            )

            print(
                "Bottom clearance (mm):",
                metrics["bottom_clearance_mm"]
            )

            print(
                "Support force (N):",
                support["support_force_N"]
            )

            print(
                "Book weight (N):",
                self.dc.book_weight
            )

            print(
                "Support ratio:",
                support["support_ratio"]
            )

            print(
                "Robot-book contact:",
                self.has_robot_book_contact(state)
            )

            print(
                "Gripper control:",
                state.ctrl[self.gripper_id]
            )

            print(
                "Book displacement (mm):",
                metrics["book_displacement_mm"]
            )

            print(
                "Book rotation change (deg):",
                metrics["book_rotation_change_deg"]
            )

            raise RuntimeError(

                f"Release/retreat collision: {collision}"
            )

        metrics = self.get_book_metrics(state)

        current_penetration_mm = max(

            0.0,

            -metrics["bottom_clearance_mm"]
        )

        self.peak_release_penetration_mm = max(

            self.peak_release_penetration_mm,

            current_penetration_mm
        )

        if not metrics["inside_drawer"]:

            raise RuntimeError(
                "Book moved outside drawer"
            )

        if (

            metrics["book_xy_movement_mm"]

            > MAX_BOOK_XY_MOVEMENT_MM

        ):

            raise RuntimeError(
                "Book moved during release"
            )

        if (

            metrics["book_rotation_change_deg"]

            > MAX_BOOK_ROTATION_CHANGE_DEG

        ):

            raise RuntimeError(
                "Book rotated during release"
            )

        max_penetration_mm = (

            penetration_tol * 1000.0
        )

        if (

            metrics["bottom_clearance_mm"]

            < -max_penetration_mm

        ):

            raise RuntimeError(

                "Excessive bottom penetration: "

                f"{metrics['bottom_clearance_mm']:.4f} mm"

            )

        # Verify drawer positions.

        for level, joint_id in (

            self.dc.drawer_joint_ids.items()

        ):

            adr = self.model.jnt_qposadr[joint_id]

            position = float(state.qpos[adr])

            if level == self.dc.level:

                if position < 0.180:

                    raise RuntimeError(
                        "Target drawer is not open"
                    )

                if abs(

                    position

                    - self.dc.initial_drawer_position

                ) > 0.005:

                    raise RuntimeError(
                        "Target drawer unexpectedly moved"
                    )

            elif abs(position) > 0.005:

                raise RuntimeError(

                    f"Non-target drawer moved: {level}"
                )

        support = self.get_support(state)

        if (

            support["support_force_N"]

            > self.dc.max_support_force

        ):

            raise RuntimeError(
                "Excessive bottom support force"
            )

        if require_detached:

            if self.has_robot_book_contact(state):

                raise RuntimeError(

                    "Robot contacted released book"
                )

        return metrics, support

    # ==========================================
    # 7. Gradual gripper opening
    # ==========================================

    def open_gripper(

        self,

        state,

        step_fn,

        target_control

    ):

        start_control = float(

            state.ctrl[self.gripper_id]
        )

        hold_q = state.qpos[
            self.qpos_ids
        ].copy()

        # Maintain the current arm configuration.

        state.ctrl[self.actuator_ids] = hold_q

        steps = max(

            1,

            int(np.ceil(

                RELEASE_DURATION / self.dt
            ))
        )

        for i in range(1, steps + 1):

            alpha = i / steps

            # Smooth interpolation.

            s = alpha * alpha * (

                3.0 - 2.0 * alpha
            )

            control = (

                (1.0 - s) * start_control

                + s * target_control
            )

            state.ctrl[self.gripper_id] = control

            step_fn()

            self.monitor(

                state,

                require_detached=False,

                allow_transient_support=True
            )

        state.ctrl[self.gripper_id] = target_control

    # ==========================================
    # 8. Wait for stable released book
    # ==========================================

    def wait_for_release(

        self,

        state,

        step_fn

    ):

        stable_time = 0.0

        joint_id = self.model.body_jntadr[
            self.book_body_id
        ]

        dof_adr = self.model.jnt_dofadr[
            joint_id
        ]

        steps = max(

            1,

            int(np.ceil(

                RELEASE_SETTLE_TIMEOUT / self.dt
            ))
        )

        for _ in range(steps):

            step_fn()

            metrics, support = self.monitor(

                state,

                require_detached=False,

                allow_transient_support=True
            )

            detached = not (

                self.has_robot_book_contact(state)
            )

            linear_speed = float(

                np.linalg.norm(

                    state.qvel[
                        dof_adr:dof_adr + 3
                    ]
                )
            )

            angular_speed = float(

                np.linalg.norm(

                    state.qvel[
                        dof_adr + 3:dof_adr + 6
                    ]
                )
            )

            stable = bool(

                detached

                and metrics["inside_drawer"]

                and (

                    -RELEASE_STABLE_PENETRATION_TOL * 1000.0

                    <= metrics["bottom_clearance_mm"]

                    <= 1.0
                )

                and MIN_SUPPORT_RATIO

                <= support["support_ratio"]

                <= MAX_SUPPORT_RATIO

                and linear_speed <= 0.005

                and angular_speed <= 0.1
            )

            if stable:

                stable_time += self.dt

                if stable_time >= STABLE_TIME:

                    return {

                        "success": True,

                        "robot_book_contact": False,

                        "book_linear_speed_m_s":
                            linear_speed,

                        "book_angular_speed_rad_s":
                            angular_speed,

                        **metrics,

                        **support
                    }

            else:

                stable_time = 0.0

        print("\n===== RELEASE STABILITY DIAGNOSIS =====")

        print(
            "Gripper control:",
            state.ctrl[self.gripper_id]
        )

        print(
            "Robot-book contact:",
            self.has_robot_book_contact(state)
        )

        print(
            "Inside drawer:",
            metrics["inside_drawer"]
        )

        print(
            "Bottom clearance (mm):",
            metrics["bottom_clearance_mm"]
        )

        print(
            "Support force (N):",
            support["support_force_N"]
        )

        print(
            "Support ratio:",
            support["support_ratio"]
        )

        print(
            "Linear speed (m/s):",
            linear_speed
        )

        print(
            "Angular speed (rad/s):",
            angular_speed
        )

        print(
            "Book movement (mm):",
            metrics["book_xy_movement_mm"]
        )

        print(
            "Book rotation change (deg):",
            metrics["book_rotation_change_deg"]
        )

        print(
            "Continuous stable time (s):",
            stable_time
        )

        raise RuntimeError(

            "Released book did not become stable"
        )

    # ==========================================
    # 9. Empty gripper configuration checking
    # ==========================================

    def check_empty_configuration(

        self,

        test_data,

        snapshot,

        q

    ):

        if (

            np.any(q < self.ik.lower)

            or np.any(q > self.ik.upper)

        ):

            return False

        test_data.qpos[:] = snapshot

        test_data.qpos[self.qpos_ids] = q

        test_data.qvel[:] = 0.0

        mujoco.mj_forward(

            self.model,

            test_data
        )

        collision = self.dc.check_collision(

            test_data,

            allow_support=True
        )

        if collision is not None:

            print(

                "Retreat collision:",

                collision
            )

            return False

        if self.has_robot_book_contact(test_data):

            print(

                "Retreat rejected: robot-book contact"
            )

            return False

        return True

    # ==========================================
    # Plan retreat through Cartesian stages
    # ==========================================

    def solve_retreat_path(

        self,

        state,

        stage_targets

    ):

        snapshot = state.qpos.copy()

        start_q = state.qpos[
            self.qpos_ids
        ].copy()

        current_position = state.site_xpos[
            self.tcp_id
        ].copy()

        rotation = state.site_xmat[
            self.tcp_id
        ].reshape(3, 3).copy()

        test_data = self.create_test_data(

            self.get_state(state)
        )

        path = [start_q.copy()]

        stage_statistics = []

        max_position_error = 0.0

        max_rotation_error = 0.0

        max_joint_change = 0.0

        # ======================================
        # Plan each Cartesian stage
        # ======================================

        for stage_name, target_position in stage_targets:

            target_position = np.asarray(

                target_position,

                dtype=float
            )

            segment_start = current_position.copy()

            distance = float(

                np.linalg.norm(

                    target_position - segment_start

                )
            )

            if distance < 1e-8:

                continue

            num_steps = max(

                1,

                int(

                    np.ceil(

                        distance / RETREAT_STEP
                    )
                )
            )

            print(

                f"Planning stage: {stage_name} | "

                f"Distance: {distance * 1000:.1f} mm | "

                f"Waypoints: {num_steps}"
            )

            # ==================================
            # Cartesian interpolation
            # ==================================

            for i, alpha in enumerate(

                np.linspace(

                    0.0,

                    1.0,

                    num_steps + 1

                )[1:]

            ):

                position = (

                    (1.0 - alpha) * segment_start

                    + alpha * target_position
                )

                success, q, pe, re = (

                    self.ik.solve_ik(

                        position,

                        rotation,

                        snapshot,

                        path[-1]
                    )
                )

                if (

                    not success

                    or pe > 1.0

                    or re > 1.0

                ):

                    raise RuntimeError(

                        f"{stage_name}: IK failed "

                        f"at waypoint {i + 1} | "

                        f"PE={pe:.3f} mm | "

                        f"RE={re:.3f} deg"
                    )

                # ==============================
                # Joint continuity
                # ==============================

                joint_change = float(

                    np.max(

                        np.abs(

                            np.rad2deg(

                                q - path[-1]

                            )
                        )
                    )
                )

                if joint_change > 5.0:

                    raise RuntimeError(

                        f"{stage_name}: "

                        f"Joint discontinuity "

                        f"{joint_change:.3f} deg"
                    )

                # ==============================
                # Interpolated collision check
                # ==============================

                num_samples = max(

                    1,

                    int(

                        np.ceil(

                            joint_change / 0.5
                        )
                    )
                )

                for beta in np.linspace(

                    0.0,

                    1.0,

                    num_samples + 1

                ):

                    q_test = (

                        (1.0 - beta) * path[-1]

                        + beta * q
                    )

                    valid = (

                        self.check_empty_configuration(

                            test_data,

                            snapshot,

                            q_test
                        )
                    )

                    if not valid:

                        raise RuntimeError(

                            f"{stage_name}: "

                            f"Collision at waypoint "

                            f"{i + 1}/{num_steps}"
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

            # Save successful stage information.

            stage_statistics.append({

                "stage": stage_name,

                "distance_mm":
                    distance * 1000.0,

                "waypoints":
                    num_steps
            })

            current_position = (

                target_position.copy()
            )

        statistics = {

            "waypoints": len(path) - 1,

            "max_position_error_mm":
                max_position_error,

            "max_rotation_error_deg":
                max_rotation_error,

            "max_joint_change_deg":
                max_joint_change,

            "stages": stage_statistics
        }

        return path, statistics
    
    # ==========================================
    # 10. Plan vertical empty retreat
    # ==========================================

        # ==========================================
    # Multi-candidate empty retreat planning
    # ==========================================

    def plan_retreat(self, state):

        print("\n===== EMPTY RETREAT PLANNING =====")

        start_position = state.site_xpos[
            self.tcp_id
        ].copy()

        # Original safe preplace height.

        safe_z = max(

            start_position[2] + 0.120,

            float(

                self.dc.candidate[

                    "tcp_preplace_position"

                ][2]
            )
        )

        direct_target = start_position.copy()

        direct_target[2] = safe_z

        print(

            "Initial TCP:",

            start_position
        )

        print(

            "Safe retreat height:",

            safe_z
        )

        # ======================================
        # Strategy 1: Direct vertical retreat
        # ======================================

        print(

            "\n===== RETREAT STRATEGY 1: DIRECT ====="
        )

        try:

            stage_targets = [

                (

                    "Vertical retreat",

                    direct_target.copy()

                )

            ]

            path, statistics = (

                self.solve_retreat_path(

                    state,

                    stage_targets
                )
            )

            self.last_retreat_strategy = {

                "method": "direct_vertical",

                "initial_lift_mm": 0.0,

                "y_offset_mm": 0.0,

                **statistics
            }

            print(

                "Direct retreat planning: PASS"
            )

            return path, direct_target

        except RuntimeError as error:

            print(

                "Direct retreat rejected:",

                error
            )

        # ======================================
        # Strategy 2: Segmented retreat
        # ======================================

        print(

            "\n===== RETREAT STRATEGY 2: SEGMENTED ====="
        )

        candidate_index = 0

        for y_offset in RETREAT_Y_OFFSETS:

            for lift in RETREAT_INITIAL_LIFTS:

                candidate_index += 1

                print(

                    f"\nRetreat candidate: "

                    f"{candidate_index}"

                )

                print(

                    "Initial lift (mm):",

                    lift * 1000.0
                )

                print(

                    "Retreat Y offset (mm):",

                    y_offset * 1000.0
                )

                # ==============================
                # Stage 1: Initial vertical lift
                # ==============================

                lift_position = (

                    start_position.copy()
                )

                lift_position[2] += lift

                if lift_position[2] >= safe_z:

                    continue

                # ==============================
                # Stage 2: Shift outward
                # ==============================

                outward_position = (

                    lift_position.copy()
                )

                outward_position[1] += y_offset

                # ==============================
                # Stage 3: Vertical retreat
                # ==============================

                retreat_position = (

                    outward_position.copy()
                )

                retreat_position[2] = safe_z

                stage_targets = [

                    (

                        "Initial lift",

                        lift_position.copy()

                    ),

                    (

                        "Outward shift",

                        outward_position.copy()

                    ),

                    (

                        "Vertical retreat",

                        retreat_position.copy()

                    )

                ]

                try:

                    path, statistics = (

                        self.solve_retreat_path(

                            state,

                            stage_targets
                        )
                    )

                    self.last_retreat_strategy = {

                        "method":
                            "segmented_retreat",

                        "candidate_index":
                            candidate_index,

                        "initial_lift_mm":
                            lift * 1000.0,

                        "y_offset_mm":
                            y_offset * 1000.0,

                        **statistics
                    }

                    print(

                        "\nSegmented retreat planning: PASS"
                    )

                    print(

                        "Selected initial lift (mm):",

                        lift * 1000.0
                    )

                    print(

                        "Selected Y offset (mm):",

                        y_offset * 1000.0
                    )

                    print(

                        "Total retreat waypoints:",

                        len(path) - 1
                    )

                    return path, retreat_position

                except RuntimeError as error:

                    print(

                        "Retreat candidate rejected:",

                        error
                    )

        raise RuntimeError(

            "No collision-free empty retreat path found"
        )

    # ==========================================
    # 11. Execute empty retreat
    # ==========================================

    def execute_retreat(

        self,

        state,

        step_fn,

        path

    ):

        for i, target_q in enumerate(path[1:]):

            start_q = state.qpos[
                self.qpos_ids
            ].copy()

            steps = max(

                1,

                int(np.ceil(

                    RETREAT_DURATION / self.dt
                ))
            )

            for j in range(1, steps + 1):

                alpha = j / steps

                q = (

                    (1.0 - alpha) * start_q

                    + alpha * target_q
                )

                state.ctrl[self.actuator_ids] = q

                step_fn()

                self.monitor(

                    state,

                    require_detached=True
                )

            # Short adaptive tracking hold.

            state.ctrl[self.actuator_ids] = target_q

            tracking_success = False

            for _ in range(

                int(np.ceil(1.0 / self.dt))
            ):

                step_fn()

                self.monitor(

                    state,

                    require_detached=True
                )

                joint_error_deg = np.max(

                    np.abs(

                        np.rad2deg(

                            target_q

                            - state.qpos[
                                self.qpos_ids
                            ]
                        )
                    )
                )

                if joint_error_deg <= 0.5:

                    tracking_success = True

                    break

            if not tracking_success:

                raise RuntimeError(

                    "Empty retreat tracking timeout"
                )

    # ==========================================
    # 12. Release and retreat sequence
    # ==========================================

    def run_sequence(

        self,

        state,

        step_fn,

        opening_fraction,

        live=False

    ):

        self.peak_release_penetration_mm = 0.0

        current_control = float(

            state.ctrl[self.gripper_id]
        )

        release_control = (

            current_control

            + opening_fraction

            * (

                self.gripper_open

                - current_control
            )
        )

        # A. Open gripper.
        print("[1] Opening gripper")

        self.open_gripper(

            state,

            step_fn,

            release_control
        )

        # B. Verify actual release.
        print("[2] Waiting for stable release")

        release_result = self.wait_for_release(

            state,

            step_fn
        )

        if live:

            # Update grasp-controller ownership
            # only after physical release succeeds.

            self.bc.held_book = None

            self.bc._reference = None

        # C. Plan retreat using the actual
        # released gripper configuration.
        print("[3] Planning empty retreat")

        path, target_position = (

            self.plan_retreat(state)
        )

        retreat_strategy = (

            self.last_retreat_strategy.copy()
        )

        print("\n===== SELECTED RETREAT STRATEGY =====")

        for key, value in retreat_strategy.items():

            print(f"{key}: {value}")

        # D. Execute empty retreat.
        print("[4] Executing empty retreat")

        self.execute_retreat(

            state,

            step_fn,

            path
        )

        # E. Fully open at retreat position
        # if partial opening was used.
        print("[5] Final placement verification")

        if opening_fraction < 1.0:

            self.open_gripper(

                state,

                step_fn,

                self.gripper_open
            )

        # F. Verify book stability again.

        final_result = self.wait_for_release(

            state,

            step_fn
        )

        actual_tcp = state.site_xpos[
            self.tcp_id
        ].copy()

        retreat_error = float(

            np.linalg.norm(

                actual_tcp - target_position

            ) * 1000.0
        )

        if retreat_error > 5.0:

            raise RuntimeError(

                "Final retreat TCP error: "

                f"{retreat_error:.3f} mm"
            )

        if (

            final_result["placement_xy_error_mm"] > 5.0

            or final_result[
                "placement_rotation_error_deg"
            ] > 3.0

        ):

            raise RuntimeError(

                "Final book placement accuracy failed"
            )

        return {

            "success": True,

            "opening_fraction": opening_fraction,

            "release_control": release_control,

            "release_success":
                release_result["success"],

            "retreat_success": True,

            "retreat_waypoints": len(path) - 1,

            "retreat_tcp_error_mm":
                retreat_error,

            "peak_release_penetration_mm":
                self.peak_release_penetration_mm,

            "retreat_strategy":
                retreat_strategy,

            **final_result
        }

    # ==========================================
    # 13. Support-aware release
    # ==========================================

    def release(self, book_name, support_result):

        if not support_result["success"]:

            raise RuntimeError(

                "Book support has not been verified"
            )

        if self.bc.get_held_book() != book_name:

            raise RuntimeError(

                "Expected book is not held"
            )

        if self.bc.faulted:

            raise RuntimeError(

                "Book controller is faulted"
            )

        self.book_name = book_name

        self.book_body_id = self.model.body(
            book_name
        ).id

        self.book_geom_id = self.model.geom(
            f"{book_name}_collision"
        ).id

        self.region = (

            self.dc.placement_planner.get_drawer_region(

                self.dc.level
            )
        )

        self.reference_position = (

            self.data.geom_xpos[
                self.book_geom_id
            ].copy()
        )

        self.reference_rotation = (

            self.data.geom_xmat[
                self.book_geom_id
            ].reshape(3, 3).copy()
        )

        support = self.dc.get_support()

        if not support["supported"]:

            raise RuntimeError(

                "Current support is no longer stable"
            )

        snapshot = self.get_state(self.data)

        selected_fraction = None

        print("\n===== RELEASE PREFLIGHT =====")

        # ======================================
        # A. Search release opening
        # ======================================

        for fraction in OPENING_FRACTIONS:

            print(

                "Testing opening fraction:",

                fraction
            )

            test_data = self.create_test_data(

                snapshot
            )

            try:

                predicted_result = self.run_sequence(

                    test_data,

                    lambda: mujoco.mj_step(

                        self.model,

                        test_data
                    ),

                    opening_fraction=fraction,

                    live=False
                )

                if predicted_result["success"]:

                    selected_fraction = fraction

                    print(

                        "Release preflight: PASS"
                    )

                    break

            except RuntimeError as error:

                print(

                    "Release candidate rejected:",

                    error
                )

        # Verify that preflight did not
        # modify the live simulation.

        state_unchanged = bool(

            np.array_equal(

                snapshot,

                self.get_state(self.data)
            )
        )

        if not state_unchanged:

            raise RuntimeError(

                "Release preflight modified live state"
            )

        if selected_fraction is None:

            raise RuntimeError(

                "No feasible release and retreat found"
            )

        # ======================================
        # B. Physical release
        # ======================================

        print("\n===== PHYSICAL BOOK RELEASE =====")

        print("Book:", book_name)

        print("Drawer:", self.dc.level)

        print(
            "Opening fraction:",
            selected_fraction
        )

        start_time = float(self.data.time)

        try:

            result = self.run_sequence(

                self.data,

                self.bc._step,

                opening_fraction=selected_fraction,

                live=True
            )

            result.update({

                "book": book_name,

                "drawer": self.dc.level,

                "preflight_state_unchanged":
                    state_unchanged,

                "held_book":
                    self.bc.get_held_book(),

                "release_simulation_time_s":

                    float(
                        self.data.time - start_time
                    )
            })

            print("\n===== BOOK RELEASE RESULT =====")

            for key, value in result.items():

                print(f"{key}: {value}")

            return result

        except Exception:

            self.robot.set_joint_positions(

                self.robot.get_joint_positions()
            )

            self.bc.faulted = True

            raise

    