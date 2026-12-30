import numpy as np
import mujoco

from scipy.spatial.transform import Rotation

from book_grasp_planner import is_robot_body


CLOSED_THRESHOLD = 0.005

BOOK_COLLISION_TOL = 0.0001

SUPPORT_PENETRATION_TOL = 0.0007

MAX_RELATIVE_DISPLACEMENT_MM = 5.0

MAX_RELATIVE_ROTATION_DEG = 3.0

SWEEP_STEP = 0.002

MIN_SUPPORT_RATIO = 0.8

MAX_SUPPORT_RATIO = 1.2


class LoadedDrawerController:

    def __init__(

        self,

        robot,

        book_controller,

        drawer_controller

    ):

        self.robot = robot

        self.model = robot.model

        self.data = robot.data

        self.bc = book_controller

        self.dc = drawer_controller

        self.dt = self.model.opt.timestep

    # ==========================================
    # 1. Initialize loaded drawer configuration
    # ==========================================

    def initialize(self, book_name, level):

        self.book_name = book_name

        self.level = level

        self.book_body_id = self.model.body(

            book_name

        ).id

        self.book_geom_id = self.model.geom(

            f"{book_name}_collision"

        ).id

        self.drawer_body_id = self.model.body(

            f"{level}_drawer"

        ).id

        self.floor_geom_id = self.model.geom(

            f"{level}_drawer_bottom"

        ).id

        self.support_pair = {

            self.book_geom_id,

            self.floor_geom_id
        }

        joint_id = self.model.body_jntadr[

            self.book_body_id
        ]

        if (

            self.model.jnt_type[joint_id]

            != mujoco.mjtJoint.mjJNT_FREE

        ):

            raise RuntimeError(

                "Book must have a free joint"
            )

        if self.model.body_parentid[

            self.book_body_id

        ] != 0:

            raise RuntimeError(

                "Expected world-frame book free joint"
            )

        self.book_qpos_id = int(

            self.model.jnt_qposadr[joint_id]
        )

        self.book_dof_id = int(

            self.model.jnt_dofadr[joint_id]
        )

        self.book_weight = float(

            self.model.body_mass[self.book_body_id]

            * abs(self.model.opt.gravity[2])
        )

        self.initial_drawer_position = (

            self.dc.get_drawer_position(level)
        )

        self.reference_position, self.reference_rotation = (

            self.get_relative_pose(self.data)
        )

        self.bounds = self.get_inner_bounds()

        self.max_relative_displacement = 0.0

        self.max_relative_rotation = 0.0

        self.peak_support_penetration_mm = 0.0

        self.monitor_count = 0

        self.require_stable = False

        # ==========================================
    # 2. Relative book pose in drawer frame
    # ==========================================

    def get_relative_pose(self, state):

        drawer_position = state.xpos[

            self.drawer_body_id

        ].copy()

        drawer_rotation = state.xmat[

            self.drawer_body_id

        ].reshape(3, 3).copy()

        book_position = state.geom_xpos[

            self.book_geom_id

        ].copy()

        book_rotation = state.geom_xmat[

            self.book_geom_id

        ].reshape(3, 3).copy()

        relative_position = (

            drawer_rotation.T

            @ (

                book_position

                - drawer_position

            )
        )

        relative_rotation = (

            drawer_rotation.T

            @ book_rotation
        )

        return relative_position, relative_rotation

        # ==========================================
    # 3. Drawer-local inner boundaries
    # ==========================================

    def get_inner_bounds(self):

        prefix = f"{self.level}_drawer"

        left_id = self.model.geom(

            f"{prefix}_left_wall"

        ).id

        right_id = self.model.geom(

            f"{prefix}_right_wall"

        ).id

        back_id = self.model.geom(

            f"{prefix}_back_wall"

        ).id

        front_id = self.model.geom(

            f"{prefix}_front_panel"

        ).id

        x_min = (

            self.model.geom_pos[left_id, 0]

            + self.model.geom_size[left_id, 0]
        )

        x_max = (

            self.model.geom_pos[right_id, 0]

            - self.model.geom_size[right_id, 0]
        )

        y_min = (

            self.model.geom_pos[back_id, 1]

            + self.model.geom_size[back_id, 1]
        )

        y_max = (

            self.model.geom_pos[front_id, 1]

            - self.model.geom_size[front_id, 1]
        )

        floor_z = (

            self.model.geom_pos[

                self.floor_geom_id, 2

            ]

            + self.model.geom_size[

                self.floor_geom_id, 2

            ]
        )

        return {

            "x_min": x_min,

            "x_max": x_max,

            "y_min": y_min,

            "y_max": y_max,

            "floor_z": floor_z
        }

        # ==========================================
    # 4. Book position and orientation metrics
    # ==========================================

    def get_book_metrics(self, state):

        position, rotation = (

            self.get_relative_pose(state)
        )

        relative_displacement = float(

            np.linalg.norm(

                position

                - self.reference_position

            ) * 1000.0
        )

        relative_rotation = float(

            np.rad2deg(

                Rotation.from_matrix(

                    rotation

                    @ self.reference_rotation.T

                ).magnitude()
            )
        )

        half_size = self.model.geom_size[

            self.book_geom_id
        ]

        drawer_frame_half_size = (

            np.abs(rotation)

            @ half_size
        )

        book_min = (

            position - drawer_frame_half_size
        )

        book_max = (

            position + drawer_frame_half_size
        )

        inside = bool(

            book_min[0] >= self.bounds["x_min"]

            and book_max[0] <= self.bounds["x_max"]

            and book_min[1] >= self.bounds["y_min"]

            and book_max[1] <= self.bounds["y_max"]
        )

        bottom_clearance = float(

            (

                book_min[2]

                - self.bounds["floor_z"]

            ) * 1000.0
        )

        return {

            "inside_drawer": inside,

            "relative_displacement_mm":

                relative_displacement,

            "relative_rotation_deg":

                relative_rotation,

            "bottom_clearance_mm":

                bottom_clearance,

            "relative_position":

                position.tolist()
        }

        # ==========================================
    # 5. Book-environment collision checking
    # ==========================================

    def check_book_collision(

        self,

        state,

        include_robot=True

    ):

        for i in range(state.ncon):

            contact = state.contact[i]

            g1 = int(contact.geom1)

            g2 = int(contact.geom2)

            if g1 < 0 or g2 < 0:

                continue

            if self.book_geom_id not in {g1, g2}:

                continue

            if contact.dist >= -BOOK_COLLISION_TOL:

                continue

            other_geom = (

                g2

                if g1 == self.book_geom_id

                else g1
            )

            other_body_id = int(

                self.model.geom_bodyid[other_geom]
            )

            other_body = self.model.body(

                other_body_id

            ).name

            # During book-only geometric sweep,
            # robot movement is checked separately.

            if (

                not include_robot

                and is_robot_body(other_body)

            ):

                continue

            # Permit intended bottom support only.

            if {g1, g2} == self.support_pair:

                normal = np.asarray(

                    contact.frame

                ).reshape(3, 3)[0].copy()

                if g1 == self.book_geom_id:

                    normal = -normal

                if (

                    normal[2] > 0.8

                    and contact.dist

                    >= -SUPPORT_PENETRATION_TOL

                ):

                    continue

            return {

                "book": self.book_name,

                "other_body": other_body,

                "other_geom":

                    self.model.geom(other_geom).name,

                "distance_mm": float(

                    contact.dist * 1000.0
                )
            }

        return None

        # ==========================================
    # 6. Loaded drawer geometric sweep
    # ==========================================

    def check_closing_sweep(self):

        print("\n===== LOADED DRAWER SWEEP TEST =====")

        planner = self.dc.path_planner

        snapshot = self.data.qpos.copy()

        qvel_snapshot = self.data.qvel.copy()

        ctrl_snapshot = self.data.ctrl.copy()

        time_snapshot = float(self.data.time)

        test_data = mujoco.MjData(

            self.model
        )

        initial = self.initial_drawer_position

        num_steps = max(

            1,

            int(

                np.ceil(

                    abs(initial) / SWEEP_STEP
                )
            )
        )

        positions = np.linspace(

            initial,

            0.0,

            num_steps + 1
        )

        passed = 0

        for displacement in positions:

            test_data.qpos[:] = (

                planner.get_scene_qpos(

                    snapshot,

                    self.level,

                    displacement
                )
            )

            test_data.qvel[:] = 0.0

            mujoco.mj_forward(

                self.model,

                test_data
            )

            collision = self.check_book_collision(

                test_data,

                include_robot=False
            )

            if collision is not None:

                raise RuntimeError(

                    f"Loaded drawer sweep collision "

                    f"at {displacement * 1000:.3f} mm: "

                    f"{collision}"
                )

            metrics = self.get_book_metrics(

                test_data
            )

            if not metrics["inside_drawer"]:

                raise RuntimeError(

                    "Predicted book outside drawer"
                )

            passed += 1

        state_unchanged = bool(

            np.array_equal(

                self.data.qpos,

                snapshot
            )

            and np.array_equal(

                self.data.qvel,

                qvel_snapshot
            )

            and np.array_equal(

                self.data.ctrl,

                ctrl_snapshot
            )

            and self.data.time == time_snapshot
        )

        if not state_unchanged:

            raise RuntimeError(

                "Sweep modified live simulation state"
            )

        print(

            f"Sweep positions: "

            f"{passed}/{len(positions)}"
        )

        print("Loaded drawer sweep: PASS")

        return {

            "success": True,

            "samples": len(positions),

            "passed": passed,

            "live_state_unchanged":
                state_unchanged
        }

        # ==========================================
    # 7. Actual bottom support force
    # ==========================================

    def get_support(self):

        total_force = 0.0

        contact_count = 0

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            if {

                int(contact.geom1),

                int(contact.geom2)

            } != self.support_pair:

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

            if int(contact.geom1) == self.book_geom_id:

                normal = -normal

            if normal[2] <= 0.8:

                continue

            vertical_force = max(

                0.0,

                float(force[0] * normal[2])
            )

            if vertical_force > 1e-6:

                total_force += vertical_force

                contact_count += 1

        return {

            "support_force_N": total_force,

            "support_ratio": (

                total_force / self.book_weight
            ),

            "support_contact_count":
                contact_count
        }

    def diagnose_non_target_drawer(self, level):

        print("\n===== NON-TARGET DRAWER DIAGNOSIS =====")

        print("Non-target drawer:", level)

        print("Simulation time (s):", self.data.time)

        # 1. 抽屉位置与速度

        for name in ["top", "middle", "bottom"]:

            joint_id = self.model.joint(
                f"{name}_drawer_slide"
            ).id

            qpos_id = self.model.jnt_qposadr[joint_id]

            qvel_id = self.model.jnt_dofadr[joint_id]

            position = self.data.qpos[qpos_id]

            velocity = self.data.qvel[qvel_id]

            print(
                f"{name}: "
                f"position={position * 1000:.4f} mm, "
                f"velocity={velocity * 1000:.4f} mm/s"
            )

        # 2. TCP当前位置

        print(
            "TCP position:",
            self.robot.get_tcp_position()
        )

        # 3. 所有与非目标抽屉相关的接触

        target_body = f"{level}_drawer"

        contact_count = 0

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            geom1 = contact.geom1

            geom2 = contact.geom2

            body1 = self.model.body(
                self.model.geom_bodyid[geom1]
            ).name

            body2 = self.model.body(
                self.model.geom_bodyid[geom2]
            ).name

            if target_body not in (body1, body2):

                continue

            contact_count += 1

            force = np.zeros(6)

            mujoco.mj_contactForce(
                self.model,
                self.data,
                i,
                force
            )

            print("\nContact:", contact_count)

            print(
                "Geom:",
                self.model.geom(geom1).name,
                "<-->",
                self.model.geom(geom2).name
            )

            print(
                "Body:",
                body1,
                "<-->",
                body2
            )

            print(
                "Contact distance (mm):",
                contact.dist * 1000
            )

            print(
                "Normal contact force (N):",
                force[0]
            )

        print("\nRelated contacts:", contact_count)
        
    # ==========================================
    # 8. Loaded drawer execution monitoring
    # ==========================================

    def monitor(self):

        self.monitor_count += 1

        collision = self.check_book_collision(

            self.data,

            include_robot=True
        )

        if collision is not None:

            raise RuntimeError(

                f"Loaded drawer collision: {collision}"
            )

        metrics = self.get_book_metrics(

            self.data
        )

        displacement = metrics[

            "relative_displacement_mm"
        ]

        rotation = metrics[

            "relative_rotation_deg"
        ]

        self.max_relative_displacement = max(

            self.max_relative_displacement,

            displacement
        )

        self.max_relative_rotation = max(

            self.max_relative_rotation,

            rotation
        )

        self.peak_support_penetration_mm = max(

            self.peak_support_penetration_mm,

            max(

                0.0,

                -metrics["bottom_clearance_mm"]
            )
        )

        if not metrics["inside_drawer"]:

            raise RuntimeError(

                "Book moved outside the target drawer"
            )

        if displacement > MAX_RELATIVE_DISPLACEMENT_MM:

            raise RuntimeError(

                f"Excessive book relative displacement: "

                f"{displacement:.3f} mm"
            )

        if rotation > MAX_RELATIVE_ROTATION_DEG:

            raise RuntimeError(

                f"Excessive book relative rotation: "

                f"{rotation:.3f} deg"
            )

        if not (

            -0.7

            <= metrics["bottom_clearance_mm"]

            <= 3.0

        ):

            raise RuntimeError(

                "Abnormal book vertical movement: "

                f"{metrics['bottom_clearance_mm']:.3f} mm"
            )

        # Keep non-target drawers closed.

        for level in ["top", "middle", "bottom"]:

            if level == self.level:

                continue

            if not self.dc.is_closed(level):

                self.diagnose_non_target_drawer(level)
                
                raise RuntimeError(

                    f"Non-target drawer moved: {level}"
                )

        support = self.get_support()

        if support["support_force_N"] > max(

            5.0,

            5.0 * self.book_weight

        ):

            raise RuntimeError(

                "Excessive book support force"
            )

        # Apply final stability requirements
        # after the drawer is fully closed.

        if self.require_stable:

            linear_speed = float(

                np.linalg.norm(

                    self.data.qvel[

                        self.book_dof_id:

                        self.book_dof_id + 3

                    ]
                )
            )

            angular_speed = float(

                np.linalg.norm(

                    self.data.qvel[

                        self.book_dof_id + 3:

                        self.book_dof_id + 6

                    ]
                )
            )

            if not (

                MIN_SUPPORT_RATIO

                <= support["support_ratio"]

                <= MAX_SUPPORT_RATIO

                and -0.7

                <= metrics["bottom_clearance_mm"]

                <= 1.0

                and linear_speed <= 0.005

                and angular_speed <= 0.1

                and self.dc.is_closed(self.level)

            ):

                raise RuntimeError(

                    "Final loaded drawer state is unstable"
                )

        return metrics

    # ==========================================
    # 9. Close loaded drawer
    # ==========================================

    def close_loaded_drawer(

        self,

        book_name,

        level,

        release_result,

        vision_target=None

    ):
        if vision_target is not None:

            if vision_target.level != level:

                raise ValueError(

                    "Vision target does not match loaded drawer"

                )

            print("Loaded drawer perception mode: Vision")

            print(

                "Vision handle position:",

                vision_target.position

            )

            print(

                "Vision opening (mm):",

                vision_target.opening_mm

            )

        else:

            print(

                "Loaded drawer perception mode: Ground Truth"

            )

        if not release_result["success"]:

            raise RuntimeError(

                "Book release was not successful"
            )

        if release_result["book"] != book_name:

            raise RuntimeError(

                "Released book does not match target"
            )

        if release_result["drawer"] != level:

            raise RuntimeError(

                "Released book is in the wrong drawer"
            )

        if self.bc.get_held_book() is not None:

            raise RuntimeError(

                "Gripper must be empty before closing"
            )

        if self.bc.faulted:

            raise RuntimeError(

                "Book controller is faulted"
            )

        if not self.dc.is_open(level):

            raise RuntimeError(

                "Target drawer must be open"
            )

        self.initialize(

            book_name,

            level
        )

        print(

            "\n===== LOADED DRAWER CLOSING ====="
        )

        print("Book:", book_name)

        print("Drawer:", level)

        print(

            "Initial drawer position (mm):",

            self.initial_drawer_position * 1000.0
        )

        print(

            "Initial relative book position:",

            self.reference_position
        )

        planner = self.dc.path_planner

        # Preserve original planner configuration.

        old_book_map = getattr(

            planner,

            "loaded_book_map",

            {}
        )

        old_monitor = getattr(

            self.dc,

            "_loaded_book_monitor",

            None
        )

        if old_monitor is not None:

            raise RuntimeError(

                "Another loaded drawer monitor is active"
            )

        planner.loaded_book_map = {

            **old_book_map,

            level: self.book_qpos_id
        }

        execution_started = False

        try:

            # ==================================
            # A. Geometric closing pre-check
            # ==================================

            initial_metrics = self.monitor()

            initial_support = self.get_support()

            if not (

                MIN_SUPPORT_RATIO

                <= initial_support["support_ratio"]

                <= MAX_SUPPORT_RATIO

            ):

                raise RuntimeError(

                    "Book support invalid before closing"
                )

            sweep_result = (

                self.check_closing_sweep()
            )

            # ==================================
            # B. Enable real-time book monitor
            # ==================================

            self.dc._loaded_book_monitor = (

                self.monitor
            )

            start_time = float(self.data.time)

            # ==================================
            # C. Physical drawer closing
            # ==================================

            execution_started = True

            close_result = self.dc.close_drawer(

                level,

                vision_target=vision_target
            )

            if not close_result["success"]:

                raise RuntimeError(

                    "Physical loaded drawer closing failed"
                )

            # ==================================
            # D. Post-close settling period
            # ==================================

            self.dc._hold(1.0)

            # Require continuous final stability.

            self.require_stable = True

            self.dc._hold(0.2)

            # ==================================
            # E. Final verification
            # ==================================

            final_metrics = self.monitor()

            support = self.get_support()

            final_drawer_position = (

                self.dc.get_drawer_position(level)
            )

            other_drawers_closed = all(

                self.dc.is_closed(l)

                for l in [

                    "top",

                    "middle",

                    "bottom"

                ]

                if l != level
            )

            result = {

                "success": bool(

                    close_result["success"]

                    and self.dc.is_closed(level)

                    and final_metrics["inside_drawer"]

                    and other_drawers_closed
                ),

                "book": book_name,

                "drawer": level,

                "initial_drawer_position_mm":

                    self.initial_drawer_position

                    * 1000.0,

                "final_drawer_position_mm":

                    final_drawer_position * 1000.0,

                "book_inside_drawer":

                    final_metrics["inside_drawer"],

                "initial_relative_book_position":

                    initial_metrics["relative_position"],

                "final_relative_book_position":

                    final_metrics["relative_position"],

                "final_relative_displacement_mm":

                    final_metrics[

                        "relative_displacement_mm"

                    ],

                "maximum_relative_displacement_mm":

                    self.max_relative_displacement,

                "final_relative_rotation_deg":

                    final_metrics[

                        "relative_rotation_deg"

                    ],

                "maximum_relative_rotation_deg":

                    self.max_relative_rotation,

                "bottom_clearance_mm":

                    final_metrics["bottom_clearance_mm"],

                "peak_support_penetration_mm":

                    self.peak_support_penetration_mm,

                "other_drawers_closed":

                    other_drawers_closed,

                "monitor_update_count":

                    self.monitor_count,

                "closing_simulation_time_s":

                    float(

                        self.data.time - start_time

                    ),

                "geometric_sweep":

                    sweep_result,

                "drawer_close":

                    close_result,

                **support
            }

            print(

                "\n===== LOADED DRAWER CLOSE RESULT ====="
            )

            for key, value in result.items():

                print(f"{key}: {value}")

            return result

        except Exception:

            if execution_started:

                self.robot.set_joint_positions(

                    self.robot.get_joint_positions()
                )

                self.bc.faulted = True

            raise

        finally:

            # Restore normal empty-drawer configuration.

            planner.loaded_book_map = old_book_map

            self.dc._loaded_book_monitor = old_monitor

            self.require_stable = False