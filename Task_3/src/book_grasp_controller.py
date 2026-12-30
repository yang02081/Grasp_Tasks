"""Physical book picking, using the same live MjData as the drawer controller.

Refactored from the successful tests/test_book_pick.py. No scene creation,
qpos writes, friction changes or resets are performed by this controller.
"""
import time
import numpy as np
import mujoco

from robot_controller import RobotController
from book_grasp_planner import BookGraspPlanner, BOOK_NAMES, COLLISION_TOL, is_robot_body

from smooth_trajectory import execute_smooth_trajectory

MIN_CONTACT_FORCE = 0.1
MIN_LIFT_HEIGHT = 0.100
MAX_SLIP = 0.005
MAX_RELATIVE_ROTATION = 5.0
HOLD_DURATION = 3.0
MAX_NON_TARGET_MOVEMENT = 0.005
LEFT_PAD_BODIES = {"gripper_left_pad", "gripper_left_silicone_pad"}
RIGHT_PAD_BODIES = {"gripper_right_pad", "gripper_right_silicone_pad"}
PAD_BODIES = LEFT_PAD_BODIES | RIGHT_PAD_BODIES

class BookStateError(RuntimeError):
    """Rejected operation before sending new commands."""

class BookExecutionError(RuntimeError):
    """Physical execution failed; controller requires explicit recovery."""

def rotation_error_deg(R1, R2):
    relative = R1.T @ R2
    value = np.clip((np.trace(relative) - 1) / 2, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(value)))


class BookGraspController:
    """Sequential controller. Caller must not step the shared scene in parallel.

    A failed execution latches faulted=True; it does not release a book,
    teleport the robot, or reset the scene. Recovery is not implemented here.
    """
    def __init__(self, model, data, viewer=None, *, robot=None,
                 waypoint_duration=0.15):
        if not np.isfinite(waypoint_duration) or waypoint_duration <= 0:
            raise ValueError("waypoint_duration must be positive")
        self.model, self.data, self.viewer = model, data, viewer
        self.robot = robot if robot is not None else RobotController(model, data)
        if self.robot.model is not model or self.robot.data is not data:
            raise ValueError("RobotController must share the supplied model/data")
        self.book_planner = BookGraspPlanner(self.robot)
        self.ik = self.book_planner.ik
        self.dt = float(model.opt.timestep)
        self.waypoint_duration = float(waypoint_duration)
        self.gripper_id = self.robot.gripper_id
        self.gripper_open, self.gripper_close = map(
            float, model.actuator_ctrlrange[self.gripper_id])
        self.book_geom_ids = {
            name: model.geom(f"{name}_collision").id for name in BOOK_NAMES
        }
        self.held_book = None
        self._active_book = None
        self._busy = False
        self.faulted = False
        self._reference = None
        self.step_count = 0
        self.max_slip = 0.0
        self.max_relative_rotation = 0.0

    def _resolve_book(self, book_name=None):
        name = book_name or self._active_book or self.held_book
        if name not in self.book_geom_ids:
            raise BookStateError(f"Unknown or unspecified book: {name}")
        return name

    @property
    def target_geom_id(self):
        name = self._active_book or self.held_book
        return self.book_geom_ids.get(name)

    def get_held_book(self):
        """Tracked payload, not a substitute for verify_grasp()."""
        return self.held_book

    def get_book_position(self, book_name=None):
        name = self._resolve_book(book_name)
        return self.data.geom_xpos[self.book_geom_ids[name]].copy()

    def get_book_rotation(self, book_name=None):
        name = self._resolve_book(book_name)
        return self.data.geom_xmat[self.book_geom_ids[name]].reshape(3, 3).copy()

    def _require_idle(self):
        if self._busy or self.faulted:
            raise BookStateError("Controller is busy or faulted; recovery required")

    def _fail(self):
        self.faulted = True
        self.robot.set_joint_positions(self.robot.get_joint_positions())

    def get_book_contact(self, book_name=None):
        target_geom_id = self.book_geom_ids[self._resolve_book(book_name)]
        mujoco.mj_forward(self.model, self.data)
        left_force = 0.0
        right_force = 0.0
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            g1 = int(contact.geom1)
            g2 = int(contact.geom2)
            if g1 == target_geom_id:
                finger_geom = g2
            elif g2 == target_geom_id:
                finger_geom = g1
            else:
                continue
            if finger_geom < 0:
                continue
            body_id = int(self.model.geom_bodyid[finger_geom])
            body_name = self.model.body(body_id).name
            if body_name not in PAD_BODIES:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, force)
            normal_force = max(0.0, float(force[0]))
            if body_name in LEFT_PAD_BODIES:
                left_force += normal_force
            elif body_name in RIGHT_PAD_BODIES:
                right_force += normal_force
        left_contact = left_force > MIN_CONTACT_FORCE
        right_contact = right_force > MIN_CONTACT_FORCE
        return (left_contact, right_contact, left_force, right_force)

    def _verify_collision(self, allow_book_contact=False):
        mujoco.mj_forward(self.model, self.data)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if contact.dist >= -COLLISION_TOL:
                continue
            g1 = int(contact.geom1)
            g2 = int(contact.geom2)
            if g1 < 0 or g2 < 0:
                continue
            body1 = self.model.body(int(self.model.geom_bodyid[g1])).name
            body2 = self.model.body(int(self.model.geom_bodyid[g2])).name
            robot1 = is_robot_body(body1)
            robot2 = is_robot_body(body2)
            if not (robot1 or robot2):
                continue
            if allow_book_contact:
                if g1 == self.target_geom_id and body2 in PAD_BODIES:
                    continue
                if g2 == self.target_geom_id and body1 in PAD_BODIES:
                    continue
            collision = {'body1': body1, 'body2': body2, 'geom1': self.model.geom(g1).name, 'geom2': self.model.geom(g2).name, 'distance_mm': float(contact.dist * 1000)}
            print('\n===== EXECUTION COLLISION =====')
            print(collision)
            raise RuntimeError(f'Unexpected collision: {collision}')

    def _step(self):
        if self.viewer is not None:
            if not self.viewer.is_running():
                raise RuntimeError('Viewer closed')
        self.robot.step()
        self.step_count += 1
        if self.viewer is not None:
            if self.step_count % 10 == 0:
                self.viewer.sync()
                time.sleep(self.dt * 10)

    def _hold(self, duration, allow_book_contact=False, monitor=None):
        n_steps = int(np.ceil(duration / self.dt))
        for i in range(n_steps):
            self._step()
            if (i + 1) % 10 == 0 or i + 1 == n_steps:
                self._verify_collision(allow_book_contact)
                if monitor is not None:
                    monitor()

    def _move_joint(self, target_q, duration=0.15, transfer=False, allow_book_contact=False, monitor=None):
        if transfer:
            start_q = self.robot.get_joint_positions()
        else:
            start_q = self.data.ctrl[self.robot.actuator_ids].copy()
        target_q = np.asarray(target_q)
        n_steps = max(1, int(np.ceil(duration / self.dt)))
        for i in range(n_steps):
            alpha = (i + 1) / n_steps
            if transfer:
                alpha = 10 * alpha ** 3 - 15 * alpha ** 4 + 6 * alpha ** 5
            command = start_q + alpha * (target_q - start_q)
            self.robot.set_joint_positions(command)
            self._step()
            if (i + 1) % 10 == 0 or i + 1 == n_steps:
                self._verify_collision(allow_book_contact)
                if monitor is not None:
                    monitor()

    def _move_gripper(self, target, duration=0.8, allow_book_contact=False):
        start = float(self.data.ctrl[self.gripper_id])
        n_steps = max(1, int(np.ceil(duration / self.dt)))
        for i in range(n_steps):
            alpha = (i + 1) / n_steps
            command = start + alpha * (target - start)
            self.robot.set_gripper(command)
            self._step()
            if (i + 1) % 10 == 0 or i + 1 == n_steps:
                self._verify_collision(allow_book_contact)

    def _wait_for_joint_tracking(self, target_q, tolerance_deg=0.5, timeout=2.0):
        n_steps = int(np.ceil(timeout / self.dt))
        for i in range(n_steps + 1):
            actual_q = self.robot.get_joint_positions()
            error = np.max(np.abs(np.rad2deg(target_q - actual_q)))
            if error <= tolerance_deg:
                self._verify_collision(False)
                return float(error)
            if i == n_steps:
                break
            self.robot.set_joint_positions(target_q)
            self._step()
            if (i + 1) % 10 == 0:
                self._verify_collision(False)
        raise RuntimeError(f'Joint tracking timeout: {error:.3f} deg')

    def _execute_global_transfer(self, target_q):

        print("\n===== SMOOTH GLOBAL TRANSFER =====")

        start_time = float(self.data.time)

        current_q = self.robot.get_joint_positions()

        path = self.ik.plan_transfer(

            self.data.qpos.copy(),

            "top",

            current_q,

            target_q

        )

        if path is None:

            raise RuntimeError(

                "Global transfer planning failed"

            )

        print("Global path nodes:", len(path))

        result = execute_smooth_trajectory(

            robot=self.robot,

            path=path,

            step_fn=self._step,

            collision_fn=lambda:

                self._verify_collision(False),

            wait_tracking_fn=

                self._wait_for_joint_tracking,

            dt=self.dt,

            max_velocity=0.25,

            soft_error_deg=0.3,

            hard_error_deg=0.8,

            tracking_timeout=2.0

        )

        self._hold(1.0)

        final_error = np.max(

            np.abs(

                np.rad2deg(

                    target_q

                    - self.robot.get_joint_positions()

                )

            )

        )

        result["final_joint_error_deg"] = float(

            final_error

        )

        result["simulation_time_s"] = (

            float(self.data.time)

            - start_time

        )

        print("\n===== SMOOTH TRANSFER RESULT =====")

        for key, value in result.items():

            print(f"{key}: {value}")

        if final_error >= 1.0:

            raise RuntimeError(

                "Global transfer tracking failed"

            )

        print("Global transfer success: True")

        return result

    def get_relative_book_pose(self, book_name=None):
        mujoco.mj_forward(self.model, self.data)
        tcp_position = self.robot.get_tcp_position()
        tcp_rotation = self.robot.get_tcp_rotation()
        book_position = self.get_book_position(book_name)
        book_rotation = self.get_book_rotation(book_name)
        relative_position = tcp_rotation.T @ (book_position - tcp_position)
        relative_rotation = tcp_rotation.T @ book_rotation
        return (relative_position, relative_rotation)

    def _monitor_book_grasp(self, reference_position, reference_rotation):
        position, rotation = self.get_relative_book_pose()
        slip = np.linalg.norm(position - reference_position)
        angle = rotation_error_deg(reference_rotation, rotation)
        self.max_slip = max(self.max_slip, float(slip))
        self.max_relative_rotation = max(self.max_relative_rotation, angle)
        if slip > MAX_SLIP:
            raise RuntimeError(f'Book slip detected: {slip * 1000:.3f} mm')
        if angle > MAX_RELATIVE_ROTATION:
            raise RuntimeError(f'Book rotation detected: {angle:.3f} deg')

    def _verify_tcp_pose(self, target_position, target_rotation):
        mujoco.mj_forward(self.model, self.data)
        position_error = np.linalg.norm(self.robot.get_tcp_position() - target_position) * 1000
        angle_error = rotation_error_deg(target_rotation, self.robot.get_tcp_rotation())
        print('TCP position error (mm):', position_error)
        print('TCP rotation error (deg):', angle_error)
        if position_error > 5.0:
            raise RuntimeError('TCP position error too large')
        if angle_error > 2.0:
            raise RuntimeError('TCP rotation error too large')
        return (float(position_error), float(angle_error))

    def _monitor_held(self):
        if self._reference is None:
            raise BookStateError("No grasp reference")
        self._monitor_book_grasp(*self._reference)

    def verify_grasp(self):
        """Check actual bilateral contact and relative pose; no simulation steps."""
        if self.held_book is None or self._reference is None:
            return {"success": False, "book": self.held_book}
        left, right, lf, rf = self.get_book_contact(self.held_book)
        p, R = self.get_relative_book_pose(self.held_book)
        slip = float(np.linalg.norm(p - self._reference[0]))
        angle = rotation_error_deg(self._reference[1], R)
        return {
            "book": self.held_book,
            "success": bool(left and right and slip <= MAX_SLIP
                            and angle <= MAX_RELATIVE_ROTATION),
            "left_contact": bool(left), "right_contact": bool(right),
            "left_force_N": lf, "right_force_N": rf,
            "relative_slip_mm": slip * 1000,
            "relative_rotation_deg": angle,
        }

    def pick(self, book_name, *, hold_duration=HOLD_DURATION, vision_target=None):
        """Plan, physically grasp, lift 120 mm, verify, and retain the book.

        Requires an already-open empty gripper. The default 3 s holding test
        preserves the original measured benchmark.
        """
        self._require_idle()
        name = self._resolve_book(book_name)
        if vision_target is not None:
            if vision_target.book_name != name:
                raise ValueError(
                    "Vision target does not match requested book"
                )
        if self.held_book is not None:
            raise BookStateError(f"Already holding {self.held_book}")
        if not np.isfinite(hold_duration) or hold_duration < 0:
            raise ValueError("hold_duration must be finite and nonnegative")
        if abs(self.data.ctrl[self.gripper_id] - self.gripper_open) > 1e-6:
            raise BookStateError("Pick requires an open gripper command")
        for candidate in BOOK_NAMES:
            left, right, _, _ = self.get_book_contact(candidate)
            if left or right:
                raise BookStateError(f"Existing contact with {candidate}")
        self._busy = True
        self._active_book = name
        self._reference = None
        try:
            return self._pick_impl(name, float(hold_duration), vision_target=vision_target)
        except Exception:
            self._fail()
            raise
        finally:
            self._active_book = None
            self._busy = False

    def _pick_impl(self, name, hold_duration, vision_target=None):
        start_time = float(self.data.time)
        wall_start = time.perf_counter()
        self.max_slip = self.max_relative_rotation = 0.0
        mujoco.mj_forward(self.model, self.data)
        initial_positions = {
            n: self.get_book_position(n).copy() for n in BOOK_NAMES
        }
        initial_height = float(initial_positions[name][2])
        print("\n===== BOOK PICK TEST =====")
        print("Target book:", name)
        print("Initial book position:", initial_positions[name])
        if vision_target is None:
            print("Perception mode: Ground Truth")
        else:
            print("Perception mode: Vision")
            print(
                "Vision grasp position:",
                vision_target.position
            )
            print(
                "Vision grasp yaw (deg):",
                vision_target.yaw_deg
            )
            print(
                "Vision estimated dimensions (mm):",
                vision_target.size * 1000
            )
            # Ground truth is used only for evaluation
            position_error = np.linalg.norm(

                vision_target.position

                - initial_positions[name]
            )
            print(
                "Vision position estimation error (mm):",
                position_error * 1000
            )
        print("\n[1] Grasp planning")
        result = self.book_planner.test_book(name, vision_target=vision_target)
        print("\n===== POST-PLANNING STATE CHECK =====")

        for book in BOOK_NAMES:

            current = self.get_book_position(
                book
            ).copy()

            movement = np.linalg.norm(

                current
                - initial_positions[book]

            )

            print(

                f"{book}: "

                f"{movement * 1000:.6f} mm"

            )
        if not result["success"]:
            raise BookExecutionError(f"Grasp planning failed: {result}")
        joint_path = result["joint_path"]
        z_offset = result["z_offset_mm"] / 1000
        flip = result["flip"]
        pose = self.book_planner.get_grasp_pose(name, z_offset, flip, vision_target=vision_target)
        print("Grasp Z offset (mm):", z_offset * 1000)
        print("Flip:", flip)
        print("Local trajectory waypoints:", len(joint_path))

        print("\n[2] Move to pre-grasp")

        pre_transfer_position = (
            self.get_book_position(name).copy()
        )

        print(

            "Book position before transfer:",

            pre_transfer_position

        )

        transfer_start_time = float(
            self.data.time
        )

        transfer = self._execute_global_transfer(
            joint_path[0]
        )

        post_transfer_position = (
            self.get_book_position(name).copy()
        )

        print("\n===== GLOBAL TRANSFER STATE CHECK =====")

        print(
            "Book position before transfer:",
            pre_transfer_position
        )

        print(
            "Book position after transfer:",
            post_transfer_position
        )

        print(

            "Movement during transfer (mm):",

            np.linalg.norm(

                post_transfer_position
                - pre_transfer_position

            ) * 1000

        )

        print(

            "Transfer simulation duration (s):",

            self.data.time - transfer_start_time

        )
        pre_pe, pre_re = self._verify_tcp_pose(pose["pregrasp"], pose["rotation"])
        # ==========================================
        # Target displacement diagnosis
        # ==========================================

        print("\n===== TARGET MOVEMENT DIAGNOSIS =====")

        print("Target book:", name)

        print("Perception mode:",
            "Vision" if vision_target is not None
            else "Ground Truth")

        initial_position = initial_positions[name]

        current_position = self.get_book_position(
            name
        ).copy()

        displacement_xyz = (
            current_position - initial_position
        )

        displacement = np.linalg.norm(
            displacement_xyz
        )

        print("Initial position:", initial_position)

        print("Current position:", current_position)

        print(
            "Displacement XYZ (mm):",
            displacement_xyz * 1000
        )

        print(
            "Total displacement (mm):",
            displacement * 1000
        )

        print("Displacement threshold (mm): 2.0")

        if vision_target is not None:

            print(
                "Vision estimated position:",
                vision_target.position
            )

            print(
                "Vision-to-current error (mm):",

                np.linalg.norm(
                    current_position
                    - vision_target.position
                ) * 1000
            )


        # Check movement of all books

        print("\n===== ALL BOOK MOVEMENT =====")

        for book in BOOK_NAMES:

            before = initial_positions[book]

            after = self.get_book_position(
                book
            ).copy()

            movement = np.linalg.norm(
                after - before
            )

            print(
                f"{book}: {movement * 1000:.4f} mm"
            )


        # Keep original protection

        if displacement > 0.002:

            raise BookExecutionError(

                f"Target book moved before approach: "
                f"{displacement * 1000:.3f} mm"

            )

        print("\n[3] Approach book")
        for q in joint_path:
            self._move_joint(q, duration=self.waypoint_duration, allow_book_contact=False)
        self._hold(0.5)
        approach_pe, approach_re = self._verify_tcp_pose(pose["grasp"], pose["rotation"])

        print("\n[4] Close gripper")
        self._move_gripper(self.gripper_close, duration=0.8, allow_book_contact=True)
        self._hold(0.7, allow_book_contact=True)
        left, right, lf, rf = self.get_book_contact(name)
        print("Left contact:", left)
        print("Right contact:", right)
        print("Left force (N):", lf)
        print("Right force (N):", rf)
        if not (left and right):
            raise BookExecutionError("Book grasp failed")
        self.held_book = name
        self._reference = self.get_relative_book_pose(name)
        print("Grasp success: True")
        initial_forces = [float(lf), float(rf)]

        print("\n[5] Lift book")
        for q in joint_path[::-1]:
            self._move_joint(q, duration=self.waypoint_duration,
                             allow_book_contact=True, monitor=self._monitor_held)
        self._hold(0.8, allow_book_contact=True, monitor=self._monitor_held)
        lift_pe, lift_re = self._verify_tcp_pose(pose["lift"], pose["rotation"])
        gain = float(self.get_book_position(name)[2]) - initial_height
        print("Book height gain (mm):", gain * 1000)
        if gain < MIN_LIFT_HEIGHT:
            raise BookExecutionError("Book lift height insufficient")

        print("\n[6] Suspended holding test")
        hold_metrics = self._hold_book_impl(hold_duration)
        final_gain = float(self.get_book_position(name)[2]) - initial_height
        max_other_movement = 0.0
        for other in BOOK_NAMES:
            if other == name:
                continue
            displacement = float(np.linalg.norm(self.get_book_position(other)
                                                - initial_positions[other]))
            max_other_movement = max(max_other_movement, displacement)
            print(f"{other} displacement (mm):", displacement * 1000)
        stable = max_other_movement <= MAX_NON_TARGET_MOVEMENT
        if final_gain < MIN_LIFT_HEIGHT or not stable:
            raise BookExecutionError("Book picking verification failed")
        return {
            "book": name, "success": True,
            "planning_success": True, "global_transfer_success": True,
            "grasp_success": True, "holding_success": True,
            "other_books_stable": bool(stable), "grasp_z_offset_mm": float(z_offset * 1000),
            "flip": bool(flip), "local_waypoints": len(joint_path), "transfer": transfer,
            "pregrasp_position_error_mm": pre_pe, "pregrasp_rotation_error_deg": pre_re,
            "approach_position_error_mm": approach_pe,
            "approach_rotation_error_deg": approach_re,
            "lift_position_error_mm": lift_pe, "lift_rotation_error_deg": lift_re,
            "final_book_height_gain_mm": float(final_gain * 1000),
            "maximum_relative_slip_mm": self.max_slip * 1000,
            "maximum_relative_rotation_deg": self.max_relative_rotation,
            "initial_grasp_forces_N": initial_forces,
            "max_other_book_displacement_mm": max_other_movement * 1000,
            "simulation_time_s": float(self.data.time) - start_time,
            "wall_clock_time_s": time.perf_counter() - wall_start,
            **hold_metrics,
        }

    def _hold_book_impl(self, duration):
        # Matches the original suspended holding test; reference is not reset.
        start_height = float(self.get_book_position()[2])
        self._hold(duration, allow_book_contact=True, monitor=self._monitor_held)
        state = self.verify_grasp()
        height_drop = max(0.0, start_height - float(self.get_book_position()[2]))
        if not state["success"] or height_drop > MAX_SLIP:
            raise BookExecutionError("Suspended holding verification failed")
        return {
            "holding_duration_s": float(duration),
            "height_drop_during_hold_mm": height_drop * 1000,
            "left_contact": state["left_contact"], "right_contact": state["right_contact"],
            "left_force_N": state["left_force_N"], "right_force_N": state["right_force_N"],
        }

    def hold_book(self, duration=HOLD_DURATION):
        self._require_idle()
        if self.held_book is None:
            raise BookStateError("No held book")
        if not np.isfinite(duration) or duration < 0:
            raise ValueError("duration must be finite and nonnegative")
        self._busy = True
        try:
            return self._hold_book_impl(float(duration))
        except Exception:
            self._fail()
            raise
        finally:
            self._busy = False

    def release_book(self):
        """Reserved until placement/support verification is implemented.

        An arbitrary free-space release is deliberately rejected in this stage.
        """
        self._require_idle()
        raise BookStateError("Release requires the next-stage placement/support verifier")
