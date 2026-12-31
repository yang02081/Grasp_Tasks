"""Execute drawer tasks using physical contacts, never drawer actuators or qpos resets."""
import time

import mujoco
import numpy as np

from robot_controller import RobotController
from drawer_path_planner import (
    DrawerPathPlanner, LEVELS, MAX_JOINT_CHANGE, DrawerPlan
)
from smooth_trajectory import execute_smooth_trajectory

CLOSED_THRESHOLD = 0.005
OPEN_TOLERANCE = 0.010
LEFT_PAD_BODIES = {"gripper_left_pad", "gripper_left_silicone_pad"}
RIGHT_PAD_BODIES = {"gripper_right_pad", "gripper_right_silicone_pad"}
PAD_GEOM_NAMES = (
    "gripper_right_pad1", "gripper_right_pad2",
    "gripper_left_pad1", "gripper_left_pad2",
)


class DrawerStateError(RuntimeError):
    """An operation is rejected before execution (e.g. interlock violation)."""


class DrawerExecutionError(RuntimeError):
    """Motion or verification failure; the current arm target is held."""


class DrawerController:
    """Call only with an empty gripper. Each call shares the same live MjData.

    Methods return a metrics dictionary on success and raise on failure.
    A failure does NOT automatically release the handle, reset the drawer,
    or attempt recovery. Live simulation stops advancing on exceptions.
    """

    def __init__(self, model, data, viewer=None, *, robot=None,
                 grasp_config=None, waypoint_duration=0.15,
                 pad_friction=None, slip_threshold=0.005, seed=42):
        if not np.isfinite(waypoint_duration) or waypoint_duration <= 0:
            raise ValueError("waypoint_duration must be positive")
        if slip_threshold is not None and (
            not np.isfinite(slip_threshold) or slip_threshold <= 0
        ):
            raise ValueError("slip_threshold must be positive or None")
        self.model, self.data, self.viewer = model, data, viewer
        self.robot = robot if robot is not None else RobotController(model, data)
        if self.robot.model is not model or self.robot.data is not data:
            raise ValueError("RobotController must use the same model/data")
        self.path_planner = DrawerPathPlanner(self.robot, grasp_config, seed)
        self.waypoint_duration = float(waypoint_duration)
        self.slip_threshold = slip_threshold
        self.dt = float(model.opt.timestep)
        self.step_count = 0
        self._active_level = None
        self.gripper_id = self.robot.gripper_id
        self.gripper_open, self.gripper_close = map(
            float, model.actuator_ctrlrange[self.gripper_id])
        self.handle_geom_ids = {
            level: model.geom(f"{level}_drawer_handle").id for level in LEVELS
        }
        if pad_friction is not None:
            if not np.isfinite(pad_friction) or pad_friction < 0:
                raise ValueError("pad_friction must be finite and nonnegative")
            for name in PAD_GEOM_NAMES:
                gid = model.geom(name).id
                model.geom_friction[gid, 0] = float(pad_friction)
            print(f"Pad sliding friction override: {pad_friction}")
        else:
            print("Using original model pad friction")

    def _check_level(self, level):
        if level not in LEVELS:
            raise ValueError(f"Unknown drawer: {level}")

    def get_drawer_position(self, level):
        self._check_level(level)
        return float(self.data.qpos[self.path_planner.drawer_qpos_ids[level]])

    def get_handle_position(self, level):
        self._check_level(level)
        mujoco.mj_forward(self.model, self.data)
        return self.data.site_xpos[self.path_planner.handle_ids[level]].copy()

    def is_closed(self, level):
        return abs(self.get_drawer_position(level)) <= CLOSED_THRESHOLD

    def is_open(self, level):
        self._check_level(level)
        return self.get_drawer_position(level) >= (
            self.path_planner.travel(level) - OPEN_TOLERANCE)

    def get_drawer_states(self):
        return {l: {"position_mm": self.get_drawer_position(l)*1000,
                    "open": self.is_open(l), "closed": self.is_closed(l)}
                for l in LEVELS}

    def check_interlock(self, level):
        self._check_level(level)
        return all(self.is_closed(l) for l in LEVELS if l != level)

    def _assert_interlock(self, level):
        if not self.check_interlock(level):
            raise DrawerStateError(
                f"Drawer interlock rejected {level}: {self.get_drawer_states()}")

    def _step(self):
        if self.viewer is not None and not self.viewer.is_running():
            raise DrawerExecutionError("Viewer closed")
        self.robot.step()
        # Loaded drawer monitoring, if enabled.

        monitor = getattr(

            self,

            "_loaded_book_monitor",

            None
        )

        if monitor is not None:

            monitor()
        self.step_count += 1
        if self._active_level is not None:
            self._assert_interlock(self._active_level)
        if self.viewer is not None and self.step_count % 10 == 0:
            self.viewer.sync()
            time.sleep(10*self.dt)

    def _hold(self, seconds):
        for _ in range(int(np.ceil(seconds / self.dt))):
            self._step()

    def _move_joint(self, target_q, duration=None, transfer=False):
        duration = self.waypoint_duration if duration is None else float(duration)
        target_q = np.asarray(target_q, dtype=float)
        # Local motion exactly matches the validated cycle's linear ctrl ramp.
        start = (self.robot.get_joint_positions() if transfer else
                 self.data.ctrl[self.robot.actuator_ids].copy())
        steps = max(1, int(np.ceil(duration / self.dt)))
        for i in range(steps):
            a = (i+1)/steps
            if transfer:
                # Existing MotionPlanner's quintic law for global transfer.
                a = 10*a**3 - 15*a**4 + 6*a**5
            self.robot.set_joint_positions((1-a)*start + a*target_q)
            self._step()
            if transfer and ((i+1) % 10 == 0 or i+1 == steps):
                self._verify_collision(self._active_level, False)

    def _move_gripper(self, target, duration=0.8):
        start = float(self.data.ctrl[self.gripper_id])
        steps = max(1, int(np.ceil(duration/self.dt)))
        for i in range(steps):
            a = (i+1)/steps
            self.robot.set_gripper((1-a)*start + a*target)
            self._step()

    def get_handle_contact(self, level):
        """Return (left, right, left normal force N, right normal force N)."""
        self._check_level(level)
        mujoco.mj_forward(self.model, self.data)
        target = self.handle_geom_ids[level]
        left_force = right_force = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == target:
                finger = c.geom2
            elif c.geom2 == target:
                finger = c.geom1
            else:
                continue
            if finger < 0:
                continue
            name = self.model.body(self.model.geom_bodyid[finger]).name
            if name not in LEFT_PAD_BODIES | RIGHT_PAD_BODIES:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, force)
            normal = max(0.0, float(force[0]))
            if name in LEFT_PAD_BODIES:
                left_force += normal
            else:
                right_force += normal
        return left_force > 0.1, right_force > 0.1, left_force, right_force

    def _relative_handle(self, level):
        # Caller has just updated kinematics (via get_handle_contact/mj_forward).
        p = self.data.site_xpos[self.path_planner.handle_ids[level]]
        return self.robot.get_tcp_rotation().T @ (p-self.robot.get_tcp_position())

    def _verify_collision(self, level, allow_handle_contact):

        snapshot = self.data.qpos.copy()

        actual_q = snapshot[
            self.robot.qpos_ids
        ].copy()

        valid, collision = self.path_planner.check_collision(

            snapshot,

            actual_q,

            level,

            allow_handle_contact
        )

        if not valid:

            # 当前关节控制目标
            target_q = self.data.ctrl[
                self.robot.actuator_ids
            ].copy()

            # 关节跟踪误差
            joint_error = np.rad2deg(
                target_q - actual_q
            )

            # 检查当前控制目标构型是否也存在碰撞
            target_valid, target_collision = (
                self.path_planner.check_collision(
                    snapshot,
                    target_q,
                    level,
                    allow_handle_contact
                )
            )

            print("\n===== EXECUTION COLLISION DIAGNOSIS =====")

            print("Drawer:", level)

            print("Actual collision:", collision)

            print(
                "Target configuration collision-free:",
                target_valid
            )

            print(
                "Target configuration collision:",
                target_collision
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
                "Joint tracking errors (deg):",
                joint_error
            )

            print(
                "Maximum joint tracking error (deg):",
                np.max(np.abs(joint_error))
            )

            raise DrawerExecutionError(
                f"Execution collision: {collision}"
            )

    def _wait_for_joint_tracking(

        self,

        target_q,

        tolerance_deg=0.5,

        timeout=2.0
    ):

        target_q = np.asarray(
            target_q,
            dtype=float
        )

        max_steps = int(
            np.ceil(timeout / self.dt)
        )

        for i in range(max_steps):

            actual_q = (
                self.robot.get_joint_positions()
            )

            error_deg = np.max(

                np.abs(

                    np.rad2deg(
                        target_q - actual_q
                    )
                )
            )

            if error_deg <= tolerance_deg:

                return float(error_deg)

            # 继续保持当前目标关节位置
            self.robot.set_joint_positions(
                target_q
            )

            self._step()

            # 等待收敛过程中仍然检查碰撞
            if (i + 1) % 10 == 0:

                self._verify_collision(

                    self._active_level,

                    False
                )

        # 等待超时仍未达到误差要求
        actual_q = self.robot.get_joint_positions()

        final_error = np.max(

            np.abs(

                np.rad2deg(
                    target_q - actual_q
                )
            )
        )

        if final_error <= tolerance_deg:

            return float(final_error)

        raise DrawerExecutionError(

            "Global joint tracking timeout: "

            f"{final_error:.3f} deg"
        )

    def _transfer_to_pregrasp(self, plan):

        current = self.robot.get_joint_positions()

        goal = plan.joint_path[0]

        # Preserve the original short-distance
        # transition logic.

        if (

            len(plan.transfer_path) == 2

            and

            np.max(

                np.abs(

                    np.rad2deg(goal - current)

                )

            ) <= MAX_JOINT_CHANGE

        ):

            return

        print("\n===== SMOOTH DRAWER TRANSFER =====")

        print("Drawer:", plan.level)

        print(

            "Global path nodes:",

            len(plan.transfer_path)

        )

        start_time = float(self.data.time)

        # ======================================
        # Continuous trajectory execution
        # ======================================

        result = execute_smooth_trajectory(

            robot=self.robot,

            path=plan.transfer_path,

            step_fn=self._step,

            collision_fn=lambda:

                self._verify_collision(

                    plan.level,

                    False

                ),

            wait_tracking_fn=

                self._wait_for_joint_tracking,

            dt=self.dt,

            max_velocity=0.25,

            soft_error_deg=0.3,

            hard_error_deg=0.8,

            tracking_timeout=2.0

        )

        # ======================================
        # Final stabilization
        # ======================================

        self._hold(1.0)

        self._verify_collision(

            plan.level,

            False

        )

        joint_error = np.max(

            np.abs(

                np.rad2deg(

                    goal

                    - self.robot.get_joint_positions()

                )

            )

        )

        result["final_joint_error_deg"] = float(

            joint_error

        )

        result["simulation_time_s"] = (

            float(self.data.time)

            - start_time

        )

        print("\n===== SMOOTH DRAWER TRANSFER RESULT =====")

        for key, value in result.items():

            print(f"{key}: {value}")

        print(

            "Pre-grasp joint tracking error (deg):",

            float(joint_error)

        )

        if joint_error >= 1.0:

            raise DrawerExecutionError(

                "Global transfer joint error >= 1 deg"

            )

        print("Global transfer success: True")

    def plan_drawer_motion(self, level, action, vision_target=None):
        self._check_level(level)
        self._assert_interlock(level)
        if action not in ("open", "close"):
            raise ValueError("action must be open or close")
        if action == "open" and not self.is_closed(level):
            raise DrawerStateError("Opening requires a closed drawer")
        if action == "close" and not self.is_open(level):
            raise DrawerStateError("Closing requires a sufficiently opened drawer")
        return self.path_planner.plan(level, action, vision_target=vision_target)

    def _prepare(

        self,

        level,

        action,

        vision_target=None

    ):

        # Open gripper before planning.

        if abs(

            self.data.ctrl[self.gripper_id]

            - self.gripper_open

        ) > 1e-6:

            self._move_gripper(

                self.gripper_open

            )

        self._hold(1.0)

        self._verify_collision(

            level,

            False

        )

        # Keep original replanning behavior
        # for Ground Truth mode.

        for attempt in range(2):

            plan = self.plan_drawer_motion(

                level,

                action,

                vision_target=vision_target

            )

            self._transfer_to_pregrasp(plan)

            valid, reason = (

                self.path_planner.validate_local(

                    plan

                )

            )

            if valid:

                return plan

            # Do not blindly reuse a potentially
            # outdated visual measurement.

            if vision_target is not None:

                raise DrawerExecutionError(

                    "Local path invalid after visual transfer. "

                    f"New visual observation required: {reason}"

                )

            print(

                f"Scene changed after transfer; "

                f"replan {attempt + 1}: {reason}"

            )

        raise DrawerExecutionError(

            "Local path invalid after transfer"

        )

    def _execute(self, level, action, vision_target=None):
        self._check_level(level)
        if vision_target is not None:

            if vision_target.level != level:

                raise DrawerStateError(

                    "Vision target does not match requested drawer"

                )
        if self._active_level is not None:
            raise DrawerStateError("DrawerController is already executing")
        # Reject interlock/state failures BEFORE moving or advancing time.
        self._assert_interlock(level)
        if action == "open" and not self.is_closed(level):
            raise DrawerStateError(f"{level} is not closed")
        if action == "close" and not self.is_open(level):
            raise DrawerStateError(f"{level} is not sufficiently open")
        self._active_level = level
        start_time = float(self.data.time)
        initial = self.get_drawer_position(level)
        try:
            print(f"\n===== {action.upper()} {level.upper()} DRAWER =====")
            if vision_target is None:

                print("Perception mode: Ground Truth")

            else:

                print("Perception mode: Vision")

                vision_target.print_information()
            plan = self._prepare(

                level,

                action,

                vision_target=vision_target

            )
            if abs(self.get_drawer_position(level)-initial) > 0.005:
                raise DrawerExecutionError("Target drawer moved before approach")

            print("[1] Approach handle")
            approach = [(wp, q) for wp, q in zip(plan.waypoints, plan.joint_path)
                        if wp["stage"] == "Approach"]
            for wp, q in approach:
                self._move_joint(q)
                self._verify_collision(level, wp["allow_contact"])
            self._hold(0.5)
            self._verify_collision(level, True)
            mujoco.mj_forward(self.model, self.data)
            error = float(np.linalg.norm(
                self.robot.get_tcp_position()-approach[-1][0]["position"])*1000)
            print(f"TCP position error (mm): {error:.3f}")
            if error > 5.0:
                raise DrawerExecutionError("Handle approach error > 5 mm")

            print("[2] Grasp handle")
            self._move_gripper(self.gripper_close)
            self._hold(0.7)
            left, right, lf, rf = self.get_handle_contact(level)
            print(f"Left contact: {left}; force: {lf:.3f} N")
            print(f"Right contact: {right}; force: {rf:.3f} N")
            if not (left and right):
                raise DrawerExecutionError("Failed to grasp handle on both sides")
            self._verify_collision(level, True)
            reference = self._relative_handle(level)
            grasp_forces = [lf, rf]

            stage = "Pull" if action == "open" else "Push"
            print(f"[3] {stage} drawer")
            max_tracking = max_relative = 0.0
            motion_count = 0
            for wp, q in zip(plan.waypoints, plan.joint_path):
                if wp["stage"] != stage:
                    continue
                self._move_joint(q)
                motion_count += 1
                left, right, lf, rf = self.get_handle_contact(level)
                actual = self.get_drawer_position(level)
                tracking = abs(actual-wp["drawer"])
                relative = float(np.linalg.norm(self._relative_handle(level)-reference))
                max_tracking = max(max_tracking, tracking)
                max_relative = max(max_relative, relative)
                self._verify_collision(level, True)
                if motion_count % 5 == 0 or not (left and right) or tracking > 0.015:
                    print(f"Target: {wp['drawer']*1000:.2f} mm | Actual: {actual*1000:.2f} mm"
                          f" | Slip: {relative*1000:.2f} mm | Forces: {lf:.2f}, {rf:.2f} N")
                if (self.slip_threshold is not None and
                        relative > self.slip_threshold and not (left and right)):
                    raise DrawerExecutionError("Handle slip: displacement threshold and contact loss")
            self._hold(0.8)
            self._verify_collision(level, True)
            left, right, lf, rf = self.get_handle_contact(level)
            max_relative = max(max_relative,
                               float(np.linalg.norm(self._relative_handle(level)-reference)))
            before_release = self.get_drawer_position(level)
            reached = self.is_open(level) if action == "open" else self.is_closed(level)
            print(f"Position before release (mm): {before_release*1000:.3f}")
            print(f"Contact after {stage.lower()}: {left}, {right}")
            if not (reached and left and right):
                raise DrawerExecutionError(
                    f"Physical drawer {action} failed: position={before_release*1000:.3f} mm, "
                    f"contacts={left},{right}")

            print("[4] Release handle")
            self._move_gripper(self.gripper_open)
            self._hold(0.5)
            self._verify_collision(level, True)

            print("[5] Retreat")

            retreat_metrics = {
                "method": "original_retreat"
            }

            # ==========================================
            # 底层抽屉关闭：执行新的安全撤离规划
            # ==========================================

            if level == "bottom" and action == "close":

                print(
                    "\nUsing safe retreat replanning"
                )

                # 获取释放后实际场景

                snapshot = self.data.qpos.copy()

                safe_path, retreat_metrics = (
                    self.path_planner.plan_safe_retreat(
                        level,
                        snapshot
                    )
                )

                # 规划失败时停止，不执行不安全的旧路径

                if safe_path is None:

                    raise DrawerExecutionError(
                        f"Safe retreat planning failed: "
                        f"{retreat_metrics}"
                    )

                print(
                    "Executing safe retreat:",
                    len(safe_path),
                    "waypoints"
                )

                for index, q in enumerate(
                    safe_path,
                    start=1
                ):

                    print(
                        f"Safe retreat waypoint "
                        f"{index}/{len(safe_path)}"
                    )

                    self._move_joint(q)

                    self._verify_collision(
                        level,
                        index * (
                            retreat_metrics["retreat_distance_mm"]
                            / len(safe_path)
                        ) <= 10.0
                    )

            # ==========================================
            # 其他抽屉暂时保留已验证的原有撤离方法
            # ==========================================

            else:

                for wp, q in zip(
                    plan.waypoints,
                    plan.joint_path
                ):

                    if wp["stage"] != "Retreat":
                        continue

                    self._move_joint(q)

                    self._verify_collision(
                        level,
                        wp["allow_contact"]
                    )

            self._verify_collision(level, False)
            left, right, _, _ = self.get_handle_contact(level)
            final = self.get_drawer_position(level)
            reached = self.is_open(level) if action == "open" else self.is_closed(level)
            self._assert_interlock(level)
            if not reached or left or right:
                raise DrawerExecutionError("Final position/release verification failed")

            result = {
                "level": level, "action": action, "success": True,
                "initial_position_mm": initial * 1000,
                "final_position_mm": final * 1000,
                "displacement_mm": abs(final-initial)*1000,
                "approach_error_mm": error, "local_waypoints": len(plan.joint_path),
                "transfer_nodes": len(plan.transfer_path),
                "max_drawer_tracking_error_mm": max_tracking*1000,
                "max_handle_relative_displacement_mm": max_relative*1000,
                "initial_grasp_forces_N": grasp_forces,
                "final_grasp_forces_N": [lf, rf],
                "other_drawers_closed": True, "release_success": True,
                "simulation_time_s": float(self.data.time)-start_time,
                "planning": plan.metrics,
                "grasp_pose": dict(self.path_planner.grasp_config[level]),
                "retreat": retreat_metrics,
            }
            print(f"Drawer {action} success: True")
            print(f"Final position (mm): {final*1000:.3f}")
            result["perception_mode"] = (

                "Ground Truth"

                if vision_target is None

                else "Vision"

            )

            if vision_target is not None:

                result["vision_handle_position"] = (

                    vision_target.position.tolist()

                )

                result["vision_initial_opening_mm"] = (

                    vision_target.opening_mm

                )
            return result
        except Exception:
            # Fail closed: stop sending trajectory commands. No state teleport,
            # drawer force, or automatic gripper release/recovery.
            self.robot.set_joint_positions(self.robot.get_joint_positions())
            raise
        finally:
            self._active_level = None

    def move_to_observation_pose(self, level):

        self._check_level(level)

        if self._active_level is not None:

            raise DrawerStateError(

                "Drawer controller is already executing"

            )

        # ======================================
        # 1. Check safety before movement
        # ======================================

        self._assert_interlock(level)

        if abs(

            self.data.ctrl[self.gripper_id]

            - self.gripper_open

        ) > 1e-6:

            raise DrawerStateError(

                "Observation transfer requires open gripper"

            )

        for drawer_level in [

            "top",

            "middle",

            "bottom"

        ]:

            left, right, _, _ = (

                self.get_handle_contact(drawer_level)

            )

            if left or right:

                raise DrawerStateError(

                    "Observation transfer requires "

                    "released drawer handles"

                )

        print("\n===== OBSERVATION TRANSFER =====")

        start_time = float(self.data.time)

        planner = self.path_planner

        snapshot = self.data.qpos.copy()

        current_q = (

            self.robot.get_joint_positions().copy()

        )

        target_q = (

            planner.observation_q.copy()

        )

        initial_drawer_position = (

            self.get_drawer_position(level)

        )

        # ======================================
        # 2. Plan collision-free observation path
        # ======================================

        path = planner.plan_transfer(

            snapshot,

            level,

            current_q,

            target_q

        )

        if path is None or len(path) == 0:

            raise DrawerExecutionError(

                "Cannot find collision-free "

                "observation transfer path"

            )

        print(

            "Observation path nodes:",

            len(path)

        )

        # ======================================
        # 3. Reuse original trajectory executor
        # ======================================

        transfer_plan = DrawerPlan(

            level=level,

            action="observe",

            start_displacement=initial_drawer_position,

            target_displacement=initial_drawer_position,

            waypoints=[],

            joint_path=[target_q.copy()],

            transfer_path=path,

            metrics={}

        )

        self._active_level = level

        try:

            self._verify_collision(

                level,

                False

            )

            self._transfer_to_pregrasp(

                transfer_plan

            )

            # Final joint tracking verification

            self._wait_for_joint_tracking(

                target_q,

                tolerance_deg=0.5,

                timeout=2.0

            )

            self._hold(0.3)

            self._verify_collision(

                level,

                False

            )

            actual_q = (

                self.robot.get_joint_positions()

            )

            joint_error_deg = float(

                np.max(

                    np.abs(

                        np.rad2deg(

                            target_q - actual_q

                        )

                    )

                )

            )

            drawer_displacement_mm = abs(

                self.get_drawer_position(level)

                - initial_drawer_position

            ) * 1000

            if joint_error_deg > 0.5:

                raise DrawerExecutionError(

                    "Observation pose tracking failed"

                )

            if drawer_displacement_mm > 2.0:

                raise DrawerExecutionError(

                    "Drawer moved during observation transfer"

                )

            self._assert_interlock(level)

            result = {

                "success": True,

                "path_nodes": len(path),

                "joint_error_deg": joint_error_deg,

                "drawer_displacement_mm":

                    drawer_displacement_mm,

                "simulation_time_s":

                    float(self.data.time) - start_time

            }

            print(

                "\n===== OBSERVATION TRANSFER RESULT ====="

            )

            for key, value in result.items():

                print(f"{key}: {value}")

            return result

        except Exception:

            self.robot.set_joint_positions(

                self.robot.get_joint_positions()

            )

            raise

        finally:

            self._active_level = None
            
    def open_drawer(

        self,

        level,

        vision_target=None

    ):

        return self._execute(

            level,

            "open",

            vision_target=vision_target

        )


    def close_drawer(

        self,

        level,

        vision_target=None

    ):

        return self._execute(

            level,

            "close",

            vision_target=vision_target

        )
