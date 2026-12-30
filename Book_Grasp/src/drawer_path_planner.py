"""Drawer-specific planning, with a private MjData and no live qpos writes."""
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

LEVELS = ("top", "middle", "bottom")
DRAWER_GRASP_CONFIG = {
    "top": {"pitch_deg": 0.0, "flip": False},
    "middle": {"pitch_deg": 0.0, "flip": False},
    "bottom": {"pitch_deg": 30.0, "flip": False},
}
PREGRASP_DISTANCE = 0.08
CARTESIAN_STEP = 0.005
MAX_JOINT_CHANGE = 8.0
COLLISION_TOL = 0.0001
# 全局运动时机械臂与柜体的最小间距
GLOBAL_CLEARANCE = 0.005
# 全局路径碰撞检测采样间隔
GLOBAL_EDGE_RESOLUTION = np.deg2rad(0.5)
ARM_BODY_NAMES = {
    "base", "base_link", "shoulder_link", "upper_arm_link",
    "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
    "ee_link", "tool0",
}
PAD_BODY_NAMES = {
    "gripper_left_pad", "gripper_right_pad",
    "gripper_left_silicone_pad", "gripper_right_silicone_pad",
}


class DrawerPlanningError(RuntimeError):
    pass


@dataclass
class DrawerPlan:
    level: str
    action: str
    start_displacement: float
    target_displacement: float
    waypoints: list
    joint_path: list
    transfer_path: list
    metrics: dict


def normalize(v):
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v)
    if length < 1e-10:
        raise ValueError("Cannot normalize a zero vector")
    return v / length


class _TransferChecker:

    def __init__(
        self,
        planner,
        snapshot,
        level
    ):

        self.planner = planner

        self.robot = planner.robot

        self.model = planner.model

        self.data = planner.data

        self.reference_qpos = snapshot.copy()

        self.level = level

        self.last_collision = None

        # =====================================
        # Global clearance configuration
        # =====================================

        self.clearance = GLOBAL_CLEARANCE

        self.clearance_pairs = []

        robot_geoms = []

        cabinet_geoms = []

        for i in range(self.model.ngeom):

            body_id = int(
                self.model.geom_bodyid[i]
            )

            body_name = (
                self.model.body(body_id).name or ""
            )

            # 忽略完全不参与普通碰撞检测的视觉几何体
            if (
                self.model.geom_contype[i] == 0
                and
                self.model.geom_conaffinity[i] == 0
            ):

                continue

            if (
                body_name in ARM_BODY_NAMES
                or body_name.startswith("gripper_")
            ):

                robot_geoms.append(i)

            elif body_name == "drawer_cabinet":

                cabinet_geoms.append(i)

        # 建立机械臂与固定柜体之间的几何体检测对
        for g1 in robot_geoms:

            for g2 in cabinet_geoms:

                compatible = (

                    (
                        self.model.geom_contype[g1]
                        &
                        self.model.geom_conaffinity[g2]
                    )

                    or

                    (
                        self.model.geom_contype[g2]
                        &
                        self.model.geom_conaffinity[g1]
                    )
                )

                if compatible:

                    self.clearance_pairs.append(
                        (g1, g2)
                    )

    # =====================================
    # 1. Clearance check
    # =====================================

    def check_clearance(self):

        test_data = self.planner.test_data

        fromto = np.zeros(6)

        for g1, g2 in self.clearance_pairs:

            distance = mujoco.mj_geomDistance(

                self.model,

                test_data,

                g1,

                g2,

                self.clearance,

                fromto
            )

            if distance < self.clearance:

                self.last_collision = {

                    "reason": "Insufficient clearance",

                    "geom1": self.model.geom(g1).name,

                    "geom2": self.model.geom(g2).name,

                    "distance_mm": float(
                        distance * 1000
                    ),

                    "required_clearance_mm": float(
                        self.clearance * 1000
                    )
                }

                return False

        return True

    # =====================================
    # 2. Configuration validity
    # =====================================

    def is_valid(self, q):

        q = np.asarray(q, dtype=float)

        if (

            q.shape != (6,)

            or

            not np.all(np.isfinite(q))

            or

            np.any(q < self.planner.lower - 1e-8)

            or

            np.any(q > self.planner.upper + 1e-8)

        ):

            self.last_collision = (
                "Joint limit or invalid q"
            )

            return False

        # 原有碰撞检测
        valid, self.last_collision = (
            self.planner.check_collision(

                self.reference_qpos,

                q,

                self.level,

                False
            )
        )

        if not valid:

            return False

        # 新增安全距离检测
        return self.check_clearance()

    # =====================================
    # 3. Edge validity
    # =====================================

    def edge_valid(
        self,
        q1,
        q2,
        resolution=GLOBAL_EDGE_RESOLUTION
    ):

        q1 = np.asarray(q1, dtype=float)

        q2 = np.asarray(q2, dtype=float)

        resolution = min(

            float(resolution),

            GLOBAL_EDGE_RESOLUTION
        )

        n = max(

            1,

            int(
                np.ceil(
                    np.max(np.abs(q2 - q1))
                    / resolution
                )
            )
        )

        for alpha in np.linspace(0, 1, n + 1):

            q = q1 + alpha * (q2 - q1)

            if not self.is_valid(q):

                return False

        return True


class DrawerPathPlanner:
    def __init__(self, robot, grasp_config=None, seed=42):
        self.robot = robot
        self.model = robot.model
        self.data = robot.data
        self.test_data = mujoco.MjData(self.model)
        self.qpos_ids = robot.qpos_ids.copy()
        self.tcp_id = robot.tcp_id
        self.lower = np.where(self.model.jnt_limited[robot.joint_ids],
                              self.model.jnt_range[robot.joint_ids, 0], -2*np.pi)
        self.upper = np.where(self.model.jnt_limited[robot.joint_ids],
                              self.model.jnt_range[robot.joint_ids, 1], 2*np.pi)
        # Explicit baseline, not the current arm pose after a previous operation.
        self.home_q = np.deg2rad([0, -90, 90, -90, -90, 0])
        self.observation_q = np.deg2rad([90, -90, 90, -90, -90, 0])
        self.grasp_config = {k: dict(v) for k, v in DRAWER_GRASP_CONFIG.items()}
        if grasp_config:
            for level, pose in grasp_config.items():
                if level not in LEVELS:
                    raise ValueError(f"Unknown drawer: {level}")
                self.grasp_config[level].update(pose)
        self.seed = seed
        self.drawer_ids = {l: self.model.joint(f"{l}_drawer_slide").id for l in LEVELS}
        self.drawer_qpos_ids = {l: int(self.model.jnt_qposadr[j])
                                for l, j in self.drawer_ids.items()}
        self.handle_ids = {l: self.model.site(f"{l}_drawer_handle_site").id
                           for l in LEVELS}
        self.test_data.qpos[:] = self.data.qpos
        mujoco.mj_forward(self.model, self.test_data)
        p = self.test_data.xpos[self.model.body("gripper_left_pad").id] - (
            self.test_data.xpos[self.model.body("gripper_right_pad").id])
        R = self.test_data.site_xmat[self.tcp_id].reshape(3, 3)
        self.closing_axis = int(np.argmax(np.abs((R.T @ p)[:2])))

    def travel(self, level):
        return float(self.model.jnt_range[self.drawer_ids[level], 1])

    def make_grasp_rotation(self, approach_direction, close_direction):
        z = normalize(approach_direction)
        closing = np.asarray(close_direction, dtype=float)
        closing = normalize(closing - np.dot(closing, z) * z)
        if self.closing_axis == 0:
            x = closing
            y = normalize(np.cross(z, x))
        else:
            y = closing
            x = normalize(np.cross(y, z))
        return np.column_stack([x, y, z])

    # ==========================================
    # Predict drawer and contained book state
    # ==========================================

    def get_scene_qpos(

        self,

        snapshot,

        level,

        displacement

    ):

        qpos = snapshot.copy()

        drawer_qpos_id = (

            self.drawer_qpos_ids[level]
        )

        initial_displacement = float(

            snapshot[drawer_qpos_id]
        )

        delta = (

            displacement

            - initial_displacement
        )

        # Update target drawer position.

        qpos[drawer_qpos_id] = displacement

        # Update contained book position,
        # if loaded drawer planning is enabled.

        loaded_book_map = getattr(

            self,

            "loaded_book_map",

            {}
        )

        book_qpos_id = loaded_book_map.get(

            level
        )

        if book_qpos_id is not None:

            # Drawer slide axis: world +Y.

            qpos[book_qpos_id + 1] += delta

        return qpos

    def generate_waypoints(self, level, action, snapshot, vision_target=None):
        if action not in ("open", "close"):
            raise ValueError(f"Unknown drawer action: {action}")
        start = float(snapshot[self.drawer_qpos_ids[level]])
        end = self.travel(level) if action == "open" else 0.0
        self.test_data.qpos[:] = snapshot
        self.test_data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.test_data)
        # ==========================================
        # Select perception mode
        # ==========================================

        if vision_target is None:

            handle = (

                self.test_data.site_xpos[

                    self.handle_ids[level]

                ].copy()

            )

        else:

            if vision_target.level != level:

                raise ValueError(

                    "Vision target does not match drawer level"

                )

            # Use the estimated handle center
            # as the Cartesian grasp target.

            handle = vision_target.position.copy()

            # Ground truth is used only as a
            # simulation consistency safeguard.

            opening_difference = abs(

                vision_target.opening

                - start

            )

            if opening_difference > 0.002:

                raise DrawerPlanningError(

                    "Vision drawer opening differs "

                    "from current simulation state by "

                    f"{opening_difference * 1000:.3f} mm"

                )
    
        # Cabinet configured with +Y slide in world frame in the supplied model.
        direction = normalize(self.test_data.xaxis[self.drawer_ids[level]])
        if not np.allclose(direction, [0, 1, 0], atol=1e-6):
            raise DrawerPlanningError("Expected world +Y drawer slide axis")
        pose = self.grasp_config[level]
        pitch = np.deg2rad(pose["pitch_deg"])
        approach = np.array([0.0, -np.cos(pitch), -np.sin(pitch)])
        closing = np.array([0.0, 0.0, -1.0 if pose["flip"] else 1.0])
        rotation = self.make_grasp_rotation(approach, closing)
        retreat = -approach
        waypoints = []

        def add(stage, p, d, allow):
            waypoints.append(dict(stage=stage, position=p.copy(),
                                  rotation=rotation.copy(), drawer=float(d),
                                  allow_contact=bool(allow)))

        n = int(np.ceil(PREGRASP_DISTANCE / CARTESIAN_STEP))
        for offset in np.linspace(PREGRASP_DISTANCE, 0, n + 1):
            add("Approach", handle + retreat * offset, start, offset <= 0.01)
        # ==========================================
        # Generate target handle motion
        # ==========================================

        if vision_target is None:

            end_handle = (

                handle

                + direction * (end - start)

            )

        else:

            end_handle = (

                vision_target.get_handle_position_at_opening(

                    end

                )

            )


        # Cartesian motion is generated independently
        # of the simulation collision-checking state.

        cartesian_distance = np.linalg.norm(

            end_handle - handle

        )

        n_motion = max(

            1,

            int(

                np.ceil(

                    max(

                        abs(end - start),

                        cartesian_distance

                    )

                    / CARTESIAN_STEP

                )

            )

        )


        drawer_samples = np.linspace(

            start,

            end,

            n_motion + 1

        )


        for index, d in enumerate(

            drawer_samples[1:],

            start=1

        ):

            alpha = index / n_motion

            target_handle = (

                handle

                + alpha * (

                    end_handle - handle

                )

            )

            add(

                "Pull" if action == "open" else "Push",

                target_handle,

                d,

                True

            )
        for offset in np.linspace(0, PREGRASP_DISTANCE, n + 1)[1:]:
            add("Retreat", end_handle + retreat * offset, end, offset <= 0.01)
        return waypoints, start, end

    def check_collision(self, scene_qpos, robot_q, level, allow_handle_contact=False):
        d, m = self.test_data, self.model
        d.qpos[:] = scene_qpos
        d.qpos[self.qpos_ids] = robot_q
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        target = f"{level}_drawer_handle"
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist >= -COLLISION_TOL or c.geom1 < 0 or c.geom2 < 0:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = m.geom_bodyid[[g1, g2]]
            n1, n2 = m.body(int(b1)).name or "", m.body(int(b2)).name or ""
            gn1, gn2 = m.geom(g1).name or "", m.geom(g2).name or ""
            r1 = n1 in ARM_BODY_NAMES or n1.startswith("gripper_")
            r2 = n2 in ARM_BODY_NAMES or n2.startswith("gripper_")
            if not (r1 or r2):
                continue
            if allow_handle_contact and (
                (gn1 == target and n2 in PAD_BODY_NAMES) or
                (gn2 == target and n1 in PAD_BODY_NAMES)
            ):
                continue
            return False, dict(body1=n1, body2=n2, geom1=gn1,
                               geom2=gn2, distance_mm=float(c.dist * 1000))
        return True, None

    def check_retreat_clearance(
        self,
        scene_qpos,
        robot_q,
        level,
        allow_handle_contact=False,
        clearance=0.003
    ):

        # 1. 保留原有碰撞检测

        valid, collision = self.check_collision(
            scene_qpos,
            robot_q,
            level,
            allow_handle_contact
        )

        if not valid:
            return False, collision

        # check_collision 已更新 test_data

        m = self.model
        d = self.test_data

        # 2. 获取所有可能发生碰撞的机器人 geom

        robot_geoms = []

        for geom_id in range(m.ngeom):

            body_id = int(m.geom_bodyid[geom_id])

            body_name = m.body(body_id).name or ""

            is_robot = (
                body_name in ARM_BODY_NAMES
                or body_name.startswith("gripper_")
            )

            if not is_robot:
                continue

            if (
                m.geom_contype[geom_id] == 0
                and m.geom_conaffinity[geom_id] == 0
            ):
                continue

            robot_geoms.append(geom_id)

        # 3. 获取非目标抽屉把手

        other_handles = []

        for other_level in ["top", "middle", "bottom"]:

            if other_level == level:
                continue

            handle_id = m.geom(
                f"{other_level}_drawer_handle"
            ).id

            other_handles.append(handle_id)

        # 4. 检查机器人与非目标把手的几何距离

        for robot_geom in robot_geoms:

            for handle_geom in other_handles:

                compatible = (
                    (
                        m.geom_contype[robot_geom]
                        & m.geom_conaffinity[handle_geom]
                    )
                    or
                    (
                        m.geom_contype[handle_geom]
                        & m.geom_conaffinity[robot_geom]
                    )
                )

                if not compatible:
                    continue

                fromto = np.zeros(6)

                distance = mujoco.mj_geomDistance(
                    m,
                    d,
                    robot_geom,
                    handle_geom,
                    clearance,
                    fromto
                )

                if distance < clearance:

                    robot_body = m.body(
                        int(m.geom_bodyid[robot_geom])
                    ).name

                    return False, {
                        "reason": "Insufficient retreat clearance",
                        "robot_body": robot_body,
                        "robot_geom": m.geom(robot_geom).name,
                        "obstacle_geom": m.geom(handle_geom).name,
                        "distance_mm": float(distance * 1000),
                        "required_clearance_mm": float(
                            clearance * 1000
                        )
                    }

        return True, None

    def solve_ik(self, target_pos, target_rot, scene_qpos, initial_q):
        # Unchanged solver objective and tolerances from test_drawer_workspace.
        def residual(q):
            self.test_data.qpos[:] = scene_qpos
            self.test_data.qpos[self.qpos_ids] = q
            mujoco.mj_kinematics(self.model, self.test_data)
            actual_pos = self.test_data.site_xpos[self.tcp_id].copy()
            actual_rot = self.test_data.site_xmat[self.tcp_id].reshape(3, 3)
            rot_error = Rotation.from_matrix(target_rot @ actual_rot.T).as_rotvec()
            return np.concatenate([actual_pos - target_pos, 0.15 * rot_error])

        seed = np.clip(initial_q, self.lower + 1e-8, self.upper - 1e-8)
        result = least_squares(residual, seed, bounds=(self.lower, self.upper),
                               max_nfev=200, ftol=1e-8, xtol=1e-8, gtol=1e-8)
        err = residual(result.x)
        pe = float(np.linalg.norm(err[:3]) * 1000)
        re = float(np.rad2deg(np.linalg.norm(err[3:] / 0.15)))
        return pe <= 5 and re <= 2, result.x.copy(), pe, re

    def check_segment(self, snapshot, level, q0, q1, d0, d1, allow):
        n = max(1, int(np.ceil(np.max(np.abs(np.rad2deg(q1 - q0))))),
                int(np.ceil(abs(d1 - d0) / 0.002)))
        for a in np.linspace(0, 1, n + 1):
            q = (1-a)*q0 + a*q1
            scene = self.get_scene_qpos(snapshot, level, (1-a)*d0 + a*d1)
            valid, collision = self.check_collision(scene, q, level, allow)
            if not valid:
                return False, collision
        return True, None

    def solve_local_path(self, snapshot, level, waypoints, seed):
        path = []
        max_pe = max_re = max_change = 0.0
        for i, wp in enumerate(waypoints):
            scene = self.get_scene_qpos(snapshot, level, wp["drawer"])
            ok, q, pe, re = self.solve_ik(wp["position"], wp["rotation"],
                                        scene, seed if not path else path[-1])
            failure = dict(success=False, passed=i, stage=wp["stage"])
            if not ok:
                return None, dict(failure, reason="IK failed",
                                  position_error_mm=pe, rotation_error_deg=re)
            valid, collision = self.check_collision(scene, q, level, wp["allow_contact"])
            if not valid:
                return None, dict(failure, reason="Collision detected", collision=collision)
            if path:
                change = float(np.max(np.abs(np.rad2deg(q - path[-1]))))
                if change > MAX_JOINT_CHANGE:
                    return None, dict(failure, reason="Joint discontinuity", joint_change_deg=change)
                prev = waypoints[i-1]
                valid, collision = self.check_segment(
                    snapshot, level, path[-1], q, prev["drawer"], wp["drawer"],
                    prev["allow_contact"] or wp["allow_contact"])
                if not valid:
                    return None, dict(failure, reason="Interpolated collision", collision=collision)
                max_change = max(max_change, change)
            max_pe, max_re = max(max_pe, pe), max(max_re, re)
            path.append(q)
        return path, dict(success=True, passed=len(path), max_position_error_mm=max_pe,
                          max_rotation_error_deg=max_re, max_joint_change_deg=max_change)

    def plan_safe_retreat(
        self,
        level,
        snapshot
    ):

        print("\n===== SAFE RETREAT PLANNING =====")

        print("Target drawer:", level)

        # 1. 使用释放后的真实场景快照

        scene = np.asarray(
            snapshot,
            dtype=float
        ).copy()

        q_start = scene[self.qpos_ids].copy()

        # 2. 在规划副本中计算实际 TCP

        self.test_data.qpos[:] = scene

        self.test_data.qvel[:] = 0

        mujoco.mj_forward(
            self.model,
            self.test_data
        )

        start_position = (
            self.test_data.site_xpos[self.tcp_id].copy()
        )

        start_rotation = (
            self.test_data.site_xmat[self.tcp_id]
            .reshape(3, 3)
            .copy()
        )

        print("Start TCP:", start_position)

        # 3. 世界坐标系 +Y：远离柜体

        direction = np.array([
            0.0,
            1.0,
            0.0
        ])

        # 4. 候选撤离距离

        retreat_distances = [
            0.060,
            0.080,
            0.100
        ]

        waypoint_step = 0.004

        # 允许启动撤离规划的最低安全距离
        minimum_clearance = 0.0015

        # 正常撤离安全距离
        clearance = 0.003

        # 安全距离过渡区间
        clearance_transition = 0.020

        print(
            "Final required clearance (mm):",
            clearance * 1000
        )

        print(
            "Clearance transition distance (mm):",
            clearance_transition * 1000
        )

        # ==========================================
        # 5. Adaptive initial retreat clearance
        # ==========================================

        print("\n===== ADAPTIVE RETREAT CLEARANCE =====")

        # A. 检查最低允许的启动间隙

        valid, collision = self.check_retreat_clearance(
            scene,
            q_start,
            level,
            allow_handle_contact=True,
            clearance=minimum_clearance
        )

        if not valid:

            return None, {
                "success": False,
                "reason": "Retreat start clearance below safety floor",
                "minimum_clearance_mm": float(
                    minimum_clearance * 1000
                ),
                "collision": collision
            }

        # B. 检查是否能够直接满足正常安全距离

        valid, collision = self.check_retreat_clearance(
            scene,
            q_start,
            level,
            allow_handle_contact=True,
            clearance=clearance
        )

        if valid:

            initial_clearance = clearance

            measured_clearance = clearance

            clearance_limited = False

        else:

            # C. 二分搜索当前场景能够满足的最大距离

            low = minimum_clearance

            high = clearance

            for _ in range(10):

                mid = (low + high) / 2.0

                valid, _ = self.check_retreat_clearance(
                    scene,
                    q_start,
                    level,
                    allow_handle_contact=True,
                    clearance=mid
                )

                if valid:

                    low = mid

                else:

                    high = mid

            # 当前可行安全距离的保守估计

            measured_clearance = low

            # 留出 0.05 mm 数值余量

            initial_clearance = max(
                minimum_clearance,
                measured_clearance - 0.00005
            )

            clearance_limited = True

        # D. 输出自适应结果

        print(
            "Estimated available clearance (mm):",
            measured_clearance * 1000
        )

        print(
            "Adaptive initial clearance (mm):",
            initial_clearance * 1000
        )

        print(
            "Minimum allowed clearance (mm):",
            minimum_clearance * 1000
        )

        print(
            "Final required clearance (mm):",
            clearance * 1000
        )

        print(
            "Clearance transition distance (mm):",
            clearance_transition * 1000
        )

        print(
            "Clearance-limited start:",
            clearance_limited
        )

        print("Retreat start state: PASS")

        last_failure = None

        # 6. 搜索撤离路径

        for distance in retreat_distances:

            print(
                "\nTesting retreat distance (mm):",
                distance * 1000
            )

            n = int(
                np.ceil(distance / waypoint_step)
            )

            path = []

            q_prev = q_start.copy()

            previous_offset = 0.0

            failed = False

            min_checked_clearance = clearance

            for offset in np.linspace(
                0,
                distance,
                n + 1
            )[1:]:

                target_position = (
                    start_position
                    + direction * offset
                )

                # 保持释放后的 TCP 姿态

                ok, q, pe, re = self.solve_ik(
                    target_position,
                    start_rotation,
                    scene,
                    q_prev
                )

                if not ok or pe > 1.0 or re > 1.0:

                    last_failure = {
                        "reason": "Retreat IK failed",
                        "position_error_mm": pe,
                        "rotation_error_deg": re
                    }

                    failed = True
                    break

                # 7. 检查关节连续性

                joint_change = float(
                    np.max(
                        np.abs(
                            np.rad2deg(q - q_prev)
                        )
                    )
                )

                if joint_change > MAX_JOINT_CHANGE:

                    last_failure = {
                        "reason": "Retreat joint discontinuity",
                        "joint_change_deg": joint_change
                    }

                    failed = True
                    break

                # 8. 检查相邻路径点之间的连续运动
                # 每个关节插值间隔不超过 0.5 度

                num_checks = max(
                    1,
                    int(np.ceil(joint_change / 0.5))
                )

                for alpha in np.linspace(
                    0,
                    1,
                    num_checks + 1
                ):

                    q_check = (
                        (1 - alpha) * q_prev
                        + alpha * q
                    )

                    check_offset = (
                        (1 - alpha) * previous_offset
                        + alpha * offset
                    )

                    # 仅允许撤离初始阶段的目标把手接触

                    allow_contact = check_offset <= 0.010

                    # ==========================================
                    # 根据实际撤离距离逐渐增加安全距离
                    # ==========================================

                    progress = float(
                        np.clip(
                            check_offset / clearance_transition,
                            0.0,
                            1.0
                        )
                    )

                    required_clearance = (
                        initial_clearance
                        + progress * (
                            clearance - initial_clearance
                        )
                    )

                    valid, collision = (
                        self.check_retreat_clearance(
                            scene,
                            q_check,
                            level,
                            allow_handle_contact=allow_contact,
                            clearance=required_clearance
                        )
                    )

                    if not valid:

                        last_failure = {
                            "reason": "Retreat collision or clearance failure",
                            "offset_mm": float(
                                check_offset * 1000
                            ),
                            "collision": collision
                        }

                        failed = True
                        break

                if failed:
                    break

                path.append(q.copy())

                q_prev = q.copy()

                previous_offset = float(offset)

            # 9. 返回第一条完整可行路径

            if not failed and len(path) == n:

                metrics = {
                    "success": True,

                    "method": "adaptive_horizontal_retreat",

                    "retreat_distance_mm": float(
                        distance * 1000
                    ),

                    "waypoints": len(path),

                    "estimated_available_clearance_mm": float(
                        measured_clearance * 1000
                    ),

                    "initial_required_clearance_mm": float(
                        initial_clearance * 1000
                    ),

                    "minimum_allowed_clearance_mm": float(
                        minimum_clearance * 1000
                    ),

                    "final_required_clearance_mm": float(
                        clearance * 1000
                    ),

                    "clearance_transition_mm": float(
                        clearance_transition * 1000
                    ),

                    "clearance_limited_start": bool(
                        clearance_limited
                    )
                }

                print("\nSafe retreat planning success")

                for key, value in metrics.items():
                    print(f"{key}: {value}")

                return path, metrics

            print(
                "Retreat candidate rejected:",
                last_failure
            )

        return None, {
            "success": False,
            "reason": "No safe horizontal retreat path",
            "last_failure": last_failure
        }

    def plan_transfer(self, snapshot, level, start, goal):
        checker = _TransferChecker(self, snapshot, level)
        if not checker.is_valid(start) or not checker.is_valid(goal):
            return None
        if checker.edge_valid(start, goal):
            return [start.copy(), goal.copy()]
        # Use the existing project RRT-Connect; the uploaded archive did not
        # contain rrt_connect.py, so the import is deferred to this branch.
        from rrt_connect import RRTConnect
        rrt = RRTConnect(checker, np.column_stack([self.lower, self.upper]),
                         step_size=0.15, max_iterations=2000)
        result = rrt.plan(start, goal)
        if result is None or len(result) == 0:
            return None
        path = [np.asarray(q, dtype=float).copy() for q in result]
        if not np.allclose(path[0], start, atol=1e-6, rtol=0):
            path.insert(0, start.copy())
        if not np.allclose(path[-1], goal, atol=1e-6, rtol=0):
            path.append(goal.copy())
        if not all(checker.edge_valid(a, b) for a, b in zip(path, path[1:])):
            return None
        return path

    def plan(self, level, action, vision_target=None):
        if vision_target is None:

            print("Drawer planning mode: Ground Truth")

        else:

            print("Drawer planning mode: Vision")

            print(

                "Vision handle position:",

                vision_target.position

            )

            print(

                "Vision estimated opening (mm):",

                vision_target.opening_mm

            )

        if level not in LEVELS:
            raise ValueError(f"Unknown drawer: {level}")
        snapshot = self.data.qpos.copy()
        current_q = snapshot[self.qpos_ids].copy()
        checker = _TransferChecker(self, snapshot, level)
        if not checker.is_valid(current_q):
            raise DrawerPlanningError(f"Invalid current configuration: {checker.last_collision}")
        waypoints, start, end = self.generate_waypoints(level, action, snapshot, vision_target=vision_target)
        rng = np.random.default_rng(self.seed)
        # Keep original opening candidate order, use the actual q first on close.
        seeds = [self.home_q, self.observation_q]
        seeds += [rng.uniform(self.lower, self.upper) for _ in range(20)]
        if action == "close":
            seeds.insert(0, current_q)
        else:
            seeds.append(current_q)
        best = None
        for i, seed in enumerate(seeds):
            path, metrics = self.solve_local_path(snapshot, level, waypoints, seed)
            print(f"Candidate {i+1}: {metrics['passed']}/{len(waypoints)}")
            if best is None or metrics["passed"] >= best["passed"]:
                best = metrics
            if path is None:
                continue
            transfer = self.plan_transfer(snapshot, level, current_q, path[0])
            if transfer is None:
                print("Local trajectory valid; global connection failed")
                continue
            print(f"Planning success: True; local={len(path)}, transfer={len(transfer)}")
            return DrawerPlan(level, action, start, end, waypoints, path, transfer, metrics)
        raise DrawerPlanningError(f"No connected drawer trajectory; best={best}")

    def validate_local(self, plan):
        """After transfer: recheck all local geometry against the live scene."""
        snapshot = self.data.qpos.copy()
        start_q = snapshot[self.qpos_ids].copy()
        current_d = float(snapshot[self.drawer_qpos_ids[plan.level]])
        if abs(current_d - plan.start_displacement) > 0.002:
            return False, "Drawer moved >2 mm during transfer"
        valid, collision = self.check_segment(
            snapshot, plan.level, start_q, plan.joint_path[0],
            current_d, plan.start_displacement, False)
        if not valid:
            return False, collision
        for i, (wp, q) in enumerate(zip(plan.waypoints, plan.joint_path)):
            scene = self.get_scene_qpos(snapshot, plan.level, wp["drawer"])
            valid, collision = self.check_collision(scene, q, plan.level, wp["allow_contact"])
            if not valid:
                return False, collision
            if i:
                prev = plan.waypoints[i-1]
                valid, collision = self.check_segment(
                    snapshot, plan.level, plan.joint_path[i-1], q,
                    prev["drawer"], wp["drawer"],
                    prev["allow_contact"] or wp["allow_contact"])
                if not valid:
                    return False, collision
        return True, None
