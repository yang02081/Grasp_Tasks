import numpy as np
import mujoco

from book_descent_planner import BookDescentPlanner

from payload_collision_checker import (
    PayloadCollisionChecker
)

from book_grasp_planner import (
    is_robot_body
)

from rrt_connect import RRTConnect


GLOBAL_CLEARANCE = 0.005


class TransportCollisionChecker(PayloadCollisionChecker):

    def __init__(
        self,
        robot,
        book_controller,
        book_name,
        clearance=GLOBAL_CLEARANCE
    ):

        super().__init__(
            robot,
            book_controller,
            book_name
        )

        self.clearance = float(clearance)

        if self.clearance < 0:

            raise ValueError(
                "Clearance must be nonnegative"
            )

        self.clearance_pairs = []

        robot_and_payload_geoms = []

        cabinet_geoms = []

        # Identify fixed cabinet body.

        cabinet_id = self.model.body(
            "drawer_cabinet"
        ).id

        for i in range(self.model.ngeom):

            body_id = int(
                self.model.geom_bodyid[i]
            )

            body_name = (
                self.model.body(body_id).name or ""
            )

            # Ignore non-collidable visual meshes.

            if (
                self.model.geom_contype[i] == 0
                and
                self.model.geom_conaffinity[i] == 0
            ):

                continue

            if (
                is_robot_body(body_name)
                or
                body_id == self.book_body_id
            ):

                robot_and_payload_geoms.append(i)

            elif body_id == cabinet_id:

                cabinet_geoms.append(i)

        # Check robot AND payload against cabinet.

        for g1 in robot_and_payload_geoms:

            for g2 in cabinet_geoms:

                compatible = bool(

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

        print(
            "Global clearance pairs:",
            len(self.clearance_pairs)
        )

        print(
            "Required cabinet clearance (mm):",
            self.clearance * 1000
        )

    # ======================================
    # Additional geometric clearance check
    # ======================================

    def check_clearance(self):

        if self.clearance == 0:

            return True

        fromto = np.zeros(6)

        for g1, g2 in self.clearance_pairs:

            distance = mujoco.mj_geomDistance(
                self.model,
                self.test_data,
                g1,
                g2,
                self.clearance,
                fromto
            )

            if distance < self.clearance:

                self.last_collision = {

                    "category": "insufficient_clearance",

                    "geom1": self.model.geom(g1).name,

                    "geom2": self.model.geom(g2).name,

                    "distance_mm":
                        float(distance * 1000),

                    "required_clearance_mm":
                        self.clearance * 1000
                }

                return False

        return True

    # ======================================
    # Override configuration validity
    # ======================================

    def is_valid(self, q):

        # Existing robot + payload collision check.

        if not super().is_valid(q):

            return False

        # Additional cabinet clearance.

        return self.check_clearance()

class BookTransportPlanner:

    def __init__(
        self,
        robot,
        book_controller,
        placement_planner
    ):

        self.robot = robot

        self.model = robot.model

        self.data = robot.data

        self.book_controller = book_controller

        self.placement_planner = placement_planner

        self.ik = book_controller.ik

        self.rng = np.random.default_rng(42)

        # Loaded descent planner
        
        self.descent_planner = BookDescentPlanner(

            robot,

            book_controller
        )

    # ======================================
    # 1. Generate IK initial seeds
    # ======================================

    def generate_seeds(self, current_q):

        seeds = [

            current_q.copy(),

            self.ik.home_q.copy(),

            self.ik.observation_q.copy()

        ]

        for _ in range(10):

            seeds.append(

                self.rng.uniform(
                    self.ik.lower,
                    self.ik.upper
                )
            )

        return seeds

    # ======================================
    # 2. Search endpoint IK solutions
    # ======================================

    def find_goal_solutions(
        self,
        candidate,
        checker,
        snapshot,
        seeds
    ):

        target_position = candidate[
            "tcp_preplace_position"
        ]

        target_rotation = candidate[
            "tcp_preplace_rotation"
        ]

        solutions = []

        for seed in seeds:

            success, q, pe, re = (

                self.ik.solve_ik(

                    target_position,

                    target_rotation,

                    snapshot,

                    seed
                )
            )

            if not success:

                continue

            if not checker.is_valid(q):

                print(
                    "Loaded IK rejected:",
                    checker.last_collision
                )

                continue

            # ==========================================
            # Verify complete loaded descent
            # ==========================================

            descent_check = self.descent_planner.check_from_goal(

                candidate["book_name"],

                q,

                candidate,

                checker=self.descent_checker
            )

            if not descent_check["success"]:

                print(

                    "Descent candidate rejected:",

                    descent_check["reason"]
                )

                print(

                    "Passed descent waypoints:",

                    descent_check["passed"]
                )

                print(

                    "Collision:",

                    descent_check.get("collision")
                )

                continue


            print(

                "Descent candidate accepted:",

                f"{descent_check['passed']}/"

                f"{descent_check['waypoints']}"
            )

            # Avoid duplicate IK solutions.

            duplicate = any(

                np.max(
                    np.abs(q - item["q"])
                ) < np.deg2rad(2.0)

                for item in solutions
            )

            if duplicate:

                continue

            solutions.append({

                "q": q.copy(),

                "position_error_mm": float(pe),

                "rotation_error_deg": float(re)

            })

        return solutions

    # ======================================
    # 3. Validate complete path
    # ======================================

    def validate_path(
        self,
        checker,
        path,
        start,
        goal
    ):

        if path is None or len(path) == 0:

            return None

        path = [

            np.asarray(q, dtype=float).copy()

            for q in path
        ]

        if not np.allclose(
            path[0],
            start,
            atol=1e-6,
            rtol=0
        ):

            path.insert(0, start.copy())

        if not np.allclose(
            path[-1],
            goal,
            atol=1e-6,
            rtol=0
        ):

            path.append(goal.copy())

        for i in range(len(path) - 1):

            if not checker.edge_valid(

                path[i],

                path[i + 1]

            ):

                print(

                    "Path validation failed:",

                    checker.last_collision

                )

                return None

        return path

    # ======================================
    # 4. Global loaded path planning
    # ======================================

    def plan(self, book_name):

        if (

            self.book_controller.get_held_book()

            != book_name

        ):

            raise RuntimeError(

                "Target book is not held"

            )

        self.descent_checker = PayloadCollisionChecker(

            self.robot,

            self.book_controller,

            book_name
        )

        checker = TransportCollisionChecker(

            self.robot,

            self.book_controller,

            book_name,

            clearance=GLOBAL_CLEARANCE

        )

        current_q = (

            self.robot.get_joint_positions()

        )

        if not checker.is_valid(current_q):

            raise RuntimeError(

                "Invalid loaded start configuration: "

                f"{checker.last_collision}"

            )

        candidates = (

            self.placement_planner

            .generate_candidates(book_name)

        )

        snapshot = self.data.qpos.copy()

        seeds = self.generate_seeds(current_q)

        joint_limits = np.column_stack([

            checker.lower,

            checker.upper

        ])

        print("\n===== LOADED TRANSPORT PLANNING =====")

        for i, candidate in enumerate(candidates):

            print("\n" + "=" * 50)

            print("Placement candidate:", i + 1)

            print(
                "Orientation:",
                candidate["orientation"]
            )

            print("Yaw:", candidate["yaw_deg"])

            solutions = self.find_goal_solutions(

                candidate,

                checker,

                snapshot,

                seeds

            )

            print(

                "Collision-free loaded IK solutions:",

                len(solutions)

            )

            # Prefer smaller joint-space motion.

            solutions.sort(

                key=lambda item:

                    np.linalg.norm(

                        item["q"] - current_q

                    )
            )

            # First try direct connections.

            for solution in solutions:

                goal_q = solution["q"]

                if checker.edge_valid(

                    current_q,

                    goal_q

                ):

                    print(

                        "Direct loaded path is valid"

                    )

                    return {

                        "success": True,

                        "method": "direct",

                        "candidate": candidate,

                        "path": [

                            current_q.copy(),

                            goal_q.copy()

                        ],

                        "checker": checker,

                        "ik_result": solution

                    }

            # Otherwise use RRT-Connect.

            for solution in solutions:

                goal_q = solution["q"]

                print(

                    "Searching loaded RRT path"

                )

                rrt = RRTConnect(

                    checker,

                    joint_limits,

                    step_size=0.15,

                    max_iterations=2000

                )

                path = rrt.plan(

                    current_q,

                    goal_q

                )

                path = self.validate_path(

                    checker,

                    path,

                    current_q,

                    goal_q

                )

                if path is None:

                    continue

                print(

                    "Loaded RRT planning success: True"

                )

                print("Path nodes:", len(path))

                print(

                    "Y offset (mm):",

                    candidate.get("y_offset_mm", 0.0)
                )

                print(

                    "Y clearance (mm):",

                    candidate["y_clearance_mm"]
                )
                
                return {

                    "success": True,

                    "method": "RRT-Connect",

                    "candidate": candidate,

                    "path": path,

                    "checker": checker,

                    "ik_result": solution

                }

        raise RuntimeError(

            "No collision-free loaded transport path found"

        )