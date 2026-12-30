import numpy as np

from scipy.spatial.transform import Rotation

from drawer_controller import DrawerController

from book_grasp_controller import BookGraspController

from book_placement_planner import (
    BookPlacementPlanner,
    BOOK_DRAWER_MAP
)

from book_transport_planner import BookTransportPlanner

from book_transport_controller import BookTransportController

from book_descent_planner import BookDescentPlanner

from book_descent_controller import BookDescentController

from book_release_controller import BookReleaseController

from loaded_drawer_controller import LoadedDrawerController

from sorting_vision import SortingVisionError

from book_target_selector import (
    BookTargetSelector,
    TargetSelectionError
)


BOOK_NAMES = [

    "book_small",

    "book_medium",

    "book_large"

]


DEFAULT_SORTING_ORDER = [

    "book_small",

    "book_medium",

    "book_large"

]


class BookSortingController:

    def __init__(

        self,

        model,

        data,

        robot,

        viewer=None

    ):

        self.model = model

        self.data = data

        self.robot = robot

        self.viewer = viewer

        # Shared drawer controller.

        self.drawer_controller = DrawerController(

            model,

            data,

            viewer=viewer,

            robot=robot
        )

        # Task state.

        self.current_book = None

        self.current_stage = "IDLE"

        self.completed_books = {}

        self.faulted = False

        self.vision = None

    def enable_vision(self, vision):

        if self.faulted:

            raise RuntimeError(

                "Cannot enable vision on faulted controller"

            )

        if vision.model is not self.model:

            raise RuntimeError(

                "Vision model does not match sorting model"

            )

        if vision.data is not self.data:

            raise RuntimeError(

                "Vision data does not match sorting data"

            )

        if self.completed_books:

            raise RuntimeError(

                "Initialize visual references "

                "before starting sorting"

            )

        if not all(

            self.drawer_controller.is_closed(level)

            for level in [

                "top",

                "middle",

                "bottom"

            ]

        ):

            raise RuntimeError(

                "All drawers must be closed "

                "before visual initialization"

            )

        # Initialize visual references only once.

        references = (

            vision.initialize_closed_references()

        )

        self.vision = vision

        print("\n===== SORTING VISION ENABLED =====")

        for level, position in references.items():

            print(

                "Closed reference:",

                level,

                position

            )

        return references

    # ==========================================
    # Execute and record one task stage
    # ==========================================

    def run_stage(

        self,

        stage,

        operation,

        report,

        result_key,

        excluded_keys=None

    ):

        self.current_stage = stage

        print("\n" + "=" * 60)

        print("Current book:", self.current_book)

        print("Current stage:", stage)

        print("=" * 60)

        result = operation()

        if excluded_keys is None:

            excluded_keys = []

        report[result_key] = {

            key: value

            for key, value in result.items()

            if key not in excluded_keys
        }

        if not result["success"]:

            raise RuntimeError(

                f"{stage} failed for "

                f"{self.current_book}"
            )

        # Check previously sorted books after
        # completing each operation stage.

        self.verify_completed_books()

        print(f"{stage}: PASS")

        return result

        # ==========================================
    # Register successfully sorted book
    # ==========================================

    def register_completed_book(

        self,

        book_name,

        level,

        loaded_drawer_controller

    ):

        position, rotation = (

            loaded_drawer_controller.get_relative_pose(

                self.data
            )
        )

        self.completed_books[book_name] = {

            "drawer": level,

            "controller":

                loaded_drawer_controller,

            "reference_position":

                position.copy(),

            "reference_rotation":

                rotation.copy()
        }

        # ==========================================
    # Verify previously sorted books
    # ==========================================

    def verify_completed_books(self):

        verification_results = {}

        for book_name, record in (

            self.completed_books.items()

        ):

            level = record["drawer"]

            controller = record["controller"]

            position, rotation = (

                controller.get_relative_pose(

                    self.data
                )
            )

            displacement = float(

                np.linalg.norm(

                    position

                    - record["reference_position"]

                ) * 1000.0
            )

            rotation_error = float(

                np.rad2deg(

                    Rotation.from_matrix(

                        rotation

                        @ record["reference_rotation"].T

                    ).magnitude()
                )
            )

            metrics = (

                controller.get_book_metrics(

                    self.data
                )
            )

            support = controller.get_support()

            collision = (

                controller.check_book_collision(

                    self.data,

                    include_robot=True
                )
            )

            drawer_closed = (

                self.drawer_controller.is_closed(

                    level
                )
            )

            success = bool(

                drawer_closed

                and metrics["inside_drawer"]

                and displacement <= 5.0

                and rotation_error <= 3.0

                and collision is None

                and -0.7

                <= metrics["bottom_clearance_mm"]

                <= 1.0

                and 0.8

                <= support["support_ratio"]

                <= 1.2
            )

            verification_results[book_name] = {

                "success": success,

                "drawer": level,

                "drawer_closed": drawer_closed,

                "inside_drawer":

                    metrics["inside_drawer"],

                "displacement_mm":

                    displacement,

                "rotation_error_deg":

                    rotation_error,

                "bottom_clearance_mm":

                    metrics["bottom_clearance_mm"],

                "support_ratio":

                    support["support_ratio"],

                "collision": collision
            }

            if not success:

                raise RuntimeError(

                    f"Previously sorted book "

                    f"{book_name} became invalid: "

                    f"{verification_results[book_name]}"
                )

        return verification_results

    # ==========================================
    # Sort one book
    # ==========================================

    def sort_one(self, book_name, report):

        if self.faulted:

            raise RuntimeError(

                "Sorting controller is faulted"
            )

        if book_name not in BOOK_NAMES:

            raise ValueError(

                f"Unknown book: {book_name}"
            )

        if book_name in self.completed_books:

            raise RuntimeError(

                f"{book_name} is already sorted"
            )

        self.current_book = book_name

        level = BOOK_DRAWER_MAP[book_name]

        vision_mode = (

            self.vision is not None

        )

        book_type = book_name.removeprefix(

            "book_"

        )

        print(

            "Sorting perception mode:",

            "Vision" if vision_mode else "Ground Truth"

        )

        report.update({

            "book": book_name,

            "drawer": level,

            "success": False,

            "state": "RUNNING",

            "perception_mode": (

                "Vision"

                if vision_mode

                else "Ground Truth"

            ),

            "vision_observations": {}

        })

        start_time = float(self.data.time)

        if not all(

            self.drawer_controller.is_closed(l)

            for l in ["top", "middle", "bottom"]

        ):

            raise RuntimeError(

                "All drawers must be closed "

                "before starting a new book"
            )

        try:

            # ==========================================
            # Initial visual target selection
            # ==========================================

            drawer_vision_target = None

            if vision_mode:

                report["state"] = "INITIAL_OBSERVATION"

                print("\n===== INITIAL BOOK OBSERVATION =====")

                initial_book_target = self.observe_book_with_recovery(
                    book_type=book_type,
                    level=level,
                    observation_name=f"{book_type}_initial"
                )

                if initial_book_target.book_name != book_name:

                    raise RuntimeError(

                        "Visual book identity mismatch"

                    )

                if initial_book_target.drawer != level:

                    raise RuntimeError(

                        "Visual drawer classification mismatch"

                    )

                report["vision_observations"][

                    "initial_book"

                ] = {

                    "type":

                        initial_book_target.book_type,

                    "position":

                        initial_book_target.position.tolist(),

                    "yaw_deg":

                        float(initial_book_target.yaw_deg)

                }

                # Observe the corresponding closed drawer.

                drawer_vision_target = (

                    self.vision.get_drawer_target(

                        level,

                        observation_name=(

                            f"{level}_before_open"

                        )

                    )

                )

                if abs(drawer_vision_target.opening_mm) > 5.0:

                    raise RuntimeError(

                        "Target drawer is not visually closed"

                    )

                report["vision_observations"][

                    "before_open"

                ] = {

                    "position":

                        drawer_vision_target.position.tolist(),

                    "opening_mm":

                        drawer_vision_target.opening_mm

                }
            
                
            # ==================================
            # State 1: Open target drawer
            # ==================================

            drawer_result = self.run_stage(

                stage="OPEN_DRAWER",

                operation=lambda:

                    self.drawer_controller.open_drawer(

                        level,

                        vision_target=drawer_vision_target

                    ),

                report=report,

                result_key="drawer_open"

            )

            # ==================================
            # State 2: Pick target book
            # ==================================

            book_vision_target = None

            if vision_mode:

                report["state"] = "OBSERVE_BOOK_BEFORE_PICK"

                print(

                    "\n===== POST-OPEN BOOK OBSERVATION ====="

                )

                book_vision_target = (

                    self.observe_book_with_recovery(

                        book_type,

                        level,

                        observation_name=(

                            f"{book_type}_before_pick"

                        )

                    )

                )

                if book_vision_target.book_name != book_name:

                    raise RuntimeError(

                        "Detected book does not match target"

                    )

                if book_vision_target.drawer != level:

                    raise RuntimeError(

                        "Detected book-drawer mapping mismatch"

                    )

                report["vision_observations"][

                    "before_pick"

                ] = {

                    "position":

                        book_vision_target.position.tolist(),

                    "yaw_deg":

                        float(book_vision_target.yaw_deg),

                    "estimated_size_mm":

                        (

                            book_vision_target.size * 1000

                        ).tolist()

                }

            book_controller = BookGraspController(

                self.model,

                self.data,

                viewer=self.viewer,

                robot=self.robot
            )

            pick_result = self.run_stage(

                stage="PICK_BOOK",

                operation=lambda:

                    book_controller.pick(

                        book_name,

                        vision_target=book_vision_target

                    ),

                report=report,

                result_key="pick"

            )

            # ==================================
            # Initialize placement and transport
            # ==================================

            placement_planner = (

                BookPlacementPlanner(

                    self.robot,

                    book_controller
                )
            )

            transport_planner = (

                BookTransportPlanner(

                    self.robot,

                    book_controller,

                    placement_planner
                )
            )

            transport_controller = (

                BookTransportController(

                    self.robot,

                    book_controller,

                    self.drawer_controller,

                    transport_planner
                )
            )

            # ==================================
            # State 3: Loaded transport
            # ==================================

            transport_result = self.run_stage(

                stage="TRANSPORT",

                operation=lambda:

                    transport_controller.transport(

                        book_name
                    ),

                report=report,

                result_key="transport"
            )

            # ==================================
            # State 4: Plan descent
            # ==================================

            descent_planner = (

                BookDescentPlanner(

                    self.robot,

                    book_controller
                )
            )

            descent_result = self.run_stage(

                stage="PLAN_DESCENT",

                operation=lambda:

                    descent_planner.plan(

                        book_name,

                        transport_result["candidate"]
                    ),

                report=report,

                result_key="descent_planning",

                excluded_keys=[

                    "path",

                    "candidate"
                ]
            )

            # ==================================
            # State 5: Physical descent and support
            # ==================================

            descent_controller = (

                BookDescentController(

                    self.robot,

                    book_controller
                )
            )

            support_result = self.run_stage(

                stage="SUPPORT",

                operation=lambda:

                    descent_controller.descend(

                        book_name,

                        descent_result
                    ),

                report=report,

                result_key="support"
            )

            # ==================================
            # State 6: Release and empty retreat
            # ==================================

            release_controller = (

                BookReleaseController(

                    self.robot,

                    book_controller,

                    descent_controller
                )
            )

            release_result = self.run_stage(

                stage="RELEASE",

                operation=lambda:

                    release_controller.release(

                        book_name,

                        support_result
                    ),

                report=report,

                result_key="release"
            )

            # ==========================================
            # Visual observation before loaded closing
            # ==========================================

            closing_vision_target = None

            if vision_mode:

                report["state"] = "OBSERVE_DRAWER_BEFORE_CLOSE"

                print(

                    "\n===== LOADED DRAWER OBSERVATION ====="

                )

                if book_controller.get_held_book() is not None:

                    raise RuntimeError(

                        "Cannot close drawer while holding book"

                    )

                closing_vision_target = (

                    self.vision.get_drawer_target(

                        level,

                        observation_name=(

                            f"{level}_loaded_before_close"

                        )

                    )

                )

                travel = (

                    self.drawer_controller

                    .path_planner.travel(level)

                )

                estimated_opening = (

                    closing_vision_target.opening

                )

                if not (

                    travel - 0.010

                    <= estimated_opening

                    <= travel + 0.005

                ):

                    raise RuntimeError(

                        "Target drawer is not visually open"

                    )

                report["vision_observations"][

                    "before_loaded_close"

                ] = {

                    "position":

                        closing_vision_target.position.tolist(),

                    "opening_mm":

                        closing_vision_target.opening_mm

                }

            # ==================================
            # State 7: Close loaded drawer
            # ==================================

            loaded_drawer_controller = (

                LoadedDrawerController(

                    self.robot,

                    book_controller,

                    self.drawer_controller
                )
            )

            close_result = self.run_stage(

                stage="CLOSE_DRAWER",

                operation=lambda:

                    loaded_drawer_controller.close_loaded_drawer(

                        book_name,

                        level,

                        release_result,

                        vision_target=closing_vision_target
                    ),

                report=report,

                result_key="loaded_drawer_close"
            )

            # ==================================
            # State 8: Final verification
            # ==================================

            self.current_stage = "VERIFY"

            drawer_closed = (

                self.drawer_controller.is_closed(

                    level
                )
            )

            gripper_empty = (

                book_controller.get_held_book()

                is None
            )

            inside_drawer = (

                close_result["book_inside_drawer"]
            )

            if not (

                drawer_closed

                and gripper_empty

                and inside_drawer

                and release_result["retreat_success"]

            ):

                raise RuntimeError(

                    f"Final verification failed "

                    f"for {book_name}"
                )

            # ==========================================
            # Final visual drawer verification
            # ==========================================

            if vision_mode:

                report["state"] = "VERIFY_FINAL_DRAWER_VISION"

                final_vision_result = (

                    self.run_stage(

                        stage="VERIFY_FINAL_DRAWER_VISION",

                        operation=lambda:

                            self.verify_drawer_with_recovery(

                                level,

                                expected_state="closed",

                                travel=(

                                    self.drawer_controller

                                    .path_planner.travel(level)

                                )

                            ),

                        report=report,

                        result_key="final_drawer_vision"

                    )

                )

                if not final_vision_result["success"]:

                    raise RuntimeError(

                        "Drawer final visual verification failed"

                    )
    
            # Register successfully sorted book.

            self.register_completed_book(

                book_name,

                level,

                loaded_drawer_controller
            )

            try:

                verification = (

                    self.verify_completed_books()
                )

            except Exception:

                self.completed_books.pop(

                    book_name,

                    None
                )

                raise

            report.update({

                "success": True,

                "state": "COMPLETED",

                "drawer_closed": drawer_closed,

                "gripper_empty": gripper_empty,

                "inside_drawer": inside_drawer,

                "completed_book_verification":

                    verification
            })

            self.current_stage = "COMPLETED"

            print(

                "\n===== SINGLE BOOK SORTING RESULT ====="
            )

            print("Book:", book_name)

            print("Drawer:", level)

            print("Drawer closed:", drawer_closed)

            print("Book inside drawer:", inside_drawer)

            print("Gripper empty:", gripper_empty)

            print("Sorting success: True")

            return report

        except Exception as error:

            report["success"] = False

            report["state"] = "FAILED"

            report["failure_stage"] = (

                self.current_stage
            )

            report["failure_reason"] = str(error)

            self.faulted = True

            self.robot.set_joint_positions(

                self.robot.get_joint_positions()
            )

            raise

        finally:

            report["simulation_time_s"] = float(

                self.data.time - start_time
            )

    def select_next_book(
        self,
        selector,
        cycle_index
    ):

        if self.vision is None:

            raise RuntimeError(
                "Autonomous selection requires vision"
            )

        # ======================================
        # 1. 获取尚未分类的书本
        # ======================================

        remaining_books = [

            name

            for name in BOOK_NAMES

            if name not in self.completed_books

        ]

        if not remaining_books:

            raise RuntimeError(
                "No remaining books"
            )

        print("\n===== AUTONOMOUS TASK DECISION =====")

        print("Cycle:", cycle_index)

        print(
            "Completed books:",
            list(self.completed_books)
        )

        print(
            "Remaining books:",
            remaining_books
        )

        # ======================================
        # 2. 确认当前处于安全任务切换状态
        # ======================================

        if not all(

            self.drawer_controller.is_closed(level)

            for level in ["top", "middle", "bottom"]

        ):

            raise RuntimeError(
                "All drawers must be closed "
                "before autonomous target selection"
            )

        observation_name = (
            f"decision_{cycle_index:02d}"
        )

        recovery_used = False

        initial_error = None

        # ======================================
        # 3. 第一次视觉观测与目标选择
        # ======================================

        try:

            detections = self.vision.observe_books(

                observation_name=(
                    observation_name + "_initial"
                )
            )

            tcp_position = (
                self.robot.get_tcp_position().copy()
            )

            result = selector.select(

                detections,

                tcp_position,

                remaining_books

            )

        except (
            TargetSelectionError,
            SortingVisionError
        ) as error:

            print(
                "\n===== TARGET SELECTION RECOVERY ====="
            )

            initial_error = str(error)

            print(
                "Initial selection failed:",
                initial_error
            )

            recovery_used = True

            # ==================================
            # 4. 主动移动至安全观察位姿
            # ==================================

            # 所有抽屉已经关闭，因此选择一个
            # 尚未分类书本对应的抽屉作为
            # 现有观察运动接口的参考层级。

            observation_level = (
                BOOK_DRAWER_MAP[remaining_books[0]]
            )

            print(
                "Observation reference level:",
                observation_level
            )

            self.move_to_observation_pose(

                observation_level

            )

            # 恢复动作后检查已分类书本

            if self.completed_books:

                verification = (
                    self.verify_completed_books()
                )

                if not all(

                    item["success"]

                    for item in verification.values()

                ):

                    raise RuntimeError(
                        "Previously sorted book "
                        "became unstable during recovery"
                    )

            if not all(

                self.drawer_controller.is_closed(level)

                for level in ["top", "middle", "bottom"]

            ):

                raise RuntimeError(
                    "Drawer state changed "
                    "during observation recovery"
                )

            # ==================================
            # 5. 重新视觉观测
            # ==================================

            detections = self.vision.observe_books(

                observation_name=(
                    observation_name + "_retry"
                )

            )

            tcp_position = (
                self.robot.get_tcp_position().copy()
            )

            result = selector.select(

                detections,

                tcp_position,

                remaining_books

            )

        # ======================================
        # 6. 保存决策信息
        # ======================================

        result["cycle"] = cycle_index

        result["remaining_books"] = remaining_books

        result["tcp_position"] = tcp_position.copy()

        result["recovery_used"] = recovery_used

        result["initial_error"] = initial_error

        print(
            "Autonomous target:",
            result["selected_book"]
        )

        return result

    # ==========================================
    # Sort all books in one simulation
    # ==========================================

    def sort_all(
        self,
        report,
        order=None,
        strategy="fixed"
    ):

        # ======================================
        # 1. 验证任务决策策略
        # ======================================

        if strategy not in [
            "fixed",
            "nearest",
            "cost"
        ]:

            raise ValueError(
                f"Unknown sorting strategy: {strategy}"
            )

        if self.faulted:

            raise RuntimeError(
                "Sorting controller is faulted"
            )

        if self.completed_books:

            raise RuntimeError(
                "A complete sorting task requires "
                "an initially empty completed-book list"
            )

        total_books = len(BOOK_NAMES)

        selector = None

        # ======================================
        # 2. 初始化任务策略
        # ======================================

        if strategy == "fixed":

            if order is None:

                order = DEFAULT_SORTING_ORDER.copy()

            order = list(order)

            if (
                len(order) != total_books
                or set(order) != set(BOOK_NAMES)
            ):

                raise ValueError(
                    "Sorting order must contain "
                    "all three books exactly once"
                )

            planned_order = order.copy()

        else:

            if order is not None:

                raise ValueError(
                    "Autonomous sorting does not "
                    "accept a predefined order"
                )

            if self.vision is None:

                raise RuntimeError(
                    "Autonomous sorting requires vision"
                )

            selector = BookTargetSelector(

                strategy=strategy,

                closed_drawer_positions=report.get(

                    "closed_visual_references"

                )

            )

            planned_order = []

        # ======================================
        # 3. 初始化实验报告
        # ======================================

        start_time = float(self.data.time)

        report.update({

            "selection_strategy": strategy,

            "sorting_order": planned_order.copy(),

            "executed_order": [],

            "target_decisions": [],

            "books": {},

            "task_success": False,

            "sorted_books": 0,

            "total_books": total_books

        })

        print(
            "\n===== COMPLETE BOOK SORTING TASK ====="
        )

        print("Selection strategy:", strategy)

        if strategy == "fixed":

            print(
                "Predefined sorting order:",
                planned_order
            )

        else:

            print(
                "Sorting order will be "
                "determined autonomously"
            )

        try:

            # ==================================
            # 4. Main task loop
            # ==================================

            for index in range(
                1,
                total_books + 1
            ):

                self.current_book = None

                self.current_stage = "SELECT_TARGET"

                # ------------------------------
                # A. 固定顺序模式
                # ------------------------------

                if strategy == "fixed":

                    book_name = planned_order[
                        index - 1
                    ]

                # ------------------------------
                # B. 自主目标选择模式
                # ------------------------------

                else:

                    selection = (
                        self.select_next_book(

                            selector,

                            cycle_index=index

                        )
                    )

                    book_name = selection[
                        "selected_book"
                    ]

                    report["target_decisions"].append(

                        selection

                    )

                    report["sorting_order"].append(

                        book_name

                    )

                # ------------------------------
                # C. 验证所选目标
                # ------------------------------

                if book_name in self.completed_books:

                    raise RuntimeError(
                        f"Selected book already sorted: "
                        f"{book_name}"
                    )

                self.current_book = book_name

                print("\n" + "#" * 60)

                print(
                    f"BOOK SORTING CYCLE "
                    f"{index}/{total_books}"
                )

                print(
                    "Target book:",
                    book_name
                )

                print(
                    "Target drawer:",
                    BOOK_DRAWER_MAP[book_name]
                )

                print("#" * 60)

                # ------------------------------
                # D. 执行单本书分类
                # ------------------------------

                book_report = {}

                report["books"][book_name] = (
                    book_report
                )

                report["executed_order"].append(
                    book_name
                )

                self.sort_one(

                    book_name,

                    book_report

                )

                # ------------------------------
                # E. 更新任务进度
                # ------------------------------

                report["sorted_books"] = len(

                    self.completed_books

                )

                print(
                    f"Completed: "
                    f"{report['sorted_books']}"
                    f"/{total_books}"
                )

            # ==================================
            # 5. Verify complete sorting task
            # ==================================

            self.current_stage = "FINAL_VERIFY"

            verification = (

                self.verify_completed_books()

            )

            all_drawers_closed = all(

                self.drawer_controller.is_closed(level)

                for level in [
                    "top",
                    "middle",
                    "bottom"
                ]

            )

            task_success = bool(

                len(self.completed_books)
                == total_books

                and all_drawers_closed

                and all(

                    item["success"]

                    for item in verification.values()

                )
            )

            report.update({

                "task_success": task_success,

                "all_drawers_closed":
                    all_drawers_closed,

                "final_verification":
                    verification,

                "sorted_books":
                    len(self.completed_books)

            })

            if not task_success:

                raise RuntimeError(
                    "Complete sorting verification failed"
                )

            self.current_book = None

            self.current_stage = "COMPLETED"

            print("\n===== TASK DECISION SUMMARY =====")

            print(
                "Selection strategy:",
                strategy
            )

            print(
                "Final sorting order:",
                report["sorting_order"]
            )

            return report

        # ======================================
        # 6. Failure handling
        # ======================================

        except Exception as error:

            report["task_success"] = False

            report["failure_book"] = (
                self.current_book
            )

            report["failure_stage"] = (
                self.current_stage
            )

            report["failure_reason"] = str(error)

            report["sorted_books"] = len(

                self.completed_books

            )

            self.faulted = True

            raise

        # ======================================
        # 7. Save simulation time
        # ======================================

        finally:

            report["task_simulation_time_s"] = float(

                self.data.time - start_time

            )

    def move_to_observation_pose(self, level):

        result = (

            self.drawer_controller.move_to_observation_pose(

                level

            )

        )

        if not result["success"]:

            raise RuntimeError(

                "Observation pose motion failed"

            )

        return result

    def observe_book_with_recovery(

        self,

        book_type,

        level,

        observation_name

    ):

        if self.vision is None:

            raise RuntimeError(

                "Vision manager is not enabled"

            )

        # ======================================
        # Primary observation
        # ======================================

        try:

            print(

                "\n===== PRIMARY BOOK OBSERVATION ====="

            )

            return self.vision.get_book_target(

                book_type,

                observation_name=observation_name

            )

        except SortingVisionError as exc:

            print(

                "\n===== OBSERVATION RECOVERY ====="

            )

            print(

                "Primary observation failed:",

                str(exc)

            )

        # ======================================
        # Move to safe observation pose
        # ======================================

        motion_result = (

            self.move_to_observation_pose(level)

        )

        if not motion_result["success"]:

            raise RuntimeError(

                "Cannot recover visual observation"

            )

        # ======================================
        # Second observation
        # ======================================

        print(

            "\n===== RETRY BOOK OBSERVATION ====="

        )

        target = self.vision.get_book_target(

            book_type,

            observation_name=(

                observation_name + "_retry"

            )

        )

        print("Visual observation recovered: True")

        return target

    def verify_drawer_with_recovery(
        self,
        level,
        expected_state="closed",
        travel=0.190
    ):

        print("\n===== DRAWER VISUAL VERIFICATION =====")

        print("Drawer:", level)

        print("Expected state:", expected_state)

        # ==========================================
        # A. First visual verification
        # ==========================================

        try:

            first_result = (
                self.vision.verify_drawer_state(
                    level,
                    expected_state=expected_state,
                    travel=travel
                )
            )

        except SortingVisionError as error:

            first_result = {
                "success": False,
                "reason": str(error)
            }

        # 如果第一次验证成功，无需移动机械臂

        if first_result["success"]:

            first_result["recovery_used"] = False

            return first_result

        print("\n===== DRAWER VISION RECOVERY =====")

        print(
            "Initial verification failed:",
            first_result
        )

        # ==========================================
        # B. Physical state safety check
        # ==========================================

        if expected_state == "closed":

            if not self.drawer_controller.is_closed(level):

                raise RuntimeError(
                    f"Drawer {level} is physically "
                    f"not closed"
                )

        elif expected_state == "open":

            if not self.drawer_controller.is_open(level):

                raise RuntimeError(
                    f"Drawer {level} is physically "
                    f"not open"
                )

        else:

            raise ValueError(
                f"Unknown expected state: "
                f"{expected_state}"
            )

        # ==========================================
        # C. Active observation recovery
        # ==========================================

        print(
            "Moving robot to observation pose"
        )

        self.move_to_observation_pose(level)

        # ==========================================
        # D. Second visual verification
        # ==========================================

        print(
            "\nRetrying drawer visual verification"
        )

        try:

            retry_result = (
                self.vision.verify_drawer_state(
                    level,
                    expected_state=expected_state,
                    travel=travel
                )
            )

        except SortingVisionError as error:

            retry_result = {
                "success": False,
                "reason": str(error)
            }

        retry_result["recovery_used"] = True

        retry_result["initial_verification"] = (
            first_result
        )

        print(
            "Drawer vision recovery success:",
            retry_result["success"]
        )

        return retry_result