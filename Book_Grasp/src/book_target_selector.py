import numpy as np


# ==========================================
# Book target selection error
# ==========================================

class TargetSelectionError(RuntimeError):

    pass


# ==========================================
# Autonomous book target selector
# ==========================================

class BookTargetSelector:

    BOOK_NAMES = (
        "book_small",
        "book_medium",
        "book_large"
    )

    def __init__(
        self,
        strategy="nearest",
        closed_drawer_positions=None
    ):

        if strategy not in ["nearest", "cost"]:

            raise ValueError(
                f"Unknown selection strategy: {strategy}"
            )

        self.strategy = strategy

        self.book_drawer_map = {

            "book_small": "top",

            "book_medium": "middle",

            "book_large": "bottom"

        }

        self.drawer_travel = 0.190

        self.placement_setback = 0.115

        self.closed_drawer_positions = {}

        if strategy == "cost":

            if closed_drawer_positions is None:

                raise ValueError(
                    "Cost-based selection requires "
                    "visual drawer reference positions"
                )

            for level in [
                "top",
                "middle",
                "bottom"
            ]:

                if level not in closed_drawer_positions:

                    raise ValueError(
                        f"Missing drawer reference: {level}"
                    )

                position = np.asarray(

                    closed_drawer_positions[level],

                    dtype=float

                )

                if (
                    position.shape != (3,)
                    or not np.all(np.isfinite(position))
                ):

                    raise ValueError(
                        f"Invalid drawer reference: {level}"
                    )

                self.closed_drawer_positions[level] = (
                    position.copy()
                )

    # ======================================
    # Calculate distance-based cost
    # ======================================

    def calculate_cost(
        self,
        book_position,
        tcp_position
    ):

        book_position = np.asarray(
            book_position,
            dtype=float
        )

        tcp_position = np.asarray(
            tcp_position,
            dtype=float
        )

        if (
            book_position.shape != (3,)
            or tcp_position.shape != (3,)
        ):

            raise ValueError(
                "Positions must contain three coordinates"
            )

        if not (
            np.all(np.isfinite(book_position))
            and np.all(np.isfinite(tcp_position))
        ):

            raise ValueError(
                "Positions must be finite"
            )

        distance = float(
            np.linalg.norm(
                book_position - tcp_position
            )
        )

        return distance

    def calculate_task_cost(
        self,
        book_name,
        book_position,
        tcp_position
    ):

        level = self.book_drawer_map[
            book_name
        ]

        # ======================================
        # 1. Visual closed handle position
        # ======================================

        closed_handle = (

            self.closed_drawer_positions[level]

            .copy()

        )

        # ======================================
        # 2. Estimated opened handle position
        # ======================================

        opened_handle = (

            closed_handle

            + np.array([

                0.0,

                self.drawer_travel,

                0.0

            ])

        )

        # ======================================
        # 3. Estimated placement position
        # ======================================

        placement_position = (

            opened_handle

            + np.array([

                0.0,

                -self.placement_setback,

                0.0

            ])

        )

        # ======================================
        # 4. Multi-stage motion cost
        # ======================================

        approach_distance = self.calculate_cost(

            closed_handle,

            tcp_position

        )

        pick_distance = self.calculate_cost(

            book_position,

            opened_handle

        )

        transport_distance = self.calculate_cost(

            placement_position,

            book_position

        )

        total_cost = (

            approach_distance

            + pick_distance

            + transport_distance

        )

        cost_details = {

            "drawer": level,

            "closed_handle_position":
                closed_handle,

            "opened_handle_position":
                opened_handle,

            "estimated_placement_position":
                placement_position,

            "approach_distance_mm":
                approach_distance * 1000,

            "pick_distance_mm":
                pick_distance * 1000,

            "transport_distance_mm":
                transport_distance * 1000,

            "total_estimated_cost_mm":
                total_cost * 1000

        }

        return float(total_cost), cost_details

    # ======================================
    # Generate candidate tasks
    # ======================================

    def generate_candidates(
        self,
        detections,
        tcp_position,
        remaining_books
    ):

        remaining_books = set(
            remaining_books
        )

        if not remaining_books:

            return []

        unknown = (
            remaining_books
            - set(self.BOOK_NAMES)
        )

        if unknown:

            raise TargetSelectionError(
                f"Unknown remaining books: {unknown}"
            )

        candidates = []

        detected_names = set()

        for detection in detections:

            book_type = detection["type"]

            book_name = f"book_{book_type}"

            # 忽略已经完成分类的书本

            if book_name not in remaining_books:

                continue

            # 当前场景每种书本只有一本

            if book_name in detected_names:

                raise TargetSelectionError(
                    f"Duplicate detection: {book_name}"
                )

            position = np.asarray(
                detection["position"],
                dtype=float
            )

            # ======================================
            # Direct TCP-to-book distance
            # ======================================

            direct_distance = self.calculate_cost(

                position,

                tcp_position

            )

            # ======================================
            # Strategy-dependent selection cost
            # ======================================

            if self.strategy == "nearest":

                cost = direct_distance

                cost_details = {

                    "direct_distance_mm":
                        direct_distance * 1000

                }

            elif self.strategy == "cost":

                cost, cost_details = (

                    self.calculate_task_cost(

                        book_name,

                        position,

                        tcp_position

                    )

                )

            else:

                raise RuntimeError(
                    f"Unsupported strategy: {self.strategy}"
                )


            candidate = {

                "book_name": book_name,

                "book_type": book_type,

                "position": position.copy(),

                "cost": float(cost),

                "distance_mm":
                    direct_distance * 1000,

                "cost_mm":
                    cost * 1000,

                "cost_details":
                    cost_details

            }

            candidates.append(candidate)

            detected_names.add(book_name)

        # 为公平比较所有剩余目标，
        # 要求当前未分类书本全部被识别

        missing = (
            remaining_books
            - detected_names
        )

        if missing:

            raise TargetSelectionError(
                f"Missing book detections: {sorted(missing)}"
            )

        return candidates

    # ======================================
    # Select the next target
    # ======================================

    def select(
        self,
        detections,
        tcp_position,
        remaining_books
    ):

        candidates = self.generate_candidates(

            detections,

            tcp_position,

            remaining_books

        )

        if not candidates:

            raise TargetSelectionError(
                "No remaining book candidates"
            )

        # 距离相同时按名称排序，
        # 确保决策结果可复现

        candidates.sort(

            key=lambda item: (

                item["cost"],

                item["book_name"]

            )
        )

        selected = candidates[0]

        print("\n===== AUTONOMOUS TARGET SELECTION =====")

        print("Strategy:", self.strategy)

        print(
            "Current TCP:",
            tcp_position
        )

        print("\nCandidate targets:")

        for candidate in candidates:

            print(

                f"\nBook: {candidate['book_name']}"

            )

            print(

                "Direct distance (mm):",

                f"{candidate['distance_mm']:.3f}"

            )

            print(

                "Selection cost (mm):",

                f"{candidate['cost_mm']:.3f}"

            )

            if self.strategy == "cost":

                details = candidate["cost_details"]

                print(

                    "Approach distance (mm):",

                    f"{details['approach_distance_mm']:.3f}"

                )

                print(

                    "Pick distance (mm):",

                    f"{details['pick_distance_mm']:.3f}"

                )

                print(

                    "Transport distance (mm):",

                    f"{details['transport_distance_mm']:.3f}"

                )

        print("\nSelected target:")

        print(
            "Book:",
            selected["book_name"]
        )

        print(
            "Cost:",
            selected["cost"]
        )

        print(
            "Distance (mm):",
            selected["distance_mm"]
        )

        print(
            "Selected total cost (mm):",
            selected["cost_mm"]
        )

        return {

            "success": True,

            "strategy": self.strategy,

            "selected_book": selected["book_name"],

            "selected_position": selected["position"].copy(),

            "selected_cost": selected["cost"],

            "candidates": candidates

        }