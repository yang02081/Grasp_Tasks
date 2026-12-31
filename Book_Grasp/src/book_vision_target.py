import numpy as np


BOOK_NAME_MAP = {

    "small": "book_small",

    "medium": "book_medium",

    "large": "book_large"

}


BOOK_DRAWER_MAP = {

    "small": "top",

    "medium": "middle",

    "large": "bottom"

}


class BookVisionTarget:

    def __init__(self, detection):

        # ==================================
        # 1. Vision classification
        # ==================================

        self.book_type = detection["type"]

        if self.book_type not in BOOK_NAME_MAP:

            raise ValueError(
                f"Unknown book type: {self.book_type}"
            )

        self.book_name = BOOK_NAME_MAP[
            self.book_type
        ]

        self.drawer = BOOK_DRAWER_MAP[
            self.book_type
        ]

        # ==================================
        # 2. Vision position
        # ==================================

        self.position = np.asarray(

            detection["position"],

            dtype=float

        ).copy()

        # ==================================
        # 3. Vision orientation
        # ==================================

        self.yaw = float(
            detection["yaw"]
        )

        self.yaw_deg = np.rad2deg(
            self.yaw
        )

        # ==================================
        # 4. Estimated book dimensions
        # ==================================

        self.length = float(
            detection["length"]
        )

        self.width = float(
            detection["width"]
        )

        self.thickness = float(
            detection["thickness"]
        )

        self.size = np.array([

            self.length,

            self.width,

            self.thickness

        ])

        # ==================================
        # 5. Validate detection
        # ==================================

        if self.position.shape != (3,):

            raise ValueError(
                "Invalid vision position"
            )

        if not np.all(
            np.isfinite(self.position)
        ):

            raise ValueError(
                "Non-finite vision position"
            )

        if not np.isfinite(self.yaw):

            raise ValueError(
                "Invalid vision yaw"
            )

        if (
            not np.all(np.isfinite(self.size))
            or np.any(self.size <= 0)
        ):

            raise ValueError(
                "Invalid book dimensions"
            )

    # ======================================
    # 6. Estimated book rotation matrix
    # ======================================

    def get_book_rotation(self):

        c = np.cos(self.yaw)

        s = np.sin(self.yaw)

        rotation = np.array([

            [c, -s, 0.0],

            [s,  c, 0.0],

            [0.0, 0.0, 1.0]

        ])

        return rotation

    # ======================================
    # 7. Vision information
    # ======================================

    def print_information(self):

        print("\n===== VISION TARGET =====")

        print("Book type:", self.book_type)

        print("Book name:", self.book_name)

        print("Target drawer:", self.drawer)

        print(
            "Estimated position:",
            self.position
        )

        print(
            "Estimated yaw (deg):",
            self.yaw_deg
        )

        print(
            "Estimated size (mm):",
            self.size * 1000
        )

        print(
            "Estimated book rotation:"
        )

        print(
            self.get_book_rotation()
        )