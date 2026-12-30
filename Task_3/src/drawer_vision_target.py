import numpy as np


DRAWER_LEVELS = [

    "top",

    "middle",

    "bottom"

]


class DrawerVisionTarget:

    def __init__(

        self,

        detection,

        closed_reference_position

    ):

        # ==================================
        # 1. Drawer classification
        # ==================================

        self.level = detection["level"]

        if self.level not in DRAWER_LEVELS:

            raise ValueError(

                f"Unknown drawer level: "

                f"{self.level}"

            )

        self.drawer_name = (

            f"{self.level}_drawer"

        )

        self.handle_name = (

            f"{self.level}_drawer_handle"

        )

        # ==================================
        # 2. Estimated handle position
        # ==================================

        self.position = np.asarray(

            detection["position"],

            dtype=float

        ).copy()

        # ==================================
        # 3. Closed visual reference
        # ==================================

        self.closed_position = np.asarray(

            closed_reference_position,

            dtype=float

        ).copy()

        # ==================================
        # 4. Validate visual measurements
        # ==================================

        if self.position.shape != (3,):

            raise ValueError(

                "Invalid handle position"

            )

        if self.closed_position.shape != (3,):

            raise ValueError(

                "Invalid closed reference position"

            )

        if not np.all(

            np.isfinite(self.position)

        ):

            raise ValueError(

                "Non-finite handle position"

            )

        if not np.all(

            np.isfinite(self.closed_position)

        ):

            raise ValueError(

                "Non-finite closed reference"

            )

        # ==================================
        # 5. Estimated drawer opening
        # ==================================

        self.displacement = (

            self.position

            - self.closed_position

        )

        self.opening = float(

            self.displacement[1]

        )

        self.opening_mm = (

            self.opening * 1000

        )

        # ==================================
        # 6. Known geometry and motion axes
        # ==================================

        self.handle_axis = np.array([

            1.0,

            0.0,

            0.0

        ])

        self.slide_axis = np.array([

            0.0,

            1.0,

            0.0

        ])

        # ==================================
        # 7. Detection quality information
        # ==================================

        self.point_count = int(

            detection.get(

                "point_count",

                0

            )

        )

        self.visible_length = float(

            detection.get(

                "visible_length",

                0.0

            )

        )

        self.visible_height = float(

            detection.get(

                "visible_height",

                0.0

            )

        )

    # ======================================
    # 8. Predict handle position at another
    #    drawer opening
    # ======================================

    def get_handle_position_at_opening(

        self,

        target_opening

    ):

        if not np.isfinite(target_opening):

            raise ValueError(

                "Invalid target opening"

            )

        target_opening = float(

            target_opening

        )

        displacement = (

            target_opening

            - self.opening

        )

        position = (

            self.position

            + displacement

            * self.slide_axis

        )

        return position

    # ======================================
    # 9. Print visual target information
    # ======================================

    def print_information(self):

        print("\n===== DRAWER VISION TARGET =====")

        print("Drawer level:", self.level)

        print("Drawer body:", self.drawer_name)

        print("Handle name:", self.handle_name)

        print(

            "Estimated handle position:",

            self.position

        )

        print(

            "Closed visual reference:",

            self.closed_position

        )

        print(

            "Estimated opening (mm):",

            self.opening_mm

        )

        print(

            "Slide direction:",

            self.slide_axis

        )

        print(

            "Handle long axis:",

            self.handle_axis

        )

        print(

            "Handle point count:",

            self.point_count

        )

        print(

            "Visible handle length (mm):",

            self.visible_length * 1000

        )

        print(

            "Visible handle height (mm):",

            self.visible_height * 1000

        )