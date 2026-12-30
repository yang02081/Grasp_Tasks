from pathlib import Path

import numpy as np
import cv2

from camera import RGBDCamera

from book_perception import BookPerception

from drawer_perception import DrawerPerception

from book_vision_target import BookVisionTarget

from drawer_vision_target import DrawerVisionTarget


# ==========================================
# 1. Configuration
# ==========================================

BOOK_TYPES = [

    "small",

    "medium",

    "large"

]

DRAWER_LEVELS = [

    "top",

    "middle",

    "bottom"

]

CAMERA_WIDTH = 640

CAMERA_HEIGHT = 480


class SortingVisionError(RuntimeError):

    pass


# ==========================================
# 2. Dual-camera vision manager
# ==========================================

class SortingVision:

    def __init__(

        self,

        model,

        data,

        output_dir=None

    ):

        self.model = model

        self.data = data

        self.output_dir = (

            Path(output_dir)

            if output_dir is not None

            else None

        )

        if self.output_dir is not None:

            self.output_dir.mkdir(

                parents=True,

                exist_ok=True

            )

        # Closed visual reference positions.
        # These are obtained from the side camera.

        self.closed_references = {}

        self.observation_count = 0

    # ======================================
    # 3. Save observations
    # ======================================

    def save_observation(

        self,

        name,

        rgb,

        annotated,

        mask,

        depth

    ):

        self.observation_count += 1

        if self.output_dir is None:

            return

        folder = (

            self.output_dir

            / (

                f"{self.observation_count:03d}"

                f"_{name}"

            )

        )

        folder.mkdir(

            parents=True,

            exist_ok=True

        )

        bgr = cv2.cvtColor(

            rgb,

            cv2.COLOR_RGB2BGR

        )

        cv2.imwrite(

            str(folder / "rgb.png"),

            bgr

        )

        cv2.imwrite(

            str(folder / "detections.png"),

            annotated

        )

        mask_image = (

            (np.asarray(mask) > 0)

            .astype(np.uint8)

            * 255

        )

        cv2.imwrite(

            str(folder / "segmentation.png"),

            mask_image

        )

        np.save(

            folder / "depth.npy",

            depth

        )

        print(

            "Observation saved:",

            folder

        )

    # ======================================
    # 4. Observe books
    # ======================================

    def observe_books(

        self,

        observation_name="books"

    ):

        print("\n===== OVERHEAD OBSERVATION =====")

        camera = RGBDCamera(

            self.model,

            self.data,

            camera_name="overhead_camera",

            width=CAMERA_WIDTH,

            height=CAMERA_HEIGHT

        )

        try:

            rgb, depth = camera.capture()

            perception = BookPerception(

                camera

            )

            detections, annotated, mask = (

                perception.detect(

                    rgb,

                    depth

                )

            )

            self.save_observation(

                observation_name,

                rgb,

                annotated,

                mask,

                depth

            )

            print(

                "Detected books:",

                len(detections)

            )

            return detections

        finally:

            camera.close()

    # ======================================
    # 5. Observe drawer handles
    # ======================================

    def observe_drawers(

        self,

        observation_name="drawers"

    ):

        print("\n===== SIDE CAMERA OBSERVATION =====")

        camera = RGBDCamera(

            self.model,

            self.data,

            camera_name="side_camera",

            width=CAMERA_WIDTH,

            height=CAMERA_HEIGHT

        )

        try:

            rgb, depth = camera.capture()

            perception = DrawerPerception(

                camera

            )

            detections, annotated, mask = (

                perception.detect(

                    rgb,

                    depth

                )

            )

            self.save_observation(

                observation_name,

                rgb,

                annotated,

                mask,

                depth

            )

            print(

                "Detected drawer handles:",

                len(detections)

            )

            return detections

        finally:

            camera.close()

    # ======================================
    # 6. Initialize closed drawer references
    # ======================================

    def initialize_closed_references(self):

        print("\n===== DRAWER VISUAL CALIBRATION =====")

        detections = self.observe_drawers(

            observation_name="initial_closed_drawers"

        )

        references = {}

        for level in DRAWER_LEVELS:

            candidates = [

                item

                for item in detections

                if item["level"] == level

            ]

            if len(candidates) != 1:

                raise SortingVisionError(

                    f"Cannot initialize "

                    f"{level} drawer reference"

                )

            position = np.asarray(

                candidates[0]["position"],

                dtype=float

            ).copy()

            if (

                position.shape != (3,)

                or not np.all(np.isfinite(position))

            ):

                raise SortingVisionError(

                    f"Invalid reference for {level}"

                )

            references[level] = position

        self.closed_references = references

        for level, position in references.items():

            print(

                f"{level} reference:",

                position

            )

        return {

            key: value.copy()

            for key, value in references.items()

        }

    # ======================================
    # 7. Obtain current visual book target
    # ======================================

    def get_book_target(

        self,

        book_type,

        observation_name=None

    ):

        if book_type not in BOOK_TYPES:

            raise ValueError(

                f"Unknown book type: {book_type}"

            )

        if observation_name is None:

            observation_name = (

                f"target_book_{book_type}"

            )

        detections = self.observe_books(

            observation_name=observation_name

        )

        candidates = [

            item

            for item in detections

            if item["type"] == book_type

        ]

        if len(candidates) != 1:

            raise SortingVisionError(

                f"Expected one {book_type} book, "

                f"found {len(candidates)}"

            )

        target = BookVisionTarget(

            candidates[0]

        )

        target.print_information()

        return target

    # ======================================
    # 8. Obtain current visual drawer target
    # ======================================

    def get_drawer_target(

        self,

        level,

        observation_name=None

    ):

        if level not in DRAWER_LEVELS:

            raise ValueError(

                f"Unknown drawer level: {level}"

            )

        if level not in self.closed_references:

            raise SortingVisionError(

                f"Closed reference not initialized "

                f"for {level}"

            )

        if observation_name is None:

            observation_name = (

                f"target_drawer_{level}"

            )

        detections = self.observe_drawers(

            observation_name=observation_name

        )

        candidates = [

            item

            for item in detections

            if item["level"] == level

        ]

        if len(candidates) != 1:

            raise SortingVisionError(

                f"Expected one handle for {level}, "

                f"found {len(candidates)}"

            )

        target = DrawerVisionTarget(

            candidates[0],

            self.closed_references[level]

        )

        target.print_information()

        return target

    # ======================================
    # 9. Visual drawer state verification
    # ======================================

    def verify_drawer_state(

        self,

        level,

        expected_state,

        travel=0.190

    ):

        if expected_state not in (

            "open",

            "closed"

        ):

            raise ValueError(

                f"Unknown state: {expected_state}"

            )

        target = self.get_drawer_target(

            level,

            observation_name=(

                f"verify_{level}_{expected_state}"

            )

        )

        # Small negative estimates are permitted
        # because of perception uncertainty.

        valid_range = bool(

            -0.005

            <= target.opening

            <= travel + 0.005

        )

        if expected_state == "closed":

            success = (

                valid_range

                and abs(target.opening) <= 0.005

            )

        else:

            success = (

                valid_range

                and target.opening >= travel - 0.010

            )

        result = {

            "level": level,

            "expected_state": expected_state,

            "estimated_opening_mm":
                target.opening_mm,

            "handle_position":
                target.position.tolist(),

            "success":
                bool(success)

        }

        print("\n===== VISUAL STATE VERIFICATION =====")

        for key, value in result.items():

            print(f"{key}: {value}")

        return result