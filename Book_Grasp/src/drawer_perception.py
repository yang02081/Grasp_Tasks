import numpy as np
import cv2

from book_perception import BookPerception


# ==========================================
# 1. Handle geometry configuration
# ==========================================

HANDLE_LENGTH = 0.075

HANDLE_DEPTH = 0.016

HANDLE_HEIGHT = 0.016


# ==========================================
# 2. Workspace configuration
# ==========================================

X_RANGE = [0.485, 0.615]

Y_RANGE = [-0.340, -0.070]


# Expected layer heights.
# These are approximate workspace priors.

DRAWER_Z_RANGES = {

    "top": [0.320, 0.400],

    "middle": [0.220, 0.300],

    "bottom": [0.130, 0.210]

}


# ==========================================
# 3. Detection thresholds
# ==========================================

MIN_HANDLE_POINTS = 12

MIN_HANDLE_LENGTH = 0.040

MAX_HANDLE_LENGTH = 0.090

MIN_HANDLE_HEIGHT = 0.005

MAX_HANDLE_HEIGHT = 0.025

FRONT_SURFACE_TOLERANCE = 0.0035

Y_SEARCH_STEP = 0.002


# ==========================================
# 4. Drawer perception
# ==========================================

class DrawerPerception:

    def __init__(self, camera):

        self.camera = camera

        # Reuse the verified RGB-D
        # back-projection algorithm.

        self.projector = BookPerception(
            camera
        )

    # ======================================
    # 5. Extract layer point cloud
    # ======================================

    def segment_layer(

        self,

        depth,

        world_points,

        level

    ):

        z_min, z_max = (
            DRAWER_Z_RANGES[level]
        )

        x = world_points[:, :, 0]

        y = world_points[:, :, 1]

        z = world_points[:, :, 2]

        mask = (

            np.isfinite(depth)

            & (depth > 0)

            & np.all(

                np.isfinite(world_points),

                axis=2

            )

            & (x >= X_RANGE[0])

            & (x <= X_RANGE[1])

            & (y >= Y_RANGE[0])

            & (y <= Y_RANGE[1])

            & (z >= z_min)

            & (z <= z_max)

        )

        return mask

    # ======================================
    # 6. Fit handle candidate
    # ======================================

    def fit_handle_candidate(

        self,

        points

    ):

        if len(points) < MIN_HANDLE_POINTS:

            return None

        x_min, x_max = np.percentile(

            points[:, 0],

            [2, 98]

        )

        z_min, z_max = np.percentile(

            points[:, 2],

            [2, 98]

        )

        length = x_max - x_min

        height = z_max - z_min

        # Reject candidates with
        # incompatible geometry.

        if not (

            MIN_HANDLE_LENGTH

            <= length

            <= MAX_HANDLE_LENGTH

        ):

            return None

        if not (

            MIN_HANDLE_HEIGHT

            <= height

            <= MAX_HANDLE_HEIGHT

        ):

            return None

        x_center = (

            x_min + x_max

        ) / 2

        z_center = (

            z_min + z_max

        ) / 2

        # Estimate front face position.

        front_y = float(

            np.median(points[:, 1])

        )

        # Convert front surface to
        # handle geometric center.

        y_center = (

            front_y

            - HANDLE_DEPTH / 2

        )

        position = np.array([

            x_center,

            y_center,

            z_center

        ])

        return {

            "position": position,

            "front_y": front_y,

            "visible_length": float(length),

            "visible_height": float(height),

            "point_count": int(len(points))

        }

    # ======================================
    # 7. Find handle front surface
    # ======================================

    def detect_layer_handle(

        self,

        depth,

        world_points,

        level

    ):

        layer_mask = self.segment_layer(

            depth,

            world_points,

            level

        )

        layer_points = (

            world_points[layer_mask]

        )

        print("\n===== HANDLE DETECTION =====")

        print("Drawer level:", level)

        print("Layer points:", len(layer_points))

        if len(layer_points) < MIN_HANDLE_POINTS:

            print("Rejected: insufficient points")

            return None, None

        # Search from the foremost surface
        # toward the rear of the cabinet.

        search_start = float(

            np.max(layer_points[:, 1])

        )

        search_end = float(

            np.min(layer_points[:, 1])

        )

        search_values = np.arange(

            search_start,

            search_end - Y_SEARCH_STEP,

            -Y_SEARCH_STEP

        )

        for candidate_y in search_values:

            candidate_mask = (

                layer_mask

                & (

                    np.abs(

                        world_points[:, :, 1]

                        - candidate_y

                    )

                    <= FRONT_SURFACE_TOLERANCE

                )

            )

            candidate_points = (

                world_points[candidate_mask]

            )

            candidate = (
                self.fit_handle_candidate(
                    candidate_points
                )
            )

            if candidate is None:

                continue

            candidate["level"] = level

            candidate["handle_name"] = (

                f"{level}_drawer_handle"

            )

            print("Handle detected: True")

            print(

                "Estimated position:",

                candidate["position"]

            )

            print(

                "Visible length (mm):",

                candidate["visible_length"] * 1000

            )

            print(

                "Visible height (mm):",

                candidate["visible_height"] * 1000

            )

            print(

                "Handle points:",

                candidate["point_count"]

            )

            return candidate, candidate_mask

        print("Handle detected: False")

        return None, None

    # ======================================
    # 8. Complete detection pipeline
    # ======================================

    def detect(self, rgb, depth):

        world_points = (

            self.projector.depth_to_world(

                depth

            )

        )

        annotated = cv2.cvtColor(

            rgb,

            cv2.COLOR_RGB2BGR

        )

        segmentation = np.zeros(

            depth.shape,

            dtype=np.uint8

        )

        detections = []

        colors = {

            "top": (255, 100, 0),

            "middle": (0, 220, 0),

            "bottom": (0, 100, 255)

        }

        for level in [

            "top",

            "middle",

            "bottom"

        ]:

            detection, mask = (
                self.detect_layer_handle(

                    depth,

                    world_points,

                    level

                )
            )

            if detection is None:

                continue

            detections.append(detection)

            segmentation[mask] = 255

            rows, cols = np.where(mask)

            x_min = int(cols.min())

            x_max = int(cols.max())

            y_min = int(rows.min())

            y_max = int(rows.max())

            color = colors[level]

            cv2.rectangle(

                annotated,

                (x_min, y_min),

                (x_max, y_max),

                color,

                2

            )

            cv2.putText(

                annotated,

                level.upper(),

                (x_min, max(15, y_min - 8)),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                color,

                2

            )

        print("\n===== DETECTION SUMMARY =====")

        print(

            "Detected handles:",

            len(detections)

        )

        return (

            detections,

            annotated,

            segmentation

        )