import numpy as np
import cv2


# ==========================================
# Camera workspace calibration
# Unit: meter
# ==========================================

TABLE_SURFACE_Z = 0.100

WORKSPACE_X_RANGE = [0.22, 0.88]

WORKSPACE_Y_RANGE = [0.04, 0.43]

MIN_BOOK_HEIGHT = 0.010

MAX_BOOK_HEIGHT = 0.035

MIN_COMPONENT_PIXELS = 80


# ==========================================
# Known book size prototypes
# Unit: meter
# ==========================================

BOOK_SIZE_PROTOTYPES = {

    "small": np.array([

        0.100,

        0.055,

        0.018

    ]),

    "medium": np.array([

        0.125,

        0.065,

        0.021

    ]),

    "large": np.array([

        0.150,

        0.075,

        0.024

    ])
}


class BookPerception:

    def __init__(self, camera):

        self.camera = camera

        self.table_z = TABLE_SURFACE_Z

        self.intrinsics = (

            camera.get_intrinsics()
        )

        self.fx = self.intrinsics[0, 0]

        self.fy = self.intrinsics[1, 1]

        self.cx = self.intrinsics[0, 2]

        self.cy = self.intrinsics[1, 2]

        # ==========================================
    # 1. Depth image to world point cloud
    # ==========================================

    def depth_to_world(self, depth):

        height, width = depth.shape

        v, u = np.indices(

            (height, width),

            dtype=np.float64
        )

        x = (

            (u - self.cx)

            * depth

            / self.fx
        )

        y = (

            (v - self.cy)

            * depth

            / self.fy
        )

        z = depth

        # Convert OpenCV-style camera coordinates
        # to MuJoCo camera coordinates.

        camera_points = np.stack(

            [

                x,

                -y,

                -z

            ],

            axis=-1
        )

        camera_position, camera_rotation = (

            self.camera.get_extrinsics()
        )

        world_points = (

            camera_points

            @ camera_rotation.T

            + camera_position
        )

        return world_points

        # ==========================================
    # 2. Segment books using height above table
    # ==========================================

    def segment_books(self, depth, world_points):

        x = world_points[:, :, 0]

        y = world_points[:, :, 1]

        z = world_points[:, :, 2]

        height_above_table = (

            z - self.table_z
        )

        valid_depth = (

            np.isfinite(depth)

            & (depth > 0.0)
        )

        workspace_mask = (

            (x >= WORKSPACE_X_RANGE[0])

            & (x <= WORKSPACE_X_RANGE[1])

            & (y >= WORKSPACE_Y_RANGE[0])

            & (y <= WORKSPACE_Y_RANGE[1])
        )

        height_mask = (

            (height_above_table >= MIN_BOOK_HEIGHT)

            & (height_above_table <= MAX_BOOK_HEIGHT)
        )

        mask = (

            valid_depth

            & workspace_mask

            & height_mask
        ).astype(np.uint8)

        return mask

        # ==========================================
    # 3. Classify book using measured dimensions
    # ==========================================

    def classify_book(

        self,

        length,

        width,

        thickness
    ):

        measured = np.array([

            length,

            width,

            thickness
        ])

        # Normalization scales for different axes.

        scales = np.array([

            0.010,

            0.008,

            0.004
        ])

        scores = {}

        for book_type, prototype in (

            BOOK_SIZE_PROTOTYPES.items()

        ):

            error = (

                measured - prototype
            )

            score = float(

                np.linalg.norm(

                    error / scales
                )
            )

            scores[book_type] = score

        book_type = min(

            scores,

            key=scores.get
        )

        reference = BOOK_SIZE_PROTOTYPES[

            book_type
        ]

        absolute_error = np.abs(

            measured - reference
        )

        feasible = bool(

            absolute_error[0] <= 0.010

            and absolute_error[1] <= 0.008

            and absolute_error[2] <= 0.004
        )

        if not feasible:

            return None, scores

        return book_type, scores

        # ==========================================
    # 4. Estimate book geometry and pose
    # ==========================================
    def estimate_component(self, points):

        xy_points = points[:, :2].astype(np.float32)

        # Fit a rotated bounding rectangle.

        rect = cv2.minAreaRect(xy_points)

        corners = cv2.boxPoints(rect)

        center_xy = np.asarray(
            rect[0],
            dtype=float
        )

        # Calculate rectangle edge vectors.

        edges = (
            np.roll(corners, -1, axis=0)
            - corners
        )

        edge_lengths = np.linalg.norm(
            edges,
            axis=1
        )

        longest_edge_id = int(
            np.argmax(edge_lengths)
        )

        length = float(np.max(edge_lengths))

        width = float(np.min(edge_lengths))

        # Estimate the book's long-axis orientation.

        long_direction = edges[longest_edge_id]

        yaw = np.arctan2(
            long_direction[1],
            long_direction[0]
        )

        # Normalize yaw to [-90, 90) degrees.

        yaw = (
            (yaw + np.pi / 2)
            % np.pi
            - np.pi / 2
        )

        # Estimate the top surface height.

        top_z = float(
            np.median(points[:, 2])
        )

        thickness = top_z - self.table_z

        # Estimate the geometric center.

        center_z = (
            self.table_z + thickness / 2.0
        )

        position = np.array([
            center_xy[0],
            center_xy[1],
            center_z
        ])

        # Classify using measured dimensions.

        book_type, scores = self.classify_book(
            length,
            width,
            thickness
        )

        if book_type is None:

            return None

        return {

            "type": book_type,

            "drawer": {
                "small": "top",
                "medium": "middle",
                "large": "bottom"
            }[book_type],

            "position": position,

            "yaw": float(yaw),

            "yaw_deg": float(np.rad2deg(yaw)),

            "length": length,

            "width": width,

            "thickness": thickness,

            "top_z": top_z,

            "classification_scores": scores
        }
    
        # ==========================================
    # 5. Complete RGB-D book detection
    # ==========================================

    def detect(self, rgb, depth):

        world_points = (

            self.depth_to_world(depth)
        )

        mask = self.segment_books(

            depth,

            world_points
        )

        num_labels, labels, stats, centroids = (

            cv2.connectedComponentsWithStats(

                mask,

                connectivity=8
            )
        )

        detections = []

        annotated = cv2.cvtColor(

            rgb,

            cv2.COLOR_RGB2BGR
        )

        for label in range(1, num_labels):

            area = stats[

                label,

                cv2.CC_STAT_AREA
            ]

            if area < MIN_COMPONENT_PIXELS:

                continue

            component_mask = (

                labels == label
            )

            points = (

                world_points[component_mask]
            )

            detection = (

                self.estimate_component(

                    points
                )
            )

            if detection is None:

                continue

            detection["pixel_area"] = int(

                area
            )

            detections.append(detection)

            # ==================================
            # Draw detection result
            # ==================================

            contours, _ = cv2.findContours(

                component_mask.astype(np.uint8),

                cv2.RETR_EXTERNAL,

                cv2.CHAIN_APPROX_SIMPLE
            )

            cv2.drawContours(

                annotated,

                contours,

                -1,

                (0, 255, 0),

                2
            )

            u, v = centroids[label]

            u = int(u)

            v = int(v)

            text = (

                f"{detection['type']} "

                f"{detection['length'] * 1000:.0f}mm"

            )

            cv2.putText(

                annotated,

                text,

                (max(0, u - 40), max(15, v - 10)),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                (0, 255, 0),

                1
            )

            cv2.circle(

                annotated,

                (u, v),

                3,

                (0, 0, 255),

                -1
            )

        # Sort detections spatially.

        detections.sort(

            key=lambda item: item["position"][0]
        )

        return detections, annotated, mask

    