import cv2
import numpy as np


class FruitPerception:

    def __init__(self, camera):

        self.camera = camera

        self.table_height = 0.10

        # 水果区域的世界坐标范围
        self.x_range = (0.20, 0.90)
        self.y_range = (-0.12, 0.45)

        # 物体相对于桌面的高度范围
        self.min_height = 0.004
        self.max_height = 0.085

        # 最小轮廓面积
        self.min_area = 30

        # HSV颜色阈值
        self.hsv_ranges = {

            "apple": [
                ([0, 100, 50], [9, 255, 255]),
                ([170, 100, 50], [179, 255, 255])
            ],

            "orange": [
                ([10, 120, 60], [24, 255, 255])
            ],

            "banana": [
                ([25, 100, 80], [40, 255, 255])
            ]
        }

        # OpenCV使用BGR颜色格式
        self.colors = {
            "apple": (0, 0, 255),
            "orange": (0, 165, 255),
            "banana": (0, 255, 255)
        }

    def depth_to_world(self, depth):

        """
        将整张深度图转换为世界坐标系点云
        """

        height, width = depth.shape

        u, v = np.meshgrid(
            np.arange(width),
            np.arange(height)
        )

        x = (
            (u - self.camera.cx)
            * depth
            / self.camera.fx
        )

        y = (
            -(v - self.camera.cy)
            * depth
            / self.camera.fy
        )

        z = -depth

        camera_points = np.stack(
            [x, y, z],
            axis=-1
        )

        camera_position, camera_rotation = (
            self.camera.get_extrinsics()
        )

        world_points = (
            camera_points @ camera_rotation.T
            + camera_position
        )

        return world_points

    def create_workspace_mask(self, points):

        """
        根据世界坐标及物体高度过滤背景
        """

        x = points[:, :, 0]
        y = points[:, :, 1]
        z = points[:, :, 2]

        object_height = z - self.table_height

        valid = (
            np.isfinite(points).all(axis=-1)
            &
            (x >= self.x_range[0])
            &
            (x <= self.x_range[1])
            &
            (y >= self.y_range[0])
            &
            (y <= self.y_range[1])
            &
            (object_height >= self.min_height)
            &
            (object_height <= self.max_height)
        )

        return valid.astype(np.uint8) * 255

    def create_color_mask(
        self,
        hsv,
        fruit_type
    ):

        mask = np.zeros(
            hsv.shape[:2],
            dtype=np.uint8
        )

        for lower, upper in (
            self.hsv_ranges[fruit_type]
        ):

            partial_mask = cv2.inRange(
                hsv,
                np.array(lower, dtype=np.uint8),
                np.array(upper, dtype=np.uint8)
            )

            mask = cv2.bitwise_or(
                mask,
                partial_mask
            )

        return mask

    def estimate_banana_pose(self, points):

        """
        使用世界坐标系XY点云估计香蕉长轴
        """

        xy = points[:, :2]

        center = np.mean(xy, axis=0)

        centered = xy - center

        covariance = np.cov(
            centered.T
        )

        eigenvalues, eigenvectors = (
            np.linalg.eigh(covariance)
        )

        # 最大特征值对应长轴
        long_axis = eigenvectors[:, -1]

        yaw = np.arctan2(
            long_axis[1],
            long_axis[0]
        )

        # 香蕉长轴具有180度方向对称性
        yaw = (
            (yaw + np.pi / 2)
            % np.pi
            - np.pi / 2
        )

        # 香蕉中部的候选抓取点
        projection = centered @ long_axis

        midpoint = (
            np.min(projection)
            + np.max(projection)
        ) / 2

        length = np.ptp(projection)

        middle_mask = (
            np.abs(projection - midpoint)
            < max(0.15 * length, 0.005)
        )

        middle_points = points[middle_mask]

        if len(middle_points) < 5:
            middle_points = points

        grasp_xy = np.median(
            middle_points[:, :2],
            axis=0
        )

        # 根据顶部高度估计香蕉截面中心
        top_z = np.percentile(
            middle_points[:, 2],
            95
        )

        center_z = (
            self.table_height
            + (top_z - self.table_height) / 2
        )

        position = np.array([
            grasp_xy[0],
            grasp_xy[1],
            center_z
        ])

        return position, yaw

    def estimate_round_fruit_pose(
        self,
        points
    ):

        """
        估计苹果和橙子的几何中心
        """

        xy_min = np.percentile(
            points[:, :2],
            2,
            axis=0
        )

        xy_max = np.percentile(
            points[:, :2],
            98,
            axis=0
        )

        center_xy = (
            xy_min + xy_max
        ) / 2

        # 避免将果梗或单个异常点作为最高点
        top_z = np.percentile(
            points[:, 2],
            98
        )

        object_height = (
            top_z - self.table_height
        )

        center_z = (
            self.table_height
            + object_height / 2
        )

        position = np.array([
            center_xy[0],
            center_xy[1],
            center_z
        ])

        diameter = np.max(
            xy_max - xy_min
        )

        return position, diameter

    def detect(self, rgb, depth):

        """
        输入RGB和深度图
        输出水果检测结果及可视化图像
        """

        hsv = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2HSV
        )

        annotated = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2BGR
        )

        # 生成三维点云
        world_points = self.depth_to_world(
            depth
        )

        # ROI和深度过滤
        workspace_mask = (
            self.create_workspace_mask(
                world_points
            )
        )

        detections = []

        masks = {
            "workspace": workspace_mask
        }

        kernel = np.ones(
            (3, 3),
            dtype=np.uint8
        )

        for fruit_type in [
            "apple",
            "orange",
            "banana"
        ]:

            color_mask = (
                self.create_color_mask(
                    hsv,
                    fruit_type
                )
            )

            mask = cv2.bitwise_and(
                color_mask,
                workspace_mask
            )

            # 去除孤立噪声
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                kernel
            )

            # 填补小面积颜色缺失
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                kernel
            )

            mask = cv2.bitwise_and(
                mask,
                workspace_mask
            )

            masks[fruit_type] = mask

            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:

                area = cv2.contourArea(
                    contour
                )

                if area < self.min_area:
                    continue

                contour_mask = np.zeros(
                    mask.shape,
                    dtype=np.uint8
                )

                cv2.drawContours(
                    contour_mask,
                    [contour],
                    -1,
                    255,
                    thickness=-1
                )

                valid_pixels = (
                    (contour_mask > 0)
                    &
                    (workspace_mask > 0)
                )

                points = world_points[
                    valid_pixels
                ]

                if len(points) < 20:
                    continue

                if fruit_type == "banana":

                    position, yaw = (
                        self.estimate_banana_pose(
                            points
                        )
                    )

                    diameter = None

                else:

                    position, diameter = (
                        self.estimate_round_fruit_pose(
                            points
                        )
                    )

                    yaw = 0.0

                detection = {

                    "detection_id": len(detections),

                    "type": fruit_type,

                    "position": position,

                    "yaw": float(yaw),

                    "diameter": diameter,

                    "area": float(area)
                }

                detections.append(
                    detection
                )

                # 绘制检测框
                x, y, w, h = (
                    cv2.boundingRect(contour)
                )

                color = self.colors[
                    fruit_type
                ]

                cv2.rectangle(
                    annotated,
                    (x, y),
                    (x + w, y + h),
                    color,
                    2
                )

                cv2.putText(
                    annotated,
                    fruit_type,
                    (x, max(12, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    1
                )

        return detections, annotated, masks