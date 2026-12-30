import mujoco


# =========================
# 场景参数
# =========================

TABLE_HEIGHT = 0.10

APPLE_RADIUS = 0.03
APPLE_POSITION = [0.45, 0.10, 0.132]

BIN_POSITION = [0.45, -0.20]

BIN_WIDTH = 0.18
BIN_LENGTH = 0.18
BIN_WALL_HEIGHT = 0.05
BIN_WALL_THICKNESS = 0.005
BIN_BOTTOM_THICKNESS = 0.01

from fruit_models import (
    add_apple as create_apple,
    add_orange,
    add_banana
)

from bin_models import (
    add_bin as create_bin
)

def add_table(spec):

    """
    添加固定工作台
    """

    spec.worldbody.add_geom(
        name="work_table",
        type=mujoco.mjtGeom.mjGEOM_BOX,

        # MuJoCo中box的size为半尺寸
        size=[0.35, 0.525, 0.05],

        # 工作台顶部高度为0.10m
        pos=[0.55, -0.075, 0.05],

        rgba=[0.65, 0.48, 0.30, 1.0],

        friction=[0.8, 0.005, 0.0001],

        contype=1,
        conaffinity=1
    )


def add_apple(spec):

    """
    添加一个可自由运动的苹果
    """

    apple = spec.worldbody.add_body(
        name="apple_0",
        pos=APPLE_POSITION,

        # 苹果不进行重力补偿
        gravcomp=0
    )

    # 添加自由关节
    apple.add_freejoint(
        name="apple_0_joint"
    )

    # 苹果碰撞及视觉几何
    apple.add_geom(
        name="apple_0_geom",

        type=mujoco.mjtGeom.mjGEOM_SPHERE,

        size=[APPLE_RADIUS, 0, 0],

        mass=0.12,

        rgba=[0.85, 0.06, 0.04, 1.0],

        friction=[2, 0.005, 0.0001], #滑动 扭转 滚动

        condim=4,

        contype=1,
        conaffinity=1
    )

    # 苹果顶部的装饰性果梗
    apple.add_geom(
        name="apple_0_stem",

        type=mujoco.mjtGeom.mjGEOM_CAPSULE,

        size=[0.0025, 0.005, 0],

        pos=[0, 0, APPLE_RADIUS + 0.003],

        rgba=[0.28, 0.15, 0.05, 1],

        mass=0.001,

        # 果梗只用于显示
        contype=0,
        conaffinity=0
    )


def add_bin(spec):

    """
    使用底板和四个侧壁创建收纳框
    """

    x, y = BIN_POSITION

    half_width = BIN_WIDTH / 2
    half_length = BIN_LENGTH / 2

    wall_half_height = BIN_WALL_HEIGHT / 2
    wall_half_thickness = BIN_WALL_THICKNESS / 2

    bottom_half_thickness = BIN_BOTTOM_THICKNESS / 2

    wall_z = (
        TABLE_HEIGHT
        + BIN_BOTTOM_THICKNESS
        + wall_half_height
    )

    color = [0.70, 0.20, 0.18, 1]

    # 收纳框底板
    spec.worldbody.add_geom(
        name="apple_bin_bottom",

        type=mujoco.mjtGeom.mjGEOM_BOX,

        size=[
            half_length,
            half_width,
            bottom_half_thickness
        ],

        pos=[
            x,
            y,
            TABLE_HEIGHT + bottom_half_thickness
        ],

        rgba=color,

        friction=[0.8, 0.005, 0.0001]
    )

    # 左右侧壁
    for sign, name in [
        (-1, "left"),
        (1, "right")
    ]:

        spec.worldbody.add_geom(
            name=f"apple_bin_{name}",

            type=mujoco.mjtGeom.mjGEOM_BOX,

            size=[
                half_length,
                wall_half_thickness,
                wall_half_height
            ],

            pos=[
                x,
                y + sign * (
                    half_width - wall_half_thickness
                ),
                wall_z
            ],

            rgba=color
        )

    # 前后侧壁
    for sign, name in [
        (-1, "front"),
        (1, "back")
    ]:

        spec.worldbody.add_geom(
            name=f"apple_bin_{name}",

            type=mujoco.mjtGeom.mjGEOM_BOX,

            size=[
                wall_half_thickness,
                half_width,
                wall_half_height
            ],

            pos=[
                x + sign * (
                    half_length - wall_half_thickness
                ),
                y,
                wall_z
            ],

            rgba=color
        )

    # 放置目标参考点
    spec.worldbody.add_site(
        name="apple_bin_target",

        pos=[
            x,
            y,
            TABLE_HEIGHT
            + BIN_BOTTOM_THICKNESS
            + APPLE_RADIUS
        ],

        size=[0.008, 0, 0],

        rgba=[0, 1, 0, 0.7]
    )


def add_task1_scene(spec):

    """
    构建任务一的最小测试场景
    """

    add_table(spec)

    add_apple(spec)

    add_bin(spec)


FRUIT_BIN_MAP = {
    "apple": [0.35, -0.23],
    "orange": [0.55, -0.23],
    "banana": [0.75, -0.23]
}

def add_3_fruit_scene(spec):

    add_table(spec)

    # Apple
    create_apple(
        spec,
        name="apple_0",
        position=[0.38, 0.15, 0.135],
        scale=1.0
    )

    # Orange
    add_orange(
        spec,
        name="orange_0",
        position=[0.55, 0.15, 0.13],
        scale=1.0
    )

    # Banana
    add_banana(
        spec,
        name="banana_0",
        position=[0.55, 0.0, 0.118],
        scale=1.0,
        yaw=0.0
    )

    # Apple Bin
    create_bin(
        spec,
        name="apple_bin",
        position=FRUIT_BIN_MAP["apple"],
        color=[0.70, 0.20, 0.18, 1]
    )

    # Orange Bin
    create_bin(
        spec,
        name="orange_bin",
        position=FRUIT_BIN_MAP["orange"],
        color=[0.90, 0.45, 0.10, 1]
    )

    # Banana Bin
    create_bin(
        spec,
        name="banana_bin",
        position=FRUIT_BIN_MAP["banana"],
        color=[0.80, 0.75, 0.15, 1]
    )

RANDOM_BIN_MAP = {
    "apple": [0.31, -0.45],
    "orange": [0.53, -0.45],
    "banana": [0.75, -0.45]
}

def add_random_fruit_scene(spec, fruits):

    add_table(spec)

    # =====================
    # 添加随机水果
    # =====================

    for fruit in fruits:

        fruit_type = fruit["type"]

        kwargs = {
            "name": fruit["name"],
            "position": fruit["position"],
            "scale": fruit["scale"],
            "yaw": fruit["yaw"]
        }

        if fruit_type == "apple":

            create_apple(spec, **kwargs)

        elif fruit_type == "orange":

            add_orange(spec, **kwargs)

        elif fruit_type == "banana":

            add_banana(spec, **kwargs)

    # =====================
    # 添加收纳框
    # =====================

    create_bin(
        spec,
        name="apple_bin",
        position=RANDOM_BIN_MAP["apple"],
        length=0.20,
        width=0.28,
        color=[0.70, 0.20, 0.18, 1]
    )

    create_bin(
        spec,
        name="orange_bin",
        position=RANDOM_BIN_MAP["orange"],
        length=0.20,
        width=0.28,
        color=[0.90, 0.45, 0.10, 1]
    )

    create_bin(
        spec,
        name="banana_bin",
        position=RANDOM_BIN_MAP["banana"],
        length=0.20,
        width=0.28,
        color=[0.80, 0.75, 0.15, 1]
    )

    add_camera(spec)

def add_camera(spec):
    
    spec.worldbody.add_camera(
        name="overhead_camera",

        # 桌面上方
        pos=[0.55, -0.075, 1.25],

        # 相机朝向世界坐标系-Z方向
        quat=[1, 0, 0, 0],

        # 垂直视场角
        fovy=60
    )