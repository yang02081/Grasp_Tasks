import numpy as np
import mujoco


# ==========================================
# 1. 柜体参数
# ==========================================

CABINET_CONFIG = {
    "width": 0.220,
    "depth": 0.240,
    "height": 0.300,
    "wall_thickness": 0.010,

    "divider_thickness": 0.010
}


# ==========================================
# 2. 抽屉参数
# ==========================================

DRAWER_CONFIG = {
    "width": 0.194,
    "depth": 0.210,
    "height": 0.055,
    "wall_thickness": 0.005,

    "travel": 0.190,

    "mass": 0.350,

    "damping": 2.0,
    "frictionloss": 0.8
}


# ==========================================
# 3. 三层抽屉中心高度
# 相对于柜体底部
# ==========================================

DRAWER_LEVELS = {

    "top": 0.245,

    "middle": 0.145,

    "bottom": 0.045
}


# ==========================================
# 4. 书本与抽屉对应关系
# ==========================================

BOOK_DRAWER_MAP = {

    "small": "top",

    "medium": "middle",

    "large": "bottom"
}


# ==========================================
# 5. 添加长方体几何模型
# ==========================================

def add_box(
    body,
    name,
    position,
    size,
    color,
    mass=0.0,
    friction=None
):

    if friction is None:

        friction = [
            1.0,
            0.005,
            0.0001
        ]

    return body.add_geom(

        name=name,

        type=mujoco.mjtGeom.mjGEOM_BOX,

        pos=position,

        size=size,

        rgba=color,

        mass=mass,

        friction=friction,

        condim=4,

        contype=1,

        conaffinity=1
    )


# ==========================================
# 6. 创建固定柜体
# ==========================================

def add_cabinet_frame(
    spec,
    position
):

    width = CABINET_CONFIG["width"]

    depth = CABINET_CONFIG["depth"]

    height = CABINET_CONFIG["height"]

    t = CABINET_CONFIG["wall_thickness"]

    color = [
        0.32,
        0.36,
        0.42,
        1.0
    ]

    cabinet = spec.worldbody.add_body(

        name="drawer_cabinet",

        pos=np.asarray(
            position,
            dtype=float
        )
    )

    # 左侧板

    add_box(
        cabinet,
        "cabinet_left_wall",
        [-width / 2 + t / 2, 0, height / 2],
        [t / 2, depth / 2, height / 2],
        color
    )

    # 右侧板

    add_box(
        cabinet,
        "cabinet_right_wall",
        [width / 2 - t / 2, 0, height / 2],
        [t / 2, depth / 2, height / 2],
        color
    )

    # 后板

    add_box(
        cabinet,
        "cabinet_back_wall",
        [0, -depth / 2 + t / 2, height / 2],
        [
            width / 2 - t,
            t / 2,
            height / 2
        ],
        color
    )

    # 底板

    add_box(
        cabinet,
        "cabinet_bottom",
        [0, 0, t / 2],
        [
            width / 2 - t,
            depth / 2,
            t / 2
        ],
        color
    )

    # 顶板

    add_box(
        cabinet,
        "cabinet_top",
        [0, 0, height - t / 2],
        [
            width / 2 - t,
            depth / 2,
            t / 2
        ],
        color
    )

    # ==========================================
    # Horizontal drawer dividers
    # ==========================================

    divider_thickness = (
        CABINET_CONFIG["divider_thickness"]
    )

    inner_width = (
        CABINET_CONFIG["width"]
        - 2 * CABINET_CONFIG["wall_thickness"]
    )

    divider_positions = {

        "upper": (
            DRAWER_LEVELS["top"]
            + DRAWER_LEVELS["middle"]
        ) / 2,

        "lower": (
            DRAWER_LEVELS["middle"]
            + DRAWER_LEVELS["bottom"]
        ) / 2

    }

    for name, z in divider_positions.items():

        cabinet.add_geom(

            name=f"cabinet_divider_{name}",

            type=mujoco.mjtGeom.mjGEOM_BOX,

            pos=[
                0.0,
                -0.0025,
                z
            ],

            size=[
                inner_width / 2,
                0.1075,
                divider_thickness / 2
            ],

            rgba=[0.35, 0.35, 0.35, 1.0],

            friction=[1.0, 0.005, 0.0001],

            condim=4,

            contype=1,

            conaffinity=1

        )

    return cabinet


# ==========================================
# 7. 创建单个抽屉
# ==========================================

def add_drawer(
    cabinet,
    level
):

    if level not in DRAWER_LEVELS:

        raise ValueError(
            f"Unknown drawer level: {level}"
        )

    name = f"{level}_drawer"

    width = DRAWER_CONFIG["width"]

    depth = DRAWER_CONFIG["depth"]

    height = DRAWER_CONFIG["height"]

    t = DRAWER_CONFIG["wall_thickness"]

    center_z = DRAWER_LEVELS[level]

    colors = {

        "top": [0.45, 0.62, 0.82, 1.0],

        "middle": [0.45, 0.72, 0.52, 1.0],

        "bottom": [0.80, 0.48, 0.40, 1.0]
    }

    color = colors[level]

    handle_color = [
        0.18,
        0.18,
        0.20,
        1.0
    ]

    # ======================================
    # A. 抽屉刚体
    # ======================================

    drawer = cabinet.add_body(

        name=name,

        pos=[
            0.0,
            0.0,
            center_z
        ],

        gravcomp=0.0
    )

    # ======================================
    # B. 被动滑动关节
    # ======================================

    drawer.add_joint(

        name=f"{name}_slide",

        type=mujoco.mjtJoint.mjJNT_SLIDE,

        axis=[0, 1, 0],

        limited=True,

        range=[
            0.0,
            DRAWER_CONFIG["travel"]
        ],

        damping=DRAWER_CONFIG["damping"],

        frictionloss=(
            DRAWER_CONFIG["frictionloss"]
        )
    )

    # ======================================
    # C. 抽屉底板
    # ======================================

    add_box(

        drawer,

        f"{name}_bottom",

        [
            0,
            0,
            -height / 2 + t / 2
        ],

        [
            width / 2,
            depth / 2,
            t / 2
        ],

        color,

        mass=0.140
    )

    # ======================================
    # D. 左侧挡板
    # ======================================

    add_box(

        drawer,

        f"{name}_left_wall",

        [
            -width / 2 + t / 2,
            0,
            t / 2
        ],

        [
            t / 2,
            depth / 2,
            (height - t) / 2
        ],

        color,

        mass=0.035
    )

    # ======================================
    # E. 右侧挡板
    # ======================================

    add_box(

        drawer,

        f"{name}_right_wall",

        [
            width / 2 - t / 2,
            0,
            t / 2
        ],

        [
            t / 2,
            depth / 2,
            (height - t) / 2
        ],

        color,

        mass=0.035
    )

    # ======================================
    # F. 后挡板
    # ======================================

    add_box(

        drawer,

        f"{name}_back_wall",

        [
            0,
            -depth / 2 + t / 2,
            t / 2
        ],

        [
            width / 2 - t,
            t / 2,
            (height - t) / 2
        ],

        color,

        mass=0.035
    )

    # ======================================
    # G. 前挡板
    # ======================================

    add_box(

        drawer,

        f"{name}_front_panel",

        [
            0,
            depth / 2 - t / 2,
            t / 2
        ],

        [
            width / 2 - t,
            t / 2,
            (height - t) / 2
        ],

        color,

        mass=0.055
    )

    # ======================================
    # H. 把手连接支架
    # ======================================

    handle_y = depth / 2 + 0.030

    for side, x in [

        ("left", -0.032),

        ("right", 0.032)

    ]:

        add_box(

            drawer,

            f"{name}_handle_support_{side}",

            [
                x,
                depth / 2 + 0.015,
                0
            ],

            [
                0.005,
                0.015,
                0.008
            ],

            handle_color,

            mass=0.010
        )

    # ======================================
    # I. 把手主体
    # ======================================

    add_box(

        drawer,

        f"{name}_handle",

        [
            0,
            handle_y,
            0
        ],

        [
            0.0375,
            0.008,
            0.008
        ],

        handle_color,

        mass=0.030,

        friction=[
            2.0,
            0.005,
            0.0001
        ]
    )

    # ======================================
    # J. 把手中心参考点
    # ======================================

    drawer.add_site(

        name=f"{name}_handle_site",

        pos=[
            0,
            handle_y,
            0
        ],

        size=[0.004],

        rgba=[1, 0, 0, 1]
    )

    # ======================================
    # K. 书本放置参考点
    # ======================================

    drawer.add_site(

        name=f"{name}_placement_site",

        pos=[
            0,
            0,
            -height / 2 + t
        ],

        size=[0.004],

        rgba=[0, 1, 0, 1]
    )

    return drawer


# ==========================================
# 8. 创建完整三层抽屉柜
# ==========================================

def add_drawer_cabinet(

    spec,

    position=(0.55, -0.43, 0.115)

):

    cabinet = add_cabinet_frame(

        spec,

        position
    )

    for level in [

        "bottom",

        "middle",

        "top"

    ]:

        add_drawer(

            cabinet,

            level
        )

    return cabinet