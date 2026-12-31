import numpy as np
import mujoco


# ==========================================
# 书本尺寸定义
# 单位：m、kg
# ==========================================

BOOK_CONFIGS = {

    "small": {
        "length": 0.100,
        "width": 0.055,
        "thickness": 0.018,
        "mass": 0.080,
        "color": [0.12, 0.35, 0.85, 1.0]
    },

    "medium": {
        "length": 0.125,
        "width": 0.065,
        "thickness": 0.021,
        "mass": 0.120,
        "color": [0.12, 0.65, 0.25, 1.0]
    },

    "large": {
        "length": 0.150,
        "width": 0.075,
        "thickness": 0.024,
        "mass": 0.180,
        "color": [0.80, 0.15, 0.12, 1.0]
    }
}


# ==========================================
# Yaw转换为MuJoCo四元数
# ==========================================

def yaw_to_quaternion(yaw):

    return np.array([

        np.cos(yaw / 2.0),

        0.0,

        0.0,

        np.sin(yaw / 2.0)

    ])


# ==========================================
# 获取书本封面面积
# ==========================================

def get_book_area(book_type):

    config = BOOK_CONFIGS[book_type]

    return (
        config["length"]
        * config["width"]
    )


# ==========================================
# 创建单本书
# ==========================================

def add_book(

    spec,

    name,

    book_type,

    position,

    yaw=0.0

):

    if book_type not in BOOK_CONFIGS:

        raise ValueError(
            f"Unknown book type: {book_type}"
        )

    config = BOOK_CONFIGS[book_type]

    length = config["length"]

    width = config["width"]

    thickness = config["thickness"]

    mass = config["mass"]

    color = config["color"]

    # MuJoCo box geom的size是半尺寸

    half_length = length / 2.0

    half_width = width / 2.0

    half_thickness = thickness / 2.0

    # ======================================
    # 1. 创建书本刚体
    # ======================================

    body = spec.worldbody.add_body(

        name=name,

        pos=np.asarray(
            position,
            dtype=float
        ),

        quat=yaw_to_quaternion(yaw),

        gravcomp=0.0

    )

    # ======================================
    # 2. 自由关节
    # ======================================

    body.add_joint(

        name=f"{name}_freejoint",

        type=mujoco.mjtJoint.mjJNT_FREE

    )

    # ======================================
    # 3. 主碰撞模型
    # ======================================

    body.add_geom(

        name=f"{name}_collision",

        type=mujoco.mjtGeom.mjGEOM_BOX,

        size=[

            half_length,

            half_width,

            half_thickness
        ],

        mass=mass,

        rgba=[0.92, 0.89, 0.80, 1.0],

        friction=[1.5, 0.005, 0.0001],

        condim=4,

        contype=1,

        conaffinity=1

    )

    # ======================================
    # 4. 上封面（仅视觉）
    # ======================================

    cover_thickness = 0.001

    visual_offset = 0.0002

    body.add_geom(

        name=f"{name}_top_cover",

        type=mujoco.mjtGeom.mjGEOM_BOX,

        pos=[
            0.0,
            0.0,
            half_thickness
            - cover_thickness / 2.0
            + visual_offset
        ],

        size=[
            half_length,
            half_width,
            cover_thickness / 2.0
        ],

        rgba=color,

        mass=0.0,

        contype=0,

        conaffinity=0

    )

    # ======================================
    # 5. 下封面（仅视觉）
    # ======================================

    body.add_geom(

        name=f"{name}_bottom_cover",

        type=mujoco.mjtGeom.mjGEOM_BOX,

        pos=[

            0.0,

            0.0,

            -half_thickness
            + cover_thickness / 2.0
        ],

        size=[

            half_length,

            half_width,

            cover_thickness / 2.0
        ],

        rgba=color,

        mass=0.0,

        contype=0,

        conaffinity=0

    )

    # ======================================
    # 6. 书脊（仅视觉）
    # ======================================

    spine_thickness = 0.002

    spine_color = [

        color[0] * 0.65,

        color[1] * 0.65,

        color[2] * 0.65,

        1.0

    ]

    body.add_geom(

        name=f"{name}_spine",

        type=mujoco.mjtGeom.mjGEOM_BOX,

        pos=[

            0.0,

            -half_width
            + spine_thickness / 2.0,

            0.0
        ],

        size=[

            half_length,

            spine_thickness / 2.0,

            half_thickness
        ],

        rgba=spine_color,

        mass=0.0,

        contype=0,

        conaffinity=0

    )

    return body


# ==========================================
# 创建用于测试的三本书
# ==========================================

def add_test_books(spec, table_height=0.10):

    test_configs = [

        {
            "name": "book_small",
            "type": "small",
            "xy": [0.35, 0.20],
            "yaw": np.deg2rad(20)
        },

        {
            "name": "book_medium",
            "type": "medium",
            "xy": [0.52, 0.22],
            "yaw": np.deg2rad(-30)
        },

        {
            "name": "book_large",
            "type": "large",
            "xy": [0.68, 0.20],
            "yaw": np.deg2rad(45)
        }

    ]

    books = []

    for book in test_configs:

        config = BOOK_CONFIGS[
            book["type"]
        ]

        z = (

            table_height

            + config["thickness"] / 2.0

            + 0.002
        )

        position = [

            book["xy"][0],

            book["xy"][1],

            z
        ]

        add_book(

            spec=spec,

            name=book["name"],

            book_type=book["type"],

            position=position,

            yaw=book["yaw"]

        )

        books.append({

            "name": book["name"],

            "type": book["type"],

            "position": position,

            "yaw": book["yaw"],

            "length": config["length"],

            "width": config["width"],

            "thickness": config["thickness"],

            "mass": config["mass"],

            "area": get_book_area(
                book["type"]
            )

        })

    return books