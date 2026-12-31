import numpy as np
import mujoco

from book_models import add_test_books
from drawer_models import add_drawer_cabinet


# ==========================================
# 1. 场景参数
# ==========================================

TABLE_HEIGHT = 0.115

TABLE_POSITION = np.array([
    0.55,
    -0.075,
    0.05
])

TABLE_SIZE = np.array([
    0.35,
    0.525,
    0.05
])

CABINET_POSITION = np.array([
    0.55,
    -0.43,
    TABLE_HEIGHT
])

CAMERA_POSITION = np.array([
    0.55,
    -0.075,
    1.25
])


# ==========================================
# 2. 添加桌面
# ==========================================

def add_work_table(spec):

    # 1. 工作桌面
    spec.worldbody.add_geom(

        name="work_table",

        type=mujoco.mjtGeom.mjGEOM_BOX,

        pos=[0.55, -0.075, 0.05],

        size=[0.35, 0.525, 0.05],

        rgba=[0.8, 0.65, 0.45, 1.0],

        friction=[
            1.0,
            0.005,
            0.0001
        ],

        condim=4,

        contype=1,

        conaffinity=1
    )

    # 2. 柜体支撑底座
    spec.worldbody.add_geom(

        name="cabinet_riser",

        type=mujoco.mjtGeom.mjGEOM_BOX,

        pos=[0.55, -0.43, 0.1075],

        size=[0.095, 0.095, 0.0075],

        rgba=[0.35, 0.35, 0.35, 1.0],

        friction=[
            1.0,
            0.005,
            0.0001
        ],

        condim=4,

        contype=1,

        conaffinity=1
    )


# ==========================================
# 3. 添加顶部RGB-D相机
# ==========================================

def add_overhead_camera(spec):

    spec.worldbody.add_camera(

        name="overhead_camera",

        pos=CAMERA_POSITION,

        quat=[1, 0, 0, 0],

        fovy=60
    )


# ==========================================
# 4. 添加侧面观察相机
# ==========================================

def add_side_camera(spec):

    # 相机在世界坐标系中的位置
    camera_pos = np.array([1.10, 0.45, 0.55])

    # 相机需要观察的目标点
    look_at = np.array([0.55, -0.35, 0.23])

    # 世界坐标系的向上方向
    world_up = np.array([0.0, 0.0, 1.0])

    # 相机局部 Z 轴，与拍摄方向相反
    z_axis = camera_pos - look_at
    z_axis /= np.linalg.norm(z_axis)

    # 相机局部 X 轴
    x_axis = np.cross(world_up, z_axis)
    x_axis /= np.linalg.norm(x_axis)

    # 相机局部 Y 轴
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    # 创建相机
    spec.worldbody.add_camera(
        name="side_camera",
        pos=camera_pos.tolist(),
        xyaxes=np.concatenate([x_axis, y_axis]).tolist(),
        fovy=60
    )


# ==========================================
# 5. 构建完整书本操作场景
# ==========================================

def add_book_scene(spec):

    # 添加桌面
    add_work_table(spec)

    # 添加三本书
    books = add_test_books(

        spec,

        table_height=TABLE_HEIGHT
    )

    # 添加三层抽屉柜
    add_drawer_cabinet(

        spec,

        position=CABINET_POSITION
    )

    # 添加相机
    add_overhead_camera(spec)

    add_side_camera(spec)

    print("\n===== BOOK SCENE CREATED =====")

    print("Table height:", TABLE_HEIGHT)

    print("Number of books:", len(books))

    print("Cabinet position:", CABINET_POSITION)

    print("Number of drawers:", 3)

    print("Number of scene cameras:", 2)

    return books