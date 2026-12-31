import mujoco
import numpy as np


# =========================
# 苹果模型
# =========================

def add_apple(
    spec,
    name,
    position,
    radius=0.03,
    scale=1.0,
    yaw=0.0
):

    r = radius * scale

    apple = spec.worldbody.add_body(
        name=name,
        pos=position,
        quat=[
            np.cos(yaw / 2),
            0,
            0,
            np.sin(yaw / 2)
        ],
        gravcomp=0
    )

    apple.add_freejoint(
        name=f"{name}_joint"
    )

    apple.add_geom(
        name=f"{name}_geom",

        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,

        size=[
            r,
            r,
            r * 0.95
        ],

        mass=0.12 * scale**3,

        rgba=[0.85, 0.06, 0.04, 1],

        friction=[2.0, 0.005, 0.002], #滑动 扭转 滚动

        condim=6,

        contype=1,
        conaffinity=1
    )

    apple.add_geom(
        name=f"{name}_stem",

        type=mujoco.mjtGeom.mjGEOM_CAPSULE,

        size=[0.0025, 0.005, 0],

        pos=[0, 0, r * 0.95 + 0.003],

        rgba=[0.28, 0.15, 0.05, 1],

        mass=0.001,

        contype=0,
        conaffinity=0
    )

    return apple


# =========================
# 橙子模型
# =========================

def add_orange(
    spec,
    name,
    position,
    radius=0.028,
    scale=1.0,
    yaw=0.0
):

    r = radius * scale

    orange = spec.worldbody.add_body(
        name=name,

        pos=position,

        quat=[
            np.cos(yaw / 2),
            0,
            0,
            np.sin(yaw / 2)
        ],

        gravcomp=0
    )

    orange.add_freejoint(
        name=f"{name}_joint"
    )

    orange.add_geom(
        name=f"{name}_geom",

        type=mujoco.mjtGeom.mjGEOM_SPHERE,

        size=[r, 0, 0],

        mass=0.10 * scale**3,

        rgba=[1.0, 0.42, 0.02, 1],

        friction=[2.0, 0.005, 0.002],

        condim=6,

        contype=1,
        conaffinity=1
    )

    return orange


# =========================
# 香蕉模型
# =========================

def add_banana(
    spec,
    name,
    position,
    scale=1.0,
    yaw=0.0
):

    banana = spec.worldbody.add_body(
        name=name,

        pos=position,

        quat=[
            np.cos(yaw / 2),
            0,
            0,
            np.sin(yaw / 2)
        ],

        gravcomp=0
    )

    banana.add_freejoint(
        name=f"{name}_joint"
    )

    # 香蕉的弯曲中心线
    points = np.array([
        [-0.060, 0.025, 0],
        [-0.040, 0.010, 0],
        [-0.020, 0.002, 0],
        [ 0.000, 0.000, 0],
        [ 0.020, 0.002, 0],
        [ 0.040, 0.010, 0],
        [ 0.060, 0.025, 0]
    ]) * scale

    radius = 0.014 * scale

    num_segments = len(points) - 1

    for i in range(num_segments):

        banana.add_geom(
            name=f"{name}_segment_{i}",

            type=mujoco.mjtGeom.mjGEOM_CAPSULE,

            fromto=np.concatenate([
                points[i],
                points[i + 1]
            ]),

            size=[radius, 0, 0],

            mass=(
                0.09 * scale**3
                / num_segments
            ),

            rgba=[0.95, 0.85, 0.08, 1],

            friction=[2.0, 0.005, 0.0001],

            condim=4,

            contype=1,
            conaffinity=1
        )

    return banana