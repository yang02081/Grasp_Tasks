import mujoco


def add_bin(
    spec,
    name,
    position,
    table_height=0.10,
    width=0.18,
    length=0.18,
    wall_height=0.05,
    wall_thickness=0.005,
    bottom_thickness=0.01,
    color=(0.7, 0.2, 0.2, 1)
):

    x, y = position

    hx = length / 2
    hy = width / 2

    wt = wall_thickness / 2
    wh = wall_height / 2
    bt = bottom_thickness / 2

    wall_z = (
        table_height
        + bottom_thickness
        + wh
    )

    # 底板
    spec.worldbody.add_geom(
        name=f"{name}_bottom",

        type=mujoco.mjtGeom.mjGEOM_BOX,

        size=[hx, hy, bt],

        pos=[
            x,
            y,
            table_height + bt
        ],

        rgba=color,

        friction=[0.8, 0.005, 0.0001]
    )

    # 左右侧壁
    for sign, side in [
        (-1, "left"),
        (1, "right")
    ]:

        spec.worldbody.add_geom(
            name=f"{name}_{side}",

            type=mujoco.mjtGeom.mjGEOM_BOX,

            size=[hx, wt, wh],

            pos=[
                x,
                y + sign * (hy - wt),
                wall_z
            ],

            rgba=color
        )

    # 前后侧壁
    for sign, side in [
        (-1, "front"),
        (1, "back")
    ]:

        spec.worldbody.add_geom(
            name=f"{name}_{side}",

            type=mujoco.mjtGeom.mjGEOM_BOX,

            size=[wt, hy, wh],

            pos=[
                x + sign * (hx - wt),
                y,
                wall_z
            ],

            rgba=color
        )

    # 放置目标参考点
    spec.worldbody.add_site(
        name=f"{name}_target",

        pos=[
            x,
            y,
            table_height + bottom_thickness
        ],

        size=[0.008, 0, 0],

        rgba=[0, 1, 0, 0.7]
    )