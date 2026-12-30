# =========================
# 放置成功检测
# =========================
import mujoco
import mujoco.viewer
import numpy as np

# def verify_sorting(object_name, fruit_type):
def verify_sorting(
    model,
    data,
    object_name,
    fruit_type
):

    mujoco.mj_forward(model, data)

    body_id = model.body(object_name).id

    position = data.xpos[body_id].copy()

    bin_name = f"{fruit_type}_bin"

    bottom_id = model.geom(
        f"{bin_name}_bottom"
    ).id

    bottom_position = data.geom_xpos[
        bottom_id
    ]

    bottom_size = model.geom_size[
        bottom_id
    ]

    # 检查水果是否接触正确收纳框底板
    bottom_contact = False

    for contact in data.contact[:data.ncon]:

        g1 = int(contact.geom1)
        g2 = int(contact.geom2)

        b1 = model.geom_bodyid[g1]
        b2 = model.geom_bodyid[g2]

        if (
            (g1 == bottom_id and b2 == body_id)
            or
            (g2 == bottom_id and b1 == body_id)
        ):
            bottom_contact = True
            break

    # 获取水果的水平边界
    bounds_min = np.full(2, np.inf)
    bounds_max = np.full(2, -np.inf)

    for gid in range(model.ngeom):

        if model.geom_bodyid[gid] != body_id:
            continue

        # 忽略装饰性几何体
        if (
            model.geom_contype[gid] == 0
            and model.geom_conaffinity[gid] == 0
        ):
            continue

        center = data.geom_xpos[gid]
        size = model.geom_size[gid]

        R = data.geom_xmat[
            gid
        ].reshape(3, 3)

        geom_type = model.geom_type[gid]

        if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:

            extent = np.full(2, size[0])

        elif geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:

            extent = np.sqrt(
                np.sum(
                    (R[:2, :] * size)**2,
                    axis=1
                )
            )

        elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:

            extent = (
                size[0]
                + np.abs(R[:2, 2]) * size[1]
            )

        else:

            raise ValueError(
                "Unsupported fruit geometry"
            )

        bounds_min = np.minimum(
            bounds_min,
            center[:2] - extent
        )

        bounds_max = np.maximum(
            bounds_max,
            center[:2] + extent
        )

    # 收纳框内边界，扣除5mm侧壁厚度
    inner_min = (
        bottom_position[:2]
        - bottom_size[:2]
        + 0.005
    )

    inner_max = (
        bottom_position[:2]
        + bottom_size[:2]
        - 0.005
    )

    # 允许1mm的物理接触及数值误差
    boundary_tolerance = 0.001

    inside = (
        np.all(bounds_min >= inner_min - boundary_tolerance)
        and
        np.all(bounds_max <= inner_max + boundary_tolerance)
    )
    print("\n===== Boundary Diagnosis =====")

    print("Fruit bounds min:", bounds_min)
    print("Fruit bounds max:", bounds_max)

    print("Bin inner min:", inner_min)
    print("Bin inner max:", inner_max)

    print(
        "Lower clearance (mm):",
        (bounds_min - inner_min) * 1000
    )

    print(
        "Upper clearance (mm):",
        (inner_max - bounds_max) * 1000
    )

    print("\n===== Sorting Verification =====")

    print("Object:", object_name)
    print("Target bin:", bin_name)
    print("Final position:", position)
    print("Entire fruit inside bin:", inside)
    print("Bottom contact:", bottom_contact)

    return bool(inside and bottom_contact)