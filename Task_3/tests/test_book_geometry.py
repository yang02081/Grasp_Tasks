from pathlib import Path
import sys
from itertools import product

import numpy as np
import mujoco


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src")
)

from build_robot import build_robot
from build_book_scene import add_book_scene
from robot_controller import RobotController


# ==========================================
# 1. Configuration
# ==========================================

BOOK_NAMES = [

    "book_small",

    "book_medium",

    "book_large"

]

# Robotiq 2F-85 nominal opening
GRIPPER_MAX_WIDTH = 0.085

# Initial engineering estimate.
# Actual finger geometry must also be checked.
GRASP_CLEARANCE = 0.005

# TABLE_HEIGHT = 0.115



# ==========================================
# 2. Build scene
# ==========================================

model, data = build_robot(

    scene_builder=add_book_scene

)

robot = RobotController(
    model,
    data
)

mujoco.mj_forward(model, data)

table_id = model.geom("work_table").id

TABLE_HEIGHT = (

    data.geom_xpos[table_id, 2]

    + model.geom_size[table_id, 2]

)

print(
    "Actual table surface height (mm):",
    TABLE_HEIGHT * 1000
)


# ==========================================
# 3. Stabilize scene
# ==========================================

print("\n===== SCENE STABILIZATION =====")

settle_duration = 1.0

n_steps = int(

    np.ceil(
        settle_duration / model.opt.timestep
    )

)

for _ in range(n_steps):

    mujoco.mj_step(model, data)

mujoco.mj_forward(model, data)

print("Scene stabilized.")


# ==========================================
# 4. Get physical book geometry
# ==========================================

def get_book_geometry(book_name):

    body_id = model.body(book_name).id

    body_pos = data.xpos[body_id].copy()

    body_rot = (

        data.xmat[body_id]

        .reshape(3, 3)

        .copy()

    )

    local_corners = []

    world_corners = []

    geom_names = []

    # Search physical geoms belonging to book body

    for geom_id in range(model.ngeom):

        if model.geom_bodyid[geom_id] != body_id:

            continue

        # Ignore visual-only geoms

        if (

            model.geom_contype[geom_id] == 0

            and

            model.geom_conaffinity[geom_id] == 0

        ):

            continue

        geom_name = model.geom(geom_id).name

        geom_names.append(geom_name)

        # This diagnostic assumes box-shaped book geoms

        if (

            model.geom_type[geom_id]

            != mujoco.mjtGeom.mjGEOM_BOX

        ):

            raise RuntimeError(

                f"{book_name}: "

                f"{geom_name} is not a box geom"

            )

        half_size = (

            model.geom_size[geom_id, :3]

            .copy()

        )

        geom_pos = (

            data.geom_xpos[geom_id]

            .copy()

        )

        geom_rot = (

            data.geom_xmat[geom_id]

            .reshape(3, 3)

        )

        # Compute eight corners of each box

        for signs in product(

            [-1, 1],

            repeat=3

        ):

            corner = (

                np.asarray(signs)

                * half_size

            )

            world_corner = (

                geom_pos

                + geom_rot @ corner

            )

            local_corner = (

                body_rot.T

                @ (world_corner - body_pos)

            )

            local_corners.append(local_corner)

            world_corners.append(world_corner)

    if not local_corners:

        raise RuntimeError(

            f"No collision box found: {book_name}"

        )

    local_corners = np.asarray(local_corners)

    world_corners = np.asarray(world_corners)

    local_min = local_corners.min(axis=0)

    local_max = local_corners.max(axis=0)

    dimensions = local_max - local_min

    local_center = (

        local_min + local_max

    ) / 2

    world_center = (

        body_pos

        + body_rot @ local_center

    )

    return {

        "name": book_name,

        "body_id": body_id,

        "position": body_pos,

        "center": world_center,

        "rotation": body_rot,

        "dimensions": dimensions,

        "mass": float(

            model.body_mass[body_id]

        ),

        "bottom_z": float(

            world_corners[:, 2].min()

        ),

        "top_z": float(

            world_corners[:, 2].max()

        ),

        "geoms": geom_names

    }


# ==========================================
# 5. Generate preliminary grasp pose
# ==========================================

def generate_grasp_candidate(book):

    dimensions = book["dimensions"]

    rotation = book["rotation"]

    center = book["center"]

    # Assumption:
    # book thickness is along local Z

    length_xy = dimensions[:2]

    short_axis_index = int(

        np.argmin(length_xy)

    )

    long_axis_index = int(

        np.argmax(length_xy)

    )

    width = dimensions[short_axis_index]

    length = dimensions[long_axis_index]

    thickness = dimensions[2]

    # Ensure book is nearly horizontal

    book_normal = rotation[:, 2]

    horizontal = (

        abs(book_normal[2])

        >= np.cos(np.deg2rad(5))

    )

    # Closing direction follows book short axis

    close_direction = (

        rotation[:, short_axis_index]

        .copy()

    )

    close_direction[2] = 0.0

    norm = np.linalg.norm(close_direction)

    if norm < 1e-8:

        raise RuntimeError(

            "Invalid book closing direction"

        )

    close_direction /= norm

    # TCP approaches downward

    z_axis = np.array([

        0.0,

        0.0,

        -1.0

    ])

    # Previously verified gripper closing axis: Y

    y_axis = close_direction

    x_axis = np.cross(

        y_axis,

        z_axis

    )

    x_axis /= np.linalg.norm(x_axis)

    grasp_rotation = np.column_stack([

        x_axis,

        y_axis,

        z_axis

    ])

    long_direction = (

        rotation[:, long_axis_index]

    )

    yaw = np.rad2deg(

        np.arctan2(

            long_direction[1],

            long_direction[0]

        )

    )

    required_opening = (

        width + GRASP_CLEARANCE

    )

    aperture_feasible = (

        horizontal

        and

        required_opening <= GRIPPER_MAX_WIDTH

    )

    return {

        "length": length,

        "width": width,

        "thickness": thickness,

        "horizontal": horizontal,

        "yaw_deg": yaw,

        "required_opening": required_opening,

        "aperture_feasible": aperture_feasible,

        "grasp_position": center.copy(),

        "grasp_rotation": grasp_rotation,

        "close_direction": close_direction

    }


# ==========================================
# 6. Test all books
# ==========================================

print("\n===== BOOK GEOMETRY TEST =====")

feasible_count = 0

for name in BOOK_NAMES:

    book = get_book_geometry(name)

    grasp = generate_grasp_candidate(book)

    print("\n" + "=" * 50)

    print(name.upper())

    print("=" * 50)

    print("Collision geoms:", book["geoms"])

    print("Position:", book["position"])

    print("Geometric center:", book["center"])

    print(

        "Length (mm):",

        grasp["length"] * 1000

    )

    print(

        "Width (mm):",

        grasp["width"] * 1000

    )

    print(

        "Thickness (mm):",

        grasp["thickness"] * 1000

    )

    print(

        "Mass (g):",

        book["mass"] * 1000

    )

    print(

        "Bottom height (mm):",

        book["bottom_z"] * 1000

    )

    print(

        "Top height (mm):",

        book["top_z"] * 1000

    )

    print(

        "Table clearance (mm):",

        (book["bottom_z"] - TABLE_HEIGHT)

        * 1000

    )

    print(

        "Horizontal book:",

        grasp["horizontal"]

    )

    print(

        "Book yaw (deg):",

        grasp["yaw_deg"]

    )

    print(

        "Required gripper opening (mm):",

        grasp["required_opening"] * 1000

    )

    print(

        "Gripper nominal maximum opening (mm):",

        GRIPPER_MAX_WIDTH * 1000

    )

    print(

        "Closing direction:",

        grasp["close_direction"]

    )

    print(

        "Candidate grasp position:",

        grasp["grasp_position"]

    )

    print("Candidate grasp rotation:")

    print(grasp["grasp_rotation"])

    print(

        "Top-down aperture feasibility:",

        grasp["aperture_feasible"]

    )

    if grasp["aperture_feasible"]:

        feasible_count += 1


# ==========================================
# 7. Summary
# ==========================================

print("\n===== FINAL SUMMARY =====")

print(

    f"Aperture-feasible books: "

    f"{feasible_count}/{len(BOOK_NAMES)}"

)

print(

    "Geometry-based aperture test success:",

    feasible_count == len(BOOK_NAMES)

)