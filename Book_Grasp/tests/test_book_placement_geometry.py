from pathlib import Path
import sys

import numpy as np
import mujoco


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from build_robot import build_robot
from build_book_scene import add_book_scene


# ==========================================
# 1. Configuration
# ==========================================

BOOK_DRAWER_MAP = {

    "book_small": "top",

    "book_medium": "middle",

    "book_large": "bottom"

}

# Minimum horizontal clearance on each side
PLACEMENT_MARGIN = 0.005

# Preliminary release height above support
RELEASE_CLEARANCE = 0.003

# Minimum opening success tolerance
OPEN_TOLERANCE = 0.010


# ==========================================
# 2. Initialize scene
# ==========================================

model, data = build_robot(

    scene_builder=add_book_scene

)

# Independent planning data.
# Never modify the live simulation qpos.

test_data = mujoco.MjData(model)

initial_qpos = data.qpos.copy()

test_data.qpos[:] = initial_qpos

mujoco.mj_forward(model, test_data)


# ==========================================
# 3. Geometry bounds
# ==========================================

def get_geom_bounds(geom_name):

    geom_id = model.geom(geom_name).id

    if (

        model.geom_type[geom_id]

        != mujoco.mjtGeom.mjGEOM_BOX

    ):

        raise RuntimeError(

            f"{geom_name} is not a box"

        )

    center = (

        test_data.geom_xpos[geom_id]

        .copy()

    )

    rotation = (

        test_data.geom_xmat[geom_id]

        .reshape(3, 3)

    )

    half_size = (

        model.geom_size[geom_id, :3]

        .copy()

    )

    world_half_size = (

        np.abs(rotation) @ half_size

    )

    lower = center - world_half_size

    upper = center + world_half_size

    return lower, upper


# ==========================================
# 4. Set hypothetical drawer displacement
# ==========================================

def set_planning_drawer(level, displacement):

    test_data.qpos[:] = initial_qpos

    test_data.qvel[:] = 0

    joint_id = model.joint(

        f"{level}_drawer_slide"

    ).id

    qpos_id = model.jnt_qposadr[joint_id]

    test_data.qpos[qpos_id] = displacement

    mujoco.mj_forward(model, test_data)


# ==========================================
# 5. Get cabinet front boundary
# ==========================================

def get_cabinet_front():

    cabinet_id = model.body(

        "drawer_cabinet"

    ).id

    front_boundaries = []

    for geom_id in range(model.ngeom):

        if (

            model.geom_bodyid[geom_id]

            != cabinet_id

        ):

            continue

        geom_name = model.geom(geom_id).name

        if not geom_name:

            continue

        if (

            model.geom_type[geom_id]

            != mujoco.mjtGeom.mjGEOM_BOX

        ):

            continue

        _, upper = get_geom_bounds(

            geom_name

        )

        front_boundaries.append(upper[1])

    if not front_boundaries:

        raise RuntimeError(

            "Cabinet front not found"

        )

    return float(max(front_boundaries))


# ==========================================
# 6. Compute available drawer region
# ==========================================

def get_drawer_region(level):

    name = f"{level}_drawer"

    left_lower, left_upper = (

        get_geom_bounds(f"{name}_left_wall")

    )

    right_lower, right_upper = (

        get_geom_bounds(f"{name}_right_wall")

    )

    back_lower, back_upper = (

        get_geom_bounds(f"{name}_back_wall")

    )

    front_lower, front_upper = (

        get_geom_bounds(f"{name}_front_panel")

    )

    bottom_lower, bottom_upper = (

        get_geom_bounds(f"{name}_bottom")

    )

    # Inner surfaces of drawer walls

    x_min = left_upper[0]

    x_max = right_lower[0]

    y_min = back_upper[1]

    y_max = front_lower[1]

    floor_z = bottom_upper[2]

    rim_z = min(

        left_upper[2],

        right_upper[2],

        back_upper[2],

        front_upper[2]

    )

    cabinet_front = get_cabinet_front()

    # The exposed area must be outside
    # the cabinet front boundary.

    exposed_y_min = max(

        y_min,

        cabinet_front

    )

    exposed_y_max = y_max

    inner_width = x_max - x_min

    inner_depth = y_max - y_min

    exposed_depth = max(

        0.0,

        exposed_y_max - exposed_y_min

    )

    return {

        "x_min": float(x_min),

        "x_max": float(x_max),

        "y_min": float(y_min),

        "y_max": float(y_max),

        "floor_z": float(floor_z),

        "rim_z": float(rim_z),

        "cabinet_front": cabinet_front,

        "exposed_y_min": float(exposed_y_min),

        "exposed_y_max": float(exposed_y_max),

        "inner_width": float(inner_width),

        "inner_depth": float(inner_depth),

        "inner_height": float(rim_z - floor_z),

        "exposed_depth": float(exposed_depth)

    }


# ==========================================
# 7. Book dimensions
# ==========================================

def get_book_dimensions(book_name):

    geom_id = model.geom(

        f"{book_name}_collision"

    ).id

    dimensions = (

        model.geom_size[geom_id, :3] * 2

    )

    length = max(dimensions[:2])

    width = min(dimensions[:2])

    thickness = dimensions[2]

    return {

        "length": float(length),

        "width": float(width),

        "thickness": float(thickness)

    }


# ==========================================
# 8. Evaluate placement orientation
# ==========================================

def evaluate_orientation(

    region,

    book,

    orientation

):

    if orientation == "long_x":

        size_x = book["length"]

        size_y = book["width"]

    elif orientation == "long_y":

        size_x = book["width"]

        size_y = book["length"]

    else:

        raise ValueError(

            f"Unknown orientation: {orientation}"

        )

    available_x = region["inner_width"]

    available_y = region["exposed_depth"]

    available_z = region["inner_height"]

    # Remaining clearance on each side

    x_clearance = (

        available_x - size_x

    ) / 2

    y_clearance = (

        available_y - size_y

    ) / 2

    vertical_clearance = (

        available_z - book["thickness"]

    )

    fits_inner = (

        size_x <= region["inner_width"]

        and

        size_y <= region["inner_depth"]

        and

        book["thickness"] <= available_z

    )

    fits_exposed = (

        x_clearance >= PLACEMENT_MARGIN - 1e-9

        and

        y_clearance >= PLACEMENT_MARGIN - 1e-9

        and

        vertical_clearance >= RELEASE_CLEARANCE

    )

    # Candidate book center in exposed region

    center_x = (

        region["x_min"]

        + region["x_max"]

    ) / 2

    center_y = (

        region["exposed_y_min"]

        + region["exposed_y_max"]

    ) / 2

    # Final resting book center

    center_z = (

        region["floor_z"]

        + book["thickness"] / 2

    )

    resting_position = np.array([

        center_x,

        center_y,

        center_z

    ])

    # Preliminary release position

    release_position = resting_position.copy()

    release_position[2] += RELEASE_CLEARANCE

    return {

        "orientation": orientation,

        "fits_inner": fits_inner,

        "fits_exposed": fits_exposed,

        "size_x_mm": size_x * 1000,

        "size_y_mm": size_y * 1000,

        "x_clearance_mm": x_clearance * 1000,

        "y_clearance_mm": y_clearance * 1000,

        "vertical_clearance_mm":

            vertical_clearance * 1000,

        "resting_position": resting_position,

        "release_position": release_position

    }


# ==========================================
# 9. Test one book and drawer
# ==========================================

def test_placement_geometry(book_name, level):

    joint_id = model.joint(

        f"{level}_drawer_slide"

    ).id

    travel = float(

        model.jnt_range[joint_id, 1]

    )

    minimum_opening = (

        travel - OPEN_TOLERANCE

    )

    print("\n" + "=" * 60)

    print("Book:", book_name)

    print("Drawer:", level)

    print("=" * 60)

    dimensions = get_book_dimensions(

        book_name

    )

    print(

        "Book size (mm):",

        np.array([

            dimensions["length"],

            dimensions["width"],

            dimensions["thickness"]

        ]) * 1000

    )

    results = []

    for displacement in [

        minimum_opening,

        travel

    ]:

        set_planning_drawer(

            level,

            displacement

        )

        region = get_drawer_region(level)

        print("\nDrawer opening (mm):",

              displacement * 1000)

        print(

            "Inner dimensions (mm):",

            np.array([

                region["inner_width"],

                region["inner_depth"],

                region["inner_height"]

            ]) * 1000

        )

        print(

            "Exposed depth (mm):",

            region["exposed_depth"] * 1000

        )

        print(

            "Drawer floor height (mm):",

            region["floor_z"] * 1000

        )

        orientation_results = []

        for orientation in [

            "long_x",

            "long_y"

        ]:

            result = evaluate_orientation(

                region,

                dimensions,

                orientation

            )

            orientation_results.append(result)

            print("\nOrientation:", orientation)

            for key, value in result.items():

                if key == "orientation":

                    continue

                print(f"{key}: {value}")

        feasible = [

            r for r in orientation_results

            if r["fits_inner"]

            and r["fits_exposed"]

        ]

        if feasible:

            # Prefer larger minimum
            # horizontal geometric clearance.

            best = max(

                feasible,

                key=lambda r: min(

                    r["x_clearance_mm"],

                    r["y_clearance_mm"]

                )

            )

            print(

                "\nRecommended geometric orientation:",

                best["orientation"]

            )

        else:

            best = None

            print("\nNo feasible orientation")

        results.append({

            "opening": displacement,

            "success": best is not None,

            "best": best

        })

    return {

        "book": book_name,

        "drawer": level,

        "success": all(

            r["success"] for r in results

        ),

        "results": results

    }


# ==========================================
# 10. Main test
# ==========================================

def main():

    results = [

        test_placement_geometry(

            book_name,

            level

        )

        for book_name, level

        in BOOK_DRAWER_MAP.items()

    ]

    passed = sum(

        r["success"]

        for r in results

    )

    print("\n===== FINAL SUMMARY =====")

    for result in results:

        print(

            result["book"],

            "->",

            result["drawer"],

            ":",

            result["success"]

        )

    print(

        f"Passed book-drawer pairs: "

        f"{passed}/{len(results)}"

    )

    print(

        "Placement geometry test success:",

        passed == len(results)

    )

    # Verify that planning did not modify
    # the actual simulation qpos.

    unchanged = np.array_equal(

        data.qpos,

        initial_qpos

    )

    print("Live state unchanged:", unchanged)

    if passed != len(results) or not unchanged:

        raise RuntimeError(

            "Placement geometry test failed"

        )


if __name__ == "__main__":

    main()