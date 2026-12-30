from pathlib import Path
import sys
import json

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(

    0,

    str(ROOT / "src")

)


from build_robot import build_robot

from build_book_scene import add_book_scene

from sorting_vision import SortingVision


from test_drawer_camera import (

    set_observation_pose,

    stabilize_scene

)


def main():

    # ======================================
    # 1. Build scene
    # ======================================

    model, data = build_robot(

        scene_builder=add_book_scene

    )

    set_observation_pose(

        model,

        data

    )

    stabilize_scene(

        model,

        data

    )

    output_dir = (

        ROOT

        / "results"

        / "sorting_vision"

    )

    # ======================================
    # 2. Initialize unified vision manager
    # ======================================

    vision = SortingVision(

        model,

        data,

        output_dir=output_dir

    )

    # Record live state before observations

    initial_qpos = data.qpos.copy()

    initial_qvel = data.qvel.copy()

    initial_ctrl = data.ctrl.copy()

    initial_time = float(data.time)

    # ======================================
    # 3. Initialize closed drawer references
    # ======================================

    references = (

        vision.initialize_closed_references()

    )

    # ======================================
    # 4. Observe all three book targets
    # ======================================

    book_results = []

    for book_type in [

        "small",

        "medium",

        "large"

    ]:

        target = vision.get_book_target(

            book_type

        )

        book_results.append({

            "type": target.book_type,

            "book_name": target.book_name,

            "drawer": target.drawer,

            "position": target.position.tolist(),

            "yaw_deg": float(target.yaw_deg)

        })

    # ======================================
    # 5. Verify closed drawer states
    # ======================================

    drawer_results = []

    for level in [

        "top",

        "middle",

        "bottom"

    ]:

        result = vision.verify_drawer_state(

            level,

            expected_state="closed"

        )

        drawer_results.append(result)

    # ======================================
    # 6. Check perception side effects
    # ======================================

    qpos_error = float(

        np.max(

            np.abs(

                data.qpos - initial_qpos

            )

        )

    )

    qvel_error = float(

        np.max(

            np.abs(

                data.qvel - initial_qvel

            )

        )

    )

    ctrl_error = float(

        np.max(

            np.abs(

                data.ctrl - initial_ctrl

            )

        )

    )

    time_difference = abs(

        float(data.time) - initial_time

    )

    live_state_unchanged = bool(

        qpos_error <= 1e-12

        and qvel_error <= 1e-12

        and ctrl_error <= 1e-12

        and time_difference <= 1e-12

    )

    # ======================================
    # 7. Final evaluation
    # ======================================

    success = bool(

        len(book_results) == 3

        and len(references) == 3

        and all(

            result["success"]

            for result in drawer_results

        )

        and live_state_unchanged

    )

    report = {

        "book_results": book_results,

        "drawer_results": drawer_results,

        "closed_references": {

            level: position.tolist()

            for level, position in references.items()

        },

        "qpos_error": qpos_error,

        "qvel_error": qvel_error,

        "ctrl_error": ctrl_error,

        "time_difference": time_difference,

        "live_state_unchanged":

            live_state_unchanged,

        "success": success

    }

    with open(

        output_dir / "result.json",

        "w"

    ) as f:

        json.dump(

            report,

            f,

            indent=4

        )

    print("\n===== FINAL RESULT =====")

    print(

        "Detected book targets:",

        len(book_results)

    )

    print(

        "Initialized drawer references:",

        len(references)

    )

    print(

        "Closed drawers verified:",

        sum(

            item["success"]

            for item in drawer_results

        )

    )

    print("Qpos error:", qpos_error)

    print("Qvel error:", qvel_error)

    print("Ctrl error:", ctrl_error)

    print("Time difference:", time_difference)

    print(

        "Live state unchanged:",

        live_state_unchanged

    )

    print("Test success:", success)

    print("Results saved:", output_dir)

    if not success:

        raise RuntimeError(

            "Sorting vision test failed"

        )


if __name__ == "__main__":

    main()