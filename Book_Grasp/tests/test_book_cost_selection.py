from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src")
)

from book_target_selector import (
    BookTargetSelector
)


def main():

    drawer_positions = {

        "top": [
            0.55, -0.295, 0.36
        ],

        "middle": [
            0.55, -0.295, 0.26
        ],

        "bottom": [
            0.55, -0.295, 0.16
        ]

    }

    detections = [

        {
            "type": "small",
            "position": [0.70, 0.20, 0.11]
        },

        {
            "type": "medium",
            "position": [0.55, 0.07, 0.11]
        },

        {
            "type": "large",
            "position": [0.35, 0.40, 0.11]
        }

    ]

    tcp_position = np.array([

        0.70,

        0.20,

        0.35

    ])

    remaining_books = [

        "book_small",

        "book_medium",

        "book_large"

    ]

    # ======================================
    # Test nearest strategy
    # ======================================

    nearest = BookTargetSelector(

        strategy="nearest"

    )

    nearest_result = nearest.select(

        detections,

        tcp_position,

        remaining_books

    )

    # ======================================
    # Test cost-based strategy
    # ======================================

    cost_selector = BookTargetSelector(

        strategy="cost",

        closed_drawer_positions=drawer_positions

    )

    cost_result = cost_selector.select(

        detections,

        tcp_position,

        remaining_books

    )

    # ======================================
    # Verify strategy decisions
    # ======================================

    assert (

        nearest_result["selected_book"]

        == "book_small"

    )

    assert (

        cost_result["selected_book"]

        == "book_medium"

    )

    for candidate in cost_result["candidates"]:

        details = candidate["cost_details"]

        expected_cost = (

            details["approach_distance_mm"]

            + details["pick_distance_mm"]

            + details["transport_distance_mm"]

        )

        assert np.isclose(

            candidate["cost_mm"],

            expected_cost

        )

    # ======================================
    # Final comparison
    # ======================================

    print("\n===== STRATEGY COMPARISON =====")

    print(

        "Nearest target:",

        nearest_result["selected_book"]

    )

    print(

        "Cost-based target:",

        cost_result["selected_book"]

    )

    print(

        "Cost-based selection test success: True"

    )


if __name__ == "__main__":

    main()