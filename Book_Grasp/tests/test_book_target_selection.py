from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src")
)

from book_target_selector import (
    BookTargetSelector,
    TargetSelectionError
)


def main():

    selector = BookTargetSelector(
        strategy="nearest"
    )

    # ======================================
    # Synthetic visual detection results
    # ======================================

    detections = [

        {
            "type": "small",
            "position": [0.35, 0.20, 0.11]
        },

        {
            "type": "medium",
            "position": [0.52, 0.22, 0.11]
        },

        {
            "type": "large",
            "position": [0.68, 0.20, 0.11]
        }

    ]

    # ======================================
    # Test 1: All books available
    # ======================================

    print("\n===== TEST 1 =====")

    result_1 = selector.select(

        detections,

        tcp_position=np.array([
            0.50,
            0.20,
            0.30
        ]),

        remaining_books=[
            "book_small",
            "book_medium",
            "book_large"
        ]

    )

    assert (
        result_1["selected_book"]
        == "book_medium"
    )

    print("Test 1: PASS")

    # ======================================
    # Test 2: Medium already sorted
    # ======================================

    print("\n===== TEST 2 =====")

    result_2 = selector.select(

        detections,

        tcp_position=np.array([
            0.36,
            0.20,
            0.30
        ]),

        remaining_books=[
            "book_small",
            "book_large"
        ]

    )

    assert (
        result_2["selected_book"]
        == "book_small"
    )

    print("Test 2: PASS")

    # ======================================
    # Test 3: Only large remains
    # ======================================

    print("\n===== TEST 3 =====")

    result_3 = selector.select(

        detections,

        tcp_position=np.array([
            0.50,
            0.20,
            0.30
        ]),

        remaining_books=[
            "book_large"
        ]

    )

    assert (
        result_3["selected_book"]
        == "book_large"
    )

    print("Test 3: PASS")

    # ======================================
    # Test 4: Missing visual detection
    # ======================================

    print("\n===== TEST 4 =====")

    try:

        selector.select(

            detections[:2],

            tcp_position=np.array([
                0.50,
                0.20,
                0.30
            ]),

            remaining_books=[
                "book_small",
                "book_medium",
                "book_large"
            ]

        )

    except TargetSelectionError as error:

        print("Expected error:", error)

    else:

        raise AssertionError(
            "Missing detection was not detected"
        )

    print("Test 4: PASS")

    # ======================================
    # Test 5: Duplicate visual detection
    # ======================================

    print("\n===== TEST 5 =====")

    try:

        selector.select(

            detections + [detections[0]],

            tcp_position=np.array([
                0.50,
                0.20,
                0.30
            ]),

            remaining_books=[
                "book_small",
                "book_medium",
                "book_large"
            ]

        )

    except TargetSelectionError as error:

        print("Expected error:", error)

    else:

        raise AssertionError(
            "Duplicate detection was not detected"
        )

    print("Test 5: PASS")

    print("\n===== FINAL RESULT =====")

    print("Passed tests: 5/5")

    print("Target selection test success: True")


if __name__ == "__main__":

    main()