from pathlib import Path

import json
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

RESULT_ROOT = (
    ROOT
    / "results"
    / "book_vision_sorting"
)

SEEDS = range(42, 47)

STRATEGIES = {

    "fixed": "small_medium_large",

    "nearest": "nearest",

    "cost": "cost"

}


def load_result(
    seed,
    strategy
):

    folder = STRATEGIES[strategy]

    path = (
        RESULT_ROOT
        / f"seed_{seed}"
        / folder
        / f"{folder}.json"
    )

    if not path.exists():

        return None

    with path.open("r") as f:

        return json.load(f)


def get_simulation_time(result):

    return result.get(

        "task_simulation_time_s",

        result.get("simulation_time_s")

    )


def main():

    statistics = {

        strategy: []

        for strategy in STRATEGIES

    }

    paired_improvements = []

    print(
        "\n===== SORTING STRATEGY COMPARISON ====="
    )

    for seed in SEEDS:

        print("\n" + "=" * 60)

        print("Seed:", seed)

        seed_results = {}

        for strategy in STRATEGIES:

            result = load_result(

                seed,

                strategy

            )

            if result is None:

                print(
                    f"{strategy}: Missing result"
                )

                continue

            statistics[strategy].append(
                result
            )

            seed_results[strategy] = result

            print("\nStrategy:", strategy)

            print(
                "Sorting order:",
                result["sorting_order"]
            )

            print(
                "Sorted books:",
                result["sorted_books"]
            )

            print(
                "Success:",
                result["task_success"]
            )

            print(
                "Simulation time (s):",
                get_simulation_time(result)
            )

            print(
                "Wall-clock time (s):",
                result.get("wall_clock_time_s")
            )

            decisions = result.get(
                "target_decisions",
                []
            )

            recovery_count = sum(

                bool(
                    decision.get(
                        "recovery_used",
                        False
                    )
                )

                for decision in decisions

            )

            print(
                "Target selection recoveries:",
                recovery_count
            )

        # ==================================
        # Paired comparison
        # ==================================

        if (
            "fixed" in seed_results
            and "nearest" in seed_results
        ):

            fixed = seed_results["fixed"]

            nearest = seed_results["nearest"]

            fixed_time = (
                get_simulation_time(fixed)
            )

            nearest_time = (
                get_simulation_time(nearest)
            )

            if (
                fixed["task_success"]
                and nearest["task_success"]
                and fixed_time is not None
                and nearest_time is not None
                and fixed_time > 0
            ):

                improvement = (

                    (fixed_time - nearest_time)

                    / fixed_time

                    * 100

                )

                paired_improvements.append(
                    improvement
                )

                print(
                    "\nNearest time improvement:",
                    f"{improvement:.2f}%"
                )

    # ======================================
    # Overall statistics
    # ======================================

    print(
        "\n===== OVERALL STRATEGY STATISTICS ====="
    )

    for strategy, results in statistics.items():

        print("\n" + "-" * 40)

        print("Strategy:", strategy)

        if not results:

            print("No results")

            continue

        successful = [

            result

            for result in results

            if result["task_success"]

        ]

        sorted_books = sum(

            result["sorted_books"]

            for result in results

        )

        total_books = sum(

            result.get("total_books", 3)

            for result in results

        )

        print(
            "Trials:",
            len(results),
            "/5"
        )

        print(
            "Successful trials:",
            len(successful)
        )

        print(
            "Task success rate:",
            f"{len(successful) / len(results) * 100:.2f}%"
        )

        print(
            "Book completion rate:",
            f"{sorted_books / total_books * 100:.2f}%"
        )

        if successful:

            simulation_times = [

                get_simulation_time(result)

                for result in successful

                if get_simulation_time(result)
                is not None

            ]

            wall_times = [

                result["wall_clock_time_s"]

                for result in successful

                if "wall_clock_time_s" in result

            ]

            if simulation_times:

                print(
                    "Mean simulation time:",
                    f"{np.mean(simulation_times):.2f} s"
                )

                print(
                    "Std simulation time:",
                    f"{np.std(simulation_times):.2f} s"
                )

            if wall_times:

                print(
                    "Mean wall-clock time:",
                    f"{np.mean(wall_times):.2f} s"
                )

    print("\n===== PAIRED COMPARISON =====")

    print(
        "Successful paired trials:",
        len(paired_improvements)
    )

    if paired_improvements:

        print(

            "Mean paired time improvement:",

            f"{np.mean(paired_improvements):.2f}%"

        )


if __name__ == "__main__":

    main()