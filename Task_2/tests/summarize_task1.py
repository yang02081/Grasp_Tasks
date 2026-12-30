import json
import csv
import numpy as np
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

result_dir = ROOT / "results" / "vision_sorting"

seeds = [42, 43, 44, 45, 46]

reports = []

for seed in seeds:

    path = result_dir / f"seed_{seed}" / "result.json"

    with open(path) as f:
        report = json.load(f)

    reports.append(report)


simulation_times = np.array([
    r["simulation_time"]
    for r in reports
])

wall_times = np.array([
    r["wall_clock_time"]
    for r in reports
])

task_success = np.array([
    r["task_success"]
    for r in reports
])

sorted_counts = np.array([
    r["sorted_count"]
    for r in reports
])


print("\n===== TASK 1 EXPERIMENT RESULTS =====\n")

for r in reports:

    print(
        f"Seed: {r['seed']} | "
        f"First target: {r['first_target']} | "
        f"Sorted: {r['sorted_count']}/10 | "
        f"Success: {r['task_success']} | "
        f"Sim time: {r['simulation_time']:.2f} s | "
        f"Wall time: {r['wall_clock_time']:.2f} s"
    )


summary = {
    "number_of_trials": len(reports),

    "successful_trials": int(task_success.sum()),

    "task_success_rate": float(
        task_success.mean() * 100
    ),

    "total_sorted_fruits": int(sorted_counts.sum()),

    "object_sorting_success_rate": float(
        sorted_counts.sum() / (len(reports) * 10) * 100
    ),

    "mean_simulation_time": float(
        simulation_times.mean()
    ),

    "std_simulation_time": float(
        simulation_times.std(ddof=1)
    ),

    "min_simulation_time": float(
        simulation_times.min()
    ),

    "max_simulation_time": float(
        simulation_times.max()
    ),

    "mean_wall_clock_time": float(
        wall_times.mean()
    ),

    "std_wall_clock_time": float(
        wall_times.std(ddof=1)
    )
}


print("\n===== TASK 1 SUMMARY =====\n")

for key, value in summary.items():

    if isinstance(value, float):
        print(f"{key}: {value:.2f}")
    else:
        print(f"{key}: {value}")


# 保存总体统计结果
with open(result_dir / "task1_summary.json", "w") as f:

    json.dump(summary, f, indent=4)


# 保存每轮实验结果
with open(
    result_dir / "task1_results.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Seed",
        "First Target",
        "Sorted Count",
        "Task Success",
        "Simulation Time (s)",
        "Wall Clock Time (s)"
    ])

    for r in reports:

        writer.writerow([
            r["seed"],
            r["first_target"],
            r["sorted_count"],
            r["task_success"],
            r["simulation_time"],
            r["wall_clock_time"]
        ])


print("\nTask 1 results saved.")