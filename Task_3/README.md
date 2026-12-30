# Task 3 — Vision-Based Autonomous Book Sorting

A MuJoCo simulation in which a UR5 with a Robotiq 2F-85 gripper sorts
three books by size into a three-level drawer cabinet. The system
opens the appropriate drawer, picks the book, plans collision-checked
loaded transport, places and releases the book, retreats, closes the
loaded drawer, and verifies the completed operation.

## System overview

- Overhead RGB-D camera: book segmentation, size classification, center
  and yaw estimation.
- Side RGB-D camera: drawer-handle detection and opening-state estimation.
- Occlusion recovery: move to a safe observation pose and re-observe
  when a visual target or state verification cannot be obtained.
- Motion: inverse kinematics, RRT-Connect, smooth joint-space transfers,
  collision checking, and local Cartesian trajectories.
- Manipulation: physical handle grasping, opening/closing of passive
  drawers, payload-aware transport, monitored support/release,
  safe retreat and loaded-drawer closing.
- Vision provides the grasp/handle targets. MuJoCo state and geometry are
  also used for planning, collision monitoring, physical contact checks
  and task evaluation; this is not a vision-only real-robot controller.

| Book | Dimensions (mm) | Target drawer |
|---|---|---|
| Small | 100 x 55 x 18 | Top |
| Medium | 125 x 65 x 21 | Middle |
| Large | 150 x 75 x 24 | Bottom |

## Setup

On Ubuntu, use the existing environment if available:
```bash
conda activate fruit_sorting
cd ~/Projects/Book_Grasp
```

For a new isolated environment, install the inferred dependencies:
```bash
python -m pip install -r requirements.txt
```
The original dependency versions were not included, so this is not an
exact environment lockfile. MuJoCo RGB-D rendering requires a working
OpenGL backend even in headless mode. On compatible Linux systems,
`MUJOCO_GL=egl` may be useful if the display backend is unavailable.

## Run the complete task

Fixed order (small, medium, large) with randomized layout:
```bash
python -u tests/test_book_vision_sorting.py --seed 42 --strategy fixed --order small medium large --headless
```

Nearest autonomous target selection:
```bash
python -u tests/test_book_vision_sorting.py --seed 42 --strategy nearest --headless
```

Cost-based autonomous target selection:
```bash
python -u tests/test_book_vision_sorting.py --seed 42 --strategy cost --headless
```

Omit `--headless` to view the simulation. Omit `--seed` for the
fixed book layout. Do not specify `--order` with an autonomous strategy.

### Selection strategies

| Strategy | Rule |
|---|---|
| Fixed | Follow the supplied permutation, default small -> medium -> large |
| Nearest | Choose the unprocessed detected book with minimum Euclidean TCP-to-book distance |
| Cost | Choose the minimum sum of TCP-to-closed-handle, opened-handle-to-book and book-to-estimated-placement distances |

The cost policy is a greedy geometric heuristic, not an optimal
time or energy planner. All strategies use the same manipulation pipeline.

## Reproduce the strategy comparison

The supplied numerical reports are retained. Back them up before rerunning:
the original scripts overwrite results for the same seed and strategy.

```bash
mkdir -p results/logs
set -o pipefail
for seed in 42 43 44 45 46; do
  for strategy in fixed nearest cost; do
    python -u tests/test_book_vision_sorting.py --seed "$seed" --strategy "$strategy" --headless \
      2>&1 | tee "results/logs/book_${strategy}_seed_${seed}.log" || exit 1
  done
done
python tests/compare_sorting_strategies.py
```

### Archived experiment results

Recomputed from the latest JSON files in the supplied archive. The
initial_book records match across the three strategies within each seed.

| Strategy | Successful tasks | Books sorted | Mean simulation time (s) | Population SD (s) |
|---|---:|---:|---:|---:|
| Fixed | 5/5 | 15/15 | 1080.98 | 64.57 |
| Nearest | 5/5 | 15/15 | 1110.88 | 85.71 |
| Cost | 5/5 | 15/15 | 1086.24 | 110.48 |

All 15 strategy trials succeed (45/45 books); the six fixed permutations
for seed 42 also succeed in their latest saved results (6/6). These are
archived experimental outcomes, not new MuJoCo runs. The fixed order has
the lowest average simulation time in these five layouts; cost selection
is about 2.22% faster than nearest on average, but not faster than fixed.
The nearest seed-42 wall-clock time (1651.16 s) is unusually large and
retained as recorded, with no assumed cause. Wall-clock comparisons are
not used to claim algorithmic superiority.

Results and derived tables:
- `results/book_vision_sorting/seed_*/`: original task reports and layouts
- `results/book_vision_sorting/strategy_trials.csv`: 15 per-trial records
- `results/book_vision_sorting/strategy_summary.csv`: aggregate metrics
- `results/book_vision_sorting/seed42_order_summary.csv`: six permutations
- `results/book_vision_sorting/strategy_comparison.txt`: regenerated original comparison-script output

The CSV and text summaries are derived snapshots, not dynamically updated
by the original experiments. The provided comparison script reads the
current JSON results (and its paired-improvement metric compares fixed
against nearest only).

## Component validation

Run these as individual scripts (not via blanket pytest collection):
```bash
python tests/test_drawer_workspace.py
python tests/test_drawer_controller.py --level all --headless
python tests/test_book_geometry.py
python tests/test_book_workspace.py
python tests/test_book_perception.py
python tests/test_drawer_state_perception.py --level middle --opening 0
python tests/test_book_vision_pick.py --book small
python tests/test_book_vision_sorting_single.py --book large
python tests/test_book_target_selection.py
python tests/test_book_cost_selection.py
```

The other scripts in tests/ preserve the original book, drawer, payload,
placement, support, release and perception milestones. Flags vary by script.

## Project structure

- `src/`: 31 book-task modules, including shared robot, IK and planning code.
- `tests/`: 34 component/full-task/analysis scripts.
- `results/`: structured numerical reports and derived comparison tables.
- `universal-robots-ur5-mjcf/`, `mujoco_menagerie/`: original robot model
  paths, mesh assets, license and attribution notices.

## Distribution and validation

The original Python implementations and robot model files were copied
without algorithm changes. This package excludes unrelated fruit-task
scripts/modules, generated RGB/depth images, raw logs, archived backups,
Git internals, cache files and temporary documents. It preserves the
Task 3 structured results, including earlier component-test outcomes.
Keep the original full ZIP if you need raw experimental images or logs.
Third-party UR5 and Robotiq model notices and licenses must be retained
when redistributing.

Packaging checks: Python syntax, local import dependency closure, robot
XML mesh references, JSON parsing, and exact source/model file comparison
against the supplied ZIP. The nearest and cost synthetic selector tests
and the original strategy comparison script were executed in the
packaging environment. Full MuJoCo integration was not rerun there.
