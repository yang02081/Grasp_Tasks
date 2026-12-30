# Task 2 — Dynamic Vision-Based Fruit Sorting

UR5 + Robotiq 2F-85 in MuJoCo. A simulated target displacement during the
approach triggers visual tracking, motion interruption and re-planning
before the robot completes the sorting task.

## Setup
Use the original Ubuntu Conda environment if available:
```bash
conda activate fruit_sorting
cd ~/Projects/Task_2
```
Alternatively, install dependencies into an isolated Python environment:
```bash
python -m pip install -r requirements.txt
```
The original dependency versions were not supplied. The requirements list
is inferred from imports, not a tested environment lockfile. MuJoCo's
RGB-D renderer requires a working OpenGL backend even in headless mode.
On a suitable Linux system, set `MUJOCO_GL=egl` if needed.

## Run the full dynamic sorting task
```bash
python -u tests/test_dynamic_sorting.py --seed 42 --headless
```
Omit `--headless` to display the simulation. Task 2 requires disturbance:
do not pass `--no-disturbance` to the full dynamic sorting entry point.
To repeat all five supplied seeds:
```bash
mkdir -p results/logs
set -o pipefail
for seed in 42 43 44 45 46; do
    python -u tests/test_dynamic_sorting.py --seed "$seed" --headless \
        2>&1 | tee "results/logs/dynamic_sorting_seed_${seed}.log" || break
done
```

## Validation scripts
| Script | Purpose |
|---|---|
| tests/test_state_restore.py | Restore Task 1 reference scene/state |
| tests/test_disturbance.py | Apply disturbance |
| tests/test_target_tracker.py | Visual target tracking and displacement |
| tests/test_motion_interrupt.py | Interrupt motion; add --no-disturbance for control trial |
| tests/test_dynamic_pick.py | Dynamic pick validation |
| tests/test_dynamic_sorting.py | End-to-end dynamic sorting |
| tests/test_vision_sorting.py | Regenerate Task 1 reference data (if needed) |
| tests/summarize_task1.py | Summarize Task 1 baseline |

All scripts accept `--seed` except the summary script. Only the
vision sorting, motion interrupt, dynamic pick and dynamic sorting
scripts support `--headless` among these validation scripts.

## Reference data and experiment results
Task 2 restores the exact Task 1 state and first target, so
`results/vision_sorting/seed_42` through `seed_46` contain the original
`initial_fruits.json`, `first_target.json`, `initial_state.npz` and
`result.json`. Do not delete or relocate these directories. For a new seed,
first run `python -u tests/test_vision_sorting.py --seed SEED --headless`
(replace SEED with an integer) and verify a successful baseline.

Original numerical Task 2 results are included under `results/`; the
five dynamic sorting trials in the provided archive report 5/5 successful
tasks and 50/50 sorted fruits. `results/dynamic_sorting/task2_summary.csv`
is derived from the supplied result JSON files. Re-running a test can
overwrite its previous results; back them up first.

## Models and attribution
Model assets and original license/notice files are retained in their
original relative paths under `universal-robots-ur5-mjcf/` and
`mujoco_menagerie/`. The former includes the UR5 source notice, and the
latter includes the Robotiq model license and accompanying documentation.
Keep these notices when distributing. Third-party assets are not original
project code.

## Packaging notes
Extracted from Fruit_Sorting.zip. The retained Python sources and model
files were copied without modifying the algorithms. Task 1 baseline
scripts are kept to enable reproduction; unrelated static-only tests,
backup directories, nested Git metadata, Python caches, and generated
experiment images/logs are excluded. The archive was checked for
Python syntax, local imports, XML asset references, and saved reference
data. Full MuJoCo execution was not repeated in the packaging environment.
