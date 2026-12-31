"""Step 11.6.4/11.6.5: one live scene, physical open/close and interlock test."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drawer_controller import DrawerController, DrawerStateError
from drawer_path_planner import LEVELS, DRAWER_GRASP_CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=[*LEVELS, "all"], default="all")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=0.15)
    parser.add_argument("--pitch", type=float, default=None)
    parser.add_argument("--flip", action="store_true", default=None)
    parser.add_argument("--pad-friction", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42, help="local IK candidate seed")
    parser.add_argument("--no-slip-abort", action="store_true",
                        help="regression diagnosis only; other checks remain enabled")
    parser.add_argument("--exit-on-finish", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.level == "all" and (args.pitch is not None or args.flip is not None):
        parser.error("Pose overrides require one --level")
    if args.duration <= 0:
        parser.error("Duration must be positive")

    from build_robot import build_robot
    from build_book_scene import add_book_scene
    model, data = build_robot(scene_builder=add_book_scene)
    config = {k: dict(v) for k, v in DRAWER_GRASP_CONFIG.items()}
    if args.level != "all":
        if args.pitch is not None:
            config[args.level]["pitch_deg"] = args.pitch
        if args.flip is not None:
            config[args.level]["flip"] = args.flip
    selected = list(LEVELS) if args.level == "all" else [args.level]
    output = args.output or ROOT / "results" / "drawer_controller" / f"{args.level}.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.headless:
        context = nullcontext(None)
    else:
        import mujoco.viewer
        context = mujoco.viewer.launch_passive(model, data)

    report = {"levels": selected, "grasp_config": config,
              "duration_s": args.duration, "pad_friction_override": args.pad_friction,
              "seed": args.seed, "cycles": [], "interlock_checks": [],
              "test_success": False}
    wall_start = time.perf_counter()
    sim_start = float(data.time)
    with context as viewer:
        dc = DrawerController(model, data, viewer, grasp_config=config,
                              waypoint_duration=args.duration,
                              pad_friction=args.pad_friction, seed=args.seed,
                              slip_threshold=None if args.no_slip_abort else 0.005)
        try:
            if not all(dc.is_closed(l) for l in LEVELS):
                raise RuntimeError("Expected initially closed drawers")
            print("Initial drawer states:", dc.get_drawer_states())
            for level in selected:
                cycle = {"level": level, "success": False}
                report["cycles"].append(cycle)
                cycle["open"] = dc.open_drawer(level)

                # Verify software interlock without sending any new motion.
                blocked_level = next(l for l in LEVELS if l != level)
                t = float(data.time)
                try:
                    dc.open_drawer(blocked_level)
                except DrawerStateError as exc:
                    ok = (float(data.time) == t and dc.is_open(level)
                          and all(dc.is_closed(l) for l in LEVELS if l != level))
                    report["interlock_checks"].append({
                        "opened": level, "blocked": blocked_level,
                        "success": bool(ok), "reason": str(exc)})
                    print("Interlock rejection without advancing simulation:", ok)
                    if not ok:
                        raise RuntimeError("Interlock altered scene or time")
                else:
                    raise RuntimeError("Interlock failed to reject another drawer")

                cycle["close"] = dc.close_drawer(level)
                cycle["success"] = True
                print(f"===== {level.upper()} CYCLE SUCCESS: True =====")
            report["test_success"] = (
                all(dc.is_closed(l) for l in LEVELS)
                and len(report["cycles"]) == len(selected)
                and all(c["success"] for c in report["cycles"])
                and all(c["success"] for c in report["interlock_checks"]))
            if not report["test_success"]:
                raise RuntimeError("Final multi-drawer verification failed")
        except Exception as exc:
            report["failure_reason"] = str(exc)
            raise
        finally:
            report["final_states"] = dc.get_drawer_states()
            report["simulation_time_s"] = float(data.time) - sim_start
            report["final_simulation_time_s"] = float(data.time)
            report["wall_clock_time_s"] = time.perf_counter()-wall_start
            output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print("\n===== FINAL RESULT =====")
            print("Successful cycles:", sum(c["success"] for c in report["cycles"]),
                  "/", len(selected))
            print("Test success:", report["test_success"])
            print("Results saved:", output)

        if viewer is not None and not args.exit_on_finish:
            print("Test finished. Close viewer to exit.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.02)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
