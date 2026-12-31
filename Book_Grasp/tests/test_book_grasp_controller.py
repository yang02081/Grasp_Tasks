"""Step 11.7.5: independent regression; optional shared-scene drawer-open + pick."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_robot import build_robot
from build_book_scene import add_book_scene
from robot_controller import RobotController
from book_grasp_controller import BookGraspController, BookStateError

BOOK_LEVELS = {"small": "top", "medium": "middle", "large": "bottom"}


def assert_rejected_without_motion(data, fn):
    before = (float(data.time), data.qpos.copy(), data.qvel.copy(), data.ctrl.copy())
    try:
        fn()
    except BookStateError as exc:
        if (float(data.time) != before[0]
                or not np.array_equal(data.qpos, before[1])
                or not np.array_equal(data.qvel, before[2])
                or not np.array_equal(data.ctrl, before[3])):
            raise RuntimeError("Rejected operation changed live state") from exc
        return {"success": True, "reason": str(exc)}
    raise RuntimeError("Expected operation to be rejected")


def run_one(book, args):
    name = f"book_{book}"
    output_dir = ROOT / "results" / "book_grasp_controller"
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_drawer_open" if args.open_drawer else ""
    output = output_dir / f"{book}{suffix}.json"
    report = {"book": name, "open_drawer_first": args.open_drawer,
              "test_success": False}
    start_wall = time.perf_counter()
    controller = None
    data = None
    try:
        model, data = build_robot(scene_builder=add_book_scene)
        robot = RobotController(model, data)
        robot.open_gripper()
        for _ in range(int(np.ceil(1.0 / model.opt.timestep))):
            robot.step()
        mujoco.mj_forward(model, data)
        if args.headless:
            context = nullcontext(None)
        else:
            from mujoco import viewer as viewer_module
            context = viewer_module.launch_passive(model, data)
        with context as viewer:
            if args.open_drawer:
                from drawer_controller import DrawerController
                drawer = DrawerController(model, data, viewer, robot=robot,
                                          waypoint_duration=args.duration)
                report["drawer_open"] = drawer.open_drawer(BOOK_LEVELS[book])
                if not drawer.is_open(BOOK_LEVELS[book]):
                    raise RuntimeError("Drawer not open before picking")
            else:
                drawer = None
            controller = BookGraspController(model, data, viewer, robot=robot,
                                             waypoint_duration=args.duration)
            assert controller.data is data and controller.robot is robot
            if drawer is not None:
                assert drawer.data is controller.data
            drawer_qpos = [int(model.jnt_qposadr[model.joint(f"{l}_drawer_slide").id])
                           for l in BOOK_LEVELS.values()]
            before_drawers = data.qpos[drawer_qpos].copy()
            report["pick"] = controller.pick(name)
            report["held_book"] = controller.get_held_book()
            report["grasp_verification"] = controller.verify_grasp()
            report["duplicate_pick_guard"] = assert_rejected_without_motion(
                data, lambda: controller.pick(name))
            report["release_guard"] = assert_rejected_without_motion(
                data, controller.release_book)
            drawer_change = float(np.max(np.abs(data.qpos[drawer_qpos] - before_drawers)))
            report["max_drawer_displacement_mm"] = drawer_change * 1000
            report["test_success"] = bool(
                report["pick"]["success"] and report["held_book"] == name
                and report["grasp_verification"]["success"]
                and report["duplicate_pick_guard"]["success"]
                and report["release_guard"]["success"]
                and drawer_change <= 0.005
                and (drawer is None or drawer.is_open(BOOK_LEVELS[book])))
            if not report["test_success"]:
                raise RuntimeError("Controller regression verification failed")
            print("\n===== FINAL RESULT =====")
            for key, value in report["pick"].items():
                print(f"{key}: {value}")
            print("Held book:", report["held_book"])
            print("Duplicate pick rejected:", report["duplicate_pick_guard"]["success"])
            print("Unsupported release rejected:", report["release_guard"]["success"])
            print("Test success:", report["test_success"])
            if viewer is not None and not args.exit_on_finish:
                print("Test finished. Close viewer to exit.")
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.02)
    except Exception as exc:
        report["failure_reason"] = f"{type(exc).__name__}: {exc}"
        report["test_success"] = False
        print("Test success: False")
        print("Failure reason:", report["failure_reason"])
    finally:
        if data is not None:
            report["final_simulation_time_s"] = float(data.time)
        if controller is not None:
            report["tracked_held_book"] = controller.get_held_book()
            report["controller_faulted"] = bool(controller.faulted)
        report["wall_clock_time_s"] = time.perf_counter() - start_wall
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Results saved:", output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", choices=[*BOOK_LEVELS, "all"], default="small")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=0.15)
    parser.add_argument("--open-drawer", action="store_true",
                        help="Optional integration test: open matching drawer, then pick")
    parser.add_argument("--exit-on-finish", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be positive and finite")
    books = list(BOOK_LEVELS) if args.book == "all" else [args.book]
    results = [run_one(book, args) for book in books]
    passed = sum(r["test_success"] for r in results)
    print("\n===== CONTROLLER SUMMARY =====")
    print(f"Passed books: {passed}/{len(books)}")
    print("Test success:", passed == len(books))
    if args.book == "all":
        name = "all_drawer_open.json" if args.open_drawer else "all.json"
        path = ROOT / "results" / "book_grasp_controller" / name
        path.write_text(json.dumps({"trials": results, "passed": passed,
                                    "test_success": passed == len(books)},
                                   indent=2, ensure_ascii=False), encoding="utf-8")
        print("Summary saved:", path)
    return 0 if passed == len(books) else 1


if __name__ == "__main__":
    raise SystemExit(main())
