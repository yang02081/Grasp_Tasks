# Book_Grasp — DrawerController (Step 11.6.4–11.6.5)

## 安装

这个增量包只新增以下三个 Python 文件，不替换模型、原测试或机器人控制器：

- `src/drawer_path_planner.py`：局部抽屉轨迹、连续 IK、碰撞检查和全局转移连接；
- `src/drawer_controller.py`：物理抓取开合、双侧接触检查、滑移诊断和软件互锁；
- `tests/test_drawer_controller.py`：单个或三层抽屉连续开合测试、JSON 结果。

在 Ubuntu 中将 ZIP 解压到已有 `~/Projects/Book_Grasp` 根目录：

```bash
cd ~/Projects/Book_Grasp
unzip -n ~/Downloads/Book_Grasp_DrawerController.zip
mkdir -p results/logs
```

已有同名文件时 `-n` 不会覆盖，请先比较差异。保留原 `test_drawer_workspace.py` 和 `test_drawer_cycle.py`，用于回归对照。依赖原项目的 `build_robot.py`、`build_book_scene.py`、`robot_controller.py`、`rrt_connect.py`，以及 MuJoCo、NumPy、SciPy 和原模型资源。

## 推荐测试顺序

```bash
set -o pipefail
python -u tests/test_drawer_controller.py --level bottom --headless 2>&1 | tee results/logs/drawer_controller_bottom.log
python -u tests/test_drawer_controller.py --level top --headless 2>&1 | tee results/logs/drawer_controller_top.log
python -u tests/test_drawer_controller.py --level middle --headless 2>&1 | tee results/logs/drawer_controller_middle.log
python -u tests/test_drawer_controller.py --level all --headless 2>&1 | tee results/logs/drawer_controller_all.log
```

观看完整过程：`python tests/test_drawer_controller.py --level all`。若需自动退出，增加 `--exit-on-finish`。
JSON 默认写入 `results/drawer_controller/bottom.json`、`top.json`、`middle.json`、`all.json`，重复测试会覆盖对应 JSON，可以用 `--output` 指定其他文件。

## 基线与判据

| 抽屉 | pitch | flip |
|---|---:|---|
| top | 0° | False |
| middle | 0° | False |
| bottom | 30° | False |

默认保持现有模型摩擦参数，局部路点 0.15 s，5 mm 间隔，预抓取距离 80 mm。
原模型 travel 为 190 mm，开至至少 180 mm；关闭绝对位移不超过 5 mm；两侧法向力分别大于 0.1 N；接近误差不超过 5 mm；局部规划位置误差不超过 5 mm，姿态误差不超过 2°，相邻路点关节变化不超过 8°。运行时非允许碰撞检查使用 0.1 mm 穿透阈值。额外的滑移提前停止判据：相对位移超过 5 mm 且至少一侧失去接触。所有成功操作须释放后位置仍满足阈值，且其余抽屉保持关闭。互锁挑战须在不推进仿真时间的情况下拒绝开启第二个抽屉。

可选参数：`--duration 0.15`、`--pitch 30`（仅单个抽屉）、`--flip`、`--pad-friction 2.0`（仅当你的已成功基线明确使用该值时）、`--no-slip-abort`（排查新提前停止逻辑时使用，其余验收检查仍执行）。

## 后续复用

在原项目初始化模型和场景后：

```python
from drawer_controller import DrawerController

drawer = DrawerController(model, data, viewer=None)
drawer.open_drawer("top")
# TODO: 书本抓取和放置，完成并撤离，确保夹爪为空
drawer.close_drawer("top")
```

控制器使用同一 live MjData，局部规划在独立 MjData 中修改 qpos 以检查假设位姿。运行阶段不直接重置抽屉或机械臂 qpos，不对抽屉添加驱动器。与旧测试不同，预抓取的初始构型由控制指令驱动到达，优先直连、否则复用现有 RRTConnect。保留旧局部线性关节指令插值和开合停留时间；增加预抓取转移后的检查，预操作稳定等待及滑移检测。运行时碰撞检查为离散采样，非连续无碰撞证明。互锁为软件互锁，不是物理联锁。控制器调用前必须确保夹爪为空，当前仍依赖仿真把手 site 与抽屉滑轨 qpos，而非视觉定位。失败会终止轨迹并将当前关节位置作为保持目标，不自动松开把手或恢复。

## 验证状态

已完成三个文件的 Python py_compile，以及模拟数据下三层开合路点几何、旋转矩阵、规划场景隔离和互锁拒绝逻辑的测试。上传源码未包含完整机器人/mesh、场景构建和 RRTConnect 实现，当前执行环境也没有 MuJoCo，故尚未完成真实仿真动力学、RRTConnect 集成和三层连续操作回归测试。上述阈值是目标而非实测结果。
