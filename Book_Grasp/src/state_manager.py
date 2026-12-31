import json
from pathlib import Path

import mujoco
import numpy as np


class StateManager:

    def __init__(self, project_root):

        self.root = Path(project_root)

        self.task1_dir = (
            self.root
            / "results"
            / "vision_sorting"
        )

    def get_seed_directory(self, seed):

        folder = self.task1_dir / f"seed_{seed}"

        if not folder.exists():

            raise FileNotFoundError(
                f"Task 1 result directory not found: {folder}"
            )

        return folder

    def load_fruits(self, seed):

        folder = self.get_seed_directory(seed)

        path = folder / "initial_fruits.json"

        with open(path, "r") as f:

            fruits = json.load(f)

        if len(fruits) != 10:

            raise ValueError(
                f"Expected 10 fruits, got {len(fruits)}"
            )

        print(
            f"Loaded {len(fruits)} fruits "
            f"from Task 1 seed {seed}"
        )

        return fruits

    def load_first_target(self, seed):

        folder = self.get_seed_directory(seed)

        with open(
            folder / "first_target.json",
            "r"
        ) as f:

            target = json.load(f)

        if target["seed"] != seed:

            raise ValueError(
                "First target seed mismatch"
            )

        print(
            "Loaded first target:",
            target["object_name"]
        )

        return target

    def load_task1_result(self, seed):

        folder = self.get_seed_directory(seed)

        with open(
            folder / "result.json",
            "r"
        ) as f:

            result = json.load(f)

        return result

    def restore_state(self, model, data, seed):

        folder = self.get_seed_directory(seed)

        path = folder / "initial_state.npz"

        with np.load(path) as saved:

            state = saved["state"].copy()

            state_spec = int(
                saved["state_spec"].item()
            )

            saved_seed = int(
                saved["seed"].item()
            )

            saved_nq = int(saved["nq"].item())
            saved_nv = int(saved["nv"].item())
            saved_nu = int(saved["nu"].item())

        # ==============================
        # 1. 检查随机种子
        # ==============================

        if saved_seed != seed:

            raise ValueError(
                "Saved state seed mismatch"
            )

        # ==============================
        # 2. 检查模型结构
        # ==============================

        if (
            model.nq != saved_nq
            or model.nv != saved_nv
            or model.nu != saved_nu
        ):

            raise ValueError(
                "Model structure does not match Task 1"
            )

        # ==============================
        # 3. 检查状态向量
        # ==============================

        expected_size = mujoco.mj_stateSize(
            model,
            state_spec
        )

        if state.shape != (expected_size,):

            raise ValueError(
                f"State size mismatch: "
                f"{state.shape}, "
                f"expected ({expected_size},)"
            )

        if not np.isfinite(state).all():

            raise ValueError(
                "Invalid values in saved state"
            )

        # ==============================
        # 4. 恢复仿真状态
        # ==============================

        mujoco.mj_setState(
            model,
            data,
            state,
            state_spec
        )

        # ==============================
        # 5. 验证恢复结果
        # ==============================

        restored_state = np.zeros_like(state)

        mujoco.mj_getState(
            model,
            data,
            restored_state,
            state_spec
        )

        state_error = np.max(
            np.abs(
                restored_state - state
            )
        )

        print("\n===== State Restore =====")

        print("Seed:", seed)

        print("State size:", expected_size)

        print("Model nq:", model.nq)
        print("Model nv:", model.nv)
        print("Model nu:", model.nu)

        print(
            "Maximum state error:",
            state_error
        )

        if state_error > 1e-10:

            raise RuntimeError(
                "State restoration verification failed"
            )

        # 更新运动学及派生状态
        mujoco.mj_forward(model, data)

        print(
            "Restored simulation time:",
            data.time
        )

        print("State restore success: True")

        return True