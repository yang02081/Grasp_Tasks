import numpy as np


class RRTConnect:

    def __init__(
        self,
        collision_checker,
        joint_limits,
        step_size=0.15,
        max_iterations=2000,
        seed=42
    ):

        self.checker = collision_checker

        self.lower = joint_limits[:, 0]
        self.upper = joint_limits[:, 1]

        self.step_size = step_size
        self.max_iterations = max_iterations

        self.rng = np.random.default_rng(seed)

    def sample(self):

        return self.rng.uniform(
            self.lower,
            self.upper
        )

    def nearest(self, tree, q):

        distances = [
            np.linalg.norm(node["q"] - q)
            for node in tree
        ]

        return int(np.argmin(distances))

    def extend(self, tree, target):

        nearest_id = self.nearest(
            tree, target
        )

        q_near = tree[nearest_id]["q"]

        direction = target - q_near

        distance = np.linalg.norm(direction)

        if distance < 1e-9:
            return "REACHED", nearest_id

        if distance <= self.step_size:

            q_new = target.copy()

        else:

            q_new = (
                q_near
                + direction / distance
                * self.step_size
            )

        if np.any(q_new < self.lower):
            return "TRAPPED", None

        if np.any(q_new > self.upper):
            return "TRAPPED", None

        # 检查整个连接边，而不仅是终点
        if not self.checker.edge_valid(
            q_near, q_new
        ):

            return "TRAPPED", None

        tree.append({
            "q": q_new.copy(),
            "parent": nearest_id
        })

        new_id = len(tree) - 1

        if distance <= self.step_size:

            return "REACHED", new_id

        return "ADVANCED", new_id

    def connect(self, tree, target):

        while True:

            status, index = self.extend(
                tree, target
            )

            if status != "ADVANCED":

                return status, index

    def trace_path(self, tree, index):

        path = []

        while index is not None:

            path.append(
                tree[index]["q"].copy()
            )

            index = tree[index]["parent"]

        return path[::-1]

    def shortcut(self, path, attempts=100):

        path = list(path)

        for _ in range(attempts):

            if len(path) <= 2:
                break

            i, j = sorted(
                self.rng.choice(
                    len(path),
                    size=2,
                    replace=False
                )
            )

            if j <= i + 1:
                continue

            if self.checker.edge_valid(
                path[i], path[j]
            ):

                path = (
                    path[:i + 1] + path[j:]
                )

        return np.asarray(path)

    def plan(self, start, goal):

        start = np.asarray(start, dtype=float)
        goal = np.asarray(goal, dtype=float)

        if not self.checker.is_valid(start):

            print("RRT start configuration collision")

            print(self.checker.last_collision)

            return None

        if not self.checker.is_valid(goal):

            print("RRT goal configuration collision")

            print(self.checker.last_collision)

            return None

        # 首先尝试直接连接
        if self.checker.edge_valid(start, goal):

            print("Direct joint-space path is valid")

            return np.array([start, goal])

        tree_a = [{
            "q": start.copy(),
            "parent": None
        }]

        tree_b = [{
            "q": goal.copy(),
            "parent": None
        }]

        a_is_start = True

        for iteration in range(
            self.max_iterations
        ):

            # 适当增加目标采样概率
            if self.rng.random() < 0.15:

                q_random = tree_b[0]["q"].copy()

            else:

                q_random = self.sample()

            status_a, index_a = self.extend(
                tree_a,
                q_random
            )

            if status_a != "TRAPPED":

                q_new = tree_a[index_a]["q"]

                status_b, index_b = self.connect(
                    tree_b,
                    q_new
                )

                if status_b == "REACHED":

                    path_a = self.trace_path(
                        tree_a,
                        index_a
                    )

                    path_b = self.trace_path(
                        tree_b,
                        index_b
                    )

                    if a_is_start:

                        path = (
                            path_a
                            + path_b[::-1][1:]
                        )

                    else:

                        path = (
                            path_b
                            + path_a[::-1][1:]
                        )

                    path = self.shortcut(path)

                    print(
                        "RRT-Connect successful"
                    )

                    print(
                        "Iterations:",
                        iteration + 1
                    )

                    print(
                        "Path nodes:",
                        len(path)
                    )

                    return path

            # 交换两棵搜索树
            tree_a, tree_b = tree_b, tree_a

            a_is_start = not a_is_start

        print("RRT-Connect planning failed")

        return None