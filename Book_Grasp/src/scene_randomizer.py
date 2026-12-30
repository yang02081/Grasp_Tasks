import numpy as np


class SceneRandomizer:

    def __init__(self, seed=42):

        self.seed = seed

        self.rng = np.random.default_rng(seed)

    def generate(self, num_fruits=10):

        if num_fruits != 10:
            raise ValueError("This scene expects 10 fruits")

        # 每种水果至少3个
        fruit_types = (
            ["apple"] * 3
            + ["orange"] * 3
            + ["banana"] * 3
        )

        # 随机增加一个水果
        extra_type = self.rng.choice([
            "apple",
            "orange",
            "banana"
        ])

        fruit_types.append(str(extra_type))

        self.rng.shuffle(fruit_types)

        # 先安排香蕉，避免大型水果没有足够空间
        fruit_types.sort(
            key=lambda x: x != "banana"
        )

        # 多次尝试生成无重叠场景
        for scene_attempt in range(100):

            fruits = []

            counts = {
                "apple": 0,
                "orange": 0,
                "banana": 0
            }

            for fruit_type in fruit_types:

                scale = float(
                    self.rng.uniform(0.85, 1.15)
                )

                yaw = float(
                    self.rng.uniform(-np.pi, np.pi)
                )

                # 保守的水平包围半径
                base_radius = {
                    "apple": 0.030,
                    "orange": 0.028,
                    "banana": 0.079
                }[fruit_type]

                radius = base_radius * scale

                # 水果的初始中心高度
                base_height = {
                    "apple": 0.0285,
                    "orange": 0.028,
                    "banana": 0.014
                }[fruit_type]

                z = (
                    0.10
                    + base_height * scale
                    + 0.002
                )

                position_found = False

                for attempt in range(1000):

                    x = float(
                        self.rng.uniform(0.30, 0.69)
                    )

                    y = float(
                        self.rng.uniform(0.02, 0.36)
                    )

                    position = np.array([
                        x, y, z
                    ])

                    valid = True

                    for other in fruits:

                        distance = np.linalg.norm(
                            position[:2]
                            - np.array(
                                other["position"][:2]
                            )
                        )

                        min_distance = (
                            radius
                            + other["bounding_radius"]
                            + 0.025
                        )

                        if distance < min_distance:

                            valid = False
                            break

                    if valid:

                        name = (
                            f"{fruit_type}_"
                            f"{counts[fruit_type]}"
                        )

                        fruits.append({
                            "name": name,
                            "type": fruit_type,
                            "position": position.tolist(),
                            "scale": scale,
                            "yaw": yaw,
                            "bounding_radius": radius
                        })

                        counts[fruit_type] += 1

                        position_found = True

                        break

                if not position_found:
                    break

            if len(fruits) == num_fruits:

                self.rng.shuffle(fruits)

                return fruits

        raise RuntimeError(
            "Cannot generate a collision-free scene"
        )