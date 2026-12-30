import mujoco
import numpy as np


class TaskPlanner:

    def __init__(self, robot, fruits):

        self.robot = robot

        self.model = robot.model
        self.data = robot.data

        self.fruits = {
            fruit["name"]: fruit
            for fruit in fruits
        }

        self.pending = list(
            self.fruits.keys()
        )

        self.completed = []

        self.failed = []

        self.first_target = None

    def select_target(self):

        if not self.pending:
            return None

        mujoco.mj_forward(
            self.model, self.data
        )

        tcp = self.robot.get_tcp_position()

        scores = {}

        for name in self.pending:

            body_id = self.model.body(name).id

            position = self.data.xpos[body_id]

            scores[name] = np.linalg.norm(
                position - tcp
            )

        target = min(
            scores,
            key=scores.get
        )

        if self.first_target is None:

            self.first_target = target

        return target

    def mark_success(self, name):

        self.pending.remove(name)

        self.completed.append(name)

    def mark_failure(self, name):

        self.pending.remove(name)

        self.failed.append(name)

    def is_finished(self):

        return len(self.pending) == 0

    def is_successful(self):

        return (
            self.is_finished()
            and len(self.completed)
            == len(self.fruits)
        )