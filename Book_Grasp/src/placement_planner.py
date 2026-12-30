import numpy as np


class PlacementPlanner:

    def __init__(self, bin_map):

        self.bin_map = bin_map

        self.occupied = {
            "apple": 0,
            "orange": 0,
            "banana": 0
        }

        self.slots = {

            "apple": [
                [-0.045, -0.065],
                [ 0.045, -0.065],
                [-0.045,  0.065],
                [ 0.045,  0.065]
            ],

            "orange": [
                [-0.045, -0.065],
                [ 0.045, -0.065],
                [-0.045,  0.065],
                [ 0.045,  0.065]
            ],

            "banana": [
                [0, -0.09],
                [0, -0.03],
                [0,  0.03],
                [0,  0.09]
            ]
        }

    def get_next_position(self, fruit_type):

        index = self.occupied[fruit_type]

        slots = self.slots[fruit_type]

        if index >= len(slots):

            raise RuntimeError(
                f"{fruit_type} bin is full"
            )

        center = np.asarray(
            self.bin_map[fruit_type]
        )

        offset = np.asarray(
            slots[index]
        )

        position = center + offset

        return position

    def confirm_placement(self, fruit_type):

        self.occupied[fruit_type] += 1