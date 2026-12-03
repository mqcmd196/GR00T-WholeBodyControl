"""Carry a recently stationary ankle through a short gap in a 50 Hz world-space SIM recording."""

from collections import deque

import numpy as np


class PlantedAnkles:
    def __init__(self):
        self.history = [deque(maxlen=4), deque(maxlen=4)]
        self.last = [None, None]
        self.gaps = [0, 0]
        self.stationary = [False, False]
        self.filled = [0, 0]

    def update(self, position, rotation, valid):
        available = np.ones(2, dtype=bool) if valid is None else np.asarray(valid)
        if (
            position.shape != (5, 3)
            or rotation.shape != (5, 4)
            or available.shape != (2,)
            or available.dtype != bool
        ):
            raise ValueError("Expected five measurement poses and two ankle availability flags")
        position, rotation, available = position.copy(), rotation.copy(), available.copy()
        for side, tracked in enumerate(available):
            sensor = 3 + side
            if tracked:
                if self.gaps[side]:
                    self.history[side].clear()
                self.gaps[side] = 0
                self.last[side] = (position[sensor].copy(), rotation[sensor].copy())
                samples = self.history[side]
                samples.append(position[sensor].copy())
                self.stationary[side] = (
                    len(samples) == 4 and np.max(np.linalg.norm(np.diff(samples, axis=0), axis=1)) <= 0.12 / 50
                )
            else:
                self.gaps[side] += 1
                if self.stationary[side] and self.gaps[side] <= 20:
                    position[sensor], rotation[sensor] = self.last[side]
                    available[side] = True
                    self.filled[side] += 1
        return position, rotation, available
