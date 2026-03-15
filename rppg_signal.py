from dataclasses import dataclass
from typing import List, Tuple
import time

import numpy as np


@dataclass
class RPPGBuffer:
    max_seconds: float = 10.0
    values: List[float] = None
    timestamps: List[float] = None

    def __post_init__(self):
        if self.values is None:
            self.values = []
        if self.timestamps is None:
            self.timestamps = []

    def add_value(self, value: float, ts: float = None) -> None:
        if ts is None:
            ts = time.time()
        self.values.append(float(value))
        self.timestamps.append(float(ts))
        self._trim()

    def _trim(self) -> None:
        if not self.timestamps:
            return
        cutoff = self.timestamps[-1] - self.max_seconds
        idx = 0
        for i, t in enumerate(self.timestamps):
            if t >= cutoff:
                idx = i
                break
        if idx > 0:
            self.values = self.values[idx:]
            self.timestamps = self.timestamps[idx:]

    def get_series(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.values:
            return np.array([]), np.array([])
        ts = np.array(self.timestamps)
        vals = np.array(self.values)
        ts = ts - ts[0]
        return ts, vals


def extract_green_mean(frame_bgr: np.ndarray, mask: np.ndarray) -> float:
    green = frame_bgr[:, :, 1]
    if mask is None or mask.sum() == 0:
        return float(np.mean(green))
    roi_vals = green[mask > 0]
    if roi_vals.size == 0:
        return float(np.mean(green))
    return float(np.mean(roi_vals))
