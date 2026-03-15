from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class DecisionResult:
    status: str
    bpm: float
    confidence: float


class DecisionModel:
    def __init__(self, min_samples: int = 150, bpm_range: Tuple[float, float] = (40.0, 180.0), snr_threshold: float = 2.0):
        self.min_samples = min_samples
        self.bpm_range = bpm_range
        self.snr_threshold = snr_threshold

    def decide(self, signal: np.ndarray, freqs: np.ndarray, spectrum: np.ndarray, bpm: float, peak_power: float) -> DecisionResult:
        if signal.size < self.min_samples:
            return DecisionResult(status='Insufficient Data', bpm=bpm, confidence=0.0)
        if bpm < self.bpm_range[0] or bpm > self.bpm_range[1]:
            return DecisionResult(status='Spoof Detected', bpm=bpm, confidence=0.0)

        if spectrum.size == 0:
            return DecisionResult(status='Spoof Detected', bpm=bpm, confidence=0.0)
        median_power = float(np.median(spectrum))
        snr = peak_power / (median_power + 1e-6)

        if snr >= self.snr_threshold:
            confidence = min(1.0, (snr - self.snr_threshold) / self.snr_threshold + 0.5)
            return DecisionResult(status='Verified Human', bpm=bpm, confidence=confidence)
        return DecisionResult(status='Spoof Detected', bpm=bpm, confidence=0.1)
