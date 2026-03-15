from typing import Tuple

import numpy as np
from scipy.signal import butter, filtfilt


def bandpass_filter(signal: np.ndarray, fs: float, low_hz: float = 0.7, high_hz: float = 4.0, order: int = 3) -> np.ndarray:
    if signal.size < 3:
        return signal
    nyq = 0.5 * fs
    low = low_hz / nyq
    high = high_hz / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)


def compute_fft(signal: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    if signal.size == 0:
        return np.array([]), np.array([])
    n = signal.size
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spectrum = np.abs(np.fft.rfft(signal))
    return freqs, spectrum


def estimate_bpm(freqs: np.ndarray, spectrum: np.ndarray, low_hz: float = 0.7, high_hz: float = 4.0) -> Tuple[float, float]:
    if freqs.size == 0:
        return 0.0, 0.0
    idx = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(idx):
        return 0.0, 0.0
    band_freqs = freqs[idx]
    band_spec = spectrum[idx]
    peak_idx = np.argmax(band_spec)
    peak_freq = band_freqs[peak_idx]
    peak_power = band_spec[peak_idx]
    bpm = peak_freq * 60.0
    return bpm, peak_power
