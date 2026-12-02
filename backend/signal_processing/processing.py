from __future__ import annotations

import numpy as np
from scipy import signal


def bandpass_filter(x: np.ndarray, fs: int, low_hz: float = 0.5, high_hz: float = 50.0, order: int = 4) -> np.ndarray:
    nyquist = fs / 2.0
    high_hz = min(high_hz, nyquist * 0.95)
    if not 0 < low_hz < high_hz < nyquist:
        raise ValueError("Invalid band-pass frequencies")
    sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def compute_fft(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    magnitude = np.abs(np.fft.rfft(x)) / max(len(x), 1)
    return freqs, magnitude


def compute_spectrogram(x: np.ndarray, fs: int):
    return signal.spectrogram(x, fs=fs, nperseg=min(256, len(x)), noverlap=None)
