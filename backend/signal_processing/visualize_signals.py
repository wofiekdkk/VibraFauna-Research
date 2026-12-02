import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

ANIMALS = ["cow", "wild_boar", "human", "deer"]
DATA_DIR = os.path.abspath("../data/simulated")
OUTPUT_DIR = os.path.abspath("../data/visualizations")

os.makedirs(OUTPUT_DIR, exist_ok=True)

fig, axes = plt.subplots(len(ANIMALS), 3, figsize=(18, 14))

for row, animal in enumerate(ANIMALS):
    path = os.path.join(DATA_DIR, f"{animal}_vibration.npz")

    data = np.load(path)
    t = data["time"]
    signal = data["signal"]

    # Sampling frequency
    if len(t) > 1:
        fs = 1.0 / (t[1] - t[0])
    else:
        fs = 100.0

    # 1. Raw waveform
    axes[row, 0].plot(t, signal)
    axes[row, 0].set_title(f"{animal} - Raw Vibration")
    axes[row, 0].set_xlabel("Time (s)")
    axes[row, 0].set_ylabel("Amplitude")
    axes[row, 0].grid(True, alpha=0.3)

    # 2. FFT
    n = len(signal)
    freqs = np.fft.rfftfreq(n, d=1 / fs)
    fft_values = np.abs(np.fft.rfft(signal))

    axes[row, 1].plot(freqs, fft_values)
    axes[row, 1].set_xlim(0, min(100, fs / 2))
    axes[row, 1].set_title(f"{animal} - Frequency Spectrum")
    axes[row, 1].set_xlabel("Frequency (Hz)")
    axes[row, 1].set_ylabel("Magnitude")
    axes[row, 1].grid(True, alpha=0.3)

    # 3. Spectrogram
    f, tt, Sxx = spectrogram(signal, fs=fs, nperseg=256, noverlap=128)

    axes[row, 2].pcolormesh(tt, f, 10 * np.log10(Sxx + 1e-12), shading="auto")
    axes[row, 2].set_ylim(0, min(100, fs / 2))
    axes[row, 2].set_title(f"{animal} - Spectrogram")
    axes[row, 2].set_xlabel("Time (s)")
    axes[row, 2].set_ylabel("Frequency (Hz)")

plt.tight_layout()

output_path = os.path.join(OUTPUT_DIR, "vibration_analysis.png")
plt.savefig(output_path, dpi=200)
plt.show()

print(f"\nVisualization saved to:")
print(output_path)
