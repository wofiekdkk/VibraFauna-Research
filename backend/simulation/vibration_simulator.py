"""
VibraFauna - Enhanced Virtual Ground-Vibration Simulator
--------------------------------------------------------
Synthetic prototype only: the signals are NOT real animal measurements.
They are designed to create controllable footstep/gait-like patterns for
testing the software pipeline before real sensor data is available.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "simulated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Sampling and recording settings
FS = 1000.0          # samples/second
DURATION = 20.0      # seconds
RNG = np.random.default_rng(42)

# These are synthetic parameters for simulation, not biological ground truth.
ANIMAL_PROFILES = {
    "cow": {
        "step_rate": 1.25,       # steps/s
        "step_jitter": 0.10,
        "pulse_width": 0.10,
        "strength": 1.00,
        "low_freq": 4.0,
        "harmonics": [8.0, 14.0, 22.0],
        "variability": 0.18,
    },
    "wild_boar": {
        "step_rate": 2.30,
        "step_jitter": 0.07,
        "pulse_width": 0.065,
        "strength": 0.82,
        "low_freq": 7.0,
        "harmonics": [11.0, 18.0, 28.0],
        "variability": 0.25,
    },
    "human": {
        "step_rate": 1.70,
        "step_jitter": 0.05,
        "pulse_width": 0.07,
        "strength": 0.58,
        "low_freq": 5.5,
        "harmonics": [10.0, 17.0, 25.0],
        "variability": 0.15,
    },
    "deer": {
        "step_rate": 2.70,
        "step_jitter": 0.11,
        "pulse_width": 0.045,
        "strength": 0.48,
        "low_freq": 9.0,
        "harmonics": [15.0, 24.0, 34.0],
        "variability": 0.30,
    },
}


def gaussian_pulse(t: np.ndarray, center: float, width: float) -> np.ndarray:
    """Smooth footfall pulse."""
    return np.exp(-0.5 * ((t - center) / width) ** 2)


def damped_ring(t: np.ndarray, center: float, f0: float, decay: float, amp: float) -> np.ndarray:
    """Short decaying oscillation after a footfall."""
    dt = t - center
    mask = dt >= 0
    out = np.zeros_like(t)
    out[mask] = amp * np.exp(-decay * dt[mask]) * np.sin(2 * np.pi * f0 * dt[mask])
    return out


def add_environmental_noise(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Low-amplitude wind/machinery/background vibration."""
    white = 0.025 * rng.normal(size=t.size)

    # Slow environmental drift.
    drift = (
        0.028 * np.sin(2 * np.pi * 0.18 * t + 0.7)
        + 0.018 * np.sin(2 * np.pi * 0.42 * t + 2.1)
    )

    # Occasional distant machinery-like component.
    machinery = 0.012 * np.sin(2 * np.pi * 17.0 * t + 0.4)
    return white + drift + machinery


def simulate_animal(
    animal: str,
    distance_m: float,
    surface_factor: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """
    Create a synthetic ground-vibration recording.

    distance_m:
        Larger distance reduces signal amplitude.

    surface_factor:
        1.0 = relatively transmissive ground
        <1.0 = stronger attenuation/soft ground.
    """
    if animal not in ANIMAL_PROFILES:
        raise ValueError(f"Unknown animal: {animal}")

    p = ANIMAL_PROFILES[animal]
    t = np.arange(0.0, DURATION, 1.0 / FS)
    signal = np.zeros_like(t)

    # Distance attenuation: intentionally simple for the software prototype.
    distance_gain = 1.0 / np.sqrt(1.0 + distance_m / 5.0)

    # Generate a variable sequence of footfall times.
    step_times = []
    current = 0.7 + rng.uniform(-0.1, 0.1)
    while current < DURATION - 0.2:
        jitter = rng.normal(0, p["step_jitter"])
        interval = max(0.18, (1.0 / p["step_rate"]) + jitter)
        step_times.append(current)
        current += interval

    for step_index, center in enumerate(step_times):
        # Alternating stride strength prevents an unrealistically perfect train.
        stride_variation = 1.0 + rng.normal(0, p["variability"])
        amp = p["strength"] * stride_variation

        # Main footfall.
        signal += amp * gaussian_pulse(t, center, p["pulse_width"])

        # Slight asymmetry / secondary lobe.
        secondary_offset = 0.025 + rng.uniform(0.0, 0.03)
        signal += 0.22 * amp * gaussian_pulse(
            t, center + secondary_offset, p["pulse_width"] * 0.60
        )

        # Ground ring-down.
        ring_freq = p["low_freq"] * (1.0 + rng.normal(0, 0.05))
        signal += damped_ring(
            t,
            center,
            ring_freq,
            decay=13.0,
            amp=0.16 * amp,
        )

        # Harmonic content.
        dt = t - center
        post_step = dt >= 0
        for harmonic in p["harmonics"]:
            harmonic_amp = amp * rng.uniform(0.025, 0.07)
            harmonic_component = np.zeros_like(t)
            harmonic_component[post_step] = (
                harmonic_amp
                * np.sin(2 * np.pi * harmonic * dt[post_step])
                * np.exp(-11.0 * dt[post_step])
            )
            signal += harmonic_component

    # Soil/surface attenuation.
    signal *= surface_factor

    # Distance attenuation.
    signal *= distance_gain

    # Slow body/environment modulation.
    signal *= 1.0 + 0.05 * np.sin(2 * np.pi * 0.12 * t + 0.5)

    # Environmental + sensor noise.
    signal += add_environmental_noise(t, rng)
    signal += 0.012 * rng.normal(size=t.size)

    # Normalize to a useful numeric range without making classes identical.
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = 0.55 * signal / peak

    metadata = {
        "animal": animal,
        "sampling_rate_hz": FS,
        "duration_seconds": DURATION,
        "distance_m": float(distance_m),
        "surface_factor": float(surface_factor),
        "num_steps": len(step_times),
        "synthetic_only": True,
    }
    return t, signal.astype(np.float32), metadata


def generate_dataset(
    animals: list[str],
    recordings_per_animal: int = 5,
) -> None:
    dataset_index = []

    for animal in animals:
        for recording_id in range(recordings_per_animal):
            # Different conditions per recording.
            distance = float(rng_uniform(3.0, 20.0, recording_id, animal))
            surface = float(rng_uniform(0.70, 1.00, recording_id + 10, animal))

            seed = abs(hash((animal, recording_id, 2026))) % (2**32)
            local_rng = np.random.default_rng(seed)

            t, signal, metadata = simulate_animal(
                animal=animal,
                distance_m=distance,
                surface_factor=surface,
                rng=local_rng,
            )

            filename = f"{animal}_{recording_id + 1:02d}.npz"
            path = OUTPUT_DIR / filename

            np.savez_compressed(
                path,
                time=t,
                signal=signal,
                animal=animal,
                metadata=json.dumps(metadata),
            )

            dataset_index.append(
                {
                    "file": filename,
                    **metadata,
                }
            )

    # Keep compatibility with the earlier visualizer by also writing one
    # representative signal per animal.
    for animal in animals:
        representative = sorted(OUTPUT_DIR.glob(f"{animal}_*.npz"))[0]
        data = np.load(representative, allow_pickle=True)
        np.savez_compressed(
            OUTPUT_DIR / f"{animal}_vibration.npz",
            time=data["time"],
            signal=data["signal"],
            animal=animal,
            metadata=data["metadata"],
        )

    index_path = OUTPUT_DIR / "dataset_index.json"
    index_path.write_text(json.dumps(dataset_index, indent=2))

    print(f"Generated {len(dataset_index)} recordings in:")
    print(OUTPUT_DIR)
    print(f"Dataset index: {index_path}")


def rng_uniform(low: float, high: float, offset: int, animal: str) -> float:
    """Deterministic helper for varied recording conditions."""
    local = np.random.default_rng(abs(hash((animal, offset, 99))) % (2**32))
    return float(local.uniform(low, high))


if __name__ == "__main__":
    animals = ["cow", "wild_boar", "human", "deer"]
    generate_dataset(animals, recordings_per_animal=5)
