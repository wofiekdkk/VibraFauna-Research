from math import sqrt
from typing import Dict, Tuple, Optional

# Virtual farm sensor coordinates in metres.
SENSOR_POSITIONS = {
    "SEIS_01": (0.0, 0.0),
    "SEIS_02": (10.0, 0.0),
    "SEIS_03": (5.0, 10.0),
}

# Anything below this is treated as background for the prototype.
EVENT_THRESHOLD = 0.18


def estimate_location(sensor_events: Dict[str, dict]) -> dict:
    """
    Estimate an event position using RMS vibration strength.

    This is a prototype weighted-centroid estimator.
    It is NOT yet a physical seismic localization model.
    """

    usable = []

    for sensor_id, event in sensor_events.items():
        rms = float(event.get("rms", 0.0))

        if sensor_id not in SENSOR_POSITIONS:
            continue

        strength = max(rms - EVENT_THRESHOLD, 0.0)

        if strength <= 0:
            continue

        x, y = SENSOR_POSITIONS[sensor_id]

        usable.append(
            {
                "sensor_id": sensor_id,
                "x": x,
                "y": y,
                "rms": rms,
                "strength": strength,
            }
        )

    if not usable:
        return {
            "detected": False,
            "sensor_count": 0,
            "estimated_x": None,
            "estimated_y": None,
            "confidence": 0.0,
            "nearest_sensor": None,
        }

    total_strength = sum(
        item["strength"] for item in usable
    )

    estimated_x = sum(
        item["x"] * item["strength"]
        for item in usable
    ) / total_strength

    estimated_y = sum(
        item["y"] * item["strength"]
        for item in usable
    ) / total_strength

    nearest = max(
        usable,
        key=lambda item: item["strength"],
    )

    # More sensors contributing = higher prototype confidence.
    sensor_factor = min(len(usable) / 3.0, 1.0)

    spread = 0.0

    for item in usable:
        spread += (
            (item["x"] - estimated_x) ** 2
            + (item["y"] - estimated_y) ** 2
        ) * item["strength"]

    spread = sqrt(
        spread / total_strength
    )

    # Lower spatial disagreement -> higher confidence.
    spatial_factor = max(
        0.0,
        1.0 - spread / 12.0,
    )

    confidence = (
        0.55 * sensor_factor
        + 0.45 * spatial_factor
    )

    return {
        "detected": True,
        "sensor_count": len(usable),
        "estimated_x": round(estimated_x, 3),
        "estimated_y": round(estimated_y, 3),
        "confidence": round(
            confidence,
            3,
        ),
        "nearest_sensor": nearest["sensor_id"],
        "contributors": usable,
    }
