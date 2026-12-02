from __future__ import annotations

from dataclasses import dataclass
from math import hypot


@dataclass
class Sensor:
    sensor_id: str
    x: float
    y: float


@dataclass
class AnimalState:
    species: str
    x: float
    y: float
    vx: float
    vy: float


SENSORS = [
    Sensor("S1", 0.0, 0.0),
    Sensor("S2", 100.0, 0.0),
    Sensor("S3", 0.0, 100.0),
    Sensor("S4", 100.0, 100.0),
]


def distances_to_sensors(animal: AnimalState) -> dict[str, float]:
    return {s.sensor_id: hypot(animal.x - s.x, animal.y - s.y) for s in SENSORS}


def step(animal: AnimalState, dt: float = 1.0) -> AnimalState:
    return AnimalState(
        species=animal.species,
        x=animal.x + animal.vx * dt,
        y=animal.y + animal.vy * dt,
        vx=animal.vx,
        vy=animal.vy,
    )


if __name__ == "__main__":
    animal = AnimalState("wild_boar", 50.0, 20.0, 1.5, 0.8)
    print("Initial distances:", distances_to_sensors(animal))
    print("After 1 second:", distances_to_sensors(step(animal)))
