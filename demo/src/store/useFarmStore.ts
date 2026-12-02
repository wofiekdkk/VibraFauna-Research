import { create } from "zustand";
import { predictCircleEntry } from "@/lib/geo";

export type ActivityState =
  | "IDLE"
  | "WALKING"
  | "GRAZING"
  | "DRINKING"
  | "EATING"
  | "RUNNING"
  | "TURNING"
  | "LOOKING_AROUND"
  | "RESTING"
  | "GROUPING"
  | "FOLLOWING_HERD"
  | "ALERT";

export interface Animal {
  id: string;
  species: "cow";
  breed: "holstein" | "brown_swiss" | "jersey" | "local" | "calf";
  position: [number, number, number];
  heading: number; // radians
  speed: number;
  activity: ActivityState;
  healthState: "normal" | "monitor" | "distress";
  riskState: "none" | "low" | "medium" | "high";
  // runtime-only fields (not seeded, used by simulation engine)
  stateTimer: number;
  target: [number, number, number] | null;
  nextRippleAt: number;
}

export type WildlifeSpecies =
  | "wild_boar"
  | "deer"
  | "leopard"
  | "wolf"
  | "fox"
  | "jackal";

export type WildlifePhase = "approaching" | "intruding" | "retreating";

export interface WildlifeUnit {
  id: string;
  species: WildlifeSpecies;
  position: [number, number, number];
  heading: number;
  speed: number;
  distanceToFence: number; // negative once past the perimeter
  risk: "low" | "medium" | "high";
  confidence: number;
  predictedEntry: [number, number, number] | null;
  // runtime-only
  target: [number, number, number];
  phase: WildlifePhase;
  age: number;
  nextRippleAt: number;
}

export interface SeismicSensor {
  id: string;
  position: [number, number, number];
  status: "online" | "offline" | "degraded";
  signalStrength: number; // 0-100
  rms: number; // 0-100, decays over time, spikes on nearby vibration
  battery: number; // 0-100
  lastEventType: "none" | "cow" | "wildlife" | "vehicle" | "human";
}

export interface FarmCamera {
  id: string;
  position: [number, number, number];
  heading: number;
  fovDeg: number;
  rangeMeters: number;
  status: "online" | "offline";
  nightVision: boolean;
  detecting: boolean;
}

export interface SeismicRipple {
  id: string;
  position: [number, number, number];
  startTime: number;
  intensity: number; // 0-1.4ish, scales max radius + opacity
  sourceId: string;
  sourceType: "cow" | "wildlife";
}

export interface FarmEvent {
  id: string;
  time: number;
  text: string;
  level: "info" | "warning" | "alert";
}

export type ConnectionMode = "LIVE_BACKEND" | "SIMULATION";
export type TimeOfDay = "dawn" | "day" | "sunset" | "night";
export type WeatherMode =
  | "SUNNY"
  | "CLOUDY"
  | "RAIN"
  | "HEAVY_RAIN"
  | "FOG"
  | "DUST"
  | "STORM";

interface FarmState {
  connectionMode: ConnectionMode;
  playing: boolean;
  timeOfDay: TimeOfDay;
  weather: WeatherMode;
  simTime: number;
  animals: Animal[];
  wildlife: WildlifeUnit[];
  sensors: SeismicSensor[];
  cameras: FarmCamera[];
  ripples: SeismicRipple[];
  events: FarmEvent[];
  selectedAnimalId: string | null;
  selectedCameraId: null
  wildlifeCounter: number;
  nextWildlifeSpawnAt: number;
  setPlaying: (v: boolean) => void;
  setTimeOfDay: (t: TimeOfDay) => void;
  setWeather: (w: WeatherMode) => void;
  selectAnimal: (id: string | null) => void;
  selectCamera: (id: string | null) => void;
  spawnWildlifeNow: (species?: WildlifeSpecies) => void;
  tick: (delta: number) => void;
}

const BREEDS: Animal["breed"][] = [
  "holstein",
  "brown_swiss",
  "jersey",
  "local",
  "calf",
];

const WANDER_RADIUS = 55;
const WATER_POS: [number, number, number] = [-38, 0, 20];
const RIPPLE_LIFESPAN = 1.8; // seconds
const SENSOR_DETECT_RADIUS = 32;

export const FARM_BOUNDARY_RADIUS = 62;
const WILDLIFE_SPAWN_RADIUS = [95, 120] as const;
const MAX_CONCURRENT_WILDLIFE = 2;

const SPECIES_SPEED: Record<WildlifeSpecies, number> = {
  wild_boar: 3.6,
  deer: 4.4,
  leopard: 3.0,
  wolf: 3.8,
  fox: 3.2,
  jackal: 3.0,
};

// relative vibration signature strength per species (spec section 8)
const SPECIES_RIPPLE_INTENSITY: Record<WildlifeSpecies, number> = {
  wild_boar: 1.1,
  deer: 0.75,
  leopard: 0.45, // stealthy
  wolf: 0.9,
  fox: 0.4,
  jackal: 0.5,
};

export const SPECIES_LABEL: Record<WildlifeSpecies, string> = {
  wild_boar: "WILD BOAR",
  deer: "DEER",
  leopard: "LEOPARD",
  wolf: "WOLF",
  fox: "FOX",
  jackal: "JACKAL",
};

function seedAnimals(count: number): Animal[] {
  return Array.from({ length: count }).map((_, i) => ({
    id: `COW-${String(i + 1).padStart(3, "0")}`,
    species: "cow",
    breed: BREEDS[i % BREEDS.length],
    position: [
      (Math.random() - 0.5) * 60,
      0,
      (Math.random() - 0.5) * 60,
    ],
    heading: Math.random() * Math.PI * 2,
    speed: 0,
    activity: "GRAZING",
    healthState: "normal",
    riskState: "none",
    stateTimer: 2 + Math.random() * 4,
    target: null,
    nextRippleAt: 0,
  }));
}

function seedSensors(count: number): SeismicSensor[] {
  return Array.from({ length: count }).map((_, i) => {
    const angle = (i / count) * Math.PI * 2;
    const radius = 90;
    return {
      id: `SEIS-${String(i + 1).padStart(2, "0")}`,
      position: [Math.cos(angle) * radius, 0, Math.sin(angle) * radius],
      status: "online",
      signalStrength: 80 + Math.random() * 20,
      rms: 0,
      battery: 70 + Math.random() * 30,
      lastEventType: "none",
    };
  });
}

function seedCameras(count: number): FarmCamera[] {
  return Array.from({ length: count }).map((_, i) => {
    const angle = (i / count) * Math.PI * 2;
    const radius = 70;
    return {
      id: `CAM-${String(i + 1).padStart(2, "0")}`,
      position: [Math.cos(angle) * radius, 4, Math.sin(angle) * radius],
      heading: angle + Math.PI,
      fovDeg: 60,
      rangeMeters: 45,
      status: "online",
      nightVision: true,
      detecting: false,
    };
  });
}

function dist2D(
  a: [number, number, number],
  b: [number, number, number]
): number {
  const dx = a[0] - b[0];
  const dz = a[2] - b[2];
  return Math.sqrt(dx * dx + dz * dz);
}

function randomWanderTarget(): [number, number, number] {
  const angle = Math.random() * Math.PI * 2;
  const r = Math.random() * WANDER_RADIUS;
  return [Math.cos(angle) * r, 0, Math.sin(angle) * r];
}

function centroidOf(animals: Animal[]): [number, number, number] {
  if (animals.length === 0) return [0, 0, 0];
  let x = 0,
    z = 0;
  for (const a of animals) {
    x += a.position[0];
    z += a.position[2];
  }
  return [x / animals.length, 0, z / animals.length];
}

function angleLerp(from: number, to: number, t: number): number {
  let diff = ((to - from + Math.PI) % (Math.PI * 2)) - Math.PI;
  if (diff < -Math.PI) diff += Math.PI * 2;
  return from + diff * t;
}

/** 8-point compass label for a position relative to farm center (0,0,0). */
export function compassDirection(pos: [number, number, number]): string {
  const angleRad = Math.atan2(pos[0], -pos[2]);
  const deg = ((angleRad * 180) / Math.PI + 360) % 360;
  const dirs = [
    "NORTH",
    "NORTHEAST",
    "EAST",
    "SOUTHEAST",
    "SOUTH",
    "SOUTHWEST",
    "WEST",
    "NORTHWEST",
  ];
  return dirs[Math.round(deg / 45) % 8];
}

/** Picks the next behavior state + duration + target for an animal that
 * just finished its current state timer. Simple weighted transition table
 * driving natural-feeling, non-synchronized herd movement. */
function pickNextState(
  a: Animal,
  herdCentroid: [number, number, number]
): Pick<Animal, "activity" | "stateTimer" | "target"> {
  const roll = Math.random();

  // rare spontaneous alert/run burst
  if (roll < 0.015) {
    const angle = Math.random() * Math.PI * 2;
    const runDist = 12 + Math.random() * 10;
    return {
      activity: "RUNNING",
      stateTimer: 1.5 + Math.random() * 2,
      target: [
        a.position[0] + Math.cos(angle) * runDist,
        0,
        a.position[2] + Math.sin(angle) * runDist,
      ],
    };
  }

  if (a.activity === "RUNNING" || a.activity === "ALERT") {
    return { activity: "LOOKING_AROUND", stateTimer: 2 + Math.random() * 2, target: null };
  }

  if (roll < 0.32) {
    return {
      activity: "WALKING",
      stateTimer: 3 + Math.random() * 4,
      target: randomWanderTarget(),
    };
  }
  if (roll < 0.42) {
    return {
      activity: "DRINKING",
      stateTimer: 3 + Math.random() * 3,
      target: [
        WATER_POS[0] + (Math.random() - 0.5) * 4,
        0,
        WATER_POS[2] + (Math.random() - 0.5) * 4,
      ],
    };
  }
  if (roll < 0.55) {
    return {
      activity: "GROUPING",
      stateTimer: 3 + Math.random() * 3,
      target: [
        herdCentroid[0] + (Math.random() - 0.5) * 10,
        0,
        herdCentroid[2] + (Math.random() - 0.5) * 10,
      ],
    };
  }
  if (roll < 0.68) {
    return { activity: "RESTING", stateTimer: 5 + Math.random() * 8, target: null };
  }
  if (roll < 0.8) {
    return {
      activity: "LOOKING_AROUND",
      stateTimer: 2 + Math.random() * 3,
      target: null,
    };
  }
  return { activity: "GRAZING", stateTimer: 4 + Math.random() * 6, target: null };
}

const ACTIVITY_SPEED: Record<ActivityState, number> = {
  IDLE: 0,
  GRAZING: 0,
  RESTING: 0,
  LOOKING_AROUND: 0,
  EATING: 0,
  TURNING: 0,
  WALKING: 1.3,
  DRINKING: 1.3,
  GROUPING: 1.7,
  FOLLOWING_HERD: 1.7,
  RUNNING: 3.4,
  ALERT: 3.4,
};

const PANIC_RADIUS = 26;

function updateAnimal(
  a: Animal,
  delta: number,
  herdCentroid: [number, number, number],
  nearbyThreat: [number, number, number] | null
): Animal {
  let { stateTimer, activity, target, position, heading } = a;

  // wildlife within panic radius overrides whatever the animal was doing â€”
  // it flees directly away from the threat (spec section 4/22: cows "move
  // away from threats").
  if (nearbyThreat && dist2D(position, nearbyThreat) < PANIC_RADIUS) {
    const dx = position[0] - nearbyThreat[0];
    const dz = position[2] - nearbyThreat[2];
    const d = Math.sqrt(dx * dx + dz * dz) || 1;
    activity = "RUNNING";
    target = [position[0] + (dx / d) * 22, 0, position[2] + (dz / d) * 22];
    stateTimer = 1.2 + Math.random() * 0.8;
  } else {
    stateTimer -= delta;
    if (
      stateTimer <= 0 ||
      (target && dist2D(position, target) < 1.5 && ACTIVITY_SPEED[activity] > 0)
    ) {
      const next = pickNextState(a, herdCentroid);
      activity = next.activity;
      stateTimer = next.stateTimer;
      target = next.target;
    }
  }

  const targetSpeed = ACTIVITY_SPEED[activity] * (a.breed === "calf" ? 0.75 : 1);
  const speed = a.speed + (targetSpeed - a.speed) * Math.min(1, delta * 3);

  let newPos = position;
  let newHeading = heading;
  if (target && speed > 0.02) {
    const dx = target[0] - position[0];
    const dz = target[2] - position[2];
    const d = Math.sqrt(dx * dx + dz * dz) || 1;
    const desiredHeading = Math.atan2(dz, dx);
    newHeading = angleLerp(heading, desiredHeading, Math.min(1, delta * 4));
    const step = Math.min(speed * delta, d);
    newPos = [
      position[0] + (dx / d) * step,
      0,
      position[2] + (dz / d) * step,
    ];
  } else if (activity === "LOOKING_AROUND") {
    newHeading = heading + Math.sin(a.stateTimer * 1.5) * delta * 0.6;
  }

  return {
    ...a,
    position: newPos,
    heading: newHeading,
    speed,
    activity,
    stateTimer,
    target,
    riskState: activity === "RUNNING" ? (nearbyThreat ? "high" : "low") : "none",
  };
}

function spawnWildlife(counter: number, forceSpecies?: WildlifeSpecies): WildlifeUnit {
  const species =
    forceSpecies ??
    (Object.keys(SPECIES_SPEED) as WildlifeSpecies[])[
      Math.floor(Math.random() * 6)
    ];
  const angle = Math.random() * Math.PI * 2;
  const startRadius =
    WILDLIFE_SPAWN_RADIUS[0] +
    Math.random() * (WILDLIFE_SPAWN_RADIUS[1] - WILDLIFE_SPAWN_RADIUS[0]);
  const position: [number, number, number] = [
    Math.cos(angle) * startRadius,
    0,
    Math.sin(angle) * startRadius,
  ];

  // aim roughly at the farm interior, with a slight curve so paths aren't
  // perfectly radial
  const targetAngle = angle + Math.PI + (Math.random() - 0.5) * 0.5;
  const targetRadius = Math.random() * 25;
  const target: [number, number, number] = [
    Math.cos(targetAngle) * targetRadius,
    0,
    Math.sin(targetAngle) * targetRadius,
  ];
  const heading = Math.atan2(target[2] - position[2], target[0] - position[0]);

  return {
    id: `WILD-${String(counter).padStart(3, "0")}`,
    species,
    position,
    heading,
    speed: SPECIES_SPEED[species] * (0.85 + Math.random() * 0.3),
    distanceToFence: startRadius - FARM_BOUNDARY_RADIUS,
    risk: "low",
    confidence: 52 + Math.random() * 10,
    predictedEntry: predictCircleEntry(position, heading, FARM_BOUNDARY_RADIUS),
    target,
    phase: "approaching",
    age: 0,
    nextRippleAt: 0,
  };
}

function updateWildlife(w: WildlifeUnit, delta: number): WildlifeUnit {
  let { position, heading, target, phase } = w;

  const distCenter = dist2D(position, [0, 0, 0]);
  const distanceToFenceNow = distCenter - FARM_BOUNDARY_RADIUS;

  if (phase === "approaching" && distanceToFenceNow <= 0) {
    phase = "intruding";
  }
  if (phase === "intruding" && dist2D(position, target) < 4) {
    const outAngle = Math.atan2(position[2], position[0]);
    target = [Math.cos(outAngle) * 125, 0, Math.sin(outAngle) * 125];
    phase = "retreating";
  }

  const moveSpeed = phase === "retreating" ? w.speed * 0.85 : w.speed;
  const dx = target[0] - position[0];
  const dz = target[2] - position[2];
  const d = Math.sqrt(dx * dx + dz * dz) || 1;
  const desiredHeading = Math.atan2(dz, dx);
  const newHeading = angleLerp(heading, desiredHeading, Math.min(1, delta * 2.5));
  const step = Math.min(moveSpeed * delta, d);
  const newPos: [number, number, number] = [
    position[0] + (dx / d) * step,
    0,
    position[2] + (dz / d) * step,
  ];

  const newDistCenter = dist2D(newPos, [0, 0, 0]);
  const newDistanceToFence = newDistCenter - FARM_BOUNDARY_RADIUS;
  const risk: WildlifeUnit["risk"] =
    newDistanceToFence < 10 ? "high" : newDistanceToFence < 38 ? "medium" : "low";
  const confidence = Math.min(97, Math.max(50, 100 - newDistanceToFence * 0.45));
  const predictedEntry =
    phase === "approaching"
      ? predictCircleEntry(newPos, newHeading, FARM_BOUNDARY_RADIUS)
      : null;

  return {
    ...w,
    position: newPos,
    heading: newHeading,
    target,
    phase,
    distanceToFence: newDistanceToFence,
    risk,
    confidence,
    predictedEntry,
    age: w.age + delta,
  };
}

export const useFarmStore = create<FarmState>((set, get) => ({
  connectionMode: "SIMULATION",
  playing: true,
  timeOfDay: "day",
  weather: "SUNNY",
  simTime: 0,
  animals: seedAnimals(18),
  wildlife: [],
  sensors: seedSensors(10),
  cameras: seedCameras(8),
  ripples: [],
  events: [],
  selectedAnimalId: null,
  selectedCameraId: null,
  wildlifeCounter: 0,
  nextWildlifeSpawnAt: 10 + Math.random() * 10,
  setPlaying: (v) => set({ playing: v }),
  setTimeOfDay: (t) => set({ timeOfDay: t }),
  setWeather: (w) => set({ weather: w }),
  selectAnimal: (id) => set({ selectedAnimalId: id }),
  selectCamera: (id) => set({ selectedCameraId: id }),
  spawnWildlifeNow: (species) => {
    const state = get();
    if (state.wildlife.length >= MAX_CONCURRENT_WILDLIFE) return;
    const wildlifeCounter = state.wildlifeCounter + 1;
    const unit = spawnWildlife(wildlifeCounter, species);
    set({
      wildlife: [...state.wildlife, unit],
      wildlifeCounter,
      events: [
        {
          id: `evt-${state.simTime.toFixed(3)}-${Math.random().toString(36).slice(2, 6)}`,
          time: state.simTime,
          text: `${unit.id} (${SPECIES_LABEL[unit.species]}) detected outside perimeter`,
          level: "warning" as const,
        },
        ...state.events,
      ].slice(0, 10),
    });
  },

  tick: (delta) => {
    const state = get();
    if (!state.playing) return;

    const simTime = state.simTime + delta;
    const herdCentroid = centroidOf(state.animals);

    // nearest-wildlife lookup uses last frame's wildlife positions (one
    // frame of lag is imperceptible) so cows can react the same tick
    // wildlife data updates below.
    const nearestThreatFor = (pos: [number, number, number]) => {
      let best: [number, number, number] | null = null;
      let bestDist = Infinity;
      for (const w of state.wildlife) {
        if (w.phase === "retreating") continue;
        const d = dist2D(pos, w.position);
        if (d < bestDist) {
          bestDist = d;
          best = w.position;
        }
      }
      return bestDist < PANIC_RADIUS ? best : null;
    };

    const animals = state.animals.map((a) =>
      updateAnimal(a, delta, herdCentroid, nearestThreatFor(a.position))
    );

    let events = state.events;
    const pushEvent = (text: string, level: FarmEvent["level"] = "info") => {
      events = [
        { id: `evt-${simTime.toFixed(3)}-${Math.random().toString(36).slice(2, 6)}`, time: simTime, text, level },
        ...events,
      ].slice(0, 10);
    };

    // --- wildlife spawn/update ---
    let wildlife = state.wildlife;
    let wildlifeCounter = state.wildlifeCounter;
    let nextWildlifeSpawnAt = state.nextWildlifeSpawnAt;

    // Wildlife intrusion is manual only.
    // Use spawnWildlifeNow() from the UI to trigger wildlife.

    wildlife = wildlife
      .map((w) => {
        const prevPhase = w.phase;
        const prevRisk = w.risk;
        const updated = updateWildlife(w, delta);
        if (prevPhase !== "intruding" && updated.phase === "intruding") {
          pushEvent(
            `${updated.id} crossed perimeter â€” ${compassDirection(updated.position)} sector`,
            "alert"
          );
        }
        if (prevRisk !== "high" && updated.risk === "high") {
          pushEvent(
            `${updated.id} risk escalated to HIGH â€” farmer alert issued`,
            "alert"
          );
        }
        return updated;
      })
      .filter(
        (w) =>
          w.age < 120 && !(w.phase === "retreating" && w.distanceToFence > 50)
      );

    // --- sensors: decay, then accumulate contributions from movement ---
    const sensors = state.sensors.map((s) => ({
      ...s,
      rms: Math.max(0, s.rms - delta * 35),
    }));

    let ripples = state.ripples.filter(
      (r) => simTime - r.startTime < RIPPLE_LIFESPAN
    );
    const newRipples: SeismicRipple[] = [];
    let strongestEvent:
      | { sourceId: string; sourceType: "cow" | "wildlife"; sensorId: string; rms: number }
      | null = null;

    for (const a of animals) {
      if (a.speed < 0.15) continue;
      if (simTime < a.nextRippleAt) continue;
      const cooldown = Math.max(0.3, 1.3 - a.speed * 0.22);
      a.nextRippleAt = simTime + cooldown;
      const intensity =
        Math.min(1, a.speed / 3.4) *
        (a.activity === "RUNNING" || a.activity === "ALERT" ? 1.3 : 0.65);

      newRipples.push({
        id: `${a.id}-${simTime.toFixed(3)}`,
        position: a.position,
        startTime: simTime,
        intensity,
        sourceId: a.id,
        sourceType: "cow",
      });

      for (const s of sensors) {
        const d = dist2D(a.position, s.position);
        if (d < SENSOR_DETECT_RADIUS) {
          const contribution = intensity * Math.max(0, 1 - d / SENSOR_DETECT_RADIUS) * 60;
          s.rms = Math.min(100, s.rms + contribution);
          s.lastEventType = "cow";
          if (!strongestEvent || s.rms > strongestEvent.rms) {
            strongestEvent = { sourceId: a.id, sourceType: "cow", sensorId: s.id, rms: s.rms };
          }
        }
      }
    }

    for (const w of wildlife) {
      if (simTime < w.nextRippleAt) continue;
      const cooldown = Math.max(0.35, 1.4 - w.speed * 0.18);
      w.nextRippleAt = simTime + cooldown;
      const intensity = SPECIES_RIPPLE_INTENSITY[w.species];

      newRipples.push({
        id: `${w.id}-${simTime.toFixed(3)}`,
        position: w.position,
        startTime: simTime,
        intensity,
        sourceId: w.id,
        sourceType: "wildlife",
      });

      for (const s of sensors) {
        const d = dist2D(w.position, s.position);
        if (d < SENSOR_DETECT_RADIUS) {
          const contribution = intensity * Math.max(0, 1 - d / SENSOR_DETECT_RADIUS) * 60;
          s.rms = Math.min(100, s.rms + contribution);
          s.lastEventType = "wildlife";
          if (!strongestEvent || s.rms > strongestEvent.rms) {
            strongestEvent = { sourceId: w.id, sourceType: "wildlife", sensorId: s.id, rms: s.rms };
          }
        }
      }
    }

    ripples = [...ripples, ...newRipples];

    const lastEvent = events[0];
    if (
      strongestEvent &&
      strongestEvent.rms > 45 &&
      (!lastEvent || simTime - lastEvent.time > 2.5)
    ) {
      pushEvent(
        `${strongestEvent.sensorId} vibration spike â€” ${strongestEvent.sourceId}`,
        strongestEvent.sourceType === "wildlife" ? "warning" : "info"
      );
    }

    // --- camera detection: proximity-based (any wildlife, or a running/
    // alert cow, within camera range) ---
    const cameras = state.cameras.map((c) => {
      const wildlifeNearby = wildlife.some(
        (w) => dist2D(c.position, w.position) < c.rangeMeters
      );
      const alertCowNearby = animals.some(
        (a) =>
          (a.activity === "RUNNING" || a.activity === "ALERT") &&
          dist2D(c.position, a.position) < c.rangeMeters
      );
      return { ...c, detecting: wildlifeNearby || alertCowNearby };
    });

    set({
      simTime,
      animals,
      wildlife,
      sensors,
      cameras,
      ripples,
      events,
      wildlifeCounter,
      nextWildlifeSpawnAt,
    });
  },
}));








