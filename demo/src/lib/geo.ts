/** Small geometry helpers shared between the simulation engine and UI. */

const COMPASS_BUCKETS: { max: number; label: string }[] = [
  { max: 22.5, label: "EAST" },
  { max: 67.5, label: "NORTHEAST" },
  { max: 112.5, label: "NORTH" },
  { max: 157.5, label: "NORTHWEST" },
  { max: 202.5, label: "WEST" },
  { max: 247.5, label: "SOUTHWEST" },
  { max: 292.5, label: "SOUTH" },
  { max: 337.5, label: "SOUTHEAST" },
  { max: 360.01, label: "EAST" },
];

/** angle: radians, measured atan2(z, x). Returns an 8-point compass label.
 * Purely for flavor/UI in the simulator — not tied to real-world geography. */
export function angleToCompass(angle: number): string {
  let deg = (angle * 180) / Math.PI;
  deg = ((deg % 360) + 360) % 360;
  for (const bucket of COMPASS_BUCKETS) {
    if (deg <= bucket.max) return bucket.label;
  }
  return "EAST";
}

const ZONE_BUCKETS: { max: number; label: string }[] = [
  { max: 22.5, label: "EAST PADDOCK" },
  { max: 67.5, label: "NORTHEAST FIELD" },
  { max: 112.5, label: "NORTH PADDOCK" },
  { max: 157.5, label: "NORTHWEST TREE LINE" },
  { max: 202.5, label: "WEST FIELD" },
  { max: 247.5, label: "SOUTHWEST FIELD" },
  { max: 292.5, label: "SOUTH PADDOCK" },
  { max: 337.5, label: "SOUTHEAST FIELD" },
  { max: 360.01, label: "EAST PADDOCK" },
];

export function zoneFromAngle(angle: number): string {
  let deg = (angle * 180) / Math.PI;
  deg = ((deg % 360) + 360) % 360;
  for (const bucket of ZONE_BUCKETS) {
    if (deg <= bucket.max) return bucket.label;
  }
  return "EAST PADDOCK";
}

/** Projects a ray forward from `pos` along `heading` and returns the point
 * where it first crosses a circle of `radius` centered at the origin, or
 * null if the ray never crosses it going forward. Used to predict a wild
 * animal's farm-perimeter entry point from its current heading. */
export function predictCircleEntry(
  pos: [number, number, number],
  heading: number,
  radius: number
): [number, number, number] | null {
  const dx = Math.cos(heading);
  const dz = Math.sin(heading);
  const px = pos[0];
  const pz = pos[2];

  const a = dx * dx + dz * dz;
  const b = 2 * (px * dx + pz * dz);
  const c = px * px + pz * pz - radius * radius;
  const disc = b * b - 4 * a * c;
  if (disc < 0) return null;

  const sqrtDisc = Math.sqrt(disc);
  const t1 = (-b - sqrtDisc) / (2 * a);
  const t2 = (-b + sqrtDisc) / (2 * a);
  const t = t1 > 0.01 ? t1 : t2 > 0.01 ? t2 : null;
  if (t === null) return null;

  return [px + dx * t, 0, pz + dz * t];
}
