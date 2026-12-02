"use client";

import { useFarmStore } from "@/store/useFarmStore";

const RIPPLE_LIFESPAN = 1.8;

/**
 * Renders each active seismic ripple as an expanding, fading ring on the
 * ground — visual proxy for vibration propagating outward from a moving
 * animal, per spec section 8. Intensity (driven by animal speed/activity
 * in the store) controls max radius and glow color.
 */
export default function Ripples() {
  const ripples = useFarmStore((s) => s.ripples);
  const simTime = useFarmStore((s) => s.simTime);

  return (
    <>
      {ripples.map((r) => {
        const age = simTime - r.startTime;
        const t = Math.min(1, Math.max(0, age / RIPPLE_LIFESPAN));
        const maxRadius = 2 + r.intensity * 9;
        const radius = maxRadius * t;
        const opacity = (1 - t) * Math.min(1, r.intensity + 0.2) * 0.8;
        const color = r.sourceType === "wildlife" ? "#ff5a3d" : "#39ff8f";

        if (radius < 0.05 || opacity <= 0.01) return null;

        return (
          <mesh
            key={r.id}
            position={[r.position[0], 0.03, r.position[2]]}
            rotation={[-Math.PI / 2, 0, 0]}
          >
            <ringGeometry args={[Math.max(0.01, radius - 0.35), radius, 40]} />
            <meshBasicMaterial
              color={color}
              transparent
              opacity={opacity}
              side={2}
            />
          </mesh>
        );
      })}
    </>
  );
}
