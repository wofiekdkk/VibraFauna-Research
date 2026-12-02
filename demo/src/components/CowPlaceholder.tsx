"use client";

import { useMemo } from "react";
import type { Animal } from "@/store/useFarmStore";

const BREED_COLOR: Record<Animal["breed"], string> = {
  holstein: "#f5f5f0",
  brown_swiss: "#8a6a4f",
  jersey: "#b98a5e",
  local: "#7d6a4a",
  calf: "#d9c9a8",
};

/**
 * Phase 1 stand-in geometry: proportioned box body + capsule neck/head +
 * cylinder legs, NOT a cartoon sphere-cow. This is a placeholder to be
 * swapped for real GLTF/GLB animal models in Phase 2 (per spec: no
 * primitive spheres as final animals).
 */
export default function CowPlaceholder({
  animal,
  selected,
}: {
  animal: Animal;
  selected: boolean;
}) {
  const color = BREED_COLOR[animal.breed];
  const scale = animal.breed === "calf" ? 0.55 : 1;

  const markingSeed = useMemo(
    () => Math.abs(hashCode(animal.id)) % 100,
    [animal.id]
  );

  return (
    <group
      position={animal.position}
      rotation={[0, animal.heading, 0]}
      scale={scale}
    >
      {/* body */}
      <mesh castShadow position={[0, 0.75, 0]}>
        <boxGeometry args={[1.7, 0.85, 0.75]} />
        <meshStandardMaterial color={color} roughness={0.72} />
      </mesh>
      {/* holstein-style patches */}
      {animal.breed === "holstein" && (
        <mesh position={[0.2, 0.95, 0]}>
          <boxGeometry args={[0.6, 0.4, 0.78]} />
          <meshStandardMaterial
            color="#20211f"
            roughness={0.78}
            opacity={markingSeed % 2 === 0 ? 1 : 0}
            transparent
          />
        </mesh>
      )}
      {/* neck + head */}
      <mesh castShadow position={[0.95, 1.0, 0]} rotation={[0, 0, -0.3]}>
        <capsuleGeometry args={[0.22, 0.5, 4, 8]} />
        <meshStandardMaterial color={color} roughness={0.72} />
      </mesh>
      <mesh castShadow position={[1.35, 1.25, 0]}>
        <boxGeometry args={[0.35, 0.3, 0.3]} />
        <meshStandardMaterial color={color} roughness={0.72} />
      </mesh>
      {/* ears */}
      <mesh position={[1.3, 1.4, 0.2]} rotation={[0, 0, 0.4]}>
        <coneGeometry args={[0.08, 0.18, 6]} />
        <meshStandardMaterial color={color} />
      </mesh>
      <mesh position={[1.3, 1.4, -0.2]} rotation={[0, 0, 0.4]}>
        <coneGeometry args={[0.08, 0.18, 6]} />
        <meshStandardMaterial color={color} />
      </mesh>
      {/* legs */}
      {[
        [-0.6, 0.35, 0.28],
        [-0.6, 0.35, -0.28],
        [0.6, 0.35, 0.28],
        [0.6, 0.35, -0.28],
      ].map((p, idx) => (
        <mesh key={idx} castShadow position={p as [number, number, number]}>
          <cylinderGeometry args={[0.12, 0.1, 0.7, 8]} />
          <meshStandardMaterial color="#2a2a26" roughness={0.78} />
        </mesh>
      ))}
      {/* tail */}
      <mesh position={[-0.9, 0.85, 0]} rotation={[0, 0, -0.5]}>
        <cylinderGeometry args={[0.03, 0.03, 0.6, 6]} />
        <meshStandardMaterial color={color} />
      </mesh>

      {selected && (
        <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[1.1, 1.25, 32]} />
          <meshBasicMaterial color="#39ff8f" transparent opacity={0.8} />
        </mesh>
      )}
    </group>
  );
}

function hashCode(str: string): number {
  let hash = 0;
  for (let i = 0; i < str.length; i++) {
    hash = (hash << 5) - hash + str.charCodeAt(i);
    hash |= 0;
  }
  return hash;
}

