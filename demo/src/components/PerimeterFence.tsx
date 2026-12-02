"use client";

import { useFarmStore, FARM_BOUNDARY_RADIUS } from "@/store/useFarmStore";

export default function PerimeterFence() {
  const hasHighRisk = useFarmStore((s) =>
    s.wildlife.some((w) => w.risk === "high")
  );
  const hasMediumRisk = useFarmStore((s) =>
    s.wildlife.some((w) => w.risk === "medium")
  );

  const color = hasHighRisk ? "#ff4d4d" : hasMediumRisk ? "#ff9a3d" : "#39ff8f";
  const opacity = hasHighRisk ? 0.9 : hasMediumRisk ? 0.6 : 0.35;

  return (
    <mesh position={[0, 0.05, 0]} rotation={[-Math.PI / 2, 0, 0]}>
      <ringGeometry args={[FARM_BOUNDARY_RADIUS - 0.4, FARM_BOUNDARY_RADIUS, 96]} />
      <meshBasicMaterial color={color} transparent opacity={opacity} side={2} />
    </mesh>
  );
}
