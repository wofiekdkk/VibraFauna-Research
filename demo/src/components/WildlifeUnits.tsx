"use client";

import { Line } from "@react-three/drei";
import { useFarmStore, type WildlifeUnit } from "@/store/useFarmStore";

const SPECIES_COLOR: Record<WildlifeUnit["species"], string> = {
  wild_boar: "#6b4a35",
  deer: "#b3855a",
  leopard: "#d4a94f",
  wolf: "#7a7a7a",
  fox: "#c9622f",
  jackal: "#8a7150",
};

const RISK_COLOR: Record<WildlifeUnit["risk"], string> = {
  low: "#ffd166",
  medium: "#ff9a3d",
  high: "#ff4d4d",
};

function WildlifeUnitMesh({ unit }: { unit: WildlifeUnit }) {
  const color = SPECIES_COLOR[unit.species];
  const scale = unit.species === "wild_boar" ? 0.9 : unit.species === "deer" ? 1.05 : 0.85;

  return (
    <group>
      <group position={unit.position} rotation={[0, unit.heading, 0]} scale={scale}>
        {/* body */}
        <mesh castShadow position={[0, 0.5, 0]}>
          <boxGeometry args={[1.1, 0.55, 0.45]} />
          <meshStandardMaterial color={color} roughness={0.76} />
        </mesh>
        {/* head */}
        <mesh castShadow position={[0.65, 0.6, 0]}>
          <boxGeometry args={[0.35, 0.3, 0.28]} />
          <meshStandardMaterial color={color} roughness={0.76} />
        </mesh>
        {/* legs */}
        {[
          [-0.35, 0.22, 0.16],
          [-0.35, 0.22, -0.16],
          [0.35, 0.22, 0.16],
          [0.35, 0.22, -0.16],
        ].map((p, idx) => (
          <mesh key={idx} position={p as [number, number, number]}>
            <cylinderGeometry args={[0.06, 0.05, 0.42, 6]} />
            <meshStandardMaterial color="#1c1a16" />
          </mesh>
        ))}

        {/* risk indicator ring under the animal */}
        {unit.risk !== "low" && (
          <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[0.75, 0.95, 24]} />
            <meshBasicMaterial
              color={RISK_COLOR[unit.risk]}
              transparent
              opacity={0.75}
            />
          </mesh>
        )}
      </group>

      {/* predicted path toward its current target, shown once it's a
          real threat (medium/high risk) */}
      {unit.risk !== "low" && (
        <Line
          points={[unit.position, unit.target]}
          color={RISK_COLOR[unit.risk]}
          dashed
          dashSize={1.2}
          gapSize={0.8}
          lineWidth={1.5}
          transparent
          opacity={0.55}
        />
      )}
    </group>
  );
}

export default function WildlifeUnits() {
  const wildlife = useFarmStore((s) => s.wildlife);
  return (
    <>
      {wildlife.map((w) => (
        <WildlifeUnitMesh key={w.id} unit={w} />
      ))}
    </>
  );
}

