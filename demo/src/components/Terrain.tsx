"use client";

import { useMemo } from "react";
import * as THREE from "three";

export default function Terrain() {
  const geometry = useMemo(() => {
    const size = 260;
    const segments = 160;

    const geo = new THREE.PlaneGeometry(
      size,
      size,
      segments,
      segments
    );

    const pos = geo.attributes.position;
    const colors: number[] = [];

    const base = new THREE.Color("#35583a");
    const grass = new THREE.Color("#496b3e");
    const dry = new THREE.Color("#665b35");
    const dirt = new THREE.Color("#463a27");
    const dark = new THREE.Color("#263d2b");

    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);

      const elevation =
        Math.sin(x * 0.045) * 0.45 +
        Math.cos(y * 0.038) * 0.42 +
        Math.sin((x + y) * 0.018) * 0.70 +
        Math.sin(x * 0.11 + y * 0.07) * 0.08;

      pos.setZ(i, elevation);

      const n1 =
        Math.sin(x * 0.12 + y * 0.08) * 0.5 +
        Math.sin(x * 0.035 - y * 0.055) * 0.5;

      const n2 =
        Math.sin(x * 0.23) *
        Math.cos(y * 0.19) *
        0.5;

      const n = n1 * 0.75 + n2 * 0.25;

      const c = base.clone();

      if (n > 0.42) {
        c.lerp(
          grass,
          Math.min((n - 0.42) * 1.7, 1)
        );
      }

      if (n > 0.68) {
        c.lerp(
          dry,
          Math.min((n - 0.68) * 2.2, 0.8)
        );
      }

      if (n < -0.45) {
        c.lerp(
          dirt,
          Math.min((-n - 0.45) * 1.6, 0.85)
        );
      }

      if (n < -0.72) {
        c.lerp(
          dark,
          Math.min((-n - 0.72) * 2.0, 0.7)
        );
      }

      colors.push(c.r, c.g, c.b);
    }

    geo.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(colors, 3)
    );

    geo.computeVertexNormals();

    return geo;
  }, []);

  return (
    <mesh
      geometry={geometry}
      rotation={[-Math.PI / 2, 0, 0]}
      receiveShadow
    >
      <meshStandardMaterial
        vertexColors
        roughness={0.94}
        metalness={0.02}
        envMapIntensity={0.35}
      />
    </mesh>
  );
}
