"use client";

import { Suspense, useEffect, useMemo } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import {
  OrbitControls,
  Sky,
  Stars,
  ContactShadows,
} from "@react-three/drei";
import * as THREE from "three";
import { useFarmStore } from "@/store/useFarmStore";

import Terrain from "./Terrain";
import CowPlaceholder from "./CowPlaceholder";
import { SensorMarkers, CameraMarkers } from "./NetworkMarkers";
import SimulationLoop from "./SimulationLoop";
import Ripples from "./Ripples";
import WildlifeUnits from "./WildlifeUnits";
import PerimeterFence from "./PerimeterFence";

type FarmSceneProps = {
  showVirtualCamera?: boolean;
};

function SunLight() {
  const timeOfDay = useFarmStore((s) => s.timeOfDay);
  const isNight = timeOfDay === "night";
  const isSunset = timeOfDay === "sunset";
  const isDawn = timeOfDay === "dawn";

  const sunColor = isNight
    ? "#9db9ff"
    : isSunset
      ? "#ffd0a3"
      : isDawn
        ? "#ffd9b0"
        : "#fff4dc";

  const sunIntensity = isNight
    ? 0.25
    : isSunset
      ? 2.2
      : isDawn
        ? 2.0
        : 3.0;

  return (
    <>
      <ambientLight
        intensity={isNight ? 0.10 : 0.28}
        color={isNight ? "#52698f" : "#fff7e8"}
      />

      <hemisphereLight
        skyColor={
          isNight
            ? "#07111f"
            : isSunset
              ? "#d88b68"
              : "#a9d6ff"
        }
        groundColor={isNight ? "#030504" : "#293a29"}
        intensity={isNight ? 0.20 : 0.58}
      />

      <directionalLight
        castShadow
        position={
          isNight
            ? [-35, 55, 25]
            : isSunset
              ? [-55, 42, 35]
              : [-40, 75, 30]
        }
        intensity={sunIntensity}
        color={sunColor}
        shadow-mapSize-width={4096}
        shadow-mapSize-height={4096}
        shadow-bias={-0.00012}
        shadow-normalBias={0.018}
        shadow-camera-near={1}
        shadow-camera-far={260}
        shadow-camera-left={-130}
        shadow-camera-right={130}
        shadow-camera-top={130}
        shadow-camera-bottom={-130}
      />

      {!isNight && (
        <directionalLight
          position={[35, 28, -45]}
          intensity={0.38}
          color="#a9cfff"
        />
      )}

      {!isNight && (
        <directionalLight
          position={[-10, 12, 65]}
          intensity={0.18}
          color="#ffe8cf"
        />
      )}

      {isNight && (
        <pointLight
          position={[0, 28, 0]}
          intensity={1.0}
          distance={190}
          decay={2}
          color="#5476b8"
        />
      )}
    </>
  );
}

function PremiumEnvironment() {
  const timeOfDay = useFarmStore((s) => s.timeOfDay);
  const isNight = timeOfDay === "night";
  const isSunset = timeOfDay === "sunset";
  const isDawn = timeOfDay === "dawn";

  const sunPosition = useMemo<[number, number, number]>(() => {
    if (isNight) return [0, -0.1, 0];
    if (isSunset) return [-6, 1.5, -4];
    if (isDawn) return [-5, 1.8, 4];
    return [-5, 4, -3];
  }, [isNight, isSunset, isDawn]);

  return (
    <>
      <Sky
        distance={450000}
        sunPosition={sunPosition}
        turbidity={isNight ? 1.8 : 4}
        rayleigh={isNight ? 0.15 : 1.4}
        mieCoefficient={isNight ? 0.004 : 0.006}
        mieDirectionalG={0.78}
      />

      {isNight && (
        <Stars
          radius={180}
          depth={80}
          count={2800}
          factor={3}
          saturation={0}
          fade
          speed={0.15}
        />
      )}
    </>
  );
}

function CinematicEffects({
  cameraFeed = false,
}: {
  cameraFeed?: boolean;
}) {
  return null;
}
function Herd() {
  const animals = useFarmStore((s) => s.animals);

  return (
    <>
      {animals.map((animal) => (
        <CowPlaceholder
          key={animal.id}
          animal={animal}
        />
      ))}
    </>
  );
}

function FarmWorld({
  includeNetworkMarkers = true,
}: {
  includeNetworkMarkers?: boolean;
}) {
  return (
    <>
      <PremiumEnvironment />
      <SunLight />

      <Terrain />

      <PerimeterFence />

      <Herd />

      <WildlifeUnits />

      {includeNetworkMarkers && (
        <>
          <SensorMarkers />
          <CameraMarkers />
        </>
      )}

      <Ripples />

      <ContactShadows
        position={[0, 0.045, 0]}
        opacity={0.46}
        scale={190}
        blur={1.7}
        far={42}
        resolution={2048}
        frames={1}
      />
    </>
  );
}

function VirtualCameraController() {
  const selectedCameraId = useFarmStore((s) => s.selectedCameraId);
  const cameras = useFarmStore((s) => s.cameras);
  const { camera } = useThree();

  useEffect(() => {
    const selected = cameras.find(
      (item) => item.id === selectedCameraId
    );

    if (!selected) return;

    const [x, y, z] = selected.position;

    camera.position.set(x, y, z);

    const target = new THREE.Vector3(
      0,
      1.5,
      0
    );

    camera.lookAt(target);

    if (camera instanceof THREE.PerspectiveCamera) {
      camera.fov = selected.fovDeg;
      camera.near = 0.1;
      camera.far = 500;
      camera.updateProjectionMatrix();
    }
  }, [selectedCameraId, cameras, camera]);

  return null;
}

function MainFarmCanvas() {
  return (
    <Canvas
      shadows
      dpr={[1, 2.5]}
      gl={{
        antialias: true,
        alpha: false,
        powerPreference: "high-performance",
        logarithmicDepthBuffer: true,
        toneMapping: THREE.ACESFilmicToneMapping,
        toneMappingExposure: 1.08,
        outputColorSpace: THREE.SRGBColorSpace,
      }}
      camera={{
        position: [40, 28, 40],
        fov: 45,
        near: 0.1,
        far: 600,
      }}
      onCreated={({ gl }) => {
        gl.shadowMap.enabled = true;
        gl.shadowMap.type = THREE.PCFSoftShadowMap;
        gl.outputColorSpace = THREE.SRGBColorSpace;
        gl.toneMapping = THREE.ACESFilmicToneMapping;
        gl.toneMappingExposure = 1.08;
      }}
    >
      <Suspense fallback={null}>
        <FarmWorld includeNetworkMarkers />

        <SimulationLoop />

        <CinematicEffects />

        <OrbitControls
          enableDamping
          dampingFactor={0.055}
          minDistance={12}
          maxDistance={180}
          maxPolarAngle={Math.PI * 0.47}
          minPolarAngle={0.22}
          target={[0, 0, 0]}
        />
      </Suspense>
    </Canvas>
  );
}

function VirtualCameraCanvas() {
  const selectedCameraId = useFarmStore(
    (s) => s.selectedCameraId
  );

  if (!selectedCameraId) return null;

  return (
    <Canvas
      shadows
      dpr={[1, 2]}
      gl={{
        antialias: true,
        alpha: false,
        powerPreference: "high-performance",
        logarithmicDepthBuffer: true,
        toneMapping: THREE.ACESFilmicToneMapping,
        toneMappingExposure: 1.04,
        outputColorSpace: THREE.SRGBColorSpace,
      }}
      camera={{
        position: [0, 8, 40],
        fov: 60,
        near: 0.1,
        far: 500,
      }}
      onCreated={({ gl }) => {
        gl.shadowMap.enabled = true;
        gl.shadowMap.type = THREE.PCFSoftShadowMap;
        gl.outputColorSpace = THREE.SRGBColorSpace;
        gl.toneMapping = THREE.ACESFilmicToneMapping;
        gl.toneMappingExposure = 1.04;
      }}
    >
      <Suspense fallback={null}>
        <VirtualCameraController />

        <FarmWorld includeNetworkMarkers={false} />

        <CinematicEffects cameraFeed />
      </Suspense>
    </Canvas>
  );
}

function CameraFeedOverlay() {
  const selectedCameraId = useFarmStore(
    (s) => s.selectedCameraId
  );

  const selectedCamera = useFarmStore((s) =>
    selectedCameraId
      ? s.cameras.find(
          (camera) => camera.id === selectedCameraId
        )
      : undefined
  );

  if (!selectedCameraId || !selectedCamera) {
    return null;
  }

  return (
    <div
      style={{
        position: "absolute",
        right: 22,
        bottom: 22,
        width: 440,
        height: 280,
        borderRadius: 12,
        overflow: "hidden",
        border: "1px solid rgba(120,255,190,0.55)",
        background: "#020605",
        boxShadow:
          "0 18px 60px rgba(0,0,0,0.65), 0 0 30px rgba(0,255,150,0.08)",
        zIndex: 20,
      }}
    >
      <VirtualCameraCanvas />

      <div
        style={{
          position: "absolute",
          inset: 0,
          pointerEvents: "none",
          border: "1px solid rgba(255,255,255,0.08)",
        }}
      />

      <div
        style={{
          position: "absolute",
          top: 12,
          left: 14,
          padding: "6px 9px",
          borderRadius: 5,
          background: "rgba(0,0,0,0.62)",
          color: "#7dffbd",
          fontSize: 11,
          fontWeight: 700,
          letterSpacing: "0.12em",
          fontFamily: "monospace",
        }}
      >
        {selectedCamera.id}
      </div>

      <div
        style={{
          position: "absolute",
          top: 12,
          right: 14,
          display: "flex",
          alignItems: "center",
          gap: 6,
          padding: "5px 8px",
          borderRadius: 5,
          background: "rgba(0,0,0,0.62)",
          color: "#b7ffd4",
          fontSize: 10,
          fontWeight: 700,
          fontFamily: "monospace",
        }}
      >
        <span
          style={{
            width: 6,
            height: 6,
            borderRadius: "50%",
            background: "#35ff91",
            boxShadow: "0 0 8px #35ff91",
          }}
        />
        LIVE
      </div>

      <div
        style={{
          position: "absolute",
          left: 14,
          bottom: 12,
          color: "rgba(220,255,235,0.72)",
          fontSize: 9,
          fontFamily: "monospace",
          letterSpacing: "0.08em",
        }}
      >
        VIRTUAL DIGITAL TWIN · {selectedCamera.status.toUpperCase()}
      </div>
    </div>
  );
}
export default function FarmScene({
  showVirtualCamera = true,
}: FarmSceneProps) {
  return (
    <div
      style={{
        position: "relative",
        width: "100%",
        height: "100%",
        minHeight: 600,
        overflow: "hidden",
        background: "#07100b",
      }}
    >
      <MainFarmCanvas />

      {showVirtualCamera && <CameraFeedOverlay />}
    </div>
  );
}



