"use client";

import { Html } from "@react-three/drei";
import { useFarmStore } from "@/store/useFarmStore";

export function SensorMarkers() {
  const sensors = useFarmStore((s) => s.sensors);

  return (
    <>
      {sensors.map((sensor) => {
        const active = sensor.status === "online";
        const excite = Math.min(1, (sensor.rms || 0) / 60);
        const glow = excite > 0.6 ? "#ff9a3d" : "#39ff8f";

        return (
          <group key={sensor.id} position={sensor.position}>
            <mesh position={[0, 0.15, 0]}>
              <cylinderGeometry args={[0.18, 0.22, 0.35, 16]} />
              <meshStandardMaterial
                color="#101815"
                emissive={glow}
                emissiveIntensity={active ? 0.5 + excite * 1.5 : 0.05}
              />
            </mesh>

            <pointLight
              position={[0, 0.5, 0]}
              color={glow}
              intensity={active ? 0.5 + excite * 2 : 0}
              distance={7 + excite * 5}
            />

            {active && (
              <mesh
                rotation={[-Math.PI / 2, 0, 0]}
                position={[0, 0.02, 0]}
              >
                <ringGeometry
                  args={[
                    0.35 + excite * 0.15,
                    0.43 + excite * 0.2,
                    40,
                  ]}
                />

                <meshBasicMaterial
                  color={glow}
                  transparent
                  opacity={0.45}
                  depthWrite={false}
                />
              </mesh>
            )}
          </group>
        );
      })}
    </>
  );
}

export function CameraMarkers() {
  const cameras = useFarmStore((s) => s.cameras);
  const selectedCameraId = useFarmStore(
    (s) => s.selectedCameraId
  );
  const selectCamera = useFarmStore(
    (s) => s.selectCamera
  );

  return (
    <>
      {cameras.map((camera) => {
        const selected = camera.id === selectedCameraId;
        const detecting = Boolean(camera.detecting);
        const cameraColor = detecting
          ? "#ff4040"
          : "#39ff8f";

        return (
          <group
            key={camera.id}
            position={camera.position}
            rotation={[0, camera.heading || 0, 0]}
            onClick={(event) => {
              event.stopPropagation();
              selectCamera(
                selected ? null : camera.id
              );
            }}
          >
            {/* camera pole */}
            <mesh position={[0, -1.65, 0]}>
              <cylinderGeometry
                args={[0.09, 0.13, 3.3, 12]}
              />

              <meshStandardMaterial
                color="#111916"
                metalness={0.8}
                roughness={0.3}
              />
            </mesh>

            {/* camera body */}
            <mesh>
              <boxGeometry args={[0.6, 0.38, 0.75]} />

              <meshStandardMaterial
                color={
                  selected
                    ? "#294636"
                    : "#18231f"
                }
                metalness={0.65}
                roughness={0.3}
                emissive={cameraColor}
                emissiveIntensity={
                  selected ? 0.9 : 0.25
                }
              />
            </mesh>

            {/* lens */}
            <mesh position={[0, 0, -0.42]}>
              <cylinderGeometry
                args={[0.13, 0.13, 0.12, 24]}
              />

              <meshStandardMaterial
                color="#020303"
                emissive={cameraColor}
                emissiveIntensity={
                  detecting ? 3 : 1
                }
              />
            </mesh>

            {/* status light */}
            <mesh position={[0.22, 0.22, 0]}>
              <sphereGeometry
                args={[0.045, 12, 12]}
              />

              <meshStandardMaterial
                color={cameraColor}
                emissive={cameraColor}
                emissiveIntensity={4}
              />
            </mesh>

            {/* camera label */}
            <Html
              position={[0, 0.7, 0]}
              center
              distanceFactor={8}
              style={{
                pointerEvents: "none",
                whiteSpace: "nowrap",
              }}
            >
              <div
                style={{
                  padding: "5px 8px",
                  borderRadius: "6px",
                  background: "rgba(3,10,6,.82)",
                  border: `1px solid ${cameraColor}55`,
                  color: cameraColor,
                  fontFamily: "monospace",
                  fontSize: "10px",
                  letterSpacing: "1px",
                }}
              >
                {camera.id}
              </div>
            </Html>

            {/* camera field of view */}
            <mesh
              position={[
                0,
                0,
                -(camera.rangeMeters || 12) / 2,
              ]}
              rotation={[Math.PI / 2, 0, 0]}
            >
              <coneGeometry
                args={[
                  Math.tan(
                    ((camera.fovDeg || 60) *
                      Math.PI) /
                      360
                  ) *
                    (camera.rangeMeters || 12),

                  camera.rangeMeters || 12,

                  32,
                  1,
                  true,
                ]}
              />

              <meshBasicMaterial
                color={cameraColor}
                transparent
                opacity={
                  selected ? 0.13 : 0.035
                }
                side={2}
                depthWrite={false}
              />
            </mesh>

            {/* selection ring */}
            {selected && (
              <mesh
                position={[0, -1.92, 0]}
                rotation={[-Math.PI / 2, 0, 0]}
              >
                <ringGeometry
                  args={[0.7, 0.85, 40]}
                />

                <meshBasicMaterial
                  color="#39ff8f"
                  transparent
                  opacity={0.9}
                  depthWrite={false}
                />
              </mesh>
            )}
          </group>
        );
      })}
    </>
  );
}
