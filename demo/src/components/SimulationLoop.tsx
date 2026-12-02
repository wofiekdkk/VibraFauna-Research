"use client";

import { useFrame } from "@react-three/fiber";
import { useFarmStore } from "@/store/useFarmStore";

/**
 * Advances the simulation engine every frame. Kept as its own invisible
 * component so it can live inside the <Canvas> and use useFrame, while
 * the actual state machine logic lives in the store (testable, and not
 * tied to the render tree).
 */
export default function SimulationLoop() {
  useFrame((_, delta) => {
    // clamp delta to avoid huge jumps on tab-switch / lag spikes
    useFarmStore.getState().tick(Math.min(delta, 0.1));
  });
  return null;
}
