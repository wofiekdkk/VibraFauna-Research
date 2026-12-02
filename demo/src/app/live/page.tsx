"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useFarmStore, compassDirection, SPECIES_LABEL } from "@/store/useFarmStore";
import { zoneFromAngle } from "@/lib/geo";

const FarmScene = dynamic(() => import("@/components/FarmScene"), {
  ssr: false,
  loading: () => (
    <div className="flex h-full w-full items-center justify-center text-vf-textdim">
      LOADING DIGITAL TWINâ€¦
    </div>
  ),
});

export default function LiveFarmPage() {
  const connectionMode = useFarmStore((s) => s.connectionMode);
  const sensors = useFarmStore((s) => s.sensors);
  const animals = useFarmStore((s) => s.animals);
  const selectedId = useFarmStore((s) => s.selectedAnimalId);
  const cameras = useFarmStore((s) => s.cameras);
  const selectedCameraId = useFarmStore((s) => s.selectedCameraId);
  const selectCamera = useFarmStore((s) => s.selectCamera);
  const timeOfDay = useFarmStore((s) => s.timeOfDay);
  const setTimeOfDay = useFarmStore((s) => s.setTimeOfDay);
  const playing = useFarmStore((s) => s.playing);
  const setPlaying = useFarmStore((s) => s.setPlaying);
  const events = useFarmStore((s) => s.events);
  const wildlife = useFarmStore((s) => s.wildlife);
  const spawnWildlifeNow = useFarmStore((s) => s.spawnWildlifeNow);

  const selected = animals.find((a) => a.id === selectedId) ?? null;
  const latestEvent = events[0] ?? null;

  const priorityWildlife =
    wildlife.find((w) => w.risk === "high") ??
    wildlife.find((w) => w.risk === "medium") ??
    null;

  return (
    <div className="fixed inset-0 flex flex-col bg-black">
      {/* TOP NAV */}
      <header className="z-20 flex items-center justify-between border-b border-vf-border bg-vf-panel/90 px-5 py-3 text-xs tracking-widest">
        <div className="flex items-center gap-6">
          <span className="font-grotesk text-sm text-white">
            VIBRA<span className="text-vf-green">FAUNA</span>
          </span>
          <span className="text-vf-textdim">LIVE FARM ACTIVITY</span>
          <span className="text-vf-textdim">LIVE SENSOR NETWORK</span>
        </div>
        <div className="flex items-center gap-5">
          <span className="flex items-center gap-2 text-vf-textdim">
            <span
              className={`h-2 w-2 rounded-full ${
                connectionMode === "LIVE_BACKEND"
                  ? "bg-vf-green"
                  : "bg-vf-amber"
              }`}
            />
            {connectionMode === "LIVE_BACKEND" ? "LIVE BACKEND" : "SIMULATION MODE"}
          </span>
          <span className="flex items-center gap-2 text-vf-green">
            <span className="h-2 w-2 rounded-full bg-vf-green shadow-glow" />
            SYSTEM OPERATIONAL
          </span>
          <Link
            href="/"
            className="rounded border border-vf-border px-3 py-1 text-white/80 hover:border-vf-red/60 hover:text-vf-red"
          >
            EXIT
          </Link>
        </div>
      </header>

      {/* BODY */}
      <div className="relative flex flex-1 overflow-hidden">
        {/* LEFT: sensor network */}
        <aside className="z-10 hidden w-64 flex-col border-r border-vf-border bg-vf-panel/80 p-4 text-xs md:flex">
          <h2 className="mb-3 tracking-widest text-vf-textdim">
            SENSOR NETWORK
          </h2>
          <div className="space-y-1.5 overflow-y-auto pr-1">
            {sensors.map((s) => (
              <div
                key={s.id}
                className="vf-glass flex items-center justify-between rounded px-2.5 py-1.5"
              >
                <span className="text-white/90">{s.id}</span>
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    s.status === "online" ? "bg-vf-green" : "bg-vf-red"
                  }`}
                />
              </div>
            ))}
          </div>

          <h2 className="mb-3 mt-6 tracking-widest text-vf-textdim">
            CAMERA NETWORK
          </h2>

          <div className="space-y-1.5 overflow-y-auto pr-1">
            {cameras.map((camera) => (
              <button
                key={camera.id}
                onClick={() =>
                  selectCamera(
                    selectedCameraId === camera.id ? null : camera.id
                  )
                }
                className={`vf-glass flex w-full items-center justify-between rounded px-2.5 py-2 text-left ${
                  selectedCameraId === camera.id
                    ? "border border-vf-green/70 bg-vf-green/10"
                    : "border border-transparent"
                }`}
              >
                <span>
                  <span className="block text-white/90">
                    {camera.id}
                  </span>
                  <span className="text-[9px] text-vf-textdim">
                    {camera.fovDeg}° · {camera.rangeMeters}m
                  </span>
                </span>

                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    camera.detecting ? "bg-vf-red" : "bg-vf-green"
                  }`}
                />
              </button>
            ))}
          </div>

          <h2 className="mb-3 mt-6 tracking-widest text-vf-textdim">
            WILDLIFE
          </h2>
          <div className="flex-1 space-y-1.5 overflow-y-auto pr-1">
            {wildlife.length === 0 && (
              <p className="text-vf-textdim">No wildlife detected.</p>
            )}
            {wildlife.map((w) => (
              <div
                key={w.id}
                className="vf-glass flex items-center justify-between rounded px-2.5 py-1.5"
              >
                <span className="text-white/90">
                  {w.id} Â· {SPECIES_LABEL[w.species]}
                </span>
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    w.risk === "high"
                      ? "bg-vf-red"
                      : w.risk === "medium"
                      ? "bg-vf-amber"
                      : "bg-vf-green"
                  }`}
                />
              </div>
            ))}
          </div>
        </aside>

        {/* CENTER: 3D scene fills remaining space */}
        <main className="relative flex-1">
          <FarmScene />
          {selectedCameraId && (() => {
            const camera = cameras.find((c) => c.id === selectedCameraId);
            if (!camera) return null;

            return (
              <div className="absolute inset-0 z-30 flex items-center justify-center bg-black/75 p-8">
                <div className="relative h-full w-full max-w-5xl overflow-hidden rounded-xl border border-vf-green/40 bg-[#06100c] shadow-2xl">

                  <div className="absolute inset-0 bg-[radial-gradient(circle_at_50%_45%,rgba(57,255,143,0.12),transparent_45%),linear-gradient(135deg,#08130e,#020504)]" />

                  <div className="absolute inset-0 opacity-10 [background-image:linear-gradient(rgba(255,255,255,.15)_1px,transparent_1px)] [background-size:100%_6px]" />

                  <div className="absolute left-0 right-0 top-0 z-10 flex items-center justify-between border-b border-vf-border bg-black/70 px-5 py-3 text-xs">

                    <div className="flex items-center gap-3">
                      <span className="h-2 w-2 animate-pulse rounded-full bg-vf-red" />
                      <span className="tracking-widest text-white">
                        {camera.id} · LIVE CAMERA FEED
                      </span>
                    </div>

                    <span className={camera.detecting ? "text-vf-red" : "text-vf-green"}>
                      {camera.detecting ? "TARGET DETECTED" : "MONITORING"}
                    </span>
                  </div>

                  <div className="absolute left-1/2 top-1/2 h-56 w-80 -translate-x-1/2 -translate-y-1/2 border border-vf-green/60">

                    <div className="absolute -left-px -top-px h-10 w-10 border-l-2 border-t-2 border-vf-green" />
                    <div className="absolute -right-px -top-px h-10 w-10 border-r-2 border-t-2 border-vf-green" />
                    <div className="absolute -bottom-px -left-px h-10 w-10 border-b-2 border-l-2 border-vf-green" />
                    <div className="absolute -bottom-px -right-px h-10 w-10 border-b-2 border-r-2 border-vf-green" />

                    <div className="absolute left-1/2 top-1/2 h-2 w-2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-vf-green shadow-glow" />
                  </div>

                  <div className="absolute bottom-0 left-0 right-0 z-10 grid grid-cols-4 border-t border-vf-border bg-black/75 px-5 py-4 text-[10px]">

                    <div>
                      <span className="text-vf-textdim">FOV</span>
                      <div className="mt-1 text-white">{camera.fovDeg}°</div>
                    </div>

                    <div>
                      <span className="text-vf-textdim">RANGE</span>
                      <div className="mt-1 text-white">{camera.rangeMeters} m</div>
                    </div>

                    <div>
                      <span className="text-vf-textdim">STATUS</span>
                      <div className="mt-1 text-vf-green">{camera.status.toUpperCase()}</div>
                    </div>

                    <div>
                      <span className="text-vf-textdim">NIGHT VISION</span>
                      <div className="mt-1 text-white">
                        {camera.nightVision ? "ENABLED" : "OFF"}
                      </div>
                    </div>
                  </div>

                  <div className="absolute bottom-20 left-5 text-[10px] tracking-widest text-vf-textdim">
                    DIGITAL TWIN · SIMULATED CAMERA STREAM
                  </div>

                  <button
                    onClick={() => selectCamera(null)}
                    className="absolute right-4 top-3 z-20 rounded border border-vf-border bg-black/80 px-3 py-1.5 text-[10px] tracking-widest text-white hover:border-vf-red hover:text-vf-red"
                  >
                    CLOSE FEED
                  </button>
                </div>
              </div>
            );
          })()}


          {selectedCameraId && (() => {
            const camera = cameras.find((c) => c.id === selectedCameraId);
            if (!camera) return null;

            return (
              <div className="absolute inset-0 z-30 flex items-center justify-center bg-black/70 p-8">
                <div className="relative h-full w-full max-w-5xl overflow-hidden rounded-xl border border-vf-green/40 bg-[#07100d] shadow-2xl">

                  {/* simulated camera image */}
                  <div className="absolute inset-0 bg-[radial-gradient(circle_at_50%_45%,rgba(57,255,143,0.12),transparent_45%),linear-gradient(135deg,#0a1510,#020504)]" />

                  {/* scanlines */}
                  <div className="absolute inset-0 opacity-10 [background-image:linear-gradient(rgba(255,255,255,.15)_1px,transparent_1px)] [background-size:100%_6px]" />

                  {/* feed header */}
                  <div className="absolute left-0 right-0 top-0 flex items-center justify-between border-b border-vf-border bg-black/60 px-5 py-3 text-xs">
                    <div className="flex items-center gap-3">
                      <span className="h-2 w-2 animate-pulse rounded-full bg-vf-red" />
                      <span className="tracking-widest text-white">
                        {camera.id} · LIVE FEED
                      </span>
                    </div>

                    <span className={camera.detecting ? "text-vf-red" : "text-vf-green"}>
                      {camera.detecting ? "TARGET DETECTED" : "MONITORING"}
                    </span>
                  </div>

                  {/* reticle */}
                  <div className="absolute left-1/2 top-1/2 h-52 w-72 -translate-x-1/2 -translate-y-1/2 border border-vf-green/60">
                    <div className="absolute -left-px -top-px h-8 w-8 border-l-2 border-t-2 border-vf-green" />
                    <div className="absolute -right-px -top-px h-8 w-8 border-r-2 border-t-2 border-vf-green" />
                    <div className="absolute -bottom-px -left-px h-8 w-8 border-b-2 border-l-2 border-vf-green" />
                    <div className="absolute -bottom-px -right-px h-8 w-8 border-b-2 border-r-2 border-vf-green" />
                  </div>

                  {/* telemetry */}
                  <div className="absolute bottom-0 left-0 right-0 grid grid-cols-4 border-t border-vf-border bg-black/65 px-5 py-3 text-[10px]">
                    <div>
                      <span className="text-vf-textdim">FOV</span>
                      <div className="mt-1 text-white">{camera.fovDeg}°</div>
                    </div>
                    <div>
                      <span className="text-vf-textdim">RANGE</span>
                      <div className="mt-1 text-white">{camera.rangeMeters} m</div>
                    </div>
                    <div>
                      <span className="text-vf-textdim">STATUS</span>
                      <div className="mt-1 text-vf-green">{camera.status.toUpperCase()}</div>
                    </div>
                    <div>
                      <span className="text-vf-textdim">NIGHT VISION</span>
                      <div className="mt-1 text-white">{camera.nightVision ? "ENABLED" : "OFF"}</div>
                    </div>
                  </div>

                  <button
                    onClick={() => selectCamera(null)}
                    className="absolute right-4 top-3 z-10 rounded border border-vf-border bg-black/70 px-3 py-1.5 text-[10px] tracking-widest text-white hover:border-vf-red hover:text-vf-red"
                  >
                    CLOSE FEED
                  </button>

                  <div className="absolute bottom-16 left-5 text-[10px] tracking-widest text-vf-textdim">
                    SIMULATED SENSOR CAMERA · DIGITAL TWIN
                  </div>
                </div>
              </div>
            );
          })()}

          {/* WILDLIFE INTRUSION alert â€” spec section 22 */}
          {priorityWildlife && (
            <div
              className={`vf-glass absolute left-1/2 top-4 w-80 -translate-x-1/2 rounded-lg border-2 px-4 py-3 text-xs ${
                priorityWildlife.risk === "high"
                  ? "animate-pulse border-vf-red"
                  : "border-vf-amber"
              }`}
            >
              <div
                className={`mb-2 flex items-center gap-2 font-grotesk text-sm tracking-widest ${
                  priorityWildlife.risk === "high" ? "text-vf-red" : "text-vf-amber"
                }`}
              >
                âš  WILDLIFE {priorityWildlife.phase === "intruding" ? "INTRUSION" : "APPROACH"}
              </div>
              <div className="space-y-1">
                <Row label="SPECIES" value={SPECIES_LABEL[priorityWildlife.species]} />
                <Row
                  label="DISTANCE"
                  value={`${Math.max(0, priorityWildlife.distanceToFence).toFixed(1)} m`}
                />
                <Row label="DIRECTION" value={compassDirection(priorityWildlife.position)} />
                <Row label="SPEED" value={`${priorityWildlife.speed.toFixed(1)} m/s`} />
                <Row label="CONFIDENCE" value={`${priorityWildlife.confidence.toFixed(0)}%`} />
                <Row
                  label="RISK"
                  value={priorityWildlife.risk.toUpperCase()}
                  valueClass={priorityWildlife.risk === "high" ? "text-vf-red" : "text-vf-amber"}
                />
                {priorityWildlife.predictedEntry && (
                  <Row
                    label="PREDICTED ENTRY"
                    value={zoneFromAngle(
                      Math.atan2(priorityWildlife.predictedEntry[2], priorityWildlife.predictedEntry[0])
                    )}
                  />
                )}
              </div>
            </div>
          )}

          {/* floating simulation controls */}
          <div className="vf-glass absolute bottom-4 left-1/2 flex -translate-x-1/2 items-center gap-3 rounded-lg px-4 py-2.5 text-xs">
            <button
              onClick={() => setPlaying(!playing)}
              className="rounded border border-vf-border px-3 py-1 text-white/90 hover:border-vf-green/60"
            >
              {playing ? "PAUSE" : "PLAY"}
            </button>
            {(["dawn", "day", "sunset", "night"] as const).map((t) => (
              <button
                key={t}
                onClick={() => setTimeOfDay(t)}
                className={`rounded border px-3 py-1 uppercase ${
                  timeOfDay === t
                    ? "border-vf-green text-vf-green"
                    : "border-vf-border text-white/70 hover:border-vf-green/40"
                }`}
              >
                {t}
              </button>
            ))}
            <button
              onClick={() => spawnWildlifeNow()}
              disabled={wildlife.length >= 2}
              className="rounded border border-vf-red/60 px-3 py-1 uppercase text-vf-red hover:bg-vf-red/10 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Simulate Intrusion
            </button>
          </div>
        </main>

        {/* RIGHT: live detection */}
        <aside className="z-10 hidden w-72 flex-col border-l border-vf-border bg-vf-panel/80 p-4 text-xs lg:flex">
          <h2 className="mb-3 tracking-widest text-vf-textdim">
            LIVE DETECTION
          </h2>
          {selected ? (
            <div className="vf-glass space-y-2 rounded p-3">
              <Row label="ANIMAL" value={selected.id} />
              <Row label="SPECIES" value={selected.species.toUpperCase()} />
              <Row label="BREED" value={selected.breed.toUpperCase()} />
              <Row label="ACTIVITY" value={selected.activity} />
              <Row
                label="POSITION"
                value={`${selected.position[0].toFixed(1)}, ${selected.position[2].toFixed(1)}`}
              />
              <Row label="SPEED" value={`${selected.speed.toFixed(1)} m/s`} />
              <Row
                label="RISK"
                value={selected.riskState.toUpperCase()}
                valueClass={
                  selected.riskState === "none"
                    ? "text-vf-green"
                    : "text-vf-amber"
                }
              />
            </div>
          ) : (
            <p className="text-vf-textdim">
              Click an animal in the scene to inspect it.
            </p>
          )}

          <h2 className="mb-3 mt-6 tracking-widest text-vf-textdim">
            EVENT TIMELINE
          </h2>
          <div className="flex-1 space-y-1.5 overflow-y-auto pr-1">
            {events.length === 0 && (
              <p className="text-vf-textdim">No events yet â€” watch the sensor grid.</p>
            )}
            {events.map((e) => (
              <div
                key={e.id}
                className="vf-glass rounded px-2.5 py-1.5 text-white/80"
              >
                <span className="text-vf-green/80">
                  {formatSimTime(e.time)}
                </span>{" "}
                {e.text}
              </div>
            ))}
          </div>
        </aside>
      </div>

      {/* BOTTOM: event + status */}
      <footer className="z-20 flex items-center justify-between border-t border-vf-border bg-vf-panel/90 px-5 py-2 text-[11px] tracking-widest text-vf-textdim">
        <span className="truncate text-vf-green/90">
          {latestEvent ? `EVENT: ${latestEvent.text}` : "EVENT: MONITORING â€” NO ACTIVE VIBRATION EVENTS"}
        </span>
        <span>METHOD: SEISMIC (GROUND VIBRATION)</span>
        <span>
          ANIMALS: {animals.length} Â· SENSORS: {sensors.length}
        </span>
      </footer>
    </div>
  );
}

function formatSimTime(seconds: number): string {
  const m = Math.floor(seconds / 60)
    .toString()
    .padStart(2, "0");
  const s = Math.floor(seconds % 60)
    .toString()
    .padStart(2, "0");
  return `${m}:${s}`;
}

function Row({
  label,
  value,
  valueClass,
}: {
  label: string;
  value: string;
  valueClass?: string;
}) {
  return (
    <div className="flex items-center justify-between">
      <span className="text-vf-textdim">{label}</span>
      <span className={valueClass ?? "text-white/90"}>{value}</span>
    </div>
  );
}





