# VibraFauna Simulator — Phase 1 + 2 + 3

**Phase 1:** project shell, dark command-center UI, homepage, fullscreen
Live Farm Activity view, 3D scene with terrain, lighting, day/night toggle,
seismic sensor network (10 nodes), camera network (8 cameras, FOV cones).

**Phase 2:** real herd behavior state machine (18 cows independently
walk/graze/drink/rest/group/occasionally run), seismic wave ripples driven
by animal movement, live sensor `rms` telemetry, event timeline.

**Phase 3 (new) — Wildlife intrusion engine:**
- Wildlife spawns outside the farm perimeter (wild boar, deer, leopard,
  wolf, fox, jackal — each with its own speed and ground-vibration
  signature) and approaches on a curved, non-radial path.
- Live trajectory prediction — a dashed line + marker on the ground shows
  exactly where the animal's current heading will cross the fence.
- Risk scoring (low/medium/high) and detection confidence rise as the
  animal closes in; a colored perimeter fence ring reflects the current
  threat level farm-wide.
- **WILDLIFE APPROACH / INTRUSION alert banner** (top of the 3D view) with
  species, live distance, compass direction, speed, confidence, risk, and
  predicted entry zone — matches the spec's alert format.
- Once an animal crosses the fence it phases to "intruding", wanders
  briefly, then "retreats" and despawns.
- **Herd panic reaction** — cows within ~26m of wildlife break off whatever
  they were doing and flee directly away from the threat.
- Cameras automatically flag `detecting: true` when wildlife or a
  fleeing/alert cow enters their range (visible as a red-tinted marker).
- Left panel now lists active wildlife (WILD-xxx) alongside sensors.
- **SIMULATE INTRUSION** button in the control bar spawns a wildlife event
  on demand (also happens automatically every ~30-60s on its own).

**Note on animals:** still proportioned placeholder meshes, not final GLB
models — that swap is a later phase.

## Run it (PowerShell)

```powershell
cd path\to\vibrafauna-sim
npm install
npm run dev
```

Then open http://localhost:3000.

- Homepage → **OPEN LIVE FARM** → fullscreen 3D digital twin
- Click **SIMULATE INTRUSION** in the bottom control bar to trigger a
  wildlife event immediately (or just wait — it happens on its own)
- Watch the dashed trajectory line + fence ring change color as risk rises
- Watch nearby cows scatter when the animal gets close
- Right panel logs every vibration spike and wildlife event live

## What's next (Phase 4+)

- Click-a-camera → live feed overlay with bounding boxes
- AI pipeline visualization panel (vibration → fusion → risk → alert)
- Scenario buttons (specific species/weather presets, heavy rain, etc.)
- Swap placeholder meshes (cows + wildlife) for real GLB models
- Wire up your backend at `http://127.0.0.1:8001/api/state` with automatic
  fallback to simulation mode

## Requirements

- Node.js 18.18+ (LTS recommended) — check with `node -v`
- npm (comes with Node)
