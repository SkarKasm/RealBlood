# Dynamic Blood System hand-off

Dec 14, 2026 · @SkarKasm

## What the system is

Blood is not drawn as pictures stuck onto the world. Every surface has a hidden red layer under it, and the game decides with maths where that red layer is uncovered. This is the design of TTWVR by KUPOkinz, a VR mod for Fallout: New Vegas. The numbers here were reverse-engineered from `TTWVR.dll` v1.2 with the author's permission. They are being ported to Skyrim SE as Real Blood.

- **The red sheet.** A solid blood layer exists under every textured surface (walls, floors, bodies) at all times. Nothing is ever painted red. What gets painted is a mask that says where the sheet shows through.
- **Inverse mapping.** When a drop lands or a run flows, the system clears the mask under it. The red sheet is then drawn over the scene only where the mask is clear.
- **Megatexture mask.** The mask is a large sparse texture kept in video memory, split into pages that are only allocated where blood exists. For bodies the pages are laid out over the body's rest pose, at about 1 mm per texel, so blood stays glued to the skin as it animates.
- **Physics decides everything.** Drop flight, impact shape, runs flowing downhill, dripping off overhangs and pools forming are simulated, not authored. Stains are not hand-placed splatter pictures.

Units throughout: 70 game units = 1 m (the code uses 69.99), Z up, gravity 686.6 units/s². Fallout 3/NV, Skyrim and Fallout 4 use the same scale, so the constants carry over unchanged. RealRTCW (idTech 3) uses roughly 1 unit per inch, about 40 units/m, so every length and speed below is multiplied by 40/70 = 0.57 there.

## How the parts fit

The system has four parts: wounds create bleeding sites, the simulation moves blood over surfaces, the simulation writes into the mask, and a draw pass shows the red sheet through the mask.

1. **Hit in.** A bullet or blade hit gives a point, a direction, a wound size and the surface it hit (a body mesh or world geometry).
2. **Sources.** Body hits create up to 24 bleeding sites on that body. Spray drops fly ballistically from the wound and from the exit side.
3. **Simulation, fixed 60 Hz.** Runs flow downhill along surfaces. Drops fly, land, splat, glance off or start runs. Runs that reach a floor become pools, and runs under an overhang drip off as new drops.
4. **Mask write.** Every landing, run segment and pool clears an oriented stamp in the mask. World surfaces use a world blood map. Bodies use a per-body map in rest-pose space.
5. **Draw.** After the scene, bodies are drawn again with a skinning shader that outputs rest-pose position. The pixel shader looks up the body map, depth-tests against the scene, and ray-marches into wound holes. A recolour step pulls the result towards the reference blood colour (0.224, 0.016, 0) in linear RGB.

The simulation never touches pixels and the renderer never runs physics. That split is what makes the system portable: the simulation is plain maths, and only steps 1, 4 and 5 are engine-specific.

## Wounds: how many runs and how they start

A body wound spawns between 3 and 24 drip runs. Most wounds make a handful, and heavy wounds make a lot. `rand()` below is a uniform number in \[0, 1): xorshift32, then `(x % 100000) / 100000`.

| Value | Normal wound | Heavy wound |
| --- | --- | --- |
| Number of runs | 3 + int(rand^1.3 × 17.99), so 3 to 20 | 14 + int(rand × 10.99), so 14 to 24 |
| Runs that start one after another | 4 + int(rand × 2.99), so 4 to 6 | 8 |
| First start delay (s) | 0.03 + rand × 0.1 | same |
| Gap between the first runs (s) | 0.05 + rand × 0.1 | same |
| Delay of the remaining runs (s) | first delay + 0.3 + rand × 2.2 | first delay + 0.15 + rand |
| Lifetime (s) | 3 + rand × 13 | 8 + rand × 16 |
| Speed (units/s) | 1.6 + rand × 2.4 | same |
| Width (units) | (0.28 + rand × 0.17) × 1.5 × scale | same |
| Wobble seed | rand × 6.28 | same |
| Wobble frequency | 0.8 + rand × 2 | same |

- `scale = clamp(woundSize / 2.4, 0.8, 1.6)`; 2.4 is a normal bullet wound.
- A body holds at most 24 sites; extra runs are dropped.
- Only full body meshes (3555+ vertices in TTWVR) bleed this way. Robots get none.
- Stab wounds instead create cut-line sites with lifetime 1.5 + rand × 2.5 s, speed × 0.6 and width × 0.5.
- A run's start point is a short random hop from the wound centre, up to 1.5 × its width, so runs from one wound fan out a little. This hop is Real Blood's choice; TTWVR's exact start rule was not recovered.

## Blood running down bodies

Each run walks the current, animated body mesh one triangle at a time. Gravity is taken in world space on today's pose, but every recorded point is stored as triangle + barycentric coordinates, so the trail stays on the skin when the body moves. Step every run each frame (TTWVR does this on worker threads):

```
age += dt;  if age >= lifetime: stop
budget  = pow(1 - age/lifetime, 0.7) * speed * dt      // 1.5 instead of 0.7 for spreading stains
minStep = 0.55                                          // units between recorded points (0.08 for spreading stains)
while budget > 0.0001:
    n     = face normal of the current posed triangle, flipped to agree with the vertex normals
    down  = (0,0,-1) - n * dot(n, (0,0,-1));  slope = |down|
    if slope < 0.08:
        if n.z < -0.3: leave the body as a falling drop      // hanging under an arm, chin, ...
        stop
    sf    = slope < 0.3 ? slope / 0.3 : 1                     // flat areas slow the run
    a     = sin(age*freq*2.7 + seed*1.9) * 0.06 + sin(age*freq + seed) * 0.1
    dir   = rotate(down / slope, about n, by a)                // gentle meander
    step  = clamp((minStep - distSinceLast) / sf, 0.01, budget)
    move dir * step * sf across the surface (below)
    budget -= step;  distSinceLast += distance moved
    if distSinceLast >= minStep: record a point, distSinceLast = 0
```

**Moving across triangles.** Convert the move to a barycentric change. If a coordinate would go negative, stop at that edge and carry the rest of the move onto the neighbouring triangle, re-projected onto its plane. Neighbours come from an edge map built on welded vertex ids (vertices at the same rest position), so runs cross UV and normal seams. At an open edge (neckline, cut-off mesh), TTWVR hops onto another body piece if the edge is nearly horizontal; otherwise the run slides along the edge to its lower vertex.

**Recording a point.** `noise = noise*0.6 + (rand*0.6 + 0.7)*0.4`, then append (triangle, barycentrics, noise, age). A run holds at most 36 points. When full, delete the middle point that deviates least from the line through its neighbours, if that deviation is under 0.08 units and the neighbours are at most 4 units apart. If no point qualifies, the run ends.

**Spreading stains** (site type other than 0) use direction `normalize(down/slope*k + outward*(1-k))` with `k = age*0.45/lifetime`, rotated by `(seed - pi)*0.12`. They creep out from the wound first, then turn downhill.

A typical run travels about speed × lifetime / 1.7, roughly 15 units (20 cm).

## Drops, splats, wall runs and pools

In the Megaton test clip, a head shot throws a cone of thin, directional splats onto the door behind. Dense vertical runs then pour down the door edge, and a pool spreads under the body over about 20 seconds. Each of those comes from one rule below.

**Drops.** Drops fly ballistically, stepped at a fixed 60 Hz with at most 0.25 s of catch-up per frame: `z += vz*t - 343.30096*t²`, `vz -= 686.6019*t`. A glancing landing (normal speed under 0.34 × total speed) re-launches the drop along the surface instead of stopping it.

**Splat shape uses real bloodstain physics.** Blood is modelled with density 1060 kg/m³, viscosity 0.004 Pa·s and surface tension 0.055 N/m.

- Impact angle `θ = asin(c)`, with `c = max(-dot(n, velocityDir), 0.05)`. It is snapped to the nearest of 84, 66, 52, 41, 31, 22 or 13 degrees, which picks a row in the splat atlas.
- Reynolds and Weber numbers from the normal speed and drop size give the spread factor (stain size / drop size), clamped to 1.1 to 5.5.
- Strong impacts (Weber-based test over 200 and spread over 2) use one of 10 spiny splat cells. Softer ones use one of the 6 streak cells.
- Stain length / width = `sin(84°) / sin(max(θ, 2°))`, clamped to 1 to 4, stretched along the surface-projected velocity. Shallow hits give the long, thin, tailed streaks in the clip.
- The stain size is clamped to a min/max per caller and multiplied by a user scale (0.25 to 4).
- If the splat would hang off a surface edge, it is retried at half size, then 0.55 × that. Otherwise it is dropped.
- Strong impacts also throw 2 to 4 (or 3 to 6) satellite splats around the main one.

**World runs.** A run starts where landed blood collects on a steep surface (`|n.z| < 0.6`). Landings add volume to a 1.2 × 1.2-unit cell that forgets after 30 s. A run starts once a cell holds 0.08, up to 128 live runs.

- Each step: `d = down projected on the surface`. If `n.z > 0.6`, it becomes a pool. If `|d| < 0.3`, age is over 20 s or volume is 0.008 or less, it stops, and drips a drop if `n.z < -0.3` and volume is over 0.003.
- Meander: `theta = sin(phase)*0.07 + bend + gauss*0.03`, with phase advancing at `2*meanderSpeed` per second. Speed is `clamp(volume*30 + 1, 1, 9) * 0.7` units/s.
- The surface is probed from +0.6n to -0.8n each step. Running off an edge releases a drop with velocity d × speed × 0.5, and a sharp crease (normals disagree, dot under 0.3) stops the run.
- Volume loss per step: `width(volume)*0.0012*step*absorb`. 30 % of runs absorb fast (3 to 6), so they stay short. The rest use 0.55 to 1.7.
- Per-run randomness: phase 0 to 6.28, meander speed 0.6 to 2.2, thickness `clamp(exp(gauss*0.42), 0.5, 2.2)`, bend `gauss*0.06`, width wobble frequencies 0.25 to 0.7 and 0.9 to 1.8.

**Pools.** Volume reaching up-facing surfaces is binned into 1.5 × 1.5 × 6-unit cells that forget after 60 s. A pool appears once a cell holds 0.15, and later blood merges into the nearest pool, so it keeps growing.

## Drawing: widths, soak-in and colour

**Body run width** at point i of n, with `t = i/(n-1)`:

```
soak  = exp(-(runAge - pointAge) / 3)                 // older blood looks thinner, as if soaking in
width = (soak*0.25 + 0.75) * noise_i * runWidth * (1 - 0.5t) * (0.4(1-t)² + 1),  at most 1.4 units
```

Runs are fat at the wound and thin towards the tip. Re-pose every point from its triangle each frame, and only connect neighbouring points less than 3 units apart, so a run that crossed a seam never draws a line through the body.

**World run width** (mm; × 0.06999 for units):

```
width(volume) = clamp(sqrt(volume)*14 + 3.5, 3.5, 10)
painted       = clamp(max(3, sqrt(volume)*12 + 2.5)
                * (1 + 0.22 sin(dist*f16 + phase) + 0.12 sin(dist*f17 + f18))
                * (1 + 0.9 exp(-dist/1.2))
                * thickness * (bead ? 1.6 : 1), max 10)
```

Beads are short fat lumps: each step, with chance `dt*0.36`, a bead 0.3 to 0.7 units long starts. A segment is painted every `width*0.001*69.99*0.9` units of travel. Each segment is one of 6 streak stamps, oriented along the run, widened by 0.92 to 1.08 ×, with length `segLen*0.6`, pushed 0.2 units off the surface.

**Colour.** The final colour is pulled towards linear (0.224, 0.016, 0). Fresh blood should stay glossy (high specular, low roughness) while thin runs dry darker over time.

## Porting to each project

Both receiving projects build their engine from source, so they can do the mask and the red-sheet pass properly. Skyrim cannot, and has to borrow the engine's own decals.

| Project | Engine | Mask and red sheet | Body mesh access | Units |
| --- | --- | --- | --- | --- |
| Brutally RealRTCW PCVR | iortcw source (`<RealRTCW project folder>\code`), OpenGL renderer | Own pass: redraw hit characters after the opaque pass with a skinning shader, sample a per-entity mask | MD4/MDS skeletal models carry bone weights; pose on CPU from the frame's bone matrices | About 40/m: scale lengths and speeds by 0.57 |
| Brutal Renegade | C&C Renegade source (W3D renderer), already has voxel gore, Jolt and splat-landing spray | Own pass in the W3D renderer, or a per-mesh mask texture blended in the skin shader | W3D skin meshes with bone influences; the voxel gore already maps hits onto the mesh | Metres in W3D: multiply lengths and speeds by 1/70 |
| Real Blood (Skyrim SE 1.6.1170) | Closed engine, SKSE plugin with CommonLibSSE-NG | Phase 1: runs drawn as chains of skin decals through the engine's own decal function. Phase 2: a cloned body overlay whose alpha is a mask texture Real Blood writes | Skinned BSTriShape: NiSkinPartition raw vertex data and NiSkinInstance bones, posed on CPU | 70/m, constants unchanged |

**Steps for an engine you own:**

1. Copy `BodyRuns.h/.cpp` unchanged. They need a posed mesh (positions, normals, index list, welded ids) and a dt, and nothing else.
2. Feed wounds from your hit code: the triangle hit, its barycentrics, the wound size, and heavy or not (power weapon, headshot, close range).
3. Pose the hit body on the CPU only while it has live runs, about 10k vertices at under a millisecond.
4. Give each body a mask texture in UV space (1024² R8 is enough for a body). Stamp every recorded point and run segment into it, converting triangle + barycentrics to UV. UV seams are handled because runs cross seams through the welded edge map.
5. In the skin shader, or a second pass, blend the blood colour by the mask. Add a little extra gloss where the mask is fresh.
6. For world blood, use the splat physics and wall-run rules from the drops section. Stamp into a world decal atlas or a world-space mask, whichever the engine has.

**Lessons from the earlier ports:**

- The Godfather showed that decals placed in world space slide and float when a body falls. Anchor everything to triangles and barycentrics, never to world positions.
- Body meshes often have flipped winding. Orient each face normal by its vertex normals, or runs will flow uphill on half the body.
- Run the simulation at a fixed 60 Hz with at most 0.25 s of catch-up, so VR frame-rate swings do not change how blood behaves.

## Reference code and files

Everything is in `<project folder>\handoff\` and in `Blood_System_Handoff.zip` beside it.

| File | What it is |
| --- | --- |
| `src/BodyRuns.h`, `src/BodyRuns.cpp` | Engine-free C++20 port of the body runs and wound creation. No dependencies |
| `test/test_runs.cpp` | Builds a torso cylinder with a UV seam and flipped triangles, bleeds 4 wounds for 30 s and writes the run polylines. `g++ -O2 -std=c++20` |
| `docs/TTWVR_BLOOD_RUNS.md` | The full reverse-engineering notes, with TTWVR addresses for every function |
| `re/*.c` | Ghidra output for the 39 TTWVR functions used. For reference only; it is the author's code |

**Key TTWVR addresses** (`TTWVR.dll` v1.2, image base 0x10000000):

| Address | Function |
| --- | --- |
| 0x1054d810 | Create a wound's bleeding sites |
| 0x10547740 | Step one body run |
| 0x1056fb50 / 0x1056f500 | Record a point / trim to 36 points |
| 0x10565190 | Draw body runs |
| 0x10470020 / 0x10473420 | Step / create a world run |
| 0x1046c6d0 | Splat shape from impact physics |
| 0x104621b0 | Place a splat with edge retries |
| 0x10472ff0 | Pools |

TTWVR is KUPOkinz's work, used here with his permission. Credit him in any project that uses this design.
