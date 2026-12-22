# TTWVR blood runs: reverse-engineered design

> **Two separate systems.** Sections 2-7 are the **world** runs (walls, floors; painted into the world blood map).
> **Section 10 is blood running down bodies**, which walks the posed body mesh triangle by triangle.

Source: `TTWVR.dll` v1.2 (NVSE plugin, PDB path `C:\Users\KUPOkinz\Desktop\TTWVR\build\RelWithDebInfo\TTWVR.pdb`),
decompiled with Ghidra 12.0.4 (no auto-analysis, targeted functions) on 2026-12-14. Used with the author's permission.
Units: New Vegas game units, **70 units = 1 m** (the code uses 69.99 and 0.014287756 = 1/69.99). Skyrim uses the same scale.
Widths are in millimetres and converted with `mm * 0.001 * 69.99`.

## 1. Where things are

| Address | What it is | Profiler label |
|---|---|---|
| `0x1046a8d0` | fixed-step driver: accumulates frame time, runs `round(min(t,0.25) * 60)` steps of `0x10470020` | |
| `0x10470020` | **one 1/60 s step of every live run** | (runs / pools) |
| `0x10473420` | **create a run** where landed blood has collected | |
| `0x1046a210` | paint one run segment (or the starting blob) | |
| `0x1046a840` | run width from volume (mm) | |
| `0x1046a090` | painted width of a run at its current distance (mm) | |
| `0x1046c100` | probe a surface owner between two points: hit fraction + triangle index | |
| `0x10460a20` | a flying drop lands on a surface: stain, splash, glancing bounce or run | `lay: onto bodies` (44) |
| `0x1046e110` | landing splash: 2-4 (or 3-6) satellite splats | |
| `0x104621b0` | place one splat/stain on a surface | |
| `0x10460320` | spawn a flying drop (owner, pos, vel, volume, ...) | |
| `0x10469800` | release queued drops whose time has come (ballistic catch-up) | `bleed: drops let go` (38) |
| `0x10472ff0` / `0x1045fc20` | create / merge into a pool | |
| `0x10565190` | per body: pose each bleeding site's skin-anchored points and draw them | `runs flow` (10) |
| `0x10471b60` | xorshift32 RNG -> [0,1) ; `0x10471f40` = uniform(a,b) ; `0x1045e7f0` = Gaussian (Box-Muller) | |

Profiler label table at `0x10c531b8` (45 entries; index = profiler id passed to `0x1000f1dc`).

## 2. Run record (0x60 bytes, list at `0x11d051f0`, max 128 live)

| idx (float slot) | meaning |
|---|---|
| 0 | surface owner (object with triangle list at `+0x20`, stride 0x34, triangle normal at `+0x24`) |
| 1-3 | position |
| 4-6 | surface normal at position |
| 7-9 | position of the last painted point |
| 10 | volume (blood left) |
| 11 | age (s) |
| 12 | phase (shared by meander and width wobble) |
| 13 | meander speed |
| 15 | thickness factor (log-normal) |
| 16, 17, 18 | width-wobble frequencies / phase |
| 19 | fixed bend (meander bias) |
| 20 | absorption factor |
| 21 | bead length left |
| 22 | distance travelled |
| 23 | flag byte (copied from a thread-local "context" byte) |

## 3. Run creation (`0x10473420`)
Called when a landing drop hits a **steep** surface (`|normal.z| < 0.6`).
* Landed volume is accumulated in a cell keyed by position quantised to **1.2 x 1.2** units; a cell forgets after **30 s**.
* When the cell holds **>= 0.08** volume and fewer than 128 runs exist, a run starts there with volume = the cell's total (cell reset):
  * phase = U(0, 6.28); meander speed = U(0.6, 2.2)
  * thickness = clamp(exp(Gauss * 0.42), 0.5, 2.2)
  * wobble: f16 = U(0.25, 0.7), f17 = U(0.9, 1.8), f18 = U(0, 6.28)
  * bend = Gauss * 0.06
  * absorption = 30 %: U(3, 6) (short runs) ; 70 %: U(0.55, 1.7)
  * paints a starting blob immediately (`0x1046a210(run, pos, 1)`).

## 4. Run step (`0x10470020`, dt = 1/60)
```
age += dt
g = (0,0,-1); d = g - n * dot(n,g)          // downhill along the surface; |d| = sin(slope)
if n.z > 0.6:                                // upward-facing: becomes a pool
    merge into nearby pool, else create pool; remove run
elif |d| < 0.3 or age > 20 or volume <= 0.008:
    if n.z < -0.3 and volume > 0.003: spawn drop at pos - n*0.2, zero velocity, volume   // drips off an overhang
    remove run
else:
    d = normalize(d)
    phase += 2 * dt * meanderSpeed
    theta = sin(phase) * 0.07 + bend + Gauss * 0.03
    d = normalize(d + theta * cross(n, d))   // small rotation about the normal
    step = clamp(volume*30 + 1, 1, 9) * 0.7 * dt
    p = pos + d*step
    probe surface from p + n*0.6 to p - n*0.8
    if no hit:                               // ran off an edge
        spawn drop at p + n*0.1 with velocity d * (speed*0.5); paint segment; remove run
    else:
        pos = hit point; n2 = hit triangle normal (flipped to the old side)
        if dot(n2, n) < 0.3: paint segment; remove run      // sharp crease
        n = n2
        dist += speed*dt
        volume -= width(volume) * 0.0012 * step * absorption
        bead = max(0, bead - step); if rand < dt*0.36: bead = U(0.3, 0.7)
        if |pos - lastPainted| >= width(volume)*0.001*69.99*0.9: paint segment; lastPainted = pos
```

## 5. Widths
* `width(volume)` (`0x1046a840`) = clamp(sqrt(volume)*14 + 3.5, 3.5, 10) mm
* painted width (`0x1046a090`) = clamp( max(3, sqrt(volume)*12 + 2.5)
  * (1 + 0.22*sin(dist*f16 + phase) + 0.12*sin(dist*f17 + f18))
  * (1 + 0.9*exp(-dist/1.2))            // fat head, tapers
  * thickness * (bead > 0 ? 1.6 : 1), <= 10) mm

## 6. Painting a segment (`0x1046a210`)
* Re-probes the surface at the end point (same 0.6 / 0.8 probe).
* Segment: one of 6 streak stamps (atlas cells 10-15, random), oriented along the segment direction
  (tangent = segment dir, binormal = cross(dir, n)), centred at the segment midpoint, pushed 0.2 off the surface along n.
  width = paintedWidth * U(0.92, 1.08) * table[cell]; length = max(segLen*0.6*table[cell], width*0.5).
* Start blob (flag 1): round stamp, size width(volume)*0.8*table[cell], 0.2 off the surface.
* Stamps go to the body map when the surface is a body, otherwise to the world blood map.

## 7. Drops
Ballistic: `z += vz*t - 343.30096*t^2`, `vz -= 686.6019*t` (g = 9.81 m/s^2 at 70 units/m). Landing on a steep surface
feeds run creation; a glancing hit with speed (dot < 0.34 * |v|) re-launches the drop along the surface.

## 8. Bodies (from the shaders and `0x10565190`)
* Body blood is painted into a sparse 3D page grid in the body's **rest pose** (about 1 mm texels), so it follows the skin.
* Drawn by re-rendering the body after the world with a skinning vertex shader (bone palette, 80 bones max) that passes the
  rest-pose position; the pixel shader looks the blood up in the pages, depth-tests against the scene, and ray-marches holes.
* Bleeding sites (up to 24 per body, 236-byte records) keep skin-anchored point lists; each frame they are posed and drawn.

## 9. Port notes for Skyrim (Real Blood)
* Same 70 units/m scale, Z up: constants carry over unchanged.
* Surface owner = the actor's skinned body geometry. Simulate in **world space on the current pose** for direction (gravity
  must be "now"), but store painted points **skin-anchored** (triangle + barycentrics, i.e. rest pose) so runs stay on the skin.
* Phase A: paint with our own body-map renderer (D3D11 pass after the world).

## 10. Body runs (the part we want) - `0x10547740`

Called per bleeding site per frame from worker threads (results joined in `0x105473f0`, which logs
"[wound] following the skin faulted"). Each body has up to 24 sites (0xEC-byte records at body+0x244).

### Site record (int-slot index)
| slot | meaning |
|---|---|
| 0 | type. **0 = drip run**; non-zero = spreading stain around a wound |
| 2 | lifetime (s) ; 3 speed ; 7 seed (around pi) ; 8 wobble frequency ; 9 age |
| 10 | distance since the last recorded point |
| 13 | body piece (mesh) id ; 14 current triangle ; 15 (ushort at +0x3c) anchor id |
| 16-18 | barycentric position in the current triangle |
| 19-23 (bytes +0x4c/+0x50) | point list (36-byte points: anchor id, position, width, ...), max 36 |
| 24 (+0x60) | status / stop-reason string ; byte +0x31 alive |
| 31, 32 | "follow a given direction" length left / length done ; 33-35 that direction |
| 36-38 | current direction |

### Step (dt, wound centre `c`)
```
age += dt; if age >= lifetime: stop
budget = pow(1 - age/lifetime, type != 0 ? 1.5 : 0.7) * speed * dt   // 0x109e7f70 = CRT pow
minStep = (type == 0) ? 0.55 : 0.08                 // units between recorded points (7.9 mm / 1.1 mm)
loop while budget > 0.0001 and alive:
    tri verts = posed (skinned, current pose) positions; n = face normal oriented by vertex normals
    g = (0,0,-1); down = g - n*dot(n,g); slope = |down|
    P = barycentric position
    if type != 0:                                   // spreading from the wound
        k = age * 0.45 / lifetime
        out = normalize(project(P - c onto surface))
        dir = normalize(down/slope * k + out * (1-k))
        dir = rotate(dir about n, (seed - pi) * 0.12)
    elif followLength > 0:                          // drip run first follows a given direction (e.g. along a cut)
        dir = normalize(project(givenDir))
        if dir.z > 0.1 and followDone > 1.5: followLength = 0      // stops following once it would climb
        followLength -= step ; followDone += dir.z>0 ? ... (see code)
    else:                                           // gravity
        if slope < 0.08:
            if n.z < -0.3: drip off as a falling drop (0x1052f0f0) else stop
        speedFactor = slope < 0.3 ? slope/0.3 : 1
        a = sin(age*freq*2.7 + seed*1.9)*0.06 + sin(age*freq + seed)*0.1
        dir = rotate(down/slope about n, a)
    step = clamp((minStep - distSinceLast) / speedFactor, 0.01, budget)
    P' = P + dir * step * speedFactor ; recompute barycentrics in this triangle
    if all >= 0: stay ; else: cut at the edge that is crossed first
        neighbour = edge map lookup on WELDED vertex ids (crosses UV seams)
        if neighbour: continue on it with the remaining budget
        else (open edge, e.g. neckline):
            if edge nearly horizontal: try to hop onto an adjacent body piece (0x1055f060)
            else slide along the edge to its lower vertex
    distSinceLast += moved; if distSinceLast >= minStep: record point (0x1056fb50), distSinceLast = 0
```
* Recording a point (`0x1056fb50`): width smoothed with noise `w = w*0.6 + (rand*0.6 + 0.7)*0.4`, then appends
  (anchor id, posed position, width, ...). When the list hits 36 points, `0x1056f500` deletes the middle point that
  deviates least (< 0.08 units) from the line through its neighbours, so the shape survives.
* Drawing (`0x10565190`, every frame): points are re-posed from their anchors; width by type
  (type 0: `((x)*0.25+0.75) * w * siteThick * (1 - 0.5t) * (0.4(1-t)^2 + 1)` where x comes from how far the point
  is below the site's start, capped 1.4), segments drawn between points less than 3 units apart.

### Site creation (`0x1054d810`, called when a wound lands on a body mesh)
`rand()` = `0x1056dc50`: per-thread xorshift32, `(x % 100000) / 100000`, so U[0,1).
* Rejects meshes with fewer than 3555 vertices (only full bodies bleed this way) and raycasts the hit (radius 16) onto the mesh.
* `scale = clamp(woundSize / 2.4, 0.8, 1.6)`.
* Run count per wound (object kind 7, robots, gets none):
  * normal wound: `total = 3 + int(pow(rand, 1.3) * 17.99)` (3..20, mostly small), first `nA = 4 + int(rand * 2.99)` (4..6)
  * heavy wound (body flag +0x2a8): `total = 14 + int(rand * 10.99)` (14..24), `nA = 8`
* Start delays: `t = 0.03 + rand*0.1`. Runs `0..nA-1` start one after the other, `t += 0.05 + rand*0.1` each.
  Later runs start at `base + 0.3 + rand*2.2` (heavy: `base + 0.15 + rand`), so they trickle out over ~2.5 s.
* Per run, all **type 0** (drip runs):
  * lifetime `3 + rand*13` s (heavy: `8 + rand*16`)
  * speed `1.6 + rand*2.4` units/s
  * width `(0.28 + rand*0.17) * 1.5 * scale` units (slots 4 and 5)
  * slot 6 = -10 (no follow direction), triangle = -1 (anchored on the first step)
  * seed `rand * 6.28`, wobble frequency `0.8 + rand*2`
* At most 24 sites per body; extras are dropped.
* Type 4 (cut line) sites come from the cut placer `0x10556990`; on stabs every site gets lifetime `1.5 + rand*2.5`,
  speed x0.6, width x0.5.

### Still unknown
* Exact start point of each run around the wound (resolved on the first step from the hit point).
