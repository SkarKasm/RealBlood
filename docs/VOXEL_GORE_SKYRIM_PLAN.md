# Real Blood: voxel gore in Skyrim (translation of the Brutally RealRTCW VR handoff)

Source: "Skyrim handoff: voxel gore, active ragdolls and HitReact" (2026-12-20).
Target: Skyrim SE/AE 1.6.1170, SKSE64, CommonLibSSE-NG, the existing RealBlood.dll.

## Scope and order

The handoff covers three systems. This plan does **voxel gore first**, because Real Blood already has the
hits, the body meshes, the D3D hook and the blood that gore plugs into. Active ragdolls (HitReact on a Jolt
sidecar world) are a separate, larger project and come after gore works. Nothing in the gore plan depends on them.

Licence: **Real Blood is GPL v3** (decided 2026-12-20; LICENSE added). gorecore and HitReact are GPL v3. Credit
KUPOkinz (blood design) and evilSheep (layered gore idea). The 606tom skeleton licence must be checked
before using the fitted bone shapes. Bone rods need no licence.

## What Real Blood already has that gore reuses

| Need (handoff) | Already in Real Blood |
| --- | --- |
| Bind-pose skin and per-vertex bones | `Body` reads each skinned piece's raw vertex buffer, rest positions (`b.rest`), bone weights and UVs, and poses it on the CPU (`PoseOnce`) |
| Hit point and direction for blades | Precision post-hit callback: `hitPos`, `hitPointVelocity`, `separatingNormal` per contact |
| Hit point and direction for arrows | 0.9.18: the arrow found in `Projectile::Manager` after the hit (position and facing) |
| A second draw of a body piece | The see-through copy of a piece sharing the original skin instance ("wound layer laid over ... same vertex buffer, skin copied"). This answers the handoff's open question 2: yes, a copy can share the skin instance |
| Own shaders in the game's draw | `WoundShader`: D3D11 hooks, runtime HLSL compile, our pixel shader swapped in for chosen draws, the game's light constants read |
| Layers 7-9 (soak, runs, drops, world marks) | Sheets (soak and runs on the skin), drops, wall runs, pools, stump bleeding; Sanguine Symphony floor blood passed through |

What is dropped: the painted slash and the parallax "depth" shader. Real geometry replaces them.

## Units

Skyrim is about 70 units per metre (1 unit = 1.43 cm). gorecore works in metres. Convert at the boundary:
`m = units / 70`. A 1 cm voxel is 0.7 units. A human body piece is about 0.5 x 0.3 x 1.85 m, so about 280k cells at
1 cm, about 1 MB per body with state + depth + bone. The cap of 24 wounded bodies fits easily.

## The pieces, translated

### 1. Voxelising (once per mesh set, worker thread)

- Input: the body piece's rest-pose triangles and dominant bone per vertex, which `Body` already has. Body morphs
  (BodySlide presets, RaceMenu/OBody sliders) are already in the vertex buffer Real Blood reads, so each actor
  is voxelised from its own shape. Cache by vertex-buffer pointer.
- Only flesh pieces are voxelised: body, hands, feet, head. Armour and clothing are shells, not volume (see 5).
- `VoxelBody::build(body, 0.01f)` on a worker thread on the first hit. The hit is queued until the grid is ready
  (about 100-300 ms); the wound then appears with its blood.
- Bones: first `addBoneRod` between Skyrim joints (`NPC L Thigh -> NPC L Calf`, `NPC Spine -> NPC Neck`, a
  sphere for the skull from `NPC Head`), radii from body size. Fitted low-poly bones come later.

### 2. Taking a hit into rest pose

- Hit point: nearest posed triangle and barycentric (Real Blood does this already), then the same barycentric
  on the rest triangle gives the rest point exactly.
- Direction: through the inverse of the hit triangle's dominant-bone transform (pose x rest inverse).

### 3. Carving

The December glue already has both blade cuts, `Gore_Slice` in `cg_gore.cpp`:
- `limbRadius == 0`: a **slit**: a cut along the blade's line (half length `reach`, turned by `roll`), up to 3.5 cm deep
  in its middle and shallow at its ends (`in > deep * (1 - u^2)`), one cell wide. That is the realistic slash.
- `limbRadius > 0`: a **cut across a limb**: a slab square to the bone; blows close by carry on in the same cut,
  and once nothing holds the limb on it is chopped (`Gore_Chop`, then `Gore_Sever`).

For Skyrim: `point` = Precision `hitPos`, `dir` = the blade's motion into the body (`hitPointVelocity`), `roll` =
the blade's own axis from the weapon node (so the slit lies along the edge), `reach` from Precision's capsule
length and the weapon (dagger short, greatsword long). Several contacts in one swing = several slits joined
along the swing. Arrows use `Gore_Shot` (tube) and stop at bone.

(Below is the earlier, pre-December idea, kept for reference.)

RealRTCW carves bullets. Skyrim is mostly blades.

- **Arrows and bolts:** `carve(entry, dir, rIn, rOut, energy)` as in RTCW. Arrows rarely exit: energy from
  weapon damage x draw power. Suggested starting values: rIn 0.004 m, rOut 0.005 m; energy = 0.10 + 0.004 x damage,
  stopping at bone.
- **Blades (new primitive `slash`):** the blade is a line, not a point. Each Precision contact gives a point
  and the blade's velocity; the blade's axis comes from the weapon node's rotation, and its length from
  `GetAttackCollisionCapsuleLength`. Contacts across the frames of one swing form a swept surface. Carve
  every cell within a thin half-width (about 0.3-0.6 cm, wider for axes) of that surface, down to a depth from
  damage, power attack and weapon type. The cut's shape is then the blade's real path (its curve, its angle,
  shallow at the ends where the edge only grazed), with no faked curve or taper.
- **Blunt:** no carve; bruises and splits as now.
- Energy and bone cost work as in RTCW: a blade stops at bone unless it is a heavy two-hander power attack.

### 4. Skin with holes: Skyrim's hardest step

**December method, which replaces the options below:** `BuildSkin` decides per skin triangle: keep it whole, drop it,
or cut it into sub-triangles stored as barycentric corners of the parent. Only triangles near changed
voxels are recomputed (Refiner). In Skyrim this goes into the DrawIndexed hook Real Blood already has:
- Track which vertex buffer and index buffer are bound (add `IASetVertexBuffers` / `IASetIndexBuffer` hooks),
  mapped to the wounded `Body`.
- When the game draws a wounded piece's partition: draw it with **our index buffer** (the kept triangles of that
  index range, same vertex buffer, the game's own shaders and bone matrices), then the **sub-triangles from our
  own vertex buffer in the game's vertex format** (stride/description Real Blood already reads; position, UV,
  normal, tangent interpolated from the parent; bone weights interpolated within the partition's palette), then
  the **wound walls** with our shader.
- The skin keeps the game's lighting, ENB and textures exactly, because it is still the game's draw.

(The options below are fallbacks only.)

The game draws the body with its own lighting shader, which Real Blood cannot edit. Three options, in order of preference:

1. **Alpha-tested skin.** gorecore's `bakeMask` gives a rest-space hole mask. Bake it into the piece's UV
   space: for each texel, its rest position (rasterise the triangles in UV, storing rest positions), and hole if
   a CARVED cell is within reach. UV seams are handled automatically because the test is in 3D. Give the
   wounded piece its own copy of its diffuse texture with that mask in alpha (GPU copy plus one small pass), and
   an `NiAlphaProperty` with alpha test. The engine then does the cut-out itself. Cost: a 2048 RGBA copy is
   16 MB per wounded piece, capped (oldest wounded bodies lose holes first).
2. **Depth punch.** If the skin shader ignores diffuse alpha: before the piece's draw, draw the hole region
   with depth "nearest" and no colour, so the skin fails the depth test there. The wound walls are drawn first.
3. **Triangle subdivision** as in RealRTCW: a per-actor index and vertex buffer copy with sub-triangles. Most
   faithful, most engine work. Only if 1 and 2 leave visible edges.

The handoff's edge-flesh (layer 5) and skirts (layer 6) hide the jagged voxel edge in all three options.

### 5. Armour and clothes

The hole must go through the clothes and the body together. Clothes get no voxels: their triangles are cut
against the body's carved cells, like the skin (they lie just outside it).

**Metal armour (decided):** it dents first and is cut through the lower the enemy's health is. A hit on metal
pushes the armour's vertices near the hit inward (a dent, drawn from our own vertex-buffer copy in the same
draw substitution) and leaves the body uncut. Whether a hit cuts instead depends on the victim's health: from
full health, metal only dents; as health drops, the chance that the blow goes through (armour cut, body carved)
rises to near certain when nearly dead. Metal is told by the armour's keywords (ArmorMaterial*, heavy armour)
or its type. Cloth and leather always cut.

### 6. Wound walls (layers 3-6)

- `remesh(true)` (or `remeshRegion` for what the last carve touched): the flesh mesh, with depth and bone per vertex.
- Each wall vertex copies the four bone weights of the nearest skin vertex (the handoff's December rule, so
  tunnels stay in elbows and knees).
- Drawn by Real Blood: posed on the CPU each frame (Real Blood already poses bodies), then drawn in the
  hooked D3D pipeline right after the piece's own draw, with our own vertex and pixel shader. The camera's
  view-projection is read from the game's per-frame constant buffer (layout from Community Shaders'
  `Lighting.hlsl`; verify on 1.6.1170). Colour from depth (layer 4: pink-red near the skin, dark muscle
  deeper, bone white), lit with the game's directional light as the current wound shader does.
- Edge flesh and skirts added to this mesh as in RealRTCW.

### 7. Blood (layers 7-9)

Kept from Real Blood and rewired: soak stain round the opening on the sheet; runs start at the wall rim and stop
where skin is gone; drops and stumps as now; floor blood is Sanguine Symphony's (passed through).

### 8. Pieces and dismemberment

`pieces()` after a carve can sever a hand or forearm. Dismembering Framework already cuts limbs natively, so
leave dismemberment to it at first, and only let Real Blood sever what a blade really cut through, later.

## Milestones (each playable on its own)

1. **Offline:** gorecore builds inside the Real Blood CMake project. A debug key dumps an NPC's body piece (rest
   triangles, bones) to a file; an offline tool voxelises it, carves a slash, and writes OBJ files of the walls.
   Pass: the walls look like a cut, in the right place, in Skyrim units.
2. **Grid in game:** voxelise on the first hit (worker thread), log cells, time and memory. No drawing yet.
3. **Walls drawn:** the flesh mesh drawn and posed with the body. Pass: stays in place when the body moves,
   ragdolls and bends at the elbow.
4. **Holes in the skin:** option 1 (alpha test). Pass: you see into the cut, no skin-inside or see-through ring
   at any angle.
5. **Slashes from Precision and arrow tunnels**, with sizes from damage.
6. **Clothes and armour** cut together with the body; edge flesh and skirts.
7. **Blood rewired** to the new wounds.
8. **Later:** severed pieces; then the active ragdolls (HitReact + Jolt) as their own project.

## How milestones 3 and 4 were done (0.9.29)

A 0.5 cm voxel cannot show a slash 5 mm wide: the voxel walls came out jagged and wide, with raw flesh showing round
them. So sword cuts are cut exactly instead (`src/gore/cutmesh.h`): the skin's triangles are split along the sides of the same
line the painted slash follows, and each new edge hangs a wall down to the bottom of the cut. The voxel grid
(`Gore.cpp`) stays as it was, for what needs volume later (limbs cut through, severed pieces).

- **Drawing** (`src/CutDraw.cpp`): the lighting and utility shaders' SetupGeometry says which piece is being drawn. For a
  wounded one, each partition's DrawIndexed becomes: the kept triangles (our index buffer), our triangles (our vertex
  buffer, the piece's own format), then the walls with our pixel shader. All use the game's skinning, so nothing is posed
  on the CPU. The blood layers over the piece are cut the same way.
- **Heavy armour** dents (its vertices pushed in, in the same substitution) and is cut through more often as health falls: never above
  90 % health, always below 15 %.
- **Not yet:** FaceGen heads (their positions are a separate stream; they keep the painted cut), skin under clothes that
  were cut, arrows, runs starting at the rim.
- **Settings:** `bDrawCuts`, `fCutWidth`, `fCutDepth`, `bArmourDents`, `fDentDepth`.
- **Check:** `gore_offline --slash <dump.bin | mesh.obj | test> <out prefix>` builds exactly what is drawn and fires rays into the cut.

## December source

`ref/brutally-realrtcw-2026-12-20/` (branch `gore-wound-walls` 4063439 + the 19 December cull fix). Relevant:
`code/gore/gorecore.{h,cpp}` (432 lines: build, addBoneRod, carve, pieces, remesh), `code/cgame/cg_gore.cpp`
(2,701 lines: skin with holes, FleshWeights, collar, BuildLips, bone fitting, Slice, Chop, Sever, runs glue,
Draw), `code/gore/bloodruns.{h,cpp}` (TTWVR runs; Real Blood has its own BodyRuns from the same design).

## Open questions for the user (answered 2026-12-20: GPL v3; metal dents then cuts by health; December code is the base)

- The newest gorecore: the December build (fitted bones, skirts, nearest-skin bone blend) was not found on
  this PC; the newest found is `<Renegade project folder>\Code\VoxelGore\gore\gorecore.{h,cpp}` (19 Nov, 30 KB).
- GPL v3 for Real Blood: confirm.
- Whether metal armour should cut, dent or deflect.
