# Brutally RealRTCW VR: newest December source (voxel gore, blood layers, active ragdolls, HitReact)

This is the newest source for the systems described in the handoff doc
"Skyrim handoff: voxel gore, active ragdolls and HitReact" (https://claude.ai/artifact/NYCpfTs439gg9e7QJYkPsH).
Packed on 2026-12-20. Everything here is GPL v3 (see source/COPYING.txt).

## Where it lives on GitHub (public)

Repository: https://github.com/SkarKasm/Brutally-RealRTCW-VR

| What | Branch | Commit | Date |
|---|---|---|---|
| December 10 release (gameplay fixes, launcher). HitReact and active ragdolls are already in here, from the November 16 update | `main` (tag `v2026.12.10`) | 108a11c | 2026-12-10 |
| **Newest gore**: gore skeleton, blood runs (TTWVR), body splatter, wound walls / flesh collar / cut-edge lips | `gore-wound-walls` (same commit as `dynamic-blood-runs`) | 4063439 | 2026-12-14 |
| Corpse cull fix (renderer: ragdolls culled by their own bones) | `fix/ragdoll-cull` | da9702b | 2026-12-19 |

`main` does NOT have the December 14 gore or the December 19 fix yet. That is why a look at `main`
finds older code. The newest gore is on `gore-wound-walls`; the cull fix sits on its own branch off `main`.

`source/` in this zip is `gore-wound-walls` (4063439) with the corpse cull patch applied on top,
so it is the newest of everything in one tree.

## What is in source/

| Path | System |
|---|---|
| `code/gore/gorecore.cpp/.h` | Voxel carving core, engine-free, metres (the reusable piece) |
| `code/gore/bloodruns.cpp/.h` | Blood runs walking the skin mesh (after KUPOkinz's Dynamic Blood System in TTWVR; credit him) |
| `code/cgame/cg_gore.cpp/.h`, `cg_vrgore.c` | RTCW glue for the gore: skin with holes, wound walls, edge flesh, skirts, pieces, soak |
| `code/cgame/cg_vrblood.c`, `cg_vrextras.c` | Spray, drops, marks, wall runs |
| `code/hitreact/` | HitReact engine: plain C library on Jolt (hr_humanoid.c = brain, hr_physics.cpp = body and muscles), with its README, CHANGES, tests and tools |
| `code/cgame/cg_ragdoll.c`, `cg_physworld.c`, `cg_physics.h` | RTCW glue for the active ragdolls and the level collision |
| `code/renderer/tr_animation.c` | R_CullModel with the December 19 ragdoll cull fix |
| `misc/vr/gore_skeleton/` | Script that fits the low-poly bone shapes into each model |
| `misc/vr/voxel_gore/`, `misc/vr/blood_fx/` | Gore shaders, blood atlas and pk3 builders |
| `docs/BLOOD-RUNS.md` | Blood runs design notes |

Not included: the rest of the RTCW engine (clone the repo for it), and the low-poly skeleton
mesh itself (z_vr_skeleton.pk3). That mesh is 606tom's "Lowpoly Skeleton" under an Extended Use
License; check the licence before using it in a second game.

## patches/

- `01-december-14-gore-on-top-of-december-10/`: the six December 14 commits as git patches, on top of `main` 108a11c.
- `02-december-19-corpse-cull-fix.patch`: the renderer fix, on top of `main` 108a11c.

To rebuild the same tree: `git clone -b gore-wound-walls https://github.com/SkarKasm/Brutally-RealRTCW-VR`
then `git apply patches/02-december-19-corpse-cull-fix.patch`.

Status: the December 14 gore and the December 19 cull fix were tested offline only, not yet in the game.
