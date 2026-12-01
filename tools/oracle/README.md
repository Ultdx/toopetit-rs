# Oracle dumps

Node scripts run against the TypeScript engine (`C:\Development\Projects\test-voxel-engine`, its sources compiled next to themselves)
that write the golden data the port's tests compare against. Run from the oracle's folder: `node <script> [args]`.
The physics port's scripts (`dump_js_math`, `dump_soft`, `dump_crash`, `dump_granular`, `dump_granular_terrain`, `dump_fracture`,
`dump_structure`; plan `docs/plans/physics-port.md`) import the oracle by its absolute path and write next to themselves: run them
from this repository's root (`node tools/oracle/dump_soft.mjs`). None reads Rapier or the oracle's wall clock; each gives
byte-identical output run twice.

| Script | Writes | Read by |
| --- | --- | --- |
| `dump_extents.mjs` | `crates/tp-scene/tests/data/column-extents.json` (`ChunkJob.extent`, `under` of 125 columns) | `column_extent_oracle.rs` |
| `dump_models.mjs test-models scenes <dir>` | `<dir>/test-models-<model>.vox.json.gz` and `test-models-resolved.json` (copied as `crates/tp-scene/tests/data/models/human.vox.json.gz`, `statue.vox.json.gz`, `test-models-resolved.json`) | `models_baked.rs` |
| `dump_poses.mjs <out>` | `crates/tp-scene/tests/data/models/human-poses.json` (`samplePose`) | `models_baked.rs` |
| `dump_walk.mjs <out>` | `crates/tp-world/tests/data/test-models-walk.json` (actors stepped without physics) | `model_actors.rs` |
| `dump_walk_physics.mjs` | the actors' roots with physics, printed (compared by eye: the walker stops at the statue) | — |
| `dump_fbx.mjs` | `crates/tp-scene/tests/data/models/jpeg.json` (the oracle's JPEG fixtures decoded: sizes, FNV-1a of their RGBA), `models/fbx/*.fbx` and their `*.vox.json.gz` (FBX files of the oracle's test generator and their model data), and, with Mixamo's files on this computer, `tests/data/local/erika.vox.json.gz` and `erika-spec.json` (git-ignored) | `models_fbx.rs` |
| `dump_shallow_dig.mjs [out]` | `crates/tp-physics/tests/data/shallow-dig.json` (`ShallowWater` over a channel, a pit dug beside it, `forget` and the edit's wake: depths, awake tiles, substeps at 6 checkpoints) | `shallow_dig_oracle.rs` |
| `dump_loose_deposit.mjs [out]` | `crates/tp-world/tests/data/loose-deposit.json` (`deposit` on a stub ground of voxels: 150 grains, each cell laid and each grain falling on) | `loose_deposit_oracle.rs` |
| `dump_loose_throw.mjs [out]` | `crates/tp-physics/tests/data/loose-throw.json` (`throwGrain` on a stub: 300 grains of a blast's loose matter, their position and velocity) | `loose_throw_oracle.rs` |
| `dump_trig.mjs <out.bin>` | V8's `Math.sin` and `Math.cos` of 207 201 angles, against which `tp_math::js_sin` and `js_cos` were checked (0 differ) | — |
| `dump_js_math.mjs [out.bin]` | `crates/tp-math/tests/data/js-math.bin` (V8's `Math.exp`, `pow(f, 1.5)`, `atan2`, `cbrt`, `tan` over the physics modules' arguments, as little-endian doubles) | `js_math_oracle.rs` |
| `dump_soft.mjs [out]` | `crates/tp-world/tests/data/soft/soft-golden.json` (`lab`'s rubber block and cushion: `SoftBody`'s lattice, cuts, a box removed, kicks, steps on a stub carrier with stub contacts, the drawn deformation) | `soft_oracle.rs` |
| `dump_crash.mjs [out]` | `crates/tp-physics/tests/data/crash/crash-golden.json` (phase 31's deformation without physics: `dentSize`, `breakReach`, `crashMarks`, `crashRestitution`, `planeAt`, `PlasticNet`, and `DentJob`, `CrushJob`, `TearJob`, `FlattenJob` on three bodies built by recipe; `ploughGround` and `BermJob` on a stub ground of 16 columns; each job the same at two budgets; bricks as FNV-1a 64) | `crash_oracle.rs` |
| `dump_granular.mjs [out]` | `crates/tp-physics/tests/data/granular/granular-golden.json` (the tables and `pieceSide`; 37 single `check`s on a static object's space; 18 relaxations of a static object to rest, alone or with flight; 60 `scatter`/`clods`/`rubble` calls on stubs; the clock frozen) | `granular_oracle.rs` (tp-physics) |
| `dump_granular_terrain.mjs [out]` | `crates/tp-world/tests/data/granular/granular-terrain-golden.json` (a sand pit, the pit around a steel post, a grass roof's collapse, on the streamed terrain to rest; the clock frozen) | `granular_oracle.rs` (tp-world) |
| `dump_fracture.mjs [out]` | `crates/tp-physics/tests/data/fracture/fracture-golden.json` (`draw`, `edgeFactor`, `nearestSeed`, `subSeeds`/`pieceOf` over grids; `FractureJob` on 20 plans over 12 recipe volumes (seeds, pieces, writes, island seeds, `coreParts`), stepped by count; the plans `fractureBody` builds; `takeOff`'s feet of 3 volumes) | `fracture_oracle.rs` |
| `dump_structure.mjs [out]` | `crates/tp-physics/tests/data/structure/structure-golden.json` (`StructureNet`: 30 lattices set by hand and solved; `test-city`'s wall, slab, chimney, building A and a storey as the bricks the lattice reads, cut by boxes: read as the world reads, calibrated or not, solved, the first wave and up to 12 waves after) | `structure_oracle.rs` |
