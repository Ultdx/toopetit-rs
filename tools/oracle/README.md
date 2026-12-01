# Oracle dumps

Node scripts run against the TypeScript engine (`C:\Development\Projects\test-voxel-engine`, its sources compiled next to themselves)
that write the golden data the port's tests compare against. Run from the oracle's folder: `node <script> [args]`.

| Script | Writes | Read by |
| --- | --- | --- |
| `dump_extents.mjs` | `crates/tp-scene/tests/data/column-extents.json` (`ChunkJob.extent`, `under` of 125 columns) | `column_extent_oracle.rs` |
| `dump_models.mjs test-models scenes <dir>` | `<dir>/test-models-<model>.vox.json.gz` and `test-models-resolved.json` (copied as `crates/tp-scene/tests/data/models/human.vox.json.gz`, `statue.vox.json.gz`, `test-models-resolved.json`) | `models_baked.rs` |
| `dump_poses.mjs <out>` | `crates/tp-scene/tests/data/models/human-poses.json` (`samplePose`) | `models_baked.rs` |
| `dump_walk.mjs <out>` | `crates/tp-world/tests/data/test-models-walk.json` (actors stepped without physics) | `model_actors.rs` |
| `dump_walk_physics.mjs` | the actors' roots with physics, printed (compared by eye: the walker stops at the statue) | — |
| `dump_actors.mjs` | `crates/tp-world/tests/data/actors/` (test-models' model actors without physics: `commands.json`, actor/v1 over 360 steps; `limp.json`, the instant an actor goes limp; `cuts.json`, cells cut from its parts and the pieces made; `picks.json`, rays through its parts), and with Mixamo's files on this computer `tests/data/local/actors-erika.json` (git-ignored) | `actors_oracle.rs` |
| `dump_fbx.mjs` | `crates/tp-scene/tests/data/models/jpeg.json` (the oracle's JPEG fixtures decoded: sizes, FNV-1a of their RGBA), `models/fbx/*.fbx` and their `*.vox.json.gz` (FBX files of the oracle's test generator and their model data), and, with Mixamo's files on this computer, `tests/data/local/erika.vox.json.gz` and `erika-spec.json` (git-ignored) | `models_fbx.rs` |
| `dump_shallow_dig.mjs [out]` | `crates/tp-physics/tests/data/shallow-dig.json` (`ShallowWater` over a channel, a pit dug beside it, `forget` and the edit's wake: depths, awake tiles, substeps at 6 checkpoints) | `shallow_dig_oracle.rs` |
| `dump_basins.mjs [out]` | `crates/tp-physics/tests/data/basins.json` (`addBasin`, `outlet`, `overflow` over a synthetic valley: three lakes down to a sea, a hollow made a basin, a source through tiles, rain, a dig; basins, tiles, depths at 8 checkpoints) | `basins_oracle.rs` |
| `dump_pockets.mjs [out]` | `crates/tp-physics/tests/data/pockets.json` (`Pockets` over a synthetic world: a sea cave opened by an edit, air trapped, blocked columns, the full body and a join, a lake draining into a cave; 21 checkpoints) | `pockets_oracle.rs` |
| `dump_water_world.mjs [out]` | `crates/tp-world/tests/data/water-world.json` (`test-lakes`' water stepped alone a minute: the water's ground and infiltration around its lakes, the basins, `waterLevelAt` at 20 points) | `water_world_oracle.rs` |
| `dump_sea_caves.mjs [out]` | `crates/tp-world/tests/data/sea-caves.json` (`test-sea`'s columns around [2, 0, 0], 241 water steps: the columns, the pockets, `waterLevelAt` in the flooded cave) | `water_caves.rs` |
| `dump_loose_deposit.mjs [out]` | `crates/tp-world/tests/data/loose-deposit.json` (`deposit` on a stub ground of voxels: 150 grains, each cell laid and each grain falling on) | `loose_deposit_oracle.rs` |
| `dump_loose_throw.mjs [out]` | `crates/tp-physics/tests/data/loose-throw.json` (`throwGrain` on a stub: 300 grains of a blast's loose matter, their position and velocity) | `loose_throw_oracle.rs` |
| `dump_trig.mjs <out.bin>` | V8's `Math.sin` and `Math.cos` of 207 201 angles, against which `tp_math::js_sin` and `js_cos` were checked (0 differ) | — |
| `dump_prints.mjs [out]` | `crates/tp-physics/tests/data/prints.json.gz` (`test-vehicles`: each matter's imprint and `sinkage`, `compaction`, `wheelContact`; a walker's `Gait` steps; 74 press calls as self-contained tasks (the bricks their stamps read, copied: `gatherPrints`) and their replies (`pressTask`: results, boxes, every cell before and after): footfalls, a car's and a tank's ruts; `GroundProbe` heights over them; `pilotControls` of a car, a tank and a plane on autopilots and 600 random cases; `resample`; `trackDrive`, `trackSpeeds`, `aero`, the grips) | `prints_oracle.rs`, `vehicles_oracle.rs` |
| `dump_wheels.mjs [out]` | `crates/tp-physics/tests/data/wheels.json.gz` (`RapierVehicles.before` teacher-forced on a mock body: 190 captures of a car, a tank, a car and a plane on autopilots, each with the bricks its probe read, the forces and impulses in their order, the wheels' state after) | `wheels_oracle.rs` |
