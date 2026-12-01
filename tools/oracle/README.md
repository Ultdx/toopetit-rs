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
| `dump_fbx.mjs` | `crates/tp-scene/tests/data/models/jpeg.json` (the oracle's JPEG fixtures decoded: sizes, FNV-1a of their RGBA), `models/fbx/*.fbx` and their `*.vox.json.gz` (FBX files of the oracle's test generator and their model data), and, with Mixamo's files on this computer, `tests/data/local/erika.vox.json.gz` and `erika-spec.json` (git-ignored) | `models_fbx.rs` |
| `dump_shallow_dig.mjs [out]` | `crates/tp-physics/tests/data/shallow-dig.json` (`ShallowWater` over a channel, a pit dug beside it, `forget` and the edit's wake: depths, awake tiles, substeps at 6 checkpoints) | `shallow_dig_oracle.rs` |
| `dump_loose_deposit.mjs [out]` | `crates/tp-world/tests/data/loose-deposit.json` (`deposit` on a stub ground of voxels: 150 grains, each cell laid and each grain falling on) | `loose_deposit_oracle.rs` |
| `dump_loose_throw.mjs [out]` | `crates/tp-physics/tests/data/loose-throw.json` (`throwGrain` on a stub: 300 grains of a blast's loose matter, their position and velocity) | `loose_throw_oracle.rs` |
| `dump_trig.mjs <out.bin>` | V8's `Math.sin` and `Math.cos` of 207 201 angles, against which `tp_math::js_sin` and `js_cos` were checked (0 differ) | — |
| `dump_regional.mjs` | `crates/tp-scene/tests/data/regional/regional-golden.json` (a regional object's render-tree nodes by `sampleNode` and level-0 bricks by `regionalBrick`, from the root down through mixed nodes, for `test-castle`'s three keeps and six objects of `big-city`; two of them as a `RegionalVolume` put through ensure, set, replaceBrick, evict, get, peek, mayHold, editedBricks; each scene in its own process: the palette is a registry of the process) | `regional_oracle.rs` |
