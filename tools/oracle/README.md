# Oracle dumps

Node scripts run against the TypeScript engine (`C:\Development\Projects\test-voxel-engine`, its sources compiled next to themselves)
that write the golden data the port's tests compare against. Run from the oracle's folder: `node <script> [args]`.

| Script | Writes | Read by |
| --- | --- | --- |
| `dump_extents.mjs` | `crates/tp-scene/tests/data/column-extents.json` (`ChunkJob.extent`, `under` of 125 columns) | `column_extent_oracle.rs` |
| `dump_models.mjs test-modeles scenes <dir>` | `<dir>/test-modeles-<model>.vox.json.gz` and `test-modeles-resolved.json` (copied as `crates/tp-scene/tests/data/models/humain.vox.json.gz`, `statue.vox.json.gz`, `test-modeles-resolved.json`) | `models_baked.rs` |
| `dump_poses.mjs <out>` | `crates/tp-scene/tests/data/models/humain-poses.json` (`samplePose`) | `models_baked.rs` |
| `dump_walk.mjs <out>` | `crates/tp-world/tests/data/test-modeles-walk.json` (actors stepped without physics) | `model_actors.rs` |
| `dump_walk_physics.mjs` | the actors' roots with physics, printed (compared by eye: the walker stops at the statue) | — |
