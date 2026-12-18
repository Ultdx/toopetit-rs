# AGENTS.md — `toopetit-rs`

Guide for contributors and coding agents working on the native Rust rewrite of **toopetit**.

> **Keep this file under 15 KB.** Detailed subsystem specs live in `docs/architecture/`. Session logs live in `CAPTAINS_LOG.md` (archived every ~15 sessions into `docs/log-archive/`).

## Before Starting & Before Finishing
- **Start:** Read `IMPLEMENTATION_PLAN.md` (roadmap & contracts) and the latest entries of `CAPTAINS_LOG.md`.
- **End:** Run `cargo test --workspace` and relevant `tp-bench` checks, record measured A-B-A-B results (and any discarded paths) in `CAPTAINS_LOG.md`.

## Reference Oracle
- `C:\Development\Projects\test-voxel-engine` is the frozen/reference TypeScript+WebGPU oracle for `voxel-scene/1` scenes, voxel hashes, physics traces, and visual comparisons. Do not modify it from `toopetit-rs` tasks.

## Architecture & Dependency Rules
- **Language:** Everything in this repository — code, comments, identifiers, CLI flags, UI, docs, and `CAPTAINS_LOG.md` — is written in **English** only. That includes every parameter and every name a scene may ask for (style and weather presets, palettes, options), with no French alias: where the oracle still names one in French, rename it in the oracle too (its style, palette, weather and precipitation presets were, on 30/11, then its scenes' content ids: objects, actors, palette entries, prefabs, rules, zones, views, models).
- **Strict crate DAG:** Games (`games/*`) depend on engine crates; core crates (`tp-math`, `tp-voxel`, `tp-scene`, `tp-physics`, `tp-world`, `tp-sdk`) **never** depend on `wgpu`, `winit`, or `egui`.
- **Multiplayer:** `tp-net` (`docs/architecture/networking.md`): one authoritative world, its clients' worlds mirrors of it
  (`VoxelWorld::make_mirror`: they never write matter, their game's commands go to the server). What can be made again (columns,
  craters, scattered and scene objects) is never sent; what the world adds must reach the network's feeds (`take_net_edits`,
  `take_net_events`, object revisions), never only the renderer's drains. New state of `VoxelWorld` takes its line in that file's table:
  how a mirror has it, one who comes after, a save (`tp_net::save`, `tp_world::saved`).
- **Game SDK:** a game's code is `tp_sdk::game` (controls, characters, vehicles, camera rig, tools, events, weather: plain values in, `Command`s out) over the host `tp_game::run` (window, 60 Hz steps, `WorldSync`). `tp-app`'s editor uses the same controllers and the same `WorldSync`: never a second copy.
- **Shaders beside a program:** `ShaderLibrary::default_dir` reads `./shaders` before the engine's own. A game's copy of them comes from the
  engine its program was built with, copied again with each new engine (one left from an older engine lost the card at the first frames, nothing
  told before). `tp_game::run` warns at the start when they differ (`shader_stamp`, `TP_SHADERS_STAMP`): a shader edited rebuilds `tp-game`.
- **Terrain in volume** (`docs/architecture/terrain.md`): `displacement` cuts fissures, ledges and overhangs out of a map of heights. A column may
  then be stood on at several heights: ask `top_at`, `ledges_at` or the world's queries, never `height_at` alone. `top_at` costs 120 µs on a
  cliff: what is asked at each step or of each body takes `top_most_at`, a bound (0.2 µs).
- **A map the game gives by tiles** (`GivenRelief`, `terrain.md`) is read as coarsely as it is seen (`MapTiles::level_for`): what looks far or every
  metre asks `height_at_scale` or `given_bounds`, never `height_at_world`, whose finest tiles are 8 m a side. Its tiles are let go: read within `MapTiles::tile`'s closure, never kept.
- **Characters** (`docs/architecture/characters.md`): the world has their rigid parts alone. A skin that bends and the cloth are the renderer's
  (`tp_render::skins`, `cloth`): never in a query, a blow, the network or a save, never read back from the GPU.
- **Matters** (`docs/architecture/palette.md`): a cell is a byte, always an entry of the world's palette. A model may have a palette of its own,
  which the picture alone reads (`SparseVolume::paint`); so may a region of the terrain (`terrain.palettes`, its bytes shared by matter): a volume made of another's cells takes its paint (`paint_from`), and a shader
  reads a look an object may have by `lookAt` and `lookPart`, never `P.looks` itself.
- **What a scene may ask for**, each optional and free where it is not asked: its light and its sea (`lighting.md`), several rocks and cracked ground (`terrain.md`), plants one
  goes through, sized, tinted, leaning (`plants.md`), worn edges, grain, leaves against the sun, a wet shore (`matters.md`).
- **Per-pixel work in compute, by tiles** (`lighting.md`): the lighting is a compute pass; what loops or traces per pixel goes in a pass of its own before it (`TilePass`):
  in the lighting's program, the largest, it cost 3 to 10 times more.
- **A program holds what its scene uses** (`tp_render::prune`): a driver goes through every line, those behind a condition that never holds too,
  once for each place a function is called from (21 s for one terrain, 3 without what it left off). What a scene leaves off is told in the text;
  each such condition stands alone in its `if`, for its branch to go whole. Every pipeline is made by `programs::Programs`, kept on the disk.
- **No heavyweight ECS** in the engine core: use spatial structs, `slotmap` / generational integer handles, contiguous brick slabs, and `rayon`.
- **Single volumetric format:** `16³` voxel bricks (`VOXEL = 0.01 m`, `BRICK = 16`, `CHUNK = 64`), uniform bricks with zero cell storage, `2³` octahedral normals (`1024 B/brick`), `4³` occupancy masks (`u64`), continuous per-pixel LOD brick tree.
- **Zero-mirror threading:** Simulation owns copy-on-write brick slabs (`Arc` + atomic revision); renderer reads versioned slabs directly into GPU staging rings.
- **No string lookups in hot loops:** Resolve string IDs once at scene load or external boundaries.
- **Precision:** World positions & camera eye in `f64` (`glam::DVec3`); floating-origin `f32` (64 m steps) in `rapier3d`; camera-relative `f32` in shaders; the card's relief at a place given whole and in part (`farTimes`: `terrain.md`, *Far from the origin*).
- **Cross-platform:** Windows (Vulkan/DX12), macOS (Metal), Linux (Vulkan). Gate optional GPU features (`SUBGROUP`, `TEXTURE_BINDING_ARRAY`, `TIMESTAMP_QUERY`) behind runtime capability checks.
- **Web-readiness (`wasm32` + WebGPU):**
  - Keep core crates (`tp-math`, `tp-voxel`, `tp-scene`, `tp-physics`, `tp-world`, game `StepRules`) 100% OS-agnostic (no `std::fs`, `rusqlite`, `notify`, `quinn`).
  - Use `web_time::Instant` (never `std::time::Instant`) in shared core/render timing code.
  - Isolate disk/network I/O behind `AssetSource`, `ChunkStore`, and `NetTransport` traits.
  - Keep `tp-render`'s default bind-group layouts within Browser WebGPU limits (`≤ 8` storage buffers, `≤ 16` sampled textures per stage, `< 64 KB` uniform `Params`), and never block the main/UI thread on simulation locks.

## Commands
```bash
cargo check --workspace
cargo check --target wasm32-unknown-unknown -p tp-math -p tp-voxel -p tp-scene -p tp-physics -p tp-world
cargo test --workspace
cargo run --release -p tp-bench -- shaders
cargo run --release -p tp-bench -- column
cargo run --release -p tp-bench -- ragdoll --count=16,32
cargo run --release -p tp-bench -- actors --scene=test-cloth --actor=crouched --from="180:10:1.4:0.8" [--cost=8 --switch=cloth]  # a character close up, its cost
cargo run --release -p tp-bake -- model.fbx --id=name [--clips=…] [--mask=…]   # a model baked off line (voxel-model/1)
cargo run --release -p exploration-demo -- [--scene=demo] [--scenes-dir=…]        # the starter game, on the game SDK alone
cargo run --release -p exploration-demo -- --scene=test-obstacles                # what a character goes over or not, its limits changed as one walks
cargo run --release -p tp-server -- --scene=demo [--bind=0.0.0.0:7777] [--world=name]  # the dedicated server (QUIC), its world kept in saves/
cargo run --release -p exploration-demo -- --join=host:7777 | --host[=addr]         # play a server's world, or host your own
cargo run --release -p tp-bench -- net --bots=4 --walk [--blasts=2] [--quic]        # multiplayer: bytes per client, server costs
```

## Critical Invariants (Do Not Break)
1. `Params` stays a **`< 64 KB` uniform buffer** (never a storage buffer: +12% GPU regression).
2. Closed caves stay **dark from frame 1** (`worldSky` voxel-attached light; unknown = dark).
3. `view` compute uses **`8×8` row-major tiles** with per-tile nearest object bound.
4. Static matter stays **outside Rapier's broadphase** (`StaticMatter` + `VoxelContacts`).
5. Intact terrain slopes use **relief gradient normals** (with `RELIEF_BEND` guard) so ragdolls sleep reliably.
6. Actor self-collision disabled within 3 cm (`gluedParts`), `ACTOR_SIDE = 4` points per box side, `guard_half_turns` for spherical joints near 180°.
7. Island searches treat unloaded column borders as **unknown/held** (never air) and traverse loaded neighbors.
8. Granular matter relaxes by the oracle's rule: an **8-voxel repose base**, each drop **counted from the grain's own level** (sand
   rests at 5/8 = 32.0°, gravel and snow at 6/8 = 36.9°); cohesive matter (soil, grass, stone) **crumbles** by overhang, span, needles
   and collapse. It respects static objects and deposits onto dynamic bodies (`onBody`). Its work a tick is counted, never timed.
9. Shallow water tile sleep checks **both depth change AND non-zero flux**.
10. All gameplay rules live in `StepRules` so local play and `tp-server` execute identically.
11. Every performance change is measured A-B-A-B on an idle CPU/GPU; revert if no measurable gain.
12. **Every write of a terrain column goes through `TerrainStream::mark_written`** (or a stream method that notes it): the static
    matter's view of the columns is kept by changes (`take_static_changes`), a write that skips it stays out of the view for good.
    `VoxelWorld::static_view_problem` checks it after `refresh_statics`.
13. **Caches behind a lock stay within a thread** (the caves' lattice corners, the rivers' cell index): what the terrain's reliefs
    share across threads (`ReliefParts::for_another_thread`) is immutable only; shared by six column threads, the caves' lock made
    each column 8 times slower than on one. A column thread's job is made once and kept (its first relief costs the rest).
14. **What must be the oracle's to the bit computes as Node 22's V8 does** (the goldens are dumped by Node): `Math.sin`/`Math.cos`
    by `tp_math::js_sin`/`js_cos` (fdlibm 5.3: `f64::sin` and the `libm` crate differ in the last bit for 1 to 2 % of angles),
    `Math.hypot` by `js_hypot` (a scaled sum), `Math.round` by `js_round` (halves up), a JS `Map` or object by its insertion order,
    a `Float32Array` by an `f32` rounding.
15. **The displacement's two sides stay one**: `tp_scene::displacement` and `terrain_gen.wgsl`'s `dsp…` compute in integers (1/16 voxel), and the
    rock moves by what depends on its place along the wall, never into it (else rock hangs in the air). One copy of the rules in the
    shader (`dspDepth`, called by `dspTell` alone): inlined in three places, its pipeline took minutes to compile. What a constant or a `//#if` turns off leaves no
   variable behind (`var x = false; if (!x)`): one cost a fifth of each node.

**A game warns when the shaders beside it are another engine's** (`tp_game::shader_stamp`). A game's run folder kept a copy of `shaders/` from
the morning; `ShaderLibrary::default_dir` reads `./shaders` first, so each program built since read shaders that did not read what it wrote, and
the card was lost in the first frames ("Parent device is lost", nothing told before). Found by building the game against the day's engine commits
one after the other, then confirmed with one program: without that folder it ran, with it the card was lost. `tp-game`'s `build.rs` stamps the
engine's shaders (names and text, the lines' ends aside), `tp_game::run` compares those it reads with them at the start and tells it on stderr.
A shader edited now rebuilds `tp-game` (not `tp-render`). Test: `shaders_not_those_it_was_built_with_are_told`.
