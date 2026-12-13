# toopetit-rs

**A native, cross-platform voxel engine for centimetre-scale worlds that can be taken apart, in Rust.**

![big-city in tp-app](docs/reports/2026-12-01-regional-big-city-tp-app.webp)

`toopetit-rs` draws worlds made of 1 cm voxels, from the grains of sand at your feet to hills kilometres away, and lets every part of
them be dug, blown up, broken, burnt or built on. It is the native rewrite of **toopetit**, a TypeScript + WebGPU engine by the same
author: same scene format, same algorithms, checked against it number for number, without the browser's ceilings (one address space,
in-process Rapier, threads, `wgpu` on Vulkan, DX12 and Metal).

> **Status: 0.1, in active development.** Scenes, APIs and file formats still change. It is tuned and measured on one reference machine
> (Ryzen 7 5700X, RTX 2070, Windows). The development log is [`CAPTAINS_LOG.md`](CAPTAINS_LOG.md).

## What it does

- **One volumetric format.** Terrain and objects are trees of 16³ bricks of 1 cm voxels. The renderer casts one ray per pixel into them
  and stops where a cell becomes smaller than its pixel: the level of detail is continuous, and caves, overhangs and buildings cost
  what flat ground costs.
- **Work only where the world changes.** Terrain is described by procedural generators plus the bricks that were edited; columns are
  streamed and generated on the GPU or on worker threads, and an edit costs in proportion to what it changes.
- **Cliffs out of a height map.** A relief displaced in volume: fissures, ledges, overhangs and rock needles, the same on the GPU, the CPU and
  every client ([`docs/architecture/terrain.md`](docs/architecture/terrain.md)).
- **Destruction.** Digging, building, shooting and explosions; materials that fracture into pieces; buildings that collapse when their
  supports go; sand, gravel and snow that slide to their angle of repose; vehicles that dent in a crash; ruts and footprints.
- **Physics.** [Rapier](https://rapier.rs) for the bodies, with a floating origin so that 14 km away keeps 1 cm precision; static matter
  read straight from its voxels; wheeled and tracked vehicles, planes and boats; ragdolls and animated characters from FBX models.
- **Characters.** Voxel bodies whose skin bends over their joints with the mesh's own weights, skirts and capes simulated on the GPU, both
  drawn into the same image as the voxels ([`docs/architecture/characters.md`](docs/architecture/characters.md)).
- **Fluids and weather.** Shallow water for lakes, rivers and the sea, particle water, lava, fire that spreads; clouds, rain, snow,
  lightning and wind.
- **Rendering.** Sun shadow maps, sky and torch light grids (a closed cave stays dark), TAA / SMAA / FXAA, bloom, tone mapping,
  height fog, reflections, and optional image styles.
- **Games.** A game SDK (`tp_sdk::game`: controls, characters, vehicles, camera rig, tools, weather) over a host that runs the world at
  60 Hz; the editor uses the same controllers.
- **Multiplayer.** One authoritative world, its players' worlds mirrors of it: what can be made again (terrain, craters, scattered
  objects) never travels, edits and moving bodies do, deflated and by priority; the others drawn 50 ms behind, the player's own
  character and vehicle foreseen. Vehicles, soft bodies, water, fire, weather, furniture put down, the same for all; worlds kept
  from one day to the next. A dedicated server, or a player hosting its own world; QUIC, or Steam's P2P
  ([`docs/architecture/networking.md`](docs/architecture/networking.md)).

<p align="center">
  <img src="docs/reports/2026-12-08-forest-craters.webp" width="49%" alt="Blast craters across test-forest's meadow, the wood behind">
  <img src="docs/reports/2026-12-08-galleon-bay.webp" width="49%" alt="The exploration demo's Spanish galleon at anchor in its bay">
</p>

*Left: seven blasts across `test-forest`'s meadow, down to the rock, the wood behind. Right: the exploration demo's Spanish galleon at
anchor in its bay.*

## Getting started

You need stable Rust (the workspace uses edition 2024) and a GPU with Vulkan, DX12 or Metal.

```bash
cargo build --release
cargo test --workspace
```

### Scenes

Scenes are `voxel-scene/1` JSON files (terrain, objects, materials, looks, weather), the same as the TypeScript engine's:

- [`scenes/`](scenes): the engine's scenes (`index.json` lists them), their prefabs, test models and the `test-landscape` world;
- [`games/exploration-demo/scenes/`](games/exploration-demo/scenes): the exploration demo's (`demo`, `demo-load`, `world`).

The programs find them on their own; `--scenes-dir=<folder>` points them elsewhere.

Some scenes (`test-mixamo`, the demo's player) use characters and animations from Mixamo, which cannot be redistributed: put your own
download in the scene folder's `models/local/` (ignored by git), under the names the scene gives. Without it, the scenes still load,
without those characters, and the exploration demo's player is the engine's generated humanoid.

### Programs

```bash
# The editor and sandbox: fly around, dig, blow up, pour water, drive (F3 opens the panels)
cargo run --release -p tp-app -- --scene=test-forest

# The starter game, written on the game SDK alone
cargo run --release -p exploration-demo -- --scene=demo

# Multiplayer: a dedicated server, players joining it or hosting their own world (QUIC on UDP 7777)
cargo run --release -p tp-server -- --scene=demo
cargo run --release -p exploration-demo -- --join=127.0.0.1:7777 --name=alice
cargo run --release -p exploration-demo -- --host --name=bob
# A world kept in saves/home.tpw, loaded again the next time (alone, hosting, or on a server)
cargo run --release -p tp-server -- --scene=demo --world=home
cargo run --release -p exploration-demo -- --world=home --host

# Benchmarks and checks (shaders, column, ragdoll, gpu, collapse, crash, water, load, stream, play...)
cargo run --release -p tp-bench -- shaders
cargo run --release -p tp-bench -- ragdoll --count=16,32

# Bake a model off line (voxel-model/1)
cargo run --release -p tp-bake -- model.fbx --id=name
```

`tp-app`'s controls: hold the right mouse button to look around, `WASD` / arrows with `Space` and `C` to fly (`Shift` faster), the left
mouse button to apply the active tool (`1`..`9`, `0` for the torch), `E` to get in or out of a vehicle, `P` to pause, `Z` / `Y` to undo
and redo, `F5` to reload the scene from disk, `F3` for the panels.

The exploration demo's: `WASD`, `Space`, `Shift`; `1`..`9` or the wheel for the tool in hand, `I` for the inventory (tools, blocks,
furniture and vehicles to put down), `M` for the weather and the hour, `E` to get in or out of a vehicle, `G` to hold a body, `V` for the
view, `R` back to the start, `Z` / `Y` to undo and redo.

## Workspace

| Crate | What it holds |
| --- | --- |
| `tp-math` | Math, deterministic random numbers, hashes and noise, with JavaScript's `Math` reproduced to the bit where the oracle needs it |
| `tp-voxel` | Bricks, brick slabs and trees, occupancy masks, octahedral normals |
| `tp-scene` | The scene format, its loader and validator, procedural generators, scatter, models (FBX, glTF) |
| `tp-sdk` | The geometry SDK and the game SDK (`tp_sdk::game`) |
| `tp-physics` | Rapier with a floating origin, voxel contacts, granular matter, fractures, structures, crashes, vehicles, water |
| `tp-world` | The simulated world: streamed terrain, objects, actors, water, fire, weather, game rules |
| `tp-render` | The `wgpu` renderer and its WGSL shaders (`shaders/`, hot-reloaded) |
| `tp-game` | The game host: a window and the world stepped at 60 Hz around a game, alone, hosting or joining |
| `tp-net` | Multiplayer: the protocol, the server over a world, the clients' mirror worlds, QUIC and Steam transports; worlds saved (SQLite) |
| `tp-app` | The editor and sandbox (`winit`, `wgpu`, `egui`) |
| `games/exploration-demo` | The starter game |
| `tools/tp-bench`, `tools/tp-bake` | Benchmarks and validation; the off-line model baker |
| `tools/tp-server` | The dedicated multiplayer server |
| `tools/oracle` | Node scripts that dump the TypeScript engine's results as golden data |

The core crates (`tp-math`, `tp-voxel`, `tp-scene`, `tp-sdk`, `tp-physics`, `tp-world`) never depend on `wgpu`, `winit` or `egui`, and
build for `wasm32-unknown-unknown`.

## Tests and the oracle

`cargo test --workspace` compares the port against golden data dumped from the TypeScript engine (`crates/*/tests/data/`, written by
`tools/oracle/`), on the scenes of this repository. The few tests that need Mixamo's files (`models/local/`) or another of the
TypeScript engine's demo games are skipped when those files are not there.

## Documentation

- [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md): the roadmap, the architecture and the performance targets.
- [`AGENTS.md`](AGENTS.md): the rules every change follows (crate dependencies, invariants, how performance is measured).
- [`CAPTAINS_LOG.md`](CAPTAINS_LOG.md): the development log, with every measurement.
- [`docs/plans/`](docs/plans) and [`docs/reports/`](docs/reports): plans and before/after pictures.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option. Code and data that
came from elsewhere are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md).

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as defined in the
Apache-2.0 license, shall be dual-licensed as above, without any additional terms or conditions.
