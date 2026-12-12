# `toopetit-rs` — Full Native Rust Implementation Plan

> **Target platforms:** Windows (Vulkan / DX12), macOS (Metal, Apple Silicon & Intel), Linux (Vulkan, Wayland/X11)
> **Scope:** Full native Rust voxel engine (`toopetit-rs`) + native Rust rewrite of `demo-game-toopetitcraft` + standalone native multiplayer server (`tp-server`)
> **Golden reference oracle:** `C:\Development\Projects\test-voxel-engine` (~85k LOC TypeScript + ~4.3k LOC WGSL, 715 tests, 43 benchmarks, 108+ sessions of proven algorithms)

---

## 1. Vision, Sequencing Strategy & Performance Contracts

`toopetit-rs` is a **native, cross-platform, centimetre-scale destructible voxel engine** built in Rust around `toopetit`'s proven volumetric architecture (16³ brick trees, continuous per-pixel LOD raymarching, procedural-plus-delta storage, voxel-read static collisions, granular sand, structural collapse, vehicles, ragdolls, shallow water, weather, spatial audio, and authoritative multiplayer) — **without browser, V8, Web Worker, or WebGPU sandbox ceilings**.

### Synchronization Strategy With the Web Version (Phases 41 & 42)
The TypeScript web engine is finishing **Phase 41** (14×14 km landscape) and will next implement **Phase 42** (PBR textured grounds, splat-map height-blending, multi-species grass, conifers, hybrid GPU foliage, contextual scatter, SSCS). To avoid porting moving schemas twice or wasting time on V8 optimizations that will be discarded:

1. **Use the TS web repo as the visual/algorithmic R&D lab for Phases 41 & 42** (`test-landscape`, `test-forest`, `shimmer-zero`, `reconstruct-shots`), and **skip the big post-Phase-42 JS/V8 CPU optimization pass** (Phase 29.12/29.13) on the TS engine.
2. **Start `toopetit-rs` in parallel RIGHT NOW on the stable foundations** (zero rework across Phases 41–42):
   - **Phase 0:** Rust toolchain, Cargo workspace, lean docs & cross-platform CI, `naga` WGSL check, and native vs TS benchmarks (`column-bench`, `active-ragdoll-bench`).
   - **Phase 1.1–1.2:** `tp-math` + `tp-voxel` (16³ brick slabs, uniform bricks, `BrickTree`, RLE, octahedral normals, 4³ masks) — invariant under Phases 41–42.
3. **Once Phase 42 locks down its final scene/material/tree schemas & WGSL passes**, freeze the TS repo as the golden reference oracle and execute **Phases 1.3 → 7** directly against the final Phase 41+42 design (skipping browser-only workarounds like 32-bit `litBits` or 16-texture packing contortions).

### Reference Hardware & Performance Contracts

Measured on the reference machine (**Ryzen 7 5700X, RTX 2070, 1080p**) in alternating runs against the TS oracle:

| Contract | TS Oracle (19–22/11) | Native Rust Target | Stretch Goal |
| --- | --- | --- | --- |
| **`demo-load` half-load** (16 NPC, 4 vehicles, 2 planes, 2 diggers, 1 builder) | Rhythm 0.87–0.90, p99 24–26 ms | **Rhythm ≥ 0.99, p99 ≤ 6 ms** | p99 ≤ 4 ms |
| **`demo-load` full-load** (32 NPC, 8 vehicles, 4 planes, diggers, builders) | Rhythm 0.50–0.53, p99 35–40 ms | **Rhythm ≥ 0.99, p99 ≤ 12 ms** | p99 ≤ 8 ms |
| **Active ragdolls** (`active-ragdoll-bench`, Stickforge-style) | 16 @ 15–25 ms; 32 @ 36–54 ms (0.26–0.39) | **32 @ 60 Hz, p99 ≤ 10 ms** | 64 @ 60 Hz |
| **Building collapse** (`test-city` / `ville-sape`) | p99 25–30 ms; `ville-sape` max 205 ms | **p99 ≤ 12 ms, max ≤ 25 ms** | p99 ≤ 8 ms |
| **Column generation** (`column-bench`) | 7.7–11.7 ms/col (JS worker) | **≤ 2.5 ms/col** | ≤ 1.5 ms/col |
| **GPU frame time** (1080p, 75% reconstruct, RTX 2070) | 12.3–14.5 ms dense foliage; 17.9 ms `cite` | **≤ 12 ms dense foliage, ≤ 14 ms `cite`** | Native 100% @ ≤ 14 ms |
| **Memory & GC pauses** (`demo-load` client) | 2.0–3.1 GB V8 heap; 14–30 ms GC pauses (was 315 ms) | **≤ 900 MB RSS, 0 ms GC pauses** | ≤ 600 MB RSS |
| **Startup / Load time** (`demo-load` / `mountains`) | 9.1–9.6 s cold; 4.2–4.7 s warm | **< 2.5 s cold; < 1.0 s warm** | < 1.5 s cold |

---

## 2. What Going Full Native Rust Deletes vs. Unlocks

### Deleted Complexity (~30–40% of accidental browser/V8 code)
1. **Duplicate client world mirror & worker serialization:** No `SimulationClient` mirror world, no `postMessage`, no RLE brick re-encoding just to cross from simulation to renderer, no `MessageChannel` pools, no COOP/COEP headers.
2. **`vendor/rapier.js` (2.4 MB base64 single-threaded non-SIMD WASM 0.17.3):** Eliminated along with every JS↔WASM marshaling call (`voxel-contacts`, `joint-drive`, `filterContactPair` callbacks, raw joint pointer shims).
3. **V8 GC & WebGPU-cap workarounds:** No `HeldMap`, no manual JS `ArrayBuffer` sweep avoidance, no `delete`-avoidance layouts, no ~100 accumulated `legacy` switches, no 32-bit signed `litBits` exhaustion, no 16-texture / 8-storage-buffer packing contortions.
4. **Custom browser plumbing:** No IndexedDB async queues, no hand-rolled PNG/JPEG/WebSocket decoders.

### Unlocked Native Capabilities
1. **Single shared address space:** Simulation owns canonical copy-on-write brick slabs (`Arc` pages with atomic revisions); the renderer stages only dirty bricks directly into GPU ring buffers.
2. **In-process `rapier3d` (`simd-stable` + `parallel`) + Floating-Origin Physics:** Direct zero-copy access to `RigidBodySet`, `ColliderSet`, `ImpulseJointSet`, and `PhysicsHooks`, plus automatic integer-block (64 m) origin shifting so physics at 14 km has identical 1 cm precision to `(0, 0, 0)`.
3. **True intra-tick parallelism (`rayon`):** Phase 29.13 (parallel `VoxelContacts`, vehicle wheel probes, character rays, buoyancy, island searches, column generation) built in from day 1.
4. **Lifted GPU ceilings (`wgpu` on Vulkan / DX12 / Metal):** Raised texture & storage buffer limits (cleanly implementing Phase 42 PBR/splat/foliage), GPU **subgroups** for raymarching divergence, persistent staging belts, and native `PassTimer` timestamps.
5. **Runtime Hot-Reload (`notify`):** Sub-100 ms live reload of `.wgsl` shaders and `.json` scenes/looks inside the running window — keeping browser-like iteration speed without recompiling Rust.
6. **Single-source CPU↔GPU parameter layouts (`bytemuck`):** Shared `#[repr(C)]` structs with compile-time offset assertions eliminate manual JS↔WGSL offset drift; verified at 0 km, 7 km, and 14 km by `tp-bench gen-parity`.
7. **Native audio, input, and NVMe storage:** Built-in spatial 3D audio (`kira`, delivering native spatial audio), raw mouse capture (`winit`), and WAL SQLite (`rusqlite`).

---

## 3. Technology Stack, Scope Guardrails & Cross-Platform Policy

### Scope Guardrails (Stay Fast, Avoid Over-Engineering)
- **Keep `rapier3d`** — do not write a custom rigid-body/joint solver. With static matter outside Rapier and zero WASM boundary tax, in-process `rapier3d` is fast and battle-tested.
- **No heavyweight ECS framework (Bevy/specs/hecs)** in the engine core — `toopetit` is spatial/volumetric (brick slabs, columns, rigid groups, actors, water tiles); plain Rust structs + `slotmap` handles + `Vec` + `rayon` are simpler, faster, and cleaner to borrow-check.
- **Keep `voxel-scene/1` JSON compatibility** so all existing scenes (`lab`, `dunes`, `mountains`, `test-landscape`, `test-forest`, `test-city`, `world`, `demo`, `demo-load`) load natively for testing and parity.
- **Language:** All code, identifiers, UI strings, documentation, CLI tools, and logs in `toopetit-rs` are **English only** (no French).
- **Keep docs lean from Day 1:** `AGENTS.md` < 15 KB (hard rules & invariants only), subsystem specs split in `docs/architecture/*.md`, and `CAPTAINS_LOG.md` rolled into `docs/log-archive/` every ~15 sessions so neither humans nor coding agents hit context bloat.

### Core Crate Choices

| Domain | Crate(s) | Notes & Cross-Platform Policy |
| --- | --- | --- |
| **Graphics & Compute** | `wgpu` (29+) + `naga` (29+) + `bytemuck` | Vulkan (Windows/Linux), DX12 fallback (Windows), Metal (macOS), WebGPU (future `wasm32`). Consumes `.wgsl` directly. |
| **Shader modules & Hot-Reload** | `.wgsl` files + lightweight `#include`/`#ifdef` preprocessor + `notify` | Replaces TS regex `swapText`/`replace`; live pipeline rebuild on file save (keeps old pipeline on syntax error). Native-only adapter behind `AssetSource`. |
| **Windowing & Input** | `winit` (+ `gilrs` optional) | Raw mouse delta / cursor grab for FPS, fullscreen, HiDPI across Windows, macOS, Linux (Wayland + X11), and `<canvas>` on Web. |
| **UI / HUD / Panels** | `egui` + `egui-wgpu` + `egui-winit` | Renders HUD, hotbar, pause menu, scene selector, Weather Panel, Image Settings, and F3 telemetry as the final `wgpu` pass. |
| **Rigid-Body Physics** | `rapier3d` (0.36+, `parallel`, `simd8` on native) | Native `glamx` math types with floating-origin shifting (integer 64 m steps) for 14×14 km precision. |
| **Math & Time** | `glam` (0.34+, `bytemuck`, `serde`), `web-time` | **`DVec3` (`f64`)** for world positions, camera eye, terrain/streaming bounds; **`Vec3`/`Quat`/`Mat4` (`f32`)** for camera-relative GPU & local-origin physics; `web-time` for cross-platform `Instant`. |
| **Parallelism** | `rayon`, `crossbeam-channel`, `parking_lot` | `rayon` for intra-tick parallelism & chunk gen; bounded lock-free channels between Sim, Water, Gen, and Render threads. |
| **Data & Handles** | `slotmap`, `rustc-hash` (`FxHashMap`), `smallvec`, `bitflags` | Integer/generational handles (`ObjectId`, `ColumnKey(i32, i32)`, `BrickKey`) everywhere — zero string-keyed maps in hot loops. |
| **Scenes & Assets** | `serde`, `serde_json`, `gltf`, `image`, `ufbx` (or custom FBX) | 100% compatible with `voxel-scene/1`, prefabs, libraries, and Phase 42 procedural + image PBR textures. |
| **Persistence & Cache** | `rusqlite` (bundled SQLite) + `lz4_flex` / RLE | WAL-mode chunk persistence, variant/region table disk caches, and world saves on NVMe. |
| **Networking** | `tokio` + `quinn` (QUIC) | Unreliable QUIC datagrams for poses/inputs/avatars + reliable ordered streams for commands, voxel edits, and bulk scenes. |
| **Audio** | `kira` | Spatial 3D sound, cave reverb, dynamic ambient loops (wind, rain, sea, fire), footsteps, impacts, explosions. |
| **Profiling & Logging** | `tracing`, `tracing-subscriber`, optional `tracy-client` | Zero-cost span instrumentation for CPU ticks + `wgpu` timestamp queries for GPU passes. |

### Cross-Platform, Web-Readiness (`wasm32`) & Fast-Build Guardrails
- **GitHub Actions CI from Phase 0:** Run `cargo check --workspace`, `cargo test --workspace`, `tp-bench shaders --naga-only`, and a **`wasm32-unknown-unknown` check on OS-agnostic core crates** on `windows-latest`, `macos-latest`, and `ubuntu-latest` on every push.
- **macOS Metal checkpoint:** Test the live `wgpu` renderer on Apple Silicon Metal right at the end of **Phase 2** before Phases 3–5 build on top.
- **Future Web Export (`wasm32` + WebGPU) Guardrails** *(keeps a later Web build fast and ~95% shared with zero architectural rewrite)*:
  1. **OS-agnostic core crates:** `tp-math`, `tp-voxel`, `tp-scene`, `tp-physics`, `tp-world`, and game `StepRules` never depend on `std::fs`, `rusqlite`, `notify`, `quinn`, or OS threads directly.
  2. **Portable clock:** Use `web_time::Instant` instead of `std::time::Instant` in any timing code shared across core/render crates (`std::time::Instant` panics on `wasm32`; `web-time` is zero-cost on native).
  3. **Trait-isolated I/O:** Keep `AssetSource` (`std::fs` + `notify` vs `fetch`), `ChunkStore` (`rusqlite` vs OPFS/IndexedDB), and `NetTransport` (`quinn` vs WebTransport/WebSocket) behind traits in adapter modules.
  4. **Browser WebGPU baseline bind-group layout:** Keep `tp-render`'s default pipeline within Browser WebGPU baseline limits (**≤ 8 storage buffers, ≤ 16 sampled textures per shader stage, `< 64 KB` uniform `Params`**); gate native-only accelerations (`SUBGROUP`, `TEXTURE_BINDING_ARRAY`, `PUSH_CONSTANTS`, `TIMESTAMP_QUERY`, large buffer limits) behind runtime `Adapter::features()` / `Adapter::limits()` checks.
  5. **Non-blocking main/UI thread:** Never block the render/main thread on simulation locks or `Atomics.wait` — always consume lock-free / non-blocking snapshots so a Web Worker simulation drops in cleanly.
- **Fast dev builds (`.cargo/config.toml` & `Cargo.toml`):** `lld-link` (Windows), `mold`/`lld` (Linux), `ld_prime` (macOS), and `[profile.dev.package."*"] opt-level = 3` so debug builds run at playable FPS with 1–3 s incremental compiles.

---

## 4. Cargo Workspace & Module Mapping

Strict dependency rule: **games depend on engine crates; core simulation (`tp-world`, `tp-physics`) never depends on `wgpu`/`winit`/`egui`; `tp-render` supports headless offscreen devices for automated GPU benchmarks.**

```text
C:\Development\Projects\toopetit-rs\
├── Cargo.toml
├── .cargo/config.toml              # Fast linker & target flags (Win/Mac/Linux)
├── .github/workflows/ci.yml        # Win / macOS / Linux check, test & naga shader CI
├── IMPLEMENTATION_PLAN.md          # This document
├── AGENTS.md                       # Lean (<15 KB) rules, commands & hard invariants
├── CAPTAINS_LOG.md                 # Active sessions & A-B benchmark log
├── docs/
│   ├── architecture/               # Split per-subsystem specs (voxel, terrain, physics, renderer, net)
│   └── log-archive/                # Archived CAPTAINS_LOG sessions
├── shaders/                        # Standalone .wgsl modules (extracted + hot-reloadable)
├── crates/
│   ├── tp-math/                    # glam f64/f32 types, xorshift32, deterministic hashes, SIMD noise
│   ├── tp-voxel/                   # 16³ Brick, UniformBrick, BrickSlab pool, SparseVolume, BrickTree, RLE, Materials, Palette
│   ├── tp-scene/                   # voxel-scene/1 JSON loader, prefabs, geometry/procedural/tiling/zones/curves/inclusions/craters,
│   │                               # TerrainField, Phase 41 scatter coverage, Phase 42 tree archetypes & contextual scatter
│   ├── tp-physics/                 # rapier3d (floating-origin f32 + f64 world), StaticMatter, VoxelContacts, JointDrive, HeldOff,
│   │                               # guardHalfTurns, Granular, Islands, Fracture, Structure, Vehicles, Imprint, Plastic, Dent,
│   │                               # Plough, Tear, Kinematics, SoftBody, ShallowWater, Pockets, Sea/Waves, Fire
│   ├── tp-world/                   # VoxelWorld, Actors/Models/Voxelize, Weather, Commands, Queries, StepRules trait, SimRunner
│   ├── tp-render/                  # wgpu Renderer (incl. Phase 42 surface/splat/grass v2/foliage/SSCS), RenderPlanner, TreeLod,
│   │                               # GpuNodePool, PassTimer, WGSL hot-reload, headless offscreen bench target
│   ├── tp-audio/                   # Spatial 3D audio (kira), cave reverb, ambient weather/water/fire/impact mixer
│   ├── tp-net/                     # Binary codec, QUIC transport (quinn), AOI interest, Replica, Prediction, ServerHost, SQLite store
│   ├── tp-game/                    # The world drawn as it is (WorldSync, shared with tp-app) and the game host (window, 60 Hz steps)
│   ├── tp-app/                     # winit window/input loop, egui integration, FPS camera, F3 telemetry overlay, file hot-reload
│   └── tp-sdk/                     # Procedural object builder API, exact bounds, attachment anchors, design validator/report;
│                                   # the game SDK (`game`: controls, characters, vehicles, camera rig, tools, events, weather)
├── tools/
│   ├── tp-bake/                    # Offline .glb/.fbx -> compact native baked voxel model CLI
│   ├── tp-server/                  # Standalone headless dedicated multiplayer server binary
│   └── tp-bench/                   # Automated CPU, gen-parity & headless GPU benchmark/validation CLI
└── games/
    ├── exploration-demo/           # The starter game on the game SDK alone (Session 41)
    └── toopetitcraft/              # Native Rust rewrite of examples/demo-game-toopetitcraft (binary + shared StepRules lib)
```

### 1-to-1 Mapping from TypeScript Oracle

| `test-voxel-engine/src/` | `toopetit-rs/crates/` | Key Simplifications in Rust |
| --- | --- | --- |
| `engine/math.ts` | `tp-math` | `glam::DVec3` / `glam::Vec3` / `Quat`, exact `xorshift32` & hash parity |
| `engine/voxel/*` | `tp-voxel` | Contiguous `BrickSlab` pool (`[u8; 4096]` + `[u8; 1024]` normals + `u64` 4³ mask); deletes `BrickArena` + `HeldMap` + `SharedBricks` |
| `engine/world/scene*.ts`, `generators/*`, `chunk/terrain.ts`, `chunk/craters.ts` | `tp-scene` | `serde` `voxel-scene/1`, `rayon` parallel gen, shared `#[repr(C)]` terrain params, zero `ChunkPool`/`MessageChannel` |
| `engine/physics/*` + `adapters/rapier/*` | `tp-physics` | Unified `rapier3d` + `VoxelContacts` + floating origin in one memory space; `rayon` parallel contacts/probes/islands; OS water thread |
| `engine/world/voxel-world.ts`, `transactions.ts`, `weather.ts`, `models/*`, `simulation/*` | `tp-world` | Typed Rust `enum Command`, `StepRules` trait (zero JSON cloning in solo & native server), `gltf` + `image` crates |
| `adapters/webgpu/*`, `engine/streaming/tree-lod.ts`, `engine/rendering/*` | `tp-render` | Native `wgpu` + hot-reloadable `.wgsl`, direct slab reading, Phase 42 `surface`/`foliage`/`grass v2`/`SSCS` natively, headless target |
| *(Phase sonore 1)* | `tp-audio` | Built natively with `kira` |
| `engine/networking/*`, `adapters/ws/*`, `adapters/node/*` | `tp-net`, `tools/tp-server` | `tokio` + `quinn` QUIC + `rusqlite`, native `StepRules` execution |
| `runtime/*`, `game/*` | `tp-app` | `winit` + `egui` F3 overlay + `.wgsl`/`.json` hot-reload + lab viewer |
| `engine/sdk/*` | `tp-sdk` | Strongly-typed Rust builder & validator |
| `examples/demo-game-toopetitcraft/*` | `games/toopetitcraft` | Pure Rust game rules + `egui` HUD/panels/inventory + spatial audio |

---

## 5. Core Architecture Blueprint

### 5.1 Memory Layout, Floating Origin & Zero-Mirror Threading

```mermaid
flowchart LR
    subgraph SimThread["Simulation Thread (60 Hz Fixed)"]
        VW["VoxelWorld + StepRules (f64 world)"]
        RP["In-Process rapier3d (f32 floating origin, SIMD + Rayon)"]
        PAR["Rayon Pool: VoxelContacts, Vehicles, Islands, Sand"]
        VW <--> RP
        VW <--> PAR
    end

    subgraph GenPool["Background Gen / IO Pool (Rayon + SQLite)"]
        CG["Terrain Columns & Prefabs"]
        DB["rusqlite WAL (Chunks & Caches)"]
        CG <--> DB
    end

    subgraph WaterThread["Fluid Thread (30–60 Hz)"]
        SW["ShallowWater + Lava + Pockets"]
    end

    SLABS[("Shared Immutable Brick Slabs\n(Arc pages + atomic generation)")]

    subgraph MainThread["Main Thread (winit + wgpu + egui)"]
        IN["Input + File Hot-Reload"]
        RN["tp-render: TreeLod + Planner + wgpu 25-pass GPU"]
        UI["egui HUD / Panels / F3"]
        AU["tp-audio (kira mixer)"]
        IN --> RN --> UI
    end

    GenPool -- "BrickSlab handles" --> SimThread
    SimThread -- "Copy-on-write dirty bricks" --> SLABS
    SimThread -- "Lock-free RenderDelta (poses, dirty BrickIds, water, weather, audio)" --> MainThread
    WaterThread <--> SLABS
    WaterThread -- "Tile updates" --> MainThread
    SLABS -. "Zero-copy read into StagingRing" .-> RN
    IN -- "Commands / PlayerInput" --> SimThread
```

**Core invariants:**
- **Immutable-on-publish brick slabs:** A `16³` brick (`4096` B) lives in a pooled `BrickSlab`. Edits copy-on-write into a fresh slot and bump an atomic `revision: u32`; the renderer stages directly from that slice without locking the tick or RLE-encoding.
- **No string lookups in hot loops:** Generational `u32` handles (`ObjectId`, `ColumnKey(i32, i32)`, `BrickKey = x | (y << 10) | (z << 20)`). String IDs resolve only at scene load or external boundaries.
- **Floating-origin physics & camera-relative rendering:** World coordinates live in `f64` (`DVec3`). Physics shifts Rapier's local origin by exact 64 m multiples whenever active focus drifts >512 m from origin; rendering converts positions to camera-relative `f32` right before uniform/buffer upload.

### 5.2 Complete Native `wgpu` GPU Pipeline Graph (Including Phase 42 Natively)

1. **Per-frame update & async compute:**
   - `select` — GPU LOD brick-tree node selection (`choose`, `workgroup_size(64)`)
   - `terrain-gen` — GPU procedural node generator (shared `#[repr(C)]` terrain params, relief, caves, rivers, scatter instances, packed atlas cells, summary)
   - `pbr-bake` *(Phase 42, startup/on-demand)* — Procedural seamless PBR & frond atlas tile generator (`256²`/`512²` + mipmaps) alongside optional loaded PNG/KTX2 image textures
   - `normals`, `surface-fit`, `contact-ao`, `sky-bake` — Per-2³-block octahedral normals, smooth planes, contact AO, and world-space sky occlusion
2. **Shadows & Lighting Grids:**
   - `sun-map` — 3-cascade sun shadow maps (fine / near / far + optional alpha-tested hybrid foliage frond shadow caster)
   - `torch-cubes`, `light-grids` (`column` + `spread`), `bounce`, `beams`, `particle-light`
3. **Primary Visibility, Surface Resolve & Shading:**
   - `view` — Primary compute raymarch (`8×8` tiles, per-tile nearest object bound) → `viewA` (`rgba32float`), `viewB` (`rgba32sint`), `hitDepth`
   - `view-depth` — Blit `hitDepth` to hardware depth buffer
   - `surface` *(Phase 42, native binding layout)* — Dedicated PBR surface pass: triplanar Hex-Tiling, toroidal splat-map height-blending (respecting player edits), macro-variation, wet shore band, micro-AO
   - `rays` — Full shading pass (GGX PBR, wetness/snow, sun/sky/torch/bounce/AO, optional SSCS short contact shadows, transparent 2nd ray, height fog, Henyey-Greenstein scattering, sky) → `rgba16float` HDR
4. **Rasterized Vegetation, Fluids, Weather & Effects:**
   - `foliage` *(Phase 42)* — Instanced GPU foliage fronds anchored to near trees & falling rigid trees (backlighting, wind sway, radial AO, mipmap alpha-coverage)
   - `grass` *(Phase 42 v2)* — Instanced multi-species grass/fern/flower/reed tufts (continuous density, backlighting, player/vehicle bending)
   - `water` — Shallow water tiles, basins, sea waves, lava, ballistic grains/debris, flames, rain/snow curtains, collapse dust, volumetric clouds (`CloudPass`)
   - `volume` + `volume-apply` — Volumetric sunlight haze / god rays
5. **Temporal Reconstruction, Post-Processing & UI:**
   - `reconstruct` / `taa` — Temporal anti-aliasing & 75% temporal reconstruction with motion vectors
   - `exposure`, `bloom`, `post` (Khronos PBR Neutral + exact sRGB + outline/cel/pixel/paint styles), `edge-aa` (SMAA/FXAA)
   - `egui` — Native HUD, hotbar, Weather & Image Settings panels, F3 telemetry

**Critical GPU invariant:** `Params` **MUST remain a `< 64 KB` uniform buffer** (storage buffer cost +12% on `rays` in Session 66), validated at compile time via `bytemuck` + `std140` layout tests. Pipeline variant keys use a clean Rust struct/bitflags (`u64`), never a 32-bit JS signed int.

### 5.3 Native Engine ↔ Game Interface (`StepRules`)

```rust
pub trait StepRules: Send + 'static {
    fn on_start(&mut self, ctx: &mut StepContext);
    fn on_action(&mut self, ctx: &mut StepContext, action: &GameAction);
    fn on_step(&mut self, ctx: &mut StepContext);
}
```

Runs identically inside local `tp-app` single-player and headless `tp-server` dedicated multiplayer — zero serialization between engine and Rust game rules.

---

## 6. Phased Implementation Roadmap

### Phase 0 — Toolchain, Workspace Scaffold, CI & Performance Proof-of-Concept *(Start Now — Parallel With Web Phase 41/42)*

1. **0.0 Local Toolchain Setup:**
   - Install Rust (`rustup`) + MSVC C++ Build Tools + `lld-link` on Windows.
   - Initialize Git repo, Cargo workspace, `.cargo/config.toml`, `.gitignore`, lean `AGENTS.md` (<15 KB), `CAPTAINS_LOG.md`, and `.github/workflows/ci.yml` (Win/Mac/Linux).
2. **0.1 `naga` WGSL Validation Harness (`tp-bench shaders`):**
   - Extract all existing WGSL shaders from `test-voxel-engine/src/adapters/webgpu/*.ts` into `shaders/`.
   - Validate every shader through `naga::front::wgsl` + `naga::valid::Validator` (and test pipeline creation on a headless `wgpu` device). Log every Chrome Tint ↔ `wgpu` Naga discrepancy upfront.
3. **0.2 PoC Benchmark #1 — Column Generation (`tp-bench column`):**
   - Implement minimal `tp-math` + terrain relief/caves/brick classification (`dunes` & `demo-load` profiles).
   - Measure single-thread and `rayon` multi-thread native Rust vs `node tests/column-bench.mjs`.
   - **Gate:** Exact voxel parity + ≥ 3× speedup per column.
4. **0.3 PoC Benchmark #2 — Active Ragdoll Inner Loop (`tp-bench ragdoll`):**
   - Implement minimal `StaticMatter` + `VoxelContacts` + in-process `rapier3d` (`simd-stable`, `parallel`) + `JointDrive` for 16 & 32 fighters.
   - Measure vs `node tests/active-ragdoll-bench.mjs`.
   - **Gate:** ≥ 3× faster at 16 fighters; 32 fighters well under 16.7 ms/tick.

---

### Phase 1 — Voxel Core, Scene Format & Procedural Generators (`tp-math`, `tp-voxel`, `tp-scene`, `tp-sdk`)

- **1.1–1.2 Stable Core *(Safe to build while web Phase 41/42 finish)*:**
  - `tp-math`: `DVec3`/`Vec3`/`Quat`, exact `xorshift32`, integer hashes, SIMD noise.
  - `tp-voxel`: `Brick`, `UniformBrick`, `BrickSlab` pool with atomic revisions, `SparseVolume`, `RegionalVolume`, `BrickTree`, octahedral normals, `brick_normals`, SIMD `4³` occupancy masks, RLE codec, `Materials`/Palette base.
- **1.3–1.4 Scene & Generators *(Sync with finalized Phase 41 & 42 schemas)*:**
  - `voxel-scene/1` JSON loader (`serde`) with library imports & palette resolution.
  - Geometric prefabs (`geometry.ts`, `vertical_hull`), procedural documents (`procedural.ts`, `curves`, `fields`, `tiling`, `flaws`), Phase 42 parametric conifer/broadleaf `tree` archetypes + foliage anchor tables.
  - Terrain generator (`terrain.ts`, `heightmap`, `zones`, `relief-curves`, `inclusions`, `craters`, rivers/levees, Phase 41 projected canopy coverage, Phase 42 contextual/child `scatter` rules) with shared `#[repr(C)]` GPU parameter structs.
  - `tp-sdk`: exact bounds, anchors, `mate_pose`, design report.
- **Phase 1 Gate:** Load `lab`, `dunes`, `mountains`, `test-landscape`, `test-forest`, `test-city`, `world`, `demo` from disk; assert exact voxel hash parity (`lab` = `aeb5e64f`) and `tp-bench gen-parity` CPU↔GPU match at 0, 7, and 14 km.

---

### Phase 2 — Native `wgpu` Renderer, Hot-Reload & Playable Viewer (`tp-render`, `tp-app`)

- **2.1 `wgpu` Device, Headless Target & Hot-Reload:** Vulkan/DX12/Metal surface + headless offscreen target for `tp-bench gpu`, native `PassTimer` timestamps, `StagingBelt`, and `notify` hot-reload for `.wgsl` shaders and `.json` scenes/looks.
- **2.2 Core Raymarching & Brick-Tree LOD:** `GpuTables`, `TreeLod`, `GpuNodePool` (GPU `terrain-gen`, region class tables, SQLite LRU cache, pin tracking, `select`), `view` (`8×8` compute), `view-depth`, `rays`, `< 64 KB` uniform `Params`.
- **2.3 Phase 42 Visual Layer Built Natively:** `pbr-bake` + image PBR `texture_2d_array`, `surface` pass (triplanar Hex-Tiling, toroidal splat-map height-blending, edit priority, macro-variation, wet shore), `grass` v2 multi-species tufts, `foliage` instanced GPU fronds (wind, backlighting, sunMap shadows, destruction masking), optional SSCS contact shadows.
- **2.4 Lighting, Atmosphere, Fluids & Post:** `normals`, `surface-fit`, `contact-ao`, `sky-bake`, 3-cascade `sun-map`, `torch-cubes`, `light-grids`, `bounce`, height fog/scattering, volumetric `haze`, `water`/sea/lava/clouds/precip/flames/dust, `taa`/`reconstruct`, `exposure`, `bloom`, `post` (Neutral + styles), `edge-aa`.
- **2.5 `tp-app` Viewer Shell:** `winit` FPS fly camera + `egui` F3 live telemetry overlay.
- **Phase 2 Gate:** Headless GPU screenshots & pass timings match/beat Chrome oracle across `dunes`, `mountains`, `cavite`, `test-forest`, `test-city`, `world`, `demo`; **validate live on Windows Vulkan, Linux Vulkan, and macOS Metal**.

---

### Phase 3 — Unified Physics, Destruction & World Simulation (`tp-physics`, `tp-world`)

Built in five verified sub-phases:
- **3A Core World & Rapier:** `VoxelWorld`, `slotmap` objects, commands/transactions/undo, in-process `rapier3d` (`simd-stable`, `parallel`, **64 m floating origin**), `chunk_shapes`, soft CCD, sleep/merge, active region, `rayon`-parallel `StaticMatter` + `VoxelContacts` (slope relief normals + `RELIEF_BEND`, `ACTOR_SIDE = 4`), raycast FPS `Character`.
- **3B Destruction:** `Granular` (8-voxel repose, ballistic grains, cohesive crumble), `rayon`-parallel `Islands` (`split_disconnected`, `shave`, spatial `check_supports`, unknown borders), `Fracture` & `Structure` (truss/span collapse, slender toppling, `fracture_chunks`, dust events). *Gate:* `test-city` / `ville-sape` p99 ≤ 12 ms, max ≤ 25 ms.
- **3C Vehicles & Crashes:** Wheeled/tracked vehicles, planes, boats/buoyancy (`rayon`-parallel wheel probes), `Imprint` (Bekker snow footprints & ruts), `Dent`, `Plastic`, `Plough`, `Tear`, `Splinter` (`splinter_work`), `glass`, detached wheels (`left_of`). *Gate:* all 6 `crash-bench` scenarios pass.
- **3D Machines, Models & Active Ragdolls:** `Kinematics` (motors, joints, keyframed motion), `Models` (`gltf` + `image` + FBX / `tp-bake`, voxelization, interior, skinning), `Actors` (LOD by root, limb severing, glued-pair filtering, `JointDrive`, `HeldOff`, `guard_half_turns`). *Gate:* 20 ragdolls ≤ 1.5 ms, sleeping < 3 s; **32 active ragdolls @ 60 Hz, p99 ≤ 10 ms**.
- **3E Fluids, Weather & Fire:** Dedicated OS-thread `ShallowWater` + `pockets` + `lava` + `sea`/`waves`, `Weather` (fronts, snow/melt, rain, lightning), `Fire`. *Gate:* **`charge-bench` full load passes Contracts A, B, and C (rhythm ≥ 0.99, p99 ≤ 12 ms, RAM ≤ 900 MB).**

---

### Phase 4 — Native Spatial Audio (`tp-audio`)

- `kira` spatial 3D emitter pool, cave reverb driven by `sky-bake`/voxel openness, blended weather/beach/wind/rain/fire loops, speed-of-sound thunder, material/energy-scaled destruction & impact sounds, vehicle engines, footsteps.

---

### Phase 5 — Native Rust Rewrite of `toopetitcraft` (`games/toopetitcraft`)

- **Core (`src/game/`):** Port all game logic (`items`, `colour_palette`, `paint_definitions`, `inventory`, `building`, `session`, `weapons`, `player`, `pilot`, `aim`) implementing `tp_world::StepRules` directly (usable in both solo and `tp-server`).
- **Frontend & `egui` UI (`src/ui/`):** Held tools, 3D build preview overlay, player avatar, remote players; English `egui` HUD, hotbar/icons, inventory/chests, pause menu & scene selector, Weather Panel, Image Settings Panel, F3 telemetry, spatial audio hooks.
- **Gate:** Full playable `toopetitcraft` in `world`, `demo`, and `demo-load` at locked 60+ FPS with zero stutter on Windows, macOS, and Linux.

---

### Phase 6 — Native Multiplayer Server & Persistence (`tp-net`, `tools/tp-server`)

- Binary protocol preserving `toopetit`'s framing (`Hello`/`Welcome`, origin-relative quantized mm poses, dead reckoning, AOI priority, client prediction, client terrain regeneration with witness hash) over **QUIC (`quinn`)** (unreliable datagrams for poses/inputs + reliable streams for commands/edits/bulk).
- Multi-world `tokio` host (`tp-server`) running one OS sim thread per world + `rusqlite` WAL persistence + `tp-bench net` 32–64 bot load test.
- **Status (11/12/2026, branch `multiplayer`):** done as `docs/architecture/networking.md` tells: the protocol and its coding, the
  server pumped over a borrowed world (`tp-server`, and `tp-game`'s `--host`: a listen server), the clients' mirror worlds (`--join`),
  QUIC and Steam's P2P (`steam` feature) transports, `tp-bench net`, the client's own prediction. **12/12/2026:** vehicles made while
  the world runs and foreseen, soft bodies, water held to the server's, particle liquids without a GPU, players known again and
  started at a clear place, worlds kept in SQLite (`--world=`). Not done: unreliable datagrams, several worlds in one server process,
  Steam's lobbies (that file's "Not done").

---

### Phase 7 — Native-Only Next-Gen Upgrades

- Direct zero-mirror sim→GPU brick streaming ring buffer.
- `wgpu::Features::SUBGROUP` wave-coherent raymarching in `view` + bounded/opaque-distant glass 2nd ray in `cite`.
- Custom `rapier3d` narrow-phase voxel contact hook directly reading `StaticMatter` slabs (replacing proxy colliders).

---

## 7. Verification, Benchmarking & Critical Invariants

### Automated Verification (`tp-bench` + CI)
- `tp-bench shaders` (`naga` WGSL check + headless pipeline build)
- `tp-bench gen-parity` (CPU Rust vs GPU WGSL terrain match at 0, 7, 14 km)
- `tp-bench column`, `load [--half|--full]`, `ragdoll --count=16|32|64`, `collapse`, `crash`, `water`, `gpu`, `net`
- A-B-A-B alternating measurement rule logged in `CAPTAINS_LOG.md`; cross-platform GitHub Actions CI (`windows-latest`, `macos-latest`, `ubuntu-latest`).

### 17 Hard-Won Invariants Preserved From 108 Sessions (Pin With Unit Tests)
1. `Params` stays a **`< 64 KB` uniform buffer** (storage buffer regressed `rays` by +12%).
2. Closed caves stay **dark from frame 1** (`worldSky` voxel light; unknown = dark).
3. `view` compute uses **`8×8` row-major tiles** with per-tile nearest object bound.
4. **Camera-relative `f32`** + distance-scaled ray step epsilon prevent 1–21 km f32 holes.
5. **Floating-origin physics** (64 m steps) keeps 14 km physics identical to `(0, 0, 0)`.
6. **Pin region tables** across async `prepare` calls so eviction never drops scattered instances.
7. **Projected canopy coverage** (`scatterCover`) scales chances across LODs without thinning/popping.
8. **Static matter stays outside Rapier's broadphase** (contacts read directly from voxels via `StaticMatter`).
9. **Relief gradient normals on intact terrain slopes** (with `RELIEF_BEND` guard) so ragdolls sleep reliably.
10. **Actor self-collision** disabled within 3 cm (`gluedParts`), and `ACTOR_SIDE = 4` contact points per box side.
11. **`guard_half_turns`** (or verified fix in latest `rapier3d`) prevents 180° spherical-joint limb launches.
12. Velocity-driven actors use engine-side **`HeldOff`** clamping (`floor_keep = 2 cm`, step allowance).
13. `bends`/light matter never supports rigid bodies; `splinter_work` gates energy to break through trunks.
14. Island searches treat unloaded column borders as **unknown/held** (never air) and traverse loaded neighbors.
15. Granular sand uses an **8-voxel repose base**, reads static objects as obstacles, and deposits onto dynamic bodies.
16. Shallow water tile sleep checks **both depth change AND non-zero flux** (prevents sudden river waves).
17. `replace` prefab carving runs inside pure generators via `vertical_hull` (never stored as deltas); all gameplay rules live in `StepRules`.
