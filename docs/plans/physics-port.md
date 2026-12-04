# The physics port: vehicle crashes, granular matter, fracture, structure, soft bodies

Prepared on 01/12/2026 on branch `claude/physics-port-plan-48e15d` (from `main` 23f99ed), against the oracle at 5accab5
(`C:\Development\Projects\test-voxel-engine`, Node 22). No engine code was changed: this branch adds this plan, the dump scripts, their
goldens and the tests that compare against them, every comparison `#[ignore]`d until its step lands (`main` stays green).

Five modules were ported in Phase 3 and never compared with the oracle (`CAPTAINS_LOG.md`, "What Remains to Port"). Each section below
gives, for one module: the comparison function by function (oracle file:line against port file:line), the bugs found in the port
(wrong behaviour, not only missing parts, each with how it was found), the goldens (scenes or stubs, what is dumped, up to which
instant), and the port's steps. The last sections give the order across modules, the files shared with the other sessions, the gates'
risks and the questions for Yohan.

## Status

- **Session 29 (02/12):** phase A's A0 (`tp_math::js_math`: `js_pow` and `js_cbrt` from V8 12.4's `base/ieee754.cc`, V8's pow
  being fdlibm's with other parentheses in its last step), A1 + A7 (structure 2–4), A2 with fracture 4 and 5's job (`FractureJob`,
  `fracture_job.rs`: the world's `execute_fracture` runs it, so the island seeds of B3 came with it), A3 + crash 2 and 3a (`DentJob`,
  `PlasticNet`), A6 (crash 3b–4: `CrushJob`, the obstacle's shape), A4 (soft 2–3). Left of phase A: A5 (granular, waiting on
  the questions). The six questions
  answered 02/12: see "Questions for Yohan".
- **Session 32 (02/12 to 04/12):** B1 (the blast's matter gates), B2 (which objects bear, the scene's strength), B4 (the soft carrier), B5
  (a crash dents what it strikes), A5 (granular 1 to 5) and B6 (granular 6: flight and deposit). Granular 7's golden
  (`terrain_relaxations_as_the_oracles`) already passes, driven by the test: left of it, the world's writes noted as edits, `settle` of
  `Explode`, and the gates. Next by the order below: B7.

## In short

| Module | Port against oracle | What matches today | What the goldens show |
| --- | --- | --- | --- |
| Vehicle crashes | `crash.rs` 367 lines against 1 776 (+ call sites in `voxel-world.ts`, `vehicles.ts`) | the crash constants; the recipes the goldens start from | no `DentJob`, `PlasticNet`, `CrushJob`, `TearJob`, `FlattenJob`, `ploughGround`, `BermJob`; the port's one crush moves nothing in a solid body and, as `world.rs` calls it, dents out of the body |
| Granular matter | `granular.rs` 808 + `loose.rs` 309 against 2 153 | the tables (repose to the bit); the launch and the terrain's heap (Session 14) | **the relaxation is not wired at all**: `relax_volume` has no caller, so sand never slumps, soil never crumbles, nothing collapses; the dead code is not the oracle's `check` either |
| Fracture | `fracture.rs` 990 against 1 020 (+ `stepFractures`, flying pieces in `voxel-world.ts`) | the seeds of 21 plans to the bit; 12 of 19 jobs cell for cell | the whole-brick test, `coarse`, the island seeds differ; no job over ticks; no matter gate at a blast; impacts and smashes computed then dropped |
| Structure | `structure.rs` 616 against 474 | the solve, sweep for sweep, to the bit; the calibration | the world's rules (× 1 and margin 1.15 against × 0.12 and 1.5), which objects bear themselves, a wave of 32 cells and no wave after it |
| Soft bodies | `soft.rs` 189 against 443 (+ carrier in `physics-world.ts`, drawing in `deform.ts`) | nothing (another model) | no carrier body: a soft object hangs where it was placed; a lattice of 18 nodes against 100, never driven |

### The bugs found (wrong behaviour, each demonstrated by a failing test or by both sides' lines)

| # | Bug | Found by | Fixed in |
| --- | --- | --- | --- |
| Crash B1 | `break_reach` has another formula (`crash.rs:16` against `dent.ts:28`): 0.32 m at 65 kJ against 1.12 | `break_reach_as_the_oracles` (19 of 19 differ) | crash 1 |
| Crash B2 | The crash pushes out of the body (`world.rs:2423`, `vehicles.rs:667`): a head-on crash dents nothing | `a_head_on_crash_dents_the_front_as_world_rs_asks` (0 cells moved; 13 148 with the oracle's sign) | crash 5 |
| Crash B3 | The dent is centred 0.5 m ahead of the centre of mass (`vehicles.rs:672`), never at the bumper of a 4.3 m car | both sides' lines | crash 5 (with the vehicles session's contact point) |
| Crash B4 | `crush_volume_plastic` moves nothing in solid matter (`crash.rs:110-133`) | `dents_as_the_oracles` (0 cells moved; the oracle presses 20 cells in) | crash 2 |
| Crash B5 | Every crash ploughs the ground, a crash into a wall too; a vertical fall ploughs nothing; one column written (`world.rs:2434-2449`, `crash.rs:158-163`) | both sides' lines | crash 5, 9 |
| Crash B6 | The dent's depth ignores the body's mass and caps at 1.2 m (`crash.rs:22`) | `dent_size_as_the_oracles` (130 of 152 differ) | crash 1 |
| Granular 2.1 | `relax_volume` counts every drop one voxel short (`granular.rs:383-389`): sand rests at 6/8 against 5/8 | `fault_relax_volume_counts_the_drop_from_the_grains_level` | granular 3 (dead code until granular 7) |
| Granular 2.2 | `relax_volume` picks a direction by comparing two different quantities (`granular.rs:402-404`) | golden `two-ways` | granular 3 (dead code) |
| Granular 2.3 | A grain spawned at the cap loses its cells (`granular.rs:259-261`), live through the deposit's fall | `fault_a_grain_spawned_at_the_cap_keeps_its_cells` (6 000 against 6 005) | granular 6 |
| Granular 2.4 | The heap laid in a static object floats (`deposit_into_volume`, `granular.rs:561-598`) | `fault_deposit_into_volume_lays_nothing_in_the_air` (8 of 20 cells over nothing) | granular 6 |
| Granular 2.5 | The world counts that heap as laid whole and lays a mixed grain as one matter (`world.rs:2515-2517`) | `fault_deposit_into_volume_lays_the_whole_grain` | granular 6 |
| Fracture B1 | A brick straddling the crater's core is split along it (`fracture.rs:443-447`) | `pieces_as_in_the_oracle` (core 31 688 against 28 193 cells) | fracture 3 |
| Fracture B2 | The rough edge's whole-brick shortcut takes cells the cell rule leaves (`fracture.rs:448-462`) | golden `slab-95-rough` (115 cells) | fracture 3 |
| Fracture B3 | `coarse` honoured with a mask (`fracture.rs:421-432`); the structure's wave sets both (`world.rs:2034`) | golden `mask-brick-coarse` (all 9 pieces differ) | fracture 3, 8 |
| Fracture B4 | Island seeds: one cell a brick (`fracture.rs:489-511, 586`): a pier cut across keeps its top in the air | `island_seeds_as_in_the_oracle` (47 seeds against 8 185; 0 of 5 031 cells found) | fracture 4 |
| Fracture B5 | A blast fractures every object in reach, whatever its matter or kind: steel, glass, a vehicle, a soft body, an actor's part (`world.rs:1785-1838`) | both sides' lines | fracture 8 |
| Fracture B6 | Bodies handed out in hash order (`world.rs:1862`, `FxHashMap`), not by size | both sides' lines | fracture 2, 7 |
| Fracture B7 | A flying piece's feet and centre (`compute_feet`): 8 feet against 26, the cells' mean against the box's middle | `feet_as_in_the_oracle` | fracture 7 |
| Structure B1 | The world's rules: strength × 1, margin 1.15, the scene's `world.structure` ignored (`structure.rs:43-55`, `world.rs:764, 2005`) | `the_rules_the_world_makes_give_way_as_the_oracles` (`slab-heavy`: 0 cells against 48) | structure 5 |
| Structure B2 | A wave of 32 cells (`world.rs:2026`) and none after it | golden sequences (`chimney-cut`: 496 at once in the oracle) | structure 3, 7 |
| Structure B3 | Every static object of 16 384 cells or more bears itself (`world.rs:346`); the scene's `structure` flag ignored | both sides' lines | structure 6 |
| Structure B4 | Every lattice calibrated (`world.rs:768`); the oracle calibrates regional objects only | golden `building-corner-cut` (differs from its second wave) | structure 6 |
| Structure B5 | `read_volume` sums a cell's bricks in hash order (`structure.rs:180-199`): mass and loads off in the last bit | `lattices_read_as_the_oracles` (16 of 29 cases) | structure 2 |
| Structure B6 | The wave's radius by `sqrt`, not `Math.hypot` (`structure.rs:544-547`) | `waves_as_the_oracles` (10 radii, last bit) | structure 3 |
| Structure B7 | Only explosions and fire solve a lattice (`world.rs:1718, 1967`); a dig never does | both sides' lines | structure 7 |
| Soft B1 | A soft object's density is 1 000 kg/m³ whatever its matter (`world.rs:678-683`): the cushion 12.5 times too heavy | both sides' lines | soft 2 |
| Soft B2 | The lattice is never driven (no gravity, contacts nor grab, `soft.rs:144`) | both sides' lines | soft 3 |
| Soft B3 | A soft object has no body (`world.rs:676`): it hangs where placed, nothing touches it | `a_soft_object_has_a_carrier_body` | soft 4 |

Also seen, not demonstrated as wrong behaviour (each module's "differs" lists more): an edited rigid body keeps its colliders (only
`attach_dynamic_body` attaches shapes, at a body's creation); impacts and smashes computed then dropped (`world.rs:2386, 2455`); the
granular `ballistic` in steps of `n · (1/60)` against `n / 60`.

## How the goldens are made

- A Node script in `tools/oracle/dump_*.mjs` imports the oracle's compiled engine (its `.js` beside each `.ts`, all newer than their
  sources on 01/12) and writes JSON (or little-endian doubles) into a crate's `tests/data/`. Its output path is relative to the script,
  so it writes into the checkout it runs from. Run from the repository's root: `node tools/oracle/dump_<name>.mjs`.
- **Nothing in a golden comes out of Rapier.** Rapier 0.17 (oracle) and 0.36 (port) do not agree after a moment, so a golden either
  stops at the instant of an event, or feeds the module the numbers the solver would have given (a stub carrier and stub contacts for
  the soft lattice; fixed energy, point and push for a dent), or compares what does not depend on the solver.
- **No wall-clock budget decides a golden.** The oracle spreads work over ticks by milliseconds in places (`Granular.collect`,
  `advance`, the fracture's and the crater's slices): the scripts drive those jobs by count, or to completion, and each script was run
  twice with byte-identical output.
- Bricks are compared as `dump_felling.mjs` does: FNV-1a 64 of a brick's 4 096 cells, `u<m>` for a brick of one matter. Large float
  states are compared by the FNV-1a 64 of their little-endian f64 bytes, given in full at a few instants for diagnosis.
- A test that compares a function the port already has runs it for real (its first failure today is quoted in each section); a test
  whose function the port lacks checks the golden's shape and names the function and the step that will complete it.
- Bit-exactness follows Invariant #14. Step 0 below adds the JS math the five modules need.

## Step 0 (all modules): the oracle's `Math` functions

The five modules call `Math.exp` (soft), `Math.pow` (plastic), `Math.atan2` (tear), `Math.cbrt` (granular), `Math.tan` (granular's
repose table), besides `Math.hypot` (`js_hypot`), `Math.round` (`js_round`), `Math.imul` (`i32::wrapping_mul`) and `Math.sqrt` (exact
everywhere). Golden `tools/oracle/dump_js_math.mjs` → `crates/tp-math/tests/data/js-math.bin` (V8's results over the arguments these
modules give: 6 000 `exp`, 2 000 `pow(f, 1.5)`, 2 000 `atan2`, 4 000 `cbrt`, the 901 tenths of a degree's `tan`), test
`crates/tp-math/tests/js_math_oracle.rs`:

| Function | `libm` crate | Rust's own (`f64::…`) | Step 0 |
| --- | --- | --- | --- |
| `exp` | the same on all 6 000 | 541 differ | `tp_math::js_exp` = `libm::exp` (test passes today) |
| `atan2` | the same on all 2 000 | 365 differ | `tp_math::js_atan2` = `libm::atan2` (passes) |
| `tan` | the same on all 901 | 38 differ | `tp_math::js_tan` = `libm::tan` (passes) |
| `cbrt` | **367 of 4 000 differ** | 1 194 differ | `js_cbrt`: port fdlibm 5.3's `s_cbrt.c`, which V8's `base/ieee754.cc` is expected to keep (ignored test: the golden is the acceptance) |
| `pow` | **104 of 2 000 differ** (first: `pow(0.3143351078033447, 1.5)`) | 191 differ | `js_pow`: likewise fdlibm 5.3's `e_pow.c`, expected to be V8's (ignored test) |

Then every call in the five modules uses them (today: `crash.rs:17` `.cbrt()`, `granular.rs:79` `.tan()`, `granular.rs:444` and
`fracture.rs:844` f32 `.cbrt()`, `soft.rs:136` `.exp()`). Small, no behaviour change beyond the last bit; no gate moves.

## Vehicle crashes (`crash.rs` against `dent.ts`, `plastic.ts`, `tear.ts`, `plough.ts`, `berm.ts`)

Port: `toopetit-rs` at `23f99ed` (worktree `claude/physics-port-plan-48e15d`). Oracle: `test-voxel-engine` at `5accab5`.
Paths without a crate are the oracle's (`src/...`). Port paths start with `crates/` or `tools/`.

**Scope.** The crash module is the oracle's phase 31 deformation: `src/engine/physics/dent.ts` (181 lines), `plastic.ts` (779),
`tear.ts` (166), `plough.ts` (439) and `berm.ts` (211), which add up to 1,776 lines. Much of the logic sits at their call sites:
`src/engine/world/voxel-world.ts` (`dent`, `flatten`, `layBerm`, `tearLater`, `plough`, and the job loop of `stepBlasts`) and
`src/adapters/rapier/vehicles.ts` (`crashes`, `blow`, `goOn`, `overrun`, `pressOver`, and the hull's ploughs).

The port has 367 lines in `crates/tp-physics/src/crash.rs`. They are called from `crates/tp-world/src/world.rs:2411-2451` (stage 9 of
`VoxelWorld::step`) and `crates/tp-physics/src/vehicles.rs:647-700` (`detect_vehicle_crashes`).

Two things are near this module but outside it. The brittle break of a vehicle's glass (`breakLater`, `breakBrittle`, `indexBrittle`)
gets its own plan item (step 11). The crash's own vehicle mechanics (wheels lost and bent, `blow`'s contact sums) belong to the
vehicles session.

---

### 1. Function-by-function comparison

Status codes:
- **same**: the port matches the oracle.
- **differs**: the port does the same job differently.
- **simplified**: the port does part of the job.
- **missing**: the port has nothing.
- **port-only**: the port has something the oracle does not.

#### 1.1 Constants

| Oracle constant (file:line) | Value | Port | Status | What differs |
|---|---|---|---|---|
| `CRUSH_STIFFNESS` (`dent.ts:15`) | 1e6 N/m for 1,300 kg, scaled by mass/1,300 | `CAMPBELL_STIFFNESS` (`crash.rs:12`) 1e6 | differs | Same value, never scaled by mass (see `dentSize`). |
| `LATTICE` (`plastic.ts:24`) | 32 voxels | none | missing | The plastic lattice cell is 2³ bricks. |
| `CRUSH_Q`, `F0`, `D_REF` (`plastic.ts:28-30`) | 0.7e6 J/m³, 0.01, 0.3 m | none | missing | Crush strength of a full cell, the floor of an empty cell's strength, and the depth over which the force doubles. |
| `MOST` (`plastic.ts:32`) | 1.2 m | none | missing | The furthest the plane goes into the body. |
| `FOLD`, `BEHIND`, `REACH`, `DEEPER` (`plastic.ts:35-40`) | 10, 16, 12, 96 cells | none | missing | The fold search of `CrushJob`. |
| `READS` (`plastic.ts:42`) | 4 | none | missing | Cells read per unit of a `CrushJob` budget. |
| `HOLDING` (`plastic.ts:44`) | 0.05 | none | missing | `travel()`. |
| `SHAPE`, `OVERLAP`, `TAPER` (`plastic.ts:47-49`) | 8 voxels, 30 voxels, 0.7 | none | missing | The obstacle's surface. |
| `SPREAD` (`plastic.ts:51`) | 0.3 | none | missing | The least resistance a narrow obstacle meets. |
| `PACK`, `FLAT_LEAST`, `FLAT_MOST` (`plastic.ts:54-56`) | 3, 6, 40 | none | missing | `FlattenJob`. |
| `TEAR_LEAST` (`tear.ts:16`) | 14 m/s | none | missing | The materials' own `tear` speeds are ported: steel 20 and aluminium 14 (`crates/tp-voxel/src/materials.rs:680,749`, the same as `materials.ts:90,187`). |
| `SECTORS`, `WOBBLE` (`tear.ts:22-23`) | 12, 0.25 | none | missing | The tear's rim. |
| `AHEAD`, `SIDES` (`plough.ts:40-41`) | 2, 7 (tenths of a hash) | none | missing | The port lays a fixed `berm_share` instead. |
| `LAID` (`plough.ts:43`) | 5 columns | none | missing | |
| `BANK`, `BANK_WIDE`, `THIN` (`plough.ts:47-49`) | 0.12 m, 0.3 m, 2 cells | none | missing | The port uses a fixed 0.14 m side band (`crash.rs:228`). |
| `WIDTH`, `DOWNSTREAM` (`berm.ts:18-19`) | 1.5 radii, 0.5 | none | missing | |
| `DENT_CELLS` (`voxel-world.ts:172`) | 32,000 cells a tick (× share) | none | missing | The port crushes inside the step, all at once. |
| `TEAR_BRICKS` (`voxel-world.ts:208`) | 8 a tick | none | missing | |
| `BERM_WORK`, `BERM_COLUMNS` (`voxel-world.ts:210,212`) | 6,000 work units (half when a dent was written that tick), 3 columns | none | missing | |
| `BREAK_BRICKS`, `BREAK_TICK` (`voxel-world.ts:217-218`) | 128, 8 (4 since 31.7) | none | missing | Brittle module. |
| `PLOUGH_CELLS` (`voxel-world.ts:223`) | 2,000 a step | none | missing | The port has no budget. |
| `CRASH_SPEED`, `CRASH_EVERY`, `CRASH_ENERGY` (`physics/vehicles.ts:190-193`) | 7 m/s, 20 ticks, 0.12 | `crates/tp-physics/src/vehicles.rs:17-21` | same | |
| `BEND_*`, `WHEEL_LOSS` (`physics/vehicles.ts:196-211`) | 4 m/s, 1.6, 0.26, 0.3, 12 m/s | `vehicles.rs:22-28` | same | Values only. |
| `RUN_OVER`, `GIVES_WAY` (`adapters/rapier/vehicles.ts:23,1508`) | 5, 40 | none | missing | |

#### 1.2 Functions of the module

| Oracle function (file:line) | Port counterpart (file:line) | Status | What differs |
|---|---|---|---|
| `dentSize(energy, mass)` (`dent.ts:20-24`) | `campbell_crush_depth(energy, stiffness)` (`crash.rs:22-24`) | differs (bug B6) | **Oracle:** `k = 1e6 · max(0.2, mass/1300)`, depth `min(1, sqrt(2E/k))`, radius `min(1.2, 0.3 + 0.9·depth)`, zone `2·depth + 0.1`. **Port:** a fixed k, a 1.2 m cap, no radius and no zone. Its caller then clamps the depth to 0.85 × reach (`crash.rs:49`). Test `dent_size_as_the_oracles`: 130 of 152 (energy, mass) pairs differ. At 1,300 kg they differ only from 550 kJ (the cap). |
| `breakReach(energy)` (`dent.ts:28`) | `break_reach` (`crash.rs:16-18`) | differs (bug B1) | **Oracle:** `min(2, 0.15 + 0.12·sqrt(E/1000))`. **Port:** `clamp(0.08·cbrt(E/1000), 0.12, 1.4)`. All 19 sampled energies differ. Nothing in the port calls it. |
| `DentJob` constructor (`dent.ts:46-77`) | none | missing | Point, push and sizes are in cells. `L = max(zone, D + 1)`. Lists the bricks in reach, nearest first (squared centre distance). |
| `DentJob.before` / `step(budget)` (`dent.ts:82-180`) | `crush_volume_plastic` (`crash.rs:37-136`) is the port's only dent | differs (bug B4) | **Oracle:** an inverse map. Each cell reads its source along the push, from the bricks as they were before the job (`orig`). The profile is `w = (1 − ρ²/R²)²`. In front of the point cells move in by `d`; behind it the zone `[0, L]` is pressed into `[d, L]`. One shift per 4³ block, rounded with `Math.round` (needs `js_round` for negative halves). A uniform brick whose sources are of its own matter is skipped (`dent.ts:112-140`). The budget is `visited += 4096` per brick and writes are copies. The matter merges where the zone is pressed (−3.7 % on the 96³ block). **Port:** walks the cells in a ball of radius `reach` innermost-first. Each cell with `shift > 0` moves forward along the push to the first free cell (it conserves mass) or goes back where it was. It also shatters glass in the ball (`crash.rs:97-101`). There is no budget and no profile in the oracle's sense (linear falloff of the shift). On a solid body it moves nothing. |
| `planeAt` (`plastic.ts:62-67`) | none | missing | 64 samples in the golden. |
| `PlasticNet` constructor and `refresh` (`plastic.ts:69-100`) | none | missing | Fill of each 32³ cell from its 8 bricks' counts (`brickCount`), stored as `Float32Array` (f32). Refreshed after every write of a dent, tear or flatten (`voxel-world.ts:3777,3795`). Built for each vehicle at physics start (`adapters/rapier/vehicles.ts:120`). |
| `PlasticNet.plane` (`plastic.ts:107-164`) | none | missing | Faces per column, then centimetre by centimetre: `CRUSH_Q·A·(f^1.5 + F0)·(1 + δ/D_REF)` until the energy is spent (needs V8's `Math.pow`). `SPREAD` sets the least resistance for a shaped obstacle. |
| `FlattenJob` (`plastic.ts:174-297`): `flatAt`, `press`, `step` | none | missing | Brick columns pressed toward their floor (each cell only goes down, none is lost), up to `PACK` × the column's own cells. Its `solid` and `limit` are f32. |
| `CrushJob.travel` (`plastic.ts:359-366`) | none | missing | How far the body goes on as the crush is written. |
| `CrushJob.planeOf` / `shapeAt` / `readSurface` (`plastic.ts:368-438`) | none | missing | The obstacle's surface read along rays in its own frame (`toLocal(toWorld(...))`), then a two-pass chamfer (`TAPER`). `surface` is f32. |
| `CrushJob.prepare` (`plastic.ts:440-538`) | none | missing | The axis is the largest component of the push. The footprint is the obstacle's world bounds' 8 corners `toLocal`'d to a lattice mask (or the shaped extent). Then the plane's depth (`net.plane`), the brick columns nearest first, and the solid test: middle lines of the first 16 brick columns that have a face; "solid" when their air is under half the shift asked. A solid body gets a `DentJob` fallback (`plastic.ts:537`). |
| `CrushJob.step(budget)` (`plastic.ts:543-774`) | none (`crush_volume_plastic` is the port's stand-in) | missing | The first call only prepares. Budget is `READS·budget·min(1, calls/4)`. Each line is read to its face, then a window of `shift + 2·LATTICE` cells. Trailing air that matter does not close is outside the body. A wall with too little air folds its front cells into a neighbouring line's air (`fold`: last place + 1, then rings out to `REACH`, then `DEEPER` along lines 1, 2, 4 and 8 away). Lines are packed from the face by the shift, fixed (`landed`) cells are kept, and faces are counted for `travel`. Writes are copies; `lost`, `folded` and `changed` are counted. Scratch lines are module globals (`plastic.ts:777-779`). |
| `TearJob` (`tear.ts:31-165`): constructor (seed `round(P)·[73, 179, 283]`), `rim` (`Math.atan2`, 12 sectors, hash), `list`, `step(most)` | `tear_volume` (`crash.rs:255-304`) | differs | **Oracle:** a can around the blow's axis, `radius` wide and `depth` deep, with a wobbling rim. Cells on its side (2 cells thick) or bottom are cut as shards (one in 16, 96 at most). Cells inside become the torn piece (`pieceBricks`, made a fragment by `makePiece`). Every matter in the can goes, uniform bricks included. **Port:** removes the brittle, splinter or tear matter within a ball of `radius × jag` (jag 0.75-1.25 from a 2-cell x/z hash that reuses `breakBrittle`'s `fibre` constants). No cut/piece split, no shards, no fragment, no axis, no depth. Nothing calls it. Test `tears_as_the_oracles`: `front` leaves 142,110 cells against the oracle's 134,294. |
| `tears(o, speed)` (`tear.ts:18-21`) | none | missing | |
| `ploughGround` (`plough.ts:91-439`) | `plough_furrow_in_volume` (`crash.rs:148-252`) | differs | **Oracle:** hull contact boxes (centre, quaternion, half sizes, velocity) over the ground's loaded columns (`ImprintGround`, `Cells`). Each box takes its share of a cell budget. The floor is the box's bottom face plus a parabolic bank (`BANK`, `BANK_WIDE`), bumped by `uneven` (a 16 cm bilinear hash). Decision blocks are 8×8 (5 probes). Snow, sand, soil, grass and gravel are carved; the floor is pressed one cell and packed. Carved matter is laid ahead (2/10), to the sides (5/10) or thrown (3/10, and every `THIN` column), on the lowest of 5 columns (`LAID`), never under a box of the call (`underAny`). It returns kg per box (vehicle braking), packed cells and the boxes changed (water). `laid + thrown = carved`. **Port:** one segment of a given width and depth in one volume, an elliptic profile, and a side band of `berm_share` in `last_soft_mat`. The top is taken from the volume's top (`crash.rs:196-206`). No box, budget, ahead or thrown split, packing, kg, or columns. Berm cells are also laid on non-soft columns (`crash.rs:228` does not check `is_soft`). |
| `hash`, `uneven` (`plough.ts:68-85`) | none | missing | `Math.imul` hashes, the same in Rust with `wrapping_mul`. |
| `BermJob` (`berm.ts:49-211`): constructor (extent, scale over one column in 16), `weight` (shaped forms through `rimAt`, `DOWNSTREAM` way), `step(budget)` (a work budget, the top found from the last column's, cells laid through `Cells` with `holds`), `box`, `y`, `most` | the berm part of `plough_furrow_in_volume` (`crash.rs:234-249`) | differs | Different concepts: the oracle's is a crater's rim berm (the crash's ground crater and blasts). The port has a plough side band. The port has no crater berm at all; CAPTAINS_LOG lists the blast's berm as left. The port's `tp_scene::craters::Craters` (`crates/tp-scene/src/craters.rs:373-724`) has everything `BermJob` reads: `list`, `reach`, `forms`, `carved`, `rim_at`, `upright`, `F_WA`, `F_WB`. |
| `hash`, `dither` (`berm.ts:21-38`) | none | missing | |
| none | `CrushResult`, `PloughResult` (`crash.rs:27-32,139-143`) | port-only | Kept as long as `tools/tp-bench/src/crash.rs` reads them. |
| glass removed inside the crush (oracle: glass moves with the dent, and is broken separately within 1.5 × radius by `breakBrittle`, as shards) | `crash.rs:97-101` | port-only | The `from-under`, `obstacle` and `rotated` crushes shatter 3,745 to 4,912 glass cells (mass lost) where the oracle's crush keeps them. |

#### 1.3 Call sites: when, which energy, which budget, how jobs are queued and stepped

| Oracle (file:line) | Port (file:line) | Status | What differs |
|---|---|---|---|
| Plastic net and brittle index made per vehicle at physics start (`adapters/rapier/vehicles.ts:113-122`) | none | missing | |
| Crash detection: a velocity change over the last 3 steps ≥ `CRASH_SPEED` (`jolts`, `vehicles.ts:1029-1041`). The contact is `blow()` (`vehicles.ts:1231-1296`): impulses summed per object touched, point and normal weighted by impulse, speed capped by the change and the approach speed, reduced mass against a moving body. For the ground, the hull's fastest corner (`vehicles.ts:661-676`) and the footprint of corners at ≥ 0.8 of its speed (`vehicles.ts:677-701`). | `detect_vehicle_crashes` (`vehicles.rs:647-700`): one step's `dv` ≥ 7 m/s. The point is the centre of mass − `normal`·0.5, with `normal = dv/|dv|` (`vehicles.rs:667-672`). `other` is always `None`. | simplified (bugs B2, B3) | Belongs to the vehicles session; the crash work consumes its `CrashEvent`. |
| Energy `½·M·v²` (body mass, crash speed) × (1 − e²) with `e = crashRestitution(speed)` against an object (0 for the ground; `0.7·restitution` and ×0.25 against rubber or foam) (`vehicles.ts:1069-1080`) | `0.5·ev.mass·ev.speed²` (`world.rs:2421`) | simplified | No restitution or soft-matter factor. |
| Push into the body: the ground's normal for a ground crash, else `−moving/|moving|` relative to the other (`vehicles.ts:1073-1076`) | `rot⁻¹·(−normal)` (`world.rs:2423-2424`) | differs (bug B2) | Points out through the struck face. |
| `world.dent(o, point, push, energy, foot = other.bounds(), obstacle = other)` (`voxel-world.ts:2846-2858`): `dentSize(energy, mass)`. Nothing when depth < 1 cm or the body is FLUID or DEBRIS. A `CrushJob` when the body has a plastic net, else a `DentJob`. Queued in `this.dents`; `o.denting = true`. | `crush_volume_plastic(vol, local_hit, local_dir, 0.65, energy)` synchronously in stage 9 (`world.rs:2420-2433`) | differs | No queue, no footprint, no obstacle, a fixed 0.65 m reach. |
| The body drives on as the crush is written (`goOn`, `pushWheels`, `boxesIn`, `unmount`; `vehicles.ts:1084-1086,1137-1225,1341`). Contacts with the obstacle are cut (`crushOther`) until its new boxes are out of the obstacle; rebound at the end. | none | missing | Needs Rapier; no golden (step 10). |
| `crashDebris` (visual particles, `voxel-world.ts:3159-3185`) | none | missing | Visual only. |
| `tearLater(o, point, push, speed, 0.35·radius, depth + 0.25, job)` when speed ≥ `TEAR_LEAST` and the obstacle is not soft. Also on the obstacle when it is ductile and not a vehicle (depth 0.25) (`vehicles.ts:1093-1096`, `voxel-world.ts:2925-2930`). | none | missing | |
| `breakLater(o, point, 1.5·radius, −push, speed, 24 bricks)` (`vehicles.ts:1097`, `voxel-world.ts:2916-2919`) | none in the crash path. VoxelContacts' brittle events are dropped (`world.rs:2376`, `_brittle_breaks`). | missing | Step 11 (brittle module). |
| `wreck` at ≥ `WHEEL_LOSS`, `bend` at ≥ `BEND_SPEED`, both within reach of the dent (`vehicles.ts:1099-1101,1301-1340`) | inline in `detect_vehicle_crashes` (`vehicles.rs:676-695`): every wheel bent, lost when `at·(−push) > 0.2` | simplified | Vehicles session. |
| The obstacle is dented with `−push` when it is ductile, does not give way (`GIVES_WAY·fracture.energy`) and is not a vehicle; else it explodes (`vehicles.ts:1102-1107`) | none | missing | |
| Ground crater when `!c.other`: `explode` with a shaped crater (`along`, `stretch` up to 1.6 for a flat fall, `flat`, `rough 8`), `CRASH_ENERGY`, `loose 0.3`, `berm 0.7`, radius `crashMarks.ground` (`vehicles.ts:1109-1126`). The berm through `layBerm` → `BermJob` (`voxel-world.ts:2894-2915`). | `plough_furrow_in_volume` on every crash, over one column (`world.rs:2434-2449`) | differs (bug B5) | |
| Hull ploughs: boxes under the ground sliding ≥ 2 m/s (`vehicles.ts:656`), ploughed after the step (`vehicles.ts:950-953`, `voxel-world.ts:3188-3210`, `PLOUGH_CELLS`). The carved mass brakes the hull (`vehicles.ts:954-975`). | none (only the crash's furrow above) | missing | The hull is the vehicles session's. |
| Overrun: a tank on a vehicle `RUN_OVER` times lighter. Contacts cut, wheels off, brick columns pressed under the tracks and belly (`FlattenJob` via `world.flatten`) (`vehicles.ts:143,1373-1452`, `voxel-world.ts:2839-2845`) | none | missing | |
| `stepBlasts` job loop (`voxel-world.ts:3641-3845`). `share = max(0.25, min(1, ms/8))` and `room()` are wall-clock. Glass breaks first (one break a tick). Then one dent or crush job a tick, `step(DENT_CELLS·share)`, waiting while its body's glass is breaking. Writes go through `writeBricks(..., holds)`, then `keepBrittle`, `plastic.refresh`, and the stats `crushLost`, `crushSolid`, `dentCells`. Then a tear once its body is no longer `denting`, `step(TEAR_BRICKS·share)`; skipped for a solid crush (`unless.solid`); shards and the piece follow. Then a berm, `BERM_COLUMNS` fitted first, `step(BERM_WORK·share)` (half when a dent was written). | none | missing | The port has no job queue in its step; blasts are synchronous. |

---

### 2. Bugs in the port (wrong behaviour, with evidence)

**B1. `break_reach` has the wrong formula.**
- Lines: `crash.rs:16-18` against `dent.ts:28`. The port computes `clamp(0.08·cbrt(E/1000), 0.12, 1.4)`; the oracle computes `min(2, 0.15 + 0.12·sqrt(E/1000))`.
- Evidence: test `break_reach_as_the_oracles` fails on all 19 energies. The first is 0 J: 0.15 m (oracle) against 0.12 (port). At 65 kJ (a car at 10 m/s through a pane), the oracle gives 1.117 m and the port 0.322 m.
- It is unused today, so nothing visible breaks yet. The first caller would be wrong.
- Fix (step 1): `(0.15 + 0.12 * (e.max(0.0) / 1000.0).sqrt()).min(2.0)`.

**B2. The crash pushes out of the body, not into it, so a head-on crash never pushes the struck face in.**
- Lines: `world.rs:2423` passes `local_dir = rot⁻¹·(−ev.normal)`. `vehicles.rs:667` sets `normal = dv/|dv|`. For a car going +z into a wall, `dv` points −z, so the dent's direction is +z: out through the front.
- The convention is the other way everywhere else:
  - `crush_volume_plastic` takes the direction into the body (its own unit test uses `NEG_Z` on a front bumper, `crash.rs:333-336`).
  - The bench's direct call does the same (`tools/tp-bench/src/crash.rs:80-87`).
  - The oracle pushes `−moving/|moving|` (`vehicles.ts:1073-1076`).
- Evidence: test `a_head_on_crash_dents_the_front_as_world_rs_asks` builds the golden's hollow box and passes it world.rs's point and direction. Result: 0 cells moved and the front at (64, 32) unmoved. With the opposite sign from the same point: 13,148 cells moved and the front 29 cells in.
- What this proves: the struck face never moves in, because the cells ahead of it toward the wall are outside the volume or full, so every cell goes back where it was. In a body with inner parts, matter with air ahead of it toward the wall (a seat, an engine block behind the bonnet's air) would be pushed toward the wall instead, the wrong way. The glass in the ball is removed either way (`crash.rs:97-101`).
- Fix (step 5): the push as the oracle's (ground normal, or the relative motion's opposite).

**B3. The dent is centred 0.5 m ahead of the centre of mass, not at the contact.**
- Lines: `vehicles.rs:672` (`point: pos − normal·0.5`, with `pos` the centre of mass) and `world.rs:2426-2431` (reach 0.65 m). The oracle uses the impulse-weighted contact point (`blow`, `vehicles.ts:1290`), or for the ground the mean of the corners that hit (`vehicles.ts:686-697`).
- Evidence (arithmetic): `test-crash`'s car body is 4.30 m long (`car-body` bounds 180 × 125 × 430). Its front is about 2.15 m from the centre. The port's ball reaches 0.5 + 0.65 = 1.15 m ahead of the centre, so the bumper and bonnet are never in it, and the ball lands in the cabin (floor, roof, seats).
- Fix (step 5, with the vehicles session's contact point).

**B4. `crush_volume_plastic` does nothing to solid matter.**
- Lines: `crash.rs:110-133`. A cell moves only to a free cell along the push within `max_shift + 4` cells; otherwise it goes back where it was. Inside a solid body there is no free cell. The oracle presses a solid body: a `DentJob`, or `CrushJob`'s solid fallback (`plastic.ts:536-537`).
- Evidence: test `dents_as_the_oracles`, case `straight` (dent.test's 96³ steel block, 20 kJ at its face). The port moves 0 cells (884,736 cells, the face unmoved). The oracle presses the face 20 cells in at the point (884,736 → 851,840 cells). The `oblique` case is the same (0 moved).
- A vehicle's engine block, chassis rails and any solid prop are never dented.
- Fix (step 2, `DentJob`).

**B5. Every crash ploughs the ground, and a fall ploughs nothing.**
- Lines: `world.rs:2434-2449` runs `plough_furrow_in_volume` for every crash event; `vehicles.rs` never fills `other`. The oracle digs a crater only for a ground crash (`if (!c.other && world.terrain)`, `vehicles.ts:1109`) and never for a crash into an object.
- A car hitting a wall over snow gets a furrow 0.9 m wide and 0.30 m deep. It is carved from the column's top at the front of the car, where no part of the car is in the ground. The segment runs from `COM + 0.5 m` to `COM + 1.4 m` toward the wall (`world.rs:2439-2445`).
- A vertical fall (`dv` vertical) gives a horizontal segment of zero length, so `crash.rs:158-163` returns at once: no crater and no berm for a car dropped on snow.
- Only one 0.64 m column is written (`world.rs:2434-2436`), so a 0.9 m furrow is cut at the column's seam.
- Evidence: the lines above, plus the zero-length arithmetic in `crash.rs:158-161` (`horiz = (seg.x, 0, seg.z) = 0`).
- Fix (steps 5 and 9: no plough at an object crash; the ground crater with its berm).

**B6. The dent's depth ignores the body's mass and caps at 1.2 m instead of 1 m.**
- Lines: `crash.rs:22-24` and the call `campbell_crush_depth(energy_j, CAMPBELL_STIFFNESS)` (`crash.rs:49`) against `dent.ts:20-24`.
- Evidence: test `dent_size_as_the_oracles`, 130 of 152 pairs differ. A 13 t tank hit with 1 MJ: oracle 0.447 m, port 1.2 m (then clamped to 0.55 m by the 0.85 × 0.65 reach). A 650 kg body at 40 kJ: oracle 0.400 m, port 0.283 m. At 1,300 kg the first mismatch is 550 kJ: oracle 1 m, port 1.049 m.
- Fix (step 1, `dent_size`).

#### Under "differs" (not demonstrated as wrong behaviour)

- **`crash_marks` is off by one ulp.** It uses `f64::cbrt`. V8's `Math.cbrt` differs in the last bit for 70 of 300 samples. `crash_marks(32 kJ)` = [0.3809762524723678, 0.17461411571650193] against V8's [0.3809762524723679, 0.17461411571650196] (test `crash_marks_and_restitution_as_the_oracles`). `crash_restitution` matches on its 14 speeds, but `f64::exp` differs from V8 on 36 of 300 samples. Invariant 14 does not list either function: fix in step 1 (`js_cbrt`, `js_exp`).
- **Glass is removed inside the crush.** The oracle moves glass with the dent and breaks it separately within 1.5 × radius, as shards (`crash.rs:97-101`).
- **The crush runs inside the step.** A ball of 65 cells is up to 1.15 M cell reads, sorted, in one step. The oracle spreads it over ticks.
- **A dented body keeps its colliders.** The oracle keeps them while the body is `denting`, then rebuilds them a chunk per step. The port never rebuilds a rigid body's shapes after an edit: `attach_voxel_shapes` is called only at creation (`attach_dynamic_body`, `world.rs:692-745`).
- **Plough berm cells.** They are laid in `last_soft_mat`, also on rock columns. The oracle lays each carved cell's own matter, on soft or hard ground, never under a box.
- **`tear_volume` is dead code** with different semantics (section 1.2).

---

### 3. Golden design

No golden goes through Rapier, `world.dent` or `stepBlasts`. The latter's `share` and `room()` read `performance.now()`. Each job is built directly and stepped by a count budget to its end. Writes are applied between calls as `stepBlasts` does: `writeBricks(writes, null, null, true)`, then `plastic.refresh`. Each job is run again at a second budget (dent 32,000 and 4,096; crush 32,000 and 9,000; tear 8 and 1; flatten 32,000 and 2,000; berm 6,000 and 1e9), and the script throws if anything differs. So the golden holds the end state, and the port may choose its own budgets. The trace at the oracle's own budget is kept for `travel()` and for the berm's call-by-call counts.

Bodies are built by recipe, brick by brick (`replaceBrick` in the script, `replace_brick_cells` in Rust), so the port needs no scene loader:
- `block`: solid steel, 96³ (dent.test's block).
- `box`: a steel shell 2 cells thick, 128 × 64 × 160 (plastic.test's box).
- `cab`: 96 × 64 × 128. Aluminium roof at y ≥ 62, steel shell, a steel floor at y < 5, an engine block (x 32-64, y < 29, z 92-120), and a glass pane (z 84-86, y ≥ 34).

The ground is a stub `ImprintGround` (`{origin, columnAt}`) over 16 real `VoxelObject` columns of 64 × 96 × 64. They sit at x and z in [−64, 192) ground voxels, so voxel coordinates go negative. Layers: snow over soil (y < 40) over stone (y < 16), with the top at `50 + ((gx >> 4) & 3) + (((gz + 8) >> 5) & 1)`. Column (2, −1) is stone to its top. The origin is (−0.64, −0.40, −0.64).

Bricks are hashed with FNV-1a 64 over each brick's 4,096 cells, or `u<m>` for a uniform brick (as `dump_felling.mjs`). Each body after a job also gets `faces`: along 9 × 3 lines across the blow's axis, the first cell with matter counted from the side the blow comes from. These are readable probes that give a first failing assertion.

| Section | Cases | Dumped | Until |
|---|---|---|---|
| `scalars` | `dentSize` over 19 energies × 8 masses; `breakReach`, `crashMarks` over the energies; `crashRestitution` over 14 speeds | `[depth, radius, zone]`, reach, `[ground, dent]`, e | pure |
| `math` | 300 samples each of `Math.pow(f32, 1.5)`, `x ** 2`, `Math.atan2`, `Math.cbrt`, `Math.exp`, `Math.hypot` (2 and 3 arguments) | inputs and V8's result | pure |
| `planeAt` | 64 tilted planes | inputs and result | pure |
| `bodies` | the 3 recipes | dims, count, bricks | built |
| `nets` | `PlasticNet.fill` of the 3 bodies; `plane` for 4 axes or tilts × 4 energies (2-150 kJ) × {all, a 2-column mask} × 3 bodies (96 blows) | fill (f32), depth (cells) | built |
| `dents` | `straight` (dent.test: block, (0.48, 0.48, 0.96), −z, {0.2, 0.4, 0.5}); `oblique` (block, a non-integer point, push (0.3, −0.25, −1), `dentSize(146 kJ)`); `side` (the box's −x face, push (1, 0.1, 0.05), `dentSize(40 kJ)`) | trace `[writes, changed, 0]`, changed, count, faces, bricks | done |
| `crushes` | `post` (plastic.test: the box, a post's footprint, 40 kJ); `solid` (the block: `DentJob` fallback); `ground` (box, no footprint, oblique, 25 kJ); `from-under` (cab, blow along +y from below, 30 kJ); `obstacle` (cab against a 32 × 64 × 32 concrete post 0.7 cm into its face: `readSurface`, `shapeAt`, `SPREAD`); `rotated` (cab at (1, 0.2, −0.5) turned 0.3 rad about y, footprint corners `toWorld`'d then `toLocal`'d) | given point, push, foot, frames, obstacle bricks; trace `[writes, changed, travel]`; solid, changed, lost, folded, depth, axis, cols, range, travel, lines, count, faces, bricks, the net's fill after | done |
| `tears` | `front` (box, −z, 20 m/s); `roof` (cab, near-vertical push: the `a = (1, 0, 0)` branch); `oblique` (cab's side, 30 m/s). Radius 0.35 × `dentSize.radius`, depth `dentSize.depth + 0.25`, as `vehicles.ts:1094`. | cut, pieceCells, seed, shards (≤ 96), piece bricks, count, faces, bricks | done |
| `flattens` | `tracks` (cab: brick columns pressed to the track (limit 0) and to limits 20, 33.5 and 9); `belly` (box) | `press` answers, changed, count, faces from above, bricks, `flatAt` on a 5 × 7 voxel grid | done |
| `ploughs` | `along` (a box along +z at 8 m/s across two column seams); `fast` (20 m/s: the narrowed furrow); `fall` (horizontal speed < 0.2: `fx = fz = 0`, pushed out of the footprint); `turned` (yaw 30° × roll 10°, moving diagonally); `two` (a wing-like box and a box over the stone column, in one call: budget shares, `underAny`). 10 calls each, budget 2,000, boxes moved by `v/60` a call. `fast` leaves the 2.56 m ground after 6 calls: its last 4 carve nothing (a box over no ground ploughs nothing); the others carve in all 10. | per call: centres, carved, laid, thrown, bricks, packed, kg, boxes, and the throws as `[throws, cells, FNV-1a]` over each throw's column (i, j) and entries as Int32 then its centre as Float64; the bricks changed from the ground before | done |
| `berms` | `sphere` ([40, 54, 60] r 30, 6,000 cells); `shaped` (r 45, along (1, 0, 0.5), stretch 1.6, flat 0.6, rough 8, `way` 0.6 · along: the ring leaves the ground, 5,889 lost); `edge` (a sphere at x = −40, z = 170: lost on two sides) | trace `[bricks, laid, lost]`, laid, lost, box, most, the bricks changed | done |

Run time is about 7 s. The output is 313 KB, written to `crates/tp-physics/tests/data/crash/crash-golden.json`.

**Proof of determinism.** The script was run twice from the worktree root and the two outputs compared with `cmp`: IDENTICAL. `git -C test-voxel-engine status --porcelain` was empty before and after: nothing was written to the oracle.

**Later goldens** (not written now):
- **The real car** (with step 12): `test-crash`'s `car-body` crushed against the `wall`'s bounds and shaped by `big-rock`. Built through `loadScene` + `buildWorld`, with no physics. Its first assertion is the car's bricks before the crush, which tests the port's prefab builder before any crash code. It goes in `crates/tp-world/tests/crash_car_oracle.rs`, skipped without the oracle's scenes.
- **Breaking a vehicle's glass** (step 11): `breakBrittle(cab, point, 1.5 · radius, ..., holds = true, most)` with the cab's brittle index. It needs a fixed `this.seed + this.tick` for its `random`; only the shards depend on it, and the shards could be left out.
- **The order of jobs in a tick** (a dent waits for its body's glass, a tear waits until its body is no longer `denting`, a berm takes half its work in a dented tick). `stepBlasts` cannot dump it without the wall clock. Test it in Rust as an ordering property of the port's count-budgeted queue (step 5).

---

### 4. The test file and its first failures

`crates/tp-physics/tests/crash_oracle.rs` has 13 tests, all `#[ignore = "until step N: ..."]`. It compiles against today's API (`cargo test --release -p tp-physics --test crash_oracle --no-run`). Command:
`cargo test --release -p tp-physics --test crash_oracle -- --ignored --test-threads=1`
Result: 5 passed, 8 failed.

| Test | Step | Today | First failing assertion |
|---|---|---|---|
| `bodies_and_ground_rebuilt_as_the_oracles` | 2 | **live** (passes) | Bodies and ground rebuilt to the bit; palette indices are the same. |
| `dent_size_as_the_oracles` | 1 | fails | `130 problem(s): depth of 550000 J into 1300 kg: 1 m (oracle) against 1.0488088481701516 (port)` |
| `break_reach_as_the_oracles` | 1 | fails | `19 problem(s): reach of 0 J: 0.15 m (oracle) against 0.12 (port)` |
| `crash_marks_and_restitution_as_the_oracles` | 1 | fails | `marks of 32000 J: [0.3809762524723679,0.17461411571650196] (oracle) against [0.3809762524723678, 0.17461411571650193] (port)` |
| `js_math_as_rusts` | 1 | fails | `pow15: 31 of 300 differ`, `atan2: 58 of 300`, `cbrt: 70 of 300`, `exp: 36 of 300`. `x ** 2` against `x*x` and `Math.hypot` against `tp_math::hypot2/3` all match. |
| `plastic_nets_as_the_oracles` | 3 | passes (shape only) | Missing `plane_at`, `PlasticNet`. |
| `dents_as_the_oracles` | 2 | fails | `straight: 851840 cells after (oracle, 32896 changed) against 884736 (port, 0 moved)` |
| `crushes_as_the_oracles` | 3 and 4 | fails | `post: line (7, 10): face 0 cells in (oracle) against 2 (port) (the oracle's plane 92.6 cells in)`: the port moves matter outside the post's footprint. Its count matches (150,080). |
| `a_head_on_crash_dents_the_front_as_world_rs_asks` | 5 | fails | `world.rs's push moves 0 cells, the front at (64, 32) 0 cells in; the oracle's push (-z) from the same point moves 13148, the front 29 in` |
| `tears_as_the_oracles` | 6 | fails | `front: 134294 cells after (oracle: 4752 cut, 11034 torn off) against 142110 (port: 7970 removed)` |
| `flattens_as_the_oracles` | 7 | passes (shape only) | Missing `FlattenJob`. |
| `ploughs_as_the_oracles` | 8 | passes (shape and `laid + thrown = carved`) | Missing `plough_ground`; `plough_furrow_in_volume` has no comparable input. |
| `berms_as_the_oracles` | 9 | passes (shape only) | Missing `BermJob`. |

---

### 5. Port plan for this module

**Shape of the code.** Ordered by dependency, smallest first where the dependencies allow: `TearJob`'s code (step 6, ~150 lines) needs only step 1's `js_atan2` and can land any time after it, while its queue waits for step 5. Step 3 can be split into 3a (`plane_at`, `PlasticNet`: test `plastic_nets_as_the_oracles`) and 3b (`CrushJob`: test `crushes_as_the_oracles`). Each step lands with its golden test un-ignored. New code goes into new files that mirror the oracle's: `crates/tp-physics/src/dent.rs`, `plastic.rs`, `tear.rs`, `plough.rs` and `berm.rs`. `crash.rs` keeps the bench's wrappers until their callers move, then shrinks to re-exports.

**The job interface.** Every job takes a `&mut SparseVolume` (or a ground trait) and returns brick writes `Vec<(BrickKey, Box<[u8; 4096]>)>`, so tp-physics stays OS-agnostic and the world decides how to write. Frames (`toLocal`, `toWorld`) come in as an `ObjectFrame { position: DVec3, rotation: DQuat }`. Its rotation must use the oracle's `rotate` arithmetic (`math.ts:57-75`), added as `tp_math::rotate_js`.

**Shared files.**
- `crates/tp-physics/src/lib.rs`: exports. Every step touches it; keep the edits to `pub mod` lines and `pub use` blocks.
- `crates/tp-world/src/world.rs`: steps 5, 6, 8 and 9.
- `crates/tp-physics/src/vehicles.rs`: steps 1 (two one-line math changes), 5 (`CrashEvent`), 7 and 10. Owned by the vehicles session.
- `crates/tp-physics/src/imprint.rs`: step 8 needs its `Cells` and `ImprintGround`. Owned by the prints session.
- `tools/tp-bench/src/crash.rs`: steps 5 and 8.
- `crates/tp-math`: step 1.

**Step 0: golden and ignored tests.** Done on this branch:
- `tools/oracle/dump_crash.mjs`
- `crates/tp-physics/tests/data/crash/crash-golden.json`
- `crates/tp-physics/tests/crash_oracle.rs`

**Step 1: scalars and V8 math** (small; the math is the plan's step 0).
- `tp-math`:
  - Add `js_cbrt`, `js_exp`, `js_atan2` and `js_pow`. V8 is believed to implement all four in `base/ieee754.cc` as fdlibm ports; confirm each against V8's source before porting (this is recall, not checked). The 300 samples of each in the golden are the acceptance check. (Done by the plan's step 0: `js_exp` and `js_atan2` are `libm`'s, checked; `js_cbrt` and `js_pow` fdlibm ports.)
  - Move `js_round` from `crates/tp-scene/src/models/gltf.rs:45` to `tp_math`, keeping a re-export at the old path.
- `crash.rs`:
  - Add `pub struct DentSize { depth, radius, zone }` and `dent_size(energy, mass)`.
  - Fix `break_reach` (B1).
  - Keep `campbell_crush_depth` for the bench.
- `vehicles.rs`: `crash_marks` uses `js_cbrt` and `crash_restitution` uses `js_exp`. These are one-line edits in a file the vehicles session owns; coordinate them.
- Tests: `dent_size`, `break_reach`, `crash_marks_and_restitution`, `js_math`. Rewrite `dent_size_as_the_oracles` to call `dent_size` (today it calls the port's analogue).
- Bench: no bound moves.

**Step 2: `DentJob`** (`crates/tp-physics/src/dent.rs`, ~200 lines).
- Port it line for line: bricks listed nearest first, the `orig` map, the uniform-brick skip, the 4³ blocks, `Math.round` → `js_round` (negative shifts), `Math.hypot` → `tp_math::hypot3` (matches V8 on 300 samples).
- `step(&mut self, vol: &SparseVolume, budget) -> Vec<BrickWrite>`, reading `before()` as the oracle does.
- Tests: `dents_as_the_oracles` (compare `faces`, `count`, `changed`, `bricks`, trace), and `bodies_and_ground_rebuilt`.
- Bench: none (not wired yet).

**Step 3: `PlasticNet`, `planeAt`, `CrushJob` without the obstacle's shape** (`plastic.rs`, ~550 lines).
- `fill: Vec<f32>`, refreshed by brick keys. `plane()` with `js_pow(f, 1.5)`.
- `CrushJob`: `prepare` (the footprint through `ObjectFrame::to_local` of the 8 corners), `step` (lines, window, `fold`, `landed`, packing), `travel()`, and the solid fallback to `DentJob`.
- The scratch lines become fields of the job, or thread-local; never shared across threads (invariant 13).
- Tests: `plastic_nets`, and `crushes` cases `post`, `solid`, `ground`, `from-under` and `rotated`.
- Risk: `rotated` depends on the `toLocal` arithmetic; a last-bit difference matters only at exact cell boundaries.

**Step 4: the obstacle's shape** (`readSurface`, `shapeAt`, chamfer, `SPREAD`).
- Takes the obstacle's `&SparseVolume` and `ObjectFrame`. `surface: Vec<f32>`.
- Test: `crushes` case `obstacle`.

**Step 5: world wiring of dents and crushes** (`world.rs`, shared; the `CrashEvent` from `vehicles.rs`).
- Replace stage 9's synchronous `crush_volume_plastic` with `VoxelWorld::dent(id, point, push, energy, foot, obstacle)`:
  - A `dents: VecDeque<CrashJob>` (an enum of Dent, Crush and Flatten).
  - One job a step, `DENT_CELLS` = 32,000 a call, a count budget and nothing else (see the open question on `share`).
  - Writes through an object write path with `holds` (no island search).
  - Then `PlasticNet::refresh`, and the body's `denting` flag.
- Build a `PlasticNet` per vehicle at `spawn_vehicle` (`world.rs:786`).
- Fix B2 (the push: the ground's normal, or `−(v_before − v_other)/|…|`) and B3 (the point: the vehicle session's contact point). Until the vehicles session gives `other` and a contact point, use the event's point and a footprint of `None` (the ground's: every column).
- Energy `½Mv²·(1 − e²)`, with the soft-matter factor. Dent a ductile obstacle with `−push`.
- Remove the unconditional plough (B5).
- Decide how a dented body's colliders follow its cells: the oracle keeps them while `denting`, then rebuilds a chunk a step; the port never rebuilds.
- `crush_volume_plastic` loses its last world caller.
- Tests: `a_head_on_crash_dents_the_front_as_world_rs_asks` (rewritten to run through `VoxelWorld::dent` in `crates/tp-world/tests`), plus an ordering test of the queue.
- Bench:
  - `tools/tp-bench/src/crash.rs` still calls `crush_volume_plastic` directly. Its bounds `crush_depth_m > 0.05` and `voxels_moved > 0` hold until the function is removed. When it goes, replace them by a `CrushJob` on the bench's car with `lost == 0` and `changed > 0`.
  - The world run asserts nothing (it prints the peak speed); after this step print `crushes`, `dentCells` and `crushLost`.
  - `load` (8 vehicles circling at 14 and 18 m, `tools/tp-bench/src/load.rs:104-124`) only warns (`rhythm ≥ 0.99`, `p99 ≤ 12 ms`; always exits 0). A collision today is one synchronous crush, a spike in that step. After this step it is 32,000 cells a step over several steps. p99 can move either way: measure A-B-A-B (invariant 11).

**Step 6: `TearJob` and the tear queue** (`tear.rs`, ~150 lines; `world.rs`).
- The rim uses `js_atan2` (58 of 300 samples differ in `f64::atan2`).
- A tear queue runs after its body's dent (`denting` false) and is skipped for a solid crush. `TEAR_BRICKS` 8 a step.
- Shards go to `DebrisField::spawn`. The piece becomes a fragment, through the port's fragment path or a new `make_piece` from bricks.
- Delete `tear_volume`.
- Test: `tears_as_the_oracles`.

**Step 7: `FlattenJob` and the tank's overrun** (`plastic.rs`; `vehicles.rs` `overrun`/`pressOver`, owned by the vehicles session).
- `flatAt` in f32 arithmetic (`solid` and `limit` are `Float32Array`).
- `RUN_OVER` 5, `v.under`, the road wheels riding on `flatAt`.
- Test: `flattens_as_the_oracles`.
- Bench: none; `load` has no tank.

**Step 8: `ploughGround`** (`plough.rs`, ~350 lines).
- Built on the prints session's `Cells` and `ImprintGround` (`imprint.rs`): wait for them, or agree on the trait first.
- `VoxelWorld::plough(boxes) -> PloughResult { carved, laid, thrown, bricks, boxes, kg, packed }` with `PLOUGH_CELLS` 2,000 a step. Every column written goes through `mark_written` (invariant 12). Then the water's ground is read again.
- The hull's boxes and the hull's braking by the mass it carved (`vehicles.ts:954-975`) are the vehicles session's.
- Delete `plough_furrow_in_volume`.
- Test: `ploughs_as_the_oracles` (rebuild the ground, plough `calls[i].centers`, compare each call).
- Bench: `tools/tp-bench/src/crash.rs`'s `furrow.cells_carved > 100` and `furrow.berm_cells_raised > 0` must be rewritten to `ploughGround` on the bench's snow bed (`carved > 100`, `laid > 0`, `laid + thrown == carved`). The Bekker stamp bound (`stamp_res.cells_changed > 20`) is the prints session's.
- `load`: its vehicles drive on wheels over flat ground and their hulls rarely touch, so little change is expected; measure.

**Step 9: `BermJob`, the blast's berm, and the crash's ground crater** (`berm.rs`, ~200 lines; `world.rs` `explode`; `terrain_stream.rs` `fit_up` for `fitting`).
- On `tp_scene::craters::Craters`.
- The crash's ground crater goes through `explode` with a shaped crater: `CRASH_ENERGY`, `loose 0.3`, `berm 0.7`, `crashMarks.ground`, the slant's `stretch`, the foot.
- Coordinate with whoever owns the blast's leftovers (CAPTAINS_LOG: "Left of it: the berm").
- Test: `berms_as_the_oracles`.

**Step 10: the body follows its crush** (`goOn`, `travel`, `pushWheels`, `boxesIn`, `unmount`, the rebound).
- In `vehicles.rs` and `world.rs`, with Rapier, so no golden. Judge it by a bench scenario measuring the gap between the car and the wall after a crash at 8, 15 and 25 m/s. The oracle's crash bench reports that gap to the obstacle: 16, 58 and 129 cm before `goOn` existed (`vehicles.ts:1081-1082`).

**Step 11 (a separate plan): the vehicle's glass breaking.**
- `breakLater`, `breakBrittle`, `indexBrittle`, `keepBrittle`, `grainOf`, `fibre`; `BREAK_TICK`.
- It also consumes the `BrittleBreakEvent`s that `world.rs:2376` drops today.
- `crashDebris` (visual) goes with it.

**Step 12: the real car golden.** `test-crash`'s `car-body` in `crates/tp-world/tests/crash_car_oracle.rs` (section 3, later goldens).

**Risks, summed up**

The `crash` gate (`tools/tp-bench/src/crash.rs`) asserts only five bounds:
- `crush.crush_depth_m > 0.05`
- `crush.voxels_moved > 0`
- `furrow.cells_carved > 100`
- `furrow.berm_cells_raised > 0`
- `stamp_res.cells_changed > 20`

All of them come from direct calls of the free functions, and its world run asserts nothing. Step 5 moves none of the first two until `crush_volume_plastic` is deleted; step 8 replaces the two furrow bounds. `load` cannot fail (it warns); only its p99 line can move, at steps 5 and 8.

---

### 6. Open questions

1. **The tick budget** (`share`, `room()`). The oracle sizes its jobs by the wall time the step left (`voxel-world.ts:3647-3648`). That conflicts with invariant 10 (identical local and server steps) and with reproducible goldens. Proposal: a count budget only (`share = 1`), recorded as a deliberate divergence. Yohan's call.
2. **V8's `Math.pow`, `cbrt`, `exp` and `atan2`.** Confirm against V8's source (`base/ieee754.cc`) that each is an fdlibm port before writing its `js_` twin; the claim is from memory. The 300 samples of each in the golden check whichever port is written. Step 0's golden (`js-math.bin`) already shows `libm`'s `exp` and `atan2` to be V8's on its sample, its `cbrt` and `pow` not.
3. **The prefab builder.** Whether the port builds `test-crash`'s `car-body` (a CSG `voxel-object` prefab) as the oracle does is unverified; it decides step 12.
4. **Colliders of a dented rigid body.** The port has no rebuild path; it is needed by step 5 and by the oracle's `goOn` (its contacts return once the new boxes are out of the obstacle).
5. **The contact point and `other`** come from the vehicles session (`blow`). Until they land, step 5 can only fix the sign (B2), not the point (B3).
6. **`crush_volume_plastic`'s unit test** in `crash.rs:311-342` asserts its own behaviour (glass shattered). It goes with the function.

## Granular matter (`granular.rs`, `loose.rs` against `granular.ts`)

Oracle: `C:\Development\Projects\test-voxel-engine` at 5accab5, `src/engine/physics/granular.ts` (2,153 lines; compiled `.js` beside
it), its callers in `src/engine/world/voxel-world.ts` and `src/adapters/rapier/physics-world.ts`. Port: this worktree (23f99ed, plus
efd4d90), `crates/tp-physics/src/granular.rs` (808 lines), `crates/tp-world/src/loose.rs` (309), `crates/tp-world/src/world.rs`.

### 0. In short

- **The port's relaxation is not wired.** `Granular::relax_volume` and `Granular::wake_cell` (granular.rs:195, 286) have no caller
  outside granular.rs's own unit test (granular.rs:743, 750); nothing in `tp-world`, `tp-app` or `tools/` calls them. The world runs
  only the flight (`step_grains`, world.rs:2491) and the deposits (world.rs:2496-2531). Sand, snow and gravel never slump, soil and grass
  never crumble, nothing ever collapses. Every "differs" below about the relaxation is about dead code. Wiring it is the plan's
  largest step, and the one that can move the `load` and `collapse` gates.
- `relax_volume` is not the oracle's `check`, even as dead code. It counts every drop one voxel short, it moves one hop per pass where
  the oracle follows the slope (up to 32 hops) within a check, it pours from any hop, it never clumps a falling column, it has no
  crumble, no zones, no urgent queue and no settling deadline. Two of these are demonstrated faults (section 2).
- Demonstrated faults outside the relaxation: a grain spawned at the grain cap loses its cells; the heap laid in a static object
  (`deposit_into_volume`) puts cells over nothing; the world counts that heap's cells as laid whatever it laid, and lays a mixed grain
  as its first cell's matter.
- The tables (`GranularTable`) match the oracle's for every palette entry, the repose slopes to the bit (`tables_as_the_oracles`
  passes).
- The oracle's own result depends on the wall clock. A pass cut by its 4 ms (`RELAX_MS`) changes the order of checks across passes and
  keeps cells queued, which keeps the zones open (a pass that empties the queues with nothing in flight closes every zone, so the
  relaxation stops). With a clock that ticks 0.01 ms per read, the same dump moves 2,724 cells instead of 3,882 in the sand pit
  (section 4.4). The goldens freeze the clock, which gives an infinitely fast machine's result. The port should take that as its
  reference (count budgets only). That is a question for the owner (section 7, Q4).
- The port's terrain columns, built from the goldens' scenes, are the oracle's brick for brick as generated and after a dig
  (`terrain_relaxations_as_the_oracles` fails at rest only): a world-level golden can be compared as soon as the relaxation is wired.

### 1. Function by function

Status: **same**, **differs** (ported, not the oracle's), **simplified** (a part of it), **missing**, **port-only**. Line numbers
are `granular.ts:<line>` for the oracle (`gt:`), `granular.rs:<line>` (`gr:`), `world.rs:<line>` (`w:`), `loose.rs:<line>` (`l:`)
for the port.

#### 1.1 Constants and tables

| Oracle | Value | Port | Value | Status | Notes |
| --- | --- | --- | --- | --- | --- |
| `BASE` gt:125 | 8 | `REPOSE_BASE` gr:19 | 8 | same | the baseline; but see the drop count, 1.4 |
| `POUR` gt:127 | 4 | `POUR_DROP` gr:21 | 4 | differs | oracle: pours only at the first hop if it is at k = 1 (gt:862); port: any hop's drop (gr:411) |
| `MAX_DROP` gt:128 | 24 | `MAX_DROP` gr:23 | 24 | same | |
| `CHECKS` gt:130 | 6000 | `RELAX_CHECKS` gr:25 | 6000 | differs | oracle counts checks of cells that may move (queued after `mayMove`); port counts every woken cell, air and steel included (gr:323) |
| `RELAX_MS` gt:132 | 4 ms | none | | missing (wanted) | wall clock: must not be ported (section 4.4) |
| `COLLECT_MS` gt:137 | 3 ms | none | | missing (wanted) | same |
| `MAX_CLUMP` gt:139 | 27 | `MAX_CLUMP` gr:29 | 27 | differs | unused in the port |
| `CRUMBLE_REGION` gt:141 | 256 | none | | missing | |
| `COLLAPSE_REGION`, `COLLAPSE_DEPTH` gt:143-144 | 4096, 256 | none | | missing | |
| `RUBBLE_LIMIT` gt:146 | 512 | none | | missing | (`collapse`'s floor, not `RUBBLE_VOXELS`) |
| `ZONE_MARGIN` gt:148 | 24 | none | | missing | |
| `MAX_GRAINS` gt:150 | 6000 | `MAX_GRAINS` gr:27 | 6000 | differs | at the cap the oracle lands the grain at once (gt:1534-1540), the port drops it (fault 2.3) |
| `DEPOSIT_CELLS` gt:154 | 1000 | `DEPOSIT_CELLS` gr:31 | 1000 | differs | oracle: cells laid a step, a grain partly (at least 256 at once, gt:1670); port: whole grains until 1000 is passed (gr:482, 529) |
| `MARCHES` gt:158 | 6000 | none | | missing | the port casts a ray per grain per step |
| `HEAP` gt:162-164 | 5 x 5 x 6, lowest then nearest | `heap_foot` l:83 | 5 x 5 (stable sort) | same (terrain) | the static-object heap `deposit_into_volume` gr:561 is another shape (fault 2.4) |
| `SPILL_R`, `SPILL_D` gt:168-172 | 14 radii, 26 dirs | l:179-193 | same | same | |
| `PIECE_FOOT` gt:174-180 | k x k nearest first, k ≤ 16 | none | | missing | |
| `REPOSE` gt:183, 202 | f32 of `Math.tan(deg π/180)` | `repose` gr:44, 79 | f32 of `f64::tan` | same on the palette | sand 0.67450851, gravel 0.78128564, snow 0.83909965, to the bit (test). `tp_math::js_tan` (= `libm::tan`, step 0 of the physics plan) should replace `f64::tan` (Rust's own differs from V8 on some angles, `js_math_oracle.rs`) |
| `OVERHANG`, `SPAN` gt:189-190 | soil, grass 4 / 120; stone, limestone 96 / 800 | gr:46-48 | same | same | |
| `LOOSE` gt:192 | stone, limestone → gravel; grass → soil | gr:50, 87-92 | same | same | the port also keeps `has_loose` gr:52 (port-only, for `blastLoose`) |
| `PIECE`, `KEPT` gt:194-195 | soil, grass 3; stone, limestone 4 (kept as themselves) | gr:54-56 | same | same | |
| `SOFT` gt:197 | soil, grass | `soft` gr:58 | same | same | |
| `MOVES` gt:199 | `REPOSE > 0 || OVERHANG > 0`: soil, sand, stone, snow, grass, limestone, gravel | `moves` gr:60 | same | same | |
| `isGranular`, `fallsWhole` gt:184-186 | | gr:105, 111 | | same | |
| `pieceSide` gt:223 | `min(8, max(base, round(cbrt(n / 300))))` | none | | missing | needs `js_cbrt` (step 0 of the physics plan) and `js_round` |
| `ballistic` gt:217 | `4.905 t²`, t = steps / 60 | gr:152 | `0.5 · 9.81 · t · t`, t = steps · dt | differs (last bit) | `0.5 * 9.81` is `4.905` exactly, but `n * (1/60)` is not `n / 60`: positions differ in the last bit (Invariant #14) |
| world's `granular_table` | | w:158, 238 | | port-only | a second copy of `granular.table`, never read |

#### 1.2 Spaces (what the sand reads and writes)

| Oracle | Port | Status | What differs |
| --- | --- | --- | --- |
| `Space` interface gt:54-62 | none (`relax_volume` takes a `SparseVolume` and an `obstacle_at` closure, gr:286-298) | missing | the oracle's checks read through `get` (all matter: 255 for unknown or another object), `matter` (the space's own), `set` (false where it cannot write), `key`/`decode`, `world` |
| `TerrainSpace` gt:241-422: columns in terrain voxels across borders, bedrock under `floor`, an unloaded column 255, static objects over a column read as 255 (`statics`, from the static index), the last brick kept (`own`, `caching`), `set` growing a column up (`fitUp`) and leaving a non-sliding cell unqueued (`quiet`) | none | missing | the port has `TerrainStream` columns but nothing reads them as one space |
| `TerrainSpace.emptyBrick` gt:368 | none | missing | the march's skip of empty bricks |
| `ObjectSpace` gt:426-454: an upright static object, outside its block the world (`solidAt`, itself excepted) | `relax_volume(Some(id), …)` | differs | the port reads nothing outside the volume (x, z out of bounds block a move; `y == 0` holds a grain, gr:332) |
| `frame` gt:226, `staticIndex`/`keepIndex` gt:1108-1220, `staticCell` gt:1231 | `StaticMatter` (`static_matter.rs`) and its cursor | differs | a 50 cm 2D hash of static objects with a widened box each; the port's `StaticMatter` is its own index (4 m grid) |
| `solidXYZ`/`solidAt` gt:1240, 1278 | `StaticCursor::ray`/`prepare` (in `step_grains`), `TerrainGround::solid` l:126 | differs | the oracle reads static objects standing on a loaded column as the terrain (`true`) |
| `holderXYZ` gt:1249 (session 86) | world.rs's probe (w:2501-2505: a ray 3 cm down from 5 mm above) | simplified | per grain, not per heap cell; see 1.7 |
| `cached` gt:2073 | none | missing (perf) | |

#### 1.3 The queue: marks, zones, collection, passes

| Oracle | Port | Status | What differs |
| --- | --- | --- | --- |
| `VoxelObject.setVoxel` voxel-world.ts:894-896: every write of a STATIC object (columns too) pushes the cell to `o.edited`; granular matter written sets `granularMatter` | none (`TerrainStream::mark_written` notes columns for the static matter and the water, not cells) | missing | the relaxation's input: every write of static matter, by commands, the relaxation itself, deposits |
| `outside` gt:667-692: each object's box of the edits made since the last step's end (`editedMark`) opens a zone (16³ cells, `ZONE_MARGIN` 24) | none | missing | |
| `zone` gt:644, `zones` gt:479, 525 | none | missing | a deposit opens its own (8, gt:1927, 2016) |
| `collect` gt:696-757: the 15 neighbours of each edited cell (cross of 5 on 3 layers) marked, a cursor per object, `COLLECT_MS` | `wake_cell` gr:195 | differs | port: a 3 x 4 x 3 box (dy -1..2), 36 cells, queued raw |
| `mark`, `markBrick`, `flushMarks` gt:556-623 | none | missing | per brick, sorted at the flush (the order of a scan of the brick): **this order is the order of the checks**, so it decides results |
| `mayMove`/`mayMoveOn` gt:627-636 | none | missing | sand: nothing under, or nothing above, or free on three sides; cohesive: nothing under, or a needle |
| `urgent` gt:471, `active` gt:469 (insertion-ordered `Set`s per space) | `active_cells` Vec + `queued_set` gr:168-169 | differs | cells with nothing under them go first (`urgent`) |
| `activate` gt:637 | none | missing (unused in the oracle's own code too) | |
| `relax` gt:1081-1106: urgent then active, `CHECKS` and `RELAX_MS` a pass, spaces of objects gone or read by a fracture skipped | `relax_volume` gr:286 | differs | |
| `advance` gt:2098-2113: relaxation every other step (30 Hz), settling deadlines kept 10 s, **zones closed once collected, nothing in flight, nothing queued** | none | missing | the zone closing makes the oracle's relaxation stop after a pass or two when nothing flies (golden `relaxations` without flight rest at step 4) |
| `holdsGranular` gt:760-780 | none | missing | skips objects without MOVES matter |
| `busy` gt:541 | none | missing | |
| `editedObjects` gt:657 | none | missing (perf) | |

#### 1.4 The check: sand, crumble, collapse

| Oracle | Port | Status | What differs |
| --- | --- | --- | --- |
| `drop` gt:782: empty cells from the grain's own level down to matter, -1 if the level is solid | inline gr:383-389 | **differs, fault 2.1** | port counts from the level under the grain: one less against the same thresholds |
| `slide` gt:790-813: four directions turned by `(7x + 13z + pass) & 3`; target the first k with D ≥ 2; unstable if D_1 ≥ 2, D_2 ≥ 3, D_4 ≥ 4 or D_8 > 8 tan; stops at the first k that decides; best = deepest target | gr:356-407 | differs | fixed order +x, -x, +z, -z; the port's best compares a direction's `max(d_1, d_8)` against the kept direction's drop (gr:402-403: `score > b.2`, `b.2` is `slide_drop`), two different quantities (golden `two-ways`) |
| `check` gt:830-875, sand: nothing under → the column of granular cells above falls with it as one grain (≤ 27, its matters, raised (n-1)·5 mm); free above or on three sides; walled by more than one side past a deadline → stays; slide, then follow the slope (≤ 32 hops) within the check, pour only at a first hop of k = 1 deeper than 4, at 0.2 m/s; write the end cell, restore the start if it cannot | gr:327-430 | **differs** | one cell falls alone (golden `floating-column-30`: 3 grains against 1 of 27); buried grains never move (`buried-free`); one hop a pass (`cascade`: (33, 28) against (43, 8)); pours from any hop at 0.25 m/s (`pour-after-hop`, `cliff7-pour`); writes the target without checking it (gr:424) |
| `sides` gt:1008 | none | missing | |
| `calm`, `calmed` gt:815-825 (`ExplodeCommand.settle`, voxel-world.ts:3540) | none (`Command::Explode` has no `settle`) | missing | |
| `crumble` gt:880-950: a needle pushed off its stub at 0.4 m/s up and 0.01·40 m/s sideways; a cell not `held` takes the unheld cells of its layer (≤ 256) and the unheld cells above each (≤ 27), in blocks of `pieceSide` (4 x 4 columns without a piece), each block one grain of `KEPT` (pieces) or `LOOSE` matter; an object resting on a support never crumbles | none | missing | |
| `held` gt:1012-1059 (four directions walked together, each dropped when it cannot decide), `holding` gt:1064-1079 (the cells between a cell and its supports leave the queues) | none | missing | |
| `collapse` gt:956-1006 (terrain only: `instanceof TerrainSpace`): a region at its cap grows to 4096 columns, takes the cohesive matter above (a held test one layer in 4, ≤ 256), all thrown at once in pieces when more than 512 cells | none | missing | golden `grass-roof-collapse`: 98,542 cells |

#### 1.5 Matter thrown: scatter, clods, rubble, launch

| Oracle | Port | Status | What differs |
| --- | --- | --- | --- |
| `spawn` gt:1528-1547: at the cap, straight down to matter (≤ 4 m) and `deposit` at once | `spawn_grain` gr:209, `spawn_cells` gr:258 | **differs, fault 2.3** | the port returns: the cells are gone |
| `scatter` gt:1553-1563: granular entries leaving an object as grains, in clumps of `ceil(n / room)` (≤ 27); the rest returned. Called by `splitDisconnected` for every detached part (voxel-world.ts:5196, 5278) | none | missing | the port makes sand parts rigid bodies, flying chunks or rubble |
| `clods` gt:1501-1525: soft entries (soil, grass) in pieces of `pieceSide(PIECE or 3, n)` (grown while the grains have no room), each launched with its parent's velocity and the blast's push, matter `KEPT`; never a rigid body. Called first by `flushFragments` (voxel-world.ts:7204) | none | missing | a grass piece over 64 cells is a rigid body or a flying chunk in the port; one of 64 or fewer is rubble of grass (the oracle's: soil clods) |
| `rubble` gt:1570-1574: one grain carrying each cell's matter (`ms` always), seed = cells, the task's blast (voxel-world.ts:7208), and a retired fragment's matter by 64 (voxel-world.ts:7191) | w:2080-2098 | simplified | the port: one grain per matter, each at its matter's mean, at rest, no blast push; under `grains + 4 < MAX_GRAINS` (oracle: `grains < MAX_GRAINS`); only for islands of a damaged static object; no `retire` |
| `launch` gt:1576-1586: the mean of the cells' centres (summed in order, + 0.5), `throwGrain` | `LooseThrow::column` l:40 does it for `blastLoose` | simplified | |
| `throwGrain` gt:1589-1611 | `throw_grain` gr:218 | same | to the bit (Session 14 golden) |
| `blastLoose` voxel-world.ts:4840-4890 | `LooseThrow` l:20-80 | differs (out of scope) | the oracle's by object (`launch`, mixed) and by block (`throwGrain` with a piece side); the port's by column |

#### 1.6 Flight

| Oracle | Port | Status | What differs |
| --- | --- | --- | --- |
| `fly` gt:1645-1809: each grain's segment planned once (`plan`), nothing read until its event but the movable bodies' boxes; at the event: lost under `killY`; matter gone since → planned again (from the event's step when late); its place taken → back along its flight ≤ 30 cm; landing when falling, not under a roof and the cell under the free point at the blocked level is matter; else a bounce: horizontal speed × -0.2, a roof's rise × -0.2, or straight down from there | `step_grains` gr:465-557 | differs | one static ray per grain per step over its chord (gr:509-512); lands 5 mm short of the ray's hit (gr:513) where the oracle takes its last free 1 cm sample; lands against a wall it meets while falling (the oracle's bounce), no "straight down" move, no re-plan when matter went, no "back along the flight"; `killY` -500 m (w:2493; the oracle's: 2 m under the lowest static matter, the port has it as `self.kill_y`) |
| `plan` gt:1430, `high` gt:1392-1426 (closed form over the path's top), `pathTop` gt:1442-1470, `forgetTops` gt:1473 | none | missing | |
| `march` gt:1312-1381: 1 cm samples along each step's chord, empty terrain bricks crossed in one move, the free point never one not tested | `StaticCursor::ray` | differs | |
| `faceNormal` gt:1485 | none | missing (unused by `fly`) | |
| `askBody` gt:1615, `voxelBody` gt:1625, `movable` gt:1636, `onBody` gt:2039-2070: a grain meeting a movable rigid body (not a transient fragment) becomes its matter, a heap in its frame | none | **missing; Invariant #8 says the port does it** (granular.rs:7 says so too) | the port's grains read static matter only (`step_grains` takes a `&StaticMatter`), so a grain flies through a car or a crate |
| `due`, `rest`, `at`, `hit` gt:32-41 | `resting` gr:129 | simplified | |
| `segments`, `segment` gt:2128-2138 | `pack_segments` gr:442 | differs | edge `max(1, min(piece or 3, round(cbrt n)))` against `piece` or `cbrt n` unrounded and uncapped; end step t0 + 600 against 1e9 |
| `segmentChanges`, `gone` gt:1811, 2142 | none | missing (perf) | the port repacks every grain each snapshot |
| `serialize` gt:529 | none | missing | persistence |

#### 1.7 Deposit

| Oracle | Port | Status | What differs |
| --- | --- | --- | --- |
| `deposit` gt:1823-1958 | `deposit_on` l:201 (terrain), `deposit_into_volume` gr:561 (static objects) | same on the terrain, **differs on objects (fault 2.4)** | `deposit_on` is the oracle's to the cell (Session 14 golden); missing there: `most` (a partial deposit, the rest at rest), `waits`/`reading` (a fracture reading the object under it), `heapBody` (bodies), the zones it opens |
| `place` gt:1993-2035: per cell, the holder under it (`solidXYZ`, then `holderXYZ` for a non-streamed object) takes it, grown on its positive sides with 32 of margin; else the terrain (`quiet` for non-sliding matter); its cell into the zone box | `TerrainGround::place` l:134; w:2499-2522 for objects | differs | the port decides the holder once per grain (a ray from the landing point), so a heap across an object's edge and the terrain goes all into one; on an object it is `deposit_into_volume`, laid at the landing level and above without support; `laid += dep.count` whatever was laid (w:2517) and `dep.matters` ignored (w:2515) (fault 2.5) |
| `heapOpen` gt:1979 | `open` closure l:212 | same | |
| `reading` gt:1985 | none | missing | |

#### 1.8 Step order and budgets

**Oracle, each simulation step** (`simulation-worker.ts:421-440`): `splitDisconnected` (3 ms, `islandStep`) and `flushFragments` (clods,
decor, rubble, fragments: voxel-world.ts:7196-7210); then `PhysicsWorld.step` (physics-world.ts: Rapier, impacts, settle, poses, the
vehicles' `after` and crashes, footfalls, `mergeSettled`, then **`granular.step(dt, this)`** at physics-world.ts:1690, then the dust
(`debrisField.step`), the water, `cullFallen`, `tick++`); then the shallow water, the weather, the fire, the snow, the rules.
`granular.step` (gt:2085-2096): `outside()` (zones from the edits since the last step), then in `cached`: `fly` every step; on even
passes `collect()` and `relax()`; zones closed when all is done; `editedMark` set. Budgets: a step lays `DEPOSIT_CELLS` 1000 cells
(256 of one grain at least), plans `MARCHES` 6000 points; a pass checks `CHECKS` 6000 cells within `RELAX_MS` 4 ms, collects within
`COLLECT_MS` 3 ms; `MAX_GRAINS` 6000 in flight; a settling deadline lasts 10 s.

**Port, each step** (`VoxelWorld::step`, w:2168): 0 floating origin; 1 rules and commands (an `Explode` carves, fractures, splits the
damaged static objects' islands and throws rubble grains (w:2080), throws its loose matter (w:1759-1780)); 2 stream, static matter; 3
weather, fire; 4 machines; 5 actors; 6 vehicles; 7 Rapier; 8 poses, the fall height; 9 crashes; **10 flying chunks, then
`step_grains` and the deposits (w:2491-2534), the debris, soft bodies**; 11 water. No collection, no relaxation, no zones, no 30 Hz pass.
Budgets: `DEPOSIT_CELLS` by whole grains, `MAX_GRAINS`.

### 2. Faults in the port (demonstrated)

Each has an ignored test in `crates/tp-physics/tests/granular_oracle.rs` (`fault_*`) or a golden case; all were run once
(`-- --ignored`) and fail as stated. Faults 1 and 2 are in `relax_volume`, which nothing calls today: they matter once it is wired,
and step 3 replaces that code anyway. Faults 3 to 5 are on live paths (the world's deposits, `deposit_on`'s fall).

1. **`relax_volume` counts every drop one voxel short.** Oracle `drop` (gt:782-787) counts empty cells from the grain's own level
   (`d = 1` while `!get(y - d)`, the level itself checked first: on level ground D = 1); the port counts from `y - 1` (gr:383-389:
   `d = 0`, `while … vol.get(tx, c.y - 1 - d, tz) == 0`), then applies the oracle's thresholds (gr:397-400, `drops[1] >= 2`,
   `drops[8] > 8 tan`). So a grain on a one-voxel pedestal stays (the oracle's slides to (33, 8, 32)), and so does one whose fall over
   8 voxels is 6 (`8 tan 34° = 5.396`; the oracle's slides to (34, 19, 32)). Sand rests at 6/8 (36.9°) in the port against 5/8
   (32.0°), gravel and snow at 7/8 against 6/8. Test `fault_relax_volume_counts_the_drop_from_the_grains_level`: "pedestal: the grain
   stays at [32, 9, 32] (the oracle's slides to [33, 8, 32])", "ramp D_8 = 6: the grain stays at [32, 20, 32] (the oracle's slides to
   [34, 19, 32])". Golden cases `step1-pass*`, `gravel-step1`, `ramp-d8-6`, `ramp-d8-7-gravel`. **Fix (step 3):** port `drop`
   as the oracle's (returns -1 for a solid level, else counts from the level).
2. **`relax_volume` picks a direction by comparing two different quantities.** gr:402-404: `score = max(drops[1], drops[8])` is
   compared with `b.2`, the kept direction's `slide_drop` (the tuple is `(dx, dz, slide_drop, slide_step)`, gr:356, 404). Golden
   `two-ways` (a slot 4 deep along +x, a fall of 9 over 8 along -x): the oracle takes the deeper first hop, into the slot, (33, 17, 32);
   the port takes -x, (30, 18, 32). **Fix (step 3):** the oracle's rule, the deepest target (`depth > best.depth`), with its turned order.
3. **A grain spawned at the cap loses its cells.** gr:259-261 returns when `grains.len() >= MAX_GRAINS`; its callers have already taken
   the cells out of their volume (gr:338-339, 410-413) or count them as handled (`deposit_on`'s fall, l:283-287 through
   `TerrainGround::spawn` l:148-151, which returns `(laid, 0)`: neither laid nor lost). The oracle drops it straight down to matter and
   deposits it at once (gt:1534-1540). Test `fault_a_grain_spawned_at_the_cap_keeps_its_cells`: 6000 cells in flight after spawning
   6005. **Fix (step 6):** `spawn` returns the grain it could not keep, its caller lays it at once (the oracle's fall then `deposit`).
4. **The heap laid in a static object floats.** `deposit_into_volume` (gr:561-598), the world's path for a grain landing on a static
   object (w:2515), fills rings around the landing cell layer by layer from the landing level up, never walking a column down to its
   support. The oracle lays every grain through `deposit` (gt:1823), whose 5 x 5 columns each walk down (8 cells, 100 after a fall) to
   matter. Test `fault_deposit_into_volume_lays_nothing_in_the_air`: a grain of 20 landing at the edge of a 10-voxel step lays 8 of its
   cells over nothing ((32..33, 11, 30..33)). **Fix (step 6):** lay on objects with `deposit_on` and a `Ground` whose `place` is the
   oracle's (`holderXYZ`, then the holder grown on its positive sides).
5. **The world's deposit on a static object loses cells uncounted and lays a mixed grain as one matter.** w:2515-2517:
   `Granular::deposit_into_volume(v, c, dep.material, dep.count)` returns the cells it laid (it can lay fewer: 8 layers of rings of
   radius 3 at most, minus what is there), the world ignores it and counts `laid.laid += dep.count`; and `dep.matters` (each cell's
   matter: a blast's loose grain mixes gravel and soil) is not passed, so every cell is the first cell's matter. The oracle lays each
   cell's own matter (gt:1921, `g.ms[g.n - left]`), counts what it laid (gt:1928), and stacks or lets fall the rest (gt:1934-1954).
   Test `fault_deposit_into_volume_lays_the_whole_grain`: a grain of 20 landing at the bottom of a 1-cell shaft lays 8 ("8 of 20 cells
   laid; the world counts 20"). The matters part is shown by the lines only. **Fix (step 6):** the same as 4.

### 3. Differs, not demonstrated as faults

- `relax_volume` (all of it, section 1.4): no clump, no buried rule, one hop a pass, pours from any hop at 0.25 m/s against 0.2, no
  turned order, writes its target without a check (gr:424: a target out of the volume is a lost cell), its queue holds air and steel.
  `ObjectSpace` outside the block is the world; the port's `y == 0` holds, and x and z out of bounds block.
- Flight (1.6): a ray per step against the oracle's planned 1 cm march; landing 5 mm short of the ray's hit; walls met while falling
  are landings in the port, bounces in the oracle; `killY` -500 m; time as `n · (1/60)` against `n / 60` (last bit).
- Deposit on the terrain: no partial deposit (`most`), no fracture wait, no zones; the holder decided per grain.
- `pack_segments`: the drawn edge and the end step.
- Rubble (1.5): a grain per matter, at rest, no blast push, a margin of 4 grains.
- Nothing reads dynamic bodies (Invariant #8, section 7 Q3): missing, not a fault of code that exists.

### 4. Goldens

Both scripts run the oracle's own code with no Rapier and no wall clock: `performance.now` returns 0 during the granular calls only
(checked inside the wrapper), so `collect`'s 3 ms and `relax`'s 4 ms never bind. Each was run twice: byte-identical
(`granular-golden.json` 474,681 bytes, SHA-256 fb8108d3b7070afdf75023517f36def3aeea288b77ad5bddca1b192f9550c1c7;
`granular-terrain-golden.json` 167,987 bytes, SHA-256 a56d3e88a49f211f9955fe6418983b6ec69e65b96a8c29c6abb23d680edfe6e2).

The counted budgets, read from the goldens' `series` (queues after a pass, cells laid a step, grains in flight, grains waiting for a
plan): `CHECKS` binds in `sand-slab-floating` (both modes: 12,800 cells queued, then 6,800, then 800) and `grass-roof-collapse` (up to
22,773 queued after a pass); `DEPOSIT_CELLS` binds in `soil-parasol`, `sand-undercut`, `sand-slab-floating` with flight and in every
terrain case (1,000 to 1,056 laid a step); `MARCHES` binds in `soil-parasol` (27 waiting), `sand-slab-floating` (5,793) and the
terrain cases (5,852; 1,676); `MAX_GRAINS` binds in `sand-slab-floating` with flight and both terrain pits (6,000 in flight: the
cap's grains laid at once by `spawn`). Every other case binds none.

#### 4.1 `tools/oracle/dump_granular.mjs` → `crates/tp-physics/tests/data/granular/granular-golden.json`

Rig: a `VoxelObject` (STATIC, unrotated, at the origin) alone in a `new VoxelWorld([o])`, its design a list of boxes; the sand's space
is the real `ObjectSpace` (`g.spaceOf(o)`); matter far from the block's borders (outside it the world is air). Physics stub
`{ killY: -1 }` (no `bodyAt`: no body, no Rapier). Boxes are `[x0, y0, z0, x1, y1, z1, matter id)`, written y, then z, then x.

- `tables`: every palette entry: id, `REPOSE` (the f32 value), `OVERHANG`, `SPAN`, `LOOSE`, `PIECE`, `KEPT`, `SOFT`, `MOVES`,
  `isGranular`, `fallsWhole`. `pieceSides`: `pieceSide(base, n)` for bases 0, 1, 3, 4, 8 and 15 counts across its rounding edges.
- `singles` (37): `Granular.check` called once at a cell of a fresh world, its `pass` set (the turned order), a settling deadline set
  where named; dumped: the matter, the return, every cell changed (before, after), every grain spawned (`p0`, `v0`, matter, cells,
  matters, piece, falls). Sand and gravel: flat, a pedestal one high at each of the four passes, two high, a 7-voxel cliff (pours), ramps
  with D_8 of 5 and 6 (sand) and 6 and 7 (gravel), floating grains and columns (mixed, capped, 30 high: a clump of 27), buried free and
  walled, a staircase of 2-steps (the cascade, and one past 32 hops), walled with and without a deadline, a deadline on a free grain, a
  target 3 away and 5 deep (no pour), `two-ways`, the object's edge (it pours out: the edge convention, last). Cohesive: soil needles
  (alone, beside one), a soil ledge of 6 (its tip falls in pieces of 3; its root held; under a deadline held), grass and stone ledges,
  a soil roof held by its span, floating slabs of soil, stone (pieces of 4 kept as stone) and grass on soil.
- `relaxations` (9 cases x 2): a 96 x 64 x 96 object, steel under y = 8; a sand pillar (4 x 10 x 4 written), a gravel block (8 x 16 x 8
  written), a sand cliff (half a block dug away), a sand pit (16³ dug in a block 24 deep), a soil parasol (a ring dug around a 4 x 4
  stem under a 32 x 4 x 32 cap), a soil tunnel (holds: nothing moves), a sand and a soil undercut (6 layers of an 8-deep strip dug);
  in a 128 x 64 x 128 object, a sand slab 80 x 2 x 80 written in the air (the backlog case: more than a pass checks, more grains than
  may fly). Each with `flight: false` (spawned grains dropped: the relaxation alone; rests at step 4, the zones closing after one
  effective pass, except the slab, whose backlog keeps them open: three passes, rest at step 5) and `flight: true` (flown with `march`
  and laid with `deposit`/`place` into the object: every cell laid again, none lost). Dumped: the edits count, the rest step, each
  step's `series` `[urgent, active, grains, moved, deposited, lost, spawns, grains waiting for a plan]`, before each pass `passes`
  `[tick, cells queued, FNV-1a 64 of their x, y, z]` (urgent then active in their order: the marks' and flushes' order, apart from
  `check`), at steps 0, 1, 2, 4 … 1024 and at rest the counts by matter, the bricks (whole at step 0, then those changed since, with a
  hash of the whole list), grains in flight, stats, the spawn count and hash (and the first 64 spawns: tick, p, v, matter, cells,
  piece, falls, matters).
- `stubs` (60): `scatter`, `clods`, `rubble` called on a stub (`enabled`, `grains.length`, the oracle's `launch` and `throwGrain`, a
  recording `spawn`) with random entries (sand, gravel, snow, stone, steel; soil, grass, stone, sand; stone, soil, wood, sand), blasts
  with and without centre and free side, grains in flight 0 to 6000 (the room binding), `enabled` false once. Dumped: inputs, the
  entries left (or rubble's boolean), the grains spawned.

#### 4.2 `tools/oracle/dump_granular_terrain.mjs` → `crates/tp-world/tests/data/granular/granular-terrain-golden.json`

Rig: `buildWorld(scene)` of an inline scene (a flat relief 60 voxels high, 96 high columns, streamed `all` within 1 m of a focus),
a box dug cell by cell through the columns' `setVoxel`, then `granular.step(1/60, { killY: -2 })` and `world.tick++` to rest. Cases:
`sand-pit` (the oracle's own test's pit: 24 x 24, 30 deep, across four columns: 17,280 dug; rests at step 55, 18,621 moved, 10,604
laid, none lost), `sand-pit-post` (the same around a steel post 8 x 90 x 8 standing in the sand: the post's dug cells stay empty, 1,920
terrain cells inside its block before and after), `grass-roof-collapse` (a cavity 140 x 24 x 140 under a 6-voxel grass roof: wider
than the span, it comes down at once, `collapse` 98,542 cells, laid as 99,928 cells of soil, rests at step 120). Dumped: the scene,
the columns loaded at the start (key, base, dims, bricks), the dig's count, at checkpoints and at rest the bricks changed since the
start (`'0'` gone), counts by matter over all loaded columns, the static objects (count, bricks, terrain cells inside their block),
grains, stats, each step's queues.

#### 4.3 What is not covered

`plan`/`march`/`high` called directly (they are covered end to end only, through the rest state and the spawn hash: a step-6 mismatch
will be found there, not localized; a dump of ~200 direct `plan` calls on each rig, their tick, p, q and lost, would localize it);
`fly`'s bodies (`onBody`, `voxelBody`: needs a `bodyAt`; a stub body could do it, not done); `deposit`'s `waits` (a fracture box);
`blastLoose` by object (voxel-world.ts:4840); `retire`; `serialize`; `segmentChanges`. `CHECKS` and the zones kept across passes have
one object case (the slab) and one terrain case (the collapse) only.

#### 4.4 The oracle's result depends on its clock

With `performance.now` ticking 0.01 ms per read instead of frozen (a scratch copy of the dump, before the slab case was added), the
same cases give: sand cliff with flight 8,022 moved and rest at 121 (frozen: 7,752, 97); sand pit 2,724 and 35 (3,882, 29); soil
parasol alone 27 moved, rest at 19 (7, 4); sand undercut 8,557 and 171 (8,802, 149). Two causes, not separated: the time budget cuts a
pass at about 400 checks under that clock, so the order of checks across passes changes (most of the flight cases' differences may be
this); and `advance` (gt:2111) closes the zones once a pass empties the queues and nothing flies, so a pass cut short keeps them open and
later collections look further (the parasol without flight, 27 moves against 7, can only be this). Either way the oracle's result
depends on the machine's speed. The port must count, not time (its own header says so, gr:8); the goldens are the frozen clock's.

### 5. The Rust tests (`--release`, run once with `-- --ignored`)

`crates/tp-physics/tests/granular_oracle.rs` (builds against today's API; 10 tests, all ignored):

| Test | Ignored until | Today |
| --- | --- | --- |
| `tables_as_the_oracles` | step 1 | **live** (passes) (all entries, repose to the bit; `pieceSides` shape only) |
| `single_sand_checks_as_the_oracles` | step 3 | fails: 19 of the 26 sand and gravel checks differ (23 problems); **first failure: `step1-pass0: changed [] against [[32, 9, 32, 18, 0], [33, 8, 32, 0, 18]]`**. Agree: `flat`, `step2`, `ramp-d8-5`, `ramp-d8-6-gravel`, `floating`, `buried-walled`, `step1-walled-calmed` (the last by the off-by-one, not by a deadline) |
| `single_cohesive_checks_as_the_oracles` | step 4 | shape only, passes |
| `relaxations_alone_as_the_oracles` | step 5 | fails: first `sand-pillar: at step 4 {"sand": 128, "steel": 73728} against {"sand": 152, "steel": 73728}`; only `soil-tunnel` agrees (nothing moves in either); `sand-slab-floating`: 4,178 cells of sand left in the port against none |
| `relaxations_with_flight_as_the_oracles` | step 6 | shape and the golden's conservation, passes |
| `scatter_clods_rubble_as_the_oracles` | step 2 | shape only, passes |
| `fault_a_grain_spawned_at_the_cap_keeps_its_cells` | step 6 | fails: 6000 cells against 6005 |
| `fault_relax_volume_counts_the_drop_from_the_grains_level` | step 3 | fails (both cases) |
| `fault_deposit_into_volume_lays_nothing_in_the_air` | step 6 | fails: 8 of 20 cells over nothing |
| `fault_deposit_into_volume_lays_the_whole_grain` | step 6 | fails: 8 of 20 cells laid, the world counts 20 |

`crates/tp-world/tests/granular_oracle.rs`: `terrain_relaxations_as_the_oracles`, ignored until step 7. The port's world built from
each case's scene (`MemoryAssetSource`, `VoxelWorld::from_loaded_scene`), the oracle's columns made (`ensure_column`) and dug cell by
cell (`mark_written` for each): **the columns as generated and after the dig are the oracle's, brick for brick, in all three cases**
(bases, heights, the post's 5,760 cells too). It fails at rest only (nothing relaxes in the port): **first failure
`sand-pit: at rest, column (0, 0): 7 bricks differ (brick 1051651 differs)`**; the collapse case differs in 12 to 48 bricks a column.

### 6. Port plan for the granular matter

Smallest first; each step lands with its golden test un-ignored. The tests' `ignore` reasons say "granular step N" with these numbers
(the plan's step 0, the JS math, comes before step 1).

What the benches assert: `tp-bench load` prints its gate (rhythm ≥ 0.99, p99 ≤ 12 ms) as PASS or WARN and always exits with success
(load.rs:209, 222-231); `tp-bench collapse` prints p99 ≤ 12 ms and max ≤ 25 ms as PASS or WARN, and fails only if the tower lost no
voxel or the blasts made no body and no flying chunk (collapse.rs:160-168); `crash` fails on its plastic crush, furrow, berm and rut
counts (crash.rs:186-193), all on volumes of its own, its live run only measured; `water` fails on drift ≥ 1e-3, a river asleep or no
lava tile updated (water.rs:84). So the timing bounds below are advisory (the log's PASS records), the hard ones are counts.

1. **Tables and `piece_side`** (tp-physics `granular.rs` only). `piece_side(base, n)` with `tp_math::js_cbrt` and `js_round` (both
   from step 0 of the physics plan, `js_math_oracle.rs`), `REPOSE` through `js_tan`; the oracle's constants (`CRUMBLE_REGION`,
   `COLLAPSE_REGION`, `COLLAPSE_DEPTH`, `RUBBLE_LIMIT`, `ZONE_MARGIN`, `MARCHES`); drop the world's second table (w:158, 238). Test:
   `tables_as_the_oracles` compares `pieceSides`. Risk: none (no caller changes).
2. **`scatter`, `clods`, `rubble`, `launch`** as `Granular` methods on entries `(x, y, z, m)` and a parent frame (position, rotation,
   velocity) with an optional blast (tp-physics only; `throw_grain` stays). Test: `scatter_clods_rubble_as_the_oracles` compares spawns
   to the bit (the stub's parent is a translation: the rotation stays the caller's). Risk: none until step 8 calls them.
3. **A space and the sand's check** (tp-physics). A `GrainSpace` trait (`get` with 255 for unknown or other objects, `matter`, `set`
   returning false where it cannot write, `world`); `drop`, `slide` (turned order, `pass`), `sides`, `calm`/`calmed`, `check`'s sand
   branch (clump, buried rule, cascade ≤ 32 hops, pour at the first hop of k = 1 only, 0.2 m/s, restore on a failed write); an
   object-space implementation over a `SparseVolume` whose outside is a closure (the world). `relax_volume`'s decision code goes (faults
   2.1, 2.2). Test: `single_sand_checks_as_the_oracles` (a test-side space over the golden's object, `check` called once at `pass`),
   `fault_relax_volume_counts_the_drop_from_the_grains_level`. Risk: none (nothing calls it yet).
4. **Crumble** (tp-physics): `crumble` (needle, region ≤ 256, pieces by `piece_side`, `KEPT`/`LOOSE`), `held`, `holding` (needs the
   queues: a no-op until step 5), `collapse` behind a `terrain()` flag of the space (false for objects). Test:
   `single_cohesive_checks_as_the_oracles` compared for real. Risk: none yet.
5. **Queues and passes** (tp-physics): per-space `edited` lists taken by `collect` (no time budget: the whole list), marks per brick
   sorted at the flush, `mayMove`/`mayMoveOn`, `urgent` then `active` as insertion-ordered sets (`indexmap` or a Vec plus a set), zones
   (`outside` from the edits made outside the step, `ZONE_MARGIN`; a deposit's 8), `relax` with `CHECKS` only, `advance`'s 30 Hz pass
   and zone closing, `holdsGranular`. Test: `relaxations_alone_as_the_oracles` (the golden's object as a space, its grains dropped),
   with the golden's `passes` (the queue's cells and order before each pass) checked first, then the counts and bricks. Without flight
   every case but the floating slab is one effective pass (the zones close after it): re-collection and zones kept across passes are
   tested by the slab here and by the flight cases of step 6. Risk: none yet; the order of marks decides results, so this step is where
   most mismatches will be.
6. **Flight and deposit** (tp-physics `granular.rs`, tp-world `loose.rs`): `plan`/`high`/`pathTop`/`march` (no terrain: 1 cm samples
   through the space's `solid`; with one: empty bricks crossed), `fly`'s rules (re-plan when matter went, back along the flight, bounce
   and straight down, `due`, `rest` with partial deposits of at least 256 cells, `killY` the world's), `spawn` at the cap laying at once
   (fault 2.3), `deposit_on` for objects too, through a `Ground` whose `place` is the oracle's (`holderXYZ` per cell, the holder grown
   on its positive sides, the zone opened) (faults 2.4, 2.5), `onBody` and `voxelBody` for movable rigid bodies (Invariant #8, if the
   owner keeps it). Test: `relaxations_with_flight_as_the_oracles` compared for real; `fault_*` of 2.3, 2.4. Files shared:
   **`loose.rs`** (its `Ground` and `deposit` change), **`world.rs`** (the deposits block w:2491-2534). Risk: `collapse` (advisory p99
   ≤ 12 ms, max ≤ 25 ms; 3.4-4.1 ms at Session 13: rubble grains now planned and laid per cell); `blast_loose.rs`'s asserted counts
   (97,872 cells in 3,404 grains laid within 128 steps, none lost: the landing changes, the counts should hold, the steps may not);
   `rubble_is_laid_on_the_object_under_it` (the stone counted before and after: the heap's shape changes, the count must hold).
7. **The world's spaces** (tp-world `world.rs`, `terrain_stream.rs`, `object.rs`): every static write noted as cells (a per-column and
   per-object `edited` list beside `mark_written`, Invariant #12: crater carving, `ModifyVolume`, plough, prints, fire, the deposits, the
   relaxation's own), a terrain space over `TerrainStream` (terrain voxels across columns, the floor, unloaded columns 255, static
   objects over a column 255 from `StaticMatter`), static objects' spaces (upright only), `collapse` on the terrain; the granular step
   after the poses and crashes, before the debris and the water (the oracle's place: after `mergeSettled`, physics-world.ts:1690);
   `Command::Explode` gains `settle` (`calm`). Test: `terrain_relaxations_as_the_oracles` (tp-world). Files shared: **`world.rs`**
   (step order, commands), **`terrain_stream.rs`** (written cells), **`imprint.rs`** (prints write soil and snow: their cells go to
   the list), `crash.rs` (the plough's furrow and berm), `lib.rs` (exports). Risks: **`load`** (advisory rhythm ≥ 0.99, p99 ≤ 12 ms;
   half 19.7-22.6x, p99 1.4 ms at Session 13): its diggers remove spheres of 14 cm from the port's 16 cm of grass (crumble: overhang 4,
   span 120) every 15 steps; each dig's ~5,000 cells are collected (15 marks each) and their lips checked (`held` walks up to 120 cells
   four ways), and the walkers' prints and the vehicles' ruts write soil too. **`collapse`** (advisory p99 ≤ 12, max ≤ 25 ms; hard:
   voxels removed, bodies or chunks made): three 0.52 m blasts crater the grass to the bedrock; their walls are checked, their lips
   crumble. `water` (hard: drift < 1e-3): sand slumping into a channel reaches the water through `mark_written`, as digs do; the volume
   is kept, the drift should hold. `crash` (hard counts on its own volumes): untouched. Tests that assert terrain shapes after digs
   (`terrain_edits.rs`, `water_dig.rs`, `blast_*.rs`) may move once walls slump: check them in this step.
8. **The world's callers** (tp-world `world.rs`): `scatter` for the sand of every detached part (islands of static objects and columns),
   `clods` before rubble and fragments (soil and grass never rigid), rubble as the oracle's (one grain, each cell's matter, the blast
   push, `grains < MAX_GRAINS`), a retired fragment's matter as rubble, `blastLoose` by object for objects. Tests: the oracle's own
   world tests to golden later (`rubble.test.mjs`, `fracture.test.mjs`); `blast_fragments.rs`, `blast_loose.rs`,
   `a_burnt_crown_leaves_rubble_not_objects`, `rubble_is_laid_on_the_object_under_it` must hold. Files shared: **`world.rs`** (islands,
   explode), `fire_world.rs` (`fire_islands`). Risks: `collapse` (bodies and chunks must stay > 0: the tower is brick and concrete, not
   soft, so its pieces stay bodies), `blast_fragments.rs` counts (grass pieces become clods).

### 7. Questions for the owner

1. **Invariant #8's baseline, counted how?** The oracle counts a drop from the grain's own level (D = the difference of the column
   tops; unstable at D_1 ≥ 2, D_2 ≥ 3, D_4 ≥ 4, D_8 > 8 tan θ). Quantized, sand (34°) rests at 5/8 = 32.0°, gravel (38°) and snow (40°)
   both at 6/8 = 36.9°. The port's dead `relax_volume` counts from under the grain: 6/8 and 7/8. Port the oracle's, and say "counted from
   the grain's level" in the invariant?
2. **Invariant #8 names sand only.** The oracle's relaxation moves every `MOVES` matter: sand, snow, gravel by repose; soil, grass,
   stone, limestone by crumble (`overhang`, `span`, pieces, needles, `collapse`). Should the invariant (or a new one) hold the crumble
   rules too?
3. **"Deposits onto dynamic bodies."** The oracle does it only through `onBody` when the physics answers `bodyAt` (bodies' voxels read,
   `voxelBody`), for movable rigid bodies that are not soft, frozen or transient fragments. The port's grains read static matter only
   and fly through bodies. Port it (step 6), or relax the invariant until then?
4. **The wall clock in the oracle's relaxation.** Its extent depends on `RELAX_MS` through the zone closing (4.4). Take the frozen clock's
   result (count budgets only: `CHECKS`, `DEPOSIT_CELLS`, `MARCHES`) as the reference, as the goldens do?
5. **A static object's sand and another static object inside its block.** `ObjectSpace.get` reads only the object's own volume inside its
   block (gt:435): another static object overlapping the block is not seen there (outside the block it is). Intended, or port the
   terrain's rule (static objects as matter) for objects too?
6. **Rubble.** The oracle's is one grain carrying each cell's matter, pushed by the blast of its task; the port's is one grain per matter
   at rest. Port the oracle's (step 8)?

## Fracture (`fracture.rs` against `fracture.ts`)

Oracle: `C:\Development\Projects\test-voxel-engine` at 5accab5 (`src/engine/physics/fracture.ts`, its callers in
`src/engine/world/voxel-world.ts`, `src/adapters/rapier/physics-world.ts`). Port: `toopetit-rs` at 23f99ed
(`crates/tp-physics/src/fracture.rs`, its callers in `crates/tp-world/src/world.rs`). Paths below are relative to each repository's
root; `fracture.ts:N` is the oracle's, `fracture.rs:N` the port's.

Written on this branch (nothing else changed):

- `tools/oracle/dump_fracture.mjs`: the golden's script. It runs from the worktree root (`node tools/oracle/dump_fracture.mjs`) and
  takes about 4 s. It writes `crates/tp-physics/tests/data/fracture/fracture-golden.json` (513 KB). Two runs gave byte-identical files.
- `crates/tp-physics/tests/fracture_oracle.rs`: eight tests, all `#[ignore = "until step N: …"]`. It compiles against today's public
  API (`cargo test --release -p tp-physics --test fracture_oracle --no-run`, no warnings).

### 0. Summary

- **The pure core is close to the oracle.** The port's `draw_hash`, `edge_noise_at`, `nearest_seed`, `fracture_seeds`, sub-seeds,
  `pieceOf` and seed reach follow the oracle's arithmetic. The seeds of all 21 golden plans match the oracle's **to the bit**
  (`seeds_as_in_the_oracle` passes), including plans with a mask, with odd dims, and with seeds −1 and 2³¹−1 (the `seed + n`
  wrap through `fracture_seeds` and the second level). `edge_noise_at` is confirmed indirectly: the rough cases match cell for cell
  except the 115 cells of B2.
- **The job's decisions differ in four places**, and each one changes cells:
  1. which bricks go to the crater's core;
  2. the rough edge's whole-brick shortcut;
  3. `coarse` together with a mask;
  4. the island seeds.
- **It also lacks the incremental job, its writes and the masonry units.** 12 of the 19 cases without masonry units give the oracle's
  pieces cell for cell: the whole-object, finite-reach, mask, coarse, two-level and pier cases. The 7 that differ are those where a
  brick straddles the crater's core with its 8 corners on one seed (B1: 4 cases), where the rough edge crosses a brick taken whole
  (B2: 2 cases), and the coarse-plus-mask case (B3).
- **The call sites are a different design.** The plan numbers differ, no gate checks the matter, the pieces are not classed
  (body / flying chunk / lumps / dust), bodies are handed out in hash order and `core_parts` is never called. Impacts and smashes
  are computed and then dropped, the job runs at once inside `explode`, and every piece that is not a body becomes a flying chunk,
  even a single cell.
- **First failing assertion**, in the plan's order (`pieces_as_in_the_oracle`, `-- --ignored`): `warm-wall-seed-1: piece -2 has
  31688 cells against 28193`. In the test binary's run order (alphabetical) the first to fail is `construction_bricks_as_in_the_oracle`:
  `world-blast-brick-units: piece -2 has 19056 cells against 18636`.
- **The tests skip when the golden is missing**, not when the oracle's folder is: the golden is committed with the test and is all
  they read.

### 1. Function-by-function comparison

#### 1.1 `fracture.ts` (the pure module)

| Oracle (fracture.ts) | Port (fracture.rs) | Status | What differs |
| --- | --- | --- | --- |
| `FracturePlan` :14–47 | `FracturePlan` :69–93 | differs | Fields are the same except as follows. The port has no `density`: the mass is always taken from the palette, as `density_sum`. `seed` is int32 in the oracle and `u32` here (same bits). `splitReach` is `split_reach: Option<f64>`. `mask.n` is `FractureMask.dims`. |
| `SPLIT_KEY` :49 = 4096 | `SPLIT_KEY` :17 = 4096 | same | |
| `subSeeds` :54–72 | inline in `execute_fracture` :339–361 | same (private) | Same condition (split > 0, no mask, finite reach), the same `near` (`splitReach ?? reach / 2`) and `w = max(4, spacing)`, the same `draw(s, t, a, seed + 23)`. It is not callable alone. |
| `pieceOf` :74–77 | closure `piece_of` :373–381 | same (private) | |
| `CORE` :79 = -2 | `CORE_KEY` :19 = -2 | same | |
| `FracturePiece` :80–89 | `FracturePiece` :97–104 | same | `mass` is `density_sum`; `core` is `is_core`. |
| `coreParts` :95–115 | `core_parts` :292–324 | same logic, never called; order differs | Same group key (2³ bricks). The oracle's parts come in `Map` insertion order (bricks first, then uniform); the port's `FxHashMap::into_values` order is arbitrary. `world.rs` never calls it (grep), so the whole core flies as one chunk. |
| `draw` :117–122 | `draw_hash` :164–172 | same (private) | `Math.imul` against `wrapping_mul` on the same bits. It was checked indirectly: `x = (i + 0.15 + 0.7·draw(seed+1..3))·g` and the rank use `draw(seed)`, and the 21 plans' seeds are equal to the bit. |
| `fractureSeeds` :127–161 | `fracture_seeds` :219–289 | same to the bit; tie-break differs | Sort :156 breaks rank ties by x, then y, then z; the port's `sort_by(total_cmp)` :286 is stable, so ties stay in grid order (k, j, i). No golden case has a tie. A regional volume's `mayHold` :135 is missing (another session's area). |
| `masked` :163–168 | `FractureMask::contains_brick` :56–64 | same | |
| `seedReach` :170–173 | `seed_reaches` :363–371 | same (private) | |
| `EDGE_CELL` 28, `EDGE_NOISE` 0.18 :176–177 | :21, :23 | same | |
| `EdgeField.at` :179–209 | inside `edge_noise_at` :175–202 | same values; no cache | The oracle keeps the last lattice cell's 8 draws. The port draws 8 hashes for every call, and it calls once per cell, not once per 4³ sub-block (performance only). |
| `cellReach` :213–216 | inline `lim` :448–462, :550–562 | same per cell | |
| `edgeFactor` :217–219 | `edge_noise_at` :175 (returns `1 + 0.18·noise`) | same (private) | Both read the noise at the middle of the cell's 4³ sub-block (`floor(x/4)·4 + 2`). |
| `nearestSeed` :221–232 | `nearest_seed` :205–216 | same (private) | First of equals; `dx·dx + dy·dy + dz·dz` in the same order (glam `length_squared`). |
| `EMPTY`, `UNIT_REST/UNIT_CORE/UNIT` :235–239 | none | missing | Masonry units. |
| `CELL_BRICK` 200, `WHOLE_BRICK` 8, `MADE_BRICK` 200 :241–244 | none | missing | The job's work units. |
| `FractureJob` :245–873 | `execute_fracture` :328–609 (all at once, writes the volume in place) | simplified | See the rows below. |
| `FractureJob.mine`, `part`, `margin`, `marginAfter`, `from` :265–297 | none | missing (regional) | Shares of the work split across generation workers. Another session's area; noted, not planned here. |
| `FractureJob.unit`, `units`, `holdsUnits` :819–824, `unitSeed` :826–836, the unit branch of `step` :683–704 | none | missing | A construction brick of masonry goes whole with its centre's piece; the port cuts through it. The golden's `world-blast-brick-units` shows the core at 19 056 cells against 18 636, and 27 problems in all. |
| `adopt` :331–388 | none | missing (regional) | Takes a worker's reply (`runFractureTask`). |
| `reads` :391–401, `meets` :405–413, `box` :416–418 | none | missing | What the job reads, and whether a write made while it reads concerns it. Not needed while the port runs at once; needed for step 6. |
| `ahead` :421–423 | none | missing (regional) | Prefetch. |
| `list` :426–481 | candidate keys :390–407 | differs (no effect on cells) | The oracle keeps bricks whose **box** lies within `R = reach·(1 + rough/2)·(1.18 if rough)` and sorts them by key. The port keeps bricks whose **centre** lies within that `R + 28`, in `FxHashMap` order (uniform first). That is a superset, and the extra bricks keep all their cells. The order does matter for the order of the port's pieces (bug B6). |
| `step`, first call :504–516 | `fracture_seeds` + sub-seeds + seed reaches :333–371 | same | |
| `step`, the revision check :497 | none | missing | The job fails if the volume was written since it began. |
| `step`, a brick's `lo`/`hi` edge factors :561–577 | none | **differs (bug B2)** | |
| `step`, the whole-brick test :578–601 | :419–476 | **differs (bugs B1, B2, B3)** | The oracle sends a brick to CORE only if its 8 corners all lie within the core; otherwise its corners are tested by seed only. It tests against `RS[s]·lo`, and `coarse` only counts with an infinite reach and no mask (:529). The port gives each corner to CORE when that corner lies in the core, tests each corner against its own edge factor, and honours `coarse` whenever it is set (and adds the core to it). |
| `step`, whole brick taken :602–620 | :478–514 | same output (mass differs in form) | The oracle records a write (`EMPTY`, before, cells, mass, 0). The port empties the brick in place with `set_uniform(k, 0)`. |
| `step`, cell by cell :621–774 | :516–601 | same rule per cell; differs in seeds kept | Each cell is tested the same way: beyond `far2` it stays, within the core it goes to CORE, otherwise it goes to its nearest seed, and with a rough edge it stays if it lies beyond `RS[s]·factor`. The oracle tests `lo` then `hi` before computing the factor; this is equivalent while the factor lies within [lo, hi], but may differ by one ulp at the bound. Two oracle optimisations are missing: candidate seeds (`near` :623–638) and the skip of a brick beyond every reach (:640–647). Island seeds: see B4. |
| `step`, in-brick island seeds :745–762 | brick origin :490/:510, brick centre :587 | **differs (bug B4)** | |
| `step`, the writes list :773 | none (the volume is written in place, :585/:590) | missing | `[key, after, before, gone, mass, left]` is what `writeBricks` takes; the port has no job, so it has no writes. |
| `step`, end (`faceAt`, `faceSeeds`) :775–780 | none | missing | |
| `beyond` :785–817 | none | missing (regional) | |
| `faceSeeds` :837–872 | none | **missing (bug B4)** | Cells that leave on a brick's face, against a neighbouring brick that keeps matter there. |
| `FractureTask`, `FractureReply`, `narrowTo`, `runFractureTask` :880–1003 | none | missing (regional) | Read by the generation workers. Another session's area: noted, not planned here. |
| `planBox` :914–933 | none | missing | The box the job reads and writes; needed for `meets` (step 6). |
| `pieceVolume` :1004–1020 | `FracturePiece::to_volume` :109–152 | same | Same corner (`lo·16`) and size (`(hi − lo + 1)·16`). The port also builds the `SparseVolume`, as the oracle does at its call site with `SparseVolume.fromBricks`. |
| — | `FractureOutput.removed_cells`, `.island_seeds` :157–161 | port-only | They play the roles of the oracle's `job.cells` and `job.islandSeeds`. |
| — | test `voronoi_fracture_conserves_100_percent_of_voxels` :954–989 | port-only | The port's own invariant. The oracle's `tests/fracture.test.mjs` is the reference. |

#### 1.2 The flying pieces (port `fracture.rs`, oracle `voxel-world.ts`)

| Oracle (voxel-world.ts) | Port | Status | What differs |
| --- | --- | --- | --- |
| `FEET` :75 (26 directions) | `FEET_DIRS` fracture.rs:38–45 | same, in the same order | |
| `takeOff` :6387–6473 | `FlyingChunk::compute_feet` fracture.rs:642–701, `spawn_flying_chunk` world.rs:816–845 | **differs (demonstrated, B7)** | The oracle keeps 26 feet, one per direction, no deduplication. A uniform brick's foot lies at its face's centre on the zero axes (`bx + 8`); ties are broken by brick bound, then by sub-block. The centre is the box's middle (`dims·0.005`). The port merges feet closer than 1 cm, so 8 or 16 remain instead of 26. It visits only the 8 corner cells of a uniform brick. Its centre is the mean of the cells it visited, a uniform brick counting as 8 cells. The oracle gives a chunk turning slower than `CHUNK_TUMBLE` (1.5 rad/s) a spin of 1.5 to 3 rad/s about an axis drawn from its id (:6458–6468). The port gives a blast's chunks a fixed `(1.5, 2.0, −1.2)` (world.rs:1942) and a collapse's chunks none (world.rs:2161). |
| `chunkTouches` :6475–6503 | closure `touches` fracture.rs:745–747 | differs | **`through`**: a piece of an object broken where it stands, or of a lattice's wave, passes through its parent and its fellow pieces; the port has no such rule. The port reads `StaticCursor::at` where the oracle reads `granular.holderXYZ`. Above an unloaded terrain column, the oracle uses its pristine height; whether the port's cursor treats unknown columns the same way was not checked. |
| `stepFlying` :6510–6660 | `step_single_chunk` fracture.rs:704–858, `step_flying_chunks` :892–947 | differs | Steps a tick: the oracle takes `min(8, tick − at)` (:6520), the port 1. Spin: the oracle uses `Math.sin`/`Math.cos` of half the angle (:6535); the port uses glam `from_axis_angle`, so the two are not bit-equal (invariant #14 would ask for `js_sin`/`js_cos`). The touch point for tipping and for the move off a side is overwritten in the oracle by the `down` probe that hit (`touchAt` :6497, set again at :6561). The port keeps the first probe's point (fracture.rs:762, :786, :793). See section 2 for the remaining items. |
| the smash in `stepFlying` :6599–6605, then `fractureBody(…, still, most)` :6632–6638 | `smash_out` fracture.rs:815–818; dropped at world.rs:2455 (`_smashes`) | **missing** | The oracle smashes a piece of `count ≥ SMASH_LEAST` when its matter's `fracture` says so: speed ≥ `f.speed` and ½ m v² ≥ `f.energy`. The port's rule is cells ≥ `SMASH_LEAST`, speed ≥ 5 and age ≥ 30 ticks, and the world drops the result. |
| the landing in `stepFlying` :6614–6630 (`settled`, `restsOn` = the holder, `settledList`) | fracture.rs:829–851, world.rs:2470–2488 | differs | The port turns a settled chunk Static only when it has at least 8 192 cells and fewer than 16 are settled already; the others stay `Mode::Debris`. Nothing records what holds a chunk. |
| the dust when landing :6640–6646 (`n > 20000`, radius `cbrt(n)·0.01` in [0.3, 2], strength `n/5e5` in [0.08, 0.3]) | fracture.rs:842–847 (`speed > 3`, radius `cbrt(n)·0.03` in [0.4, 3], opacity `0.08·speed`) | differs | |
| falling out of the world :6650–6654 (`removeFragment`) | fracture.rs:853–856 (`kill_y`, settled, object kept) | differs | The port passes `kill_y` −500 and keeps the object. |
| `holderBelow` :7017–7036 | `holder_below` fracture.rs:862–888 | differs | The oracle uses the object's box (`o.bounds()`) and leaves out the object itself (`h !== o`) and `except`; the port uses the box of its feet. |
| `relaunch` :6972, `settlePiece` :7066, `roundSettled` | none | missing | A settled piece thrown again by a blast; a resting piece made static matter. |

#### 1.3 Constants

| Oracle | Value | Port | Value |
| --- | --- | --- | --- |
| `FRACTURE_WORK` (vw:93) | 2000 units a tick (× `share`) | none | runs at once |
| `BLAST_READ` (vw:143) | 6 ms at least a tick (wall clock) | none | |
| `CELL_BRICK`, `WHOLE_BRICK`, `MADE_BRICK` (ft:241) | 200, 8, 200 | none | |
| `RUBBLE_VOXELS` (vw:81) | 64: a piece this small is dust | `tp_physics::RUBBLE_VOXELS` 64 (islands only) | not used for pieces |
| `HEAVY_CELLS` (vw:86) | 262 144 | none | |
| `LUMP_CELLS` (vw:99) | 65 536 (coarse past 12 × it) | none | |
| `FRACTURE_REST`, `SMASH_REST` (vw:101, :135) | 120, 30 ticks | none (30 hard-coded as an age in fracture.rs:816) | |
| `FRACTURE_WAIT`, `FRACTURE_WAIT_HUGE` (vw:102, :158) | 30, 180 ticks (boxes) | none | |
| `CHUNK_CELLS` (vw:121) | 4096 | `CHUNK_CELLS` (fr:26) | 4096, unused by world.rs |
| `CHUNK_FREE` (vw:122) | 15 | `CHUNK_FREE_TICKS` (fr:27) | 15 |
| `CHUNK_STEP` (vw:123) | 0.04 | `CHUNK_STEP` (fr:28) | 0.04 |
| `CHUNK_SPIN` (vw:124) | 0.25 (legacy only) | none | |
| `CHUNK_SLIDES` (vw:128) | 600 | `CHUNK_SLIDES` (fr:30) | 600 |
| `CHUNK_BOUNCE` (vw:129) | 3 | `CHUNK_BOUNCE` (fr:29) | 3 |
| `SMASH_LEAST`, `SMASH_CELLS`, `SMASH_MOST` (vw:132–134) | 24 576, 12 288, 12 | (fr:33–35) | same values; only `SMASH_LEAST` is used |
| `CHUNK_TUMBLE` (vw:136) | 1.5 rad/s | none | |
| `CHUNK_TIP` (vw:138) | 0.8 | `CHUNK_TIP` (fr:32) | 0.8 |
| `BLAST_ROUGH` (vw:141) | 0.3 | `rough: 0.25` (world.rs:1833) | 0.25 |
| `fragmentBudget` (vw:2344) | 16 | `MAX_FRACTURE_BODIES` (world.rs:86) | 20 |
| `fracturePieces` (vw:2781) | 48 (whole, mask) | `most: 16` (mask, world.rs:2031) | |
| `fractureBodies` (vw:2782) | 12 | 10 a blast (world.rs:1861) | |
| `fractureChunks` (vw:2784) | 36 | unlimited | |
| `blastPieces` (vw:2786) | 16 | `most: 24` (world.rs:1829) | |
| `blastBodies` (vw:2789) | 4 | ≤ 10 | |
| `blastSplit` (vw:2811) | 3, within half the reach | `split: 4` within 0.9 r (world.rs:1835–1836) | |
| `STRUCT_PUSH` (vw:114), wave reach | 0.5; `radius + 32·0.87` | reach `radius + 32` (world.rs:2029) | |
| Matters' `fracture` (materials.ts:729–734) | concrete reach 1.7, core 0.5, piece [20, 50]; brick 1.8, 0.5, [10, 30]; stone 1.5; limestone 1.6 | `FractureSpec` (materials.rs:783, 870, 946, 1064) | same values; **never read by `explode`** |
| Scene `world.fracturePieces`, `fractureBodies`, `fractureChunks`, `blastPieces`, `blastBodies`, `blastSplit`, `fragmentBudget`, `fractureBoxes` | read by the world | `WorldSettings` (tp-scene format.rs:725–762) | parsed, never read by tp-world |

#### 1.4 The call sites

**A blast.**

- Oracle `explode` (vw:3496–3508), then `fractureBody(body, local, 0, {center, force: force/4, reach: r·fr.reach, core: r·fr.core})`
  (vw:5993–6056). Its plan: `point = local·100`; `reach = fine = r·fr.reach·100`; `spacing = mean(piece)` of the object's main matter
  (20 for brick, 35 for concrete); `most = blastPieces` 16; `rough = 0.3`; `core = r·fr.core·100`; `split = 3`; `splitReach = reach/2`.
  Its seed is `imul(tick+1, 0x9e3779b1) ^ imul(round(px) + 73·round(py) + 179·round(pz), 0x85ebca6b) ^ world.seed | 0` (vw:6019).
  `fr` (the reach) is the `fracture` of the object's main matter (`mainMatterOf`; the matter near the blast only for a regional
  object, vw:3496–3497). The core is taken from the matter near the blast (`matterNear`, vw:3501), and the spacing from the main
  matter (vw:6015–6017).
- The oracle's gates (vw:5996–6016) refuse, among others: `legacy`, a lost object, a terrain column, a regional object without a blast,
  a soft body, an actor's part, decor, a vehicle, a kinematic object, a static object without a blast, an object already queued twice
  (`fracturing`), a fragment of fewer than `HEAVY_CELLS` cells hit by a blast (`rebrise`), a body broken less than `FRACTURE_REST` ticks
  ago, and **a matter without `fracture`**.
- Port `explode` (world.rs:1783–1906): every object whose box lies within `1.45 r` is fractured, with no gate (bug B5). Its plan
  (world.rs:1824–1837): `r_vox = max(12, r·100)`, `reach = 1.35 r_vox`, `fine = 0.75 r_vox`,
  `spacing = clamp(0.45 r_vox, 16, 40)`, `most = 24`, `seed = seed ^ (object id's ffi as u32)`, `rough = 0.25`,
  `core = 0.55 r_vox`, `split = 4`, `split_reach = 0.9 r_vox`. Golden `worldPlans` holds the oracle's plans for a 0.5 m blast in
  concrete (reach 85, core 25, spacing 35, seed −773686494) and a 0.4 m blast in brick (reach 72.000…01, core 20, spacing 20).

**A body broken whole** (an impact).

- Oracle: `physics-world.ts:1576–1581` watches bodies of `fracture` matter (≥ 150 cells, older than 20 ticks). `impacts`
  (physics-world.ts:1702–1741) measures the velocity change over `JOLT_STEPS` (6) against `f.speed`, finds the strongest contact, then
  calls `fractureBody(owner, local, ½ m Δv²)`.
- That plan: `reach = Infinity`; `fine = max(piece[1], min(300, piece[1]·cbrt(E/f.energy)))`; `most = fracturePieces` 48; no rough,
  no core, no split. It is broken only if `E ≥ f.energy` and the budget leaves at least 2 bodies (vw:6025–6040). Past
  `12 × LUMP_CELLS` cells it is `coarse`, with `most = bodies + flyers`.
- Port: `rapier_world.rs:705–800` computes the impacts (`brittle_watch` sets every rigid object's limit to 4.5, world.rs:2352), then
  world.rs:2386 drops them (`let _ = impacts`). Golden: `whole-concrete` (fine 135.72…, most 48) and `whole-concrete-coarse`
  (fine 292.40…, most 48, coarse).

**A structure's wave.**

- Oracle vw:5788–5795 calls `fractureBody(o, centre, 0, {force: STRUCT_PUSH, reach: (radius + 27.84)·0.01, mask})`: most 48, rough 0,
  no core, no split, spacing from the matter, never coarse.
- Port world.rs:2021–2068 builds its own plan: `reach = radius + 32`, `fine = spacing = 32`, `most = 16`, **coarse with the mask**
  (B3), `rough = 0.2` (ignored with a mask). Every piece becomes a flying chunk. Golden: `world-mask-brick` (the oracle's plan) and
  `mask-brick-coarse` (the port's plan run through the oracle's job).

**A piece landing hard, a resting object cut free.** The oracle's smash calls `fractureBody(o, local, E, null, still = true,
most = clamp(n / SMASH_CELLS, 2, 12))` (vw:6635), and `releaseSoon` calls `fractureBody(…, Infinity, null, true)` (vw:6742). The port has
neither.

**The job over ticks.** Oracle `stepFractures` (vw:6099–6376), called from `stepBlasts` (vw:3676 or :3695) with
`FRACTURE_WORK · share` units. Per tick it does the following:

1. It chooses the first entry whose object no earlier entry breaks (vw:6103–6114).
2. It waits for the object's crater, dent or island search (vw:6126–6128).
3. If the volume was written meanwhile outside the job's box (`meets`, vw:6171–6183), the job goes on; a lattice's wave written within
   it is merged later (`mergeStale`, vw:6059).
4. It steps the job: a blast's job steps while the tick has room, or for **at least `BLAST_READ` ms** (vw:6192–6195, wall clock), any
   other job when the tick has room.
5. A job that failed, or whose volume was written, is read again from the start, three times at most (vw:6203–6206).
6. It classes the pieces, a few a tick:
   - `todo` sorted by count, largest first (vw:6242), with CORE split into `coreParts` (vw:6236–6241);
   - a piece of `≤ RUBBLE_VOXELS` cells is dust;
   - a body while `bodies` lasts (vw:6219: `blastBodies` 4 for a blast, `fractureBodies` 12 otherwise, within `fragmentBudget` after
     `freezeResting`; 0 for a regional object's blast or wave and for `still`);
   - a flyer while `flyers` lasts (36, or all of a wave's pieces) if it has at least `CHUNK_CELLS` cells;
   - the rest are lumps (vw:6247–6283).
7. It waits up to `FRACTURE_WAIT` ticks for the bodies' boxes (vw:6290).
8. It writes the object (`writeBricks(job.writes)`, vw:6315), seeds the island search (vw:6319) and checks supports (vw:6322–6328).
9. It throws the lumps over the ticks (`lumping`, `throwLumps` vw:6663, `lumpBrick` vw:6887, through `throwGrain`) and spawns the dust
   (debris field, vw:6343–6349).
10. It pushes the pieces out of the crater's open sides (`sidePush`, vw:6351–6355), raises the dust (vw:6361–6365) and empties a body
    broken whole over the ticks (`emptying`, vw:6367–6372).

The port does all of this at once in `explode` (world.rs:1838–1945):

- A piece becomes a **body** if it is not the core, budget remains (`min(10, 20 − active fragments)`) and it has ≥ 128 cells. Bodies
  are handed out **in `FxHashMap` order** (B6).
- Every other piece, of any size and the whole core included, becomes a **flying chunk**.
- The speed is `clamp(force·0.012/(dist + 0.5), 2, 26)` away from the blast, plus `2.5 + idx % 3` upwards.
- There are no lumps, no dust class and no `core_parts`.
- `shave_volume` runs around the island seeds every time (world.rs:1849). The oracle shaves only when a command asks for `residue`
  (vw:3486), and a structure wave asks for 32.

### 2. Bugs in the port (wrong behaviour, demonstrated)

Golden numbers come from `cargo test --release -p tp-physics --test fracture_oracle -- --ignored`. During the review a scratch
check (not kept) ran the port's whole-brick rule (fracture.rs:434–476) through the oracle's exported functions against the oracle's
per-cell rule; the golden's pieces show every number it gave.

| # | Bug | Evidence | Planned fix |
| --- | --- | --- | --- |
| B1 | **A brick that straddles the crater's core.** The port gives each corner within `core` to CORE (fracture.rs:443–447), so the brick is split cell by cell along the core's sphere. The oracle gives a brick to CORE only when all 8 corners lie in the core (fracture.ts:583–587). Otherwise its corners are tested by seed alone (:588–601), and if all 8 share a seed the brick, core cells included, goes **whole** to that seed's piece. | Golden `warm-wall-seed-1`: CORE 31 688 cells against 28 193, and piece 1 7 871 against 11 366 (3 495 cells moved); `warm-wall-seed-max` moves the same 3 495 cells, to its piece 13. The difference is exactly 1 such brick, its 3 495 core cells. `world-blast-concrete`: CORE 32 796 against 31 759 (3 bricks, 1 037 cells, split between pieces 13 and 4738). `world-blast-brick`: 19 056 against 18 638 (1 brick, 418 cells). `core_parts` then differs too (5 problems). | Step 3: CORE only when all 8 corners are inside; the corner loop ignores the core; a cell goes to CORE only after its `far2` test. |
| B2 | **The rough edge's whole-brick shortcut.** The port tests each corner against its own edge factor (fracture.rs:448–462) and then takes the whole brick. The edge factor varies inside the brick, so cells between the corners can lie beyond their own reach; the port's own cell rule (:550–562) would leave them. The oracle needs all 8 corners within `RS[s]·lo`, where `lo` is the least factor of the brick's lattice corners (fracture.ts:561–577, :597). That makes its shortcut exact. | Golden `slab-95-rough` and `slab-95-rough-split`: piece 5 has 73 466 cells against 73 351, one brick of what stays differs, and 577 653 cells are removed against 577 538. The difference is 1 brick that the port takes whole, 115 of whose cells fail the per-cell rule. | Step 3: compute `lo` and `hi` per brick as the oracle does; skip a brick beyond `reach·hi` (:640–647). |
| B3 | **`coarse` with a mask (or a finite reach).** The port honours `coarse` whenever it is set (fracture.rs:421–432), adding the core. The oracle's `coarse` counts only with an infinite reach and no mask (fracture.ts:529). The port's structure wave sets `coarse: true` with its mask (world.rs:2034–2035). Its pieces' edges therefore fall in 16-voxel steps, each brick going to the seed nearest its centre, where the oracle cuts cell by cell along the Voronoi faces. | Golden `mask-brick-coarse` (the port's wave plan run through the oracle's job): all 9 pieces differ, from 16 384 against 16 663 to 8 192 against 9 768. | Step 3 (`coarse` only as the oracle's), step 8 (the wave's plan as the oracle's). |
| B4 | **Island seeds.** The port pushes one cell per brick taken whole (its origin, `(bx0, by0, bz0)`, fracture.rs:489–491, :509–511) and the centre of each brick taken in part (:586–588). `detached_islands` and `shave_volume` read these as removed cells and look at their face neighbours (islands.rs:169–183). The oracle gives every cell that leaves beside a cell that stays, inside each brick (fracture.ts:745–762) and across brick faces (`faceSeeds` :837–872). | Golden (distinct cells): the port gives 47 seeds against 8 185 (`warm-wall-seed-1`), 111 against 10 536 (`slab-95`), 2 against 512 (`pier`), and so on: all 14 cases with a finite reach or a mask differ. **Pier cut across its width:** from the oracle's seeds `detached_islands` finds the 5 031 cells above the cut; from the port's it finds none, so the pier's top stays standing in the air. | Step 4: in-brick marks and `faceSeeds`. The islands search's 8 192-cell cap (`world.rs:2072`) is a separate issue for the islands session: an island larger than that is never detached. |
| B5 | **No matter gate at a blast.** `explode` fractures every object whose box lies within `1.45 r` (world.rs:1785–1838), whatever its matter (steel, wood, glass), a vehicle's chassis (an object of the world, world.rs:805) and a fragment of an earlier blast (`fragment = true`, world.rs:1917) included. Actors' parts, soft bodies and decor were not checked in the port. The oracle breaks only an object whose matter near the blast (or main matter) has a `fracture` spec, and refuses the others listed in 1.4 (vw:5996–6016, :3496–3502). Glass and wood have none (golden `matters`: `fracture: null`). | Lines on both sides. The port's own `explosion_fractures_brick_wall…` test (world.rs:2788) only covers brick. | Step 8: the `fractureBody` gates and `FractureSpec` lookup (`main_matter_of`, `matter_near`). |
| B6 | **Bodies handed out in hash order.** `world.rs:1862` enumerates `out.pieces`, which comes from an `FxHashMap` (fracture.rs:604–605). The first ≤ 10 pieces with ≥ 128 cells become bodies; the others, however large, fly. The oracle sorts by count, largest first (vw:6242), in `Map` insertion order for ties (golden `pieceOrder`). The speed's `2.5 + idx % 3` (world.rs:1873) also depends on that order. | Lines on both sides. | Step 2 (pieces in the oracle's order), step 7 (`todo` sorted by count). |
| B7 | **A flying piece's feet and centre.** `compute_feet` (fracture.rs:642–701) differs from `takeOff` (vw:6387–6473). | Golden `feet`: `block-uniform` gives 8 feet against 26 (merged within 1 cm; a uniform brick's corner cells instead of its face centres). `ball`: foot 6, direction (1, 1, 1), is (0.365, 0.355, 0.345) against (0.355, 0.355, 0.355), equal scores broken differently. `wedge`: centre (0.2495, 0.1051, 0.1600) against the box's middle (0.24, 0.16, 0.16), and 16 feet against 26. A chunk therefore turns about a different point, and its first touching foot is another. | Step 7: `takeOff` line for line (26 feet, sub-block search, the box's middle). |

**Differs, not demonstrated** (no golden shows them yet):

- The seeds' sort tie-break (fracture.rs:286 against fracture.ts:156).
- A uniform brick at a volume's edge counted as 4 096 cells in a piece (fracture.rs:486–488), while `set_uniform` removes only its
  clipped count (tp-voxel volume.rs:246–258). `removed_cells` would then disagree with `solid_count`. The golden's recipes never make
  such a brick.
- The core tested before `far2` (equal unless `core > far`).
- The flying step's touch point (the `down` probe's in the oracle), `through`, the steps a tick, `Math.sin`/`Math.cos`, the dust and
  the settling rules (section 1.2).
- `shave_volume` after every blast fracture (world.rs:1849, against the oracle's `residue`).
- The support check's box after a fracture: `1.35 r` (world.rs:1949–1955) against `reach·(1 + rough/2)·1.25` (vw:6322–6328).
- `insert_brick` bumps neither the volume's `revision` nor its `dirty` set (tp-voxel volume.rs:269–293). This is harmless today:
  `VoxelObject::volume_mut` bumps the object's revision, which is what `tp-app` uploads by. Step 6 must key its revision check on the
  object's revision, not the volume's.

**Missing** (no port at all): `FractureJob` over ticks and its writes, the revision check, retries and box, masonry units, CORE in
parts, dust, lumps and the flyer class, impacts (computed, dropped at world.rs:2386), smashes (computed, dropped at world.rs:2455),
`releaseSoon` breaking a still object, emptying a body broken whole, `freezeResting`, `fragmentBudget`, the scene's fracture settings
(parsed, unread), `relaunch`, `settlePiece`.

### 3. Golden design

#### What is in `fracture-golden.json`

Rules followed: nothing depends on Rapier or a clock. Every job is stepped by count, `step(7)` until done, then again with `step(1e9)`;
the script throws if the two outputs differ. Nothing reads `voxel-world.js` except the plan capture and `takeOff`, neither of which is
ever stepped.

| Section | Cases | Dumped | Up to | Port test |
| --- | --- | --- | --- | --- |
| `matters` | concrete 12, brick 36, glass 34, wood 3 | index, density, `fracture` | — | every test checks the port palette's indices and densities |
| `draw` | 2 475 = 9 seeds (0, 1, 5, 77, −1, −5, 2³¹−1, −2³¹, 0x632be5ab) × 11 i × 5 j × 5 k | `[i, j, k, seed, value]` | — | shape only (`draw_hash` is private, step 1). The script copies `draw` from `fracture.js` and checks it against `subSeeds` (`(2d − 1)·4`, exact) and `seedReach` (`d + 0.5`, exact) for every seed. |
| `edgeFactor` | 720 = 4 seeds × 9 × 5 × 4 points, crossing lattice cells and sub-blocks | `[x, y, z, seed, value]` | — | shape only (step 1) |
| `nearest` | 7 seeds (21 numbers) with a duplicate and ties, 588 points | index | — | shape only (step 1) |
| `subSeeds` | a two-level plan on the warm-up wall (seed −77) | seeds, second-level seeds, `pieceOf` over 462 points | — | seeds compared (passes); the rest shape only (step 1) |
| `volumes` | 12 recipes | dims, every brick (`u<m>` or FNV-1a 64) | — | each test rebuilds the volume and asserts it is the oracle's |
| `cases` | 20 jobs (below) | plan, seeds, second-level seeds, each seed's reach, `planBox`, the key order of `pieces`, every piece (key, count, mass, `pieceVolume` lo/dims, bricks), writes (key, cells gone, cells left, the brick after), `job.cells`, the writes' mass, island seeds (their count as given, `faceAt`, the count of distinct cells and FNV of their sorted list; the full distinct list for `pier`), `coreParts` | the job done | seeds, pieces, what stays, `removed_cells`, island seeds, `core_parts` |
| `worldPlans` | 5 plans `fractureBody` built in a world without physics, captured as queued | object, local point, blast or energy, world seed, tick, plan | the job queued (not stepped) | shape (step 8); their jobs are the cases `world-*` |
| `feet` | `block-uniform`, `ball`, `wedge` | the box's middle, 26 feet (`takeOff` on a stub) | — | `FlyingChunk::compute_feet` |

The 20 cases:

- **The warm-up wall** of `warmJobs` (vw:6958–6967): a 6 × 6 × 2 checkerboard of uniform brick and brick with mortar rows, its plan
  with seeds 1 and 2, plus two-level variants with seeds 3, 2³¹−1 and −1 (the last two for the `seed + n` wrap).
- **The slab with a hole and a rib** from `tests/fracture.test.mjs`, dims 330 × 80 × 200, with its five plans: whole, reach 95, a
  mask of 11 × 3 × 7, rough 0.4, rough with two levels.
- **A pier** 16 × 64 × 16, cut across.
- **A glass pane**, whole, and **a wooden block**, coarse. Neither matter has `fracture` in the oracle (glass shatters, wood
  splinters); they are there for the job's infinite-reach and coarse paths.
- **The world's plans**, run on the same recipes: a blast in a concrete wall (320 × 240 × 24); a blast in a running-bond brick wall
  (288 × 192 × 16), with and without its construction bricks as `unit`; a concrete slab broken whole (160 × 16 × 160); a large one by
  whole bricks (640 × 16 × 640, 6.5 M cells); a structure's mask on the brick wall.
- **`mask-brick-coarse`:** the port's wave plan run through the oracle's job.

#### Results today (`-- --ignored`)

| Test | Result | First failing assertion |
| --- | --- | --- |
| `primitives_golden_shapes` | ok | — |
| `seeds_as_in_the_oracle` | **live**, ok (21 plans to the bit) | — |
| `pieces_as_in_the_oracle` | 12 cases same; 7 differ (24 problems) | `warm-wall-seed-1: piece -2 has 31688 cells against 28193` |
| `construction_bricks_as_in_the_oracle` | fails (27 problems) | `world-blast-brick-units: piece -2 has 19056 cells against 18636` |
| `island_seeds_as_in_the_oracle` | fails (14 cases, and the pier: 15 problems) | `warm-wall-seed-1: 47 island seeds against 8185` |
| `core_parts_as_in_the_oracle` | fails (5 problems, all from B1) | `warm-wall-seed-1: part 2 of the core differs (27960 cells against 24465)` |
| `feet_as_in_the_oracle` | fails (4 problems) | `block-uniform: 8 feet against 26` |
| `world_plans_golden_shape` | ok | — |

The 12 identical cases are `warm-wall-seed-2`, `warm-wall-split`, `warm-wall-seed-minus-1`, `slab-Infinity`, `slab-95`, `slab-180-mask`, `pier`,
`glass-pane-whole`, `wood-block-coarse`, `world-whole-concrete`, `world-whole-concrete-coarse` and `world-mask-brick`. Their counts,
bricks, mass and remainder match cell for cell.

#### What needs to become public for the tests (step 1)

`draw_hash`, `edge_noise_at` (as `edge_factor`), `nearest_seed`, and new `sub_seeds`, `piece_of` and `seed_reach` (extracted from
`execute_fracture`). They can be `pub` with `#[doc(hidden)]` if they should stay out of the API. `primitives_golden_shapes` then
compares them to the bit.

#### Still to dump (design only, not written)

- **The job over ticks** (step 6): the same cases, with the job's state after each `step(2000)` (`next`, pieces so far, writes so far).
  The port's incremental job should cut its work at the same bricks, since the work units are the oracle's.
- **The flying pieces** (step 9), as `dump_fracture_flying.mjs` → `crates/tp-world/tests/data/fracture/flying.json`:
  - Call `VoxelWorld.prototype.stepFlying` on a stub world: `granular.holderXYZ` is a floor at y < 0.16 m with a step and a wall (true
    or null), `terrain`/`physics` null, `fractureBody` records a smash and returns false, `raiseDust` records its call. The pieces are
    `VoxelObject`s from the recipes (`block-uniform`, `ball`, a 4096-cell slab), with feet from `takeOff`, launched with given velocity
    and spin over the edge, against the wall, and hard enough to smash.
  - Dump position, rotation, velocity, spin, slides and bounced each tick until settled (600 ticks at most), plus the touch point, the
    holder and the smash.
  - The port side builds the same floor as a static object in a `VoxelWorld` (`add_object` + `refresh_statics`), pushes
    `FlyingChunk`s, and calls `step_flying_chunks` with the world's `static_matter`.
  - Nothing reads a clock. Rotation needs `js_sin`/`js_cos` to match to the bit. **Unsettled:** whether `holderXYZ` on a stub and the
    port's `StaticCursor` agree on a floor's top cell (0.16 m), and whether the port's cursor treats unknown terrain columns as the
    oracle does.
- **The world's classes** (step 7): pieces made from a job (body, flyer, lumps, dust), with `fragmentBudget`, `blastBodies` and
  `fractureChunks`. This needs `stepFractures` driven without `room()`/`BLAST_READ`, which read the wall clock, so it can only be dumped
  with `legacy` `partage` set (a share of 1, `room()` always true). Even then the rng of the pieces' noise is
  `random(seed + tick + 7919)` at the tick the job finishes, so the job must finish at a known tick. Unsettled.

### 4. Port plan (smallest first)

Each step ends with `cargo test --release -p tp-physics --test fracture_oracle -- --ignored` (its named tests un-ignored) and the gates
it can move, measured A-B-A-B (invariant #11).

| Step | What it changes | Files | Tests it completes | Bench risk |
| --- | --- | --- | --- | --- |
| **1. Primitives public, seeds' tie-break** | Make `draw_hash`, `edge_factor`, `nearest_seed` public; extract `sub_seeds`, `piece_of`, `seed_reach`, `cell_reach` and `plan_box` from `execute_fracture`; sort the seeds by (rank, x, y, z). | fracture.rs, tp-physics lib.rs (exports; shared) | `primitives_golden_shapes` (made a real comparison), `seeds_as_in_the_oracle` (passes today: un-ignore it) | none |
| **2. The job's canonical output** | The candidate list as `list` (box distance, sorted keys). `FractureOutput.pieces` in insertion order, the first brick that made each piece by sorted key, which is the oracle's `Map` order (golden `pieceOrder`). Writes recorded as `(key, gone, left)`, with the volume still written in place. | fracture.rs | (prepares 3, 6, 7) | none (same cells; the bodies change order in world.rs: B6 partly fixed) |
| **3. The whole-brick test and coarse as the oracle's** | CORE only when all 8 corners lie in it; corners by seed only; rough `lo`/`hi` per brick from the lattice corners' draws; `coarse` only with an infinite reach and no mask, never with a core; `near` candidate seeds; the beyond-reach skip; 4³ sub-block factors. | fracture.rs | `pieces_as_in_the_oracle` (except units), `core_parts_as_in_the_oracle` | **collapse**: the core is a few thousand cells smaller a blast. Until step 7 the whole core is one flying chunk, so chunk sizes change, not counts. Dropping `coarse` from the structure wave (B3) makes each wave cell by cell: more work in `evaluate_damaged_structures`, which runs inside `explode` (blast ms, ungated: 56.7 ms max today), not in a tick. Measure "max blast". |
| **4. Island seeds** | In-brick marks (`mark`, the 6 faces) and `faceSeeds` across the written bricks' faces, in the oracle's order (`faceAt`). The oracle's list holds duplicates: a cell on a brick's edge is given once a face, and again if it was found inside its brick (`warm-wall-seed-1`: 8 956 given, 8 185 distinct); the test compares the distinct cells, so the port may keep the list as given. world.rs passes them as they are to `shave_volume` and `detached_islands`. | fracture.rs, world.rs (shared) | `island_seeds_as_in_the_oracle` | **collapse**: 100 to 200 times more seeds, so `detached_islands` does more work inside `explode` (blast ms) and in `fire_islands` (a tick). It finds more islands cut off (the pier's top), so more pieces: bodies ≤ 6 an object, the rest flying chunks. That raises the counts and, through contacts, p99 and max. Islands over 8 192 cells are still kept (the islands session's cap). |
| **5. Masonry units** | `unit`, `holds_units`, `unit_seed`: a construction brick goes whole with its centre's piece. The world passes the generator's `masonry_unit` (tp-scene geometry.rs:3402, tiling.rs:2355), shifted by the object's `shift`. | fracture.rs, world.rs, **object.rs** (the generator's unit reachable from a `VoxelObject`; the regional objects session's file) | `construction_bricks_as_in_the_oracle` | Only objects made from geometry documents with masonry: none in the collapse tower (hand-built uniform bricks). |
| **6. `FractureJob` over ticks** | `FractureJob { plan, seeds, subs, reach1, keys, next, pieces, writes, cells, island_seeds, revision, done, failed }` with `step(most)` in work units (1, `WHOLE_BRICK` 8, `CELL_BRICK` 200), pure. World: a queue `fractures` stepped in `VoxelWorld::step` with `FRACTURE_WORK` (2000) units a tick, one entry at a time as `stepFractures` chooses it; the object's revision checked (`failed`, three retries); `box`/`meets` against written chunks; the object written once at the end (as `writeBricks`), through `volume_mut` (the object's revision), then `static_objects_dirty` for a static object (`TerrainStream::mark_written` is the terrain's, invariant #12, not an object's). **Departure, to be stated:** no `BLAST_READ` floor and no `room()`, because simulation must not read a clock (`StepRules`, invariant #10). The job advances by units only, so the tick a blast's pieces appear is deterministic and differs from the oracle's. `ExplodeReport` reports "queued", not pieces. | fracture.rs, world.rs, commands.rs (`ExplodeReport`), tp-app main.rs:395 and ui.rs:235 (stats), tools/tp-bench/src/collapse.rs | golden "job over ticks" (to dump) | **collapse, the most at risk.** The fracture's cost moves from `apply_command` (timed apart, ungated) into ticks gated at p99 ≤ 12 ms and **max ≤ 25 ms; max is already 23.5 ms**. 2000 units are 10 bricks cut cell by cell a tick; measure their cost and lower the units if max moves. Pieces appear 1 to ~30 ticks after the blast, so the first contacts spread over ticks; this may lower max. **The bench's exit code** requires `spawned_bodies + spawned_flying_chunks > 0` from the `ExplodeReport`, which would be 0: count from world stats (`stats.fracture_pieces` cumulative) in the same step. |
| **7. Pieces into the world as the oracle's** | `todo` sorted by count; CORE through `core_parts`; ≤ `RUBBLE_VOXELS` → dust (one debris particle a piece); bodies (`blastBodies` 4 for a blast, `fractureBodies` 12 otherwise, within `fragmentBudget` 16, `freezeResting`); flyers (`fractureChunks` 36, or all of a wave's pieces, ≥ `CHUNK_CELLS`); the rest lumps over the ticks (`throwLumps` → `granular.throw_grain`); speeds through `pendingFragments`, `openSides`, `sidePush`. `takeOff`'s feet and tumble. The scene's `WorldSettings` read. | world.rs, fracture.rs (`compute_feet`), granular.rs / loose.rs (lumps; the loose-grains session's), tp-scene format.rs (read only) | `feet_as_in_the_oracle` | **collapse counts change a lot.** Bodies drop to ≤ 4 a blast (20 today, cumulative), and flying chunks to pieces ≥ 4 096 cells (165 today, mostly small pieces and cores). The rest become grains (lumps): grain steps in every tick raise p50/p95. The gate's pass needs pieces > 0: still met by bodies. |
| **8. The call sites' plans and gates** | `fracture_body(o, local, energy, blast, still, most)`: the gates of vw:5996–6016; the `FractureSpec` of `matter_near` / `main_matter_of`; the oracle's seed formula; a blast's plan (reach and core from the matter, spacing from its pieces, most 16, rough 0.3, split 3 within half the reach); a whole body's (fine from the energy, most 48, coarse past 12 × `LUMP_CELLS`); a wave's (mask, most 48, reach `radius + 27.84`, no coarse). Impacts wired (`impacts` → `fracture_body`, brittle → `shatter`, which is another module). | world.rs, rapier_world.rs (impact list with `f.speed`), structure.rs (wave radius) | `world_plans_golden_shape` (made a comparison in a tp-world test) | **collapse**: the tower's main matter is concrete (256 slab bricks against 224 wall bricks), so at r = 0.52 m the reach goes from 70.2 to 88.4 voxels (×1.26, about 2 times the volume), the core from 28.6 to 26 (brick near the blast), the spacing from 23.4 to 35, the seeds from 24 to 16 and the split from 4 to 3. More cells leave each blast, so "removed/collapsed" grows and the tower may fall sooner (more wave work). Fragments are no longer broken again (`rebrise`). |
| **9. Flying pieces as `stepFlying`; smashes** | `min(8, tick − at)` steps; spin with `js_sin`/`js_cos`; `touchAt` from the last probe; `through`; `holderBelow` from the object's box; the smash wired to `fracture_body(still, most)`; landing as the oracle's (all settle into static matter with `restsOn`; dust past 20 000 cells); `removeFragment` past `killY`; `relaunch`. | fracture.rs, world.rs, static matter (settled chunks) | flying golden (to dump) | **collapse**: every settled chunk becomes static matter. The cap of 16 (world.rs:2479) was a fix for 150 small chunks in one 4 m grid cell; after step 7 only pieces ≥ 4 096 cells fly, so far fewer, but measure. Smashes add fractures after landing (more ticks with job work). |

**Shared files.**

- `crates/tp-world/src/world.rs`: every session; steps 4 and 6–9.
- `crates/tp-physics/src/lib.rs`: exports; steps 1 and 6.
- `crates/tp-world/src/object.rs`: the regional objects session. Step 5 needs the generator's masonry unit, and step 6 needs
  `fracturing`, `broken_at` and `broken_of` fields.
- `crates/tp-physics/src/islands.rs`: the 8 192 cap. Not changed here.
- `crates/tp-physics/src/granular.rs` and `crates/tp-world/src/loose.rs`: lumps, step 7.
- `crates/tp-world/src/commands.rs` and `tp-app`: the report and stats, step 6.
- `tools/tp-bench/src/collapse.rs` (the bench lives under `tools/`, not `crates/tp-bench/src/`): its exit condition, step 6.
- `tp-render`: no change needed (dust events keep their form).

**Rules from the oracle's notes** (its `AGENTS.md`: phase 33.3 ~3231, session 86 ~3052, 33.5 bis ~3155, 33.4 ~3210, 33.1 ~3275,
session 87 ~3293) that the steps keep:

- 33.3: the job is pure and reads the volume only, cell by cell as the slow reference of `tests/fracture.test.mjs`. Any speed-up
  (candidate seeds, the brick's noise bounds) must give the same cells, first of equals kept. Its budget is in work units
  (`FRACTURE_WORK`), "never in milliseconds", which supports step 6's departure from `BLAST_READ`. Its writes are what `writeBricks`
  takes; its island seeds are the cells that leave beside one that stays. Nothing disappears: pieces, flying blocks and declared dust
  add up to the cells that left. Bodies are bounded; a piece with no room flies, never becomes a body because it is large. A piece is
  not broken again within `FRACTURE_REST`.
- Session 86: a blast's fracture is never refused because one is running on the object; it waits, two at most per object. Every rule
  of a plan's reach lives in `seedReach`/`cellReach` (and the reference's `inPlan`). `blastBodies` is 4. A flying piece's holder is
  read with `holderXYZ`, never `solidXYZ`, and `restsOn` names it. A piece freezes only where it cannot go down. A landing raises
  dust only past 20 000 cells.
- 33.5 bis: a flying piece is not static matter while it flies; it moves one 1/60 s step a tick gone by, 8 at most; 26 feet;
  `fractureChunks` bounds them; pieces under `CHUNK_CELLS` stay lumps. A still object's pieces go `through` it, its stubs
  (`stubOf`) and their fellows (`brokenOf`); every new static piece of a bearing object carries `stubOf` or `parentId`.
- 33.4: the pieces of one fracture never touch each other as bodies (`brokenOf`, inherited; the port's `spawn_group`/`parent_id`
  filter is close); a frozen piece is woken through `releaseSoon`.
- Session 87 (33.10): every new rule of `FractureJob.step` keeps a brick's read independent of the others (it depends on the plan only),
  which is what lets step 6 cut the work anywhere. The second level stays a Voronoi diagram inside a Voronoi cell (convex), so the
  whole-brick shortcut stays exact. Core parts are never bodies; a piece that smashes breaks into a few pieces that fly, never lumps;
  all of a wave's pieces fly; a still fracture has no bodies; pieces keep `PIECE_POINTS` (512) contact points.

**Regional objects** (`runFractureTask`, `ChunkPool.fracture`, `adopt`, `part`/`margin`, `beyond`, `ahead`/prefetch, `narrowTo`,
`readsAway`, `regionalFractures`): another session's area. The job of step 6 should keep room for `adopt` (its writes and pieces in the
same form) and for `ensure` (a brick generated when first read).

## Structure (`structure.rs` against `structure.ts`)

Oracle: `C:\Development\Projects\test-voxel-engine` at 5accab5 (read-only). Port: worktree `physics-port-plan-48e15d` at 23f99ed.
Paths below: oracle `src/engine/physics/structure.ts` = **S.ts**, `src/engine/world/voxel-world.ts` = **VW.ts**; port
`crates/tp-physics/src/structure.rs` = **S.rs**, `crates/tp-world/src/world.rs` = **W.rs**.

### Summary

- **The lattice and its solve are the oracle's, sweep for sweep.** The 30 lattices set by hand (the oracle's own random lattices:
  seats, needs, frees, rests, spans, margins drawn) solve to the bit: the same cells give way, in the same order, the same state and
  load of every cell, the same tipped layer. In the 29 read cases and the 52 solves that follow their waves (12 cases go on wave
  by wave), every cell that gives way, every count of states, every tipped layer and every wave's mask and centre is the oracle's
  (the 29 first solves: every cell's state too).
- **What differs is around the solve:**
  - the read's summation order: the mass is off in its last bit, and so are the loads;
  - the wave's radius: `sqrt` where the oracle uses `Math.hypot`;
  - the world's rules: strength × 1 and margin 1.15, where the oracle's are × 0.12 (`test-city` × 0.17) and margin 1.5;
  - which objects get a lattice, and whether it is calibrated;
  - when it is solved: inside the blast's tick, and only after explosions and fire;
  - the wave's size: 32 cells, against 512;
  - no wave by wave collapse.
- **Context:** `CAPTAINS_LOG.md:151-153` lists structure among the modules whose gates (`collapse`) are the port's own bounds, not
  the oracle's results; this is the first golden for it.
- **Golden:** `tools/oracle/dump_structure.mjs` → `crates/tp-physics/tests/data/structure/structure-golden.json` (1.30 MB,
  deterministic: run twice, byte-identical). **Test:** `crates/tp-physics/tests/structure_oracle.rs`, 9 tests, all ignored. Run
  with `--ignored`:
  - 3 pass today (the lattices set by hand, the calibrations, `test-city`'s volumes);
  - 6 fail, each on a demonstrated bug.

### 1. Function-by-function comparison

#### 1.1 Constants and settings

| Name | Oracle | Port | Status |
| --- | --- | --- | --- |
| Lattice cell | `STRUCT = 32` voxels (S.ts:24) | `STRUCT_CELL = 32` (S.rs:18) | same |
| Solid share | `SOLID = 1/64` (S.ts:28) | `SOLID_SHARE: f32 = 1/64` (S.rs:20) | same: compared against `f32` values; 1/64 is exact in both |
| Bearing share | `BEARS = 0.1` (S.ts:29), compared with `Float32Array` halves promoted to `f64` | `BEARS_SHARE: f32 = 0.10` (S.rs:22), compared in `f32` | same: `0.1_f32` (0.100000001) is the smallest `f32` at or above 0.1, so `h >= 0.1_f32` ⇔ `h >= 0.1_f64` for every `f32` half `h` |
| Cell area | `(STRUCT * 0.01) ** 2` (S.ts:30) | `0.32 * 0.32` (S.rs:23) | same bits (checked under Node: `(32*0.01)**2 === 0.32*0.32`, 0.1024) |
| Gravity | `G = 9.81` (S.ts:31) | `GRAVITY = 9.81` (S.rs:24) | same |
| Strength scale | `world.structure.strength` 0.12 (VW.ts:2832); a scene's `world.structure` overrides it (`scene.ts:615`; `test-city`: 0.17) | `from_palette` → 1.0 (S.rs:43-45); the world calls it (W.rs:764, :2005); `WorldSettings.structure` is parsed as an untyped `Value` and never read (`tp-scene/src/format.rs:764`) | **bug B1** |
| Margin | `world.structure.margin` 1.5 (VW.ts:2832), `rules.margin ?? 1` in the solve (S.ts:239) | `margin: 1.15` (S.rs:54) | **bug B1** |
| Wave size | `STRUCT_WAVE = 512` (VW.ts:116), regional objects `regionalWave` 4096 (VW.ts:2832, :5789) | `build_wave(&failed, 32)` (W.rs:2026) | **bug B2** |
| Solve delay | `structure.delay` 0.08 s → `max(1, round(0.08 × 60))` = 5 ticks after the first sight of a loss (VW.ts:5703, :5765) | none: solved in the blast's tick | differs D2 |
| Solve spacing | `STRUCT_EVERY = 15` ticks between two solves of an object (VW.ts:113, :5765) | none | differs D2 |
| Read work a tick | `STRUCT_CHUNKS = 32` chunks before a solve; `STRUCT_IDLE = 8` while idle (VW.ts:148, :155); `STRUCT_KEYS = 16384` design bricks a call (VW.ts:150) | whole read at each evaluation | differs D2 |
| Solve work a tick | `STRUCT_VISITS = 32768` cells (rules' `budget`, VW.ts:154, :5905); `STRUCT_CELLS = 4096` with the legacy slow solve (VW.ts:156, :5749) | whole solve in one call | simplified (same results) |
| Wave push | `STRUCT_PUSH = 0.5` (VW.ts:114, :5791) | none (the port's `FracturePlan` has no force) | differs D3 |
| Wave reach | `(radius + STRUCT × 0.87) × 0.01` m, i.e. radius + 27.84 voxels (VW.ts:5791) | `radius + 32` voxels (W.rs:2029) | differs D3 |
| Other settings | `slender: 3` (VW.ts:6741), `spread: 4` (VW.ts:2832) | none | missing (step 6/7 and the islands session) |

#### 1.2 Arrays (bit-exactness, AGENTS.md invariant #14)

| Array | Oracle type (S.ts) | Port type (S.rs) | Note |
| --- | --- | --- | --- |
| `fill` | `Float32Array` (:55) | `Vec<f32>` (:81) | Sums of `count / 32768` (count ≤ 4096 an integer): every partial sum is a multiple of 2⁻¹⁵ ≤ 1, exact in `f32`. `f32` addition here equals the oracle's `f64` add then `f32` store. **Same bits** (checked by the golden's hashes). |
| `half`, `halfX`, `halfZ` | `Float32Array` (:60, :63-64) | `half_y`, `half_x`, `half_z: Vec<f32>` (:84-86) | same reasoning (`count / 16384`); same bits |
| `mass` | `Float64Array` (:56) | `Vec<f64>` (:82) | Each term is `count × density × 1e-6 × scale`, the same expression in both. The **order of the sum** is not: bug B5. |
| `matter` | `Uint8Array` (:57) | `Vec<u8>` (:83) | The matter of the cell's lowest key with matter (`from`, `Int32Array`, :67) in both (`from_key: Vec<u32>`, :87). Order-independent, same. |
| `state` | `Uint8Array` (:70) | `Vec<u8>` (:89) | same |
| `load` | `Float64Array` (:71) | `Vec<f64>` (:91) | Same sweeps in the same order. Differs only through `mass` (B5). |
| `tipped` | `number`, -1 none (:73) | `Option<usize>` (:93) | same |
| `seat` / `free` | `Uint8Array \| null` (:80, :84) | `Option<Vec<u8>>` (:95, :99) | same; the port leaves `free` `None` when empty, which solves the same as all zeros |
| `need` | `Float32Array \| null` (:81): each need rounded to `f32` | `Option<Vec<f32>>` (:97), `as f32` | same; `None` when empty (the oracle keeps zeros: same solve) |
| `dist`, `root`, `queue`, `part`, `keep`, `flood` | kept on the object (`Int32Array`, `Uint8Array`), reused by each solve (S.ts:65, :85-86, :110-112) | `Vec`s made by each `solve` (S.rs:242-244, :375, :466-467) | Same values. The port allocates them anew at each solve (perf only). |
| Rules: `strength`, `span`, `density` | `Float64Array(256)`; `Infinity` for a matter without `fracture` (VW.ts:5898-5904) | `[f64; 256]`, `[i32; 256]` with `i32::MAX / 4` for infinite, `[f64; 256]` (S.rs:30-34) | Same for every built-in and `test-city` entry (the golden's rules against `from_palette_scaled`: only the margin differs). |

#### 1.3 Functions

| Oracle (S.ts) | Port (S.rs) | Status | What differs |
| --- | --- | --- | --- |
| `StructureRules` interface (:33-50) | `StructureRules` (:27-40) | differs | No `budget` (the port solves whole). `margin` is required in the port (the oracle reads `?? 1`). |
| world `rulesOfStructure` (VW.ts:5894-5907) | `from_palette_scaled` (:47-65), `from_palette` (:43-45) | **bug B1** | The oracle multiplies by the world's scale, sets margin 1.5 and `rests` (unless the legacy furniture flag) and caches. The port defaults to scale 1 and margin 1.15 and builds anew at each blast (W.rs:2005). `span = floor(fracture.span / 32)` and the densities are the same. |
| `constructor` (:113-129) | `new` (:103-124) | same | `n = ceil(dims / 32)` in both; the port clamps dims to ≥ 1 |
| `at` (:131-133) | `index` (:127-129) | same | — |
| private `add` (:135-145) | private `add_brick` (:146-168) | same | The oracle skips a brick only when its cell index ≥ the cell count; the port checks each axis. Equal for bricks inside the volume. |
| `read` (:147-155) | `read_volume` (:171-200) | **bug B5** (order) | The oracle's whole read sums uniform bricks, then mixed ones, each in their `Map`'s insertion order. The port does the same in `FxHashMap` order. Neither is the world's order (`readChunks`: ascending key per cell). The port also counts each mixed brick's cells itself (all 4 096) where the oracle takes the cached `brickCount` and scans only to the first matter: same values, slower (D10). |
| `readChunks` (:175-212) | none | missing (step 4) | The world's read (VW.ts:5890): the dirty chunks of 64 voxels (`VoxelObject.touch`, VW.ts:822), `most` a call. Each chunk's cells are zeroed and their bricks re-added z, then y, then x: each cell's bricks in **ascending key order**. |
| `readKeys` (:166-172) | none | missing (step 8, regional) | A regional object's first lattice and its calibration, by keys and `of(key)` |
| `seats` (:94-103) | inlined at the start of `calibrate_intact` (:204-216) | same | — |
| `needs` (:105-109) | inlined in `calibrate_intact` (:222-226) | same | Each need rounded to `f32`, as the oracle's `Float32Array` |
| `frees` (:88-92) | inlined in `calibrate_intact` (:226-229) | same | — |
| world calibration (VW.ts:5823-5843: `seat = seats()`, `steps({...rules, budget})`, `needs`, `frees`) | `calibrate_intact` (:203-233) | differs | The oracle calibrates a fresh lattice read from the **design** (`designBricks`, approximate counts), regional objects only, over ticks. The port calibrates the object's own lattice on its volume as loaded, every object, in one call, without clearing `need`/`free` first (D5). Same results on the same lattice (golden: 5 calibrations pass). Who is calibrated: bug B4. |
| `solve` (:214-220) and `steps` (:226-398) | `solve` (:236-527) | same / simplified | Iteration order: five sweeps (stand and cantilever up, held from above down, loads up then down, parts and tipping, kept cells), then what gives way, layer by layer from the lowest, cells in index order (x, then z). Stopping rule: none to tune: no fixed point is iterated, each sweep is one pass; the only stops are each breadth-first queue emptying and the span limits. The oracle yields every `budget` cells (`solve` drives it to the end); the port has no yields. The yields never change the result. |
| ↳ stand and cantilever, layer by layer up (:242-265) | sweep 1 (:259-318) | same | Same stand rule (cell under holds and bears, or `seat`, or `rests` and infinite strength), same breadth-first order (−x, +x, −z, +z), same span test (`dist + 1 > span`) and face test. The port resets `dist` once per solve; the oracle resets each layer as it goes. Same. |
| ↳ held from above, top down (:266-275) | sweep 2 (:320-337) | same | `j` from `ny − 2` down to 0 in both |
| ↳ own weight, held from above up (:276-286) | sweep 3a (:340-357) | same | The port zeroes `load` first; the oracle sets every layer's loads anyway. Same. |
| ↳ hanging to root, standing down (:287-293) | sweep 3b (:358-372) | same | Same order, so the same `f64` sums |
| ↳ parts, union-find (:294-322) | sweep 4a (:374-410) | same | Root = the smallest cell of a part in both; same joins in the same order |
| ↳ tipping boxes, top down (:323-358) | sweep 4b (:412-462) | same | A JS `Map` against `FxHashMap`. Each part's box is tested on its own and the lowest tipped layer kept, so the iteration order does not matter. The mass sums run in cell order in both. |
| ↳ `tipped` (:356-358) | :462 | same | — |
| ↳ kept cells flood (`rests`, `free`) (:359-385) | sweep 5 (:464-501) | same | — |
| ↳ what gives way (:386-397) | :503-526 | same | `max(strength, need × margin) × fill × CELL_AREA`, the same association |
| `centre` (:400-406) | `center_voxels` (:132-144) | same | — |
| `wave` (:411-426) | `build_wave` (:530-556) | **bug B6** (radius); same otherwise | The oracle's radius is `Math.hypot`; the port's is `sqrt(dx² + dy² + dz²)`. Same count, mask and centre (accumulated `p / count` in the same order). The oracle's default `most` is 512; the port's caller passes 32 (B2). |
| `designBricks` (:434-474, run by `chunk-worker.ts:295-298` for `scene.ts:404` `remoteLattice`) | none | missing (another session: regional objects) | — |
| world `stepStructures` (VW.ts:5701-5797) | `evaluate_damaged_structures` (W.rs:2003-2068), structure part :2021-2068 | **bugs B2, B7**; differs D2, D3 | See 1.4 |
| world `latticeOf` (VW.ts:5801-5892) | `read_volume` at each evaluation (W.rs:2023) | differs D2 | See 1.4 |
| `scene.ts:660` (`spec.structure` → `bearing`, `world.structural`) | W.rs:346-348 (any static object of ≥ 16 384 cells), `enable_structure` (W.rs:759-771) | **bug B3** (which objects), **bug B4** (calibrated) | See 1.4 |
| VW.ts:6818 (a standing piece of a bearing object bears itself, judged once read) | none (`cut_resting.rs:90` leaves objects with a lattice out of the resting cut) | missing (step 6, with the felling session) | — |
| VW.ts:6741 (a bearing static object cut free and not slender is broken where it stands) | none | missing (islands / release session) | — |

#### 1.4 Call sites

| Question | Oracle | Port |
| --- | --- | --- |
| Which objects get a lattice | `spec.structure: true` only (`scene.ts:660`): `test-city`'s six (`building-a`/`b`/`c`, `chimney`, `slab`, `wall`), `big-city`'s regional buildings. Also the standing pieces of such an object (VW.ts:6818). Never a walk over the world's objects (oracle AGENTS.md, structural integrity rules). | Every static scene object of ≥ 16 384 solid cells (W.rs:346). `SceneObject.structure` is parsed (`format.rs:165`) and never read. `test-city`'s `castle` and `footbridge` get one, as do `lab`'s concrete floor, walls and ceiling, `test-crash`'s cast-concrete `wall`, and `test-castle`'s walls and keeps. |
| The scale and margin | The scene's `world.structure` over the defaults (`scene.ts:615`) | defaults 1.0 / 1.15, the scene's ignored |
| Calibration | A **regional** object only, on its **design** intact (`designBricks`: a mixed brick's count from 64 sample points). Over ticks (`STRUCT_KEYS` bricks, then `4 × STRUCT_VISITS` cells a call), before its first solve. Kept apart (`latticeCal`) and handed to each new lattice of the same extent (VW.ts:5865). A non-regional object is **never** calibrated. | Every lattice, at `enable_structure` (load), on the volume as loaded (W.rs:768) |
| Density scale | `o.densityScale` (scene `densityScale`, `scene.ts:639`), passed to every read | 1.0 (W.rs:767, :2023); the port's objects carry none (`BuiltObject.density_scale` dropped at W.rs:337-341) |
| When it is read | Whole when its extent changes; at load, `STRUCT_IDLE` chunks a tick, never solved then. Afterwards only the chunks written since (`touch` → `latticeDirty`), `STRUCT_CHUNKS` a tick, never during a solve. | Whole, at each evaluation, inside the blast's tick |
| When it is solved | Only once it **lost matter**: its count fell, or `lostMatter` for a regional one; set by every removing write (VW.ts:907, :1187, :1686, :1776, :6316). Then `delay` (5 ticks) after, at least `STRUCT_EVERY` (15) ticks after its last solve, and not while busy (fracturing, blasting, carving, denting, topology dirty, part search, releasing). Not while grains are over half their cap, nor while lumps wait (VW.ts:5770). The solve itself runs over ticks (`steps`, `STRUCT_VISITS` cells a tick); a result found while the object got busy is dropped and solved again. | At once, synchronously, for the objects an **explosion** or **fire** damaged (W.rs:1967, :1718), never after a dig, carve, `modify-volume`, crush or a fracture's own write (bug B7) |
| What gives way | `wave(gives, 512 or 4096)` → `fractureBody(o, centre, 0, {center, force 0.5, reach, mask})`, queued as a fracture job read over ticks (VW.ts:5788-5795). Spacing is the matter's mean piece, `most` is `fracturePieces`, rough is 0 with a mask, the seed is hashed from tick and point (VW.ts:6017-6021). Then `residue = 32` and stats. | `build_wave(32)` → `execute_fracture` at once with `fine 32, spacing 32, most 16, coarse, rough 0.2, seed tick ^ id` (W.rs:2026-2041). Every piece spawned flying (W.rs:2044-2058), a dust cloud at the object's origin (W.rs:2059-2064). |
| Wave by wave | The wave's write lowers the count, so the object is solved again 15 ticks on: the collapse goes on until a solve finds nothing (S.ts:18-19) | One wave per explosion or fire; the failing cells past the first 32 are never broken until something else damages the object (bug B2) |

### 2. Bugs in the port (demonstrated)

**B1. The world's rules: strength × 1 and margin 1.15, the scene's `world.structure` ignored.**
- Evidence:
  - Oracle: VW.ts:2832 (`strength: 0.12, margin: 1.5`), `scene.ts:615` (`test-city`: 0.17), VW.ts:5903-5905.
  - Port: W.rs:764 and :2005 (`StructureRules::from_palette`), S.rs:43-55 (scale 1.0, margin 1.15), `format.rs:764` (never read).
  - Experiment, test `the_rules_the_world_makes_give_way_as_the_oracles`: the cases solved with the rules `world.rs` makes today
    differ in 6 of 29 cases. `slab-heavy`: 0 cells give way where the oracle's 48 do (its pillars' feet). Also `storey-notched`
    0 / 3, `building-wall-cut` 0 / 18, `building-corner-cut` 6 / 26, and the latter two calibrated alike. A building the oracle
    breaks stands in the port.
  - Test `rules_are_the_worlds`: margin 1.15 against 1.5. Every strength, span and density is the oracle's once scaled by 0.17,
    for the built-in palette and `test-city`'s.
- Fix (step 5): world settings from the scene (strength 0.12, delay 0.08, slender 3, spread 4, margin 1.5, wave 512, regional
  wave 4096), a margin argument, rules cached as `rulesOfStructure`.

**B2. A wave is 32 cells, and the collapse never goes on.**
- Evidence:
  - Port: W.rs:2026 `build_wave(&failed, 32)`; the only callers of `evaluate_damaged_structures` are W.rs:1718 (fire) and :1967
    (explosion), and nothing solves an object again after its wave is written.
  - Oracle: VW.ts:5789 (`structure.wave` 512), VW.ts:5736-5738 (the wave's write lowers the count → solved again).
  - In the golden, cells still joined to what stands give way: `slab-pillars-3`, 84 at once in the oracle, against `min(32, 84)` =
    32 in the port. The 84 are: the 5 standing cells of the tipping layer 3, the far pillar's 24 cells above it (layers 4–9), and
    55 cells of the slab past concrete's span (layer 10). Lowest layer first, the port's 32 are the first two groups and 3 slab
    cells. The 52 other slab cells stay up until the next blast or fire: they are joined to the slab, so the island pass
    (W.rs:2071) does not take them.
  - The golden's sequences show the oracle going on: `slab-heavy` (the pillars' feet overloaded) 48 → 41 → 170 → 0;
    `building-corner-cut` 26 → 91 → 36 → … (12 waves and still going); `building-ground-floor-cut` 5 100 → 4 588 → … → 492 → 0
    (ten waves of 512). The port stops after the first, of 32.
  - (Matter cut off whole, `chimney-cut` or `wall-cut`, is first the island pass's in both engines; the oracle's lattice waits
    while its object's topology is dirty, VW.ts:5742. Not an example of this bug.)
- Fix: step 3 (the size from the world's settings), step 7 (solved again once written).

**B3. Every large static object gets a lattice; the scene's flag is ignored.**
- Evidence:
  - Port: W.rs:346 (`mode == Static && solid_count >= 16_384`); `SceneObject.structure` (`format.rs:165`) is never read (grep
    `\.structure\b`: only the object's lattice field, W.rs:769, :2022, :2067, `cut_resting.rs:90`).
  - Oracle: `scene.ts:660`, and its structural integrity rules (oracle AGENTS.md: "never a walk over the world's objects").
- Consequences (by the lines):
  - Every static scene object of 16 384 cells or more gets a lattice: `test-city`'s unflagged `castle` and `footbridge`, `lab`'s
    concrete room (floor, four walls, ceiling), `test-crash`'s cast-concrete wall, `test-castle`'s walls and keeps. A blast on one
    solves it, and its cells of a matter with `fracture` (concrete, stone, limestone, brick) can give way, which never happens in
    the oracle.
  - Every such object that rests on something is also left out of the resting cut (`cut_resting.rs:90`).
- Fix: step 6.

**B4. The port calibrates objects the oracle never calibrates.**
- Evidence:
  - Port: W.rs:768 (`calibrate_intact` on every lattice).
  - Oracle: VW.ts:5807-5844, a regional object only (`o.regional && v instanceof RegionalVolume`); `test-city`'s objects are not.
  - Golden: `building-corner-cut`. The first solve gives the same 26 cells, but 100 cells stand on seats that the oracle's
    lattice hangs (states 3 968 / 2 493 against 4 068 / 2 393). From the second wave on the collapse differs: oracle (uncalibrated)
    26 → 91 → 36 → 58 → 104 → 144 → 58 → 72 → 112 → 91 → 161 → 4 525 → 4 013; port (calibrated) 26 → 91 → 28 → 45 → 51 → 148 → 70
    → 64 → 79 → 62 → 61 → 72 → 86. `building-a`'s calibration has 588 seats; `chimney`'s has 24.
- Fix: step 6 (calibration for regional objects only, from their design: step 8).

**B5. `read_volume` sums a cell's bricks in hash order; the world's read sums them in ascending key order.**
- Evidence:
  - Port: S.rs:180-199 (`FxHashMap`, uniform first).
  - Oracle: the world reads by `readChunks` (VW.ts:5879, :5890; S.ts:191-209: a chunk's bricks z, then y, then x, so each cell's
    bricks in ascending key order).
  - Test `lattices_read_as_the_oracles`: `wall-intact`, 31 of 130 cells' mass differs in its last bit (cell 3:
    22.294600000000003 against 22.2946). The same in 16 of 29 cases (the wall's, `chimney-notched`, the building's).
  - Test `cases_solve_as_the_oracles`: their loads then differ (`wall-intact`: 7 cells, cell 102 off by one ULP).
  - Both tests sum each cell's bricks in ascending key order as a check. The mass and every load are then the oracle's to the bit
    in every case.
  - The oracle's own whole `read` (map order) differs from its `readChunks` in 10 of the wall's cells and 133 of the building's
    (the golden's `wholeReadMassDiffers`): the order is the world's, not an accident.
  - No cell that gives way changed in any case: a last-bit bug, at a threshold only.
- Fix (step 2): read the keys sorted (or per cell, its bricks in key order); count a mixed brick by its cached count and scan to
  its first matter only.

**B6. The wave's radius by `sqrt` of the squares, not `Math.hypot`.**
- Evidence:
  - Port: S.rs:544-547.
  - Oracle: S.ts:423 (`Math.hypot`).
  - Test `waves_as_the_oracles`: 5 first waves differ in the last bit, e.g. `slab-heavy` 321.4218411993808 against
    321.4218411993809. 5 later waves differ too (`wave_sequences_as_the_oracles`).
  - `tp_scene::models::gltf::js_hypot` (V8's scaled sum, already used by `fire.rs`) gives the oracle's radius in all 10.
- Effect: the wave's fracture reach (B2's plan), in its last bit.
- Fix: step 3.

**B7. Only explosions and fire solve a lattice.**
- Evidence:
  - Port: W.rs:1718 and :1967 are the only callers. A dig, a carve, `modify-volume`, a vehicle's crush, a fracture's own write
    never reach `evaluate_damaged_structures`.
  - Oracle: every write that removes matter counts (the count at VW.ts:5738; `lostMatter` at VW.ts:907, :1187, :1686, :1776,
    :6316). The oracle's own test digs through the slab's pillars and expects it to break (`tests/structure.test.mjs:117-162`), as
    its collapse scenarios cut by `modify-volume` (`tests/collapse-scenarios.mjs`: the one-pillar, three-pillar, all-pillars,
    ground-floor and chimney-notch scenarios).
- Fix: step 7.

### 3. Differs (not demonstrated as wrong behaviour)

- **D1 Density scale**: 1.0 in the port (W.rs:767, :2023), `o.densityScale` in the oracle; no `test-city` object sets one (all 1).
  Step 6.
- **D2 Timing**: read and solve inside the blast's tick against the oracle's:
  - delay (5 ticks) and `STRUCT_EVERY` (15);
  - busy checks and the grains/lumps gates;
  - dirty chunks read `STRUCT_CHUNKS` a tick;
  - a solve spread over ticks.

  The results of a solve are the same; when it happens, and on which state of the object, differ. Step 7.
- **D3 The wave's fracture**: reach + 32 against + 27.84 voxels, spacing 32 against the matter's mean piece, `most` 16 against
  `fracturePieces`, `coarse` and rough 0.2 set (both are ignored with a mask, in the oracle at least), seed, no push (0.5 m/s).
  Synchronous against a queued job read over ticks; all pieces flying against the oracle's bodies, pieces and lumps; dust at the
  object's origin. The fracture session's area; step 7 calls its `fracture_body`.
- **D4** `need`/`free` `None` against all-zero arrays: same solve.
- **D5** `calibrate_intact` keeps any earlier `need`/`free` during its solve (S.rs:217): a second calibration would solve with the
  first's; the oracle calibrates a fresh lattice. Not reached today (called once).
- **D6** No legacy flags (`no_tip`, `rests` fixed): by design.
- **D7** A bearing object cut free and not slender is broken where it stands (VW.ts:6741); a standing piece of one bears itself
  (VW.ts:6818). The port has neither; its lattice objects split by `detached_islands` (W.rs:2071-2079). Islands/felling sessions.
- **D8** Regional objects: `designBricks` (chunk worker), `remoteLattice`, `readKeys`, the calibration over ticks: another session.
- **D9** `tipped` as `Option<usize>` against -1: same.
- **D10 Perf**:
  - `read_volume` reads every cell of each mixed brick (S.rs:186-195), where the oracle takes the cached count and stops at the
    first matter. Building A has 12 312 mixed bricks, so about 50 M cells are read per evaluation, in the blast's tick (not
    measured).
  - `solve` allocates its working arrays at each call.
  - The bench's tower is all uniform bricks: no effect there.

### 4. Golden design

No world is stepped, there is no physics (nothing depends on Rapier) and no clock: every budget in the oracle's path is a count
(`budget: 0` in the dump; a solve's result does not depend on its budget), and the dump never enters `fractureBody` (its job's
read is budgeted in ms, `BLAST_READ`). The instant: the solve's result and the wave's description. Beyond the wave, the dump empties
the bricks of the wave's cells itself, as a stand-in for the fracture's write (`fracture.ts:520`: a mask's bricks go whole) and reads
and solves again: a deterministic wave-by-wave sequence of the lattice alone.

**`lattices`** (30): the oracle's own random lattices (`tests/structure.test.mjs:28-60`, seeds 1–30, made before any scene is
loaded, so that the palette is the 37 built-in entries and the draws are the test's).
- What is set: dims 3–8 × 2–7 × 3–8 cells; fill, halves, matter (concrete, brick, steel), mass. Every other seed is calibrated, with
  seats, needs and frees drawn.
- Rules: random strengths and spans, margin 1–2, `rests` every third seed.
- Dumped: inputs and outputs as base64 typed arrays (the cells that give way, `state`, `load`, `tipped`).
- The solve in isolation: 917 cells give way in all.

**`objects`** (5), as the bricks the lattice reads: `[key, count × 256 + first matter]`, keys ascending.

| Object | Dims (voxels) | Cells | Bricks | Note |
| --- | --- | --- | --- | --- |
| `test-city` `wall` | 400 × 320 × 16 | 13 × 10 × 1 | 500 | mixed, brick and mortar |
| `test-city` `slab` | 400 × 336 × 400 | 13 × 11 × 13 | 945 | uniform |
| `test-city` `chimney` | 224 × 1 008 × 224 | 7 × 32 × 7 | 4 648 | mixed |
| `test-city` `building-a` | 960 × 976 × 960 | 30 × 31 × 30 | 28 764 (12 312 mixed) | — |
| `storey` | 640 × 192 × 64 | 20 × 6 × 2 | 464 | Made here by boxes so that its calibration is not empty (8 seats, 20 needs, 12 frees at density × 100): a raised concrete floor of 16 cm (its cells' lower halves empty), two brick walls, a brick floor of 20 cells (its middle beyond brick's 7-cell span), a block on it. |

The Rust test rebuilds each volume from the table (`count` cells of the first matter at the start of each brick). That is exactly
what the lattice reads, so no scene and no generator is needed. A separate test checks that the port's own `test-city` volumes
have these tables.

**`calibrations`** (5: storey, wall, slab, chimney, building A), sparse: the seated cells, each need (`f32`), the free cells, and
the intact solve's cells. Made as the oracle does: `seats`, `solve` (no need/free), `needs`, `frees`.

**`cases`** (29): an object, boxes of voxels cut (`set(x, y, z, 0)`; most are the oracle's collapse scenarios in the object's
voxels), a density scale, a calibration or none.

| Group | Cases |
| --- | --- |
| Wall | intact; holed at the base; notched (3/4 of its length) → tips at layer 3; cut through → 78 cells |
| Slab | intact; one pillar cut (the one-pillar scenario); three (the three-pillar one) → tips at layer 3, 84 cells; four (the all-pillars one); heavy (density × 40: the pillars' feet overloaded, 48) |
| Chimney | intact; notched (the chimney-notch scenario: 3/4 of its section, 40 cm high) → tips at layer 2; cut through → 496 cells |
| Storey | intact uncalibrated (56); calibrated (0); sapped (20, tips); notched (3); sapped uncalibrated (52) |
| Building A | intact; calibrated; one ground-floor wall cut (18); a corner's two walls (26); the whole ground floor (the ground-floor scenario: 5 100) and calibrated |
| Calibrated `test-city` | `wall-notched`, `wall-cut`, `slab-pillars-3`, `chimney-notched`, `building-wall-cut`, `building-corner-cut` |

Per case:
- the bricks changed from the object's table;
- the lattice's hashes (FNV-1a 64 of each array's bytes), and the whole arrays when ≤ 512 cells or the object intact ≤ 2 048 cells;
- how many cells' mass the oracle's own whole `read` gives otherwise;
- the solve: the cells that give way (all, in order), `tipped`, the count of each state, `state` (whole ≤ 2 048 cells, else a
  hash), `load` (whole ≤ 2 048 cells) and its hash;
- the wave (512): count, mask hash, centre, radius;
- for 12 cases the sequence (up to 12 waves; 52 solves after a wave in all, 42 of them with a wave of their own): voxels left, the cells that give way (count and hash), `tipped`, states, load hash, the
  wave.

**Size and determinism.** 1 302 KB. The building's table is 300 KB; its `state` and `load` are hashed. `node
tools/oracle/dump_structure.mjs` from the worktree root, about 8 s; two runs are byte-identical (checked three times). Output path
relative to the script (`fileURLToPath(new URL('../../crates/tp-physics/tests/data/structure/structure-golden.json',
import.meta.url))`), or the first argument.

### 5. The Rust test (`crates/tp-physics/tests/structure_oracle.rs`)

- Builds with `cargo test --release -p tp-physics --test structure_oracle --no-run` against today's API: `StructureNet` fields,
  `read_volume`, `solve`, `calibrate_intact`, `build_wave`, `StructureRules` fields, `from_palette`, `from_palette_scaled`,
  `SparseVolume::insert_brick`, `tp_scene::load_scene` / `build_scene_objects`.
- Reads the golden at run time and skips with an `eprintln` when it is missing. The tests that need the oracle's scenes skip
  without them, or (rules) fall back to the built-in palette.
- Each test collects every problem, then panics with the count and the first 16.
- Run: `cargo test --release -p tp-physics --test structure_oracle -- --ignored --test-threads=1`.

| Test | Compares | Ignored until | Today |
| --- | --- | --- | --- |
| `lattices_set_by_hand_solve_as_the_oracles` | 30 lattices: the cells that give way, `tipped`, `state`, `load` bits | step 1 | **passes** |
| `lattices_read_as_the_oracles` | each case's lattice hashes (fill, 3 halves, matter, mass), the first differing cell where whole | step 2 | fails: `wall-intact: mass differs (31 cells, the first 3: 22.294600000000003 against 22.2946); summed in ascending key order: the oracle's` (16 cases, mass only) |
| `cases_solve_as_the_oracles` | the cells that give way, `tipped`, `state`, `load` bits | step 2 | fails: `wall-intact: load differs (7 cells, the first 102, one ULP); with the mass in ascending key order: the oracle's` (14 cases, load only; every cell that gives way and every state is the oracle's) |
| `calibrations_as_the_oracles` | `calibrate_intact`: seat, need (`f32` bits), free | step 1 (step 4 splits the API) | **passes** |
| `waves_as_the_oracles` | the first wave from the oracle's cells: count, mask, centre and radius bits | step 3 | fails: `slab-heavy: radius 321.4218411993808 against 321.4218411993809 (by js_hypot: the oracle's)` (5 cases, radius only) |
| `wave_sequences_as_the_oracles` | the waves that follow, each wave's bricks emptied: voxels left, the cells that give way (count and hash), `tipped`, the count of each state, load hash, the wave | step 3 (with step 2) | fails: `wall-notched: after wave 0: load differs`. 48 problems, loads and 5 radii only; every count, cell, state count, mask and centre matches. |
| `rules_are_the_worlds` | `from_palette_scaled(palette, 0.17)` against the oracle's rules, built-in and `test-city` palettes: strength bits, span, density, margin, `rests`, no tip | step 5 | fails: `built-in: margin 1.15 against 1.5` (margin only) |
| `the_rules_the_world_makes_give_way_as_the_oracles` | the cases solved with `from_palette(&test-city palette)` as `world.rs` does | step 5 | fails: `slab-heavy: 0 cells give way against 48` (6 cases) |
| `test_city_volumes_are_the_goldens` | the port's own `test-city` wall, slab, chimney, building A (`build_scene_objects`, `materialize`) as bricks against the golden's tables | step 1 | **passes** (the port generates the oracle's volumes, so the tables stand for them) |

**First failing assertion** (`--test-threads=1`, in name order): `cases_solve_as_the_oracles`, case `wall-intact`, the load of
cell 102 (bits 4648953085951726599 against …598). Its cause is the read's (`lattices_read_as_the_oracles`: the mass of cell 3,
22.294600000000003 against 22.2946), fixed by summing each cell's bricks in ascending key order (the test's check gives the
oracle's mass and loads then).

### 6. Port plan (smallest first)

Each step names its files, the tests it un-ignores, and the `collapse` bench bounds it could move. Bench:
`tools/tp-bench/src/collapse.rs` (the path is `tools/`, not `crates/`).
- What it builds: a 128 × 192 × 128 tower (lattice 4 × 6 × 4 = 96 cells), all uniform bricks: brick walls of 16 cm, concrete slabs
  at brick layers 0, 4, 8, 11. `enable_structure` (so calibrated), 10 warm-up ticks, 3 blasts (ticks 0, 12, 24; 0.52 m, force
  1 800), 300 ticks.
- Last recorded (CAPTAINS_LOG.md:37): 1.23 M voxels collapsed, 20 bodies + 165 flying chunks, max blast 56.71 ms, tick p50 0.800 /
  p95 1.567 / p99 3.305 / max 23.493 ms, rhythm 11.35×.
- Gate: p99 ≤ 12 ms, max ≤ 25 ms, which only prints PASS/WARN. The exit code fails only when nothing was removed or no body or
  chunk spawned.
- Max is within 1.5 ms of its bound: any step that adds fracture work to a tick risks it.

1. **Adopt the golden** (no engine change; **done on this branch**, its three tests live): `tools/oracle/dump_structure.mjs`, the golden, `structure_oracle.rs`; a README row.
   - Un-ignore: `lattices_set_by_hand_solve_as_the_oracles`, `calibrations_as_the_oracles`, `test_city_volumes_are_the_goldens`.
   - Bench: none.
2. **Read in the world's order** (`structure.rs` only): `read_volume` adds each cell's bricks in ascending key order (collect the
   keys of `uniform` and `bricks`, sort, add), each mixed brick by its cached count (`brick_count_ref`) and its first matter
   (scan to the first non-zero cell).
   - Un-ignore: `lattices_read_as_the_oracles`, `cases_solve_as_the_oracles`.
   - Risk: a sort of the object's brick keys per read, but no longer 4 096 reads per mixed brick: net faster for a building
     (D10).
   - Bench: the tower is all uniform: no measurable change expected (A-B-A-B anyway).
3. **The wave as the oracle's**: radius by `js_hypot` (`tp_scene::models::gltf::js_hypot`, or `tp_math`'s if the JS-math work moves
   it there); the world passes the wave size (512, regional 4 096) instead of 32 (W.rs:2026).
   - Un-ignore: `waves_as_the_oracles`, `wave_sequences_as_the_oracles` (with step 2).
   - Files: `structure.rs`, `world.rs` (shared).
   - Bench: all of the tower's failing cells (up to its 96) break in the blast's fracture instead of 32. **Max blast** and the
     pieces spawned go up, then the ticks after (contacts: **p99, max**); counts (collapsed voxels, bodies, chunks) change.
4. **The oracle's API** (`structure.rs`), results unchanged:
   - `seats()`, `needs(&gives)`, `frees(&gives)` as functions; `calibrate_intact` becomes them and clears `need`/`free` first
     (D5);
   - `read_chunks(&vol, density, scale, &mut dirty, most)`: zero the chunk's cells, re-add its bricks z, y, x;
   - `read_keys(keys, from, to, of, …)` for step 8;
   - a resumable solve (`StructureSolve` with a layer cursor and a cell budget, `solve` driving it to the end).
   - Tests: a new one that reading the dirty chunks after a cut gives the whole read's lattice to the bit (the oracle's own check,
     `tests/structure.test.mjs:163-169`); a budgeted solve's result against `solve`'s on the golden's lattices.
   - Bench: none (not yet called).
5. **The world's rules**:
   - Typed `WorldSettings.structure` (`tp-scene/src/format.rs:764`, shared with the scene sessions): strength, delay, slender,
     spread, margin, wave, regional wave; the oracle's defaults 0.12, 0.08, 3, 4, 1.5, 512, 4 096.
   - On `VoxelWorld`, `rules_of_structure()` cached on the palette's length, the scale, the margin (VW.ts:5894-5907).
   - `from_palette_scaled(palette, scale, margin)`.
   - Un-ignore: `rules_are_the_worlds`, `the_rules_the_world_makes_give_way_as_the_oracles`. Both are re-pointed in this step: the
     first at the new `from_palette_scaled(palette, scale, margin)`, the second at the world's rule maker (it calls `from_palette`
     as `world.rs` does today, which the step replaces).
   - Files: `format.rs`, `world.rs`, `structure.rs`.
   - Bench: it loads no scene, so strength becomes × 0.12 (8.3 × weaker) and margin 1.5. Estimated: the whole tower weighs about
     40 kN, while a foot cell's limit is about 230 kN (concrete, its lowest brick; fill 0.75 to 0.875), so it still stands.
     Sapped, more cells may be overloaded: **counts** move; more fracture work at the blasts (**max blast**) and after (**p99**).
6. **The objects that bear themselves**:
   - A `bearing` flag on `VoxelObject` (`object.rs`, shared) set from `SceneObject.structure` (W.rs:346 instead of the cell
     count), and a `structural` list.
   - The object's `density_scale`, carried from `BuiltObject` (W.rs:337-341).
   - No calibration for a non-regional object (calibration stays for regional objects, step 8).
   - A standing piece of a bearing object bears itself (VW.ts:6818 → `cut_resting.rs`, with the felling session), and bearing
     objects take part in the resting cut (`cut_resting.rs:90`).
   - `enable_structure` stays for benches and tests (marks bearing; calibration an option).
   - Test: a `tp-world` test that `test-city`'s six flagged objects, and only those, have a lattice.
   - Bench: the tower loses its calibration. It needs no seats (its wall cells bear), so few cells should change, but the first
     solve may find more failing cells: **counts**.
7. **The world's step** (`world.rs`, `object.rs`, `lib.rs` stats; the fracture session's `fracture_body`): `step_structures` each
   tick as `stepStructures` (VW.ts:5701-5797).
   - Tracking: revision and count; `lost_matter` set by every removing write (set voxel, carve, crush, fracture write); `since`,
     the 5-tick delay, 15 ticks between solves; busy checks; the grains/lumps gates.
   - Reading: dirty chunks via `touch` (32 a tick, 8 idle), whole when the extent changes.
   - Solving: over ticks (32 768 cells a tick); a result found while the object got busy is dropped.
   - Breaking: wave → fracture with the mask (push 0.5 m/s, reach radius + 27.84 voxels), residue 32, stats (solves, cells
     given, reads, ms).
   - Remove the lattice part of `evaluate_damaged_structures` (keep its islands).
   - Test: a world-level golden of the first wave after a cut in a world stepped without physics (the oracle's `worldWith`,
     `tests/structure.test.mjs:117-131`). Stop at the first wave until the fracture session's parity (its reads are budgeted in
     ms).
   - Bench, the biggest mover: the solve leaves the blast's tick (**max blast** down). The waves come 5 to 15 ticks apart, each a
     fracture in a tick, wave after wave (the golden's building: 10 waves after its ground floor is cut): **p95, p99** and **max
     (23.49 against 25)** at risk; **collapsed voxels, bodies and chunks** up. Measure A-B-A-B; the oracle's own gate for this
     is the `test-city` and big-city sapping collapse (IMPLEMENTATION_PLAN.md:31, :294).
8. **Others' areas, noted, not planned here**: regional objects (`designBricks` in the chunk worker, `remoteLattice`, `read_keys`
   `STRUCT_KEYS` a call, the calibration on the design over ticks); a bearing object cut free and not slender broken where it
   stands (VW.ts:6741, islands/release); the mask's fracture plan (fracture session).

**Files shared with other sessions:**
- `world.rs`: steps 3, 5, 6, 7;
- `object.rs`: steps 6, 7;
- `lib.rs` (stats): step 7;
- `tp-scene/src/format.rs`: step 5;
- `cut_resting.rs`: step 6.

## Soft bodies (`soft.rs` against `soft.ts`)

The port's `SoftBody` (189 lines) is a Phase 3 model of its own, not a simplification of the oracle's: an explicit spring lattice of
16-voxel cells with three link directions, one stiffness for every matter, no carrier and no contacts. The oracle's (443 lines, plus
its carrier in `physics-world.ts` and its drawing in `deform.ts`) is a fixed 5 × 4 × 5 lattice of displacements on a rigid Rapier
carrier, integrated implicitly, driven by the carrier's contact impulses and its acceleration, its node colliders moved with it, its
deformation drawn by re-voxelizing the surface.

### Function by function

| Oracle | Port | Status | What differs |
| --- | --- | --- | --- |
| `soft.ts:90` `constructor`: `GRID` 5 × 4 × 5 (`deform.ts:14`) nodes at `((i + 0.5) / n) · size`, all 100 kept, mass 0 where empty; links in 11 directions (`soft.ts:129-141`: 3 axes, 6 face diagonals, 2 body diagonals) between every pair inside the grid | `soft.rs:46` `from_volume`: one node per 16-voxel cell holding matter (rubber block: 18 nodes, cushion: 24), its rest the cell's centroid; links along 3 axes only | differs | Another lattice: count, rest positions, links. Test `the_lattice_is_the_oracles`: "rubber: 18 nodes against 100". |
| `soft.ts:205` `updateMass`: each cell's `materials[m].density · 1e-6 · densityScale` (mass), its centre `(p + 0.5) · 0.01` weighted (com), its box `p · 0.01 … (p + 1) · 0.01`, summed in `volume.each` order (non-uniform bricks then uniform ones, Map insertion order); a link with an empty end broken (`fractures++`) | `soft.rs:58-96`, inside `from_volume`: `count · density · 1e-6` with `density` given by the caller | differs (**bug 1**) | The world passes `1000.0` for every soft object (`world.rs:678-683`): the rubber is 1100 kg/m³, the foam 80 (`materials.ts:147,174`); `densityScale` ignored. Nothing recomputes it after an edit. |
| `soft.ts:186` `cut(center, radius)`: links whose rest segment passes within `radius` of `center` broken | none | missing | Called after a carve on a soft object (`voxel-world.ts:1937`). |
| `soft.ts:242` `refreshTopology` (`live`: active nodes, neighbours over unbroken links between massive nodes), `topologyChanged` | none | missing | |
| `soft.ts:254` `colliderOffset`: node box centre − rest | none | missing | |
| `soft.ts:262` `step(dt, physics)`: asleep when the carrier sleeps, no grab and no node rate over 2 mm/s; the frame's acceleration from the carrier's velocity change, the inertial force `rotate([−a.x, −9.81 − a.y, −a.z], q⁻¹)`; the contact impulses of every node collider's manifolds (`contactPairsWith`, `contactPair`) summed per touching body (keyed by its parent body, or `−1 − collider`), each body's force spread over the nodes by a Gaussian of one cell (`exp(−d²/σ²)`) around its contact points; the grab's pull (`min(2000 m, 400 / |pull|)`); the force smoothed (`blend` 0.6 moving or 0.08 at rest); implicit Euler on `m ü = f − k u − c u̇` with `k = 1/compliance + n · couple / 2`, `couple = 0.3 / compliance`, `c = 2 ζ √(k m)` from the matter's `shapeCompliance` and `dampingRatio`; `u` clamped to 0.45 of a cell (its rate zeroed there); `stress`; colliders moved when the lattice is not settled and a node moved over 0.3 mm | `soft.rs:144` `step(dt)`: explicit Euler of anchor springs `−k·offset − c·vel` and axial springs, one `stiffness` (400) and `damping` (12) for every matter, offsets clamped to 20 cm | differs (**bug 2**) | Nothing drives the port's lattice: no carrier, no contacts, no gravity, no grab (`grab_node` is never set). The port's step changes nothing from rest. |
| `soft.ts:410` `kick(localPoint, localImpulse)`: every massive node, `w += clamp(±2, J · exp(−25 |p − point|) · 0.5 / max(m, 1e-3))` | `soft.rs:133` `kick`: `vel += J · exp(−d²/0.09) / m` where the weight exceeds 0.05 | differs | Never called (`grep kick(`: no caller); the oracle's `applyImpulse` with `dent` kicks (`physics-world.ts:1378`). |
| `soft.ts:170` `beginGrab`: the nearest massive node | `grab_node` field | missing | Never set. |
| `soft.ts:393` `sync` (the object's pose and velocities from the carrier, `revision++`) | none | missing | |
| `soft.ts:162` `positions` (a `Float32Array`: f32 positions for the drawing), `deform`, `serialize`, `restore` | none | missing | The drawing reads f32 positions (Invariant #14). |
| `soft.ts:158` `activeNodes` | none | missing | |
| — | `soft.rs:184` `clear_velocities` | port-only, unused | The oracle clears `w` in `settle` (`physics-world.ts:1781`). |
| `physics-world.ts:506-516` `addObject` (SOFT): one dynamic carrier body at the object's pose, `rebuildSoftColliders` | `world.rs:676-685`: `SoftBody::from_volume(vol, 1000, 400, 12)`, **no body** | differs (**bug 3**) | The lab's rubber block and cushion hang where they were placed; no rigid body touches them (they are neither static matter nor bodies). Test `a_soft_object_has_a_carrier_body`: "rubber: no carrier body". |
| `physics-world.ts:1425` `rebuildSoftColliders`: `updateMass`, then a cuboid per massive node (half extents `max(0.002, (max − min) / 2)`, centre `p + colliderOffset`, mass, com and box inertia `m (h₁² + h₂²) / 3`, friction 0.65, the matter's restitution); `recomputeMassPropertiesFromColliders` | none | missing | |
| `physics-world.ts:1437` `resizeSoft` (a grown object: a new lattice, fractures kept) | none | missing | |
| `physics-world.ts:1568-1574` the soft step before the rigid step (grab target, `step`, soft CCD from motion), `:1680` `sync` after | `world.rs:2534-2538` `soft.step(dt)` in the world's step 10 | differs | |
| `physics-world.ts:1777-1782` `settle`: a calm soft carrier (1.5 s within 1 cm and ~2.8°, `CALM_*` `:147`) put to sleep, its nodes' `w` cleared | none | missing | |
| `physics-world.ts:1940` the fluid boxes of a soft object: its node colliders | none | missing | (The particle water is not ported.) |
| `deform.ts:17` `displacement` (trilinear over the lattice, `GRID − 1.00001` clamp), `:41` `forwardVoxelize` (each surface cell splatted at its displaced centre, half sizes 0.0055 to 0.018, a source map), `deformation-cache.ts:47` (`surfaceEntries`, 4 mm threshold, a sleeping body keeps its last mesh, a worker) | none | missing | The port draws a soft object undeformed. |
| `voxel-world.ts:1937`: a carve on a soft object cuts its lattice; `:5996`, `:7067`: no fracture, no tip of a soft object | none | missing | The port's fracture does not exclude soft objects (`world.rs` `execute_fracture` callers check `Mode::Static`/rigid only: to check in step 4). |

### Bugs (wrong behaviour)
1. **A soft object's mass is 1000 kg/m³ whatever its matter** (`world.rs:678-683` against `soft.ts:217`): the foam cushion weighs 12.5 times
   the oracle's (2.59 kg in the golden, 32.3 with the port's density), the rubber block 0.91 times. Found reading both sides. Fix: soft
   step 2 (`update_mass` from the palette's density and the object's `density_scale`).
2. **The port's lattice is never driven** (`soft.rs:144`): no gravity, no contacts, no grab; from rest it never moves. Found reading
   `step` and its only caller (`world.rs:2534`). Fix: soft step 3.
3. **A soft object has no body** (`world.rs:676`): it floats where the scene placed it and nothing collides with it. Found reading
   `add_object`, confirmed by the ignored test (`rubber: no carrier body`). Fix: soft step 4.

### Golden (`tools/oracle/dump_soft.mjs` → `crates/tp-world/tests/data/soft/soft-golden.json`, 507 KB; `soft_oracle.rs`)
`lab`'s rubber block (36 × 32 × 34, 39 168 cells, 43.08 kg) and cushion (55 × 19 × 40 superellipsoid, 32 316 cells, 2.59 kg), built by
`buildWorld` without physics. The carrier is a stub body (velocity, rotation, translation, asleep or not, step by step) and the
contacts a stub `ContactWorld` (per step: the node, the other collider (the floor: collider 500 of body 9; a load: collider 501 without
a body), the impulses, the normal, the world points, flipped or not): every number the lattice reads is in the golden, none from
Rapier. Cases:
- the lattices as built (nodes, links, `each`'s brick order for the sums);
- two cuts on the rubber block (links broken, topology), a 22 × 19 × 16 box removed from the cushion then `updateMass` (4 707 cells,
  141 links broken, 84 nodes left);
- three kicks on the rubber block (every node's rate);
- four runs at dt 1/60: the rubber block dropped (8 steps falling, an impact taking its momentum, at rest), the cushion on a carrier
  turned 20° about z sliding at 5 cm/s under its weight then a 5 kg load from step 10 (a flipped manifold, a body without parent),
  the rubber block grabbed near a top corner and pulled 5 cm, the rubber block asleep then woken. Each step: the FNV-1a 64 of every
  active node's `u`, `w` and smoothed force (little-endian f64 bytes), the stress, asleep or not, the collider moves (count and hash),
  the carrier's wake-ups; in full at 4 or 5 steps of each run;
- the drawn deformation of the dropped block (`forwardVoxelize` of its 6 528 surface cells: 38 × 32 × 36, 17 199 cells, each brick's
  hash, the source map's hash) and `displacement` at five points.
Deterministic (two runs byte-identical). The world's own soft behaviour after a moment depends on Rapier's contact impulses (0.17
against 0.36) and is not compared; the world test checks only that a soft object has a carrier and falls.

Ignored tests and their first failures today: `the_lattice_is_the_oracles` ("rubber: 18 nodes against 100", "cushion: 24 nodes
against 100"; the cell counts already agree), `kicks_are_the_oracles` (18 nodes against 100), `a_soft_object_has_a_carrier_body`
("rubber: no carrier body"), `cuts_and_removals_are_the_oracles`, `steps_are_the_oracles`, `the_drawn_deformation_is_the_oracles`
(golden's shape checked, then "not ported").

### Plan
- **Soft step 1 (JS math):** `tp_math::js_exp` (shared step 0: `libm::exp`, V8's on the sample).
- **Soft step 2 — the lattice** (`tp-physics/src/soft.rs`, rewritten): `SoftBody::new(volume, dims, matter, density_scale, palette)`
  with the 100 nodes and 699 links of the oracle's order; `update_mass` summing in the oracle's `each` order (the port's
  `SparseVolume` keeps its bricks in a hash map: the order must be the oracle's insertion order, kept by the volume or rebuilt from the
  generator's: settle this first, it decides whether the centres of mass are the oracle's to the bit); `cut`, `refresh_topology`,
  `collider_offset`, `kick` (with `js_exp`), `begin_grab`, `positions` (f32), `serialize`/`restore`. Tests: lattice, kicks, cuts and
  removals.
- **Soft step 3 — the step:** `step(dt, carrier: &Carrier, contacts: &impl SoftContacts) -> moves` with the oracle's order of
  operations (`touching` in first-seen order: a `Vec` keyed by body, not a hash map), the matter's compliance and damping ratio from the
  palette. Test: the four runs, to the bit.
- **Soft step 4 — the world** (`tp-world/src/world.rs`, `tp-physics/src/rapier_world.rs`): a SOFT object's carrier body and node
  colliders (`rebuildSoftColliders`), the soft step before Rapier's with Rapier 0.36's contact pairs as `SoftContacts`
  (`narrow_phase.contact_pairs_with`, `contact_pair`, each manifold's solver contacts and impulses), the moves applied with
  `set_translation_wrt_parent`, `sync` after; `kick` from impulses on soft objects, grabs, `settle`'s calm sleep, `resizeSoft`,
  `updateMass` and the colliders rebuilt after an edit, `cut` after a carve; a soft object never fractured or tipped. Test: the world
  test (a soft object has a body, falls onto the floor and rests; no exact numbers: Rapier).
- **Soft step 5 — the drawing** (`tp-render`, or `tp-world` handing a deformed volume to the renderer): `displacement`,
  `forward_voxelize`, the deformation cache (surface cells, 4 mm threshold, a sleeping body keeps its mesh) off the main thread.
  Test: the deform golden.

**Shared files:** `world.rs` (every session), `rapier_world.rs` (prints and vehicles session for wheels; the parent session's
`parts.rs` sits beside it), `tp-render` (the model actors and regional objects session).
**Gates:** none of `crash`, `collapse`, `load` has a soft object. `tp-bench gpu lab` draws the two (step 5 adds a re-voxelization of a
moving soft object's surface, off the render thread in the oracle; keep it off the frame).

## The order of work across the modules

Each module's own steps are numbered in its section (crash 1–12, granular 1–8, fracture 1–9, structure 1–8, soft 1–5), and the tests'
`#[ignore]` reasons name them ("until crash step 2: …"). Across modules, the order below puts the small, pure pieces first (each in one
`tp-physics` file, behind its golden, no gate moving), then the world's wiring, one module at a time, since every one of those touches
`world.rs` and the gates.

**Phase A — pure pieces, no new world wiring** (any order; each lands with its tests un-ignored; only A2 changes what the world
already calls, the pieces' sizes):

| # | Step | Files | Fixes |
| --- | --- | --- | --- |
| A0 | **Step 0**: `js_exp`, `js_atan2`, `js_tan` (= `libm`), `js_cbrt` and `js_pow` (fdlibm ports); `js_round` and `js_hypot` moved into `tp_math` (re-exported from `gltf.rs`) | `tp-math` | the last bits of `crash_marks`, `crash_restitution`, the repose table, the soft kick |
| A1 | Structure 2, and 3's radius: the read in ascending key order, the wave's radius by `js_hypot` | `structure.rs` | structure B5, B6 |
| A2 | Fracture 1–3: primitives public, pieces in the oracle's order, the whole-brick test and `coarse` as the oracle's (`collapse`: the core a few thousand cells smaller a blast, the wave cut cell by cell: measure `max blast`) | `fracture.rs` | fracture B1, B2, B3, (B6 partly) |
| A3 | Crash 1: `dent_size`, `break_reach` | `crash.rs` | crash B1, B6 |
| A4 | Soft 2–3: the oracle's lattice and its step (carrier and contacts as inputs) | `soft.rs` | soft B1 (with A8's world), B2 |
| A5 | Granular 1–5: tables and `piece_side`; `scatter`, `clods`, `rubble`, `launch`; a space and the sand's `check`; crumble; the queues and passes | `granular.rs` | granular 2.1, 2.2 (in dead code until granular 7) |
| A6 | Crash 2–4: `DentJob`, `PlasticNet`, `CrushJob`, the obstacle's shape (new `dent.rs`, `plastic.rs`) | `tp-physics` | crash B4 |
| A7 | Structure 4: `seats`/`needs`/`frees`, `read_chunks`, a resumable solve | `structure.rs` | — |

**Phase B — the world's wiring, one module at a time** (each touches `world.rs`; measure the gates A-B-A-B after each):

| # | Step | Gates it can move |
| --- | --- | --- |
| B1 | Fracture 8's gates only (no fracture of a matter without `fracture`, of a soft body, an actor's part, a vehicle, decor): a blast stops breaking steel, wood and glass. The plans' numbers (reach × 1.26 for the tower) wait for B7 | none (the tower is brick and concrete) |
| B2 | Structure 3's wave size (512), 5–6: the world's rules (× 0.12, margin 1.5, the scene's), bearing objects from `structure: true`, no calibration outside regional objects | `collapse` (counts, `max blast`) |
| B3 | Fracture 4: island seeds (the pier's top falls) | `collapse` (`max blast`, counts, p99) |
| B4 | Soft 4: a soft object's carrier body and node colliders | none (`lab` only) |
| B5 | Crash 5: the dent queue (count budget), the push's sign, no plough at an object crash | `crash` (rewrite its two crush bounds when `crush_volume_plastic` goes), `load` p99 |
| B6 | Granular 6: flight and deposit (the cap, the heap on objects, `loose.rs`'s `Ground`) | `collapse` p99 (rubble grains laid per cell) |
| B7 | Fracture 6–7 and the rest of 8: the job over ticks, the pieces' classes (bodies, flyers, lumps, dust), `takeOff`, the oracle's plans | **`collapse` max (23.5 against 25 ms) and its exit condition** |
| B8 | Structure 7: `stepStructures` (delay, spacing, dirty reads, wave by wave) | **`collapse` p95, p99, max** |
| B9 | Granular 7–8: the world's spaces, every static write noted as cells, the callers (scatter, clods, rubble) | **`load` rhythm and p99** (diggers' lips crumble), `collapse` |
| B10 | Crash 6–9: tear, flatten, `ploughGround`, the berm and the ground crater | `crash` (furrow bounds rewritten), `load` |
| B11 | Fracture 9: flying pieces as `stepFlying`, smashes; soft 5: the drawing; crash 10–12 | `collapse`; `tp-bench gpu lab` |

The order inside phase B is by risk: what only changes which objects take part (B1, B2) before what moves work into ticks (B7, B8),
and the granular relaxation (B9) last of the large ones, since it is today entirely missing from the world and touches every edit's
path. Crash B10 waits for the prints session's `Cells` and `ImprintGround` (`imprint.rs`).

## Files shared with the other sessions

| File | Owner today | Touched by |
| --- | --- | --- |
| `crates/tp-world/src/world.rs` | every session | structure 3, 5, 6, 7; fracture 4, 6–9; granular 6–8; crash 5, 6, 8, 9; soft 4 |
| `crates/tp-physics/src/lib.rs` | every session | every module (exports only: keep to `pub mod` / `pub use` lines) |
| `crates/tp-world/src/object.rs` | model actors and regional objects | structure 6, 7 (`bearing`, `density_scale`, lost matter); fracture 5, 6 (the masonry unit, `fracturing`, `broken_at`) |
| `crates/tp-physics/src/vehicles.rs` | prints and vehicles | crash 1 (two math calls), 5 (`CrashEvent`: point, `other`), 7, 10 |
| `crates/tp-physics/src/imprint.rs` | prints and vehicles | crash 8 (`Cells`, `ImprintGround`); granular 7 (prints write soil and snow: their cells to the relaxation's list) |
| `crates/tp-world/src/loose.rs` | (Session 14's) | granular 6 (its `Ground`), fracture 7 (lumps through `throw_grain`) |
| `crates/tp-world/src/terrain_stream.rs` | (shared) | granular 7 (written cells beside `mark_written`, Invariant #12); crash 9 (`fit_up`) |
| `crates/tp-world/src/cut_resting.rs` | the parent (felling) | structure 6 (bearing objects in the resting cut) |
| `crates/tp-physics/src/rapier_world.rs` | (shared; the parent's `parts.rs` beside it) | soft 4 (carrier, contacts); fracture 8 (impacts) |
| `crates/tp-scene/src/format.rs` | scene sessions | structure 5 (typed `WorldSettings.structure`); fracture 7 (the scene's fracture settings read) |
| `tp-render` | model actors and regional objects | soft 5 (the deformation drawn) |
| `tools/tp-bench/src/crash.rs`, `collapse.rs` | — | crash 5, 8 (bounds rewritten); fracture 6 (exit condition) |

## The gates: what they assert, what each step can move

- **`crash`** (`tools/tp-bench/src/crash.rs`): exits non-zero unless `crush_depth_m > 0.05`, `voxels_moved > 0` (both from a direct call
  of `crush_volume_plastic`), `cells_carved > 100`, `berm_cells_raised > 0` (`plough_furrow_in_volume`) and the stamp's
  `cells_changed > 20` (the prints session's). Its world run (a car into a wall at 16 m/s) asserts nothing. Crash 5 keeps the first two
  until `crush_volume_plastic` is deleted (then: a `CrushJob` on the bench's car, `lost == 0`, `changed > 0`); crash 8 rewrites the
  furrow's (`carved > 100`, `laid > 0`, `laid + thrown == carved`).
- **`collapse`** (`collapse.rs`): a 128 × 192 × 128 brick and concrete tower, `enable_structure`, three 0.52 m blasts at ticks 0, 12 and
  24, 300 ticks. Fails only if nothing was removed or no body or flying chunk spawned (from `ExplodeReport`); warns past p99 12 ms or
  max 25 ms (last recorded: p99 3.3–4.1, **max 23.5**, `max blast` 56.7 ms ungated). Most at risk: fracture 6 (the job's work moves
  from the blast's `apply_command` into ticks; the report counts 0 pieces at the blast: count from the world's stats instead),
  structure 7 (waves 5 to 15 ticks apart, each a fracture), fracture 7 (bodies ≤ 4 a blast, flyers ≥ 4 096 cells, lumps as grains:
  grain steps every tick), granular 7 (crater lips crumbling). Changes of counts are expected and are not failures; the max is.
- **`load`** (`load.rs`): 16 or 32 walkers, 4 or 8 vehicles circling, diggers removing 14 cm spheres every 15 steps, a builder
  adding brick boxes every 30 (no explosion); warns below rhythm 0.99 or past p99 12 ms, always exits 0 (last: half 19.7–25×, full 16–19.5×, p99 1.0–2.1 ms). Moved by
  crash 5 (a dent over several ticks instead of one synchronous crush) and, most, granular 7 (every dig's cells collected and checked,
  the grass lips crumbling, prints and ruts writing soil into the list).
- **`water`**: sand slumping into a channel reaches the water through `mark_written` (granular 7), as digs do; no bound should move.
- None of the gates holds a soft object; `tp-bench gpu lab` draws the two (soft 5).

## Questions for Yohan

**Answered 02/12 ("use your recommendations"):** 1. count budgets, never the clock: the oracle's frozen-clock results are the
reference (an infinitely fast machine's), the departure recorded; 2. Invariant #8 rewritten: the drop counted from the grain's own
level, the cohesive matter's crumble named; 3. `onBody` ported in granular 6, the invariant kept; 4. the oracle's `legacy` switches
left alone and not ported; 5. rubble as the oracle's; 6. a static object's sand as the oracle's (another static object inside its
block not seen), noted as a known limitation.

1. **Count budgets instead of the oracle's clock.** The oracle sizes per-tick work by wall time in three places: the crash jobs' `share`
   and `room()` (`voxel-world.ts:3647`), the fracture's `BLAST_READ` floor of 6 ms (`:6192`), the granular relaxation's `RELAX_MS` and
   `COLLECT_MS` (whose zone closing makes the relaxation's extent depend on the machine: 2 724 against 3 882 cells moved in the same
   sand pit). Invariant #10 (local and server steps identical) and the goldens want counts only. Take the frozen clock's results (an
   infinitely fast machine's) as the reference, and record the departure?
2. **Invariant #8.** The oracle counts a drop from the grain's own level (sand at 34° rests at 5/8 = 32.0°, gravel and snow at 6/8 =
   36.9°); the port's unused `relax_volume` counts from under it (6/8 and 7/8). Port the oracle's and say "counted from the grain's
   level"? Should the invariant also name the cohesive matter's crumble (soil, grass, stone: overhang, span, needles, collapse)?
3. **"Deposits onto dynamic bodies"** (Invariant #8): the oracle does it through `onBody` (a movable rigid body's voxels); the port's
   grains read static matter only and fly through bodies. Port it in granular 6, or soften the invariant until then?
4. **The `legacy` switches.** The oracle's `legacy.has(...)` names are French (`plastique`, `dechirure`, `fracture`, `grosmorceaux`,
   `vitessefolle`, `regionauxintacts`, about forty in these files alone). The port does not port them (they bring back old behaviours).
   Rename them in the oracle as the repository's rule asks, or leave the oracle's debug switches alone?
5. **Rubble** (granular): the oracle's is one grain carrying each cell's matter, pushed by its blast; the port's is one grain per matter,
   at rest. Port the oracle's?
6. **Static sand beside another static object** (granular Q5): `ObjectSpace` reads only the object's own volume inside its block, so
   another static object overlapping it is not seen there. Intended?

## Scripts, goldens and tests on this branch

| Script (run from the repository's root) | Golden | Test | Today (`-- --ignored`) |
| --- | --- | --- | --- |
| `dump_js_math.mjs` | `tp-math/tests/data/js-math.bin` (262 KB) | `tp-math/tests/js_math_oracle.rs` | 4 pass (`libm`'s exp, atan2, tan; the golden's size), 2 ignored fail (cbrt, pow) |
| `dump_soft.mjs` | `tp-world/tests/data/soft/soft-golden.json` (507 KB) | `tp-world/tests/soft_oracle.rs` | 6 fail (lattice 18 against 100 nodes, no carrier body, …) |
| `dump_crash.mjs` | `tp-physics/tests/data/crash/crash-golden.json` (320 KB) | `tp-physics/tests/crash_oracle.rs` | 1 live (the recipes); of 12 ignored, 4 pass on the golden's shape, 8 fail: first `dents: straight: 851840 cells after (oracle) against 884736 (port, 0 moved)` |
| `dump_granular.mjs`, `dump_granular_terrain.mjs` | `tp-physics/tests/data/granular/granular-golden.json` (475 KB), `tp-world/tests/data/granular/granular-terrain-golden.json` (168 KB) | `tp-physics/tests/granular_oracle.rs`, `tp-world/tests/granular_oracle.rs` | 1 live (the tables); of 10 ignored, 3 pass on shape, 7 fail: first `single_sand_checks: step1-pass0: changed [] against [[32, 9, 32, 18, 0], [33, 8, 32, 0, 18]]`; tp-world: `sand-pit: at rest, column (0, 0): 7 bricks differ` |
| `dump_fracture.mjs` | `tp-physics/tests/data/fracture/fracture-golden.json` (526 KB) | `tp-physics/tests/fracture_oracle.rs` | 1 live (the seeds of 21 plans, to the bit); of 7 ignored, 2 pass on shape, 5 fail: first `pieces: warm-wall-seed-1: piece -2 has 31688 cells against 28193` |
| `dump_structure.mjs` | `tp-physics/tests/data/structure/structure-golden.json` (1.33 MB) | `tp-physics/tests/structure_oracle.rs` | 3 live (lattices set by hand, calibrations, `test-city` volumes); 6 ignored fail: first `cases_solve: wall-intact: the load of cell 102 one ULP off` (cell 3's mass 22.294600000000003 against 22.2946) |

Every script was run twice with byte-identical output; the oracle's `git status` stayed empty.
