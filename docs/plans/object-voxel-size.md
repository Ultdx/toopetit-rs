# A voxel size per object in `toopetit-rs`: scoping report

Read-only study, 4 December 2026. No file in either repository was changed, nothing was built or run.

**What was read:** commit `f81dfe4` (the head of `claude/merge-dec4` at 18:20, which already holds the columns, the particle water, the
actors and the big city). The branch moved while I was reading, so I exported that commit to
`C:\Users\yohan\AppData\Local\Temp\claude\s\055333486007\scratchpad\snap-f81dfe4`; every `file:line` below is against it.
Short paths: `world.rs` is `crates/tp-world/src/world.rs`, and so on.

**[V]** means I read it in the code. **[I]** means I am inferring it (a cost, or how something will behave); it has not been run.

**Sizes:** **S** = one agent session (up to a day, about 300 lines with tests). **M** = 2 to 4 sessions. **L** = 5 to 10 sessions.

---

## 1. The answer

**It can be done, and 1 cm objects can keep their exact results.** Each object already has its own volume, pose and render tree [V], so
a size per object fits the design. The work is spread over many files, but most of it can be left out of a first version.

**Recommendation: give each object its own voxel size, for moving (`RIGID`) objects only at first. Build the missing cutting first, and
use a separate bench scene to prototype the game in the meantime.**

Three findings change the order of the work:

1. **Cutting a moving object does not work today, at any voxel size [V].** The cut takes voxels out, but the object stays one body with
   its old collision boxes and mass. Only static objects resting on something are split. The game depends on this, whichever option is
   chosen (section 5).
2. **A bench scene should show 1 mm voxels now, with no change to the voxel size [I, not run].** Build the object 10 times too large and
   run the clock about 3.2 times faster. It is the cheap way to test the game before paying for the real feature (section 6).
3. **The first version can skip most subsystems if fine objects are never static.** Static matter, supports, sand, fire, water and fracture
   then need a refusal or a skip, not a port to another voxel size.

| | Size |
| --- | --- |
| Smallest version that supports the game (steps 1 to 5) | **L**: 8 to 14 sessions |
| The whole feature (steps 1 to 11) | **25 to 50 sessions** |
| Bench prototype, to try the game first | **M** (with step 1, which is needed anyway) |

---

## 2. What you already knew, checked

| Claim | Result |
| --- | --- |
| `VOXEL = 0.01` in `brick.rs:8`, also written as literals | **True.** It also hides in other forms: `6.25` (1/0.16), `0.16` (a brick), `0.005`, `1e-6` (a cell's volume), `1e-4`. |
| About 37 WGSL files have it | **Misleading.** Most matches are unrelated numbers. **8 loaded shaders** need a change (section 3.1). |
| `scale` resizes the design but still voxelises at 1 cm | **True, and useful.** The design is evaluated again at the larger size (`geometry.rs:3260`), so `scale` adds real detail, not bigger blocks (unless `blocky`). |
| Each object has its own volume, pose and tree | **True.** `object.rs`, `tp-render/src/objects.rs:71` on. |
| Shader texts are pinned | **Not in this repository, as far as I can find.** CI only validates them with `naga` (`.github/workflows/ci.yml:28`). The oracle pins its own in `tests/shadows.test.mjs`. I still plan for the stock texts to stay byte-identical. |

A model's `cell` setting (`models/mod.rs:585`) is not this feature: the parts' positions use it, but their voxels are still drawn and
collided at 1 cm [I from the code]. A model with `cell` 2 mm would come out 5 times too large in pieces.

---

## 3. Every subsystem

**Mechanical** = read the object's size instead of the constant. **Design** = a real decision. **Skip** = leave out of the first version, behind a guard.

### 3.1 Rendering

| Subsystem | Where | First version | Notes |
| --- | --- | --- | --- |
| Object trees, level of detail | `objects.rs:1636`, `:1727` (eye in voxels), `:165`, `:226`, `:1485` (box in metres) | **Mechanical** | The selection itself works in cells, so it is right once the eye is in the object's own cells. |
| Ray entering and walking an object | `view_tile_compute_smooth.wgsl:546-566`, hit turned back at `:527-528`; the same code in `view_tile_compute`, `ray_phase42`, `ray_phase42_toon`, `sun_map_far`, `particle_light` | **Mechanical, 6 copies** | Scale the ray around the eye before the object's `treeTrace`, scale the hit back after. The marching loop is untouched. |
| Where the size is stored for the GPU | `objects.rs:1748-1752` writes texel 3 as 0; the loaded shaders read only its `.w` | **Free slot** | Store `k − 1` there: 0 stays "1 cm". The oracle keeps a drawing offset for soft bodies in it, which the port doesn't write yet: agree with whoever ports that. |
| Lighting pass | `ray_phase42.wgsl:1282` (cell size), `:846`, `:848` (surface patterns), and the toon copy | **Mechanical** | |
| Outlines, surface tiles | `outline.wgsl:121`, `tiles.wgsl:181` | **Mechanical** | |
| Stored normals | Per block of 2³ cells | **Nothing to do** | Set `smooth: false` for sharp edges, or a phone's corners look soft. |
| Sun shadow maps | `sun_map_far.wgsl:354`: each step advances by about `4e-6 ×` the ray's length, in voxels | **Accept** | At 1 mm: 0.6 voxel a step in the near map, 3 in the far one. Thin walls leak light in sun shadows. At 2 mm: 0.3 and 1.5. Minor indoors. |
| Light grids (sky, lamps) | 16 cm cells (`lighting.rs:15`); the loaded `sky_grid` holds no objects | **Nothing to do** | A cut-open object is lit like the air around it. No darkness inside; contact shadows exist but are off (`renderer.rs:275`). |
| Motion for the anti-aliasing | Texels 3, 8, 9 written as 0 | **Separate gap** | An object turned in the hand will probably ghost [I]. It affects 1 cm objects too. |

### 3.2 Physics

| Subsystem | Where | First version | If nothing guards it |
| --- | --- | --- | --- |
| Bounding box, mass | `object.rs:165`, `:194-222` | **Mechanical** | A phone has a 1.5 m box. |
| Collision boxes | `world.rs:765-802`, `shapes.rs:338`, `:507`, `rapier_world.rs:389-402` | **Design** | See section 4: the box sizes are limited in cells, not metres. |
| Mass and inertia of those boxes | `shapes.rs:235`, `:315`, `:417`, `:444` | **Mechanical** | Scale the finished boxes: mass ÷ k³, centre ÷ k, inertia ÷ k⁵ (`k` = cells in a centimetre, section 4). |
| Contact points against the ground | `voxel_contacts.rs:81-98` | **Mechanical** | Points spread over a body ten times too large. |
| Static matter (what bodies rest on) | `static_matter.rs:590`, `:808`, `:898`, `:997` | **Skip: fine objects are never static** | Read at 1 cm: things rest on the wrong place or fall through. |
| Ray picking on a moving body | `queries.rs:80` returns `material: 1` from the collision box | **Needed anyway** | The player can't aim at a cell, or tell plastic from contraband. An exact voxel ray exists for regional objects (`regional.rs:644`) and can be generalised. |
| Grab | `rapier_world.rs:526` on | **Nothing to do** | Works in true metres. |

### 3.3 Edits and cutting

| Subsystem | Where | First version | If nothing guards it |
| --- | --- | --- | --- |
| Dig, box, blade, add, recolour | all through `transactions.rs:229-305` | **Mechanical, one function** | The cut lands in the wrong place. |
| Edit size limit | `world.rs:1377`: counted at 1 cm³ | **Mechanical** | The limit lets through 1 000 times too many cells. |
| Undo | `world.rs` `undo`: restores bricks | **Skip for cuts** | The object comes back whole **and** its pieces stay (duplicate matter). True at 1 cm too [I]. |
| Splitting a resting static object | `cut_resting.rs:89`, `:108` | **Skip** (never static) | |
| Splitting a moving body | does not exist | **Build it** (step 1) | |
| Small pieces become rubble | `RUBBLE_VOXELS` = 64 cells (`world.rs:39`), laid again as 1 cm cells | **Guard: dust only, except hidden items** | 64 cells of 1 mm (0.06 cm³) come back as 64 cm³: **1 000 times more matter** (125 times at 2 mm). Turned to dust instead, **a small item would vanish**: a micro-SD card is about 48 cells at 2 mm. |
| Settling or merging pieces at rest | Not at this commit. **The physics branch turns resting fragments static** (`fractures.rs`, `freeze_resting`, `settle_piece`), and the oracle also merges small ones into their support | **Guard: never for fine objects** | A fine piece becomes static matter read at 1 cm, or its cells are laid in a 1 cm support. |

### 3.4 Everything else

| Subsystem | Where | First version | If nothing guards it |
| --- | --- | --- | --- |
| Explosion and its crater | `world.rs:2336-2361`; `fracture_world.rs:56`, `:76` | **Skip**: push the object, don't break it | Hits cells at a tenth of the true position. |
| Fracture, flying pieces | `fracture.rs:22-36` | **Skip** | Pieces tuned in cells: 1.6 to 4 cm wide. |
| Structure (collapse) | `structure.rs:21-26`: 32-cell lattice, `0.32 × 0.32` m² | **Skip** | Loads wrong by orders of magnitude. |
| Dents, crashes, plastic | `dent.rs:51`, `plastic.rs`, `crash.rs` | **Skip** | Dents of the wrong size, in the wrong place. |
| Fire | `fire.rs:304`, `:337`, `:378` | **Skip** | Flames drawn away from the object. |
| Water and buoyancy | `world.rs:991`, `:3411` | **Skip** | The displaced volume is 1 000 times too large: the phone shoots out of the water. |
| Sand and grains landing on it | `grain_world.rs:76`, `:414-430` | **Skip** | Grains laid in wrong cells; the object's block grows. |
| Footprints, ruts | `imprint.rs` (43 uses) | **Nothing to do** | They press terrain columns only. |
| Soft bodies | `soft.rs:147`, `:288` | **Skip**: refused | |
| Regional objects, vehicles, actors | `regional.rs`, `vehicles.rs`, `model_actors.rs` | **Skip**: refused | |
| Placing an object at run time | `place.rs` | **Later** | |
| SDK units, reports | `units.rs:5-23`, `bounds.rs:301` | **Later** | Sizes reported 5 or 10 times too large. |
| Saves, network | not ported yet | **Design it in when they are** | |

---

## 4. Constants that would misbehave

| Constant | Value | Problem at 1 to 2 mm |
| --- | --- | --- |
| Boxes per moving body | 12 for the **whole** object (`world.rs:802`) | A hollow parcel with contents needs far more. |
| Box cell sizes | 1, 2, 3, 4, 6, 8 **cells** (`shapes.rs:507`) | At most 8 mm wide at 1 mm. When 12 boxes don't fit, the last size is used **without a limit** on the number of boxes [V]. Larger steps are needed for fine objects. |
| Least box thickness | 4 mm (`rapier_world.rs:394`) | A SIM card or a circuit board collides thicker than it looks. |
| Contact margin | 12 mm (`voxel_contacts.rs:28`) | Thicker than a phone (8 mm). Probably harmless, must be tested [I]. |
| Deepest contact kept | 5 cm (`:29`) | More than most of these objects: one can be pushed out of the wrong side [I]. |
| Contact plates | 6 × 2 × 6 cm (`:30-31`) | Wider than small pieces; fine on a flat table, not on clutter [I]. |
| Ray step in static matter | 1 cm (`static_matter.rs:997`) | Steps over a 2 mm wall four times in five. Only matters once fine objects can be static. |
| Light matter | under 100 kg/m³ is not solid (`static_matter.rs:43`) | **Packing foam (80 kg/m³) holds nothing up** when static. |
| Airy boxes of a felled object | under 100 kg/m³ become sensors (`voxel_contacts.rs:44`) | Its volume is counted at 1 cm³ a cell. If only the mass is corrected, a fine object cut free has **nothing but** sensors and falls through the floor. |
| Physics engine's own distances | 5 mm stand-off for fast bodies, contacts predicted from 20 mm (Rapier 0.36's defaults, kept by `rapier_world.rs:287`) | As large as the objects. A fast landing may stop 5 mm short, and nearby pieces exchange contacts early [I]. The one setting that scales them (`length_unit`) is **shared by the whole world**: changing it would move 1 cm results. A separate bench world could set its own. |
| Fast-body check | Above 1.5 cm a step, 0.9 m/s (`rapier_world.rs:24`) | A 1 mm plate can cross a thin wall at a slower speed [I]. |
| Least mass | 0.25 kg (`object.rs:222`) | A 180 g phone reads as 250 g. The physics uses the boxes' own mass. |
| Fracture spacing, flying pieces | 16 to 40 cells; 4 096 cells (`world.rs:2353`, `fracture.rs:27`) | Skipped in the first version. |
| Detail | a cell is drawn when it covers about 2 mm at 1 m (`tree_lod.rs:30`) | 1 mm cells appear within about 0.5 to 0.8 m of the eye. Good for an inspection view. |
| Fine detail reach | 300 voxels (3 m) | 30 cm for a 1 mm object. CPU and shader agree, so nothing breaks. |

**A trap for exactness.** Swapping the literals for a variable is not safe everywhere: in doubles `0.01 × 0.01 × 0.01` is **not** `1e-6`, and
`x × 100.0` is not `x / 0.01`. The safe form is a factor `k`, **the number of cells in a centimetre** (1 for a 1 cm object, 5 for 2 mm, 10 for 1 mm). Multiply by `k` on
the way to cells, divide by it on the way to metres, and leave every existing literal alone. Multiplying or dividing by 1.0 is exact, so
1 cm objects keep their bits by construction.

---

## 5. How slicing works today

**The tools.** `modify-volume/v1` has three shapes: a sphere, a box along the world's axes, and a `Blade`, which is a flat disc with a
thickness (`transactions.rs:182`, `:208`). The oracle's blade is an axe's wedge and its box can be turned. `tp-app` offers Dig but no blade.

**The cut removes matter.** There is no clean cut that just parts an object in two; the disc's thickness is lost. At 1 cm a cut takes a
1 cm slot, wider than a phone is thick. At 1 mm it takes 1 mm.

**What happens to the two halves depends on the object [V]:**

| Object | Result |
| --- | --- |
| Static, resting on something (`placeOn`) | Split. The part without support falls as a body. **If both halves still stand on the table, both stay static** (`cut_resting.rs:331`), and a static piece can't be grabbed (`world.rs:1661`). |
| Static, resting on nothing | Voxels removed, **nothing splits** (`world.rs:1742`). |
| **Moving (`RIGID`, the scene default)** | Voxels removed, **nothing splits, collision boxes and mass stay as before**. The physics plan says so too (`docs/plans/physics-port.md:69`, `:450`). |

Pieces cut off are moving bodies, so **a fallen piece can't be cut again**.

**Still missing for an inspection game:**

- Cutting a moving body, and collision boxes that follow the cut.
- A clean slice with no lost matter.
- Picking the exact cell and matter on a moving body.
- Turning a held object. `SetPose` moves a body but **never turns it** (`world.rs:1566-1580`), and the grab only pulls one point.
- Contents: the inside of an object is just voxels of other matters, and shows as soon as it is opened. An item inside is stuck to its surroundings.
- "Found it": nothing reports that a hidden matter became visible. Edits report only how many cells changed.
- Loose items in a closed container. Its collision boxes fill the cavity when there are too few of them, and would push the contents out [I].

---

## 6. The three options

| | (a) A voxel size per object | (b) The whole scene 5 times too large | (c) A separate fine bench scene |
| --- | --- | --- | --- |
| **Voxels** | 1 or 2 mm on chosen objects | 2 mm everywhere | 1 mm on the bench |
| **Works at once** | Nothing until steps 1 to 4 are done | Everything, since nothing is mixed | Drawing, digging, lighting, cutting a resting object |
| **What breaks** | Every subsystem that isn't guarded | Every asset must be 5 times larger. Terrain costs about 25 times more. The fine light grid covers 5 m instead of 25. Actors, lamps, fog, speeds and view distances all need changing | The object is alone: it can't be dropped or left in pieces in the room. Its cut state must be handed back to the room as a 1 cm copy |
| **Gravity and speed** | Real | Keep 9.81 and run time √5 = 2.24 times faster | Keep 9.81 and run time √10 = 3.16 times faster |
| **Effort** | L for the smallest version | M to L, nearly all content | M |
| **Good for** | The final game | An indoor-only game with no terrain | Trying the game now; or the final game, if examining an object opens its own view |

**Gravity is hard to change, time is easy.** `physics.gravity` is a public field (`rapier_world.rs:249`), but `9.81` is also written in some
15 other files (walker, grab, grains, flying pieces, structure, soft bodies, vehicles, water). Running the clock faster gives the same motion and touches
none of them. `SetTimeScale` stops at 2.0 (`world.rs:1523`), but `pace.target_scale` can be set directly, as `tp-app` does. The clock allows
4 steps a frame, enough for 3.16 at 60 images a second.

An object 10 times larger also weighs 1 000 times more and hits with about 10 000 times the energy. The motion looks right, but grab forces
and breaking thresholds are absolute numbers and must be set again for the bench.

A scene 4 times too large at time scale 2.0 needs nothing outside `SetTimeScale`'s range. It gives 2.5 mm voxels.

**The player's size is not a problem**: no walking player is stepped in the port yet, and a walker takes its height and radius as arguments.

---

## 7. Cost

Computed from the dimensions. "All" assumes every 16³ brick is detailed (an object full of parts); "shell" counts the outer bricks only
(a nearly empty box). CPU memory counts the world's copy, the renderer's own copy and the stored normals.

| Object | Voxel | Cells | Bricks, all / shell | CPU memory, all / shell | GPU memory, all |
| --- | --- | --- | --- | --- | --- |
| Phone 15 × 7.5 × 0.8 cm | 2 mm | 11 000 | 15 / 15 | 0.1 MB | under 0.1 MB |
| | 1 mm | 90 000 | 50 / 50 | 0.5 MB | 0.1 to 0.3 MB |
| Parcel 30 × 20 × 15 cm | 2 mm | 1.1 M | 350 / 230 | 3.4 / 2.2 MB | 1 to 2 MB |
| | 1 mm | 9.0 M | 2 470 / 974 | 24 / 9 MB | 6 to 14 MB |
| Suitcase 70 × 45 × 25 cm | 2 mm | 9.8 M | 2 640 / 1 080 | 26 / 10 MB | 6 to 15 MB |
| | 1 mm | 78.8 M | 20 400 / 4 540 | 197 / 44 MB | 46 to 116 MB |

**Limits they meet**

- `MAX_DIM` = 1 024 per axis for a design (`geometry.rs:26`): all three fit at 1 mm.
- Brick keys allow 16 384 voxels per axis, and the shader's cell index 4 million: no problem.
- The atlas holds 393 216 bricks: a full suitcase at 1 mm takes 6 %.
- **Importing a mesh stops at 33.5 M cells** (`voxelize.rs:52`): a 1 mm suitcase is refused, a 2 mm one is fine.
- **Time is the real limit [I].** A cut visits every cell of a cube around the blade: about 9 M for a parcel at 1 mm, perhaps 0.1 to 0.3 s. Making
  collision boxes copies the whole object's cells: 9 MB for the parcel, 79 MB for the suitcase. Both can be tightened.

**Practical choice: 1 mm for phones and small items, 2 mm for parcels and suitcases.**

---

## 8. The steps

Each step is a narrow change, landed after the branches it would collide with. From step 2 on, every existing test and gate stays green
with no expected value changed.

**Step 1 is the exception.** It changes what happens to 1 cm moving objects that are dug, shot or dented, toward what the oracle does. The oracle's
recorded results should not move, since none comes out of the physics engine (`physics-port.md`, "How the goldens are made"). The port's own
bounds might: `tp-world/tests/crash_world.rs` and the `crash`, `collapse` and `load` benches [I].

### Smallest version

**Step 1. Cut a moving body (M). Needed by every option.**
- Note the cells taken from a moving body, search for what came apart (`PartSearch` exists), keep the largest piece, make the others bodies with the
  parent's speed, then rebuild the collision boxes and mass. Keep the grab working: it holds the old body's handle.
- *Files:* new `tp-world/src/cut_body.rs`; small hooks in `world.rs:1742` and the step; `attach_dynamic_body`.
- *Risk:* medium. **Collides with the physics session**: its branch is rewriting `world.rs`, `cut_resting.rs`, `islands.rs` and the island search
  (B7, not merged), and its dents need the same collision rebuild. Agree on one shared function, and land after B7.
- *Test:* the oracle splits moving bodies (`voxel-world.ts`, `splitDisconnected`, its last branch): a dump compares the pieces cell for cell, with no
  physics engine involved. Then a test drops a sawn plank and checks that both halves fall.

**Step 2. Exact picking and turning (S).**
- A voxel ray on moving bodies (cell, matter, face), from `regional.rs:644`; `SetPose` also turns the body; a hold that keeps an orientation.
- *Files:* `queries.rs`, `world.rs`, `rapier_world.rs`. *Risk:* low. *Test:* compare the ray with a slow step-by-step one.

**Step 3. The size in the world (M).**
- A factor `k` on `VoxelObject`, 1.0 by default, inherited by pieces. Used in the bounding box, mass, collision boxes (with larger steps), contact
  points and edits. A scene field (`voxelSize`), accepted only for a plain moving object.
- *Files:* `object.rs`, `transactions.rs`, `world.rs`, `shapes.rs` (or a new file beside it), `voxel_contacts.rs`, `rapier_world.rs`, `format.rs`, `loader.rs`.
- *Risk:* medium. `voxel_contacts.rs`, `loader.rs` and `renderer.rs` are files the actors session is working in.
- *Test:* a 1 mm object must behave as the same object at 1 cm, ten times smaller: same cells cut, mass ÷ 1 000, rest height within 1 mm.

**Step 4. The guards (S).**
- One function, `is_fine(object)`, asked by explosions, fire, water, grains, fracture, dents, structure, undo and the settling of resting pieces, which skip the object.
- *Files:* one line each in `world.rs`, `grain_world.rs`, `fire_world.rs`, `fracture_world.rs`, `crash_world.rs`. **Touches the physics session's call
  sites**, not its modules. *Risk:* low, but forgetting one is the main way to corrupt an object.
- *Test:* one test per subsystem: run it on a fine object, and check its cells are unchanged.

**Step 5. Draw it (M).**
- `k` in the object table, the scaled ray in `trace`, the lighting, outline and tile passes.
- *Files:* `objects.rs`, 8 shaders, `renderer.rs`, the sync in `tp-app`. The big-city session also works in `objects.rs`.
- Keep the stock shader texts byte-identical: load a variant only when the scene has a fine object, as the toon shading does (`ray_phase42_toon`).
- *Risk:* medium: the marching code is sensitive, and any slowdown must be measured A-B-A-B.
- *Test:* a 1 mm object seen from 30 cm must give the same hits (cell, level, normal) as a 1 cm one, ten times larger, seen from 3 m. Every existing scene: identical images.

### Later steps

| Step | What | Size | Notes |
| --- | --- | --- | --- |
| 6 | **Clean slice**: each cell goes to one side of a plane, nothing lost | S to M | New command, no equivalent in the oracle. |
| 7 | **Hidden items**: a named matter inside is reported when visible, and freed as its own object | M | The core of the game. Contents stay stuck until exposed. |
| 8 | **Fine objects at rest as static**, others resting on them | M | `static_matter.rs`, `supports.rs`; finer ray steps. |
| 9 | **Loose contents in a closed container** | L | Needs better collision boxes; the riskiest step. |
| 10 | Breaking, fire, water, sand on fine objects | L | **In the physics session's files** (`fracture.rs`, `structure.rs`, `granular.rs`, `crash.rs`, `soft.rs`): wait for its port. |
| 11 | SDK, mesh import at a chosen size, saves and network when they exist | M | |

### Prototype, alongside step 1

A scene with a bench 10 times too large, objects designed in millimetres, the clock at 3.16. It needs no code to show an object and dig into
it (**S**). With step 1 the player can cut it into pieces that move. Keep objects `RIGID`: a static hollow one may fall through the floor
when cut free (section 4, airy boxes).

### Who it collides with

| Session | Files | Steps |
| --- | --- | --- |
| Physics (B7 not merged, B8 to B10 to come) | `world.rs`, `cut_resting.rs`, `islands.rs`, `grain_world.rs`, `commands.rs`, plus the five modules it owns | 1, 3, 4, 10 |
| Actors | `loader.rs`, `renderer.rs`, `surfaces.rs`, `models/mod.rs`, `actor_parts.rs` had uncommitted changes when I looked | 3, 5, 11 |
| Big city | `tp-render/src/objects.rs`, `regional.rs` | 5 (regional objects are refused, never touched) |

---

## 9. The three biggest risks

1. **Cutting moving objects has to be built first, in files the physics session is rewriting.** If it is built twice or merged badly, both sides lose time.
2. **A forgotten guard corrupts objects silently.** Nothing crashes: matter is multiplied by 1 000, a blast hits the wrong place, a phone shoots out of
   the water. One test per subsystem (step 4) is the protection.
3. **Thin and hollow objects may not collide well.** Boxes are few, at least 4 mm thick, and the physics engine's own tolerances are 5 to 20 mm. Solid
   objects should be fine; a thin-walled case with loose items inside is the hard case, and the one this game would like most.

---

## 10. Questions for the owner

1. **Must a fine object live in the room** (dropped on the floor, its pieces left on the table), **or can examining it open its own view?** If its own view is enough, option (c) may be the whole answer and steps 3 to 5 are not needed.
2. **Which sizes?** I suggest a short list: 1 mm for small items, 2 mm for parcels and suitcases.
3. **Contents: stuck in place until exposed, or truly loose from the start?** Stuck is much cheaper (step 7 instead of 9).
4. **Should a slice lose matter?** A saw does, a clean slice (step 6) doesn't.
5. **Is it fine that water, fire, explosions and sand ignore these objects at first?**
6. **A feature the oracle doesn't have: is that acceptable?** Its tests would be the port's own, since there is nothing to compare with.
7. **Do cut pieces stay moving bodies for ever?** The renderer draws 2 047 objects at most, and many small bodies cost physics time. A budget (the oldest crumbs removed) is simple; freezing them needs step 8.
8. **When?** I would start step 1 after the physics session's B7 is merged, because it is rewriting the same files.

---

## 11. What I did not check

- No timing was measured: the costs in section 7 come from sizes, and the times are estimates.
- Contacts of objects thinner than 12 mm, very light pieces, and the ghosting of a held object need a run.
- I read the cutting, edits, contacts, static matter and object rendering closely. I read fire, water, soft bodies, structure and crash only at their conversion lines.
