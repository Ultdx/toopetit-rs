# The palette: room for the matters of many biomes

A cell is a `u8`: an entry of the world's `Palette` (255 at most: 37 built-in, the game's setup, then 200 of the scene). A game's first biome took 79
of them and its four characters 120. Its world is planned with 500 to 800. This note says who reads a matter, compares three ways out, and
describes the first one built.

## Who reads a matter, and what they need of it

An entry says two things: a **matter** (density, strength, friction, fracture, grains, prints, fire) and a **look** (colour, roughness, glow, layers,
tiles). 500 to 800 "matters" are some fifty matters under 500 to 800 looks.

| Reader | Needs | How |
| --- | --- | --- |
| `tp-physics` (masses, contacts, structure, fractures, grains, prints, fire, wheels) | the matter | tables of 256 made from the palette, read by cell in the hot loops |
| The world's rules: `on:` lists, surface rules, craters' reach, `only_materials`, islands | the matter, sometimes the entry | ids resolved once at load |
| Events, rays, queries, grains and debris in flight | an id a game can look up in `world.palette` | `u8` |
| Generators (CPU, and `terrain_gen.wgsl`), scattering, reduction of nodes, atlas | to tell cells apart; air; what is light | bytes copied, packed, compared |
| View rays, sun maps, light grids, lamps | air or not, transparent, glowing, smooth | `P.entries`, a uniform |
| Lighting, layers, tiles, skins, outline, tufts | the look | `P.looks` (256), `LY` (400 layers: 65,024 of a uniform's 65,536 bytes), `SL` |
| Saves, network, baked models, goldens | bytes in runs (`encode_brick_vec`) | a palette's fingerprint says both sides have the same |

So a byte is copied, coded and compared in some 160 signatures of 43 files, and looked up in some 60 places of the world and the physics.

## Three ways

| | (a) A palette for each model | (b) A palette by region of the terrain | (c) `u16` everywhere |
| --- | --- | --- | --- |
| What it frees | characters, vehicles' and props' models | the terrain's own biomes | all |
| CPU memory | nothing per cell; 1 to 3 KB a model | one byte a column, 1 KB a region | a brick 4 to 8 KB (a game of cliffs holds 1.9 GB of heap) |
| GPU memory | 1 KB a model + 80 bytes a look | 8 free bits of a brick's record | the atlas's plain bricks 4 to 8 KB; the small ones (4 matters in one `u32`) no longer fit their record |
| Hot loops | none: what a ray asks of a cell it asks as before (0.015 ms a frame where looks are read, RTX 2070, 720p) | one shift and one `or` a cell met | twice the bytes of each walk, copy and reduction; physics' tables of 256 become 65,536 or a lookup |
| Code moved | models, the renderer's object tables, pieces of a model | generators (both), reduction at a border, terrain reads, rules' names | all of the 160, runs, saves, protocol, baked files, goldens |
| What breaks for a game | nothing, see below | a terrain cell needs its region to be named | every `u8` it wrote; its saves |
| By steps | yes, useful alone | after (a), on its tables | no |

**(a) first, (b) next, (c) never.** (c) pays everywhere, for ever, for variety that any one place does not have: no brick comes near 256 matters. (a) and
(b) keep the byte and say *where* it is read. They share their GPU side: looks past 256, and tables of 256 entries chosen by what the cell belongs to.

### (a) has two readings

*The cells point into the model's palette everywhere.* Then each of the 60 places that looks a cell up must first ask whose it is, and
translate what leaves the model (rubble, grains laid on the ground, debris, events) and what enters it (ash, snow, a block built on it). A
place forgotten reads another matter and says nothing. A game that reads `o.volume.get(x, y, z)` and asks `world.palette` is wrong in silence.

*The cells stay the world's, the picture alone reads the model's palette* (**kept**). In the world a cell of a model's own colour is the entry it
is painted on (`plastic`, `skin`…): always right in `world.palette`, for the physics, for old code, on the ground where it falls. The volume
carries its **paint** (`tp_voxel::Paint`): where its colours are read (its model's data, held already) and the place of its corner there. The
renderer, which keeps a copy of each volume it draws, writes the colours in that copy. Physics, saves, protocol and hot loops are as they were.

What it costs: whoever cuts a piece out of a volume must hand it its paint (`Paint::moved`), in eight places of `tp-world`; one forgotten gives a piece
drawn in its bare matter, and nothing worse. A colour is found by its place: matter that a crash pushes elsewhere in a body takes the colour of the
place it comes to.

## Step 1: a model's own palette

```json
{ "palette": [ … 200 of the scene's own … ],
  "models": [ { "id": "guard", "baked": "models/guard.vox.json.gz" },
              { "id": "guard-red", "baked": "models/guard.vox.json.gz",
                "palette": [ { "id": "guard-c3", "matter": "cloth", "look": { "color": [0.5, 0.02, 0.02], "layers": [ … ] } } ] } ] }
```

**When.** A model can ask for its own palette with `palette` (a list, empty or not). A scene that fits keeps its shared
world entries. Count the regional bytes too. If the combined entries exceed the limit, models outside the terrain
receive their own tables. Two models that disagree on a local name also get separate tables, in either load order.
If two stamped models disagree, give the colour a common scene entry or choose distinct names.

- `palette` (model): entries written as a scene's, for the colours they name; the others are the file's, on its matter.
- A colour that the scene's `palette` names stays that entry, in the world as in the picture.
- A model scattered by the terrain, or made by a prefab, is stamped in the terrain's bricks: its entries stay the scene's, and are counted (step 2).
  Asking `palette` of it is refused at load.

**In the world.** `world.palette.material_index("guard-c3")` is the entry under it (`guard-red:guard-c3` where two models have a colour of that
name). `material` of a ray, an event or a query is that entry, never ambiguous. The colour itself: `VoxelObject::look_at(&world.palette,
cell)`; the model's palette: `Palette::own_of("guard")`. What is thrown off a model keeps its colour in the air (`tp_world::tints`) and is its
matter where it lies. A model added to a running world takes entries while the scene's models do and there is room, else has its own.

**What changes for a game**, the day its scene no longer fits: a character's cell is named `cloth`, no longer `guard-c3` (a name shown to the
player by the look's id, a filter on those names: to be asked of `look_at`, or of the actor hit). In its saves of before, the
cells of models (a limb hurt, a piece) read as the entries that took their place, as at any entry added to a scene; the scene's own stay.

**In the picture** (`tp_render::own`). At the head of the objects' slots (`objectSlots`, bound already: 8 storage buffers and 16 textures are all a
browser gives): the looks past 255 with their layers and tiles, then the look of each of 256 cells for each palette. An object's record says where its
table is (`obj(1, id).w`, which nothing wrote); `lookAt` and `lookPart` read them. A cell of a painted object is one of its colours or an entry of the
world's (snow on a shoulder, ash), the built-in water, mirror and light at their index in every object. **Which byte a colour takes**
(`Palette::cells_for`, once, kept as the world's palette grows): one where light does as at that colour, going through or not, glowing or not. A
ray of light asks `P.entries` that at each cell it meets and must not ask whose the cell is: written so at first, that question alone cost every scene 1 to 3 % of its
image, own palettes or not, and half the sun's map again.

**Limits.** 256 models a scene. A model's colours: 256 less the last matter's index (219 without a setup). Their looks: 65,000 in all; three layers
each, no limit in all (the scene's keep their 400). Four transparent colours a model and four that glow (more where the scene has such entries): light does
not go through the next; one that is both is transparent alone. Seen through a pane of one model, the cells of another that have the same byte are not drawn, as
those of the same entry behind a pane of the scene. An entry that the world takes or lays on a model after it, where a colour has its byte: the picture shows
its matter's look there, and light does at that colour as at the entry. Vehicles read from another scene (`VehicleKit`) still take entries of the world's.

### Importing and restoring rows

Use `ModelGenerator::from_palette` for a loaded model. It uses `Palette::model_entries` in the file's order.
A world entry named `model:colour` cannot take the place of a private colour. Identical definitions may occur at
several local positions. Each keeps its position. Conflicting definitions within a model fail at load.
The `region:` prefix belongs to regional tables.

`Palette::put_own` checks the material, look, row count and cell assignments. Distinct local positions require
distinct bytes. Older model tables can omit the entire map. A second import must match the installed definition
and any explicit mapping. A new world entry sharing a private byte must preserve its light response.
`Palette::apply_state` validates on a copy and installs the result only on success.

### Reading coarse foliage

The ray uniform includes a 1,024-byte `crownRows` table. It maps coarse terrain and stamped crown bytes to
their source entries and carries their near and far flags. The view and light rays consult it from level 2
(4 cm) in these trees. Other objects and fine cells keep the original world and model tables. Adding a
private colour or a transparent world row after streaming starts leaves loaded crowns and their lighting intact.
Ship the matching shaders with the renderer.

Crown slots come from unused bytes. When they run out, the source leaf stays visible and has no separate
far flag. Near fronds sharing a source byte can then share the fade.

### Adding terrain materials while streaming

Use a clone of the world's palette. Add a physical material with `define_terrain_material(MaterialDraft)`
or an appearance on an existing matter with `define_terrain_paint(MaterialRef, LookSpec, &str)`.
Install the resulting state before writing the new byte into any terrain cells.

```rust,ignore
let mut p = (*world.palette).clone();
let row = p.define_terrain_material(tp_voxel::MaterialDraft {
    id: "marl".into(), base: Some("stone".into()), density: Some(1730.0),
    ..Default::default()
})?;
world.grow_palette(&p.state())?;
// Apply terrain edits using row.
```

- Both methods first try the usual append path. When blocked they can claim an unused
  `gap~n` created by the regional loader. The name alone gives no such permission. Keep these
  placeholders out of authored cells. A claim cannot take an existing regional row or a
  model's paint byte or referenced material. A full table without a usable reservation
  returns an error. Looks still have their own capacity. Failed additions leave the
  palette intact. Regular `define_material` and `define_paint` retain their append policy.
- Load a save or a mirror over the same base scene and pinned reservations. A claim never
  moves another entry. A version change refreshes physics and rendering even when the new
  entry reuses a look and neither table grows. Obtain checkpoints from `Palette::mark()`.
  The mark now includes four words for claimed reservations. When constructing a mark by
  hand, supply `claimed_terrain` or use `..Default::default()` for an unclaimed base.
- The host forwards palette changes to `VoxelRenderer::extend_palette` before syncing edits.
  A custom host must do the same. In `TP_FRAMES`, `palette` reports CPU milliseconds inside
  this upload on the frame that changes it. This time is included in `sync`.
- A collision with a crown alias activates a 256-byte conversion table and a set of
  rewritten coarse edit coordinates. Generation keeps the original scene dictionary.
  Only parents built from edits after activation decode generated cells to their source
  before reducing edited children. This includes late batches and previously stored
  siblings. Such parents retain the source colour and light response of leaves but
  omit the optional near and far proxy fades. Untouched crowns retain both flags.
  Neither resident data nor the generation queue needs a sweep. This supports adding
  materials to edited cells. It does not change the original terrain generator's rules.
- In the GPU node copy the parent sign distinguishes rewritten rows. A generated root
  still has parent -1. Climbing strips the sign on positive parent indices. The fourth
  word, including arrival time and lighting, keeps its old layout. Atlas and uniform
  sizes are unchanged. Run the ignored CPU test `live_crown_cost` with `--nocapture`
  to compare merge costs. The headless `live_crown_gpu_resolution` checks the same
  source selection as the view and light rays.

## Step 2: regions of the terrain

**A byte's matter is the same in every region; a region changes its looks alone.** The physics, the world's rules, grains, pieces, events, the
network and the saves read the byte as before, and `P.entries` (air, transparent, glowing, smooth) stays the same for a byte everywhere: a ray never
asks the region. The picture alone does, where it reads a look (`lookAt`, `lookPart`), as it does a model's own palette.

- **The scene** says `terrain.palettes: [{ zone, entries: [{ id, matter, look }] }]`. An entry of a region is painted on a matter (an entry of the
  scene, `stone`, `soil`…) and has its own look. Rules and surfaces of that zone name it by its id.
- **Its byte.** The loader gives the entries of the regions bytes of their own, shared by all regions and kept for a matter: the k-th regional
  byte of `stone` is a world entry `stone~k` of that matter, transparent, glowing and smooth as it is. A region's k-th entry on `stone` takes it.
  So a byte is one matter everywhere, and its look is the region's.
- **Room.** 255 bytes: 37 built-in, the game's setup, the scene's own entries (common to every region), then the regional bytes. The regional
  bytes needed are, for each matter, the most entries on it any one region has. Each region may look different on all of them: looks in all,
  regions × regional bytes (1 024 with four regions of 256 bytes' room is more than the bytes allow: the room is what the common entries leave).
- **The region of a place** is the first of the scene's regions whose zone weighs half or more there. The renderer makes a map of them over the
  terrain's extent at load, on a thread of its own (`TerrainChunkJob::region_map`, 1024 cells a side at most, 2 m at least: 20 m for a land of
  20 km), and keeps it in the objects' slots after the own palettes' tables (`own::RegionLayout`): a byte a cell. The lighting asks it where it
  meets the terrain (`regionOf`, its head's word told by `P.looksOn.y`), a border a cell wide, grained by half metres; the generators, the nodes
  and the rays of light never ask it. Until it is made, the terrain shows its bytes' world looks.
- **The crowns' aliases** (near the eye, and the far canopy's) show the look of their byte in every region's table too.
- **Saves** keep their bytes. A game whose entries move into regions changes their bytes: its saves of before read other entries there.
- **Bytes that stay** (`terrain.regionBytes: { "stone~0": 250, … }`). A save reads a cell's matter by its byte; left to the loader, the regional
  bytes follow the scene's own entries, and one entry added there moves them all. A scene that gives each regional byte its place by name keeps
  them: past its own entries, the bytes between kept apart (`gap~n`). A regional entry that needs a byte more is refused, its name told and the
  next byte free; a byte given that no region needs any more keeps its matter. A region's entries on one matter take its bytes in the order they
  come: one added after them moves none (`the_regions_bytes_a_scene_gives_stay_when_entries_are_added`).
- **What it costs** (`region_palettes_drawn.rs`, `what_regions_cost`, 1280 by 720, a land seen from 1 600 m, two runs each): no region 2.73 and
  3.21 ms of the card a frame; two regions 2.78 and 2.77; five regions of 180 entries each, 965 looks in all, 2.71 and 2.71, and 1.1 MB of the
  card (the map 1 MB, a table 1 KB a region, 80 bytes a look). 2 048 looks cost as 1 024: a region more is a table more.

## Step 2 as first written

Tables of 255 entries as a model's, all starting with the same common part (built-in, setup, what the scene says common). `terrain.palettes: [{ zone,
entries }]`; a column reads one. On the GPU the table's number goes in the 8 bits free at the top of a brick's record (`subblocks.z`) and beside the
matter of a uniform node (a negative `i32`), so a ray pays a shift. A coarse node across a border takes the table of most of its cells, the
others their nearest look in it. In the world, ids of 16 bits (`region << 8 | cell`) beside the `u8`, which stays right by the rule of step 1:
the entry of the common part under it. What it needs outside this step: both terrain generators, `scatter.rs`, the reduction, 12 reads of columns.
Then the scene's 400 layers move out of their uniform, as a model's.

## Temporary cell appearance

The optional `tp_game::Game::draw_cells(&mut self, world: &tp_world::VoxelWorld, out: &mut Vec<tp_game::CellAppearance>)`
runs once after `frame_update`. Append the complete current set, in stable order when convenient. An empty set
restores the current source, including subsequent edits. Resolve the last request for each cell.

```rust,ignore
out.push(tp_game::CellAppearance { object: Some(id), cell: [2, 4, 1], entry: tint });
out.push(tp_game::CellAppearance { object: Some(id), cell: [2, 5, 1], entry: 0 });
out.push(tp_game::CellAppearance { object: None, cell: [-11, 0, 3], entry: tint });
```

Cells are centimetres from the rigid volume's local corner or, with `object: None`, from the terrain origin.
Use an existing world entry for `tint`. Zero hides a cell. Empty space stays empty. This layer has no simulation,
picking, save or replication state. A mark moves with its object. A caller that splits or replaces an object
must reattach its marks. The override suppresses model paint only at the target, even if the tint
is the same entry as the underlying matter.

Use `Palette::world_entry(id)` for a strict world lookup. Check `Palette::can_tint(Some(volume), tint)`
for a rigid volume or `Palette::can_tint(None, tint)` for terrain. Zero is a separate hide operation.
Pass the original world entry to `CellAppearance`. The host calls `Palette::tint_entry` once per distinct
tint and target when rebuilding. If the model or any terrain region uses the byte, the host looks for
a free world row with the same matter and exact appearance. If none exists, the cell retains its
original appearance and the host warns once per rejected byte. A palette version change triggers a
new check even if the volume did not change.

Skinned parts use the existing asynchronous mesh path. Regional objects,
intact stamped scenery, lattice-deformed objects and cloth drawn only by the renderer are outside this hook.

An unchanged ordered list costs one comparison and a revision check per marked object. On a change, the host
regroups cells and copies only affected volumes with effective edits, at most once per changed object. This
can be expensive on large volumes or with constantly changing skins. Group nearby marks and update in batches.
Terrain changes restage the affected resident 16³ rows from their current contents and never enter the edit
store. Uniform rows are temporary. Terrain marks appear only at centimetre detail. Coarser levels, terrain
normal generation and world queries use the underlying shape. Choose object volumes for deep visual cuts.

## A game's own particles, for the image alone

The optional `tp_game::Game::draw_particles(&mut self, world: &tp_world::VoxelWorld, out: &mut Vec<tp_game::DustParticle>)` runs once a frame,
after `draw_cells`: what it puts in the empty list is drawn in this image with the world's debris (sparks, embers, a trail).

```rust,ignore
let tick = world.tick as u32;
out.push(tp_game::DustParticle { p0, v0, t0: tick, die: tick + 40, material: spark, size: 1.5, rest: false, tint: 0 });
```

- A particle flies from `p0` (m) at `v0` (m/s) under gravity since the step `t0`, shrinks over its last quarter second and is gone at the step `die`;
  `rest`: it stays at `p0`. `size` is in cm, `material` an entry of the world's palette: one that gives light stretches with its speed.
- The game keeps its list from frame to frame. The world has nothing of it: not in `max_particles`, in a save, nor sent. A host's image and a guest's
  each have what their own game gives.
- `tint`: 0 for the matter's colour, `DustParticle::tint_of([r, g, b])` for another. With `| DustParticle::TINT_GLOWS` the light its matter gives is
  of that colour too, as strong as the matter's: one entry that gives light serves sparks of any colour.
- An image has 65,536 particles at most, the world's first.

## A game's own lights and waves, for the image alone

`GameContext::flash(at, color, radius_m, seconds)` sets off a light that goes out by itself, `GameContext::shockwave(at, radius_m, strength)` a ring that bends
the image as it grows, for 0.7 s. Eight of each at once, the last ones. Both are this player's image's alone: for all to see them, each game sets off its own on
what it is told (an event, a public state). A light an object carries has the light grids made again when it comes, moves or goes: a flash does not go
through them, it is the one for a fifth of a second. A `GameEvent::Blast` has a wave of its own already.
