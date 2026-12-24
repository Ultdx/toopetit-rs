# Plants: what a scatter rule says of them

A terrain's `scatter[]` grows plants (prefabs, generated trees, the scene's models) by a density, points, or around others. This page holds
what tells them apart, how they lie, where they grow, and what of them stops what meets them. The example is `scenes/test-plants.json` (its
models drawn by `cargo run --release -p tp-scene --example plant_models`); the checks are `crates/tp-scene/tests/scatter_plants.rs`,
`crates/tp-world/tests/thicket.rs`, `crates/tp-net/tests/plants.rs` and `crates/tp-render/tests/plants_gpu.rs`. The ledges, the models and the
surfaces a rule grows on are in `terrain.md`.

```json
{"id": "mastic", "generator": {"type": "model", "params": {"model": "mastic"}}, "density": 0.55, "variants": 8, "placeMode": "centre", "sink": 0.03,
 "zone": "wood", "outside": "path", "densityZone": {"zone": "wood", "share": [0.1, 1]},
 "scale": [0.6, 1.35], "tint": {"from": [0.8, 0.92, 0.85], "to": [1.45, 1.15, 0.9], "steps": 3, "of": ["mastic-dark", "mastic", "mastic-light"]},
 "align": 0, "solid": false}
```

| Of a rule | What it says | Default |
| --- | --- | --- |
| `solid` | `false`: nothing bumps into its plants nor sees them in its way. `{"except": ["foliage"]}`: nor into these matters of theirs (a matter's id stands for every entry painted on it) | `true` |
| `collider` | `"none"`, as `solid: false`; `{"cylinder": [radius, height]}` (metres, up to 5 and 40): an upright cylinder about the foot of the trunk stands for the whole plant. Not with `solid` | its cells |
| `scale` | `[least, most]`, 0.5 to 2: a size for each variant. (One number is, as it was, the size of its prefab) | its own |
| `tint` | `t` (0 to 1): its colours from `1 - t` to `1 + t` times as light. Or `from` and `to`, what multiplies their linear red, green and blue at the two ends; `steps`, 2 to 8; `of`, the matters or entries it changes | none; 3 steps; all it is made of |
| `sway` | 0 to 4: what multiplies the sway of its leaves in the wind (below) | 1 |
| `align` | 0 to 1: how much of the ground's slope it leans by, 45 degrees at most | 0, upright |
| `zone`, `outside` | The zone it grows in and the one it keeps out of, each by its weight, now together too | anywhere |
| `densityZone` | A zone whose weight scales its density, from `share[0]` where it is nothing to `share[1]` where it is whole | `[0, 1]` |

Wrong values stop the load with the rule's name and the reason.

## Variants: a drawing, a size and a tint

A plant names its variant by its rule and a seed, as it always did. **Its size and its tint are the seed's**: the nodes of every level, the object
it becomes, the network and the saves have them without a word more. A rule draws as many of each as it has `variants` (8, at most 64 with these
options): sizes evenly spread between the two ends by their logarithm, tints in turn. `"variants": 1` with a range is refused.

**Sizes are made once, at 1 cm**, not read by a scale at each cell. A cell cannot be three quarters of one: read by the nearest cell, a twig was cut every
fourth cell at 0.8 and doubled every fourth at 1.25. `plants::resized` puts each cell where it falls and, enlarging, fills the place left between two cells
that touched: what is a cell thick stays so at every size, what touched still does; what is thicker grows or shrinks. A leaf is therefore as
thick on a small bush as on a large one, and a small one looks denser. Prefabs drawn by their shapes (`voxel-object` documents, parts), `solid`
and `superellipsoid` are **made at their size** instead, nothing resampled.

**Tints are entries of the palette.** A cell is a byte, its colour its entry's: each tint of each matter is a copy of its entry with another
colour, the same matter (what burns, weighs, crumbles is unchanged), written after the scene's own entries, which keep their places. The far levels,
the cut pieces, the grains carry them like any other. **A palette holds 255**: 3 tints of 4 matters take 8 (the middle one, when it multiplies by 1, is
the plant's own). Rules that ask for the same tint of the same entry share it. The crown of a generated `tree` cannot be tinted: near the eye
it is fronds, whose colour is their shape's.

**The same plant is held once.** A model is the same cells whatever the seed: the variants of a rule and the rules that scatter it share its
volume, its levels and its place on the card, for each size and tint. (Eight variants of a model without `scale` nor `tint` were eight copies.)

## Leaning

`align` reads the ground's slope under the plant's own width (a metre at most), the lesser of its two sides: a crest, a furrow or a brink leans
nothing. The plant is turned about the middle of its foot, its yaw first: a true rotation, which the object it becomes has too. On a `ledge`, level
by what it is, it does nothing; a generated `tree` is refused it (its fronds stand upright). The lean is counted in 2048ths of the direction its upright points to, 12 bits along x and along z in the last
word of the GPU's record of an instance, which holds its threshold: the CPU turns by the same counts. `override LEANING` leaves this out of the
shader of the scenes that do not ask for it.

## What stops what meets a plant

Walkers, bodies, wheels, sight rays (`raycast`, `reach`, `WorldQueries`), the camera and the places things are put down at read the static matter: it
has, for a rule with `solid` or `collider`, **another volume than the plant's cells**, made once a variant by the thread that makes its cells, or none.
A plant that lets all through is not in its index at all: a thicket costs a walker nothing.

The cells are still there for who asks:
- digging, cutting, blasts, fire and the grains they throw work on them;
- `VoxelWorld::raycast_whole` and `reach_whole`, `QueryFilter::whole`, `StaticCursor::prepare_whole` meet them: what a tool that cuts a bush, or a game that names what is looked at, asks.

A plant once cut, dug or blasted keeps `solid` (what is left of a bush still lets one through), but a cylinder says nothing of a stump: its cells
do. One that falls is a body like another. `VoxelObject::lets_through` tells a game which are gone through.

## Where they grow

`zone` and `outside` draw by their weights, one draw each. `densityZone` is a third: with `share: [1, 0.2]` in a wood's zone, the grass of a heath goes on
under its trees, five times thinner, and comes back as the wood thins out, over the zone's `transition`. The far canopy reads the three.

## As far as one sees (`far_canopy`, `TerrainChunkJob::canopy_rules`, `canopyAt` in `terrain_gen.wgsl`)

Plants are placed one by one up to level 7 (cells of 1.28 m, 1 to 2 km): past it they would be tens of millions, and one of 2 m is a pixel at 1.9 km. Past it each column of the ground draws what covers it, by chance, from the rules sown by density
(96, those that cover most first), whatever they are made of: a generated tree, a model, a document, a prefab.

- **Each is read from above once**, as the scene is loaded: the ground it covers, its crown's bottom and top, its width, the entry most of it shows. Its density, its zones, the heights it grows between, the ground it grows `on` and its `slope` are the rule's.
- **A crown** where it is half a cell or more; **its colour on the ground** it covers where it is smaller, from level 5 on: there the stamping leaves out what is under half a cell, and the ground went bare as one drew away.
- **Its crowns have entries of their own** (`RenderOptions`' `far_crowns`, flag 64), air in a node whose finer ones are asked for and not there yet (`farCrownAir`): a place seen near before its finer nodes are made shows its
  bare ground there, not crowns in cubes of 2.56 m. The colour it gives the ground keeps the plant's own entry.
- What is sown by points or around another is not drawn past the stamping. A cluster gives half the share over its threshold, everywhere alike.
- **The fresh water a game gives its land** (`give_fresh_water`) has no plant in it, near or far, but those of a rule that says `"inWater": true` (reeds, the pebbles
  of a bed). Near, a plant whose foot the water stands over; far, a node of the zone the water makes in a relief given by tiles, a quarter of it under water.
- While the plants of a place are being placed, its coarser node shows this cover: no bare band between the two.

## Memory of the far plants

A region of 16 × 16 columns lists its plants for the nodes far from the eye: 72 bytes each (`scatter::Plant`), no name. `RegionInstance` is the same
whole, made where one is asked for. A region of 24 plants or fewer has no search grid.

## What it costs

A variant, by its size (`scatter_plants.rs`, `variants_cost`; the models of `test-plants`, near the eye on the card):

| | Cells | At 1 cm | Its levels | On the card |
| --- | ---: | ---: | ---: | ---: |
| A bush, 124 × 84 × 128, at 0.6 | 24 000 | 232 KB | 43 KB | 290 KB |
| as drawn | 65 400 | 712 | 186 | 890 |
| at 1.35 | 152 000 | 1 436 | 467 | 1 795 |
| A pine of 3 m, at 0.6 | 71 900 | 1 272 | 507 | 1 590 |
| as drawn | 164 300 | 3 648 | 2 308 | 4 560 |
| at 1.35 | 369 600 | 6 692 | 5 703 | 8 365 |

`variants` is the price of variety: eight sizes of that bush from 0.6 to 1.35 hold what eight other models would, some 8 MB on the card when all are near: many for small plants, two
or three for a tree. Once made, none costs the generator more than another: its cells are read in place, whatever its size and tint.

Placing is not slower: 60 × 60 m of a game's wooded hills, 56 rules, five runs in turn on a busy machine, the least of each: 95 ms for its trees against 109 the
engine before, 152 against 187 with the bushes, 200 against 239 with all.

A size is resampled once, on a thread: some milliseconds for the bush, some tens for the pine at its largest.

A walk in the wood of `test-plants`: its 139 plants are 139 objects of the static matter when all are solid, 24 as their rules say. What a step costs the walker
both ways, on an idle machine only: `cargo test --release -p tp-world --test thicket -- --ignored --nocapture`.

## The plants right before the eye: `ClearPlants` (`RenderOptions::clear_plants`, `HostSettings::clear_plants`)

A camera in a crown sees its cells of 1 cm from a few centimetres: a leaf 5 cm away is a cube of a hundred pixels, and what one looks at is behind. They are as fine
as they can be; nothing finer is to come. Where a game asks for it, the view goes through the terrain's plants (leaves, stems, petals; their wood with `wood`) up to a distance,
then through fewer and fewer of their cells up to another. The fronds of a generated tree likewise.

- `ClearPlants::BEHIND` (none up to 0.9 m, all from 1.4 m, wood too) for a camera behind its character; `EYES` (0.12 m, 0.35 m, leaves alone) for its eyes: a trunk one stands
  against stays. A game sets the one its `CameraRig::mode` calls for (`exploration-demo`). None: every plant is drawn.
- The image alone: their shade stays, and whatever the world knows of them. Rock, walls and objects are never let through, those are the camera's to keep out of.
- Told in the test of the crowns drawn in fronds (`crownAir`): one of its own cost 3 % of the view's pass, asked for or not; so, 0.02 ms. A cell is whole
  or not there: by each ray's distance, some kept their edges alone.

## Plants pushed aside by who walks through them: `HostSettings::part_plants` (`tp_render::partings`, `tp_game::partings`)

The leaves and the twigs about a character lean aside, over 75 cm, and come back behind it: to the left or to the right of its way, the side they are on, 6 cm at most and 10
with what still comes back; none forward nor back, so no ring of leaves stands about it, and a few may touch it. The gap between the two sides is no straight one: it wanders by a few cm, by waves
that stand still in the world, so a leaf keeps its side as one goes by. What it pushed follows it on a spring (1.3 swings a second), goes past it
when it stops, and rests. Its way is the one it walked over the last 25 cm or so, turned 3 radians a second at most, the last one while it stands or goes back. Every character on its feet, the player's or not; the eight nearest bodies within 30 m of the eye are counted, what follows one counted as a body. A game of its own
tells the renderer its bodies: `VoxelRenderer::set_partings`, with `RenderOptions::part_plants`. The way it gives them (`Parting::way`) must turn a little at a time, and stay through a step back:
one that trembles by a degree or jumps by a half turn takes the leaves from one side to the other.

- **Seen alone.** No voxel moves: the view reads each leaf where it stood before it was pushed (`viewParted`). Physics, queries, the network and saves have nothing of it, and its
  shade stays where it was.
- **What gives way**: leaves, stems and petals of the terrain's plants; and a wood that only plants one goes through have (`solid: false`, or solid but for some matters of theirs): its entry in the
  palette must be that of no tree, else those twigs stay, as every trunk does (`bending_matters`). Their foot stays too: nothing moves in the first 5 cm, all of it from 90 cm up. A leaf keeps its shape: none is squeezed by more than a sixth
  (what it moves changes that slowly with the distance).
- Grass drawn as blades and the fronds of generated trees are not pushed. Leaves that move are a little blurred by the image's smoothing over time.
- Costs, 1280 by 720, RTX 2070: 1 ms with a body 2.8 m away in a scrub that fills the image, the worst found; nothing without it. In the rays' own program it cost 1.9, most of it for code that
  was not even run: it has a program of its own, over the tiles the bodies reach.

## Plants leaning in the wind: `HostSettings::lean_plants` (`tp_render::leaning`)

The leaves near the eye lean with the scene's wind (`environment.weather`: `wind`, `windDir`, `gust`), how far from the eye told in metres (`RenderOptions::lean_plants`, 14 at most; 0, the
default: none does). Seen alone, as the partings above: no query, no blow, no save knows of it.

- **Each as much as it sways.** A leaf, a stem or a petal moves by its look's `sway` (0 to 1), and the twigs of a plant one goes through as the most of its leaves. **`sway` of a scatter
  rule** (0 to 4, 1) multiplies that of its plants alone, whatever other plants share their matters: 0, those trees stand still. It is written as tints are, a copy of each of its
  leaves' entries in the palette.
- **Two amounts at a time** (`Kinds`): the matters there are gathered in those that sway the more and the less, each kind moved by one amount, the mean of its own. A scene with one or two
  amounts has them exactly.
- **The field** (`leanOf`, the same words in the shaders that read it; a test holds them together), for a leaf that sways by 1 in 3.6 m/s: nothing at the foot, 3 cm from one end of its swing
  to the other at 12 cm over the ground, 6 at 30, 7 at 1 m, 11 at 8 m; as the wind goes, up to 2.5 times that. It fades from half the distance on and is nothing at its end.
- **Gusts cross the plants.** Those of the water and of the grass (`rippleStrength`, `P.windPhase`), and in each a front six times shorter, some 20 m from one to the next, which goes as they
  do: it lays the plants down one after the other, and they rise behind it. `gust` says how much. Nothing more to set.
- **How.** The view's rays go through those leaves up to that distance, and each tells in which 32nds of the way it met some, of either kind. A small program (`leaning_tiles.wgsl`) brings
  those marks to the tiles of 8 x 8 pixels the wind moves them to. There alone a second walk (`viewLeaning`), which sees the leaves of a kind alone, follows each ray's way back to where what
  it meets stood: a line from one place told to the next, 30 cm at most where it comes down on the ground, 60 near the eye, then 1.2 m. The plants are bent as those lines are, whole,
  without a crack. Every level of detail and any plant, no mesh.
- **A tree's branches stand still** (only the twigs of plants one goes through follow): its leaves slide off them by a few cm. Give a tree little sway, or none.
- **The ground under a plant** is a square of 32 heights a side, a metre apart, about the eye (`height_at_scale`): the generated relief's, not what was dug or built since. A trunk does not
  move, nor the plants that are objects, nor fronds and blades of grass drawn as meshes, which have their own movement.
- **Lit where it stood.** A leaf keeps the light and the shade of its place, or they would come and go as it moves. The shade it casts stays where it was.
- **With a body that pushes it aside** both ways add up. **The TAA follows it**: by the same field, where it was an image before.

## Placement and distant stands

A region reuses the expected count and seed prefix of each density rule across its 256 columns.
It omits a rule only if the range of zone weights rules it out everywhere. Mixed regions still
use the original per-sample tests. Explicit points and plants relative to a parent keep their
own placement paths. No change to instance identifiers, the stamping distance or the cache budget.

Above the stamping levels, the canopy shader represents a stand rather than individual trunks.
Its occupied cells reach down to the first free relief cell. The upper extent and coverage
threshold still use the crown. Height above ground limits the visible size. A broad, flat
cover colours the ground instead of blocking a tree. This is a distant visual approximation only.

When more rules compete than fit, three quarters of the slots go to silhouettes at least
three quarters of a cell tall at the first unstamped level. The rest preserve ground variation.
Either group can use unused slots. Within each, prefer one rule per inclusion zone before
repeating a zone. Prefer full-cell crowns first, then larger coverage. Without overflow the
original descending coverage order is unchanged.

On native builds, set `TP_CANOPY_REPORT=1` to print a summary and one line per eligible
canopy rule to standard error when the renderer receives the canopy. `rule` is the original
scatter index and `rank` is its position in selection order, both from zero.
`kept=0` denotes overflow. A zone or exclusion of -1 means none. `entry` is the crown
entry, `palette` its ground colour. Width, bottom, top and maximum dimension are in voxels.
A separate `canopy-colour` line per distinct entry gives its actual matter, look and linear
base RGB from the renderer tables after resolving aliases. Lighting, patterns and regional
overrides can change the final pixel. No report is constructed when disabled.

The top view, the projected coverage votes and display grids from 8 cm use a common
tie-break for multi-tint trees. If a single wood colour wins but foliage accounts for
more than half of all occupied samples, use the most represented leaf tint. A bare trunk,
a tie or a different material keeps the original result. No new entry or cell is created.
The source volumes, collision geometry and close-ups are unchanged.

## Projected stands (experimental branch)

A native renderer with `far_canopy` enabled can compare two modes in one binary.
Set `TP_CANOPY_HYBRID=1` while compiling `tp-render` to package projected
stands as the default. Without it the default is the reference behaviour.
Setting the same variable to `0` or `1` before loading a scene overrides that
choice on native targets. Other values keep the packaged default. The scene,
physical plants and saved world are unchanged. Keep settings, hardware, route,
time and warm-up identical. For timings, unset `TP_CANOPY_MASK`.

In both modes each terrain job reuses the scatter selection for each of the
five stamping thresholds (0, 8, 16, 32 and 64 voxels). The rule mask, least
eligible size and search radius depend only on the terrain's rule dimensions.
Other thresholds are computed on demand. Region availability and the relief
level are checked on each query. A live region thread already checks the batch
for missing regions. Only a warm-up or a synchronous fallback needs a separate
placement pass. The parent stays visible until all eight children are available.
Adjacent parents can still refine on different frames.

At level 8 (2.56 m cells) and above, mode 1 places tall density profiles first.
If the input exceeds 96 slots, crowns with the same growing conditions can share
one projected profile. It sums their optical depths, weights the size by cover and
keeps one representative colour. Same-colour rules share first. Above 72 profiles,
different colours with the same growing conditions may share too. The usual
`TP_CANOPY_REPORT=1` also emits `canopy-member` linking an original rule number to
its representative. A retained rule is not proof of an occupied or visible pixel.

The probability of covering an eligible column is `1 - exp(-cover * weight)`.
Stratification in groups of four spreads samples across the terrain. A crown
shorter than one cell or narrower than half a cell contributes its ground colour.
A taller one also leaves that colour under its volume. When a pending refinement
hides the large volume, the ground can still show the stand. Geometry of individual
plants at levels 0 through 7 still uses the shared variant grids. The fallback is
a population estimate, not the last image or a persistent instance. Changes in
zone samples, quantised heights and soil can change the estimate at the next level.
The 96-profile cap still applies. Thin zones, isolated points, plants around a
parent or the part of a landscape outside the terrain root window have no
guaranteed representation. Fog and terrain occlusion still apply.

### Diagnostic distance bands

Set `TP_CANOPY_MASK=all` or a numeric inclusion-zone index before creating the
renderer. `off` disables the pass. It selects the retained profiles whose mean
crown top minus sink is at least 1.92 m, both raised volumes and their surface
footprints. Only level 8 and coarser hits count, excluding finer stamped trees.
A numeric zone selects its inclusion, independently of any density modifier.
The renderer prints `canopy-mask mode=` with each scene's final palette size.

- `inactive` skips reservation without terrain, scatter or a far canopy.
- `tags` reserves two renderer alias slots before the normal aliases. This
  leaves two fewer slots for ordinary crown flags during diagnosis. The tag is
  assigned after grouping. World palette indices remain unchanged.
- `materials` works with zero or one remaining alias. It leaves every byte
  and flag unchanged. It tests the actual hit entry against a 256-bit set.
  Only leaf-flagged entries (`foliage`, `stem`, `petal`) of selected profiles
  qualify. An entry shared with an excluded profile is omitted. With `all`,
  several tall profiles can share one entry across zones. With a single zone,
  another zone using the same leaf may leave no evidence for that entry.
  Standard error lists each candidate entry and RGB with `included`, `shared`
  or `non-leaf`. Check that the ground itself does not use a selected leaf.
  This fallback can miss valid trees and cannot distinguish an unrelated
  surface made of the exact same entry. It measures the profile height
  threshold at loading, without reconstructing individual tree heights.

The last pass reads the first opaque voxel hit and its ray length in metres.
The output bypasses fog, temporal reconstruction and subsequent water shading.
Sky and non-terrain are black, other terrain is grey. Hide overlays before
counting. At reduced resolution several output pixels may share a traced ray.

| Distance (km) | 0–2 | 2–5 | 5–10 | 10–15 | 15–18 | 18–20 | 20 and up |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Colour | Blue | Cyan | Green | Yellow | Red | Magenta | White |

For a headless check, run the ignored `tp-render` test
`tree_lod::tests::canopy_distance_bands` with `TP_CANOPY_MASK=all`.
Its camera observes a half-wooded 4,096 m square in five fixed views and
a retreat of 221 samples. Readbacks make it a coverage test only.
