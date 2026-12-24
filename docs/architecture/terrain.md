# Terrain: a relief in volume, and what grows on it

What a scene's `terrain` may ask beyond the oracle's format (heights, curves, zones, rules, caves, overhangs): written in Session 50 for
games whose ground is cliffs. Lengths are in **voxels** (1 cm) unless said otherwise; altitudes count from the terrain's origin. The example
is `scenes/test-cliffs.json`, `scenes/test-rocks.json` for several rocks; the checks are `crates/tp-scene/tests/{displacement,relief_options,scatter_models}.rs`,
`crates/tp-net/tests/cliffs.rs` and `tp-bench gen-parity`.

## The relief displaced in volume (`generator.params.displacement`)

A map holds one height a column: `p` is matter when `p.y < h(p.x, p.z)`. Displaced, the map is read beside the point: `p.y < h(p.x + u, p.z + v)`.
Read further up the slope, the rock comes out of the wall; further down, it goes back. Fissures, ledges and overhangs come from there
(`tp_scene::displacement`, `shaders/terrain_gen.wgsl`: `dsp…`).

**Two families of near-vertical joints at right angles** cut the rock. Each is looked at from its side: how far its rules move the rock depends
on the place **along** the wall and on the height, never on the place **into** the rock. What stands out therefore goes on, at the same place
along the wall, into the rock behind it: no block is drawn apart from its wall. The way each wall faces, read once a few metres around
(`make_guides`, two hidden zones), gives each family its sign and its share, so a fissure is a hollow on both sides of a ridge.

```json
"displacement": {
  "zone": "rocks", "outside": "path", "turn": 28, "dip": [0.1, 0.04], "bend": {"size": [220, 360], "by": [46, 34]},
  "rules": [
    {"shape": "ridged", "size": [700, 2600], "depth": 150, "octaves": 4},
    {"shape": "columns", "size": [240, 1100], "depth": 70, "tilt": 0.1, "lean": 0.12, "crack": [10, 120], "wear": 16, "irregular": 1, "patchy": 0.3},
    {"shape": "blocks", "size": [90, 170], "depth": 26, "tilt": 0.16, "crack": [3, 26], "wear": 7, "irregular": 1, "lean": -0.22}]}
```

| Of the whole | What it says |
| --- | --- |
| `zone`, `outside` | Where it acts (the zone's weight scales it), and a zone it keeps out of: the ground there is the map's |
| `turn`, `dip` | Direction of the first family (degrees); slope of the beds along each, a quarter at most |
| `bend` | How its fissures wander: the lengths of their bends and how far they go (a quarter of the length at most), along the wall and up it |
| `span` | How far around the way a wall faces is read (250) |
| `rules` | Seven at most for its walls, which add up and move the surface by 13 m at most together; three of `slabs` for its ground |

| Of a rule | What it says |
| --- | --- |
| `shape` | `columns`: pillars between fissures that run up the wall, each broken at its own heights; `strata`: beds along the wall, each broken at its own places; `blocks`: no fissure runs through (a Voronoi lattice); `ridged`, `fractal`: continuous noises, for buttresses and for the grain of the rock; `slabs`: level ground cut from above ([below](#cracked-ground-slabs)) |
| `size` | Of its blocks or waves, **along the wall and up it**: 8 to 2 048 (65 536 for a noise) |
| `depth` | How far a block stands out or goes back at most (512), a noise's amplitude |
| `irregular` | How far its fissures are from an even spacing, 0 to 1 (0.8) |
| `tilt`, `lean` | How far its faces lean (0 to 1); how far its fissures are from upright, its beds from level (-1 to 1) |
| `patchy` | How much of the wall is left without it, by large patches (0.5; 0 for a noise) |
| `crack` | How far each side of a fissure opens at the face, and how deep it goes, for the largest: most are tighter |
| `wear` | How far the edges of its blocks are worn round |
| `octaves`, `seed` | Of a noise (1 to 4); of any rule |

### Several rocks in a world

`displacement` may be a list of such recipes, twelve at most (64 rules together), each with its zone, its turn, its dip, its bends and its rules:

```json
"displacement": [
  {"zone": "red-rock", "turn": 14, "dip": [0.03, 0.02], "rules": [{"shape": "strata", "size": [1700, 190], "depth": 64, "wear": 22, …}]},
  {"zone": "black-rock", "turn": 6, "rules": [{"shape": "columns", "size": [46, 420], "depth": 24, …}]},
  {"zone": "pavement", "rules": [{"shape": "slabs", "size": [130, 230], "depth": 10, "crack": [10, 60], …}]},
  {"zone": "pale-rock", "turn": 25, "rules": [{"shape": "ridged", …}, {"shape": "columns", …}]}]
```

- **The first recipe whose zone holds a place has it**, the next ones what it leaves, as with the surface's `rules`: the last may take the whole
  map. The walls' rules and the slabs are shared out apart: a pavement takes nothing from the cliff under it.
- **Where two rocks meet, one turns into the other** over some metres, as far as the deeper of the two moves its walls, whatever the zones'
  own borders (two boxes that touch are fine). Cut off there, a wall would end in the air; left to the map, it would show a smooth seam. What the zones
  hold together stays what they say. Where three meet the third goes out first: the rock is smoother over a metre or two.
- **A rule for a part of a rock only** is written as a recipe before it: the same `turn`, `dip`, `bend`, `seed`s and rules in the same order, one
  more at the end, the part in its `zone`. The rules they share give the same fissures in both, so that only the one more comes and goes.
- The rock's matter is the surface rules' affair: give the plain zone of each rock an `under` (and a `surface` where it is bare).
- A column reads two recipes at most. A node of cells drawn from afar reads the first four that act there.

### Cracked ground (`slabs`)

On level ground the map reads the same beside a point: nothing moves. A rule of `slabs` cuts it from above: slabs seen from over them, each at its
own height and its own tilt, gaps between them. Their sizes go from none to several times the rule's, one joint in five is tight, the others open
and close along their way. How far a column is cut does not depend on the height: nothing hangs there. It fades out from a slope of 0.4 (22°)
to 0.8 (39°).

| Of a rule of `slabs` | What it says |
| --- | --- |
| `size` | Of its slabs, along the recipe's `turn` and across it (8 to 2 048): `[70, 2000]` makes furrows |
| `depth` | How far a slab stands over the ground or under it at most (256); nearly half of them within a quarter of it |
| `crack` | How far each side of a gap opens (64), how deep it goes under the ground (512), for the largest |
| `tilt`, `wear` | How far the slabs lean (0.05: 5 cm a metre); how far their edges are worn round |
| `irregular` | 0: six-sided cells in rows; 1: no two alike |
| `lean`, `patchy`, `seed` | How far its rows are askew; how much of the ground is left whole (0) |

The recipe's `bend` (its first length and its first reach) makes the joints wander. Its zone is the ground's: a plain one, or a slope's `below`. A
walker steps over 35 cm and is 44 cm wide: keep `crack` under 12 cm a side where one walks, `depth` and half of `size` times `tilt`
under 30 cm together.

**What a slab is made of** is told by the whole of it: one that stands two voxels over the ground or more is of its `under`, its sides with it; one
cut below the surface's layer (`surfaceDepth`), as a gap's floor is, shows the `soil` if there is any that deep, else the `under`; the others keep the
surface. On earth the slabs that stand out are then bare rock among the grass; for a bare pavement give its zone a rule with the rock as
`surface`, its noise leaving some earth; for furrows, a rule with the earth as `under` too, or their ridges are of rock.

### What it costs, and how to write one

**Rock is not a brickwork.** A first version with even blocks read as a grid. Now a block's draw is cubed (most are flush, few stand out), a
fissure opens and closes along its way, the edges are worn as far as a block stands out or its crack is open, and whole parts of a wall are left
massive. Keep `irregular` at 1, and give two rules of near sizes a different `lean`: their fissures then cross askew.

What holds:

- **Where no rule acts the relief is the map's to the voxel**: a path, its zone in `outside`, is not touched.
- **No block hangs in the air.** What is left are slivers, where a fissure's edge leans faster than the wall behind it: 1,031 voxels of 1.15 billion on
  `test-cliffs`, the largest 113 (0.1 litre).
- **What stands alone moves less** (`Thickness`, read when the guides are made). A needle of 3 m radius moved by 3 m from all its sides was cut from
  its foot: 162 litres of rock in the air round a game's needle, one piece of 74. A place moves as the rules say where the rock that stands
  about it, down to twice their depths together, is six times these depths wide; less under that, and more again little by little
  around (the ground beside a needle read it from afar, and drew a part of it there). Judged by how thin the rock is one way, in place of how much
  stands together, the steps and spurs of every cliff were thin too and lost their fissures. Now: 99.0 % of the moves kept on the
  sea cliffs' walls, 5 litres in the air round its needle in pieces of a third of a litre at most.
- **Integers only** (1/16 of a voxel), the same on the CPU and the GPU; only the relief itself is read in floats. `gen-parity`: 20 cells of
  15.9 million differ on `test-cliffs`, 0.006 % under 10 cm of snow (0.08 % on a game's sea cliffs).
- In cells of a voxel the depth is told every second voxel and averaged between; in coarser ones at their middles, a rule left out where its
  blocks are under four cells.
- **So for the slabs and the borders**: the zones a recipe's are made into (its part of the rock, where its slabs are) are bytes both read alike.
  `test-rocks`: 63 cells of 15.9 million differ, 0.02 % under 10 cm of snow.

**Columns** (`DisplacedColumns`): a family's depths are told by lanes (a place along the wall, all its heights) and shared between
neighbouring columns (`LaneRuns`); columns are classified by groups of 16, 8 then 4 before any cell is looked at. **On the GPU** each node's
depths are told once in a workgroup table (`dspTab`), and the pipeline is specialised by `override DISPLACED` (scenes without rules run the
shader they had). A node's columns are told once (`dspCols`), then the table at the size its lanes take: told for
each reader, they cost the frames of a moving eye 6 ms. This takes 22 KB of workgroup memory, more than a browser's default 16; 32 with several
recipes (a table for each the node reads, two records a column) and slabs.
**Keep a single copy of the rules in the shader** (`dspDepth` called from `dspTell` alone): read from three places, the
driver took minutes to compile it, and the scene never came. What a constant turns off it still goes through: the code of several recipes and of
slabs stands between lines `//#if` and `//#end`, left out of the text (`without_blocks`) for a terrain that has no use for it.

**Cost, one thread** (Ryzen 7 5700X): a column no rule reaches costs what it did. On limestone sea cliffs under six rules, **9 to 13.7 ms a
column against 1.0**: well over the twice that was asked. Six threads make up for it: a player running along the wall at 12 m/s never misses a
column within 2 m. Played through, that game keeps 60 to 62 frames a second against 70 to 74 without displacement, 44 against 58 while it is
teleported about (RTX 2070, 1280 × 720). Each teleport to the foot of a cliff freezes it for 0.35 to 0.5 s, its columns waited for, against 0.1 to 0.2.
On `test-rocks`, whose cliffs stand in shorter runs of steeper columns: limestone 34 ms a column, sandstone 73 (its beds coloured cell by cell: 14 of them
without any displacement), basalt 28, the border of the first two 56: no more than the dearer of the two. A pavement of two rules of slabs 4.4 against
1.8, the basalt's tops 3.1 against 1.2. The scene loads in 3.5 to 4 s, 20 the first time, while the driver compiles its program.

**What is made once.** The zones the displacement reads (its walls, the way they face, what stands alone) are made by the first relief of a scene, on
all threads, and shared by all its jobs (`TerrainSpec::made`): 1.2 s on `test-cliffs`, where the renderer then the world each took 4.4 s. The
compiled height map is shared the same way (`shared_height_grid`: 84 MB for 7 million nodes).

**Asking for a height.** `top_at` searches its column: 120 µs on a cliff. `top_most_at` bounds it in 0.2 µs; use it for what is asked at each step or
of each body.

**Writing a recipe.** The map holds the walls, the rules their rock. What a game built by its own map's heights (a gallery, a cache, what lies on
the ground) is buried or left in the air where the rules act: give those places a zone in `outside`, or ask the engine for their height. From the largest to the smallest: `ridged` (7 m along, 26 m up, 1.5 m deep)
for buttresses, `columns` (2.4 by 11 m), `strata` (6 by 4.8 m), `blocks` of a metre, then of a foot, a `fractal` grain. Act on slopes with a
zone, grown so that it holds the ledges within the cliff and its brink:
`{"id": "rocks", "box": […], "cell": 50, "slope": {"above": 0.55, "soft": 0.5, "span": 60, "grow": 120}, "outside": ["path", "landing"]}`.

**For code**: `TerrainGenerator::height_at` is the map's height, `top_at` the highest matter of a column, `ledges_at` every place to stand in it;
`WorldQueries::ground_at` and the walker meet the real columns.

### Recipes for a few rocks

| Rock | Its rules, sizes then depth, from the largest to the smallest (`scenes/test-rocks.json`) |
| --- | --- |
| White limestone | `bend` 220 × 360 by 46, 34; `ridged` [700, 2600] 150; `columns` [240, 1100] 70, `crack` [10, 120], `wear` 16; `strata` [600, 480] 35, `patchy` 0.7; `blocks` [90, 170] 26, `lean` -0.22; `blocks` [26, 34] 6; `fractal` [64, 90] 9 |
| Red sandstone | `bend` 900 × 300 by 60, 16; `ridged` [1500, 4000] 130; `strata` [1700, 190] 64, `wear` 22, `patchy` 0.1; `strata` [900, 46] 12, `wear` 6; `ridged` [2600, 70] 14; `fractal` [120, 60] 5. Its beds' colours: a `cells` rule of the `under` with the recipe's `dip` |
| Basalt | `turn` as its walls face (one family of joints then shows alone: upright pillars; between the two, their fissures cross askew); `bend` 700 × 1600 by 40, 20; `ridged` [900, 5000] 110; `ridged` [64, 4000] 11, one octave; `columns` [46, 420] 24, `irregular` 0.55, `crack` [3, 22], `patchy` 0.1; on its tops `slabs` [48, 42] 12, `irregular` 0.4, the same `turn` |
| Limestone pavement | `slabs` [130, 230] 10, `crack` [10, 60], `wear` 7, `lean` 0.2; `slabs` [44, 70] 4, `crack` [2, 10], `patchy` 0.85, `lean` -0.3 |
| Broken flagstones | `slabs` [110, 80] 5, `tilt` 0.07, `crack` [4, 14], `wear` 2; no `bend`: their sides are straight |
| Old furrows | `slabs` [70, 2000] 3, `crack` [26, 22], `wear` 12, `irregular` 0.25 |

## The map (`heightmap`)

- `spires: [{at, height, width, peaks, seed}]`: needles of rock stood on the map's nodes (so the GPU, the columns and every client have them):
  steep, `peaks` of them (3) about the highest, their foot `width` across. A map's step of an eighth of that width tells their shape; with the
  rocks' zone on them, the displacement cuts them as it does a wall (a foot in a zone it keeps out of stays a smooth cone).
- `shape`: `smooth` (default, a B-spline: no edge sharper than a step), `linear`, `facets` (two flat triangles a cell).
- `outside: {height, fade}` (`replace` mode): the land beyond the map, reached `fade` voxels out (500); without it the edge goes on for ever.
- `roughness` (`replace` mode): the fine noise kept over the map.

## A map the game gives (`GivenRelief`)

A map too large to be held is given tile by tile, in place of the scene's `heightmap`: `TerrainSpec::give_relief(Arc<dyn GivenRelief>)`, once
the scene is loaded (a game played by the host `tp_game::run`: in `Game::scene_loaded`, called for every session, joined ones too; `tp-server`, which has
no game in it, gives none). The scene's map keeps its `shape`, its `outside` and its `roughness`; without `file` nor `heights` it waits for that relief,
and its plants may name a zone that comes with it. The rest, and a scene without one, are as they were.

- `tile(at, out)`: 64 nodes a side, two more on each side (`heights`, 68 by 68 `f32`); asked past the extent where a tile goes over its edge.
  Asked from several threads, once for each tile. The same answer to the bit on every machine: `+ - * /` and `sqrt` are, `sin` of the system is not.
- Matter begins at the terrain's origin: a height under it is 0. The origin goes under the lowest point.
- `zones`: by name, with the scene's (64 in all), a weight every 4 nodes (17 by 17 a tile). One left out of a tile is nowhere in it, at any
  finer level either; one narrower than a coarse tile's nodes are apart is given, its weights 0 if need be. Where a finer weight stands more
  than `ZONE_SLACK` (32 of 255) from the coarser one, a matter deep in the ground may be the other until it is seen from near.
- **Level `l` has its nodes `step << l` voxels apart, and what is made of cells of `s` voxels reads the level whose nodes are at most `2 s` apart**
  (`MapTiles::level_for`), the processor and the card alike: columns, bodies and questions the finest, a node of the tree, the plants on it, the
  far sea's map (`height_at_scale`) a coarser one. Read by its finest tiles alone, a land seen 14 km away is millions of them.
- `slack`: how far a height of any finer level may stand under a tile's surface, and over it. A node told empty from afar has no finer ones: too
  small, what stands out of it is never drawn; too large, nodes are made for nothing. A needle thinner than the nodes are apart is in the slack.
  It tells what is empty, and nothing else: what fills a node of cut rock, or looks for the ground of a plant on it, goes by the heights of its own
  level (`grid_range_here`), or each plant seen from afar by a cliff searches hundreds of metres of nothing.

**Presence and empty space.** After `TerrainChunkJob::warm_probe`,
`has_top_at_world(x, z)` answers `top_at_world(x, z).is_some()`. It checks the
terrain extent first, then accepts a positive lower bound. A possible hole
still takes the exact probe. `above_given_relief(lo, hi)` takes ordered world
corners in metres. Only a true result proves the box clear of generated relief.
Static rays between 0.64 and 32 m with no candidate objects and no resident
column in their footprint can then skip the fine march. Edited columns and
object hits keep their usual tests. These bounds cover a replacement tile map
without an added pyramid. They include tile slack, the possible displacement
of two wall recipes, total ground cuts and lifts, and rounding margins.
The coarse level is selected for 128-voxel cells. A missing coarse tile can
still take time to generate. The correctness of both shortcuts depends on
the source honouring the `slack` contract above.

**On the card** (`card_tiles.rs`, `terrain_gen.wgsl`: `tilesOf`): each batch tells its nodes their tiles (`HeightGrid::node_tiles`: what a node reads,
its border, its bounds and what its rock may be moved from), which are in 1,024 places (30 MB, more when one batch reads more), the place of the
one read longest ago given to the next. What is sent is the processor's own tile. A tile not made yet is asked of the background threads, its
nodes put off as those whose plants are not placed; the warm-up makes them on every thread (`prepare_all`). **A frame never waits for a tile:** what
reads the ground place after place about the eye (the maps of its matters, of its grass) asks `ground_ready` first, which has the tiles made 16 m
ahead of the eye, and does it at another frame. `TILED` is written in the program's text: a scene
without such a relief has none of it. A node asked of a tile it was not told reads a height of 10 km: no test misses it.

**Its rock cut in volume** (`guides.rs`): a recipe of `displacement` may have a zone the relief gives. What its rules read of the ground (which way
its walls face, how much of its slabs a place has) is then made by tiles too, as they are asked, and goes to the card after the tile's own
zones. Told by the level whose nodes are 64 voxels apart at most, or by the tile's own where that is coarser: the levels seen from near have the
same guides, and none of the finest heights is made for them. How much rock stands about a place is kept by tiles of its own, so a place has one
answer whichever tile asks. The map alone is read there, not its rivers nor its curves. One recipe at most moves walls where one stands on a given
zone (where two rocks meet is worked out over the whole of their zones); slabs may have others. As everywhere, the zone should fade out over as far
as the rock is deep: cut off within a cell, a wall ends there. By tiles or held whole, the rock looks the same, and a
column of it costs the same. A land read by tiles whose rock is cut has a program of its own: 5 to 7 s to compile at the first launch, then kept.

**What it does not do:** zones by slope or shore are read by the finest tiles over their whole box: a box as large as what is near. A plant is drawn from its column and its number, the same
at every level, but stands or not by the ground it is read on: at the edge of its zone or of its slopes, one seen from near may be missing from afar.

**What nobody reads any more is let go** (`tile_table.rs`): 2,048 tiles are kept at least (30 KB each, half a KB more for each zone in it), those asked
longest ago let go as others are made; where what is read at once is more, the room grows, and is given back later. A tile asked again is made
again, the same: `GivenRelief::tile` must answer the same question the same way. 8 km of flight made 17,100 tiles and kept 2,300.

Held whole or given, the same map makes the same matter (`tests/given_relief.rs` of `tp-scene`, `tp-render` and `tp-world`). A reading takes no lock
(`MapTiles`: each thread holds the sixteen it read last). A column costs what it did by either way, a node of the card 2.5 % more by tiles. `tp-bench`'s scene `given-land` (`tools/tp-bench/src/given.rs`)
is a land of 24 km made up as it is read; `given-land-whole`, 240 m of it held whole; `given-land-rocks`, with displaced rock and stones; `given-land-cliffs`, with rock and slabs on
zones it gives, about a needle of 140 m (`given-land-cliffs-whole`: held whole);
`TP_TILE_MS=12` makes its tiles as slow as a game's may be, and what it tells counts those the frames waited for.

## Far from the origin

Many kilometres from its terrain's origin, the ground drawn is to be the one walked on, as by it. The processor computes the relief in
`f64`; the card has `f32`, where a place 10 km away has no room left for its part of a voxel, and the noises' places (`x * scale`) lost 0.002
of their cell there: what was seen and what is walked on were apart by a cell in up to 0.1 % of the cells, a hundred times what it is by the
origin. So the card's relief (`terrain_gen.wgsl`) is asked at a place given whole and in part (`reliefIn(w, p)`: whole voxels in `i32`, the
part in `f32`), and each scale it multiplies a place by comes from the processor in three parts (`scales`: 11 significant bits, 11 more, the
rest): `farTimes` makes of them products that are exact, and sums their fractions in integers. The dunes' phase takes a table of the 64ths
of a turn besides (`turn`, `sinTurn`): on slopes 42 m high, an error of 1e-7 of a wavelength moves the ground by a millimetre.

`tp-bench gen-parity --far=<m>,…` checks it (`--why` tells the matters that differ): the scenes' sampled places and their zones moved that
far along x. 16 km away, at 6 places of `test-cliffs`, `test-matters` and `test-rocks`, 7 to 17 cells of 15.9 million differ in shape, as by
the origin (4,500 to 26,000 in all before); 6 to 246 more in matter, columns whose slope stands on a rule's threshold (a shore's shingle), as
on such a shore by the origin. It holds to 2^24 voxels (168 km).

The same for what else reads a place: the rivers (their first point in whole voxels and its part, the second from it, and a column told from
the first), the dip of a rule's beds (its whole periods counted apart, `dips`), the caves and their entrances, the snow's share. 16 km away,
`--dense` at 144 places: `test-river` 19 to 27 cells apart (307 to 622 before; 22 by the origin), `caves` 6 to 20 (109 to 178; 8), the beds of
`test-rocks` 5 to 48 (75 to 138). A cave's node costs 12 % more, a river's and a rock's nothing. A waterfall's streaks are drawn from an anchor
each 32 m (`fallStreaks`). **What turns with the matter (a direction read from a normal) times a place of the world must start near the pixel:**
a thousandth of a turn is 16 m at 16 km.

## Zones and rules

- A zone takes `slope: {above, below?, soft, span, grow}` (`grow`: voxels past the steep ground, 32 cells at most) with **any shape** (it wanted a box), `outside: [ids]` (plain zones taken out of it) and
  `shore: {level, within, soft}`: the band within `within` voxels of the line where the relief crosses `level`.
- 64 zones and 64 surface rules a scene (a displacement's own zones are counted apart).
- A rule's `noise.warp` (0 to 1) bends its patches off their lattice; `noise.size` and `wave.size` go to 16 384.

## Scatter

- `generator: {"type": "model", "params": {"model": "<id>"}}`: a scene's model, at its own cells. A rule whose object cannot be made (an unknown
  model, a material) **stops the load**, its name and its reason told.
- `ledge: {width, search, headroom}` (metres): the foot on a ledge that wide within `search` of the place drawn, `headroom` of open air over it
  (1 m); the object's x axis turned to the drop. Each place drawn costs a millisecond or several on a cliff, looked for once by all who place
  the scene's plants (`TerrainMade::ledges`).
- `slope` is in **degrees**, as it always was: `[0, 2.2]` grows on flat ground only.
- Sizes and tints drawn for each plant, plants that lean with the ground or that one walks through, two zones for a rule: `plants.md`.
- `radialArray` and `pathArray` count as `repeat` does among an object's 4 096 nodes.

## Bodies over ground that is not loaded

The relief a column would be made from is known without it (`TerrainChunkJob::relief_probe`), at some 5 us a cell where it is displaced: what reads
many cells never reads it there. `tp_world::ground_wait` looks at each moving body before the physics' step:

- **It could touch ground that is not loaded: it is held** (`PhysicsEngine::hold_still`), its velocities kept, until its columns are there, 3 s at most
  (`WAIT_MOST`): past that it goes on over the relief, read as all did. What
  sets or pushes a body's velocity goes through the engine (`apply_impulse…`) or lets go of it first (`let_go`); what judges a body at rest by its
  velocity asks `held_motion`. What joints hold together waits together.
- **It is over all of it** (`VoxelWorld::column_top`, the edits kept and the snow counted): that ground is air for it (`ContactBodyTask::over_missing`).
- Its columns are made before the others, those it flies to asked for a second ahead (`columns_ahead`), and none under a body is let go for the
  number of columns loaded.
- Never held: a limp actor's parts, what a hand holds, soft bodies, vehicles. They read the relief, as all did.

`WorldStats::waiting` counts those held, `VoxelContactStats::reliefs` the relief read in a step.

## Walking on it

A character takes `maxSlope` (degrees; `actor-spawn/v1`, `actor/v1`, `CharacterController::max_slope`, 50 by default in the SDK): over it, it does
not climb and slides down. Measured under the feet at 24 cm, on the matter itself; the same step on a server and in a client's foresight.

## Walking on it

A walker with a steepest slope (`WalkerState::max_slope`, a character's `maxSlope`, 50 degrees for a player's) stands on what holds it
(`tp_physics::walker`, `tests/walker_slope.rs`; the bench is `tp-world/tests/falls.rs`):

- **A wall's face does not.** With nothing under its middle nor on two sides of it, a place that goes on rising steeply beyond it is the wall
  it falls along: it falls on, held off it. Before, it stayed at mid height.
- **Nor the lip of a ledge under the edge of its feet alone**, deeper than a step under the rest: it slips off, unless it goes toward it.
- A ray that starts within the rock tells nothing of the way, nor of the ground; a step up that puts its head in the rock is not taken.
- **Caught in a nook no wider than itself** (three quarters of a second asked to move, held within 35 cm on every side), it draws itself in to a third of
  its width until it is out.

Of 300 runs over a game's sea cliffs, each let go after 3 s: 27 ended over nothing and 2 could not leave; 3 and none now, the three across a cleft.
A character without `maxSlope` walks as the oracle's. One let go in the air comes down, its feet told all the way (`ModelActor::falling`); the
SDK's controller gives a character its body at once, so that one put in the air falls too.

## Columns that leave and come back (`TerrainStream`, `column_pool.rs`)

A column that leaves keeps its edited bricks aside (`stored`) and itself as generated (`copies`). When it is wanted again:

- **A column thread makes it whole:** from its copy or its relief, as deep as it was dug (`gained_layers`, by the thread's own job), its edits in it
  (`TerrainColumn::put_edits`). What it is given is its own or never changes (`Arc<StoredColumn>`).
- **The step puts it in the world** (`integrate`) and adds what came since it was asked for: the craters made meanwhile, and its edits when those kept
  are no longer the ones it was made with (`StoredColumn::revision`, one more at each write). `put_in_step` counts the bricks the steps put back themselves.
- **Of the edited ones, a step takes `EDITED_A_STEP` (8), the nearest first.** Those pinned (under a body, a character, a vehicle, or asked for by
  `want_columns`) pass before and are not counted. One made and not taken yet is not here for anybody (`is_pending`, `terrain_cell` tells `None`); its edits are
  still in `stored`, where a save reads them. A command that needs it takes it at once.

**A column that grows** (`fit`, `fit_up`, then `grow`) gains whole blocks of 64 voxels in the step that needs them. The matter known under it (`TerrainColumn::under`, no
crater there) fills its layers without a generator. Four columns or fewer that need one take the step's own job, one after the other; more of them take `GROW_JOBS` (4) jobs
side by side, made once and kept, a column always by the same one. `grown_by_job` and `grow_jobs_made` count them. Over its top a column gains air alone
(`TerrainColumn::clear_over`): `column_extent` put that top over its relief, its displaced rock and the snow that lay. Under deeper snow its layers are generated.

## Fresh water a game gives (`LoadedScene::give_fresh_water`)

Beside a relief given by tiles, its rivers and its lakes, whole, in `Game::scene_loaded`: the same on every machine. They stand where they are told (`tp_world::StandingRivers`), never stepped, as a scene's rivers without water of their own do.

- `River`: x, z, the water's level and half its width (m) at each point, upstream first; straight from one to the next, level and width too. `Lake`: the line round it and its level; a pool is a small one. 65,536 points of rivers, 4096 round a lake.
- **It ends at the width and the line told**, or before, where the ground stands over it. Told wider than it is, it hangs over a bank lower than its level: a metre more than the water is enough for the ground to cut it.
- Where several meet, the lowest level is the one felt (`standing_level`): a river's line may go on into a lake.
- It is seen as far as the land, swum in, floated on and looked through from under as any water; found by squares of 64 m, so that its length costs nothing at a step. A lake is drawn in strips 1 m wide and more (512 at most).
- Dug beside, it fills the pit, as a scene's standing river does; it never empties. No waterfall: two points a step apart are a steep sheet.

## Surface normals after a cut

The relief generator can recover the slope of a smooth plane between cell steps. A normal computed from occupied
cells alone sees a staircase. In grazing light this once left stripes across the full rectangle of each edited brick.

For a detailed level-zero node with an available generated or resident row, `normal_groups` compares occupancy
before and after each edit. It marks groups of 4 × 4 × 4 cells in a 64-bit mask, including a one-cell margin
for the normal gradient. A normal job carries this mask in the two free words beside the row and level. The mask
also covers touching groups of neighbouring edits that meet at a face, an edge or a corner. An edit that only
changes the material keeps the shape.

The normal pass copies each known normal outside those groups from the atlas. It computes the others from
the edited cells, including newly exposed walls. The fitted planes, cover and contact occlusion still refresh.
Multiple edits keep the union of their masks while a row is resident. A released row loses its mask.
Coarser levels, missing normals and bricks that used to be uniform still use the full cell-based reconstruction.
This is a rendering change. No new scene options, save fields or shader bindings.
