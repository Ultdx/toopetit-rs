# Terrain: a relief in volume, and what grows on it

What a scene's `terrain` may ask beyond the oracle's format (heights, curves, zones, rules, caves, overhangs): written in Session 50 for
games whose ground is cliffs. Lengths are in **voxels** (1 cm) unless said otherwise; altitudes count from the terrain's origin. The example
is `scenes/test-cliffs.json`; the checks are `crates/tp-scene/tests/{displacement,relief_options,scatter_models}.rs`,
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
| `zone`, `outside` | Where it acts (the zone's weight scales it), and a zone it keeps out of |
| `turn`, `dip` | Direction of the first family (degrees); slope of the beds along each, a quarter at most |
| `bend` | How its fissures wander: the lengths of their bends and how far they go (a quarter of the length at most), along the wall and up it |
| `span` | How far around the way a wall faces is read (250) |
| `rules` | Seven at most. They add up, and move the surface by 13 m at most together |

| Of a rule | What it says |
| --- | --- |
| `shape` | `columns`: pillars between fissures that run up the wall, each broken at its own heights; `strata`: beds along the wall, each broken at its own places; `blocks`: no fissure runs through (a Voronoi lattice); `ridged`, `fractal`: continuous noises, for buttresses and for the grain of the rock |
| `size` | Of its blocks or waves, **along the wall and up it**: 8 to 2 048 (65 536 for a noise) |
| `depth` | How far a block stands out or goes back at most (512), a noise's amplitude |
| `irregular` | How far its fissures are from an even spacing, 0 to 1 (0.8) |
| `tilt`, `lean` | How far its faces lean (0 to 1); how far its fissures are from upright, its beds from level (-1 to 1) |
| `patchy` | How much of the wall is left without it, by large patches (0.5; 0 for a noise) |
| `crack` | How far each side of a fissure opens at the face, and how deep it goes, for the largest: most are tighter |
| `wear` | How far the edges of its blocks are worn round |
| `octaves`, `seed` | Of a noise (1 to 4); of any rule |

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
  calanque's walls, 5 litres in the air round its needle in pieces of a third of a litre at most.
- **Integers only** (1/16 of a voxel), the same on the CPU and the GPU; only the relief itself is read in floats. `gen-parity`: 20 cells of
  15.9 million differ on `test-cliffs`, 0.006 % under 10 cm of snow (0.08 % on the calanque).
- In cells of a voxel the depth is told every second voxel and averaged between; in coarser ones at their middles, a rule left out where its
  blocks are under four cells.

**Columns** (`DisplacedColumns`): a family's depths are told by lanes (a place along the wall, all its heights) and shared between
neighbouring columns (`LaneRuns`); columns are classified by groups of 16, 8 then 4 before any cell is looked at. **On the GPU** each node's
depths are told once in a workgroup table (`dspTab`), and the pipeline is specialised by `override DISPLACED` (scenes without rules run the
shader they had). A node's columns are told once (`dspCols`), then the table at the size its lanes take: told for
each reader, they cost the frames of a moving eye 6 ms. This takes 22 KB of workgroup memory, more than a browser's default 16.
**Keep a single copy of the rules in the shader** (`dspDepth` called from `dspTell` alone): read from three places, the
driver took minutes to compile it, and the scene never came.

**Cost, one thread** (Ryzen 7 5700X): a column no rule reaches costs what it did. On the cliffs of a calanque under six rules, **9 to 13.7 ms a
column against 1.0**: well over the twice that was asked. Six threads make up for it: a player running along the wall at 12 m/s never misses a
column within 2 m. Played through, that game keeps 60 to 62 frames a second against 70 to 74 without displacement, 44 against 58 while it is
teleported about (RTX 2070, 1280 × 720). Each teleport to the foot of a cliff freezes it for 0.35 to 0.5 s, its columns waited for, against 0.1 to 0.2.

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

## The map (`heightmap`)

- `spires: [{at, height, width, peaks, seed}]`: needles of rock stood on the map's nodes (so the GPU, the columns and every client have them):
  steep, `peaks` of them (3) about the highest, their foot `width` across. A map's step of an eighth of that width tells their shape; with the
  rocks' zone on them, the displacement cuts them as it does a wall (a foot in a zone it keeps out of stays a smooth cone).
- `shape`: `smooth` (default, a B-spline: no edge sharper than a step), `linear`, `facets` (two flat triangles a cell).
- `outside: {height, fade}` (`replace` mode): the land beyond the map, reached `fade` voxels out (500); without it the edge goes on for ever.
- `roughness` (`replace` mode): the fine noise kept over the map.

## Zones and rules

- A zone takes `slope: {above, below?, soft, span, grow}` (`grow`: voxels past the steep ground, 32 cells at most) with **any shape** (it wanted a box), `outside: [ids]` (plain zones taken out of it) and
  `shore: {level, within, soft}`: the band within `within` voxels of the line where the relief crosses `level`.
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

Of 300 runs over a game's calanque, each let go after 3 s: 27 ended over nothing and 2 could not leave; 3 and none now, the three across a cleft.
A character without `maxSlope` walks as the oracle's. One let go in the air comes down, its feet told all the way (`ModelActor::falling`); the
SDK's controller gives a character its body at once, so that one put in the air falls too.
