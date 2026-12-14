# Matters seen close: edges, grain, the rock's cut, leaves against the sun, a wet shore

Five options for a matter that must hold from one metre, five and forty. All are optional. **A scene that asks for none keeps its image**, and its lighting pass
is compiled without their code (`MATTERS`, as `SKINS` for the characters). A value out of its range or a name mistaken **stops the load** with its name
and its range. The example is `scenes/test-matters.json`; the checks are in `crates/tp-voxel/src/close.rs`, `crates/tp-render/src/close_up.rs` and
`crates/tp-scene/tests/matters.rs`.

```json
"palette": [
  {"id": "limestone", "matter": "limestone", "look": {
    "id": "limestone", "color": [0.72, 0.70, 0.65], "roughness": 0.92,
    "wear": {"edges": 0.5, "hollows": 0.6, "reach": 0.15},
    "grain": {"size": 0.012, "relief": 0.5, "shade": 0.3},
    "cut": {"blocks": 0.6, "fissures": 0.6, "color": [0.42, 0.25, 0.12]},
    "layers": [{"noise": "fractal", "scale": 0.5, "color": [0.34, 0.33, 0.2], "amount": 1.6, "mask": {"curve": {"from": -0.1, "to": -0.4}}}]
  }},
  {"id": "needles", "matter": "foliage", "look": {"id": "needles", "color": [0.22, 0.27, 0.04], "roughness": 0.92, "translucency": 0.7}}
],
"water": {"sea": {"level": 0, "point": [-60, 0], "wet": {"height": 1, "strength": 0.7}}}
```

## Of a look

They are for an opaque look without an `emission`: a glass or a lamp that asks for one is refused.

| Field | What it says | Default | From, to |
| --- | --- | --- | --- |
| `translucency` | The share of the sun that comes through its matter: needles and leaves seen against the light turn yellow green | 0 | 0, 1 |
| `wear.edges` | How much paler its edges are | 0 | 0, 1 |
| `wear.hollows` | How much darker its hollows are, a little warm | 0 | 0, 1 |
| `wear.reach` | How far around a point its surface is read to tell an edge from a hollow (m): the size of the edges it finds | 0.15 | 0.03, 2 |
| `layers[].mask.curve` | `{"from", "to"}`: where a layer shows by the same measure, 1 a sharp edge, 0 flat, -1 the bottom of a hollow. For a colour of one's own there: dirt, moss, lichen. Read at `wear.reach`. Not in a look with a `surface` (its layers are baked in a tile, which has no edge) | | -1, 1 |
| `grain.size` | The size of a relief finer than a voxel (m); half and a quarter of it come with it | | 0.002, 0.1 |
| `grain.relief` | How much it stands out in the light | 0.5 | 0, 1 |
| `grain.shade` | How much darker its pits are, how much paler its bumps | 0.3 | 0, 1 |
| `cut.blocks` | How far apart the shades drawn for the blocks of a displaced rock are (1: a third paler or darker) | 0 | 0, 1 |
| `cut.fissures`, `cut.color` | How much the bottom of its fissures takes of that colour | 0, `[0.42, 0.25, 0.12]` | 0, 1 |

**How they are found.**

- *The edges* are read in the image: twelve points of the plane around the pixel, within `reach` metres, and how far under that plane or over it the surface is seen
  there. What passes in front is left out; what is far behind is past an edge. So it works on any matter, terrain, objects and characters alike. It fades as
  `reach` comes under three pixels and is gone under one (from 40 to 120 m away for 0.15 m at 720 lines): a far crest is no drawn line. Nothing is known past the sides of the image, nor behind
  what hides it: an edge behind a branch may lose a little of its paleness.
- *The grain* is a gradient noise in the matter's own place (the object's, for one that moves), rougher here and smoother there, faded octave by octave before it comes under the
  pixel: 12 mm is gone 3 m away at 720 lines, 5 m at 1080. It does not count in the three layers a look may have. In a look with a `surface` only its shade shows: the relief is its tile's.
- *The cut* is worked out again where it is looked at: the rules of `generator.params.displacement` for their blocks and their fissures, by the same hashes as the
  generator's. So a shade stops where its fissure runs, at any distance, and stays there as one moves. It shows on walls, not on flat ground
  (where the rules do not act), and only on the terrain. A rule without a `crack` and no deeper than an eighth of the deepest is left out; six at most. A wall of this
  look where nothing is displaced would show the shades of blocks that are not there: give such rock another look. Of a `displacement` of several recipes it is
  the first that moves walls: the other rocks are other looks, without `cut`.
- *The sun through a matter* is read in its shadow maps: how far behind the first leaf it meets the point is. All of it passes there, a third 30 cm further in, so that a
  thin bunch lights up and the heart of a crown stays dark. The shade behind a crown is as it was. Past the maps, four tenths of it under the open sky.

## Of a scene

| Field | What it says | Default | From, to |
| --- | --- | --- | --- |
| `water.sea.wet.height` | How high the sea wets a wall (m); a third of it over flat ground | 1 | 0.05, 10 |
| `water.sea.wet.strength` | How much darker it makes it | 0.7 | 0, 1 |

- *The wet shore* is where the sea's own map has it (`water.sea.point`: a hollow inland under its level stays dry), from half a metre under its level, so that a
  shallow bed stays pale, up to an uneven line. The terrain alone.

## What it costs

To be taken as an order of size: measured while others compiled on the machine, the card held alone, by a program that draws a game's scene, not in this repository. In the lighting pass, 1280 × 720,
RTX 2070, medians of 60 images, three times over, each option taken out in turn (ms); `tp-bench gpu --scenes=test-matters,test-cliffs,test-patterns` gives the example's and those of two scenes
without them. Two views of a limestone cove whose every rock and every leaf asks
for all of them: a wall 5 m away that fills the image, and pines against the sun.

| | The wall | The pines |
| --- | ---: | ---: |
| The pass without them | 3.58 | 2.23 |
| The pass with all of them | 5.67 | 3.56 |
| `cut` | 1.10 | 0.70 |
| `wear` (or a `mask.curve`) | 0.48 | 0.28 |
| `translucency` | 0.30 | 0.36 |
| `grain` | 0.10 | 0.09 |
| `sea.wet` | under 0.05 | under 0.05 |

Each is paid by the pixels that show such a matter. `cut` is the dear one, some sixty hashes a pixel: for the walls one looks at. A scene that asks for none pays 0.01 to 0.02 ms of 2.3
(`test-cliffs`, five times in turn). A load lasts as long, the pass's programs made anew or not.

## Where the values are

**`Params` did not grow and no table was added.** A look's own go in words an opaque look without an `emission` has no use of: `looks[4 l + 2].xyz` (the tint of a
glass) and `looks[4 l + 1].w` (the strength of a lamp), each a whole number of 24 bits. A layer's `mask.curve` is bit 32 of its flags and the last float of its ten rows,
which was 0. The scene's are in the lighting pass's own uniform (`CS`, the contact shadows'), 16 bytes before, 33 KB now: the sea's map at a bit a cell is 32 of
them. No new binding.

The code is the same text in `ray_phase42.wgsl` and `ray_phase42_toon.wgsl`, from `// ---- The matters seen close` to the vertex stage; a test compares them. The shared code calls it in five places, a line each, under `if (MATTERS)`.
