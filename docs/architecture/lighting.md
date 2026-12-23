# Light: what a scene sets of its sun, its sky, its image and its water

Four blocks of a scene, all optional: `environment.light`, `environment.tone`, `water.look`, `water.riverLook`, and `water.sea.foam`. **What is left out is the engine's**,
the numbers its code had, and a scene without them draws the image it drew. A value out of its range, a name mistaken, a wrong kind of value
**stops the load** with its name and its range. The example is `scenes/test-light.json`; the checks are `crates/tp-scene/tests/scene_light.rs`,
`crates/tp-render/tests/scene_light.rs` and the tests of `crates/tp-render/src/water.rs`.

```json
"environment": {
  "light": {
    "sun": 1.4, "sky": 0.5, "bounce": 0.5, "golden": 30,
    "morning": {"sunLight": [1.0, 0.62, 0.36], "fog": [0.93, 0.74, 0.60]},
    "evening": {"sunLight": [1.0, 0.36, 0.12], "glow": [1.0, 0.30, 0.10]},
    "course": {"turn": 150, "noon": 62, "sunrise": 6, "sunset": 19}
  },
  "tone": {"exposure": 1.05, "contrast": 1.08, "saturation": 1.05, "curve": "neutral"}
},
"water": {
  "sea": {"level": 0, "point": [-60, 0], "foam": 0.7},
  "look": {"absorption": [0.85, 0.07, 0.05], "color": [0.003, 0.17, 0.27]}
}
```

## The light (`environment.light`)

A light's number is the share of it a white face gives back: lit by 1 in all, a white face is as bright as the image goes at an exposure of 1.

| Field | What it says | Default | From, to |
| --- | --- | --- | --- |
| `sun` | The sun's strength, in times the engine's, at any hour. The moon's stays | 1 | 0, 8 |
| `sky` | The strength of the sky's light by day: what the shade gets. The night's stays | 1 | 0, 8 |
| `bounce` | The strength of the sunlight thrown back by the ground: it lights the walls and the undersides near the eye (within 12 m) | 1 | 0, 4 |
| `day.sunLight`, `day.skyLight` | The colours of the two, the sun high | `[0.66, 0.64, 0.60]`, `[0.38, 0.40, 0.44]` | 0, 8 |
| `golden` | The sun's height (degrees) under which its light begins to turn to the morning's or the evening's | 23.6 | 2, 80 |
| `morning`, `evening` | The colours with the sun on the horizon, before noon and after it, below | | |
| `course` | The sun's way through the sky, below | | |

| Of `morning` and `evening` | What it says | Default |
| --- | --- | --- |
| `sunLight`, `skyLight` | The colours of the two lights | `[0.95, 0.45, 0.20]`, `[0.30, 0.26, 0.30]` |
| `glow` | What the sky adds around the sun | `[1, 0.42, 0.16]` |
| `sky`, `fog` | The colours of the sky overhead and of the fog (the horizon's), in place of `environment.sky` and `fog` | those two, warmed |

| Of `course` | What it says | Default | From, to |
| --- | --- | --- | --- |
| `turn` | The whole course turned about the vertical (degrees, from +X toward +Z) | 0 | -360, 360 |
| `noon` | How high the sun stands at noon (degrees) | 70.7 | 5, 90 |
| `sunrise`, `sunset` | The hours it comes up and goes down at; noon halfway between | 6, 18 | 0, 24; 2 to 22 h apart |

**Where it comes up.** At `turn` 0 the sun leans toward +Z: it rises `90 - noon` degrees from +X toward +Z (19° by default), passes over +Z and sets as far from
-X. To have it rise in a direction `a` (0: +X, 90: +Z): `turn = a - 90 + noon`. The moon turns with it.

**Contrast comes from `sky`, not from `sun`.** A face in the shade gets `sky` alone: by default 0.40 against 0.66 + 0.40 in full sun, 28 of lightness (L*) between
them on pale rock. Two other lights fill the shade: the ground's (`bounce`, most on a wall over a sunlit ground) and, from 20 m on, a tenth of the
sky's in hollows. Lower `sky` first, then `bounce`, then raise `sun` so that the sunlit rock is as bright as it was: `sun × 0.64 + sky × 0.40 ≈ 1`.
The bounced light is kept in 8 bits up to 1: a sun over 1.5 on white ground is bounced as 1.5.

Measured on a limestone cove (lightness of the sun less the shade's; photographs of such coves: 34 to 38 on a slab, 45 to 49 on a wall):

| | A slab | A wall |
| --- | ---: | ---: |
| The engine's | 26 | 23 |
| `sun` 1.4, `sky` 0.5, `bounce` 0.5, `contrast` 1.08 | 39 | 34 |
| `sun` 1.5, `sky` 0.35, `bounce` 0.35, `contrast` 1.15 | 45 | 39 |

**What does not change with the strengths**: the sky's own colour (`environment.sky`), the fog's, the lamps, the fires, the moon, the night. The fog's `scatter` and the
water's glitter are made of the sun's light and do.

**As the night comes**: the stars one after the other, the brightest first, from the sun set to 16 degrees under; the same at dawn. The sun gives
nothing any more where the moon takes its light over (1 degree under), and until then it comes from 0.7 degrees over the horizon at the least:
the shadows' maps stop under that. The host glides from each hour told to the next (`tp_game`'s `SeenHour`, steps of 0.15 degrees, as long as
the hour before took to come): tell the hour as rarely as you like. One more than an hour away is shown at once.

**How far the shadows reach.** Four maps of 1024 texels a side, drawn along the light about the eye: 48 m, 600 m, the world sheet (0.6 times the
view distance, 6 km at most: the hills and the crowns), and the widest, as far as one sees (24 km at most) where that is farther: the mountains'
shadows under a low sun or a low moon, texels of 39 m for 20 km. Each tells what casts within its own; the next one is asked from where the rays
of the one before start, and they melt into one another over their last tenth. A scene that sets `sunMapWorld` has no wider one.

**Sky on a sunlit surface.** A point with a local sky value can receive the full sky when it sees the sun. That
extra light now fades in over the last quarter of direct visibility, over 0 to 0.10 of the normal's dot product
with the light, and over 0.02 to 0.18 of the sine of the sun's height. These three smooth transitions replace
hard thresholds that changed a whole face at dawn or a moving strip along curved rock. The direct light,
shadow coverage and the local sky in full shade are unchanged. This affects both rendering styles.

**Light at a moving grid edge.** The 16 cm and 1.28 m grids still move in groups of eight cells. Their centers follow the nearest group.
Sky and torch weights follow the eye continuously. Four cells on each side cover the largest offset to that group, two more keep the
filter inside the resident texture. At the sample point, the fine grid fades vertically from 4.80 to 6.72 m from the eye, the coarse
one from 10.24 to 17.92 m. The outer blend leads to open sky. The fine grid's local occlusion and bounce use a twelve-cell blend.
This trades some reach for a continuous transition. It does not smooth changes of the light stored in a cell or of a shadow map.

Weather goes on top: clouds grey and dim what the scene set. Without an hour (`SunHour` never given, `time_of_day: None`) the renderer draws its fixed
sun, whose strengths and day colours are the scene's too; its direction is not.

## The image (`environment.tone`)

| Field | What it says | Default | From, to |
| --- | --- | --- | --- |
| `exposure` | The image's light times this, after the eye's adaptation | 1 | 0.05, 16 |
| `adapt` | How many times brighter the eye makes a dark image at most; 1: never | the host's (3) | 1, 16 |
| `curve` | `neutral`: colours kept up to 0.76, rolled off over it; `agx`: a film's, flatter: the bright rolled off early and paler (0.8 shown as 0.54), the shades a little lifted, to be given an `exposure` of 1.3 to 1.6; `shoulder`: each channel rolled off by itself over 0.8 | the host's (`neutral`) | |
| `contrast` | The luminance's spread about a middle grey of 0.18, the hue kept: 1.1 takes 0.05 to 0.044 and 0.8 to 0.93 | 1 | 0.5, 2 |
| `saturation` | The strength of the colours, 0: grey | 1 | 0, 2 |

The order in the final pass: bloom, the eye's adaptation, `exposure`, `contrast`, `saturation`, `curve`, sRGB. The curve is also a setting of the player's (F3): the
scene sets it as it loads, the player may change it after. With an image style in pixel art, all of it comes before its palette.

## The water (`water.look`, `water.riverLook`)

| Field | What it says | Default, clear | Default, rivers | From, to |
| --- | --- | --- | --- | --- |
| `absorption` | What a metre of it takes from the red, the green and the blue (1/m): `exp(-a d)` of them is left after `d` metres | `[0.42, 0.12, 0.09]` | `[1.72, 1.22, 1.29]` | 0, 20 |
| `color` | The colour it gives back by itself, what it is where its bed is no longer seen | `[0.015, 0.075, 0.09]` | `[0.03, 0.07, 0.055]` | 0, 4 |

`look` is the clear water's: the sea's and the lakes'; `riverLook` the running water's and the springs'. Each keeps the engine's when the other is
set. Seen from under the surface and through a thin crest, the clear water's colour follows `look` in the same proportion.

The bed's light crosses the water twice, down to it and back to the eye: the bed shows `exp(-a (depth + path))` of its colour, and the water's own colour
takes the place of what is lost, lit by the sun and the sky (0.46 at noon). So:

- **Turquoise over a pale bed**: take the red fast (0.8: 5 % left two metres down), the green and the blue little (0.05 to 0.08). The bed must be pale: a grey one gives a
  grey-green.
- **Deep blue**: a `color` two or three times the default's blue, its green a little over half of it, no red.
- What is left of the red then is the sky, mirrored: 2 % of it seen from above, all of it at a grazing look.
- A marsh: `riverLook` of `{"absorption": [2, 2.2, 4], "color": [0.06, 0.05, 0.02]}`.

**Reflections on water.** The reflected ray searches the image for a surface beyond the water. Each of its four shorter steps checks the
same depth bounds as the first hit (`reflectionHit` in the five water shaders). A nearer object can hide the bank from the eye. If its depth
falls outside the current step, the ray keeps its last valid hit on the bank. Where the image offers no hit, the sky takes its place.
The check in `glow_over_water.rs` uses a single row of foreground pixels against a bank and a column of open sky.

## Temporal lighting on revealed surfaces

When a reprojected depth fails the TAA history test, the next sample may show an
unaveraged set of sky and sun rays through the outline of the old foreground.
Both TAA modes seed that surface's history with current samples on its own signed
depth layer. The radius is one traced pixel with separable weights 1:2:1, and
the centre's depth is retained. The test allows 12 mm plus 0.8% of the depth
for a sloping surface. The sky keeps its original sample. During reconstruction,
the original subpixel weights still determine coverage across depth discontinuities.
This can soften newly revealed textures for a frame. It adds no lighting rays,
changes no shadow map and has no effect on non-temporal modes.

## Subpixel motion in TAA

At a jittered silhouette, the same output pixel can cover a stationary
background on one frame and a slowly animated object on the next. Both
native TAA and reconstruction check coverage at the previous depth, using
the closest moving neighbour's displacement in output pixels. This second
chance ends at a quarter pixel. Lost motion data and fast departures retain
the normal rejection path.

With a steady camera the temporal weight of close surfaces approaches
`still_share` below 0.05 pixel of travel and returns to the moving weight
by 0.25 pixel. Small colour changes from shading may survive a jittered
sample. Larger changes still clip to the current neighbourhood. Foreground
samples against sky get 65% of this adjustment to preserve fine outlines.
Reconstruction still weights each current sample by its subpixel distance.
The extra averaging can slow responses to subtle changes in lighting.

These tests use the first visible surface. Rigid objects share the same
path regardless of owner or attachment. Deforming surfaces inherit the
motion of their rigid anchor, without individual vertex velocities. A
transparent surface has no second motion vector for the view behind it.
Particles without valid motion still use current samples. Overlays drawn
after the temporal pass are outside its scope.

## Water motion and scale

The scene controls water through its existing `environment.weather` fields. `wind` is the speed in m/s,
`windDir` the angle in radians from +X toward +Z, and `gust` the dimensionless modulation. The defaults
are 0, 0.3 and 0.4. Setting `sea` fixes the swell multiplier independently of wind speed. By default the prevailing
direction sets the direction of travel of the physical swell. For example, 0.3 radians carries the
crests approximately along (+0.955, +0.296) in the XZ plane. The individual waves spread about that
heading. Set the base direction once for the whole sea. To send a swell across the wind,
set the optional scene field `environment.weather.swellDir` to the angle `atan2(z, x)` of
the direction **towards** the destination, in radians. A swell coming from the west moves
east (`0`). A swell coming from the east moves west (`π`). This changes the phases on the
sea mesh and in buoyancy together. Wind, fine ripples, fronts and river currents keep their
own directions. When omitted, the swell still uses `windDir`.

`VoxelWorld::play_water` enables `ShallowWater::varied_swell`. The game host uses this mode and copies the
flag to the renderer during the initial sync. With this mode the four longest waves keep their offshore
phase, k·p − ωt, even where the nearest shore changes. A point at least 6 m from land has its open-water
height. Over the final 6 m a small change in path bends the swell. For distance d in metres, the extra
path is 0.30 × (1 − d/6)² m. Its slope vanishes at the outer edge. This uses distance as a proxy for
shallow water. The model has no depth survey or simulated diffraction around an island.

The same phases reach `VoxelWorld::sea_wave_at`, floating bodies, the immersion test and the sea mesh
at its resolved wavelengths. The mean level, offshore amplitudes and fade to still water are unchanged.
Inside the previous 90 m band, instantaneous heights can change. Outside it they are unchanged.
Standalone callers of `tp_physics::sea_wave` and `sea_wave_varied(..., false)` keep the reference spectrum
with concentric coastal waves. Use `sea_wave_varied(..., true)` for the playable swell.

The three scales of small ripples use the weather's integrated drift in world metres. Each noise domain
and its motion rotate together. The same two gust phases used along the wind by grass vary their strength.
The global speed relative to 8 m/s and the effective gust now occupy `View.current.yz`. The buffer size
and bindings are unchanged. The passes share absorption, depth checks and reflection tracing.
Above and below the water, the refracted offset follows the camera basis and is bounded at 24 pixels
per 1080 lines of image height.

- On the sea the twelve waves still displace the same vertices. Their optical normals use a finite crest
  length and two irregular bands. A wave seen at fraction f contributes f² of its slope variance. The
  remaining 1 − f² widens the solar glint. A short optical roller appears within 6 m of a shore that
  faces the swell, where the swell reaches it: land 4 to 34 m up its way shelters what is behind, so a
  closed cove has none. It goes the way of the swell, its crests bent a little, and its foam thins out
  behind it. The crest contributes to the local foam set by `water.sea.foam`.
  This roller adds no displacement to the physical wave or the mesh. Its phase is
  1.68 times the distance against the swell in metres plus the fifth wave clock: told by the distance to
  land, its crests were rings, closing on both banks of a cove from its middle. Breakup changes
  strength only. The roller requires the local shore distance field and a nonzero gradient.
- The sea keeps its close optical filter within 60 m. Between 60 and 160 m
  the fragment pass approaches a full projected pixel where the cross-view
  width goes from 7 to 26 cm. Isotropic slopes use both axes of the projected
  pixel, with an earlier cutoff than the directional swell. At grazing angles
  a broader wind-driven group can take up to 0.65 squared of the unresolved
  variance of the first band. The rest widens the solar glint. Its domain
  and integrated drift scale equally, so movement stays in world space.
  The group fades out when it too falls below the pixel or the view steepens
  past 40 degrees. No new scene setting or renderer binding is needed.
- Lakes use smaller ripples and omit beach lapping. The sea uses this same still-water ripple field
  at zero distance from shore and reaches full exposure at 6 m, leaving the optical roller local.
- A standing river turns through the bisector at each bend. Both sides share the average signed
  grade and speed at their joint. Each segment retains its own speed in the middle. A free end
  keeps its river colour and flow, including on a tributary's round cap. Only an end inside a
  lake strip or a wet cell of the sea mask, within 5 cm of its level, blends current, tilt, silt,
  colour and downward absorption into still water. Set the sea maps before uploading the rivers.
  Upload the rivers again when the location of their mouths changes. The transition extends
  one width, clamped to 1–6 m and at most half a segment. A continuous river must supply consecutive
  segments with shared endpoints and neighbour directions, as in `StandingRivers::segments`.
  `set_rivers` keeps the same 12 floats per segment. The GPU copy adds two floats at upload.
- The water tiles keep their simulated currents when available. There is no change to physical
  levels, wave motion or bed visibility tests. The renderer cannot infer a confluence where two
  independent strips cross, or bridge gaps between separately supplied surfaces.
- With all waves below a pixel, the slope variance goes to the unresolved limit even under a front.
  The secondary noise fields can add two simplex samples per visible sea pixel and one along the shore.
  The exact cost and perceived strength should be checked on the target device.

## The sea's surface

- `water.sea.foam` (0, the default, to 1): **foam at the foot of the rocks that stand in the sea**, a metre or two of it, wider as a crest comes in, gone 120 m
  away. Where the rock is, is read in the image (`sea.wgsl`, `surfAt`): the sea's map knows the shore by cells of 2 m, and a wall displaced in volume
  is not where the map has it. It costs eight reads a pixel within 8 m of the shore, and nothing at 0. It comes along a beach too, over the waves' own lapping. What the image does not show has none: the foot of a wall hidden by its
  brow, the water at the very edge of the image.
- **The height of its waves** was already a scene's: `environment.weather: {"sea": 0.4}`, in times the engine's, for what is drawn, what floats and every client
  alike. A cove wants 0.3 to 0.5: its white bands are the backs of the swell mirroring the pale horizon, and shrink with it.
- **Left as it was**: the water knows the clouds' shadow, not a cliff's. The sun glitters, and foam is white, on water a cliff keeps in the shade, and a stronger
  `sun` shows it more.

## The passes, and what they cost

- **The lighting is a compute pass by tiles of 8 × 8** (`litTiles` of `ray_phase42.wgsl` and its cel-shaded twin; `fn lit` a pixel). Drawn by a triangle over
  the screen, the same program took a third longer (RTX 2070, 15/12/2026).
- **What it would trace or read many times goes before it, in passes of its own** (`shadow_rays.rs`, `TilePass`), which it reads in images bound where the
  others have the light cache and the beams: the near lamps' and the bodies' shadow rays (`shadeRays`, where the light grids hold the rest), what matter has
  close to (`closeTiles`: the turn of the surface, the cut of the rock, the sun through it). Each cost 3 to 10 times more in the lighting's own program,
  the largest: a lamp's shadow ray per pixel took 14 ms of it, 1 to 2 in its pass. Something new that loops or traces per pixel goes there too.
- **The two light grids take turns**, one image in two each once lit; a window that moves is worked out at once.
- **The frame budget counts the nodes made** (their batch timed on the card, `card_ms`): it lets go first of the nodes the eye can hardly tell apart
  (`fine_parents`, 4 to 96 parents a frame), and bounds every batch by the room the passes leave (`most_parents`, 24 at least), before the resolution.

## For code

- `tp_scene::light`: the specs, their checks, and the same with nothing missing (`SceneLight::of`, `SceneTone::of`, `WaterLook::of`), every default a named
  constant.
- `VoxelRenderer::set_scene_look` gives them to the passes, for every scene `load_scene` loads (one that asks for nothing takes the engine's own back):
  `LightingSystem::light`, `PostPipeline::tone`, `WaterPassGpu::look`. Each is public: an editor may change them live. The frame asks its sky of
  `LightingSystem::sky_at`; the free function `sky_at` is the engine's own light.
- **`Params` did not grow.** The light goes through the fields the sun and the sky had; the image's numbers through three free floats of the final pass's own uniform
  (`Post.more`); the water's through the water passes' own (`View`, 144 bytes more, 448 in all). No new binding, no new storage buffer.
- The five water shaders (`sea`, `water`, `basin`, `lava`, `under`) read one `View`: its members must stand at the same place in all five (tested).
- **A mirror needs nothing**: a client loads the same scene. The hour is the world's (`SunHour`) and travels as before.
