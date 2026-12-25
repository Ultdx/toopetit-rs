# Characters: joints, a skin that bends, clothes that move

A character is a model cut in **rigid parts**, one a bone (`tp_scene::models`). Written in Session 51, because seen close the cut showed: a wedge
opened at each bent joint, and a knee went through a skirt that was a rigid part too. Three options, each useful alone, for any model of any game.
Without them a model is read, simulated and drawn as before. Lengths are in **cells** (1 cm) unless said otherwise. The example is
`scenes/test-cloth.json`; the checks are `crates/tp-scene/tests/model_{joints,skin,cloth}.rs`, `crates/tp-render/tests/cloth_gpu.rs`,
`crates/tp-world/tests/clothed_actor.rs`, `crates/tp-game/tests/skins_drawn.rs`; pictures and costs come from `tp-bench actors`.

```json
{ "id": "guard", "baked": "models/guard.vox.json.gz", "joints": "overlap", "skin": true,
  "cloth": [ { "part": "skirt", "pin": "pelvis", "collide": ["thigh_l", "thigh_r", "pelvis"] },
             { "part": "cape", "pin": "spine_03", "grid": [14, 18] } ] }
```

(Its colours, and how many characters of how many colours a scene may have: `palette.md`, the key `palette` of a scene's model.)

The same keys are read in a scene's model, in a baked file (`voxel-model/1`: a scene's own come first) and from `tp-bake`
(`--joints=overlap --skin [--round=0..1] --cloth=JSON`).

**What the world knows stays the rigid parts.** Physics, ragdolls, cuts, blasts, queries and the network have nothing of a skin or of a cloth. Each
machine draws its own, and nothing is read back from the GPU.

## Model identifiers

A scene model's `id` and `tp-bake --id` both match `[a-z0-9][a-z0-9_-]*` in ASCII.
A letter or digit must come first. Use the exact same spelling in `model` references.
For example, `field_unit` and `field-unit` are distinct. Each name may be declared
only once within a scene, including models whose optional files are missing.

The scene supplies the model identifier when it reads a baked file. Its colour names
remain as baked. For instance, baking with `--id=field_unit` can produce
`field_unit-c0` and `field_unit-interior`. Scene paint identifiers accept
`[a-z0-9][a-z0-9+_-]*` so these names also work in a shared palette. In a private
palette use `model:colour` to qualify a reference. A colon is never part of a model
identifier. Scene identifiers and asset paths retain their separate rules.

## Walking capsules and dynamic bodies

A game's simulation can choose how a live dynamic body responds to all walkers. Set the response on the authoritative world before its next step.
For a jointed assembly, set it on each body that needs it. The call returns false for a missing or non-dynamic handle.

```rust
use tp_physics::WalkerResponse;

if let Some(body) = world.objects[id].body {
    world.physics.set_walker_response(body, WalkerResponse::Block);
}
```

| Response | Effect |
| --- | --- |
| `Push` (default) | Ordinary kinematic capsule. The walker can push the body. Also restores the default after a change. |
| `Ignore` | All walking capsules pass through the body. Voxel ground contacts, other bodies, dynamic projectiles and rays still work. |
| `Block` | A horizontal capsule sweep stops a walk 3 mm short of the body's solid shapes. Gravity, rotation and impacts on the walker still apply. Nearly still, it is met by its cells (below). |

A `Block` body no part of which moves faster than 0.3 m/s (until one does than 0.5) is met by its cells, as an object that stands: its light matter and its `bends` let one
through, what is lower than a step is climbed, and its shapes, which fill the room between the boughs of a felled tree, neither stop, push nor bear on a walker
(`tp_world::still_bodies`, told each step). The world's own actors do so; `walker_displacement` alone no longer stops at such a body: ask the queries of the actors' step.
On a mirror, whose bodies are kinematic, `Block` is not taken and nothing changes.

The choice survives rebuilding a body's voxel shapes. Removing a body clears it. Apply it again to new handles, including after loading.
Walking capsules use Rapier group 32 as their sole membership. Reserve that bit when supplying custom collision groups.
Both actor controllers call `PhysicsEngine::walker_displacement` from `WalkerQueries::displacement`. Custom query providers can forward the call in the same way.
The trait default returns the requested displacement. The sweep uses the last Rapier broad phase. New shapes become visible after a physics step.
It limits ordinary horizontal motion, including sliding sideways. It provides no moving platforms, vertical support, or special traversal over dynamic bodies.

After stepping, call `world.physics.walker_impact(walker, body)` for a blocking body and a `&tp_physics::Character`
(for example, `actor.body.as_ref()` when present). Read it before the next step or a change of response. The result is the contact with greatest
closing speed in the last step. It requires a positive solver impulse and an approaching body. A speculative contact also has to close within
that step. The point is the solver location in world metres and the unit normal points from the body toward the walker.

- `normal_speed` projects the body's incoming point velocity, including angular velocity crossed with the lever arm, onto the normal (m/s).
- `closing_speed` also subtracts the capsule velocity along that normal (m/s).
- `impulse` is the normal impulse at this contact (N s). The game chooses thresholds and handles repeated contacts over consecutive steps.

The response and contact sample are local to the physics engine. See [networking](networking.md) for what travels to the client.

## Off the ground: `hoist`, `climb`, `swim`, `traverse` (`tp_physics::walker_moves`, `crossing`)

What a character may do where walking ends, each one `null` by default: given with it (`actor-spawn/v1`, a scene's actor), changed at any time (`actor/v1`), or
held by a player's `CharacterController`. Without them it walks as it did, to the bit.

| Key | What it is |
| --- | --- |
| `hoist` | The highest ledge it hauls itself onto, in metres over the ground or the water it last left (0.2 to 6): a jump takes it no higher |
| `climb` | `{ "pace": 0.9, "most": 6 }`: a wall higher than that, or too steep to walk up (`maxSlope`), at `pace` m/s, no more than `most` metres over the ground or the water it last left (without `most`: as high as it goes). `hoist` comes on top: with 4 m and 2.2 m, it gets over a wall of 6.2 m |
| `swim` | `{ "depth": 1.25, "surface": 1.3, "under": 1.1, "sprint": 2 }`: the water over its feet that floats it (m), its paces (m/s; `under` and `sprint`: `surface` by default) |
| `traverse` | What it goes over without stopping, four gestures at most, the first that fits: `[{ "gesture": "step-over" }, { "gesture": "stride" }]`, each with `height` (over its feet: `[0.35, 0.6]`, 0.75 at most), `thick` (`[0, 0.4]` and `[0.4, null]`), `pace` (`null`: not bounded), in metres and m/s |
| `rise` | Up or down, -1 to 1, until it is told otherwise: in water, and on a wall in place of what it is asked along the ground |

- **No key climbs.** Asked to go against a wall, and held by it for 8 steps, it looks for a place to stand on top: flat enough, wide enough for its feet,
  with room for its height and for the way there. Within `hoist`, it hauls itself onto it, whatever it is asked meanwhile. Else it takes hold of the wall, goes up while it is asked to
  go on, along it when asked sideways, and holds on where it is when asked nothing. Asked away, or its `climb` taken, it lets go. A wall it goes
  along is not climbed, nor one it meets falling at more than 5 m/s.
- **Every height between its step and its `hoist` is gone over**: what its body is stopped at (2 cm over its step) is what it hauls itself onto. So is the top of a bump
  whose sides are too steep for its feet, be it some centimetres over them. Held is told by the way it goes in 8 steps, not by each. A slope too steep all the way stays so,
  and a stone too narrow to stand on is gone around.
- **A corner before one shoulder alone** is gone by: after 3 steps it slips to the other side, 1.5 m/s for 0.3 m at most, where there is ground; where there is no room it hauls itself onto it.
- **A post** (narrower than the body, as high as the thigh at least, be it 6 cm) is gone by, haul or not: on the side the walker goes to already, else on the nearer, 4 cm a step at most; before two of them too near for
  its body it stops, or goes over them.
- **What it cannot stand on**, held by it for 8 steps and looked at again every 16: a rim too thin for its feet, be it one cell, is gone over, from the ground or from where it climbed to, where there is ground at most 60 cm lower
  behind it and room as wide as it is; a wall that goes aside by 20 degrees or more is gone along at 1.5 m/s, to the side where it is farther, where the ground is at most
  1 m lower. After 24 steps a foothold half as wide will do. One that climbs and finds no way up in 45 steps, hardly off the ground, lets go, and takes hold of none there
  again as long as it is asked to go on. These ask for `hoist`.
- **Only what is fixed bears it** (terrain, static objects): no character, no vehicle, no body.
- **In water** it floats as the surface goes, its head out; `rise` takes it down and up. Under water, left alone, it keeps its depth; one that fell in comes up. It stands
  again where its feet find the bottom in 15 cm less than `depth`, never in the trough of a wave. `rise: -1` sinks it, even at the surface.
- **What it does is read** in `character_state`: `medium` (`Ground`, `Air`, `Climbing`, `Hoisting`, `Swimming`, `Diving`), the way out of its wall, how far it is over its
  ledge (0 to 1), its speed up or down, the water over its head. The same for another player's character. Its clips are `ClipRoles`' `climb`, `hoist`, `swim`
  and `tread` (still in the water), else the nearest its model has.
- Strength, breath and falls are the game's: it takes `climb` away, sets `rise`, or reads `medium` where a fall ends.

- **Over something low without stopping** (`traverse`, `crossing.rs`; a player's: `CharacterController::traverse`, `low_obstacles()`). It looks ahead as far as it goes, 0.4 m at a walk, 1 m at a run: a face met at 45
  degrees at most, level ground before it (a slope is walked), its top and its thickness, a place to stand on it (`stride`) or behind it (`step-over`), room for its body all the way. Then one curve takes it there, 10 steps on its
  feet at least between two. What is not read so is left to `hoist`, as before.
  - **Its root is then its body's, not its walker's**: the hips of one who steps over a wall of 60 cm hardly rise. Nothing may ask the ground under it meanwhile (`Medium::Crossing`).
  - **Its feet** are put by the drawing (`Over`, `FootPlace::at`), from what the walker tells (`Cross`) and how far it has come, with no clip made for it: the foot behind goes first, onto it or past it; the other stands before it, then
    follows. A foot put down stays there; what its leg cannot reach lifts its heel. Its knee bends forward whatever its clip does.
  - Each machine puts the feet of every character itself: `Cross` is told with its states while it lasts (protocol 5, some 25 bytes). The foot put on it or past it is at the same place for all; the one that stands
    before it, where each saw it as it began, up to 10 cm apart.
  - From 1 m before a step or a wall of 40 to 60 cm to 1 m after, it keeps 0.78 to 0.90 of its pace at a walk and 0.77 to 0.87 at a run; with `hoist` alone, 0.7 and 0.4 (`crates/tp-sdk/tests/stride.rs`).

Not done: it goes round no overhang as it climbs. It costs nothing that shows: 0.06 ms a step of the world, on foot, on a wall or in the sea. The
scene to try it: `test-shore` (`crates/tp-sdk/tests/moves.rs`, `crates/tp-net/tests/moves.rs`).

**The obstacle course** (`test-obstacles`, 63 obstacles in rows: steps, thick, thin and low walls, posts, two blocks, ledges, pickets, slopes, rock, gaps, low ceilings, ditches). To walk it, each
measure told over its obstacle and the limits changed as one goes (top right):
`cargo run --release -p exploration-demo -- --scene=test-obstacles`. `crates/tp-sdk/tests/obstacles.rs` walks it by itself, each obstacle from both sides and at three places, on its feet alone,
hauling itself up, and jumping besides: what it expects comes from the measure in the obstacle's id (`wall-thin-220`), and from what stops it the character walks back. An obstacle more: its objects in the scene, the
first named, the others `id.something`; no line in the test where its kind is known.

## Feet on the ground: `footing` (`models/feet.rs`, `ModelActor::find_its_feet`)

`"footing": true` can be set on a character at any time (`actor/v1`). A player's `CharacterController` enables it by default. Each foot follows the ground under it.
The knee bends, the sole tilts along the ground and the hips come down to let the lower foot reach. Both feet follow the ground up to 1.6 m/s.
By 4 m/s only the supporting foot follows it. A foot starts releasing when the animated ankle rises 6 cm above its resting height and fully releases by 12 cm.
Both feet release in the air. Each machine computes these positions locally. The walker and the network retain the physical root.

- `Footing` remembers the animated ankles before the legs bend. This keeps corrections from feeding back into the next step's contact decision.
  Replaying an older pose for a hit test leaves these samples intact.
- At a run the feet follow the ground relative to the eased root. The hips follow the lower foot as it settles or releases.
  Both apply 20% of the remaining correction per step at 60 Hz. The limit on foot height changes remains 3 m/s.
- Its legs are found by name: a bone whose name has `foot`, under a shin under a thigh. A model without them is drawn as before.
- **The height it is drawn at is eased** (`Eased`, `ModelActor::drawn_at`): on broken rock its walker goes up and down by 4 to 11 cm from a step to the next. What is drawn follows in a tenth
  of a second, how fast it rises too, so that a slope leaves no lag (3 cm at most) and a jump none; a step of rock gone up at once is eased though its walker is in the air after it. `CharacterController::feet` tells it: a camera that follows it is as steady. Physics, the network
  and `character_state` have the walker's own.
- A foot over the edge of what it stands on stays where its clip has it. A step's edge passes under it at 3 m/s at most; a slope walked, as it is.
- A model whose feet have no part of their own (`humanoid.glb`: their cells are its shins') has its ankles placed, its soles leaning with its shins.
- `ModelActor::ankles` tells where they are as drawn: footprints, dust, sounds.

Measured (`crates/tp-sdk/tests/feet.rs`): standing on slopes of 0.25 to 0.9, whichever way it looks, each ankle within 1 cm of its height on level ground (up to 22 cm off by its
clip alone); walking on a slope of 0.5, within 3 cm (7 without). 0.026 ms a step for each character near the eye; beyond, nothing is looked for.

## `joints: "overlap"` (`models/joints.rs`)

Both parts of a joint hold the cells in the ball around their pivot. A ball turned about its centre fills the same place, so no wedge opens,
whatever the angle. Its radius is the limb's, but never more than the largest ball around the pivot with no air in it. At a hip or a shoulder, a ball cut
by the body's side would come out of it as a flap. Cells of the outer shell that one part gives the other take the colour inside the model, so that no
red flesh shows. This is what a far character, a ragdoll's part and a mirror show. It costs a few thousand cells a model and nothing a frame.

## `skin` (`models/skin.rs`, `tp_render::skins`)

| Key | What it says |
| --- | --- |
| `round` | 0: the faces of its cells, the look of voxels (default); up to 1: a smooth surface through them |
| `blend` | How far from a joint it bends, of the limb's radius (1), where its shares come from its shape |
| `weights`, `near` | The shares of its cells (`skin::encode`), written by the bake |

**Shares.** Each cell has up to four parts it moves with, and their weights. They come from the mesh's own skin weights where the file has some
(`JOINTS_0`/`WEIGHTS_0`, an FBX's clusters): `voxelize.rs` averages them over each surface cell and the bake writes them. A model made in cells has
none: its shares come from its shape, across each joint, by the distance to the cut measured **through the matter** (an arm along the body shares
nothing with it there).

**The surface.** One mesh a model: a quad for each face of a cell on the air, the corners shared by the faces around them. No crack can open between two
neighbouring cells, since they have the same corners. Two cells that touch and have little in common (under 64 of 255: a thigh on the other, an arm
along the body) each have their own corners, or a web would stretch between the legs.

**A frame.** `skin_pose.wgsl` carries the corners by the parts' poses, blended as dual quaternions (a blend of matrices loses the elbow's volume).
`skin_draw.wgsl` draws the quads into the view's own images (`view_a`: normal, distance; `view_b`: cell, object, matter; the depth), after the rays
and before the lighting. The lighting reads them as any object's cell: matters, looks, styles and anti-aliasing need to know nothing.

The character's rigid parts stay in the objects' tree, in a second half that the view's rays alone do not enter (`P.scattering.w`). What else looks at
a character meets them: the sky's and the lamps' rays, the mirrors. The same second half serves `GameContext::hide_from_eye(names)`: parts an actor's own
first-person camera does not see, and whose shadow stays.

**The sun's shadow** is the skin's own: one tile of 320² for each of the 8 bodies nearest the eye (those already out of the sun's maps), drawn by
the sun's view. Traced against the rigid parts, a bent surface shaded itself in dark patches at every joint.

**Figures of the game's own** (`tp_game::DisplaySkin`, `Game::draw_skins`, at each image): one the game poses itself, that is no actor of the world (a character being made, someone in a
menu, a statue that turns its head), is drawn the same way, its cloth too. Its parts are objects the game put there and moves (`add_mirror_object`, `set_mirror_pose`), named `<id>/<part>`. Drawn by
its parts alone it shows each joint: a neck over two bones is lit as two pieces. Its surface is its model's, or with `own_cells` that of its objects' cells as they are, repainted or cut. One whose
shape or colours change is drawn by the surface it had until the new one is there, and never by its parts meanwhile; changed at each image, it shows those there was time to make, and the last. So keep
its objects and replace their cells: objects taken out leave nothing to carry the old surface. Nothing of it is in a step, a save or the network.

**From afar** (a cell under 0.6 pixel, `SkinOptions::least_px`) the rigid parts are drawn again. A part hurt or cut off gives its actor a surface of its
own, made on a thread. A model new to the scene is drawn by its parts until its surface is made (about 60 ms on a
thread), and the first skin of a game waits so for the lighting that knows them.

### Why a mesh, and not the voxels made again

| | A mesh bent into the view's images (kept) | The bent body voxelised again on the GPU |
| --- | --- | --- |
| Continuity | By construction: shared corners | Holes and double cells as the cells turn: to be closed each frame |
| Cost | The corners' move, then a few thousand quads | Bricks, masks, tree and normals made again for each character, each frame |
| What the rest must know | A visibility buffer, written by one more pass | Bricks that change each frame, in an atlas made for bricks that stay |
| Limit | Rays that are not the view's do not meet it (see below) | Every ray meets it |

The view pass already wrote a visibility buffer that all the lighting reads, so one more pass could write into it. Measured first, it also came out
**cheaper than the rigid parts**: the view's rays no longer go down twenty trees in each character.

## `cloth` (`models/cloth.rs`, `tp_render::cloth`, `cloth.wgsl`)

| Key | What it says |
| --- | --- |
| `part` | The part that is cloth, or the name of a **material** of the model's file: the cells it colours (then `pin` is needed) |
| `pin` | The part that carries its top (its own parent) |
| `grid` | Its nodes around, or across, and down ([24, 10]; 64 a side, 512 in all at most) |
| `stiffness`, `damping` | How little it stretches and folds (0.8); how soon its swing dies (0.1) |
| `shape` | How much it keeps the shape it was made with (0.15 for a skirt, 0.02 for a sheet) |
| `inertia`, `wind` | How much of its wearer's moves it lags behind (0.6); how much the wind takes it (0.3) |
| `collide` | The parts it rests on (the nearest under it, 16 capsules at most) |
| `closed` | Whether it goes all the way round (as its cells say) |

**At load** its cells leave the model's parts (`take_out`): no world ever makes an object of it. What is worked out once: the grid laid on its cells
(a skirt by the angle round its wearer, a cape by its own width), each corner of its surface as a place on that grid, a capsule or several side by side
for each limb under it, and for each node how near each limb it may come, never nearer than it was at rest. A garment worn over another also
rests on that one.

**A frame**, for each cloth, in one workgroup: steps of 1/240 s at most (8 an image). In each step the nodes fall, are taken by the wind and drawn back a
little to their shape. Then three passes (position-based, Jacobi) take back the stretch, hold each node no farther from its column's top than the column is
long, and push it out of the limbs. At each substep, before the velocity baseline, the nodes and their velocities follow a share
(`1 - inertia`) of the wearer's translation and turn between the same two poses as the limb capsules. Applying the whole frame's
motion first could push a node through the limb at the start of a long frame. The change of local origin happens just once.
A frame with no elapsed time carries the cloth once without integrating. A newly laid cloth keeps its separate settling path.

- **Its first row is sewn to the skin**, not to the rigid part: it goes where the skin just above it goes. Otherwise a gap opened over a belt as the back bent.
- **Laid again** (its first image, its wearer moved 2 m at once, not drawn for 0.25 s) it starts at rest and takes 24 steps as the limbs go from rest to
  where they are. Laid on a raised thigh at once, half of it started on the wrong side.
- **A push is soft**: a fifth of the speed a limb gives it is left. With all of it, a chest that swings threw the cape over the head.
- **The surface** is carried by a cubic B-spline sheet over the nodes, each corner by the turn of the sheet where it was at rest.
- **Drawn a little before what it covers**: 1.5 cm for a skirt, 3 cm for what is worn over it, in the depth alone, and its inner side 1.5 cm behind. Limbs bulge where
  they bend, nodes are some centimetres apart; what comes past by less would show through.

A setting turns it off (`SkinOptions::cloth`, `HostSettings::cloth`, "Cloth" in the editor), and another the skins: the clothes are then drawn rigid,
carried by their part, as a far character's are.

### Independent strands

A prepared model can carry an extra visual layer without changing its bones.
Use `tp_scene::models::cloth::attach_garment(&mut model, garment)` and
`detach_garment(&mut model, part_name)`. Both invalidate the decoded whole
volume. Publish a new model handle when changing a live actor. The host checks
that handle as well as part revisions, including the rigid fallback.

Supply `Garment { cloth, pin, cells, strands: true }` for a fringe, tassel or
bundle of locks. Use a unique part name without a slash, matching the name of
the supplied cells. Use the existing model palette, box coordinates and
carrying part index. If specified, the pin name must match that index.
`check_garment` checks the parameters and attachment before insertion. It
expects valid encoded model cells. The caller supplies the cells of this
layer separately from the rigid volume. The function leaves all bones and
their cells in place.

Each column hangs from the first row and bends along its length, without
crosswise or diagonal springs. Air drag is perpendicular to the local
tangent. Set `closed` to false or leave it unspecified. A layer needs at
least eight occupied cells for its simulated surface. The surface still
interpolates between columns. Use separate layers for disconnected locks.
The cloth distance, capsule and node limits apply. Ordinary garments use
`strands: false`, the default when reading older files.

## What it costs

RTX 2070, 1920 × 1080, eight dressed characters drawn by their skins (one of them out of the view in the dunes), `tp-bench actors --cost`,
on and off in turn six times in one run, nothing else at work on the machine, GPU ms an image:

| | On | Off |
| --- | ---: | ---: |
| Dunes, models of a real game (15 cloths): the skins' and cloths' own passes | **0.78 / 0.78 / 0.80** | 0 |
| the whole image | 14.4 / 14.7 / 14.7 | 24.7 / 24.0 / 23.9 |
| the same, their cloth alone on or off (rigid) | 14.3 / 14.7 / 14.7 | 16.3 / 15.5 / 15.5 |
| `test-cloth` (16 cloths): the skins' and cloths' own passes | **0.91 / 0.89 / 0.92** | 0 |
| the whole image | 35.7 / 35.8 / 36.5 | 41.7 / 41.2 / 40.5 |

About 0.1 ms a character, less than the rays no longer traced through its parts. What the lighting does for skins is compiled in a pipeline of its own
(`override SKINS`), used for the images that have some: in the one of every scene, it cost `lab` 0.06 ms of 4.3. A scene without skins costs what it did,
and draws the same pixels (`tp-bench gpu`, in the log). That second pipeline takes 2 s to compile the first time on a machine, at load or on a thread; the driver keeps
it afterwards. A model's preparation takes about 140 ms at load, each on its thread, its surfaces 50 to 75 ms and its cloth 90 ms.

## Limits

- **Mirrors, panes, the sky's and the lamps' rays** meet the rigid parts, and a garment at rest. A sheet (a cape) hides neither the sky nor a lamp,
  since it hangs far from where its rigid self stands: it has the sun's shadow only.
- Past the 8 bodies nearest the eye, a character casts its rigid parts' shadow.
- A matter's pattern is read in the part's frame: on skin that bends or cloth that hangs, it slides a little over the surface.
- A cloth does not meet itself, nor the furniture: its wearer's limbs, the garments under it and the ground at its wearer's feet.
- Squeezed between two limbs (a skirt in the lap of a body rolled up), a cloth has nowhere to go: a few cells of the body show through it for that instant.
  Turned over by a roll, a skirt takes about half a second to fall back.
- A cloth's cells cannot be hurt: a blow on a skirt goes to the leg under it.
- A cloth named by its **part** has that part's cells and no more: where a mesh's weights gave some of a cape to the legs or to the back, it has holes
  there. Named by its **material**, it has them all.
- The bench's `gpu` mode has its own way to draw a world, without skins. `actors` goes through the game's own (`WorldSync`).
