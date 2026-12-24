# Networking (`tp-net`, `tools/tp-server`)

The port of the oracle's phase 8 (`test-voxel-engine/src/engine/networking/multijoueur.md`, its "State" sections first: they fix
its first draft). One authoritative world, replicated to its clients; never lockstep (Rapier's steps and the blasts' carving budgeted in
milliseconds are not the same from one process to another).

## Principles

1. **The server's world is the authority.** A client's world is a **mirror** (`VoxelWorld::mirror`): built from the same scene and
   seed, drawn by the same `WorldSync`, read by the same game code; it never simulates what writes matter (physics, granular
   matter, fire, fractures, islands, weather strikes, rules). Its game's commands go to the server (`MirrorLink::outbox`).
2. **Nothing travels that can be made again.** A client generates its terrain columns, its scattered objects and its scene objects
   itself; it receives the **craters** (generator operations, in order), the **edited bricks** (runs), the objects the server made
   (cells at birth, then edited bricks and poses), the poses of what moves, the actors' state, the weather's events.
3. **Encode once, send to N.** A state's shared pieces are coded once per publish; a client's replica picks what its interest wants.
4. **Reliable and ordered** on every transport (QUIC streams, Steam reliable messages, the in-memory pair): a delta's base is what was
   *written* for that client. Latest-value pieces (poses, avatars) are made again at each publish and are never queued.
5. **The core is pure.** `tp-net`'s protocol, codec, journal, replica and mirror code use no OS or socket: transports are adapters
   behind features (`quic`, `steam`); `cargo check --target wasm32-unknown-unknown -p tp-net --no-default-features` builds.

## Frames

One transport message = one frame: an 8-byte header (`kind u8, flags u8, number u16, tick u32`), then sections
`[tag u8][length varint][content]`; an unknown tag is skipped (tags 128 to 255 are the game's). Integers are LEB128 varints
(zigzag for the signed), little-endian fixed fields, quaternions in "smallest three" (32 bits; 48 for bodies over 4 m), positions
in millimetres from the client's origin. Kinds: server→client `state`, `welcome`, `refused`, `pong`; client→server `hello`,
`client`, `ping`. See `crates/tp-net/src/protocol.rs` (`PROTOCOL_VERSION`).

## What travels

| World | Section | Channel | Client |
| --- | --- | --- | --- |
| Craters (`TerrainStream::crater_field`, legacy `craters`) | `craters` | reliable, in order, before bricks | `add_made_crater` + carve its loaded columns (spread blasts as the server's) |
| Terrain edited bricks (`TerrainColumn::edited_bricks`) | `bricks` | reliable, by column interest | written through `mark_written` (invariant 12), stored for a column not loaded |
| Objects the server made (fragments, placed, chunks, a host's tool) | `objects` | reliable | added without a body (`add_mirror_object`), or the client's own of that name made again in place |
| Local display pose marks (`VoxelWorld::mark_at_frame`) | none | view only | set once by the local frame controller on creation, cleared on removal, never saved or sent |
| Scene objects that move, actors' parts | `names` (bound by name), then their poses | reliable | the client's own, bound to the handle |
| Scene and scattered objects changed (cut, blasted, felled) | `objects` whole once, then `object-bricks` | reliable | the client's own made again in place (its id kept) |
| Regional objects (the galleon, the lighthouse, players' constructions) | `regional` (their edited bricks only), `regional-bricks` | reliable | `load_bricks` on the client's own; a construction another made is made first |
| Object bricks changed | `object-bricks` | reliable | replaced in the mirror's volume (revision bumped: drawn again) |
| Walker response and impact sample ([characters](characters.md)) | local to live rigid bodies | none | The server applies the response again on body creation or reload. Mirrors and late joiners receive the resulting poses. Predicted blocking needs a corresponding local body and policy. |
| Poses of what moves (not an animated actor's parts) | `poses` | latest value, priority + dead reckoning | interpolated (below) |
| Objects gone | `end` | reliable | removed |
| The relief displaced in volume (`displacement`, Session 50) | never | — | made again, cell for cell (`tests/cliffs.rs`) |
| Model actors (root, heading, clip and its time, fade, aim and the bones it turns (their names when they change: as before, its spine, neck and head, or those named), limpness, riding, capsule, what it does off the ground: its medium, its wall, its ledge, what it goes over (`Cross`: its feet put there by each machine, the leg that goes first told by the server); the steepest slope they walk, with their spec and their commands) | `actors` | latest value, when it changed or once a second; spawn and removal reliable | spawned from their spec; their parts posed from their state (`animated_poses`), a limp one's by its poses |
| Weather events, time scale, the hour of the day (`SunHour`) | `env` | reliable, on change | `scene_weather.set_events`, `world.sun_hour` |
| The water's commands (pour, source, flow) | `water` | reliable | applied to the client's own water |
| Blasts the others set off | `blasts` | reliable | `blast_notices` → `GameEvent::Blast` (flash, shake) |
| Rules' events, events sent to a player | `events` | reliable | `VoxelWorld::take_events`; the host's own (`StepContext::send` to `""`) by its `EventPump` |
| Fire records | `fire` | latest value | drawn |
| Dust clouds, steam puffs | `effects` | reliable | drawn at the step that raised them |
| Players (arrival, nickname, departure) | `players` | reliable | the game's list |
| Each player's public state (the game's: its tool in hand, its swings) | `player-states` | reliable, on change | `GameContext::public_of` |
| The client's last frame taken (its step, the server's step) | `ack` | latest value | its own character's foresight corrected |
| The palette past the scene's (a model's, a vehicle's entries, the palettes of models that have their own) | `palette` | reliable, before any object that uses it | `grow_palette`, the renderer takes it again |
| What a piece of a model with a palette of its own is painted with (the model, its part, the cell of its corner: never its colours) | `paint`, after its object | reliable | `VoxelWorld::paint_named`; kept until its model is there |
| A characters' model the client's computer lacks | `model` | reliable, asked (`client_tag::MODELS`) | added (`add_model_data`); Erika: 311 KB once |
| A vehicle made while the world runs | `vehicle` (number, chassis, spec, parts) | reliable, after its objects | `add_mirror_vehicle`: ridden, driven, its seats and wheels known |
| The vehicles' controls, wheels, riders | `vehicles` | latest value, when they change | wheels, parts and riders posed on the chassis (`pose_mirror_vehicles`) |
| Soft objects' lattices | `soft` | latest value, 15 a second, when they change | between two states, drawn deformed (`tp_game::soft`) |
| The water's and lava's tiles summed up, the lakes' levels | `water sums` | reliable, once a second, what changed | compared with the client's own water |
| Tiles of water or lava that strayed there | `water tiles` | reliable, asked (`WATER_ASK`) | `set_water_tiles` |
| The caves' water: a cell of each, its level, its volume | `caves` | reliable, all of them when one changed | one at another level (3 cm) brought to it; one not found there made (`set_cave_waters`) |
| The liquid of particles (a vase's, a barrel's) | `fluid` | latest value, 10 a second, while it moves | between two states |
| The scene's, the scattered objects and actors that are no more | `gone` | reliable | taken away, out of the terrain's tree too (`take_gone_scatter`) |
| Large pieces (bricks, objects whole, regional) | `zip` | reliable | deflated when that saves a tenth; read as the sections inside |

Water is simulated by each client for itself, on the server's terrain and commands (those set before it came are sent at its
arrival, `VoxelWorld::water_log`), and **held to the server's**: each tile's mean depth and wet columns are sent when they change,
a client whose own tile strays from them at two looks in a row (1.2 cm and a tenth of the depth) asks for it. A trench dug from a
river, a pool and a spring (`tests/water.rs`, tiles that differ by 2.5 cm or more, of 69 to 72 wet ones within 30 m): a client
there from the start 0 either way; one that came after 14 to 19 left to itself, 12.7 cm at the worst, 0 to 3 held, 2.1 cm at
the worst, for 3 KB. A mirror never writes the lava's rock (`set_rock`) nor any other cell: the snow that lies and the lava's rock are
the same on the server, for a client there and for one who comes after (0 column differs).

Water under the rock (`pockets.rs`) is compared by its **level**, never its volume: two worlds do not find the same cells in the same order.
Left to itself, a client never finds a cave closed since it filled (nothing feeds it, its search starts from water), nor sometimes one
dug before its eyes; told, both are there within 3 s, and after a load (`tests/water.rs`). Grains and debris in flight travel once each (`particles`: a segment with its number, then its end), never
at every state. The terrain's changed bricks go every `bricks_every` states (4: a brick grains land on again and again sent once).

## Drawing what moves: interpolation, foresight

- **The others** (bodies, actors) are drawn at the server's step *now* less a delay: a state's interval, plus twice the spread of the
  states' arrivals, plus a step (`NetClient::render_tick`: 50 ms on a steady link at 30 states a second, 250 ms at most), between
  the two states around it (positions lerped, rotations slerped, an actor's clips run on), or carried on along the last one's
  velocities past it (the server's own dead reckoning). 30 states a second, 50 ms behind: smooth, and one state late at most.
  The step drawn at never goes back (`onward`): run on by the clock past a state that is late, it waits there for the server's.
  A test tells its clients the time (`NetClient::set_clock`), by its steps: by the machine's, a loaded one failed it.
- **The player's own character** is foreseen: its mirror steps it with the same walker step as the server's (`walk_step` against
  the static matter both have, `ModelActors::step_only`: its climbing and its swimming too; each world has the swell of its own step, a centimetre or two
  between them, put right as it goes), its commands applied at once. Each command carries the client's step it
  was given at; the server applies it at the step the client meant (its step plus the lag it keeps, set again only when the last
  commands' least lag strays 3 steps, plus 2 steps of room: the oracle's `InputSchedule`), so the client's spacing of its inputs is
  the server's too, and acknowledges the last one applied (`ack`: the client's step, the server's); the client compares the
  server's root with what it foresaw at the matching step and puts the difference in over the next steps (a sixth each; at once
  beyond 1.5 m). Its mirror's clock is the server's from its first state on. Measured: in lockstep the same path as the server's to
  the millimetre, 0.07 mm apart after a stop; in real time (bots turning at every step, 40 to 100 ms each way) 6 to 60 corrections
  of 1 to 9 cm in 14 s of walking for most bots, up to 104 of 13 cm for one: put back over 100 ms, never a jump. The others see a
  player two steps (33 ms) later than it moves.
- **The vehicle the player drives** is foreseen (`vehicles::DriveForesight`, the oracle's `vehicle-foresight.ts`: stateless, nothing to
  roll back): from its last pose heard to the step the controls given now take effect at (the lag last acknowledged), its velocity
  turning with it and its speed growing as it did between the last poses, plus, on wheels, the turn its steering makes by a simple
  model; never through static matter; the gap at each new pose eased out over 120 ms. Against the server's vehicle at that very step,
  100 ms each way, a script of throttle, full lock both ways, brake and reverse (`tests/vehicles.rs`; median and p90 of the centre):

  | | Car | Tank |
  | --- | --- | --- |
  | Its velocities carried on (what it was, and the oracle's base) | 18.6, 20.8 cm | 19.1, 25.0 cm |
  | + its velocity turning with it | 7.4, 19.5 cm | 20.1, 26.3 cm |
  | + its speed growing as it did | 3.8, 12.3 cm | **5.0, 12.2 cm** |
  | + its steering's turn | **3.8, 9.5 cm** | 4.8, 12.1 cm (heading worse: not kept) |

  Its wheels, parts and driver are posed on it where it is drawn (the driver never off its seat).
- **The body the player holds** is drawn where the server has it now (`now_tick`: plus half a round trip), carried on along its
  velocities. One player holds an object at a time, one drives a vehicle (`VoxelWorld::vehicle_drivers`: seated at its first seat, or
  for a second after its last control).
- What a client draws at the image's time (bodies, vehicles and what rides them: `MirrorLink::at_frame`) is never drawn between two steps
  again by `WorldSync`; what it steps (walking characters) is.
  A moving object whose pose is written at display time in a frame callback can use
  `world.mark_at_frame(id)` once after creation. Its volume, attached lights and
  cloth anchors will use the supplied pose on local and mirrored worlds. Leave
  fixed-step objects unmarked so they keep their normal interpolation.
- **Limp**: an actor limp, or one of its limbs (cut, gone limp: `ActorState::limbs`), is posed by its parts' poses; up again, its parts
  fade from where they lay. Limpness, standing up and cuts are the server's word (a mirror only sends them).
- **What the others do**: their tool in hand and their swings travel as their public state (`GameContext::set_public`); each machine
  makes their tool in their character's hand itself (the exploration demo's `sync_others`), their nicknames over their heads
  (`HostOptions::name_tags`).

## Players and commands

- A client's commands are `Command`s with object handles instead of `ObjectId`s (`wire.rs`), applied by the server between steps with
  `VoxelWorld::command_player` set to the player's id: its grab (`physics.grabs[player]`), its undo journal (a transaction's author).
- The ids a client names (its character `player`, a structure's id) are made the player's on the server: `name__<handle>` (an actor's
  id takes letters, digits, `_` and `-` only); each client sees its own without the suffix, the others' with it.
- What the server's own player (a listen server's host) or its rules make while the world runs is shown to the clients with the
  host's suffix `__0` (the host's `player` is `player__0` to them); the scene's names, and the scattered objects', stay as they are. A
  client naming an object by its name reaches its own, the host's (`__0`), or one every client makes itself (the scene's, a scattered
  one), never the host's by a bare name.
- A mirror applies `actor/v1`, `actor-spawn/v1`, `actor-remove/v1` and `create-structure/v1` locally too (the game reads its character
  and its construction at once: a construction without an id is given `structure-<tick>-<n>`) and sends them; any other command
  answers `CommandOutcome::Sent` (the SDK reads it: a client's blast flashes and shakes at once). A command on an object made for the
  view alone (`VoxelWorld::visual_objects`: `add_held_object`, a tool in a hand) stays local, on the server too: never sent.
- A mirror's rays meet its moving objects by their cells (`mirror_object_ray`: they have no bodies there): a client grabs, slices
  and shoots the bodies as a player alone does; it drives the scene's vehicles (test: the car 13 m on, the client's 12 cm from it).
- A scattered object a client sees changed keeps its mark (`adopt_scattered`): its renderer takes it out of the terrain's tree, and
  its column made later takes it rather than a copy of its own (test: a tree cut by a client, one object on every client).
- The characters' models: the welcome names those the server's game added (`Welcome::models`), a joining game adds them first
  (`add_models`, `HostOptions::asset_dirs`) and is **sent those its computer lacks** (`models_ready`); the palette's fingerprint
  travels with the environment and a client whose palette differs all the same says so (`NetClient::problem`).
- What a connection may cost: a frame of 1 MB at most (`CLIENT_FRAME_MOST`, nothing set aside for a longer one), its hello within 10 s
  (`hello_s`), 480 commands a second (`commands_per_second`); a frame that cannot be read closes it. What a server holds of a client that it has not
  read yet is 4 MB (`CLIENT_WAITING_MOST`): past it the client's frames wait at its own end, by QUIC's window (Steam holds nothing back: it closes). What
  waits to be told is 1,024 answers and 64 MB of pieces (`queue_most`); a pong goes once what was sent before is on its way. A command makes or changes matter over 8 m at the most
  (`edit_most_m`, `Command::span_m`), a block 64 million cells anywhere; larger it is refused, the player told. What a server's own rules do has no such bound.
- **A command's numbers** are looked at as it is read (`Reader::out_of_range`): each is one an `f32` holds, a place is within `PLACE_MOST_M` of the
  origin on each axis, a turn is brought to a length of 1, a vehicle's controls to their range. Another is refused, the player told. A new command
  reads its places by `Reader::place` or `along`, its turns by `turn`, its JSON by `read_json`.
- **Fires told**: 256 a state to each client (`fires_per_state`), those within its interest, evenly fewer the more there are.
- A player may not take away, walk or seat another's character (`server.rs:may`): its tools may knock it down, push it, cut it.
- A game that adds models to its world (`character_model`) does it the same way on the server and its clients: their palettes grow
  alike. `NetServer::start` takes the world as the scene made it, before a listen server's own game adds anything.

## Arrival, return, departure

- **Where a player starts** is its server's choice (`Welcome::spawn`, `VoxelWorld::spawn_place`): near `ServerOptions::spawn`
  (`scene_start`: the scene's `player.spawn`, else its walk's eye, else where its camera looks), on the ground as it is now, dry, 1.5 m
  from the others at least. A game joining pumps until the world is there as it is (`NetClient::caught_up`, `models_ready`) before
  it makes its character.
- **Who it is**: a random secret its computer keeps (`%APPDATA%/toopetit/player-<nickname>.id`), or what Steam says; the server keeps a
  hash of it, never itself. One who comes back starts where it left, with what its game kept (`GameContext::keep`, `Start::kept`). The same
  identity twice at once: the second is a guest, unless the first has not been heard for 3 s (its connection was lost).
  What a transport says of who is there starts by a word of its own (`transport::VOUCHED`), which no secret may.
- **One who leaves**, or whose connection is lost: what it held dropped, its vehicle braked and its seat freed, its character gone.
- **What is no more**: a client makes the scene's and the scattered objects itself; those gone are told by name (`gone`).

## A world kept (`save.rs`, `store.rs`)

A save is the world's **difference from its scene**, as records by key (`WorldSaver`'s table), in one SQLite file a world
(`<name>.tpw`, WAL, deflated, written by a thread of its own: `open_world`; `MemoryStore` for the tests). The world is made from its scene,
given to `NetServer::start`, then loaded: what the save changes reaches the clients as any change. Only the records that changed are
written again; what was just read counts as written, under its key. What tells a change: a column's edits by a mark (`TerrainColumn::edits_mark`) that stays
theirs while it leaves and comes back; an object at rest by its cells' revision and by where they are, 0.1 mm away from what was written at most (the
physics keeps a place in single precision, about an origin that moves). An object awake is always written. A record this version would write otherwise, an
older one's with a field less, is written again by the next save, once. A save its store could not write (a full disk) is told at the next (`WorldSaver::trouble`), which writes all of the world again; nothing is written in between, so that
the file holds the world of one moment. The last save, as a game closes, is tried twice, then told.

| State of `VoxelWorld` | A mirror | One who comes after | A save |
| --- | --- | --- | --- |
| Terrain as generated, scattered and scene objects intact | makes them | makes them | makes them |
| What stops a body, of a scattered plant (`solid`, `collider`) | made again from its rule | made again from its rule | made again from its rule |
| Craters; edited bricks | `craters`, `bricks` | all of them | `craters`, `col/…` |
| Objects made or changed, fragments, placed, constructions | `objects`, `regional` | whole | `obj/…` (cells, pose, motion, sleep, supports, lights) |
| The models' own palettes (`palette.md`), the paint of their pieces | `palette`, `paint` | both | `palette` when one was added, `paint` in `obj/…` and `part/…` |
| Large objects cut, their pieces worked out beside the steps (`cuts_beside`, a few steps) | their pieces, as they are made | the same | made first (`finish_cuts`, before `WorldSaver::save`) |
| Pieces of the ground cut free, looked for beside the steps (`cuts_beside`, `islands_beside.rs`, a few steps) | as they fall: the cells taken, their bodies and grains | the same | looked for first (`finish_cuts`) |
| Cuts worked out before their blow lands (`prepare_cuts`, `cuts_ahead.rs`) | none: a mirror cuts nothing itself; the blow, prepared or not, is sent as it is made | none | none: it is asked for again, or worked out at the blow |
| Columns a game wants loaded ahead (`want_columns`, seconds) | nothing: a mirror's own columns are about its player | the same | nothing |
| Bodies held until their ground is loaded (`ground_wait.rs`) | nothing: told still, where the server has them | the same | in `obj/…`, awake, with the motion they go on with |
| Objects and actors gone | `end`, `gone` | `gone` | `gone`, `actors-gone` |
| Vehicles (made, wheels, riders) | `vehicle`, `vehicles` | both | `vehicles` (riders with their players) |
| Actors, limp ones, cut parts | `actors`, `poses` | spawned as they are | `actors`, `part/…`; players' characters with their players |
| Their feet on the ground (`footing`) | whether they are asked for, in `actors` (the lowest bit of their clip's number); where they are, found by each machine | the same | whether, in `actors`; found again |
| Soft lattices | `soft` | `soft` | in `obj/…` |
| Machines | `poses` | `poses` | `machines` |
| Water, lava, lakes, caves | its own, held to the server's | `water` log, tiles, `caves` | `water/…`, `water-log`, `basins`, `caves` |
| Liquid of particles | `fluid` | `fluid` | `fluid` |
| Fire | `fire` | `fire` | `fire` (lit again where it burnt) |
| Weather, hour, time scale | `env` | `env` | `env` |
| Grains and chunks in the air, dust, steam | `particles`, `effects` | those still flying | landed first when the world closes |
| Matter that settles: the cells in line, a roof being searched or half down (`Relaxation`, up to two minutes for a room 9 m wide) | nothing: the cells, as they move (`bricks`) | the cells as they are | the cells as they are: what was still to come down stays up, until something is dug or falls beside it |
| Rules | events | events | `StepRules::save`, `load` |
| Players | `players`, `player-states` | both | `players` (place, what their game keeps) |
| Undo journals | the server's | | not kept |

Measured (`tests/save.rs`, `test-vehicles` with a crater, a trench, a wall, a vehicle added, a spring): the first save 363 records,
960 KB before deflating, 5 to 8 ms of the simulation's thread; nothing changed 0.1 to 0.2 ms; a second later 27 records, 1 ms. The world
made again: every column, object and vehicle where it was, for the server and for its clients, and still there two seconds on.

## Transports

- `MemoryTransport`: an in-process pair (tests, a listen server's bots); `delayed` adds latency.
- `quic` (feature, default on native): `quinn` on a `tokio` runtime of its own thread; one bidirectional stream of length-prefixed
  frames per connection; a self-signed certificate made at start (the client checks nothing: a game server, not a bank).
- `steam` (feature): Steam's `ISteamNetworkingMessages` (`steamworks` crate), reliable messages to a `SteamId`, frames over 512 KB
  cut in pieces; what Steam still holds counts as buffered (a slow link's states wait, its latest values made again). Needs the Steam client running and an app id (`steam_appid.txt`, 480 for development).

## Hosts

- `NetServer` is a library pumped over a borrowed `&mut VoxelWorld`: `tools/tp-server` (headless, dedicated) and `tp-game`'s
  `--host` (a listen server: the host plays the authoritative world, Steam P2P's case) call the same code.
- `NetClient` owns the link to a server and fills a mirror world: `tp-game`'s `--join=<address>` / `--steam-join=<steam id>`.

## Running it

```text
cargo run --release -p tp-server -- --scene=demo --bind=0.0.0.0:7777            # a dedicated server (QUIC, UDP 7777)
cargo run --release -p tp-server -- --scene=demo --world=home                   # the same, its world kept in saves/home.tpw
cargo run --release -p exploration-demo -- --join=host:7777 --name=alice         # a player joining it
cargo run --release -p exploration-demo -- --host[=0.0.0.0:7777] --name=bob      # a player hosting the world it plays
cargo run --release -p exploration-demo -- --world=home [--host]                 # a world kept, alone or hosting
cargo run --release -p exploration-demo --features steam -- --steam-host         # hosting on Steam's P2P (prints its steam id)
cargo run --release -p exploration-demo --features steam -- --steam-join=<id>    # joining a Steam host
cargo run --release -p tp-bench -- net --bots=4 --walk --blasts=2 [--quic]       # the bench: bytes per client, the server's costs
```

## Measured (`tp-bench net`, 4 bots walking in circles 6 m apart, 2 grenades, 14 s, `test-river`, in memory)

| | Per client | Of which |
| --- | --- | --- |
| Before the bricks were gathered (`bricks_every` 1) | 507–510 KB/s (the budget: the queue late) | bricks 413–416 KB/s |
| Bricks every 4 states | 307–405 KB/s | bricks 208–311 KB/s |
| Parts posed by the clients, actors' states when they change | | poses 56 → 0.2–0.4 KB/s; actors 5.4 KB/s |
| Large pieces deflated | 143–176 KB/s (239–337 without, A-B-A-B) | bricks deflated 65–93 + plain 52–58 KB/s |
| Over QUIC, 40 ms each way, with the blasts | 131–190 KB/s | |
| 4 bots walking, no blast, 40–100 ms each way | 25–26 KB/s | |
| Since 12/12 (vehicles, soft bodies, water's sums): 4 bots walking, in memory | 24 KB/s | water's sums 0.7 KB/s |
| 4 bots with the blasts, in memory | 148–165 KB/s | |
| 8 bots with the blasts, in memory and over QUIC | 241–333 KB/s | |

The server: a step 2–3.6 ms p50, its publish (journal and 4 replicas) 0.01–0.02 ms p50, 1.1–2 ms p95 (deflating). The others'
delay measured in real time: 50–59 ms. Each bot's columns the same as the server's cell for cell at the end, blasts and all, in
memory and over QUIC (`publish_now`: the bricks gathered sent before the comparison).

## What is sent how far

A client is sent what is within `interest_m` (160 m) of where it looks; what shows from farther is sent farther (`seen_per_m` 200 times
its size, to `seen_m` 900 m): a tree felled, a building, a ship; a column by how much of it is edited, whole, once it has been quiet for
5 s. The columns a player leaves behind (past 208 m) stop being sent change by change, and are told the same way; back near them it is sent
whole those that changed since, and only those. Soft lattices and particle liquids: 40 m; water: 140 m; the caves' water: all of it.
Measured (`tests/mirror.rs`): a player 300 m off, or 1 200 m, while another digs and blows up the ground it left; back at once or once
quiet, 0 of 400 columns differs.

## Not done

- A vehicle a player drives is foreseen, not stepped: at 100 ms each way its throttle shows a round trip later (its steering at once).
- The undo journals are not kept with a world; what flies when a server is killed (not stopped) is lost with the last seconds
  (`--autosave`, 30 s).
- Steam: the transport is built; on this computer Steam's client started with app 480, the relays were asked for and the listener took
  its Steam id (`cargo test -p tp-net --features steam --lib steam -- --ignored`); a session with oneself carries nothing (Steam has
  no loopback). **A real P2P session needs two Steam accounts on two machines: not tried yet.** Friends listed, invited and joined from
  Steam's list (`tp_net::steam`, `GameContext::steam_invite`, `Game::on_invited`, Session 50) are written and compiled, not tried either.
  Lobbies are not made.
- Every frame is reliable and ordered, the latest values too: on a link that loses packets a lost one delays those behind it (QUIC's unreliable
  datagrams would not). Not measured: no test here loses packets.
- Steam's back-pressure (`buffered`, its pending bytes) is compiled, never run against a real peer.
- A cave all water for good (the full body: `flooded`) is not brought down on a client when the server's, not of it there, drains later.
- The hour is the same for all and kept, but nothing makes it turn: the engine has no day and night cycle, a game sets `sun_hour`.
- One world a server process (`tp-server` run several times for several worlds, each on its port).

## Steam's P2P, step by step

1. Build with the feature: `cargo build --release -p exploration-demo --features steam` (and `-p tp-server --features steam`).
2. Put `steam_api64.dll` (Linux `libsteam_api.so`, macOS `libsteam_api.dylib`) next to the executable: the build leaves it in
   `target/release/build/steamworks-sys*/**/out/`. An executable built with the feature does not start without it.
3. Steam's client running and logged in on both machines; the game's app id in `steam_appid.txt` beside the executable, else 480
   (Steam's own example, for development: the players' status shows it while they play).
4. The host: `exploration-demo --steam-host` (it prints `join with steam:<its id>`); the others: `exploration-demo --steam-join=<id>`.
   QUIC stays open on the host at the same time (`--host=0.0.0.0:7777` for the players on its network).
