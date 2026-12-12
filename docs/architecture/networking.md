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
| Scene objects that move, actors' parts | `names` (bound by name), then their poses | reliable | the client's own, bound to the handle |
| Scene and scattered objects changed (cut, blasted, felled) | `objects` whole once, then `object-bricks` | reliable | the client's own made again in place (its id kept) |
| Regional objects (the galleon, the lighthouse, players' constructions) | `regional` (their edited bricks only), `regional-bricks` | reliable | `load_bricks` on the client's own; a construction another made is made first |
| Object bricks changed | `object-bricks` | reliable | replaced in the mirror's volume (revision bumped: drawn again) |
| Poses of what moves (not an animated actor's parts) | `poses` | latest value, priority + dead reckoning | interpolated (below) |
| Objects gone | `end` | reliable | removed |
| Model actors (root, heading, clip and its time, fade, aim, limpness, riding, capsule) | `actors` | latest value, when it changed or once a second; spawn and removal reliable | spawned from their spec; their parts posed from their state (`animated_poses`), a limp one's by its poses |
| Weather events, time scale, the hour of the day (`SunHour`) | `env` | reliable, on change | `scene_weather.set_events`, `world.sun_hour` |
| The water's commands (pour, source, flow) | `water` | reliable | applied to the client's own water |
| Blasts the others set off | `blasts` | reliable | `blast_notices` → `GameEvent::Blast` (flash, shake) |
| Rules' events, events sent to a player | `events` | reliable | `VoxelWorld::take_events` |
| Fire records | `fire` | latest value | drawn |
| Dust clouds, steam puffs | `effects` | reliable | drawn at the step that raised them |
| Players (arrival, nickname, departure) | `players` | reliable | the game's list |
| Each player's public state (the game's: its tool in hand, its swings) | `player-states` | reliable, on change | `GameContext::public_of` |
| The client's last frame taken (its step, the server's step) | `ack` | latest value | its own character's foresight corrected |
| Large pieces (bricks, objects whole, regional) | `zip` | reliable | deflated when that saves a tenth; read as the sections inside |

Water is simulated by each client for itself (visual only: the terrain it flows on is the server's, and its pours and sources
are the server's commands). Grains and debris in flight travel once each (`particles`: a segment with its number, then its end), never
at every state. The terrain's changed bricks go every `bricks_every` states (4: a brick grains land on again and again sent once).

## Drawing what moves: interpolation, foresight

- **The others** (bodies, actors) are drawn at the server's step *now* less a delay: a state's interval, plus twice the spread of the
  states' arrivals, plus a step (`NetClient::render_tick`: 50 ms on a steady link at 30 states a second, 250 ms at most), between
  the two states around it (positions lerped, rotations slerped, an actor's clips run on), or carried on along the last one's
  velocities past it (the server's own dead reckoning). 30 states a second, 50 ms behind: smooth, and one state late at most.
- **The player's own character** is foreseen: its mirror steps it with the same walker step as the server's (`walk_step` against
  the static matter both have, `ModelActors::step_only`), its commands applied at once. Each command carries the client's step it
  was given at; the server applies it at the step the client meant (its step plus the lag it keeps, set again only when the last
  commands' least lag strays 3 steps, plus 2 steps of room: the oracle's `InputSchedule`), so the client's spacing of its inputs is
  the server's too, and acknowledges the last one applied (`ack`: the client's step, the server's); the client compares the
  server's root with what it foresaw at the matching step and puts the difference in over the next steps (a sixth each; at once
  beyond 1.5 m). Its mirror's clock is the server's from its first state on. Measured: in lockstep the same path as the server's to
  the millimetre, 0.07 mm apart after a stop; in real time (bots turning at every step, 40 to 100 ms each way) 6 to 60 corrections
  of 1 to 9 cm in 14 s of walking for most bots, up to 104 of 13 cm for one: put back over 100 ms, never a jump. The others see a
  player two steps (33 ms) later than it moves.
- **The bodies the player drives or holds** (its vehicle and its parts, the body it grabbed) are drawn where the server has them now
  (`now_tick`: plus half a round trip), carried on along their velocities.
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
  (`add_models`, `HostOptions::asset_dirs`); the palette's fingerprint travels with the environment and a client whose palette
  differs says so (`NetClient::problem`, shown by `tp-game`: "the server's characters' model [\"erika\"] is not on this computer").
- A game that adds models to its world (`character_model`) does it the same way on the server and its clients: their palettes grow
  alike. `NetServer::start` takes the world as the scene made it, before a listen server's own game adds anything.

## Transports

- `MemoryTransport`: an in-process pair (tests, a listen server's bots); `delayed` adds latency.
- `quic` (feature, default on native): `quinn` on a `tokio` runtime of its own thread; one bidirectional stream of length-prefixed
  frames per connection; a self-signed certificate made at start (the client checks nothing: a game server, not a bank).
- `steam` (feature): Steam's `ISteamNetworkingMessages` (`steamworks` crate), reliable messages to a `SteamId`, frames over 512 KB
  cut in pieces. Needs the Steam client running and an app id (`steam_appid.txt`, 480 for development).

## Hosts

- `NetServer` is a library pumped over a borrowed `&mut VoxelWorld`: `tools/tp-server` (headless, dedicated) and `tp-game`'s
  `--host` (a listen server: the host plays the authoritative world, Steam P2P's case) call the same code.
- `NetClient` owns the link to a server and fills a mirror world: `tp-game`'s `--join=<address>` / `--steam-join=<steam id>`.

## Running it

```text
cargo run --release -p tp-server -- --scene=demo --bind=0.0.0.0:7777            # a dedicated server (QUIC, UDP 7777)
cargo run --release -p exploration-demo -- --join=host:7777 --name=alice         # a player joining it
cargo run --release -p exploration-demo -- --host[=0.0.0.0:7777] --name=bob      # a player hosting the world it plays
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

The server: a step 2–3.6 ms p50, its publish (journal and 4 replicas) 0.01–0.02 ms p50, 1.1–2 ms p95 (deflating). The others'
delay measured in real time: 50–59 ms. Each bot's columns the same as the server's cell for cell at the end, blasts and all, in
memory and over QUIC (`publish_now`: the bricks gathered sent before the comparison).

## Not in v1

- Vehicles' foresight (a driven vehicle is drawn where the server has it now, carried on along its velocities, not stepped by the
  client); soft bodies' lattices (their carriers' poses only); vehicles a client spawns while the world runs (the scene's work); an
  actor's single limb gone limp or severed (the whole actor's limpness travels); Steam's back-pressure (`buffered` is 0 there).
- Persistence of a server's world (`ServerStore`, SQLite): a world lives as long as its server.
- Interest by tall edits seen from afar (`SEEN_PER_METRE`): a client is sent the edited columns within `interest_m` of its points.
- Steam: the transport is built; on this computer Steam's client started with app 480, the relays were asked for and the listener
  took its Steam id (`cargo test -p tp-net --features steam --lib steam -- --ignored`); a session with oneself carries nothing (Steam
  has no loopback). A real P2P session needs two Steam accounts on two machines: not tried yet. Lobbies (finding a host without its
  Steam id) are not made.

## Steam's P2P, step by step

1. Build with the feature: `cargo build --release -p exploration-demo --features steam` (and `-p tp-server --features steam`).
2. Put `steam_api64.dll` (Linux `libsteam_api.so`, macOS `libsteam_api.dylib`) next to the executable: the build leaves it in
   `target/release/build/steamworks-sys*/**/out/`. An executable built with the feature does not start without it.
3. Steam's client running and logged in on both machines; the game's app id in `steam_appid.txt` beside the executable, else 480
   (Steam's own example, for development: the players' status shows it while they play).
4. The host: `exploration-demo --steam-host` (it prints `join with steam:<its id>`); the others: `exploration-demo --steam-join=<id>`.
   QUIC stays open on the host at the same time (`--host=0.0.0.0:7777` for the players on its network).
