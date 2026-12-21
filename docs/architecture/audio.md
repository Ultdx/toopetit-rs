# Stereo playback and spatial sound

`tp-audio` has no window, world, renderer or driver requirement. One application thread
owns an `Audio` controller. A single consumer owns its `Mixer`. Clients can play local
effects from their existing events without creating any simulation or network state.
The host does not create a second sound device automatically.

## Moving a sound to the mixer

Replace a per-event decoder or output handle with one shared controller, one immutable
`Clip` per asset and one `VoiceId` per active instance. Load bytes through the application's
asset source and decode on a worker or at load time. Keep both halves of the output alive.

```rust
use glam::DVec3;
use tp_audio::{offline, Bus, Clip, Config, Emitter, Listener, Play, Result};

fn preview(wav: &[u8], eye: DVec3, point: DVec3) -> Result<Vec<f32>> {
    let (mut audio, mut mixer) = offline(Config::default())?;
    let clip = Clip::wav(wav)?;
    audio.listener(Listener { position: eye, ..Default::default() })?;
    let voice = audio.play(&clip, Play {
        emitter: Some(Emitter::new(point, 1.5, 40.0)),
        bus: Bus::Ambience, looping: true, fade_in: 0.02,
        gain: 0.4, reverb: 0.15, ..Default::default()
    })?;
    let mut samples = vec![0.0; 2 * 4800];
    mixer.render(&mut samples[..4800]);
    audio.stop(voice, 0.04)?;
    mixer.render(&mut samples[4800..]);
    audio.collect();
    Ok(samples)
}
```

With the optional `native` feature on desktop, call `native(config)` for a fallible CPAL
output or `native_or_silent(config)` for `(audio, output, diagnostic)`. The driver chooses
its rate. Query `audio.sample_rate()`. If no supported output opens, report the optional
diagnostic on the application thread and call `output.advance_silent(frames)` each tick.
Carry fractional frames between ticks. This call does nothing on a working device.
On driver failure during playback, check `output.failed()`, drop the pair, reopen and
restart desired loops with fresh IDs. There is no automatic handoff between devices.
Mono devices receive the average. On wider layouts only the first two channels are used.

## Assets, streams and control

- `Clip::mono` and `Clip::stereo` accept finite floating point PCM at 8–192 kHz.
  Use nominal levels within ±1. The input guard allows headroom up to ±16.
  `Clip::wav` decodes mono or stereo integer PCM (8/16/24/32 bits) and float32
  WAVs accepted by Hound. Resident frames take eight bytes each, including mono.
  `Clip::generate` samples a function of seconds once, outside playback.
- `ClipSet::new(clips, seed)` and `set.play(&mut audio, play, 0.04, 0.03)` vary
  repeated sounds deterministically with ±4% gain and ±3% pitch. Distinct indices
  alternate when possible. A full command queue leaves the choice intact.
- For music or continuous synthesis, create a bounded stream with
  `audio.stream(input_rate, channels, capacity_frames, play)`. Keep its writer on a
  worker. Send PCM with `try_push` or construct `WavStream::new(buffered_reader)`
  and call `pump(&mut writer)` when there is space. Match rate and channels. Each
  pump reads at most the free capacity at entry. Check `finished()` on the decoder
  and `stopped()` on the writer. Hand the next source to the same writer for a
  gapless source-side loop. Drop the writer to drain and end. A starved voice outputs
  silence and waits for input. Its fades continue. Count missed frames with
  `audio.stats().starved_frames`. Prefill before the first block where possible.
- `pause`, `pause_all`, `stop`, `stop_all`, `gain`, `pan`, `pitch` and `emitter`
  operate on live timelines. Gains are linear from 0 to 16. Durations are seconds
  from 0 to 3600. Pitch is a playback-rate multiplier from 0.125 to 4, with linear
  resampling and the corresponding change of duration. Set `Play::delay` for
  propagation time, for instance distance divided by 343. Fades advance in output
  samples. Stopping a paused or delayed voice retires it immediately. Replace
  loops by fading in the new ID and stopping the old one with a fade.
- `bus_gain`, `mute` and `duck` control Effects, Ui, Voice, Ambience and Music.
  A duck rule follows the trigger's pre-duck stereo peak after bus gain. Its
  attack and release are linear. Pass `None` to remove it. Muting keeps time.
  The shared, damped four-delay room can ring after its inputs stop. The master
  gain affects dry and wet signals together. The final linked stereo sample-peak
  limiter has immediate attack and an 80 ms recovery time constant. It does not
  correct inter-sample peaks.

## Spatial and voxel queries

Coordinates are double-precision world metres. Velocities are metres per second.
Provide the camera's forward and up vectors, which must be non-collinear. The right
axis is forward cross up. Mono panning is equal power. Stereo UI clips preserve their
channels at pan zero. A spatial emitter folds stereo to mono, so prefer a mono
source for point sounds. The model uses directional stereo panning, without an
HRTF or a front/back spectral cue. Gain is one up to `near`, then
`near / distance * (far - distance) / (far - near)`, zero at and beyond `far`.
The Doppler ratio uses radial listener and source velocities at 343 m/s, limited
to 0.5–2. Set `doppler` to zero for a teleported source.

Call `listener` and `emitter` as transforms move. Run occlusion on a slower game
tick, with the world's collision data already available. For example, with a
`VoxelWorld` and a slice of actor names to skip, use

```rust
let cast_count = audio.probe_occlusion(4, |_id, from, to| {
    let delta = to - from;
    let reach = delta.length() - 0.05;
    if reach > 0.0 && world.raycast_past(from, delta.normalize_or_zero(), reach, ignore).is_some() {
        1.0
    } else {
        0.0
    }
})?;
```

Use the ID for source-specific exclusions. One call above issues at most four rays.
The cursor advances round-robin across in-range spatial voices, skipping pauses
and muted buses. This is a query-count budget, not a time bound. A world query can
itself be expensive on an unloaded column. Interpreting partial cover or materials
is up to the query. `audio.occlusion(id, amount)` can also submit a cached result
directly. The mixer interpolates the amount over 20 ms between dry sound and a
900 Hz low-pass at gain 0.32. The room send is a low-cost approximation. No
acoustic geometry or world lock crosses into the callback.

## Limits and failure handling

The default configuration tracks 128 timelines, mixes 32 and queues 512 controls.
Each internal block of up to 128 stereo frames ranks unpaused in-range sources by
priority then approximate gain. Virtual clips advance analytically. Virtual streams
still drain their buffers. Paused and delayed voices occupy logical slots. When
these slots fill, a higher priority incoming voice replaces the oldest voice of
the lowest priority. Equal or lower priority returns `Error::Capacity`. A hard
replacement can click, so reserve priority for critical cues and fade sustained
sounds explicitly. The current counts are available via `stats()`.

Handle `Error::QueueFull` by retrying important controls on the next tick.
An unaccepted command changes no controller state. A probe pass stops before the
queue fills further and reports the number of queries completed. An expired ID
cannot stop its replacement. A voice can finish between enqueue and consumption.
Commands for that expired ID are ignored. Drain returned assets by calling
`collect()` periodically, also performed on a new play.

The callback consumes at most one snapshot of the command queue per render call.
Queues are bounded, with separate publication counters for their single producer
and consumer. Each accepted source reserves space for its return until collected.
No decoding, file access, game calls, heap traffic or mutex acquisition is required
by the mixer during rendering. Driver scheduling, driver internals, decoding and
world queries are outside this guarantee.

Run `cargo test -p tp-audio --features native` to exercise the device adapter
without opening a device. Run `cargo run --release -p tp-audio --example mix_cost`
for alternating 2D and moving-listener 3D costs, including timeline selection and
mixing. The benchmark excludes driver, occlusion queries and asset preparation.
