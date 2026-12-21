//! A bounded stereo mixer. See the architecture guide for the game-side contract.
//!
//! ```
//! use tp_audio::{offline, Clip, Config, Play};
//! let (mut audio, mut mixer) = offline(Config::default())?;
//! let clip = Clip::generate(48_000, 9600, |time| {
//!     let angle = std::f64::consts::TAU * 220.0 * time;
//!     (angle.sin() * (-24.0 * time).exp() * 0.1) as f32
//! })?;
//! let id = audio.play(&clip, Play::default())?;
//! let mut out = [0.0; 512];
//! mixer.render(&mut out);
//! assert!(audio.active(id));
//! assert!(out.iter().any(|s| *s != 0.0));
//! # Ok::<(), tp_audio::Error>(())
//! ```
#![forbid(unsafe_code)]
mod control;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
mod device;
mod mixer;
mod queue;
mod source;
mod spatial;
mod variants;
pub use variants::ClipSet;

pub use control::Audio;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub use device::{Output, native, native_or_silent};
pub use mixer::{Mixer, Stats};
pub use source::{Clip, StreamWriter, WavStream};
pub use spatial::{Emitter, Listener};

pub type Frame = [f32; 2];
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid audio format, range or vector")]
    Invalid,
    #[error("command or stream queue full, retry after mixing")]
    QueueFull,
    #[error("no lower priority voice to replace")]
    Capacity,
    #[error("voice expired or belongs to a different mixer")]
    Stale,
    #[error("audio receiver closed")]
    Closed,
    #[error("WAV error: {0}")]
    Wave(#[from] hound::Error),
    #[error("audio device: {0}")]
    Device(String),
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub sample_rate: u32,
    /// Maximum number of live timelines, including virtual and paused voices.
    pub max_voices: usize,
    /// Maximum number of voices contributing samples in one block.
    pub mix_voices: usize,
    pub command_capacity: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            sample_rate: 48000,
            max_voices: 128,
            mix_voices: 32,
            command_capacity: 512,
        }
    }
}

/// Returns a controller for the game thread and a mixer for one output thread.
/// No device access or background thread. Drive the mixer even for silent simulation.
pub fn offline(config: Config) -> Result<(Audio, Mixer)> {
    if !source::valid_rate(config.sample_rate)
        || !(1..=2048).contains(&config.max_voices)
        || !(1..=config.max_voices).contains(&config.mix_voices)
        || !(1..=16384).contains(&config.command_capacity)
    {
        return Err(Error::Invalid);
    }
    control::pair(config)
}

/// Opaque handle. Old handles cannot affect a replacement voice.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct VoiceId {
    owner: usize,
    slot: usize,
    serial: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(usize)]
pub enum Bus {
    #[default]
    Effects,
    Ui,
    Voice,
    Ambience,
    Music,
}
const BUSES: usize = 5;

/// While the trigger is audible, multiply the destination bus by gain.
#[derive(Clone, Copy, Debug)]
pub struct Duck {
    pub trigger: Bus,
    pub gain: f32,
    pub attack: f32,
    pub release: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Play {
    pub bus: Bus,
    pub gain: f32,
    /// Balance in [-1,1]. For spatial voices this offsets the directional pan.
    pub pan: f32,
    pub pitch: f32,
    pub priority: u8,
    pub looping: bool,
    pub emitter: Option<Emitter>,
    /// Fade in from silence over this many seconds.
    pub fade_in: f32,
    /// Room send, before the master gain.
    pub reverb: f32,
    /// Delay in output seconds. Pausing pauses the countdown as well.
    pub delay: f32,
}
impl Default for Play {
    fn default() -> Self {
        Self {
            bus: Bus::Effects,
            gain: 1.0,
            pan: 0.0,
            pitch: 1.0,
            priority: 128,
            looping: false,
            emitter: None,
            fade_in: 0.0,
            reverb: 0.0,
            delay: 0.0,
        }
    }
}
