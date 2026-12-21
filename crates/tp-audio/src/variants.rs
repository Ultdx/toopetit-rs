//! Deterministic game-side variation for repeated events.
use crate::{Audio, Clip, Error, Play, Result, VoiceId};

/// A collection of variations of one event. Consecutive accepted plays pick different
/// entries when possible. All selection and randomization happen on the control side.
pub struct ClipSet {
    clips: Vec<Clip>,
    last: Option<usize>,
    seed: u64,
}

impl ClipSet {
    pub fn new(clips: Vec<Clip>, seed: u64) -> Result<Self> {
        if clips.is_empty() {
            return Err(Error::Invalid);
        }
        Ok(Self {
            clips,
            last: None,
            seed,
        })
    }

    /// Uniform relative variation (0.05 gives ±5%). Final gains and pitches are
    /// validated just like Audio::play. A rejected request leaves the sequence intact.
    pub fn play(
        &mut self,
        audio: &mut Audio,
        mut play: Play,
        gain_spread: f32,
        pitch_spread: f32,
    ) -> Result<VoiceId> {
        if !(0.0..=1.0).contains(&gain_spread) || !(0.0..=1.0).contains(&pitch_spread) {
            return Err(Error::Invalid);
        }
        let mut seed = self.seed;
        let mut draw = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let skip = self.last.filter(|_| self.clips.len() > 1);
        let count = self.clips.len() - usize::from(skip.is_some());
        let index = ((u64::from(draw()) * count as u64) >> 32) as usize;
        let index = index + usize::from(skip.is_some_and(|last| last <= index));
        let mut vary = |amount: f32| 1.0 + (draw() as f32 * (2.0 / u32::MAX as f32) - 1.0) * amount;
        play.gain *= vary(gain_spread);
        play.pitch *= vary(pitch_spread);
        let id = audio.play(&self.clips[index], play)?;
        self.seed = seed;
        self.last = Some(index);
        Ok(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, offline};
    #[test]
    fn seeded_variation_does_not_repeat_or_advance_on_overload() {
        let run = |overload: bool| {
            let (mut audio, mut mixer) = offline(Config {
                command_capacity: 1,
                ..Default::default()
            })
            .unwrap();
            let clips = [0.1, 0.2, 0.4]
                .map(|s| Clip::stereo(48000, vec![[s, s]]).unwrap())
                .to_vec();
            let mut sounds = ClipSet::new(clips, 7).unwrap();
            let mut samples = Vec::new();
            for _ in 0..50 {
                sounds
                    .play(&mut audio, Play::default(), 0.05, 0.05)
                    .unwrap();
                if overload {
                    assert!(matches!(
                        sounds.play(&mut audio, Play::default(), 0.05, 0.05),
                        Err(Error::QueueFull)
                    ));
                }
                let mut out = [0.0; 4];
                mixer.render(&mut out);
                samples.push(out[0]);
            }
            samples
        };
        let samples = run(false);
        assert!(samples.windows(2).all(|s| (s[1] - s[0]).abs() > 0.05));
        assert_eq!(samples, run(true));
    }
}
