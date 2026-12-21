//! Native playback is opt-in. The output owns the stream, and has to live as long as playback.
use crate::{Audio, Config, Error, Mixer, Result, offline};
use cpal::{
    FromSample, SampleFormat, SizedSample,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub struct Output {
    stream: Option<cpal::Stream>,
    silent: Option<Mixer>,
    failed: Arc<AtomicBool>,
}

impl Output {
    /// Check on the game thread. Reopen or switch to silent simulation on a driver error.
    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }
    pub fn is_silent(&self) -> bool {
        self.stream.is_none()
    }
    /// Advance the fallback clock by a known number of output frames per tick.
    /// No effect when a hardware device owns the clock.
    pub fn advance_silent(&mut self, mut frames: usize) {
        if let Some(mixer) = &mut self.silent {
            let mut out = [0.0; 512];
            loop {
                let n = frames.min(out.len() / 2);
                mixer.render(&mut out[..2 * n]);
                frames -= n;
                if frames == 0 {
                    break;
                }
            }
        }
    }
}

fn convert<T: SizedSample + FromSample<f32>>(mixer: &mut Mixer, channels: usize, out: &mut [T]) {
    let mut block = [0.0; 512];
    out.fill(T::EQUILIBRIUM);
    for chunk in out.chunks_mut(channels * 256) {
        let n = chunk.len() / channels;
        mixer.render(&mut block[..n * 2]);
        for (frame, stereo) in chunk
            .chunks_exact_mut(channels)
            .zip(block.as_chunks::<2>().0)
        {
            if channels == 1 {
                frame[0] = T::from_sample((stereo[0] + stereo[1]) * 0.5);
            } else {
                frame[0] = T::from_sample(stereo[0]);
                frame[1] = T::from_sample(stereo[1]);
            }
        }
    }
}

fn attach<T: SizedSample + FromSample<f32>>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    mut mixer: Mixer,
    failed: Arc<AtomicBool>,
) -> Result<cpal::Stream> {
    let channels = config.channels as usize;
    device
        .build_output_stream(
            config,
            move |out: &mut [T], _| convert(&mut mixer, channels, out),
            move |_| failed.store(true, Ordering::Release),
            None,
        )
        .map_err(driver)
}

fn driver(error: impl std::fmt::Display) -> Error {
    Error::Device(error.to_string())
}

/// Open the system's default output at its own rate. No global or system volume changes.
pub fn native(mut config: Config) -> Result<(Audio, Output)> {
    let device = cpal::default_host()
        .default_output_device()
        .ok_or_else(|| driver("no default output"))?;
    let format = device.default_output_config().map_err(driver)?;
    let spec = format.config();
    if spec.channels == 0 || !crate::source::valid_rate(spec.sample_rate) {
        return Err(driver("unsupported channel count or sample rate"));
    }
    config.sample_rate = spec.sample_rate;
    let (audio, mixer) = offline(config)?;
    let failed = Arc::new(AtomicBool::new(false));
    macro_rules! typed {
        ($($format:ident => $ty:ty),+) => {
            match format.sample_format() {
                $(SampleFormat::$format => attach::<$ty>(&device,&spec,mixer,failed.clone())?,)+
                _=>return Err(driver("unsupported sample format")),
            }
        }
    }
    let stream = typed!(F32=>f32,F64=>f64,I8=>i8,I16=>i16,I24=>cpal::I24,I32=>i32,I64=>i64,
        U8=>u8,U16=>u16,U32=>u32,U64=>u64);
    stream.play().map_err(driver)?;
    Ok((
        audio,
        Output {
            stream: Some(stream),
            silent: None,
            failed,
        },
    ))
}

/// Like native, with a manual silent clock and the original diagnostic on startup failure.
pub fn native_or_silent(config: Config) -> Result<(Audio, Output, Option<Error>)> {
    fallback(config, native(config))
}

fn fallback(
    config: Config,
    attempt: Result<(Audio, Output)>,
) -> Result<(Audio, Output, Option<Error>)> {
    match attempt {
        Ok((audio, output)) => Ok((audio, output, None)),
        Err(error @ Error::Device(_)) => {
            let (audio, mixer) = offline(config)?;
            Ok((
                audio,
                Output {
                    stream: None,
                    silent: Some(mixer),
                    failed: Arc::new(AtomicBool::new(false)),
                },
                Some(error),
            ))
        }
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Clip, Play};

    #[test]
    fn unavailable_device_keeps_the_clock_without_a_driver() {
        let (mut audio, mut output, error) =
            fallback(Config::default(), Err(driver("offline"))).unwrap();
        assert!(output.is_silent() && error.is_some());
        let id = audio
            .play(&Clip::mono(48000, vec![0.3; 300]).unwrap(), Play::default())
            .unwrap();
        output.advance_silent(299);
        assert!(audio.active(id));
        output.advance_silent(1);
        assert!(!audio.active(id));
    }

    #[test]
    fn hardware_conversion_does_not_send_to_other_channels() {
        let (mut audio, mut mixer) = offline(Config::default()).unwrap();
        audio
            .play(
                &Clip::stereo(48000, vec![[0.75, -0.25]; 600]).unwrap(),
                Play::default(),
            )
            .unwrap();
        let mut out = [1i16; 6 * 300];
        convert(&mut mixer, 6, &mut out);
        assert!(
            out.as_chunks::<6>()
                .0
                .iter()
                .all(|s| *s == [24576, -8192, 0, 0, 0, 0])
        );
        let mut mono = [0.0; 300];
        convert(&mut mixer, 1, &mut mono);
        assert_eq!(mono, [0.25; 300]);
    }
}
