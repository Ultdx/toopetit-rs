//! Assets and streaming producers. Decoding always runs on the caller's thread.
use crate::{Error, Frame, Result, queue::Queue};
use hound::{SampleFormat, WavReader};
use std::io::{Cursor, Read};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub(crate) fn valid_rate(rate: u32) -> bool {
    (8_000..=192_000).contains(&rate)
}

fn valid(frame: Frame) -> bool {
    frame.iter().all(|v| v.is_finite() && v.abs() <= 16.0)
}

/// Immutable, cheap to clone. A mono sample has equal power when panned.
/// Stereo clips keep both input channels for 2D playback.
#[derive(Clone)]
pub struct Clip {
    pub(crate) samples: Arc<[Frame]>,
    pub(crate) mono: bool,
    pub(crate) rate: u32,
}

impl Clip {
    pub fn mono(rate: u32, samples: Vec<f32>) -> Result<Self> {
        Self::new(rate, samples.into_iter().map(|s| [s, s]).collect(), true)
    }
    pub fn stereo(rate: u32, samples: Vec<Frame>) -> Result<Self> {
        Self::new(rate, samples, false)
    }
    fn new(rate: u32, samples: Vec<Frame>, mono: bool) -> Result<Self> {
        if !valid_rate(rate) || samples.is_empty() || !samples.iter().all(|s| valid(*s)) {
            return Err(Error::Invalid);
        }
        Ok(Self {
            samples: samples.into(),
            mono,
            rate,
        })
    }
    pub fn sample_rate(&self) -> u32 {
        self.rate
    }
    pub fn frames(&self) -> usize {
        self.samples.len()
    }
    pub fn is_mono(&self) -> bool {
        self.mono
    }
    /// Build a mono clip from a generator of time in seconds, outside the audio thread.
    pub fn generate(rate: u32, frames: usize, mut sample: impl FnMut(f64) -> f32) -> Result<Self> {
        if !valid_rate(rate) {
            return Err(Error::Invalid);
        }
        Self::new(
            rate,
            (0..frames)
                .map(|i| [sample(i as f64 / rate as f64); 2])
                .collect(),
            true,
        )
    }
    pub fn wav(bytes: &[u8]) -> Result<Self> {
        let mut wav = WavStream::new(Cursor::new(bytes))?;
        let mut data = Vec::new();
        while let Some(frame) = wav.next_frame()? {
            data.push(frame);
        }
        Self::new(wav.sample_rate(), data, wav.channels() == 1)
    }
}

/// A bounded WAV decoder. Keep it on the application or a worker thread.
/// A call to pump reads at most the free space in the writer at call time.
pub struct WavStream<R: Read> {
    reader: WavReader<R>,
    remaining: u32,
}

impl<R: Read> WavStream<R> {
    pub fn new(input: R) -> Result<Self> {
        let reader = WavReader::new(input)?;
        let spec = reader.spec();
        if !valid_rate(spec.sample_rate)
            || !matches!(spec.channels, 1 | 2)
            || !matches!(
                (spec.sample_format, spec.bits_per_sample),
                (SampleFormat::Int, 8 | 16 | 24 | 32) | (SampleFormat::Float, 32)
            )
        {
            return Err(Error::Invalid);
        }
        let remaining = reader.duration();
        Ok(Self { reader, remaining })
    }
    pub fn sample_rate(&self) -> u32 {
        self.reader.spec().sample_rate
    }
    pub fn channels(&self) -> u16 {
        self.reader.spec().channels
    }
    pub fn finished(&self) -> bool {
        self.remaining == 0
    }
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        if self.finished() {
            return Ok(None);
        }
        let spec = self.reader.spec();
        let mut read = || -> Result<f32> {
            Ok(match spec.sample_format {
                SampleFormat::Float => self
                    .reader
                    .samples::<f32>()
                    .next()
                    .ok_or(Error::Invalid)??,
                SampleFormat::Int => {
                    self.reader
                        .samples::<i32>()
                        .next()
                        .ok_or(Error::Invalid)?? as f32
                        / (1u32 << (spec.bits_per_sample - 1)) as f32
                }
            })
        };
        let l = read()?;
        let frame = [l, if spec.channels == 2 { read()? } else { l }];
        if !valid(frame) {
            return Err(Error::Invalid);
        }
        self.remaining -= 1;
        Ok(Some(frame))
    }
    pub fn pump(&mut self, writer: &mut StreamWriter) -> Result<usize> {
        if writer.sample_rate() != self.sample_rate() || writer.channels() != self.channels() {
            return Err(Error::Invalid);
        }
        if writer.stopped() {
            return Err(Error::Closed);
        }
        let count = writer.free().min(self.remaining as usize);
        for _ in 0..count {
            let frame = self.next_frame()?.ok_or(Error::Invalid)?;
            writer.try_push(frame)?;
        }
        Ok(count)
    }
}

pub(crate) struct Pipe {
    data: Queue<Frame>,
    ended: AtomicBool,
    stopped: AtomicBool,
    pub rate: u32,
    pub mono: bool,
}

impl Pipe {
    pub fn pair(
        rate: u32,
        channels: u16,
        frames: usize,
        closed: Arc<AtomicBool>,
    ) -> Result<(StreamWriter, Source)> {
        if !valid_rate(rate) || !matches!(channels, 1 | 2) || !(2..=1_048_576).contains(&frames) {
            return Err(Error::Invalid);
        }
        let pipe = Arc::new(Self {
            data: Queue::new(frames),
            ended: false.into(),
            stopped: false.into(),
            rate,
            mono: channels == 1,
        });
        Ok((
            StreamWriter(pipe.clone(), closed),
            Source::Stream {
                pipe,
                current: None,
                next: None,
            },
        ))
    }
}

/// The only writer of a stream. Dropping it signals EOF after the buffered frames.
/// Use the left channel for mono. Frames in excess of free() are not consumed.
pub struct StreamWriter(Arc<Pipe>, Arc<AtomicBool>);
impl StreamWriter {
    pub fn channels(&self) -> u16 {
        if self.0.mono { 1 } else { 2 }
    }
    pub fn sample_rate(&self) -> u32 {
        self.0.rate
    }
    pub fn free(&self) -> usize {
        self.0.data.free()
    }
    pub fn stopped(&self) -> bool {
        self.0.stopped.load(Ordering::Acquire) || self.1.load(Ordering::Acquire)
    }
    pub fn try_push(&mut self, frame: Frame) -> Result<()> {
        if self.stopped() {
            return Err(Error::Closed);
        }
        let value = if self.0.mono { [frame[0]; 2] } else { frame };
        if !valid(value) {
            return Err(Error::Invalid);
        }
        self.0.data.push(value).map_err(|_| Error::QueueFull)
    }
}
impl Drop for StreamWriter {
    fn drop(&mut self) {
        self.0.ended.store(true, Ordering::Release);
    }
}

pub(crate) enum Source {
    Clip(Clip),
    Stream {
        pipe: Arc<Pipe>,
        current: Option<Frame>,
        next: Option<Frame>,
    },
}

pub(crate) enum ReadFrame {
    Sample(Frame),
    Waiting,
    End,
}

fn blend(a: Frame, b: Frame, f: f32) -> Frame {
    [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]
}

impl Source {
    pub fn stop(&self) {
        if let Self::Stream { pipe, .. } = self {
            pipe.stopped.store(true, Ordering::Release);
        }
    }
    pub fn rate(&self) -> u32 {
        match self {
            Self::Clip(c) => c.rate,
            Self::Stream { pipe, .. } => pipe.rate,
        }
    }
    pub fn mono(&self) -> bool {
        match self {
            Self::Clip(c) => c.mono,
            Self::Stream { pipe, .. } => pipe.mono,
        }
    }
    pub fn read(&mut self, position: &mut f64, looping: bool) -> ReadFrame {
        match self {
            Self::Clip(clip) => {
                let samples = &clip.samples;
                if *position >= samples.len() as f64 {
                    if !looping {
                        return ReadFrame::End;
                    }
                    *position %= samples.len() as f64;
                }
                let i = *position as usize;
                let b = samples.get(i + 1).copied().unwrap_or(if looping {
                    samples[0]
                } else {
                    samples[i]
                });
                ReadFrame::Sample(blend(samples[i], b, (*position - i as f64) as f32))
            }
            Self::Stream {
                pipe,
                current,
                next,
            } => {
                let ended = pipe.ended.load(Ordering::Acquire);
                if current.is_none() {
                    *current = pipe.data.pop();
                }
                while *position >= 1.0 {
                    if current.is_none() {
                        break;
                    }
                    *current = next.take().or_else(|| pipe.data.pop());
                    *position -= 1.0;
                }
                let Some(a) = *current else {
                    return if ended {
                        ReadFrame::End
                    } else {
                        ReadFrame::Waiting
                    };
                };
                if *position == 0.0 {
                    return ReadFrame::Sample(a);
                }
                if next.is_none() {
                    *next = pipe.data.pop();
                }
                if next.is_none() && !ended {
                    return ReadFrame::Waiting;
                }
                ReadFrame::Sample(blend(a, next.unwrap_or(a), *position as f32))
            }
        }
    }
}
