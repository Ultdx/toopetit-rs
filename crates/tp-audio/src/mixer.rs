use crate::{
    control::{Action, Command, Shared},
    source::{ReadFrame, Source},
    spatial::Route,
    *,
};
use std::sync::{Arc, atomic::Ordering};

const BLOCK: usize = 128;

/// The last internal block and the cumulative number of starved output frames
/// across streams. Approximate when read from a different thread.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub mixed: usize,
    pub virtualized: usize,
    pub starved_frames: usize,
}
impl Stats {
    pub(crate) fn read(s: &Shared) -> Self {
        Self {
            mixed: s.mixed.load(Ordering::Relaxed),
            virtualized: s.virtualized.load(Ordering::Relaxed),
            starved_frames: s.starvation.load(Ordering::Relaxed),
        }
    }
}

fn frames(t: f32, rate: u32) -> u32 {
    (t * rate as f32).round() as u32
}
#[derive(Clone, Copy)]
struct Ramp {
    at: f32,
    target: f32,
    step: f64,
    remaining: u32,
}
impl Ramp {
    fn new(v: f32) -> Self {
        Self {
            at: v,
            target: v,
            step: 0.0,
            remaining: 0,
        }
    }
    fn to(&mut self, v: f32, n: u32) {
        if n == 0 {
            *self = Self::new(v);
        } else {
            self.target = v;
            self.remaining = n;
            self.step = (v as f64 - self.at as f64) / n as f64;
        }
    }
    fn advance(&mut self, n: u32) -> f32 {
        if self.remaining > 0 {
            // Derive the gain from the remaining sample count. Repeated f32
            // increments would eventually stall during a long fade.
            self.remaining = self.remaining.saturating_sub(n);
            self.at = (self.target as f64 - self.step * self.remaining as f64) as f32;
        }
        self.at
    }
}
struct Voice {
    id: VoiceId,
    play: Play,
    source: Source,
    delay: u32,
    at: f64,
    gain: Ramp,
    obstruction: Ramp,
    filtered: Frame,
    route: Route,
    selected: bool,
    paused: bool,
    stopping: bool,
}

#[derive(Default, Clone, Copy)]
struct Accumulator {
    direct: Frame,
    send: f32,
}
type Buffer = [Accumulator; BLOCK];

impl Voice {
    fn new(id: VoiceId, source: Source, play: Play, rate: u32) -> Self {
        let mut gain = Ramp::new(0.0);
        gain.to(play.gain, frames(play.fade_in, rate));
        Self {
            id,
            source,
            play,
            delay: frames(play.delay, rate),
            at: 0.0,
            gain,
            obstruction: Ramp::new(0.0),
            filtered: [0.0; 2],
            route: Route::default(),
            selected: false,
            paused: false,
            stopping: false,
        }
    }
    fn stop(&mut self, n: u32) {
        let n = if self.paused || self.delay > 0 {
            0
        } else if self.stopping {
            n.min(self.gain.remaining)
        } else {
            n
        };
        self.gain.to(0.0, n);
        self.stopping = true;
    }
    fn command(&mut self, action: Action, rate: u32) {
        match action {
            Action::Stop(t) => self.stop(frames(t, rate)),
            Action::Pause(p) => {
                self.paused = p;
                if p && self.stopping {
                    self.stop(0);
                }
            }
            Action::Gain(g, t) => {
                if !self.stopping {
                    self.gain.to(g, frames(t, rate));
                }
            }
            Action::Pan(p) => self.play.pan = p,
            Action::Pitch(p) => self.play.pitch = p,
            Action::Emitter(e) => self.play.emitter = Some(e),
            Action::Occlusion(amount) => {
                if amount != self.obstruction.target {
                    self.obstruction.to(amount, rate / 50);
                }
            }
        }
    }
    fn finished(&self) -> bool {
        self.stopping && self.gain.remaining == 0
    }
    fn block(&mut self, buf: &mut [Accumulator], coefficient: f32, starved: &mut usize) -> bool {
        if self.paused {
            return false;
        }
        let delay = self.delay.min(buf.len() as u32);
        self.delay -= delay;
        let buf = &mut buf[delay as usize..];
        if buf.is_empty() {
            return false;
        }
        if !self.selected {
            self.filtered = [0.0; 2];
            if let Source::Clip(clip) = &self.source {
                // Inaudible clips keep their position without reading any samples.
                self.gain.advance(buf.len() as u32);
                self.obstruction.advance(buf.len() as u32);
                self.at += self.route.speed * buf.len() as f64;
                let end = clip.frames() as f64;
                if self.at >= end {
                    if !self.play.looping {
                        return true;
                    }
                    self.at %= end;
                }
                return self.finished();
            }
        }
        for out in buf {
            let gain = self.gain.advance(1);
            let occ = self.obstruction.advance(1);
            if self.finished() {
                return true;
            }
            let mut s = match self.source.read(&mut self.at, self.play.looping) {
                ReadFrame::Sample(s) => s,
                ReadFrame::Waiting => {
                    *starved += 1;
                    continue;
                }
                ReadFrame::End => return true,
            };
            self.at += self.route.speed;
            if !self.selected {
                continue;
            }
            if self.play.emitter.is_some() {
                s = [(s[0] + s[1]) * 0.5; 2];
            }
            if occ > 0.0 {
                for (value, lpf) in s.iter_mut().zip(&mut self.filtered) {
                    *lpf += coefficient * (*value - *lpf);
                    if lpf.abs() < 1e-20 {
                        *lpf = 0.0;
                    }
                    *value += occ * (0.32 * *lpf - *value);
                }
            } else {
                self.filtered = s;
            }
            let l = s[0] * self.route.gain[0] * gain;
            let r = s[1] * self.route.gain[1] * gain;
            out.direct[0] += l;
            out.direct[1] += r;
            out.send += (l + r) * 0.5 * self.play.reverb;
        }
        matches!(&self.source, Source::Clip(c) if !self.play.looping && self.at >= c.frames() as f64)
    }
}

struct Channel {
    gain: Ramp,
    mute: bool,
    duck: Option<Duck>,
    duck_gain: Ramp,
    data: Buffer,
}
impl Channel {
    fn new() -> Self {
        Self {
            gain: Ramp::new(1.0),
            mute: false,
            duck: None,
            duck_gain: Ramp::new(1.0),
            data: [Accumulator::default(); BLOCK],
        }
    }
}

struct Comb {
    line: Vec<f32>,
    head: usize,
    low: f32,
}
impl Comb {
    fn new(rate: u32, seconds: f32) -> Self {
        Self {
            line: vec![0.0; frames(seconds, rate) as usize],
            head: 0,
            low: 0.0,
        }
    }
    fn tick(&mut self, input: f32) -> f32 {
        let y = self.line[self.head];
        self.low += 0.6 * (y - self.low);
        if self.low.abs() < 1e-20 {
            self.low = 0.0;
        }
        self.line[self.head] = input + 0.74 * self.low;
        self.head += 1;
        if self.head == self.line.len() {
            self.head = 0;
        }
        y
    }
}

/// The consumer. All buffers, delay lines and voice slots are allocated at creation.
pub struct Mixer {
    shared: Arc<Shared>,
    config: Config,
    voices: Vec<Option<Voice>>,
    order: Vec<(u8, u32, usize)>,
    listener: Listener,
    bus: [Channel; BUSES],
    master: Ramp,
    room: [Comb; 4],
    limiter: f32,
    recover: f32,
    coefficient: f32,
    paused: bool,
}

impl Drop for Mixer {
    fn drop(&mut self) {
        self.shared.closed.store(true, Ordering::Release);
    }
}
impl Mixer {
    pub(crate) fn new(config: Config, shared: Arc<Shared>) -> Self {
        let rate = config.sample_rate;
        Self {
            shared,
            config,
            voices: std::iter::repeat_with(|| None)
                .take(config.max_voices)
                .collect(),
            order: Vec::with_capacity(config.max_voices),
            listener: Listener::default(),
            bus: std::array::from_fn(|_| Channel::new()),
            master: Ramp::new(1.0),
            room: [0.0297, 0.0371, 0.0411, 0.0437].map(|s| Comb::new(rate, s)),
            limiter: 1.0,
            recover: 1.0 - (-1.0 / (0.08 * rate as f32)).exp(),
            coefficient: 1.0 - (-std::f32::consts::TAU * 900.0 / rate as f32).exp(),
            paused: false,
        }
    }
    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }
    pub fn stats(&self) -> Stats {
        Stats::read(&self.shared)
    }

    fn retire(&mut self, i: usize) {
        if let Some(v) = self.voices[i].take() {
            v.source.stop();
            // The producer has a credit for every play until the return is collected.
            let sent = self.shared.finished.push((v.id, v.source));
            debug_assert!(sent.is_ok());
        }
    }
    fn commands(&mut self) {
        let rate = self.config.sample_rate;
        for _ in 0..self.shared.commands.len() {
            let Some(cmd) = self.shared.commands.pop() else {
                break;
            };
            match cmd {
                Command::Listener(l) => self.listener = l,
                Command::Master(g, t) => self.master.to(g, frames(t, rate)),
                Command::Mute(b, m) => self.bus[b as usize].mute = m,
                Command::Bus(b, g, t) => self.bus[b as usize].gain.to(g, frames(t, rate)),
                Command::Duck(b, d) => {
                    let channel = &mut self.bus[b as usize];
                    channel.duck = d;
                    if d.is_none() {
                        channel.duck_gain = Ramp::new(1.0);
                    }
                }
                Command::Pause(p) => {
                    self.paused = p;
                    if p {
                        for i in 0..self.voices.len() {
                            if self.voices[i].as_ref().is_some_and(|v| v.stopping) {
                                self.retire(i);
                            }
                        }
                    }
                }
                Command::Stop(t) => {
                    for i in 0..self.voices.len() {
                        if let Some(v) = &mut self.voices[i] {
                            v.stop(if self.paused { 0 } else { frames(t, rate) });
                            if v.finished() {
                                self.retire(i);
                            }
                        }
                    }
                }
                Command::Play(id, source, play) => {
                    self.retire(id.slot);
                    self.voices[id.slot] = Some(Voice::new(id, source, play, rate));
                }
                Command::Voice(id, action) => {
                    if let Some(v) = &mut self.voices[id.slot]
                        && v.id == id
                    {
                        v.command(action, rate);
                        if v.finished() || (self.paused && v.stopping) {
                            self.retire(id.slot);
                        }
                    }
                }
            }
        }
    }
    fn select(&mut self, n: usize) {
        self.order.clear();
        let right = self
            .listener
            .forward
            .cross(self.listener.up)
            .normalize_or_zero();
        let mut active = 0;
        for (i, v) in self.voices.iter_mut().enumerate() {
            let Some(v) = v else { continue };
            v.selected = false;
            if v.paused || v.delay as usize >= n {
                continue;
            }
            active += 1;
            v.route = Route::make(self.listener, right, v.play, v.source.mono());
            v.route.speed *= v.source.rate() as f64 / self.config.sample_rate as f64;
            let bus = &self.bus[v.play.bus as usize];
            let weight =
                v.route.weight * v.gain.at.max(v.gain.target) * bus.gain.at.max(bus.gain.target);
            if !bus.mute && weight > 0.0 {
                self.order.push((v.play.priority, weight.to_bits(), i));
            }
        }
        let count = self.order.len().min(self.config.mix_voices);
        if count < self.order.len() {
            self.order.select_nth_unstable_by(count, |a, b| b.cmp(a));
        }
        for &(_, _, i) in &self.order[..count] {
            if let Some(v) = &mut self.voices[i] {
                v.selected = true;
            }
        }
        self.shared.mixed.store(count, Ordering::Relaxed);
        self.shared
            .virtualized
            .store(active - count, Ordering::Relaxed);
    }

    fn mix(&mut self, out: &mut [f32]) {
        let n = out.len() / 2;
        self.select(n);
        for bus in &mut self.bus {
            bus.data[..n].fill(Accumulator::default());
        }
        let mut starved = 0;
        for i in 0..self.voices.len() {
            let Some(v) = &mut self.voices[i] else {
                continue;
            };
            let buf = &mut self.bus[v.play.bus as usize].data[..n];
            if v.block(buf, self.coefficient, &mut starved) {
                self.retire(i);
            }
        }
        self.shared.starvation.fetch_add(starved, Ordering::Relaxed);
        for (i, frame) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let mut active = [false; BUSES];
            for (bus, flag) in self.bus.iter_mut().zip(&mut active) {
                let b = &mut bus.data[i];
                let gain = bus.gain.advance(1);
                b.direct[0] *= gain;
                b.direct[1] *= gain;
                b.send *= gain;
                *flag = b.direct[0].abs().max(b.direct[1].abs()) > 1e-5;
            }
            let mut mix = [0.0; 2];
            let mut room = 0.0;
            for bus in &mut self.bus {
                if let Some(d) = bus.duck {
                    let (target, t) = if active[d.trigger as usize] {
                        (d.gain, d.attack)
                    } else {
                        (1.0, d.release)
                    };
                    if target != bus.duck_gain.target {
                        bus.duck_gain.to(target, frames(t, self.config.sample_rate));
                    }
                }
                let duck = bus.duck_gain.advance(1);
                let b = bus.data[i];
                mix[0] += b.direct[0] * duck;
                mix[1] += b.direct[1] * duck;
                room += b.send * duck;
            }
            mix[0] += (self.room[0].tick(room) + self.room[2].tick(room)) * 0.25;
            mix[1] += (self.room[1].tick(room) + self.room[3].tick(room)) * 0.25;
            let master = self.master.advance(1);
            let peak = mix[0].abs().max(mix[1].abs()) * master;
            self.limiter += (1.0 - self.limiter) * self.recover;
            if peak > 1.0 {
                self.limiter = self.limiter.min(peak.recip());
            }
            for c in 0..2 {
                frame[c] = (mix[c] * master * self.limiter).clamp(-1.0, 1.0);
            }
        }
    }

    /// Write interleaved stereo f32 frames. An odd trailing sample is cleared.
    /// Calling with an empty buffer processes pending commands without advancing time.
    pub fn render(&mut self, out: &mut [f32]) {
        self.commands();
        if self.paused {
            out.fill(0.0);
            self.shared.mixed.store(0, Ordering::Relaxed);
            self.shared.virtualized.store(0, Ordering::Relaxed);
            return;
        }
        let n = out.len() & !1;
        out[n..].fill(0.0);
        for buf in out[..n].chunks_mut(BLOCK * 2) {
            self.mix(buf);
        }
    }
}
