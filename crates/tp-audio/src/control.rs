use crate::{
    queue::Queue,
    source::{Pipe, Source},
    *,
};
use glam::DVec3;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

pub(crate) enum Command {
    Play(VoiceId, Source, Play),
    Listener(Listener),
    Bus(Bus, f32, f32),
    Mute(Bus, bool),
    Duck(Bus, Option<Duck>),
    Master(f32, f32),
    Pause(bool),
    Stop(f32),
    Voice(VoiceId, Action),
}
pub(crate) enum Action {
    Emitter(Emitter),
    Occlusion(f32),
    Gain(f32, f32),
    Pan(f32),
    Pitch(f32),
    Pause(bool),
    Stop(f32),
}
pub(crate) struct Shared {
    pub commands: Queue<Command>,
    // Each admitted source reserves one return slot. Dropping its last reference (and
    // freeing its sample data) is the controller's job, even after a hard steal.
    pub finished: Queue<(VoiceId, Source)>,
    pub closed: Arc<AtomicBool>,
    pub mixed: AtomicUsize,
    pub virtualized: AtomicUsize,
    pub starvation: AtomicUsize,
}

#[derive(Clone, Copy)]
struct Address {
    id: VoiceId,
    play: Play,
    paused: bool,
    obstruction: f32,
}

/// Single producer. Keep this on the application thread. QueueFull means no
/// command was accepted. Retry controls such as stop on the following tick.
pub struct Audio {
    owner: usize,
    serial: u64,
    shared: Arc<Shared>,
    slots: Vec<Option<Address>>,
    listener: Listener,
    next_probe: usize,
    rate: u32,
    outstanding: usize,
    limit: usize,
    paused: bool,
    mute: [bool; BUSES],
}

pub(crate) fn pair(c: Config) -> Result<(Audio, Mixer)> {
    static OWNER: AtomicUsize = AtomicUsize::new(0);
    #[allow(deprecated)] // Also build with toolchains preceding AtomicUsize::try_update.
    let owner = OWNER
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .map_err(|_| Error::Capacity)?;
    let limit = c.max_voices + c.command_capacity;
    let shared = Arc::new(Shared {
        commands: Queue::new(c.command_capacity),
        finished: Queue::new(limit),
        closed: Arc::new(false.into()),
        mixed: 0.into(),
        virtualized: 0.into(),
        starvation: 0.into(),
    });
    let mixer = Mixer::new(c, shared.clone());
    Ok((
        Audio {
            owner,
            shared,
            serial: 0,
            slots: vec![None; c.max_voices],
            listener: Listener::default(),
            next_probe: 0,
            rate: c.sample_rate,
            outstanding: 0,
            limit,
            paused: false,
            mute: [false; BUSES],
        },
        mixer,
    ))
}
fn gain(g: f32) -> bool {
    (0.0..=16.0).contains(&g)
}
fn time(s: f32) -> bool {
    (0.0..=3600.0).contains(&s)
}
fn pan(p: f32) -> bool {
    (-1.0..=1.0).contains(&p)
}
fn pitch(p: f32) -> bool {
    (0.125..=4.0).contains(&p)
}
fn check(ok: bool) -> Result<()> {
    if ok { Ok(()) } else { Err(Error::Invalid) }
}

impl Audio {
    pub fn sample_rate(&self) -> u32 {
        self.rate
    }
    pub fn stats(&self) -> Stats {
        Stats::read(&self.shared)
    }

    /// Reclaim finished sources on the game thread. Also called on new plays.
    pub fn collect(&mut self) -> usize {
        let mut count = 0;
        while let Some((id, _)) = self.shared.finished.pop() {
            if self.slots[id.slot].is_some_and(|s| s.id == id) {
                self.slots[id.slot] = None;
            }
            self.outstanding -= 1;
            count += 1;
        }
        count
    }
    pub fn active(&mut self, id: VoiceId) -> bool {
        self.collect();
        !self.shared.closed.load(Ordering::Acquire)
            && self
                .slots
                .get(id.slot)
                .is_some_and(|s| s.is_some_and(|a| a.id == id))
    }
    fn send(&mut self, command: Command) -> Result<()> {
        if self.shared.closed.load(Ordering::Acquire) {
            return Err(Error::Closed);
        }
        self.shared
            .commands
            .push(command)
            .map_err(|_| Error::QueueFull)
    }
    fn start(&mut self, source: Source, play: Play) -> Result<VoiceId> {
        check(
            gain(play.gain)
                && pan(play.pan)
                && pitch(play.pitch)
                && time(play.fade_in)
                && time(play.delay)
                && (0.0..=1.0).contains(&play.reverb)
                && play.emitter.is_none_or(Emitter::valid),
        )?;
        self.collect();
        if self.outstanding == self.limit {
            return Err(Error::QueueFull);
        }
        let slot = self
            .slots
            .iter()
            .position(Option::is_none)
            .or_else(|| {
                self.slots
                    .iter()
                    .flatten()
                    .filter(|s| s.play.priority < play.priority)
                    .min_by_key(|s| (s.play.priority, s.id.serial))
                    .map(|s| s.id.slot)
            })
            .ok_or(Error::Capacity)?;
        let serial = self.serial.checked_add(1).ok_or(Error::Capacity)?;
        let id = VoiceId {
            owner: self.owner,
            slot,
            serial,
        };
        self.send(Command::Play(id, source, play))?;
        self.serial = serial;
        self.outstanding += 1;
        self.slots[slot] = Some(Address {
            id,
            play,
            paused: false,
            obstruction: 0.0,
        });
        Ok(id)
    }
    pub fn play(&mut self, clip: &Clip, play: Play) -> Result<VoiceId> {
        self.start(Source::Clip(clip.clone()), play)
    }
    /// Stream a long or live source from a single writer. Loop on the producer side.
    pub fn stream(
        &mut self,
        rate: u32,
        channels: u16,
        frames: usize,
        play: Play,
    ) -> Result<(VoiceId, StreamWriter)> {
        check(!play.looping)?;
        let (writer, source) = Pipe::pair(rate, channels, frames, self.shared.closed.clone())?;
        Ok((self.start(source, play)?, writer))
    }
    pub fn listener(&mut self, l: Listener) -> Result<()> {
        check(l.valid())?;
        self.send(Command::Listener(l))?;
        self.listener = l;
        Ok(())
    }
    fn voice(&mut self, id: VoiceId, action: Action) -> Result<()> {
        if !self.active(id) {
            return Err(Error::Stale);
        }
        self.send(Command::Voice(id, action))
    }
    pub fn emitter(&mut self, id: VoiceId, e: Emitter) -> Result<()> {
        check(e.valid())?;
        self.voice(id, Action::Emitter(e))?;
        if let Some(s) = &mut self.slots[id.slot] {
            s.play.emitter = Some(e);
        }
        Ok(())
    }
    pub fn occlusion(&mut self, id: VoiceId, amount: f32) -> Result<()> {
        check((0.0..=1.0).contains(&amount))?;
        self.voice(id, Action::Occlusion(amount))?;
        if let Some(s) = &mut self.slots[id.slot] {
            s.obstruction = amount;
        }
        Ok(())
    }
    /// Fair round-robin over unpaused, in-range emitters. Calls the supplied
    /// world query on this thread, never the mixer. 0 = free, 1 = fully blocked.
    /// Stops early when the command queue fills. Returns the actual ray count.
    pub fn probe_occlusion(
        &mut self,
        budget: usize,
        mut trace: impl FnMut(VoiceId, DVec3, DVec3) -> f32,
    ) -> Result<usize> {
        self.collect();
        if self.shared.closed.load(Ordering::Acquire) {
            return Err(Error::Closed);
        }
        if self.paused {
            return Ok(0);
        }
        let mut done = 0;
        for _ in 0..self.slots.len() {
            if done == budget || self.shared.commands.free() == 0 {
                break;
            }
            let slot = self.next_probe;
            self.next_probe = (slot + 1) % self.slots.len();
            let Some(s) = self.slots[slot] else { continue };
            let Some(e) = s.play.emitter else { continue };
            let from = self.listener.position;
            if s.paused
                || self.mute[s.play.bus as usize]
                || from.distance_squared(e.position) >= e.far * e.far
            {
                continue;
            }
            let amount = trace(s.id, from, e.position);
            done += 1;
            if amount != s.obstruction {
                check((0.0..=1.0).contains(&amount))?;
                self.send(Command::Voice(s.id, Action::Occlusion(amount)))?;
                if let Some(s) = &mut self.slots[slot] {
                    s.obstruction = amount;
                }
            }
        }
        Ok(done)
    }
    pub fn pause(&mut self, id: VoiceId, paused: bool) -> Result<()> {
        self.voice(id, Action::Pause(paused))?;
        if let Some(s) = &mut self.slots[id.slot] {
            s.paused = paused;
        }
        Ok(())
    }
    pub fn stop(&mut self, id: VoiceId, seconds: f32) -> Result<()> {
        check(time(seconds))?;
        self.voice(id, Action::Stop(seconds))
    }
    pub fn gain(&mut self, id: VoiceId, value: f32, seconds: f32) -> Result<()> {
        check(gain(value) && time(seconds))?;
        self.voice(id, Action::Gain(value, seconds))
    }
    pub fn pitch(&mut self, id: VoiceId, value: f32) -> Result<()> {
        check(pitch(value))?;
        self.voice(id, Action::Pitch(value))
    }
    pub fn pan(&mut self, id: VoiceId, value: f32) -> Result<()> {
        check(pan(value))?;
        self.voice(id, Action::Pan(value))
    }
    pub fn bus_gain(&mut self, bus: Bus, value: f32, seconds: f32) -> Result<()> {
        check(gain(value) && time(seconds))?;
        self.send(Command::Bus(bus, value, seconds))
    }
    pub fn mute(&mut self, bus: Bus, muted: bool) -> Result<()> {
        self.send(Command::Mute(bus, muted))?;
        self.mute[bus as usize] = muted;
        Ok(())
    }
    pub fn duck(&mut self, bus: Bus, rule: Option<Duck>) -> Result<()> {
        check(rule.is_none_or(|d| {
            d.trigger != bus && time(d.attack) && time(d.release) && (0.0..=1.0).contains(&d.gain)
        }))?;
        self.send(Command::Duck(bus, rule))
    }
    pub fn master(&mut self, value: f32, seconds: f32) -> Result<()> {
        check(gain(value) && time(seconds))?;
        self.send(Command::Master(value, seconds))
    }
    pub fn pause_all(&mut self, paused: bool) -> Result<()> {
        self.send(Command::Pause(paused))?;
        self.paused = paused;
        Ok(())
    }
    pub fn stop_all(&mut self, seconds: f32) -> Result<()> {
        check(time(seconds))?;
        self.send(Command::Stop(seconds))
    }
}
