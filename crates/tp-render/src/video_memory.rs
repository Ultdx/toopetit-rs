//! Optional terrain residency from the operating system's per-process GPU budget.
//! The policy works in MiB. No device query or environment lookup in manual mode.

use crate::atlas::BrickAtlas;
use crate::context::GpuContext;
use std::time::Instant;

#[cfg(windows)]
mod platform;
#[cfg(windows)]
use platform::Probe;

#[cfg(not(windows))]
struct Probe;

#[cfg(not(windows))]
impl Probe {
    fn open(_: &wgpu::Adapter) -> Option<Self> {
        None
    }
    fn read(&self) -> Option<Reading> {
        None
    }
}

type Limit = [u32; 2];
const MIN: Limit = [32, 64];

/// Request automatic management with a manual fallback for unsupported adapters.
/// A zero layer count is the opt-in tag. Keep the two original dimensions packed
/// in the second word so no new field is required in render options.
pub fn automatic_terrain_memory(fallback: Limit) -> Limit {
    [0, (fallback[0].clamp(32, 192) << 16) | fallback[1].clamp(64, 65535)]
}

fn fallback(option: Option<Limit>) -> Option<Limit> {
    let [0, value] = option? else { return None };
    let layers = match value >> 16 {
        0 => 96,
        n => n.clamp(32, 192),
    };
    Some([layers, (value & 65535).max(64)])
}

// Approximate target sizes, not allocations. The largest uses less than
// 2^21 rows and at most 2^20 bytes of lighting per 1024 rows.
const TIERS: &[(u64, Limit)] = &[
    (0, MIN),
    (1024, [32, 128]),
    (2048, [48, 192]),
    (3072, [64, 256]),
    (4096, [64, 384]),
    (5120, [96, 512]),
    (6144, [112, 640]),
    (7168, [144, 768]),
    (8192, [192, 1024]),
    (10240, [256, 1344]),
    (12288, [320, 1792]),
    (14336, [400, 1920]),
    (16384, [544, 2048]),
    (20480, [704, 2816]),
    (24576, [896, 3328]),
];

fn payload([layers, cells]: Limit) -> u64 {
    // Layer normals, surface, occlusion, lighting and sub-blocks together.
    (u64::from(layers) * 177).div_ceil(32) + u64::from(cells)
}

fn bounded([layers, cells]: Limit, caps: Limit) -> Limit {
    let layers = layers.min(caps[0]).max(MIN[0]);
    // A row holds at most 4096 uncompressed cells, one byte apiece.
    [layers, cells.min(caps[1]).min(layers * 8).max(MIN[1])]
}

pub(crate) fn limits(device: &wgpu::Limits) -> Limit {
    let buffer = (device.max_buffer_size.min(device.max_storage_buffer_binding_size) >> 20).min(4096) as u32;
    // 8 sub-block texture rows and 2 MiB of lighting storage per layer.
    // 1024 layers also keep the packed 24-bit hit index well below reserved IDs.
    let layers = device
        .max_texture_array_layers
        .min(device.max_texture_dimension_2d / 8)
        .min(buffer / 2)
        .min(1024);
    [layers.max(32), buffer.max(64)]
}

/// Available complete rows/pages, spare share and emergency relief request.
/// Count resident units rather than high-water buffer capacity.
pub(crate) fn room(goal: Limit, rows: usize, bytes: usize) -> (usize, usize, f64, bool) {
    let n = (goal[0] * crate::atlas::ATLAS_HEIGHT) as usize;
    let m = (u64::from(goal[1]) << 20) as usize;
    let free_rows = n.saturating_sub(rows);
    let remaining = m.saturating_sub(bytes);
    let share = (free_rows as f64 / n as f64).min(remaining as f64 / m as f64);
    (free_rows, remaining / 4096, share, rows > n || bytes > m)
}

#[derive(Clone, Copy, Default)]
struct Reading {
    capacity: u64,
    discrete: bool,
    budget: u64,
    used: u64,
}

impl Reading {
    fn room(self) -> u64 {
        self.budget.saturating_sub(self.used)
    }

    fn allowance(self, allocated: Limit) -> u64 {
        // Count our current atlas only once. Leave at least 512 MiB for
        // other allocations, then cover overlap of old and new storage.
        let other = self.used.saturating_sub(payload(allocated));
        let margin = (self.budget / 8).clamp(512, 1536);
        self.budget.saturating_sub(other + margin)
    }

    fn fits(self, allocated: Limit, candidate: Limit) -> bool {
        // A new copy must fit alongside the old one until its submission retires.
        // Reusing a high-water allocation needs no such duplicate. If another
        // process takes our headroom, reduce residency even within held storage.
        let grows = candidate[0] > allocated[0] || candidate[1] > allocated[1];
        let need = payload(candidate);
        let overlap = if grows { payload(allocated).max(need) } else { 0 };
        need + overlap <= self.allowance(allocated)
    }
}

fn choose(reading: Option<Reading>, integrated: bool, baseline: Limit, allocated: Limit, caps: Limit) -> Limit {
    let Some(r) = reading else {
        return bounded(
            baseline,
            if integrated {
                [caps[0].min(64), caps[1].min(256)]
            } else {
                [caps[0].min(96), caps[1].min(512)]
            },
        );
    };
    let dedicated = !integrated && r.discrete && r.capacity >= 1024;
    let fallback = bounded(baseline, [64, 256]);
    for &(minimum, preset) in TIERS.iter().rev() {
        // Account for small firmware reservations on a nominal capacity.
        let fits = if dedicated {
            r.capacity >= minimum.saturating_sub(minimum / 32)
        } else {
            preset[0] <= fallback[0] && preset[1] <= fallback[1]
        };
        let candidate = bounded(preset, caps);
        if fits && r.fits(allocated, candidate) {
            return candidate;
        }
    }
    MIN
}

#[derive(Default)]
struct Decision {
    goal: Option<Limit>,
    recovery: u8,
    common: Limit,
    low: u8,
}

impl Decision {
    fn update(&mut self, desired: Limit, urgent: bool, reliable: bool) -> Limit {
        let was = self.goal.unwrap_or(desired);
        // A missing query can tighten a limit, never relax a prior cut.
        let desired = if reliable {
            desired
        } else {
            [desired[0].min(was[0]), desired[1].min(was[1])]
        };
        let mut next = was;
        if desired[0] < was[0] || desired[1] < was[1] {
            self.recovery = 0;
            self.low += 1;
            if urgent || self.low >= 2 {
                next = [desired[0].min(was[0]), desired[1].min(was[1])];
                self.low = 0;
            }
        } else if desired != was {
            self.low = 0;
            // Allow only the size supported by every sample in the window.
            self.common = if self.recovery == 0 {
                desired
            } else {
                [self.common[0].min(desired[0]), self.common[1].min(desired[1])]
            };
            self.recovery += 1;
            if self.recovery >= 5 {
                next = self.common;
                self.recovery = 0;
            }
        } else {
            self.recovery = 0;
            self.low = 0;
        }
        self.goal = Some(next);
        next
    }
}

#[derive(Clone, Copy)]
struct Trial {
    start: u64,
    end: u64,
    ceiling: u64,
}

impl Trial {
    fn parse(value: &str) -> Option<Self> {
        let mut values = value.split(':');
        let start = values.next()?.parse().ok()?;
        let end = values.next()?.parse().ok()?;
        let ceiling = values.next()?.parse().ok()?;
        (values.next().is_none() && start < end && ceiling > 0).then_some(Self { start, end, ceiling })
    }

    fn apply(self, t: u64, budget: u64) -> u64 {
        if (self.start..self.end).contains(&t) {
            budget.min(self.ceiling)
        } else {
            budget
        }
    }
}

#[derive(Default)]
pub(crate) struct VideoMemory {
    fallback: Option<Limit>,
    started: Option<Instant>,
    polled: Option<Instant>,
    caps: Limit,
    integrated: bool,
    probe: Option<Probe>,
    reading: Option<Reading>,
    trial: Option<Trial>,
    applied_budget: u64,
    decision: Decision,
}

impl VideoMemory {
    pub(crate) fn apply(&mut self, ctx: &GpuContext, atlas: &mut BrickAtlas, requested: Option<Limit>) {
        let Some(base) = fallback(requested) else {
            if self.fallback.is_some() {
                *self = Self::default();
            }
            if atlas.bound != requested || atlas.automatic.is_some() {
                atlas.limit(requested.map(|l| l[0]), requested.map(|l| l[1]), &ctx.device);
                atlas.bound = requested;
            }
            return;
        };
        let now = Instant::now();
        if self.fallback != Some(base) {
            let info = ctx.adapter.get_info();
            let trial = if std::env::var_os("TP_FRAMES").is_some() {
                std::env::var("TP_VRAM_TEST").ok().and_then(|v| Trial::parse(&v))
            } else {
                None
            };
            *self = Self {
                fallback: Some(base),
                started: Some(now),
                caps: limits(&ctx.device.limits()),
                integrated: info.device_type != wgpu::DeviceType::DiscreteGpu,
                probe: Probe::open(&ctx.adapter),
                trial,
                ..Self::default()
            };
        }

        if self.polled.is_none_or(|t| now.duration_since(t).as_secs() >= 1) || atlas.automatic.is_none() {
            self.polled = Some(now);
            self.reading = self.probe.as_ref().and_then(Probe::read);
            let elapsed = now.duration_since(self.started.unwrap()).as_secs();
            let active = self.reading.map(|mut r| {
                if let Some(trial) = self.trial {
                    r.budget = trial.apply(elapsed, r.budget);
                }
                r
            });
            self.applied_budget = active.map_or(0, |r| r.budget);
            let allocated = [atlas.layers(), (atlas.data_bytes() >> 20) as u32];
            let desired = choose(active, self.integrated, base, allocated, self.caps);
            let urgent = active.is_none_or(|r| r.room() < 512);
            let goal = self.decision.update(desired, urgent, active.is_some());
            atlas.limit_automatic(goal);
            atlas.bound = requested;
        }
    }

    pub(crate) fn report(&self, atlas: &BrickAtlas, mut tell: impl FnMut(&str, f64)) {
        let r = self.reading.unwrap_or_default();
        let goal = self
            .decision
            .goal
            .or(atlas.bound)
            .unwrap_or([atlas.most_layers, (atlas.cell_occupancy().1 >> 20) as u32]);
        let (used, max) = atlas.cell_occupancy();
        let mib = (1 << 20) as f64;
        for (name, value) in [
            ("vram.auto", f64::from(u8::from(self.fallback.is_some()))),
            ("vram.source", f64::from(u8::from(self.reading.is_some()))),
            ("vram.integrated", f64::from(u8::from(self.integrated))),
            ("vram.capacity", r.capacity as f64),
            ("vram.budget", r.budget as f64),
            ("vram.used", r.used as f64),
            ("vram.available", r.room() as f64),
            ("vram.applied", self.applied_budget as f64),
            ("vram.simulated", f64::from(u8::from(self.applied_budget < r.budget))),
            ("vram.target_layers", goal[0] as f64),
            ("vram.target_mib", goal[1] as f64),
            ("vram.target_total", payload(goal) as f64),
            ("vram.cap_layers", self.caps[0] as f64),
            ("vram.cap_mib", self.caps[1] as f64),
            ("vram.max_layers", atlas.most_layers as f64),
            ("vram.max_mib", max as f64 / mib),
            ("vram.layers", atlas.layers() as f64),
            ("vram.cell_mib", atlas.data_bytes() as f64 / mib),
            (
                "vram.allocated",
                payload([atlas.layers(), (atlas.data_bytes() >> 20) as u32]) as f64,
            ),
            ("vram.rows", atlas.used_rows() as f64),
            ("vram.used_mib", used as f64 / mib),
            ("vram.t", self.started.map_or(0.0, |t| t.elapsed().as_secs_f64())),
        ] {
            tell(name, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const WIDE: Limit = [1024, 4096];
    const BASE: Limit = [96, 512];

    fn discrete(capacity: u64, budget: u64, used: u64) -> Reading {
        Reading {
            capacity,
            discrete: true,
            budget,
            used,
        }
    }

    #[test]
    fn auto_is_explicit_and_manual_defaults_round_trip() {
        assert_eq!(fallback(None), None);
        assert_eq!(fallback(Some(BASE)), None);
        assert_eq!(fallback(Some([0, 512])), Some(BASE));
        for pair in [[32, 64], BASE, [192, 1024]] {
            assert_eq!(fallback(Some(automatic_terrain_memory(pair))), Some(pair));
        }
    }

    #[test]
    fn drivers_and_hardware_bound_useful_storage() {
        for (gib, target) in [
            (4, [64, 384]),
            (6, [112, 640]),
            (8, [192, 1024]),
            (12, [320, 1792]),
            (16, [544, 2048]),
            (24, [896, 3328]),
        ] {
            let r = discrete(gib * 1024 - 20, gib * 930, 768);
            let chosen = choose(Some(r), false, BASE, MIN, WIDE);
            assert_eq!(chosen, target);
            assert!(payload(chosen) * 2 <= r.allowance(MIN));
            let small = discrete(gib * 992 - 1, gib * 930, 768);
            assert!(payload(choose(Some(small), false, BASE, MIN, WIDE)) < payload(target));
            assert!(chosen[1] <= chosen[0] * 8);
        }
        let mut d = wgpu::Limits::default();
        d.max_storage_buffer_binding_size = 128 << 20;
        d.max_buffer_size = 4096 << 20;
        assert_eq!(limits(&d), [64, 128]);
        d.max_storage_buffer_binding_size = 4096 << 20;
        d.max_texture_array_layers = 384;
        assert_eq!(limits(&d), [384, 4096]);
        d.max_texture_dimension_2d = 2048;
        assert_eq!(limits(&d), [256, 4096]);
        assert_eq!(bounded([896, 3328], limits(&d)), [256, 2048]);
    }

    #[test]
    fn firmware_reserve_and_growth_headroom_are_separate() {
        let full = [192, 1024];
        let reading = discrete(8006, 7238, 1253);
        assert_eq!(choose(Some(reading), false, BASE, MIN, WIDE), full);
        let lower = discrete(7168, 7238, 1253);
        assert_eq!(choose(Some(lower), false, BASE, MIN, WIDE), [144, 768]);
        let busy = discrete(8006, 7238, 4400);
        assert!(busy.fits(full, full));
        assert!(!busy.fits(BASE, full));
        let stressed = discrete(8006, 3072, 4400);
        assert!(!stressed.fits(full, full));
        assert!(choose(Some(stressed), false, BASE, full, WIDE)[0] < 192);
    }

    #[test]
    fn no_double_counting_and_no_expansion_without_a_reading() {
        let start = discrete(8192, 6800, 740 + payload(MIN));
        let full = [192, 1024];
        let later = discrete(8192, 6800, 740 + payload(full));
        assert_eq!(start.allowance(MIN), later.allowance(full));
        assert_eq!(choose(Some(start), false, BASE, MIN, WIDE), full);
        assert_eq!(choose(Some(later), true, full, full, WIDE), [64, 256]);
        assert_eq!(choose(None, true, full, MIN, [64, 128]), [64, 128]);
        assert_eq!(choose(None, false, full, MIN, WIDE), BASE);
        assert_eq!(choose(Some(discrete(8192, 0, 0)), false, full, full, WIDE), MIN);
        let mut d = Decision::default();
        d.update(MIN, true, true);
        for _ in 0..10 {
            assert_eq!(d.update(BASE, true, false), MIN);
        }
    }

    #[test]
    fn pressure_is_prompt_but_recovery_needs_five_good_observations() {
        let full = [192, 1024];
        let mut d = Decision::default();
        assert_eq!(d.update(full, false, true), full);
        assert_eq!(d.update(BASE, false, true), full);
        assert_eq!(d.update(BASE, false, true), BASE);
        assert_eq!(d.update(MIN, true, true), MIN);
        for _ in 0..4 {
            assert_eq!(d.update(full, false, true), MIN);
        }
        assert_eq!(d.update(full, false, true), full);
        assert_eq!(d.update(MIN, true, true), MIN);
        for _ in 0..4 {
            assert_eq!(d.update(BASE, false, true), MIN);
        }
        assert_eq!(d.update(full, false, true), BASE);
        let t = Trial::parse("5:10:800").unwrap();
        assert_eq!(t.apply(4, 1000), 1000);
        assert_eq!(t.apply(5, 1000), 800);
        assert_eq!(t.apply(9, 500), 500);
        assert_eq!(t.apply(10, 1000), 1000);
        for bad in ["0:0:1", "3:6:0", "7:1:2", "1:2:3:4", "1:-6:4"] {
            assert!(Trial::parse(bad).is_none());
        }
    }

    #[test]
    fn reduced_target_drives_residency_before_buffers_can_shrink() {
        let (r, p, f, over) = room(BASE, 300_000, 850 << 20);
        assert_eq!((r, p, f, over), (0, 0, 0.0, true));
        let (r, p, f, over) = room(BASE, 140_000, 480 << 20);
        assert_eq!((r, p, f, over), (56_608, 8192, 0.0625, false));
        assert_eq!(room(BASE, 1, (512 << 20) - 4095).1, 0);
        assert!(room(BASE, 1, 513 << 20).3);
        assert!(room(BASE, 200_000, 1).3);
        assert!(!room([192, 1024], 300_000, 850 << 20).3);
    }
}
