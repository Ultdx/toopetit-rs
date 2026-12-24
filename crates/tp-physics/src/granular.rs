//! Granular matter: its tables by palette entry, its grains in flight, and the visual debris particles (`granular.ts`,
//! `debris-field.ts`). The relaxation is `granular_relax.rs`, what leaves an object as grains `granular_throw.rs`.

use glam::{DVec3, Vec3};
use tp_math::{js_cbrt, js_round, js_tan};
use tp_voxel::Palette;

use crate::granular_flight::{FlightEvent, FlightStats};
use crate::granular_relax::Relaxation;
use crate::granular_throw::{GrainBlast, thrown_velocity};

/// Horizontal baseline for repose-angle slope check (voxels).
pub const REPOSE_BASE: i32 = 8;
/// Drops deeper than this pour off as falling ballistic grains instead of sliding locally.
pub const POUR_DROP: i32 = 4;
/// Maximum drop scan depth (voxels).
pub const MAX_DROP: i32 = 24;
/// Maximum cells checked per relaxation pass (30 Hz).
pub const RELAX_CHECKS: usize = 6000;
/// Maximum falling grains in flight simultaneously.
pub const MAX_GRAINS: usize = 6000;
/// Maximum voxels carried by a single clumped grain.
pub const MAX_CLUMP: u32 = 27;
/// Maximum deposited grain cells per simulation step.
pub const DEPOSIT_CELLS: usize = 1000;
/// Maximum visual dust/spall particles in [`DebrisField`].
pub const MAX_DEBRIS: usize = 768;
/// Floats per GPU-packed debris/grain segment (`p0.xyz, t0, v0.xyz, rest, die, mat, size, 0`).
pub const SEGMENT_FLOATS: usize = 12;

/// The angles of repose a game may set (degrees, [`GranularTable::set_repose_deg`]): the 8-voxel rule's flattest step and its steepest.
pub const REPOSE_LEAST: f64 = 5.0;
pub const REPOSE_MOST: f64 = 37.0;

/// Per-palette-entry granular & crumble lookup table.
#[derive(Debug, Clone)]
pub struct GranularTable {
    /// Tangent of angle of repose (`tan(θ)`), `0.0` for non-granular materials.
    pub repose: [f32; 256],
    /// Longest unsupported ledge before cohesive crumble (voxels).
    pub overhang: [i16; 256],
    /// Longest unsupported roof span before cohesive crumble (voxels).
    pub span: [i16; 256],
    /// Material index when broken loose (e.g. stone -> gravel).
    pub loose: [u8; 256],
    /// Whether the matter declares a loose matter (`materials[m].loose`: stone gravel, grass soil): a blast throws it.
    pub has_loose: [bool; 256],
    /// Cohesive crumble lump side (voxels).
    pub piece: [u8; 256],
    /// Material kept when crumbling.
    pub kept: [u8; 256],
    /// Soft cohesive matter (soil/grass) that crumbles as clods rather than rigid bodies.
    pub soft: [bool; 256],
    /// True if relaxation moves this material (granular or crumbly, and not switched off: [`Self::set_enabled`]).
    pub moves: [bool; 256],
    /// The palette's own angle of repose (`tan θ`), before a game sets another ([`Self::set_repose_deg`]).
    pub base_repose: [f32; 256],
    /// Switched off by a game ([`Self::set_enabled`]): the relaxation neither slides nor crumbles it; its grains and clods are the same.
    pub off: [bool; 256],
}

impl Default for GranularTable {
    /// Matter that neither slides nor crumbles.
    fn default() -> Self {
        Self {
            repose: [0.0; 256],
            overhang: [0; 256],
            span: [0; 256],
            loose: std::array::from_fn(|i| i as u8),
            has_loose: [false; 256],
            piece: [0; 256],
            kept: std::array::from_fn(|i| i as u8),
            soft: [false; 256],
            moves: [false; 256],
            base_repose: [0.0; 256],
            off: [false; 256],
        }
    }
}

impl GranularTable {
    pub fn from_palette(palette: &Palette) -> Self {
        let mut t = Self::default();
        for i in 0..palette.len().min(256) {
            let Some(m) = palette.material(i as u8) else { continue };
            if let Some(ref g) = m.granular {
                t.repose[i] = js_tan((g.repose * std::f64::consts::PI) / 180.0) as f32;
            }
            if let Some(ref c) = m.crumble {
                t.overhang[i] = c.overhang as i16;
                t.span[i] = c.span as i16;
                t.piece[i] = c.piece.unwrap_or(0) as u8;
                t.soft[i] = !c.keep.unwrap_or(false);
            }
            let loose_idx = m
                .loose
                .as_deref()
                .and_then(|id| palette.material_index(id).ok())
                .unwrap_or(i as u8);
            t.loose[i] = loose_idx;
            t.has_loose[i] = m.loose.as_deref().is_some_and(|id| palette.material_index(id).is_ok());
            t.kept[i] = if m.crumble.as_ref().is_some_and(|c| c.keep.unwrap_or(false)) {
                i as u8
            } else {
                loose_idx
            };
            t.moves[i] = t.repose[i] > 0.0 || t.overhang[i] > 0;
        }
        t.base_repose = t.repose;
        t
    }

    /// Whether the relaxation moves entry `m` at all: it slides (granular) or crumbles (cohesive), and is not switched off.
    pub fn slides_or_crumbles(&self, m: u8) -> bool {
        self.base_repose[m as usize] > 0.0 || self.overhang[m as usize] > 0
    }

    /// Entry `m` moved by the relaxation or not (a game's switch, per matter): off, it keeps the slope and the ledge it is left with.
    pub fn set_enabled(&mut self, m: u8, on: bool) {
        let i = m as usize;
        self.off[i] = !on;
        self.moves[i] = on && (self.repose[i] > 0.0 || self.overhang[i] > 0);
    }

    /// Entry `m`'s angle of repose (degrees, `REPOSE_LEAST` to `REPOSE_MOST`), its palette's untouched (`base_repose`); for granular
    /// matter only. Its slopes rest at the drop over the 8-voxel base this angle gives, counted from the grain's own level (invariant 8);
    /// the rule's shorter bounds (a drop of 2 over 1 cell, 3 over 2, 4 over 4) hold nothing steeper than 3 over 4, 36.9°.
    pub fn set_repose_deg(&mut self, m: u8, degrees: f64) {
        let i = m as usize;
        if self.base_repose[i] <= 0.0 {
            return;
        }
        self.repose[i] = js_tan(degrees.clamp(REPOSE_LEAST, REPOSE_MOST).to_radians()) as f32;
        self.moves[i] = !self.off[i];
    }

    /// Entry `m`'s angle of repose (degrees) as it is now, its palette's if none was set; `None` for matter that does not slide.
    pub fn repose_deg(&self, m: u8) -> Option<f64> {
        let t = self.repose[m as usize];
        (t > 0.0).then(|| f64::from(t).atan().to_degrees())
    }

    #[inline]
    pub fn is_granular(&self, m: u8) -> bool {
        self.repose[m as usize] > 0.0
    }

    /// True if detached cells of material `m` break off as solid pieces rather than grains/clods.
    #[inline]
    pub fn falls_whole(&self, m: u8) -> bool {
        self.repose[m as usize] <= 0.0 && !self.soft[m as usize]
    }
}

/// A falling ballistic grain or cohesive lump.
#[derive(Debug, Clone, Default)]
pub struct Grain {
    pub id: u32,
    pub p0: DVec3,
    pub v0: DVec3,
    pub t0: u64,
    pub pos: DVec3,
    pub vel: DVec3,
    pub material: u8,
    pub count: u32,
    /// Edge size in voxels for cohesive lumps (`0` for sand grains).
    pub piece: u8,
    pub resting: bool,
    /// Each cell's matter, laid in this order (`ms`; empty: all `material`).
    pub matters: Vec<u8>,
    /// How many times it fell on from a deposit that could not hold it (`fell`, 6 at most).
    pub fell: u8,
    /// Its flight, planned once: the step it ends at, and what it meets there (`None`: the plan's horizon).
    pub ends: Option<i64>,
    pub hit: Option<FlightEvent>,
    /// The step it was due for a plan, the points of that step already spent.
    pub due: Option<i64>,
    /// The colour it shows where its matter's look is not it (`tp_world::tints`; 0: not looked up, 1: its matter's).
    pub tint: u32,
}

impl Grain {
    /// The matter of each of its cells.
    pub fn cells(&self) -> Vec<u8> {
        if self.matters.is_empty() { vec![self.material; self.count as usize] } else { self.matters.clone() }
    }

    /// At rest where it is, waiting for its deposit (drawn as a segment that does not move).
    pub(crate) fn rest(&mut self, tick: i64) {
        self.resting = true;
        (self.vel, self.v0, self.p0, self.t0) = (DVec3::ZERO, DVec3::ZERO, self.pos, tick as u64);
    }
}

/// The granular matter of a world: its relaxation and its grains in flight.
#[derive(Default)]
pub struct Granular {
    pub table: GranularTable,
    pub grains: Vec<Grain>,
    /// The cells to check, where they may move, the edits not collected yet (`granular_relax.rs`).
    pub relaxation: Relaxation,
    /// What the grains did since the start.
    pub flown: FlightStats,
    /// With `timed` (a bench's breakdown, never a rule's): time spent planning flights and laying what landed (ms, since the start), and
    /// the grains' steps by their path: waiting where they landed, in flight, at their flight's end (its plan and deposit within), and
    /// the movable bodies listed; with the grain-steps of each path in `flight_steps`.
    pub flight_ms: [f64; 6],
    pub flight_steps: [u64; 3],
    pub timed: bool,
    next_id: u32,
}

impl Granular {
    pub fn new(palette: &Palette) -> Self {
        Self {
            table: GranularTable::from_palette(palette),
            grains: Vec::new(),
            relaxation: Relaxation::default(),
            flown: FlightStats::default(),
            flight_ms: [0.0; 6],
            flight_steps: [0; 3],
            timed: false,
            next_id: 1,
        }
    }

    pub fn refresh_palette(&mut self, palette: &Palette) {
        self.table = GranularTable::from_palette(palette);
    }

    pub(crate) fn grain_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    /// Launch a ballistic falling grain or lump.
    pub fn spawn_grain(&mut self, pos: DVec3, vel: DVec3, tick: u64, material: u8, count: u32, piece: u8) {
        self.spawn_cells(pos, vel, tick, material, count, piece, Vec::new(), 0);
    }

    /// A grain thrown by a blast (`granular.ts:throwGrain`): `n` cells of mean position `p` (their matters `ms`), its parent's
    /// velocity `parent_v`; from a blast at `center` of `force`, out of the hole radially and upward (0.9), toward the ground's free
    /// side (`free`, 0.4), with the blast's `noise` (0.3) and the grain's own jitter `j` (0.3, from `seed + n`), at
    /// min(8, √force 0.8) (0.6 + 0.4 |2 j|) m/s.
    #[allow(clippy::too_many_arguments)]
    pub fn throw_grain(
        &mut self,
        p: DVec3,
        parent_v: DVec3,
        ms: Vec<u8>,
        center: Option<DVec3>,
        force: f64,
        free: Option<DVec3>,
        noise: [f64; 3],
        seed: u32,
        piece: u8,
        tick: u64,
    ) {
        let n = ms.len().max(1) as u32;
        let v = thrown_velocity(p, parent_v, n, &GrainBlast { center, force, free, noise }, seed);
        let m = ms.first().copied().unwrap_or(0);
        self.spawn_cells(p, v, tick, m, n, piece, ms, 0);
    }

    /// A grain of `count` cells (their matters `matters`, or all `material`), fallen `fell` times already. Its cells are out of their
    /// volume: it flies even when `MAX_GRAINS` do (`spawn`, which reads the world, lays it at once).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_cells(&mut self, pos: DVec3, vel: DVec3, tick: u64, material: u8, count: u32, piece: u8, matters: Vec<u8>, fell: u8) {
        let id = self.grain_id();
        self.grains.push(Grain {
            id,
            p0: pos,
            v0: vel,
            t0: tick,
            pos,
            vel,
            material,
            count: count.max(1),
            piece,
            resting: false,
            matters,
            fell,
            ..Grain::default()
        });
    }

    /// The grains in flight as the page draws them (`Granular.segments`, the layout of [`DebrisField::pack_segments`]): each its
    /// parabola from its start and step, or where it rests waiting for its deposit; its palette entry; its edge in cm (a lump's,
    /// else the cube of its cells). They live until they land.
    pub fn pack_segments(&self, out: &mut Vec<f32>) {
        for g in &self.grains {
            // (`segment`: the edge of the cube of its cells, at most its piece's, 3 for a clump)
            let edge = js_round(js_cbrt(f64::from(g.count))).min(if g.piece > 0 { f64::from(g.piece) } else { 3.0 });
            let size = edge.max(1.0) as f32;
            let (p, v, t0) = if g.resting { (g.pos, DVec3::ZERO, g.t0) } else { (g.p0, g.v0, g.t0) };
            out.extend_from_slice(&[
                p.x as f32,
                p.y as f32,
                p.z as f32,
                t0 as f32,
                v.x as f32,
                v.y as f32,
                v.z as f32,
                if g.resting { 1.0 } else { 0.0 },
                1.0e9,
                g.material as f32,
                size,
                tinted(g.tint),
            ]);
        }
    }

}

/// A segment's colour (`particle.wgsl`): 0, its matter's; below 0, that of the light its matter gives too.
fn tinted(tint: u32) -> f32 {
    let colour = tint & !DustParticle::TINT_GLOWS;
    let c = if colour > 1 { colour as f32 } else { 0.0 };
    if colour == tint { c } else { -c }
}

/// Visual-only ballistic spall/dust particle (`debris-field.ts`).
#[derive(Debug, Clone, Copy)]
pub struct DustParticle {
    pub p0: Vec3,
    pub v0: Vec3,
    pub t0: u32,
    pub die: u32,
    pub material: u8,
    pub size: f32,
    pub rest: bool,
    /// The colour it shows where its matter's look is not it ([`Self::tint_of`], `tp_world::tints`; 0: not looked up, 1: its matter's).
    pub tint: u32,
}

impl DustParticle {
    /// With a colour in `tint`: the light its matter gives is of that colour too, as strong as the matter's.
    pub const TINT_GLOWS: u32 = 1 << 31;

    /// A colour as `tint` carries it: 2 and up (under 2²⁴, whole in an `f32`), its square roots in 255 levels.
    pub fn tint_of(color: [f64; 3]) -> u32 {
        let [r, g, b] = color.map(|v| (v.clamp(0.0, 1.0).sqrt() * 254.0).round() as u32);
        2 + r + 255 * (g + 255 * b)
    }

    /// Its segment for the card (`SEGMENT_FLOATS`), after those of `out`.
    pub fn pack(&self, out: &mut Vec<f32>) {
        out.extend_from_slice(&[
            self.p0.x,
            self.p0.y,
            self.p0.z,
            self.t0 as f32,
            self.v0.x,
            self.v0.y,
            self.v0.z,
            if self.rest { 1.0 } else { 0.0 },
            self.die as f32,
            self.material as f32,
            self.size,
            tinted(self.tint),
        ]);
    }
}

/// World-space visual spall & dust particle system (packed directly into GPU segments).
#[derive(Debug, Default, Clone)]
pub struct DebrisField {
    pub particles: Vec<DustParticle>,
    pub max_particles: usize,
    pub revision: u64,
}

impl DebrisField {
    pub fn new() -> Self {
        Self {
            particles: Vec::new(),
            max_particles: MAX_DEBRIS,
            revision: 0,
        }
    }

    /// `debris-field.ts:spawn`: particles at these world points (the centres of their cells) with their palette entries, away from
    /// `center` and toward the free side of the surface (`free`), `noise` one vector for the call, their parent's velocity
    /// (`inherit`) added, living `life_s`; `together`: one velocity for them all (a shape that flies as one). The oldest quarter
    /// goes (128 at most) when the field is nearly full.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        &mut self,
        entries: &[(DVec3, u8)],
        center: Option<DVec3>,
        force: f64,
        noise: DVec3,
        free: Option<DVec3>,
        size: f32,
        life_s: f64,
        tick: u32,
        inherit: DVec3,
        together: bool,
    ) {
        if self.particles.len() > self.max_particles.saturating_sub(32) {
            let drop_n = (self.particles.len() >> 2).min(128);
            self.particles.drain(0..drop_n);
        }
        let boost = (force.max(0.0).sqrt() * 0.8).min(8.0);
        let life = (life_s * 60.0).round() as u32;
        self.revision += 1;
        let mut first: Option<DVec3> = None;
        for &(p, m) in entries {
            if self.particles.len() >= self.max_particles {
                break;
            }
            let outward = first.unwrap_or_else(|| match center {
                Some(c) => ((p - c).normalize_or_zero() * 0.6 + free.unwrap_or(DVec3::ZERO) * 1.6 + noise).normalize_or_zero(),
                None => DVec3::ZERO,
            });
            if together {
                first = Some(outward);
            }
            let v0 = inherit + outward * (boost * (0.85 + noise.x.abs() * 0.3));
            self.particles.push(DustParticle {
                p0: Vec3::new(p.x as f32, p.y as f32, p.z as f32),
                v0: Vec3::new(v0.x as f32, v0.y as f32, v0.z as f32),
                t0: tick,
                die: tick.saturating_add(life),
                material: m.max(1),
                size,
                rest: false,
                tint: 0,
            });
        }
    }

    pub fn step(&mut self, tick: u32) {
        let before = self.particles.len();
        self.particles.retain(|p| tick < p.die);
        if self.particles.len() != before {
            self.revision += 1;
        }
    }

    /// Pack active dust segments (`SEGMENT_FLOATS = 12` floats per particle) for GPU upload.
    pub fn pack_segments(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.particles.len() * SEGMENT_FLOATS);
        self.particles.iter().for_each(|p| p.pack(&mut out));
        out
    }
}
