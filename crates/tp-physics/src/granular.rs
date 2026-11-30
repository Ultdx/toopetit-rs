//! Granular sand relaxation, cohesive crumbling, ballistic grains, and visual debris particles
//! (`granular.ts` + `debris-field.ts`, Phases 5, 14, 31, 33).
//!
//! Preserved invariants:
//! - **Invariant #8:** Granular relaxation uses an **8-voxel repose baseline** (`BASE = 8`) plus
//!   short-range cliffs (`D_1 >= 2`, `D_2 >= 3`, `D_4 >= 4`), treats static objects as obstacles,
//!   and deposits falling grains onto terrain, static objects, or dynamic rigid bodies.
//! - Deterministic budgets counted in checks/cells (never wall-clock milliseconds).
//! - Ballistic `DebrisField` particles (`SEGMENT = 12` floats/particle) for blast spall & dust.

use glam::{DVec3, IVec3, Vec3};
use rustc_hash::FxHashSet;
use tp_voxel::{Palette, SparseVolume};

use crate::static_matter::{ObjectId, StaticCursor, StaticMatter};
use tp_math::hypot3;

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

const GRAVITY: f64 = 9.81;
const DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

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
    /// True if relaxation moves this material (granular or crumbly).
    pub moves: [bool; 256],
}

impl GranularTable {
    pub fn from_palette(palette: &Palette) -> Self {
        let mut t = Self {
            repose: [0.0; 256],
            overhang: [0; 256],
            span: [0; 256],
            loose: std::array::from_fn(|i| i as u8),
            has_loose: [false; 256],
            piece: [0; 256],
            kept: std::array::from_fn(|i| i as u8),
            soft: [false; 256],
            moves: [false; 256],
        };
        for i in 0..palette.len().min(256) {
            let Some(m) = palette.material(i as u8) else { continue };
            if let Some(ref g) = m.granular {
                t.repose[i] = ((g.repose * std::f64::consts::PI) / 180.0).tan() as f32;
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
        t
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
#[derive(Debug, Clone)]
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
}

/// Deposit event produced when a falling grain impacts static or dynamic matter.
#[derive(Debug, Clone)]
pub struct GrainDeposit {
    pub world_pos: DVec3,
    pub material: u8,
    pub count: u32,
    pub piece: u8,
    /// Static or dynamic object hit (if any; `None` means terrain).
    pub target_object: Option<ObjectId>,
    /// Each cell's matter (`ms`; empty: all `material`) and its falls so far.
    pub matters: Vec<u8>,
    pub fell: u8,
}

/// Ballistic position and velocity `t` seconds after launch.
#[inline]
pub fn ballistic(p0: DVec3, v0: DVec3, t: f64) -> (DVec3, DVec3) {
    (
        DVec3::new(
            p0.x + v0.x * t,
            p0.y + v0.y * t - 0.5 * GRAVITY * t * t,
            p0.z + v0.z * t,
        ),
        DVec3::new(v0.x, v0.y - GRAVITY * t, v0.z),
    )
}

/// Granular relaxation & ballistic grain manager.
pub struct Granular {
    pub table: GranularTable,
    pub grains: Vec<Grain>,
    /// Active voxel cells queued for 8-voxel repose relaxation (keyed by `(object_id, x, y, z)`).
    active_cells: Vec<(Option<ObjectId>, IVec3)>,
    queued_set: FxHashSet<(Option<ObjectId>, i32, i32, i32)>,
    next_id: u32,
    pub stats_slid: u64,
    pub stats_poured: u64,
    pub stats_deposited: u64,
}

impl Granular {
    pub fn new(palette: &Palette) -> Self {
        Self {
            table: GranularTable::from_palette(palette),
            grains: Vec::new(),
            active_cells: Vec::new(),
            queued_set: FxHashSet::default(),
            next_id: 1,
            stats_slid: 0,
            stats_poured: 0,
            stats_deposited: 0,
        }
    }

    pub fn refresh_palette(&mut self, palette: &Palette) {
        self.table = GranularTable::from_palette(palette);
    }

    /// Queue cells around an edit for granular repose / crumble checking.
    pub fn wake_cell(&mut self, object: Option<ObjectId>, cell: IVec3) {
        for dz in -1..=1 {
            for dy in -1..=2 {
                for dx in -1..=1 {
                    let c = cell + IVec3::new(dx, dy, dz);
                    if self.queued_set.insert((object, c.x, c.y, c.z)) {
                        self.active_cells.push((object, c));
                    }
                }
            }
        }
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
        let mut v = parent_v;
        if let Some(c) = center {
            let (ox, oy, oz) = (p.x - c.x, (p.y - c.y).max(0.0), p.z - c.z);
            let l = match hypot3(ox, oy, oz) {
                l if l != 0.0 => l,
                _ => 1.0,
            };
            // (`>>> 0`: the product, exact in a double, taken modulo 2^32)
            let j = ((seed as u64 + n as u64).wrapping_mul(2_654_435_761) & 0xFFFF_FFFF) as f64 / 4_294_967_296.0 - 0.5;
            let boost = (force.max(0.0).sqrt() * 0.8).min(8.0);
            let f = free.unwrap_or(DVec3::ZERO);
            let dx = ox / l + f.x * 0.4 + noise[0] * 0.3 + j * 0.3;
            let dy = oy / l + 0.9 + f.y * 0.4 + noise[1] * 0.3 + j * 0.3;
            let dz = oz / l + f.z * 0.4 + noise[2] * 0.3 + j * 0.3;
            let speed = (boost * (0.6 + 0.4 * (j * 2.0).abs())) / match hypot3(dx, dy, dz) {
                h if h != 0.0 => h,
                _ => 1.0,
            };
            v += DVec3::new(dx * speed, dy * speed, dz * speed);
        }
        let m = ms.first().copied().unwrap_or(0);
        self.spawn_cells(p, v, tick, m, n, piece, ms, 0);
    }

    /// A grain of `count` cells (their matters `matters`, or all `material`), fallen `fell` times already.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_cells(&mut self, pos: DVec3, vel: DVec3, tick: u64, material: u8, count: u32, piece: u8, matters: Vec<u8>, fell: u8) {
        if self.grains.len() >= MAX_GRAINS {
            return;
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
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
        });
    }

    /// Relax queued granular cells inside a single [`SparseVolume`] (terrain or static object)
    /// using the 8-voxel repose baseline (`REPOSE_BASE = 8`) and short-range cliff checks.
    ///
    /// `obstacle_at(lx, ly, lz)` returns true if another static object blocks that cell.
    /// Cells that pour off steep drops (`> POUR_DROP`) or lose bottom support become falling
    /// [`Grain`]s launched in world coordinates via `to_world`.
    pub fn relax_volume<O, W>(
        &mut self,
        object: Option<ObjectId>,
        vol: &mut SparseVolume,
        tick: u64,
        budget: usize,
        mut obstacle_at: O,
        to_world: W,
    ) -> usize
    where
        O: FnMut(i32, i32, i32) -> bool,
        W: Fn(IVec3) -> DVec3,
    {
        let dims = vol.dims;
        let mut checked = 0usize;
        let mut moved = 0usize;

        // Partition out cells belonging to this volume up to `budget`.
        let mut work = Vec::new();
        let mut remain = Vec::new();
        for (oid, c) in self.active_cells.drain(..) {
            if oid == object && work.len() < budget {
                self.queued_set.remove(&(oid, c.x, c.y, c.z));
                work.push(c);
            } else {
                remain.push((oid, c));
            }
        }
        self.active_cells = remain;

        let mut rewake: Vec<IVec3> = Vec::new();

        for c in work {
            if checked >= budget {
                rewake.push(c);
                continue;
            }
            checked += 1;
            if c.x < 0 || c.y < 0 || c.z < 0 || c.x >= dims.x || c.y >= dims.y || c.z >= dims.z {
                continue;
            }
            let m = vol.get(c.x, c.y, c.z);
            if m == 0 || !self.table.is_granular(m) {
                continue;
            }
            // Only top grains (empty above) or unsupported grains move.
            let below_solid = c.y == 0
                || vol.get(c.x, c.y - 1, c.z) != 0
                || obstacle_at(c.x, c.y - 1, c.z);

            if !below_solid {
                // Unsupported grain -> pour straight down as a falling grain.
                vol.set(c.x, c.y, c.z, 0);
                self.spawn_grain(to_world(c), DVec3::ZERO, tick, m, 1, 0);
                self.stats_poured += 1;
                moved += 1;
                rewake.push(c);
                continue;
            }

            let above_empty = c.y + 1 >= dims.y
                || (vol.get(c.x, c.y + 1, c.z) == 0 && !obstacle_at(c.x, c.y + 1, c.z));
            if !above_empty {
                continue;
            }

            let tan_repose = self.table.repose[m as usize] as f64;
            let slope_8 = (REPOSE_BASE as f64) * tan_repose;

            // Check 4 cardinal directions over an 8-voxel baseline + short-range cliffs.
            let mut best_dir: Option<(i32, i32, i32, i32)> = None; // (dx, dz, drop_k, step_dist)
            for &(dx, dz) in &DIRS {
                // Side neighbor at current level must be clear.
                let nx1 = c.x + dx;
                let nz1 = c.z + dz;
                if nx1 < 0 || nz1 < 0 || nx1 >= dims.x || nz1 >= dims.z {
                    continue;
                }
                if vol.get(nx1, c.y, nz1) != 0 || obstacle_at(nx1, c.y, nz1) {
                    continue;
                }

                // Measure drop D_k at distances k = 1..=8.
                let mut drops = [0i32; 9];
                let mut slide_step = 0i32;
                let mut slide_drop = 0i32;
                for k in 1..=REPOSE_BASE {
                    let tx = c.x + dx * k;
                    let tz = c.z + dz * k;
                    if tx < 0 || tz < 0 || tx >= dims.x || tz >= dims.z {
                        drops[k as usize] = 0;
                        break;
                    }
                    if vol.get(tx, c.y, tz) != 0 || obstacle_at(tx, c.y, tz) {
                        drops[k as usize] = 0;
                        break;
                    }
                    let mut d = 0i32;
                    while d < MAX_DROP && c.y - 1 - d >= 0 {
                        if vol.get(tx, c.y - 1 - d, tz) != 0 || obstacle_at(tx, c.y - 1 - d, tz) {
                            break;
                        }
                        d += 1;
                    }
                    drops[k as usize] = d;
                    if slide_step == 0 && d >= 2 {
                        slide_step = k;
                        slide_drop = d;
                    }
                }

                let unstable = drops[1] >= 2
                    || drops[2] >= 3
                    || drops[4] >= 4
                    || (drops[8] as f64) > slope_8;
                if unstable && slide_step > 0 {
                    let score = drops[1].max(drops[8]);
                    if best_dir.is_none_or(|b| score > b.2) {
                        best_dir = Some((dx, dz, slide_drop, slide_step));
                    }
                }
            }

            if let Some((dx, dz, drop, step_k)) = best_dir {
                vol.set(c.x, c.y, c.z, 0);
                if drop > POUR_DROP {
                    let launch = IVec3::new(c.x + dx, c.y, c.z + dz);
                    self.spawn_grain(
                        to_world(launch),
                        DVec3::new((dx as f64) * 0.25, 0.0, (dz as f64) * 0.25),
                        tick,
                        m,
                        1,
                        0,
                    );
                    self.stats_poured += 1;
                } else {
                    let dst = IVec3::new(c.x + dx * step_k, c.y - drop, c.z + dz * step_k);
                    vol.set(dst.x, dst.y, dst.z, m);
                    self.stats_slid += 1;
                    rewake.push(dst);
                }
                moved += 1;
                rewake.push(c);
            }
        }

        for c in rewake {
            self.wake_cell(object, c);
        }
        moved
    }

    /// The grains in flight as the page draws them (`Granular.segments`, the layout of [`DebrisField::pack_segments`]): each its
    /// parabola from its start and step, or where it rests waiting for its deposit; its palette entry; its edge in cm (a lump's,
    /// else the cube of its cells). They live until they land.
    pub fn pack_segments(&self, out: &mut Vec<f32>) {
        for g in &self.grains {
            let size = if g.piece > 0 { g.piece as f32 } else { (g.count.max(1) as f32).cbrt().max(1.0) };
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
                0.0,
            ]);
        }
    }

    /// Advance all ballistic falling grains against [`StaticMatter`], returning deposit events
    /// (up to [`DEPOSIT_CELLS`] voxels deposited per step so large craters spread smoothly).
    pub fn step_grains(
        &mut self,
        dt: f64,
        tick: u64,
        kill_y: f64,
        statics: &StaticMatter,
    ) -> Vec<GrainDeposit> {
        let mut deposits = Vec::new();
        if self.grains.is_empty() {
            return deposits;
        }
        let mut deposited_cells = 0usize;
        let mut cur: StaticCursor<'_> = statics.cursor();
        let mut keep = Vec::with_capacity(self.grains.len());

        for mut g in self.grains.drain(..) {
            if g.resting {
                if deposited_cells < DEPOSIT_CELLS {
                    deposited_cells += g.count as usize;
                    self.stats_deposited += g.count as u64;
                    deposits.push(GrainDeposit {
                        world_pos: g.pos,
                        material: g.material,
                        count: g.count,
                        piece: g.piece,
                        target_object: None,
                        matters: std::mem::take(&mut g.matters),
                        fell: g.fell,
                    });
                } else {
                    keep.push(g);
                }
                continue;
            }

            let next_t = ((tick + 1).saturating_sub(g.t0) as f64) * dt;
            let (next_p, next_v) = ballistic(g.p0, g.v0, next_t);
            if next_p.y < kill_y {
                continue;
            }
            let seg = next_p - g.pos;
            let len = seg.length();
            if len > 1e-6 {
                let dir = seg / len;
                let lo = g.pos.min(next_p) - DVec3::splat(0.05);
                let hi = g.pos.max(next_p) + DVec3::splat(0.05);
                cur.prepare(lo, hi, true, |_| false, false);
                if let Some(hit) = cur.ray(g.pos, dir, len, true) {
                    let land_p = g.pos + dir * (hit.t - 0.005).max(0.0);
                    // (`granular.ts:fly`: a grain lands falling, on what is not a roof; else it bounces off, a fifth of its speed
                    // along the ground turned back, and of its rise too under a roof, and flies on from there)
                    let t_hit = (tick.saturating_sub(g.t0) as f64 + (hit.t / len).clamp(0.0, 1.0)) * dt;
                    let (_, v_hit) = ballistic(g.p0, g.v0, t_hit);
                    let roof = hit.normal.y < -0.5;
                    // (met where it already is, in matter that piled around it: it lands, its deposit rises out of it)
                    if (v_hit.y > 0.0 || roof) && hit.t > 0.005 {
                        g.p0 = land_p;
                        g.v0 = DVec3::new(-0.2 * v_hit.x, if roof { -0.2 * v_hit.y } else { v_hit.y }, -0.2 * v_hit.z);
                        g.t0 = tick + 1;
                        g.pos = land_p;
                        g.vel = g.v0;
                        keep.push(g);
                        continue;
                    }
                    if deposited_cells < DEPOSIT_CELLS {
                        deposited_cells += g.count as usize;
                        self.stats_deposited += g.count as u64;
                        deposits.push(GrainDeposit {
                            world_pos: land_p,
                            material: g.material,
                            count: g.count,
                            piece: g.piece,
                            // (a terrain column's hit names its column: the terrain's)
                            target_object: if hit.is_column { None } else { hit.object },
                            matters: std::mem::take(&mut g.matters),
                            fell: g.fell,
                        });
                    } else {
                        g.pos = land_p;
                        g.vel = DVec3::ZERO;
                        g.resting = true;
                        keep.push(g);
                    }
                    continue;
                }
            }
            g.pos = next_p;
            g.vel = next_v;
            keep.push(g);
        }
        self.grains = keep;
        deposits
    }

    /// Deposit `count` voxels of `material` into `vol` around local voxel `origin`, searching
    /// lowest and nearest empty cells first (`HEAP`). Returns number of voxels placed.
    pub fn deposit_into_volume(
        vol: &mut SparseVolume,
        origin: IVec3,
        material: u8,
        count: u32,
    ) -> u32 {
        let mut placed = 0u32;
        let dims = vol.dims;
        for dy in 0..8 {
            for r in 0..=3i32 {
                for dz in -r..=r {
                    for dx in -r..=r {
                        if dx.abs() != r && dz.abs() != r {
                            continue;
                        }
                        let p = origin + IVec3::new(dx, dy, dz);
                        if p.x < 0
                            || p.y < 0
                            || p.z < 0
                            || p.x >= dims.x
                            || p.y >= dims.y
                            || p.z >= dims.z
                        {
                            continue;
                        }
                        if vol.get(p.x, p.y, p.z) == 0 {
                            vol.set(p.x, p.y, p.z, material);
                            placed += 1;
                            if placed >= count {
                                return placed;
                            }
                        }
                    }
                }
            }
        }
        placed
    }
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
        for p in &self.particles {
            out.extend_from_slice(&[
                p.p0.x,
                p.p0.y,
                p.p0.z,
                p.t0 as f32,
                p.v0.x,
                p.v0.y,
                p.v0.z,
                if p.rest { 1.0 } else { 0.0 },
                p.die as f32,
                p.material as f32,
                p.size,
                0.0,
            ]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use glam::DQuat;
    use slotmap::SlotMap;
    use tp_voxel::BrickKey;
    use crate::static_matter::StaticObjectEntry;

    #[test]
    fn sand_pillar_relaxes_to_repose_angle_and_conserves_matter() {
        let palette = Palette::new();
        let sand = palette.material_index("sand").unwrap();
        let mut vol = SparseVolume::new(IVec3::new(32, 24, 32));
        // Build a 4x4 sand tower of height 10 on top of a stone floor at y = 0.
        for z in 0..32 {
            for x in 0..32 {
                vol.set(x, 0, z, 1);
            }
        }
        for y in 1..=10 {
            for z in 14..18 {
                for x in 14..18 {
                    vol.set(x, y, z, sand);
                }
            }
        }
        let initial_count = vol.solid_count;
        let mut granular = Granular::new(&palette);
        for y in 1..=10 {
            for z in 14..18 {
                for x in 14..18 {
                    granular.wake_cell(None, IVec3::new(x, y, z));
                }
            }
        }

        // Relax over 40 steps; any poured grains are immediately deposited back.
        for tick in 0..40u64 {
            granular.relax_volume(
                None,
                &mut vol,
                tick,
                2000,
                |_, _, _| false,
                |c| DVec3::new(c.x as f64 * 0.01, c.y as f64 * 0.01, c.z as f64 * 0.01),
            );
            for g in granular.grains.drain(..) {
                let c = IVec3::new(
                    (g.pos.x * 100.0).floor() as i32,
                    1,
                    (g.pos.z * 100.0).floor() as i32,
                );
                Granular::deposit_into_volume(&mut vol, c, g.material, g.count);
            }
        }
        // Top of the tower must have slumped down and widened!
        assert_eq!(vol.get(15, 10, 15), 0, "sand pillar top should slump");
        assert_eq!(vol.solid_count, initial_count, "sand relaxation must conserve voxels");
        assert!(granular.stats_slid + granular.stats_poured > 0);
    }

    #[test]
    fn ballistic_grain_hits_static_voxel_floor_and_deposits() {
        let palette = Palette::new();
        let sand = palette.material_index("sand").unwrap();
        let mut ids: SlotMap<ObjectId, ()> = SlotMap::with_key();
        let floor_id = ids.insert(());
        let mut floor_vol = SparseVolume::new(IVec3::new(64, 16, 64));
        for bz in 0..4u32 {
            for bx in 0..4u32 {
                floor_vol.set_uniform(BrickKey::new(bx, 0, bz), 1);
            }
        }
        let mut statics = StaticMatter::new(&palette);
        statics.set_objects(vec![StaticObjectEntry {
            id: floor_id,
            position: DVec3::new(0.0, -0.16, 0.0),
            inv_rotation: DQuat::IDENTITY,
            lo: DVec3::new(0.0, -0.16, 0.0),
            hi: DVec3::new(0.64, 0.0, 0.64),
            dims: [64, 16, 64],
            revision: 1,
            volume: Arc::new(floor_vol),
        }]);

        let mut granular = Granular::new(&palette);
        granular.spawn_grain(DVec3::new(0.32, 0.40, 0.32), DVec3::ZERO, 0, sand, 5, 0);
        let mut landed = Vec::new();
        for tick in 0..60u64 {
            landed.extend(granular.step_grains(1.0 / 60.0, tick, -10.0, &statics));
        }
        assert_eq!(landed.len(), 1);
        assert_eq!(landed[0].count, 5);
        assert_eq!(landed[0].target_object, Some(floor_id));
        assert!(landed[0].world_pos.y >= -0.02 && landed[0].world_pos.y <= 0.05);
    }
}
