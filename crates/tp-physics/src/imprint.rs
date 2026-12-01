//! Footprints and ruts (`imprint.ts`, phase 25): the ground pressed by a load sinks as terramechanics has it, Bekker's
//! pressure-sinkage `z = depth · (p / pressure)^(1/n)`, at most `max` (the `imprint` of a matter: snow, sand, soil, grass, gravel; rock
//! and the matters without one keep no mark). What a contact presses is written into the terrain's columns brick by brick, after the
//! step, and holds: neither the sand nor the snow slumps into a print (its walls and the 1 cm lugs of a sole stay). Snow pressed becomes
//! packed snow under the print, as thick as the mass kept asks (ρ₀ / (ρ₁ − ρ₀) times the sinkage), [`PACKED_CELLS`] at most. Sand and
//! soil pushed aside rise as a rim at the edges (`rim`). Only what a contact newly touches sinks (`from`: a wheel at rest does not sink
//! for ever); the work of compacting it is the rolling resistance (Bekker), which slows a vehicle in deep snow.
//!
//! The oracle's line for line ([`press_ground`] is its `pressGround`, [`GroundProbe`] its `GroundProbe`, [`Gait`] its `Gait`), against
//! its goldens (`tools/oracle/dump_prints.mjs`, `tests/prints_oracle.rs`). Not ported: its worker plumbing (`plan` mode,
//! `gatherPrints`, `pressTask`, `applyPrints`): the port presses in the step and returns the changes ([`PressOutcome`]) for the
//! world to write ([`write_print`]).

use glam::{DVec3, IVec3};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use tp_math::{fdlibm_pow, hypot2, js_atan2, js_cos, js_sin};
use tp_scene::models::gltf::js_round;
use tp_voxel::{BrickKey, Palette, SparseVolume, BRICK_CELLS};

/// Cells packed under a print at most (the top one shows the print and makes a second pass sink little; 4 wrote twice the bricks).
pub const PACKED_CELLS: i32 = 2;
/// A boot of 28 × 10.5 cm.
pub const SOLE_LENGTH: f64 = 0.28;
pub const SOLE_WIDTH: f64 = 0.105;

/// A matter's imprint as the stamps read it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImprintParams {
    pub depth: f64,
    pub pressure: f64,
    /// `1 / n`.
    pub power: f64,
    pub n: f64,
    pub max: f64,
    /// The entry pressed cells become (itself when none), and the cells packed per cell sunk (the mass kept).
    pub packed: u8,
    pub ratio: f64,
    pub rim: f64,
    /// The pressure under which it does not sink (Pa).
    pub yield_pressure: f64,
}

/// The imprints of a palette's entries (`PARAMS`, refilled when the palette grows) and the deepest sinkage of any (`DEEPEST`).
#[derive(Debug, Clone)]
pub struct ImprintTable {
    pub params: [Option<ImprintParams>; 256],
    pub deepest: f64,
}

/// A rolling wheel's contact ([`ImprintTable::wheel_contact`]): its sinkage (m), pressure (Pa) and length (m).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WheelContact {
    pub z: f64,
    pub p: f64,
    pub length: f64,
}

impl ImprintTable {
    pub fn from_palette(palette: &Palette) -> Self {
        let mut params = [None; 256];
        let mut deepest = 0.0f64;
        for m in 0..palette.len().min(256) {
            let Some(mat) = palette.material(m as u8) else { continue };
            let Some(ref s) = mat.imprint else { continue };
            let packed = s.packed.as_deref().and_then(|id| palette.material_index(id).ok()).unwrap_or(m as u8);
            let d0 = mat.density;
            let d1 = palette.material(packed).map_or(d0, |pm| pm.density);
            let max = s.max.unwrap_or(0.3);
            params[m] = Some(ImprintParams {
                depth: s.depth,
                pressure: s.pressure,
                n: s.n,
                power: 1.0 / s.n,
                max,
                packed,
                ratio: if d1 > d0 { (d0 / (d1 - d0)).min(4.0) } else { 0.0 },
                rim: s.rim.unwrap_or(0.0),
                yield_pressure: s.yield_pressure.unwrap_or(0.0),
            });
            deepest = deepest.max(max);
        }
        Self { params, deepest }
    }

    /// Sinkage (m) of entry `m`'s ground under pressure `p` (Pa): 0 for a matter that keeps no mark, or under its yield pressure.
    #[inline]
    pub fn sinkage(&self, m: u8, p: f64) -> f64 {
        match self.params[m as usize] {
            Some(q) if p > q.yield_pressure => q.max.min(q.depth * fdlibm_pow((p - q.yield_pressure) / q.pressure, q.power)),
            _ => 0.0,
        }
    }

    /// Work of compacting the ground over a width (m) to a sinkage `z` (m), per metre travelled (N): Bekker's compaction resistance.
    #[inline]
    pub fn compaction(&self, m: u8, z: f64, width: f64) -> f64 {
        match self.params[m as usize] {
            Some(q) if z > 0.0 => (width * q.pressure * q.depth * fdlibm_pow(z / q.depth, q.n + 1.0)) / (q.n + 1.0),
            _ => 0.0,
        }
    }

    #[inline]
    pub fn imprints(&self, m: u8) -> bool {
        self.params[m as usize].is_some()
    }

    /// A rolling wheel's sinkage (m) into entry `m`'s ground and its pressure (Pa): its contact lengthens as it sinks (the chord of its
    /// sunk arc, at least `least` m), found by a few iterations.
    pub fn wheel_contact(&self, m: u8, load: f64, radius: f64, width: f64, least: f64) -> WheelContact {
        let mut p = load / (least * width);
        let mut length = least;
        for _ in 0..4 {
            let z = self.sinkage(m, p);
            length = least.max(2.0 * (2.0 * radius * z - z * z).max(0.0).sqrt());
            p = load / (length * width);
        }
        WheelContact { z: self.sinkage(m, p), p, length }
    }
}

/// A sole's foot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FootSide {
    Left,
    Right,
}

/// A rectangle's tread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TreadKind {
    Tyre,
    Track,
}

/// A contact pressed into the ground: its centre (world m; the ground is looked for from 15 cm above `at.y` down), the heading of its
/// long axis (radians about y: along `[sin h, 0, cos h]`), its length and width (m) and the load on it (N).
#[derive(Debug, Clone, PartialEq)]
pub struct Stamp {
    pub at: DVec3,
    pub heading: f64,
    pub length: f64,
    pub width: f64,
    pub load: f64,
    /// A sole (a boot with its lugs), left or right; else a rectangle (a tyre, a track, a skid).
    pub foot: Option<FootSide>,
    /// A rolling wheel: its radius (its contact lengthens as it sinks).
    pub radius: Option<f64>,
    /// A rectangle's tread, and the distance it rolled (its pattern stays where it was laid on the ground).
    pub tread: Option<TreadKind>,
    pub rolled: Option<f64>,
    /// Swept: the centre of this contact's previous stamp and the length it pressed; the ground between them is pressed, not what it
    /// already pressed. A contact that moved less than a centimetre from it presses nothing (`stamped` false).
    pub from: Option<DVec3>,
    pub from_length: Option<f64>,
}

impl Stamp {
    /// A rectangle (a skid, a hull's corner): no sole, no wheel, no tread, not swept.
    pub fn rect(at: DVec3, heading: f64, length: f64, width: f64, load: f64) -> Self {
        Self { at, heading, length, width, load, foot: None, radius: None, tread: None, rolled: None, from: None, from_length: None }
    }
}

/// What a stamp did: the sinkage at its centre (m), the compaction resistance of its new ground (N), the ground's height there after
/// it (world m; `None`: no ground found), the cells it changed.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StampResult {
    pub sink: f64,
    pub resist: f64,
    pub ground: Option<f64>,
    pub cells: u32,
    /// The matter (entry) of the ground at its centre before it was pressed (0: none found).
    pub matter: u8,
    /// Whether it was pressed (a swept contact that moved less than a centimetre was not), and the length it pressed (m); how deep
    /// the fresh ground ahead of it sinks under it (m: what a wheel rests on there).
    pub stamped: bool,
    pub length: f64,
    pub ahead: f64,
}

/// A terrain column as the stamps and the probe read it: its volume, its corner in voxels from the terrain's origin, the cell under
/// which nothing is pressed (`floor`: a column of blocks keeps its bottom brick).
#[derive(Debug, Clone, Copy)]
pub struct PrintColumn<'a> {
    pub volume: &'a SparseVolume,
    pub offset: IVec3,
    pub floor: i32,
}

/// What the stamps and the probe need of the terrain (`ImprintGround`): its origin and its loaded columns by their index (64 voxels
/// across from its origin); its relief as generated where no column is loaded (the probe).
pub trait PrintGround {
    fn origin(&self) -> DVec3;
    fn column(&self, cx: i32, cz: i32) -> Option<PrintColumn<'_>>;
    /// The relief's height at (x, z) as generated (world m), where no column is loaded; `None` outside it.
    fn surface_at(&self, _x: f64, _z: f64) -> Option<f64> {
        None
    }
}

/// A sole of [`SOLE_LENGTH`] × [`SOLE_WIDTH`] (u from the heel to the toe, v across, metres; v > 0 outwards): 0 outside, else the share
/// of the sinkage (the heel deeper than the toe), negative in the grooves between the lugs.
pub fn sole(u: f64, v: f64) -> f64 {
    let heel = ((u + 0.095) / 0.047).powi(2) + (v / 0.04).powi(2) <= 1.0;
    let ball = ((u - 0.065) / 0.075).powi(2) + ((v - 0.006) / 0.052).powi(2) <= 1.0;
    // (the waist, narrower on the inner side: the arch)
    let waist = u > -0.1 && u < 0.03 && v > -0.026 && v < 0.038;
    if !heel && !ball && !waist {
        return 0.0;
    }
    let share = 1.08 - 0.32 * ((u + 0.14) / 0.28).clamp(0.0, 1.0);
    // Lugs: chevrons under the ball, bars under the heel, 1.5 cm of rubber for 1 cm of groove; the waist is smooth.
    let groove = if ball && u > -0.005 {
        (u * 100.0 + v.abs() * 60.0 + 100.0) % 2.5 < 1.0
    } else if heel && u < -0.06 {
        (u * 100.0 + 100.0) % 2.2 < 0.9
    } else {
        false
    };
    if groove { -share } else { share }
}

/// Treads of a rectangle at ground distance `s` along it and `v` across (m): whether the cell there is pressed less (a tyre's groove,
/// between a track's grousers). (JavaScript's `%`, the sign of the dividend: `((x % 5) + 5) % 5`.)
pub fn tread(kind: Option<TreadKind>, s: f64, v: f64) -> bool {
    match kind {
        Some(TreadKind::Tyre) => ((((s + v.abs() * 0.7) * 100.0) % 5.0) + 5.0) % 5.0 < 1.6,
        Some(TreadKind::Track) => (((s * 100.0) % 15.0) + 15.0) % 15.0 >= 3.0,
        None => false,
    }
}

/// The cells of a brick a press set: its column, its key, the cells' indices (in the order first set), their matters before and
/// after; `cells`, the whole brick as pressed (what the world writes).
#[derive(Debug, Clone)]
pub struct PrintChange {
    pub column: (i32, i32),
    pub key: BrickKey,
    pub idx: Vec<u16>,
    pub before: Vec<u8>,
    pub after: Vec<u8>,
    pub cells: Box<[u8; BRICK_CELLS]>,
}

/// What [`press_ground`] did: the cells changed, the bricks it would write, the box of each stamp that changed cells (its centre and
/// half side, world m: what the water reads again), and the changes, written by the caller ([`write_print`]).
#[derive(Debug, Clone, Default)]
pub struct PressOutcome {
    pub cells: u32,
    pub bricks: usize,
    pub boxes: Vec<(DVec3, f64)>,
    pub changes: Vec<PrintChange>,
}

/// A brick as the stamps of one call read it: this call's copy, the volume's cells, or a uniform matter (0: empty).
#[derive(Clone, Copy)]
enum Seen<'a> {
    Copy(usize),
    Cells(&'a [u8; BRICK_CELLS]),
    Uniform(u8),
}

struct Copied {
    column: (i32, i32),
    key: BrickKey,
    cells: Box<[u8; BRICK_CELLS]>,
    bits: [u32; 128],
    list: Vec<u16>,
}

/// Cells read and written by the stamps of one call (`Cells`): each brick touched copied once, with the indices of the cells set in
/// it (each once).
struct Cells<'a> {
    copies: Vec<Copied>,
    index: FxHashMap<((i32, i32), BrickKey), usize>,
    last: Option<((i32, i32), BrickKey, Seen<'a>)>,
}

impl<'a> Cells<'a> {
    fn new() -> Self {
        Self { copies: Vec::new(), index: FxHashMap::default(), last: None }
    }

    #[inline]
    fn look(&mut self, c: &PrintColumn<'a>, col: (i32, i32), k: BrickKey) -> Seen<'a> {
        if let Some((lc, lk, s)) = self.last {
            if lc == col && lk == k {
                return s;
            }
        }
        let s = if let Some(&i) = self.index.get(&(col, k)) {
            Seen::Copy(i)
        } else if let Some(b) = c.volume.bricks.get(&k) {
            Seen::Cells(&b.cells)
        } else {
            Seen::Uniform(c.volume.uniform_at(k))
        };
        self.last = Some((col, k, s));
        s
    }

    #[inline]
    fn get(&mut self, c: &PrintColumn<'a>, col: (i32, i32), x: i32, y: i32, z: i32) -> u8 {
        let i = ((x & 15) + 16 * ((y & 15) + 16 * (z & 15))) as usize;
        match self.look(c, col, BrickKey::new((x >> 4) as u32, (y >> 4) as u32, (z >> 4) as u32)) {
            Seen::Copy(j) => self.copies[j].cells[i],
            Seen::Cells(b) => b[i],
            Seen::Uniform(u) => u,
        }
    }

    fn set(&mut self, c: &PrintColumn<'a>, col: (i32, i32), x: i32, y: i32, z: i32, m: u8) {
        let k = BrickKey::new((x >> 4) as u32, (y >> 4) as u32, (z >> 4) as u32);
        let j = match self.look(c, col, k) {
            Seen::Copy(j) => j,
            _ => {
                // (its first cell set: the brick copied, written back at the end)
                let j = self.copies.len();
                self.copies.push(Copied { column: col, key: k, cells: c.volume.brick_data(k), bits: [0; 128], list: Vec::new() });
                self.index.insert((col, k), j);
                self.last = Some((col, k, Seen::Copy(j)));
                j
            }
        };
        let i = ((x & 15) + 16 * ((y & 15) + 16 * (z & 15))) as usize;
        let t = &mut self.copies[j];
        if t.bits[i >> 5] & (1 << (i & 31)) == 0 {
            t.bits[i >> 5] |= 1 << (i & 31);
            t.list.push(i as u16);
        }
        t.cells[i] = m;
    }

    /// Its changes: per brick, the indices of the cells set, their matters before and after.
    fn changes(self, ground: &impl PrintGround) -> Vec<PrintChange> {
        self.copies
            .into_iter()
            .map(|t| {
                let vol = ground.column(t.column.0, t.column.1).map(|c| c.volume);
                let was = vol.and_then(|v| v.bricks.get(&t.key));
                let u = vol.map_or(0, |v| v.uniform_at(t.key));
                let before = t.list.iter().map(|&i| was.map_or(u, |b| b.cells[i as usize])).collect();
                let after = t.list.iter().map(|&i| t.cells[i as usize]).collect();
                PrintChange { column: t.column, key: t.key, idx: t.list, before, after, cells: t.cells }
            })
            .collect()
    }
}

/// A column found by world voxel column, cached by its index (and the last one: the voxel columns of a stamp one after the other).
struct Columns<'a, G: PrintGround> {
    ground: &'a G,
    cache: FxHashMap<(i32, i32), Option<PrintColumn<'a>>>,
    last: Option<((i32, i32), Option<PrintColumn<'a>>)>,
}

impl<'a, G: PrintGround> Columns<'a, G> {
    #[inline]
    fn of(&mut self, x: i32, z: i32) -> ((i32, i32), Option<PrintColumn<'a>>) {
        let key = (x.div_euclid(64), z.div_euclid(64));
        if let Some((k, c)) = self.last {
            if k == key {
                return (k, c);
            }
        }
        let ground = self.ground;
        let c = *self.cache.entry(key).or_insert_with(|| ground.column(key.0, key.1));
        self.last = Some((key, c));
        (key, c)
    }
}

/// The top solid cell of world voxel column (x, z) from `y` down to `y - reach` (world voxels), `None` when none, and its column.
/// Started in the matter, the top is found upwards (32 cells at most): a column is looked for from just above where its ground should
/// be.
fn top<'a, G: PrintGround>(
    cols: &mut Columns<'a, G>,
    cells: &mut Cells<'a>,
    x: i32,
    z: i32,
    y: i32,
    reach: i32,
) -> Option<(i32, (i32, i32), PrintColumn<'a>)> {
    let (key, c) = cols.of(x, z);
    let c = c?;
    let d = c.volume.dims;
    let (lx, lz) = (x - c.offset.x, z - c.offset.z);
    if lx < 0 || lz < 0 || lx >= d.x || lz >= d.z {
        return None;
    }
    let ny = d.y;
    let mut ly = (ny - 1).min(y - c.offset.y);
    if ly >= 0 && cells.get(&c, key, lx, ly, lz) != 0 {
        let mut up = 0;
        while ly + 1 < ny && cells.get(&c, key, lx, ly + 1, lz) != 0 {
            up += 1;
            if up > 32 {
                return None;
            }
            ly += 1;
        }
        return Some((ly + c.offset.y, key, c));
    }
    // (brick by brick: an empty one skipped whole, a uniform one is its top, a detailed one's cells read in it, 16 apart)
    let end = 0.max(y - reach - c.offset.y);
    while ly >= end {
        let k = BrickKey::new((lx >> 4) as u32, (ly >> 4) as u32, (lz >> 4) as u32);
        let low = (ly & !15).max(end);
        let b: &[u8; BRICK_CELLS] = match cells.look(&c, key, k) {
            Seen::Uniform(u) => {
                if u != 0 {
                    return Some((ly + c.offset.y, key, c));
                }
                ly = (ly & !15) - 1;
                continue;
            }
            Seen::Cells(b) => b,
            Seen::Copy(j) => {
                let mut i = ((lx & 15) + 16 * (ly & 15) + 256 * (lz & 15)) as usize;
                while ly >= low {
                    if cells.copies[j].cells[i] != 0 {
                        return Some((ly + c.offset.y, key, c));
                    }
                    ly -= 1;
                    i = i.wrapping_sub(16);
                }
                continue;
            }
        };
        let mut i = ((lx & 15) + 16 * (ly & 15) + 256 * (lz & 15)) as usize;
        while ly >= low {
            if b[i] != 0 {
                return Some((ly + c.offset.y, key, c));
            }
            ly -= 1;
            i = i.wrapping_sub(16);
        }
    }
    None
}

#[inline]
fn vox(v: f64) -> i32 {
    v.floor() as i32
}

/// Press the stamps into the terrain's columns (loaded columns only: a stamp beyond them presses nothing). `results`, given, receives
/// one result per stamp. Returns the cells changed, the bricks to write, the box of each stamp that changed cells and the changes,
/// not written: [`write_print`] writes them (the oracle's `pressGround` in its `record` mode, then `writeBricks`).
pub fn press_ground<G: PrintGround>(table: &ImprintTable, ground: &G, stamps: &[Stamp], mut results: Option<&mut Vec<StampResult>>) -> PressOutcome {
    let params = &table.params;
    let o = ground.origin();
    let (gx0, gy0, gz0) = (o.x, o.y, o.z);
    let mut cols = Columns { ground, cache: FxHashMap::default(), last: None };
    let mut cells = Cells::new();
    let mut boxes: Vec<(DVec3, f64)> = Vec::new();
    let first_result = results.as_ref().map_or(0, |r| r.len());
    for s in stamps {
        let mut result = StampResult::default();
        let r = press_one(table, params, &mut cols, &mut cells, s, gx0, gy0, gz0, &mut result, &mut boxes);
        let _ = r;
        if let Some(out) = results.as_deref_mut() {
            out.push(result);
        }
    }
    // The ground under each contact as pressed (after all of them: a wheel behind another reads its rut): the highest of the 5 × 5
    // columns around its centre, what a wheel rests on.
    if let Some(out) = results.as_deref_mut() {
        for (i, s) in stamps.iter().enumerate() {
            let x0 = vox((s.at.x - gx0) * 100.0);
            let z0 = vox((s.at.z - gz0) * 100.0);
            let y0 = vox((s.at.y - gy0) * 100.0) + 15;
            let mut y: Option<i32> = None;
            for dz in -2..=2 {
                for dx in -2..=2 {
                    if let Some((t, _, _)) = top(&mut cols, &mut cells, x0 + dx, z0 + dz, y0, 60) {
                        y = Some(y.map_or(t, |a: i32| a.max(t)));
                    }
                }
            }
            out[first_result + i].ground = y.map(|y| gy0 + (y + 1) as f64 * 0.01);
        }
    }
    let changes = cells.changes(ground);
    let mut n = 0u32;
    for c in &changes {
        for j in 0..c.idx.len() {
            if c.before[j] != c.after[j] {
                n += 1;
            }
        }
    }
    PressOutcome { cells: n, bricks: changes.len(), boxes, changes }
}

#[allow(clippy::too_many_arguments)]
fn press_one<'a, G: PrintGround>(
    table: &ImprintTable,
    params: &[Option<ImprintParams>; 256],
    cols: &mut Columns<'a, G>,
    cells: &mut Cells<'a>,
    s: &Stamp,
    gx0: f64,
    gy0: f64,
    gz0: f64,
    result: &mut StampResult,
    boxes: &mut Vec<(DVec3, f64)>,
) -> Option<()> {
    // Voxels from the terrain's origin.
    let cx = vox((s.at.x - gx0) * 100.0);
    let cz = vox((s.at.z - gz0) * 100.0);
    let cy = vox((s.at.y - gy0) * 100.0);
    let (y0, k0, c0) = top(cols, cells, cx, cz, cy + 15, 60)?;
    let m0 = cells.get(&c0, k0, cx - c0.offset.x, y0 - c0.offset.y, cz - c0.offset.z);
    result.matter = m0;
    // The pressure on each matter met: the load on the contact's area; a wheel's contact lengthens as it sinks (the chord of its sunk
    // arc), so its pressure is found per matter.
    let area = if s.foot.is_some() { 0.78 * s.length * s.width } else { s.length * s.width };
    let mut contacts: Vec<(u8, WheelContact)> = Vec::with_capacity(4);
    let mut contact = |m: u8| -> WheelContact {
        if let Some(&(_, c)) = contacts.iter().find(|(k, _)| *k == m) {
            return c;
        }
        let c = match s.radius {
            Some(r) => table.wheel_contact(m, s.load, r, s.width, s.length),
            None => {
                let p = s.load / area;
                WheelContact { p, length: s.length, z: table.sinkage(m, p) }
            }
        };
        contacts.push((m, c));
        c
    };
    // The ground just ahead of it (what it rolls onto: the matter it presses when it moves).
    let ax = vox((s.at.x + js_sin(s.heading) * (s.length / 2.0 + 0.03) - gx0) * 100.0);
    let az = vox((s.at.z + js_cos(s.heading) * (s.length / 2.0 + 0.03) - gz0) * 100.0);
    let ahead = match top(cols, cells, ax, az, cy + 15, 60) {
        Some((ya, ka, ca)) => cells.get(&ca, ka, ax - ca.offset.x, ya - ca.offset.y, az - ca.offset.z),
        None => 0,
    };
    let fresh = if params[ahead as usize].is_some() { ahead } else { m0 };
    let fresh_q = params[fresh as usize]?;
    let length = contact(m0).length.max(contact(fresh).length);
    result.ahead = contact(fresh).z;
    // The ground under the contact on its way from its previous stamp to now that was not under that stamp, in the frame of its heading
    // (u along it, v across) from the previous stamp's centre.
    let h = s.heading;
    let fx = js_sin(h);
    let fz = js_cos(h);
    let travel = s.from.map_or(0.0, |f| hypot2(s.at.x - f.x, s.at.z - f.z));
    let from = s.from.filter(|_| travel >= 0.01);
    // (the previous stamp's half length: what it pressed around its centre)
    let before = s.from_length.unwrap_or(length) / 2.0;
    let half = length / 2.0;
    let half_w = s.width / 2.0;
    let (ox, oz) = from.map_or((s.at.x, s.at.z), |f| (f.x, f.z));
    // (the previous stamp's height in voxels)
    let fy = from.map_or(cy, |f| vox((f.y - gy0) * 100.0));
    // (the contact's centre now in that frame)
    let cu = from.map_or(0.0, |f| (s.at.x - f.x) * fx + (s.at.z - f.z) * fz);
    let cv = from.map_or(0.0, |f| (s.at.x - f.x) * fz - (s.at.z - f.z) * fx);
    // (the sweep's extent in that frame)
    let slo = cu.min(0.0) - half;
    let shi = cu.max(0.0) + half;
    let vlo = cv.min(0.0) - half_w;
    let vhi = cv.max(0.0) + half_w;
    // Its box in voxels: the ground newly swept and the rim's margin around it.
    let along = from.is_some() && cv.abs() <= 0.01;
    let ulo = if along && slo >= -before { slo.max(before) } else { slo };
    let uhi = if along && shi <= before { shi.min(-before) } else { shi };
    let um = (ulo + uhi) / 2.0;
    let uh = 0f64.max((uhi - ulo) / 2.0);
    let vm = (vlo + vhi) / 2.0;
    let vh = (vhi - vlo) / 2.0;
    let bx = ox + fx * um + fz * vm;
    let bz = oz + fz * um - fx * vm;
    let ex = fx.abs() * uh + fz.abs() * vh + 0.04;
    let ez = fz.abs() * uh + fx.abs() * vh + 0.04;
    let x0 = vox((bx - ex - gx0) * 100.0);
    let x1 = vox((bx + ex - gx0) * 100.0);
    let z0b = vox((bz - ez - gz0) * 100.0);
    let z1 = vox((bz + ez - gz0) * 100.0);
    // (a contact that did not move presses nothing new: a wheel at rest does not sink for ever)
    if s.from.is_some() && from.is_none() {
        return None;
    }
    // The contact's height where it passed over a point u along the heading (voxels).
    let height_at = |u: f64| -> i32 {
        if from.is_some() && cu.abs() > 1e-6 {
            js_round(fy as f64 + (cy - fy) as f64 * (u / cu).max(0.0).min(1.0)) as i32
        } else {
            cy
        }
    };
    // Whether (u, v) was under the contact somewhere on its way (an instant t of [0, 1] where both its axes cover it).
    let swept = |u: f64, v: f64| -> bool {
        let (mut t0, mut t1) = (0.0f64, 1.0f64);
        if cu.abs() > 1e-9 {
            let a = (u - half) / cu;
            let b = (u + half) / cu;
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        } else if u.abs() > half {
            return false;
        }
        if cv.abs() > 1e-9 {
            let a = (v - half_w) / cv;
            let b = (v + half_w) / cv;
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        } else if v.abs() > half_w {
            return false;
        }
        t0 <= t1
    };
    result.stamped = true;
    result.length = length;
    // Sinkage by matter for this pressure (cells), computed once per matter met.
    let mut sink_of: Vec<(u8, f64)> = Vec::with_capacity(4);
    let rim = fresh_q.rim;
    let w = (x1 - x0 + 1) as usize;
    let hgt = (z1 - z0b + 1) as usize;
    let mut pressed: Option<Vec<u8>> = (rim > 0.0).then(|| vec![0u8; w * hgt]);
    let mut moved = 0.0f64;
    let mut new_cells = 0u32;
    let mut columns_pressed = 0u32;
    let (mut sink_m, mut sink_k) = (-1i32, 0.0f64);
    let fresh_z = contact(fresh).z;
    for z in z0b..=z1 {
        for x in x0..=x1 {
            let wx = gx0 + (x as f64 + 0.5) * 0.01 - ox;
            let wz = gz0 + (z as f64 + 0.5) * 0.01 - oz;
            // u along the motion (or the heading), v across.
            let share: f64;
            let mut delta = 0i32;
            let loose: bool;
            let mut r = cy;
            if let Some(foot) = s.foot {
                let u = wx * fx + wz * fz;
                let v = (wx * fz - wz * fx) * if foot == FootSide::Right { -1.0 } else { 1.0 };
                let f = sole((u * SOLE_LENGTH) / s.length, (v * SOLE_WIDTH) / s.width);
                if f == 0.0 {
                    continue;
                }
                share = f.abs();
                if f < 0.0 {
                    delta = -1;
                }
                loose = f < 0.0;
            } else {
                let u = wx * fx + wz * fz;
                let v = wx * fz - wz * fx;
                if !swept(u, v) {
                    continue;
                }
                r = height_at(u);
                // (pressed by the previous stamp already; a centimetre wider)
                if from.is_some() && u.abs() <= before && v.abs() <= half_w + 0.01 {
                    continue;
                }
                // A wheel's first stamp: the arc of its rim, deepest under its centre and nothing at the ends of its chord; swept, the
                // ground ahead of it is pressed whole.
                let mut sh = 1.0;
                if from.is_none() {
                    if let Some(rr) = s.radius {
                        let zz = fresh_z.max(1e-3);
                        let uc = rr.min((u - cu).abs());
                        sh = (zz - (rr - (rr * rr - uc * uc).sqrt())) / zz;
                        if sh <= 0.0 {
                            continue;
                        }
                    }
                }
                share = sh;
                loose = tread(s.tread, s.rolled.unwrap_or(0.0) - cu + u, v - cv);
            }
            // This column's ground: its top near the contact's, its matter's sinkage.
            let Some((y, key, c)) = top(cols, cells, x, z, r + 8, 60) else { continue };
            let (lx, lz) = (x - c.offset.x, z - c.offset.z);
            let m = cells.get(&c, key, lx, y - c.offset.y, lz);
            let Some(q) = params[m as usize] else { continue };
            // (the last matter's sinkage kept)
            let k = if m as i32 == sink_m {
                sink_k
            } else if let Some(&(_, k)) = sink_of.iter().find(|(a, _)| *a == m) {
                k
            } else {
                let k = contact(m).z * 100.0;
                sink_of.push((m, k));
                k
            };
            sink_m = m as i32;
            sink_k = k;
            let n = js_round(k * share) as i32 + delta;
            if n < 1 {
                continue;
            }
            // Pressed down: cells of matters that sink, from the top; then packed under the print (cells of the same matter).
            let mut ly = y - c.offset.y;
            let mut sunk = 0i32;
            let floor = c.floor;
            // (into a matter under it as far as its own sinkage goes: snow over soil stops at the soil)
            while sunk < n && ly >= floor {
                let under = cells.get(&c, key, lx, ly, lz);
                if params[under as usize].is_none() || (under != m && contact(under).z * 100.0 * share <= sunk as f64) {
                    break;
                }
                cells.set(&c, key, lx, ly, lz, 0);
                sunk += 1;
                ly -= 1;
            }
            if sunk == 0 {
                continue;
            }
            new_cells += sunk as u32;
            columns_pressed += 1;
            // (under a groove of the tread the top cell is pressed less: it stays as it was)
            if loose && ly >= floor && cells.get(&c, key, lx, ly, lz) == m {
                ly -= 1;
            }
            // (PACKED_CELLS at most: what the next pass reads under it)
            let packs = if q.packed != m { PACKED_CELLS.min(js_round(sunk as f64 * q.ratio) as i32) } else { 0 };
            let mut i = 0;
            while i < packs && ly >= floor && cells.get(&c, key, lx, ly, lz) == m {
                cells.set(&c, key, lx, ly, lz, q.packed);
                i += 1;
                ly -= 1;
            }
            // (the cell under the print shows it packed even when the ratio rounds to nothing)
            if packs == 0 && !loose && q.packed != m && ly >= floor && cells.get(&c, key, lx, ly, lz) == m {
                cells.set(&c, key, lx, ly, lz, q.packed);
            }
            if let Some(p) = pressed.as_mut() {
                p[(x - x0) as usize + w * (z - z0b) as usize] = 1;
                moved += sunk as f64 * q.rim;
            }
        }
    }
    result.cells = new_cells;
    // Its mean sinkage, and the compaction resistance of the ground newly pressed (a stamp that pressed nothing new resists nothing).
    if columns_pressed > 0 {
        result.sink = new_cells as f64 / columns_pressed as f64 / 100.0;
        result.resist = table.compaction(fresh, result.sink, s.width);
    }
    // The rim: what was pushed aside, on the columns within 2 cells of the print (beside a swept contact: on its sides only).
    if let Some(pressed) = pressed.as_ref().filter(|_| moved >= 1.0) {
        let mut ring: Vec<(i32, i32, i32)> = Vec::new();
        // (the columns within 2 cells of the print: the print dilated along x, then along z)
        let mut across = vec![0u8; w * hgt];
        let mut near = vec![0u8; w * hgt];
        for b in 0..hgt as i32 {
            let mut count = 0;
            for a in -2..w as i32 {
                if a + 2 < w as i32 && pressed[(a + 2) as usize + w * b as usize] == 1 {
                    count += 1;
                }
                if a - 3 >= 0 && pressed[(a - 3) as usize + w * b as usize] == 1 {
                    count -= 1;
                }
                if a >= 0 {
                    across[a as usize + w * b as usize] = (count > 0) as u8;
                }
            }
        }
        for a in 0..w as i32 {
            let mut count = 0;
            for b in -2..hgt as i32 {
                if b + 2 < hgt as i32 && across[a as usize + w * (b + 2) as usize] != 0 {
                    count += 1;
                }
                if b - 3 >= 0 && across[a as usize + w * (b - 3) as usize] != 0 {
                    count -= 1;
                }
                if b >= 0 {
                    near[a as usize + w * b as usize] = (count > 0) as u8;
                }
            }
        }
        for z in z0b..=z1 {
            for x in x0..=x1 {
                let at = (x - x0) as usize + w * (z - z0b) as usize;
                if pressed[at] != 0 || near[at] == 0 {
                    continue;
                }
                let mut r = cy;
                if s.foot.is_none() {
                    let wx = gx0 + (x as f64 + 0.5) * 0.01 - ox;
                    let wz = gz0 + (z as f64 + 0.5) * 0.01 - oz;
                    let u = wx * fx + wz * fz;
                    let v = wx * fz - wz * fx;
                    // (beside the sweep along its length, not beside its previous stamp: that one's rim is there)
                    if u < slo || u > shi || swept(u, v) || (from.is_some() && u.abs() <= before) {
                        continue;
                    }
                    r = height_at(u);
                }
                ring.push((x, z, r));
            }
        }
        let each = moved / ring.len() as f64;
        let mut carry = 0.0f64;
        for &(x, z, r) in &ring {
            carry += each;
            let add = 3.0f64.min(carry.floor());
            if add == 0.0 {
                continue;
            }
            carry -= add;
            let Some((y, key, c)) = top(cols, cells, x, z, r + 8, 60) else { continue };
            let (lx, lz) = (x - c.offset.x, z - c.offset.z);
            let m = cells.get(&c, key, lx, y - c.offset.y, lz);
            if params[m as usize].is_none() {
                continue;
            }
            let mut k = 1;
            while k as f64 <= add && y + k - c.offset.y < c.volume.dims.y {
                if cells.get(&c, key, lx, y + k - c.offset.y, lz) == 0 {
                    cells.set(&c, key, lx, y + k - c.offset.y, lz, m);
                }
                k += 1;
            }
        }
    }
    // (the ground it changed, its box and the rim's margin: the water reads it again)
    if new_cells > 0 || moved >= 1.0 {
        boxes.push((
            DVec3::new(gx0 + ((x0 + x1 + 1) as f64 / 2.0) * 0.01, s.at.y, gz0 + ((z0b + z1 + 1) as f64 / 2.0) * 0.01),
            ((x1 - x0 + 1).max(z1 - z0b + 1)) as f64 * 0.005 + 0.02,
        ));
    }
    Some(())
}

/// A change of a press written into its volume (`writeBricks`, holding): the brick replaced by its pressed cells. Returns the cells
/// that changed (0: nothing written).
pub fn write_print(change: &PrintChange, volume: &mut SparseVolume) -> u32 {
    let was = volume.brick_data(change.key);
    let changed = change.idx.iter().filter(|&&i| was[i as usize] != change.cells[i as usize]).count() as u32;
    if changed > 0 {
        volume.replace_brick_cells(change.key, change.cells.clone(), None);
    }
    changed
}

/// The ground under a point, read in the terrain's voxels (phase 25: a wheel's support), always current. [`Self::height`] gives the
/// top of the highest solid cell of the world voxel column under (x, z) at or below y, within `reach` m (`None` without a loaded column
/// or matter there; where no column is loaded, the relief as generated); [`Self::matter`] is then that cell's entry.
#[derive(Debug, Clone, Default)]
pub struct GroundProbe {
    pub matter: u8,
}

impl GroundProbe {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn height(&mut self, ground: &impl PrintGround, x: f64, y: f64, z: f64, reach: f64) -> Option<f64> {
        let o = ground.origin();
        let (gx0, gy0, gz0) = (o.x, o.y, o.z);
        let vx = vox((x - gx0) * 100.0);
        let vz = vox((z - gz0) * 100.0);
        // (no column loaded there yet: the relief as generated, a vehicle outrunning the streaming keeps its ground; started under it,
        // y, as a loaded column's first cell)
        let Some(c) = ground.column(vx.div_euclid(64), vz.div_euclid(64)) else {
            self.matter = 0;
            return ground.surface_at(x, z).filter(|&h| h >= y - reach).map(|h| h.min(y));
        };
        let v = c.volume;
        let (nx, ny, nz) = (v.dims.x, v.dims.y, v.dims.z);
        let (lx, lz) = (vx - c.offset.x, vz - c.offset.z);
        if lx < 0 || lz < 0 || lx >= nx || lz >= nz {
            return None;
        }
        let top = vox((y - gy0) * 100.0) - c.offset.y;
        let end = 0.max(top - (reach * 100.0).ceil() as i32);
        let (bx, bz) = (lx >> 4, lz >> 4);
        // (brick by brick: an empty brick skipped whole, a uniform one is its top, a detailed one's cells read in it, 16 apart)
        let mut ly = (ny - 1).min(top);
        while ly >= end {
            let by = ly >> 4;
            let low = ly & !15;
            let key = BrickKey::new(bx as u32, by as u32, bz as u32);
            let Some(b) = v.bricks.get(&key) else {
                let u = v.uniform_at(key);
                if u != 0 {
                    self.matter = u;
                    return Some(gy0 + (ly + c.offset.y + 1) as f64 * 0.01);
                }
                ly = low - 1;
                continue;
            };
            let mut i = ((lx & 15) + 16 * (ly & 15) + 256 * (lz & 15)) as usize;
            while ly >= low && ly >= end {
                let m = b.cells[i];
                if m != 0 {
                    self.matter = m;
                    return Some(gy0 + (ly + c.offset.y + 1) as f64 * 0.01);
                }
                ly -= 1;
                i = i.wrapping_sub(16);
            }
        }
        None
    }

    /// The ground's height between the four voxel columns around (x, z) (bilinear: what a tyre rolls on, never a step of a centimetre
    /// at each column); [`Self::matter`] of the nearest. `None` without any of them.
    pub fn smooth(&mut self, ground: &impl PrintGround, x: f64, y: f64, z: f64, reach: f64) -> Option<f64> {
        let o = ground.origin();
        let (gx0, gz0) = (o.x, o.z);
        let fx = (x - gx0) * 100.0 - 0.5;
        let fz = (z - gz0) * 100.0 - 0.5;
        let ix = fx.floor();
        let iz = fz.floor();
        let tx = fx - ix;
        let tz = fz - iz;
        let (mut sum, mut weight, mut best, mut matter) = (0.0, 0.0, -1.0, 0u8);
        for k in 0..4 {
            let (dx, dz) = ((k & 1) as f64, (k >> 1) as f64);
            let Some(h) = self.height(ground, gx0 + (ix + dx + 0.5) * 0.01, y, gz0 + (iz + dz + 0.5) * 0.01, reach) else {
                continue;
            };
            let w = (if dx != 0.0 { tx } else { 1.0 - tx }) * (if dz != 0.0 { tz } else { 1.0 - tz });
            sum += h * w;
            weight += w;
            if w > best {
                best = w;
                matter = self.matter;
            }
        }
        self.matter = matter;
        (weight > 1e-9).then(|| sum / weight)
    }
}

/// A walker's footfalls (phase 25): a sole every half stride walked on the ground, the left foot then the right one, beside the line of
/// the body; a stride lengthens with the speed, and the load on a foot with it (a run presses harder than a walk). Landing from a jump
/// presses both feet.
#[derive(Debug, Clone)]
pub struct Gait {
    pub mass: f64,
    pub walked: f64,
    pub right: bool,
    /// Seconds off the ground (a landing after more than a fifth of a second presses both feet).
    pub air: f64,
    pub heading: f64,
}

impl Default for Gait {
    fn default() -> Self {
        Self::new(75.0)
    }
}

impl Gait {
    pub fn new(mass: f64) -> Self {
        // (the first print comes after a few steps: half a stride)
        Self { mass, walked: 0.35, right: true, air: 0.0, heading: 0.0 }
    }

    /// One step of `dt` s from the feet `from` to `to` (world m), on the ground or not: its footfalls pushed into `out`.
    pub fn step(&mut self, from: DVec3, to: DVec3, grounded: bool, dt: f64, out: &mut Vec<Stamp>) {
        let dx = to.x - from.x;
        let dz = to.z - from.z;
        let d = hypot2(dx, dz);
        let v = d / dt;
        if !grounded {
            self.air += dt;
            return;
        }
        if d > 1e-5 {
            self.heading = js_atan2(dx, dz);
        }
        let h = self.heading;
        let side = |k: f64| DVec3::new(to.x - js_cos(h) * 0.1 * k, to.y, to.z + js_sin(h) * 0.1 * k);
        let g = self.mass * 9.81;
        let sole = |at: DVec3, load: f64, foot: FootSide| Stamp {
            foot: Some(foot),
            ..Stamp::rect(at, h, SOLE_LENGTH, SOLE_WIDTH, load)
        };
        let landed = self.air > 0.2;
        self.air = 0.0;
        if landed {
            out.push(sole(side(1.0), 1.6 * g, FootSide::Right));
            out.push(sole(side(-1.0), 1.6 * g, FootSide::Left));
            self.walked = 0.0;
            return;
        }
        if d < 1e-5 {
            return;
        }
        self.walked += d;
        let stride = 1.3f64.min(0.55f64.max(0.45 + 0.18 * v));
        if self.walked < stride {
            return;
        }
        self.walked -= stride;
        let k = if self.right { 1.0 } else { -1.0 };
        out.push(sole(side(k), g * 2.6f64.min(1.15 + 0.3 * v), if self.right { FootSide::Right } else { FootSide::Left }));
        self.right = !self.right;
    }
}

/// A volume of terrain cells as a [`PrintGround`] of one column (its corner at `origin`): what the benches press.
pub struct OneColumn<'a> {
    pub volume: &'a SparseVolume,
    pub origin: DVec3,
    pub floor: i32,
}

impl PrintGround for OneColumn<'_> {
    fn origin(&self) -> DVec3 {
        self.origin
    }
    fn column(&self, cx: i32, cz: i32) -> Option<PrintColumn<'_>> {
        // (one column, however wide: every index past its corner is it)
        let d = self.volume.dims;
        let (nx, nz) = ((d.x + 63) / 64, (d.z + 63) / 64);
        (cx >= 0 && cz >= 0 && cx < nx && cz < nz).then_some(PrintColumn { volume: self.volume, offset: IVec3::ZERO, floor: self.floor })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_boot_sinks_into_snow_and_packs_it_under_the_print() {
        let palette = Palette::new();
        let snow = palette.material_index("snow").unwrap();
        let packed = palette.material_index("packed-snow").unwrap();
        let stone = palette.material_index("stone").unwrap();
        let table = ImprintTable::from_palette(&palette);
        assert!(table.sinkage(snow, 30_000.0) > 0.02);
        assert_eq!(table.sinkage(stone, 100_000.0), 0.0);
        let mut vol = SparseVolume::new(IVec3::new(64, 32, 64));
        for bz in 0..4u32 {
            for bx in 0..4u32 {
                vol.set_uniform(BrickKey::new(bx, 0, bz), snow);
            }
        }
        let stamp = Stamp { foot: Some(FootSide::Right), ..Stamp::rect(DVec3::new(0.32, 0.16, 0.32), 0.0, SOLE_LENGTH, SOLE_WIDTH, 900.0) };
        let mut results = Vec::new();
        let out = press_ground(&table, &OneColumn { volume: &vol, origin: DVec3::ZERO, floor: 0 }, &[stamp], Some(&mut results));
        assert!(results[0].stamped && results[0].cells > 20 && results[0].sink > 0.01, "{:?}", results[0]);
        let n: u32 = out.changes.iter().map(|c| write_print(c, &mut vol)).sum();
        assert_eq!(n, out.cells);
        assert!((0..16).any(|y| vol.get(32, y, 32) == packed), "snow under a footprint packed");
    }
}
