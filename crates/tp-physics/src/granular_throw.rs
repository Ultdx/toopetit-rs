//! Matter leaving an object as grains (`granular.ts`: `pieceSide`, `scatter`, `clods`, `rubble`, `launch`, `throwGrain`): sand in clumps,
//! soil and grass in clods, a small piece of any matter as one grain carrying its cells. Pure: the grains in flight are a count, what is
//! thrown a list the caller spawns.

use glam::{DVec3, IVec3};
use rustc_hash::FxHashMap;
use tp_math::{hypot3, js_cbrt, js_round};

use crate::granular::{GranularTable, MAX_CLUMP, MAX_GRAINS};
use crate::plastic::ObjectFrame;

/// A cell of an object (its place in the object, its matter).
pub type Entry = (IVec3, u8);

/// Edge of the pieces an event of `n` cells breaks into (`pieceSide`; `base`: the matter's own): about 300 pieces at most, 8 at most.
pub fn piece_side(base: u8, n: usize) -> u8 {
    js_round(js_cbrt(n as f64 / 300.0)).max(f64::from(base)).min(8.0) as u8
}

/// A blast pushing grains out (`Blast`): its centre and force, the free side of what it hit, its noise.
#[derive(Debug, Clone, Copy, Default)]
pub struct GrainBlast {
    pub center: Option<DVec3>,
    pub force: f64,
    pub free: Option<DVec3>,
    pub noise: [f64; 3],
}

/// A grain to spawn: `n` cells of matter `m`, or each its own (`ms`, empty: all `m`); `piece`: the edge of a lump kept whole.
#[derive(Debug, Clone, PartialEq)]
pub struct Thrown {
    pub p: DVec3,
    pub v: DVec3,
    pub m: u8,
    pub n: u32,
    pub ms: Vec<u8>,
    pub piece: u8,
}

/// The object a grain leaves: its pose and velocity.
#[derive(Debug, Clone, Copy)]
pub struct GrainParent {
    pub frame: ObjectFrame,
    pub velocity: DVec3,
}

/// The velocity of a grain of `n` cells thrown from `p` (`throwGrain`): its parent's; from a blast, out of the hole radially and upwards
/// (0.9), toward the free side (0.4), with the blast's noise (0.3) and the grain's own jitter (0.3, from `seed + n`), at
/// min(8, √force 0.8) (0.6 + 0.4 |2 j|) m/s.
pub fn thrown_velocity(p: DVec3, parent: DVec3, n: u32, blast: &GrainBlast, seed: u32) -> DVec3 {
    let Some(c) = blast.center else { return parent };
    let (ox, oy, oz) = (p.x - c.x, (p.y - c.y).max(0.0), p.z - c.z);
    let l = match hypot3(ox, oy, oz) {
        l if l != 0.0 => l,
        _ => 1.0,
    };
    // (`>>> 0`: the product, exact in a double, taken modulo 2^32)
    let j = ((u64::from(seed) + u64::from(n)).wrapping_mul(2_654_435_761) & 0xFFFF_FFFF) as f64 / 4_294_967_296.0 - 0.5;
    let boost = (blast.force.max(0.0).sqrt() * 0.8).min(8.0);
    let (f, noise) = (blast.free.unwrap_or(DVec3::ZERO), blast.noise);
    let dx = ox / l + f.x * 0.4 + noise[0] * 0.3 + j * 0.3;
    let dy = oy / l + 0.9 + f.y * 0.4 + noise[1] * 0.3 + j * 0.3;
    let dz = oz / l + f.z * 0.4 + noise[2] * 0.3 + j * 0.3;
    let speed = (boost * (0.6 + 0.4 * (j * 2.0).abs())) / match hypot3(dx, dy, dz) {
        h if h != 0.0 => h,
        _ => 1.0,
    };
    parent + DVec3::new(dx * speed, dy * speed, dz * speed)
}

/// One grain for a group of cells (`launch`): from the mean of their centres, thrown by the blast. `mixed`: each cell keeps its matter.
fn launch(parent: &GrainParent, group: &[Entry], blast: &GrainBlast, seed: u32, mixed: bool, piece: u8) -> Thrown {
    let n = group.len();
    let (mut sx, mut sy, mut sz) = (0.0f64, 0.0f64, 0.0f64);
    for (c, _) in group {
        sx += f64::from(c.x) + 0.5;
        sy += f64::from(c.y) + 0.5;
        sz += f64::from(c.z) + 0.5;
    }
    let k = n as f64;
    let p = parent.frame.to_world(DVec3::new((sx / k) * 0.01, (sy / k) * 0.01, (sz / k) * 0.01));
    Thrown {
        p,
        v: thrown_velocity(p, parent.velocity, n as u32, blast, seed),
        m: group[0].1,
        n: n as u32,
        ms: if mixed { group.iter().map(|e| e.1).collect() } else { Vec::new() },
        piece,
    }
}

/// The granular cells among `entries` thrown as grains (`scatter`), in clumps when the grains in flight (`flying`) leave little room;
/// the others returned.
pub fn scatter(t: &GranularTable, flying: usize, parent: &GrainParent, entries: Vec<Entry>, blast: &GrainBlast, out: &mut Vec<Thrown>) -> Vec<Entry> {
    let (sand, rest): (Vec<Entry>, Vec<Entry>) = entries.into_iter().partition(|e| t.is_granular(e.1));
    let room = MAX_GRAINS.saturating_sub(flying).max(1);
    let n = sand.len().div_ceil(room).clamp(1, MAX_CLUMP as usize);
    for (i, group) in sand.chunks(n).enumerate() {
        out.push(launch(parent, group, blast, (i * n) as u32, false, 0));
    }
    rest
}

/// The soft cells among `entries` (soil, grass) thrown as clods (`clods`): pieces of `piece_side`, larger when the grains in flight leave
/// little room, each cell as the matter it is kept as; never a rigid body. The others returned; all of them when there are under 4 soft
/// ones, or no room.
pub fn clods(t: &GranularTable, flying: usize, parent: &GrainParent, entries: Vec<Entry>, blast: &GrainBlast, out: &mut Vec<Thrown>) -> Vec<Entry> {
    let soft = entries.iter().filter(|e| t.soft[e.1 as usize]).count();
    if soft < 4 {
        return entries;
    }
    let first = entries.iter().find(|e| t.soft[e.1 as usize]).map_or(0, |e| e.1);
    let mut side = piece_side(if t.piece[first as usize] > 0 { t.piece[first as usize] } else { 3 }, soft);
    let room = MAX_GRAINS.saturating_sub(flying);
    while side < 8 && soft as f64 / f64::from(side).powi(3) > room as f64 {
        side += 1;
    }
    let k = i32::from(side);
    // (in the order their first cell comes: a JS `Map`)
    let mut at: FxHashMap<IVec3, usize> = FxHashMap::default();
    let mut groups: Vec<Vec<Entry>> = Vec::new();
    for &(c, m) in entries.iter().filter(|e| t.soft[e.1 as usize]) {
        let b = IVec3::new(c.x.div_euclid(k), c.y.div_euclid(k), c.z.div_euclid(k));
        let i = *at.entry(b).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[i].push((c, t.kept[m as usize]));
    }
    if groups.len() > room {
        return entries;
    }
    for (i, g) in groups.iter().enumerate() {
        let mixed = g.iter().any(|e| e.1 != g[0].1);
        out.push(launch(parent, g, blast, i as u32, mixed, if g.len() > 1 { side } else { 0 }));
    }
    entries.into_iter().filter(|e| !t.soft[e.1 as usize]).collect()
}

/// A small piece of any matter as one grain carrying its cells (`rubble`); `None` when there is no room among the grains.
pub fn rubble(flying: usize, parent: &GrainParent, entries: &[Entry], blast: &GrainBlast) -> Option<Thrown> {
    (flying < MAX_GRAINS && !entries.is_empty()).then(|| launch(parent, entries, blast, entries.len() as u32, true, 0))
}
