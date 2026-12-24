//! Resting objects and their supports (`voxel-world.ts`: `checkSupports`, `supported`, `supportsUnder`, `supportUnder`): an object
//! placed on the terrain or on another object (`restsOn`) keeps a footprint, the lowest cell of each of its columns of voxels within
//! five bricks of its lowest one, each held while the matter of its support is just under it (unknown ground, a column not loaded,
//! holds). After an edit takes matter from a support, only the footprint's cells inside the edited region are read again; an object
//! whose footprint holds nothing any more falls (a rigid body), and what rests on it is checked in turn.

use glam::{DQuat, DVec3, IVec3};
use slotmap::Key;
use tp_physics::ObjectId;
use tp_voxel::{BrickKey, SparseVolume};

use crate::object::Mode;
use crate::world::VoxelWorld;

/// What a resting object stands on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestsOn {
    Terrain,
    Object(ObjectId),
}

/// The world box (m) of matter taken from a support (`SupportRegion`).
#[derive(Debug, Clone, Copy)]
pub struct SupportRegion {
    pub support: RestsOn,
    pub lo: DVec3,
    pub hi: DVec3,
}

/// A resting object's footprint (`o.footprint`): its cells' world points just under them, whether each is held, its column and lowest
/// voxel (`at`), how many are held, the dimensions it was made for.
#[derive(Debug, Clone, Default)]
pub struct Footing {
    pub cells: Vec<DVec3>,
    pub held: Vec<bool>,
    pub at: Vec<(i32, i32)>,
    pub count: usize,
    pub key: IVec3,
    /// Told by what its body touched, not by its lowest cells: it can't be made again, a save keeps it.
    pub touched: bool,
}

/// How far from an object taken away a body asleep is woken (m).
const BESIDE: f64 = 0.05;

/// Columns of a footprint past which it takes one column in `S` a side (`FOOT_CELLS`).
const FOOT_CELLS: usize = 4096;

/// `footStride`: 1 up to `FOOT_CELLS` columns, then the power of two (16 at most) that brings them under it.
pub(crate) fn foot_stride(n: usize) -> i32 {
    if n <= FOOT_CELLS {
        1
    } else {
        (2f64.powf(((n as f64) / (FOOT_CELLS as f64)).sqrt().log2().ceil())).min(16.0) as i32
    }
}

/// A local point of an object to the world (`rot` written out as the oracle's footprint does).
fn to_world(p: DVec3, q: DQuat, l: DVec3) -> DVec3 {
    let (qx, qy, qz, qw) = (q.x, q.y, q.z, q.w);
    let tx = 2.0 * (qy * l.z - qz * l.y);
    let ty = 2.0 * (qz * l.x - qx * l.z);
    let tz = 2.0 * (qx * l.y - qy * l.x);
    DVec3::new(
        p.x + (l.x + qw * tx + qy * tz - qz * ty),
        p.y + (l.y + qw * ty + qz * tx - qx * tz),
        p.z + (l.z + qw * tz + qx * ty - qy * tx),
    )
}

/// The lowest cells `[x, y, z]` of an object's columns, one in `S` a side, in the five layers of bricks from its lowest one.
fn lowest_cells(v: &SparseVolume) -> Vec<[i32; 3]> {
    let dims = v.dims;
    let mut low = u32::MAX;
    for k in v.bricks.keys().chain(v.uniform.keys()) {
        low = low.min(k.coords()[1]);
    }
    // (the brick columns with matter in its five lowest layers, each column of voxels scanned up through them)
    let mut columns: Vec<(u32, u32)> = Vec::new();
    let mut seen = rustc_hash::FxHashSet::default();
    for k in v.bricks.keys().chain(v.uniform.keys()) {
        let [bx, by, bz] = k.coords();
        if by <= low.saturating_add(4) && seen.insert((bx, bz)) {
            columns.push((bx, bz));
        }
    }
    let s = foot_stride(columns.len() * 256);
    let mut out = Vec::new();
    for &(bx, bz) in &columns {
        let mut layers: Vec<(u32, Option<Box<[u8; 4096]>>, u8)> = Vec::new();
        let mut by = low;
        while by <= low + 4 && (by as i32) * 16 < dims.y {
            let key = BrickKey::new(bx, by, bz);
            let u = v.uniform_at(key);
            layers.push((by, v.bricks.contains_key(&key).then(|| v.brick_data(key)), u));
            by += 1;
        }
        let mut z = (bz as i32) * 16;
        while z < dims.z.min((bz as i32) * 16 + 16) {
            let mut x = (bx as i32) * 16;
            while x < dims.x.min((bx as i32) * 16 + 16) {
                let mut y = -1;
                for (lby, cells_of, u) in &layers {
                    if y >= 0 {
                        break;
                    }
                    if *u != 0 {
                        y = (*lby as i32) * 16;
                    } else if let Some(b) = cells_of {
                        let i0 = ((x & 15) + 256 * (z & 15)) as usize;
                        for k in 0..16 {
                            if b[i0 + 16 * k] != 0 {
                                y = (*lby as i32) * 16 + k as i32;
                                break;
                            }
                        }
                    }
                }
                if y >= 0 {
                    out.push([x, y, z]);
                }
                x += s;
            }
            z += s;
        }
    }
    out
}

/// The cells of an object that face the world's down when it lies turned (`axis` of its cells, toward its negative end when `neg`): one a
/// column across that axis, one in `S` a side, the outermost along it within the five layers of bricks from its outermost one; what
/// [`lowest_cells`] is for an object standing (axis 1, `neg`). A tree felled crown first rests on its crown's side, its foot in the air:
/// its foot's cells, read for its support, held nothing, and it was never frozen where it lay.
fn outermost_cells(v: &SparseVolume, axis: usize, neg: bool) -> Vec<[i32; 3]> {
    let (u, w) = match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let dims = v.dims.to_array();
    let keys: Vec<[u32; 3]> = v.bricks.keys().chain(v.uniform.iter().filter(|e| *e.1 != 0).map(|e| e.0)).map(|k| k.coords()).collect();
    let Some(edge) = (if neg { keys.iter().map(|k| k[axis]).min() } else { keys.iter().map(|k| k[axis]).max() }) else { return Vec::new() };
    // (the brick layers from the outermost one inward, five at most)
    let layers: Vec<u32> = if neg { (edge..=edge + 4).collect() } else { (edge.saturating_sub(4)..=edge).rev().collect() };
    let inside = |b: u32| layers.contains(&b);
    let mut columns: Vec<(u32, u32)> = Vec::new();
    let mut seen = rustc_hash::FxHashSet::default();
    for k in &keys {
        if inside(k[axis]) && seen.insert((k[u], k[w])) {
            columns.push((k[u], k[w]));
        }
    }
    let s = foot_stride(columns.len() * 256);
    let key = |a: u32, bu: u32, bw: u32| {
        let mut c = [0u32; 3];
        (c[axis], c[u], c[w]) = (a, bu, bw);
        BrickKey::new(c[0], c[1], c[2])
    };
    let mut out = Vec::new();
    for &(bu, bw) in &columns {
        let bricks: Vec<(u32, Option<Box<[u8; 4096]>>, u8)> = layers
            .iter()
            .filter(|&&b| (b as i32) * 16 < dims[axis])
            .map(|&b| {
                let k = key(b, bu, bw);
                (b, v.bricks.contains_key(&k).then(|| v.brick_data(k)), v.uniform_at(k))
            })
            .collect();
        let mut cw = (bw as i32) * 16;
        while cw < dims[w].min((bw as i32) * 16 + 16) {
            let mut cu = (bu as i32) * 16;
            while cu < dims[u].min((bu as i32) * 16 + 16) {
                let mut found = None;
                for (b, cells, uniform) in &bricks {
                    let base = (*b as i32) * 16;
                    let last = (dims[axis] - 1 - base).min(15);
                    if *uniform != 0 {
                        found = Some(if neg { base } else { base + last });
                    } else if let Some(cells) = cells {
                        let at = |k: i32| {
                            let mut c = [0i32; 3];
                            (c[axis], c[u], c[w]) = (k, cu & 15, cw & 15);
                            cells[(c[0] + 16 * c[1] + 256 * c[2]) as usize]
                        };
                        let k = if neg { (0..=last).find(|&k| at(k) != 0) } else { (0..=last).rev().find(|&k| at(k) != 0) };
                        found = k.map(|k| base + k);
                    }
                    if found.is_some() {
                        break;
                    }
                }
                if let Some(a) = found {
                    let mut c = [0i32; 3];
                    (c[axis], c[u], c[w]) = (a, cu, cw);
                    out.push(c);
                }
                cu += s;
            }
            cw += s;
        }
    }
    out
}

/// The axis of an object's cells nearest the world's down, and whether down is toward its negative end (`(1, true)`: standing).
fn down_axis(rotation: DQuat) -> (usize, bool) {
    let d = rotation.conjugate() * DVec3::NEG_Y;
    let a = (0..3).max_by(|&i, &j| d[i].abs().total_cmp(&d[j].abs())).unwrap_or(1);
    (a, d[a] < 0.0)
}

impl VoxelWorld {
    /// Matter of `rests`' support just below world point `p` (`supportUnder`): a terrain column's cell there (no column loaded:
    /// unknown ground, held), a static object's cell there.
    pub fn support_under(&self, rests: RestsOn, p: DVec3) -> bool {
        match rests {
            RestsOn::Terrain => {
                // (under the bottom a column is loaded to, the ground goes on: read in its volume alone, it was air)
                let c = ((p - self.terrain.origin) * 100.0).floor().as_ivec3();
                self.terrain.terrain_cell(c.x, c.y, c.z).is_none_or(|m| m > 0)
            }
            RestsOn::Object(id) => {
                let Some(s) = self.objects.get(id) else { return false };
                if s.mode != Mode::Static {
                    return false;
                }
                let q = (s.rotation.conjugate() * (p - s.position) * 100.0).floor();
                let d = s.volume.dims;
                let (x, y, z) = (q.x as i32, q.y as i32, q.z as i32);
                // (a regional support read through its design where its bricks are not generated)
                let at = |x, y, z| s.regional.as_ref().map_or_else(|| s.volume.get(x, y, z), |r| r.regional.peek(&s.volume, x, y, z));
                x >= 0 && y >= 0 && z >= 0 && x < d.x && y < d.y && z < d.z && at(x, y, z) > 0
            }
        }
    }

    /// Whether resting object `oid` still stands (`supported`): its footprint made at its first call (held where its support's matter
    /// is under each cell); then only its held cells inside `region` (± 1 cm) read again.
    pub fn supported(&mut self, oid: ObjectId, region: Option<(DVec3, DVec3)>) -> bool {
        let Some(o) = self.objects.get(oid) else { return false };
        let Some(rests) = o.rests_on else { return true };
        let dims = o.volume.dims;
        if o.footprint.as_ref().is_none_or(|f| f.key != dims) {
            // (a regional object's read in its design, `regional.rs`; one lying turned, along the axis that faces down)
            let (axis, neg) = if o.regional.is_some() { (1, true) } else { down_axis(o.rotation) };
            let bottoms = if o.regional.is_some() {
                self.regional_bottoms(oid)
            } else if (axis, neg) == (1, true) {
                lowest_cells(&o.volume)
            } else {
                outermost_cells(&o.volume, axis, neg)
            };
            let o = &self.objects[oid];
            // (half a cell past each, toward the ground)
            let mut out = DVec3::ZERO;
            out[axis] = if neg { -1.0 } else { 1.0 };
            let cell = |&[x, y, z]: &[i32; 3]| {
                let l = (DVec3::new(x as f64, y as f64, z as f64) + DVec3::splat(0.5) + out) * 0.01;
                to_world(o.position, o.rotation, l)
            };
            let cells: Vec<DVec3> = bottoms.iter().map(cell).collect();
            let at = bottoms.iter().map(|b| (b[0] + dims.x * b[2], b[1])).collect();
            let held: Vec<bool> = cells.iter().map(|&c| self.support_under(rests, c)).collect();
            let count = held.iter().filter(|h| **h).count();
            let f = Footing { cells, held, at, count, key: dims, touched: false };
            self.objects[oid].footprint = Some(f);
            return count > 0;
        }
        let Some((lo, hi)) = region else {
            return o.footprint.as_ref().is_some_and(|f| f.count > 0);
        };
        let mut f = self.objects[oid].footprint.take().unwrap();
        for i in 0..f.cells.len() {
            let p = f.cells[i];
            if !f.held[i] || (0..3).any(|a| p[a] < lo[a] - 0.01 || p[a] > hi[a] + 0.01) {
                continue;
            }
            if !self.support_under(rests, p) {
                f.held[i] = false;
                f.count -= 1;
            }
        }
        let count = f.count;
        self.objects[oid].footprint = Some(f);
        count > 0
    }

    /// The bodies asleep where matter was taken woken: only awake are their contacts looked at, and the static matter is not Rapier's, which wakes nothing as it changes. They
    /// stayed up there, over the ground dug or the trunk cut from under them. Those a contact of which was there; any about it that has none known (put back asleep by a save), or whose
    /// support is no more.
    fn wake_on_the_taken(&mut self, regions: &[SupportRegion]) {
        let taken = regions.iter().map(|r| (r.lo - BESIDE, r.hi + BESIDE, matches!(r.support, RestsOn::Object(id) if !self.objects.contains_key(id))));
        let taken: Vec<(DVec3, DVec3, bool)> = taken.collect();
        let moving = self.objects.values().filter(|o| matches!(o.mode, Mode::Rigid | Mode::Soft));
        let on = moving.filter_map(|o| {
            let (h, (lo, hi)) = (o.body?, o.world_aabb());
            let touched = self.physics.contacts.last.get(&h).map(|l| l.samples.as_slice()).unwrap_or_default();
            let within = |p: DVec3, t: &(DVec3, DVec3, bool)| p.cmpge(t.0).all() && p.cmple(t.1).all();
            let lay = |t: &(DVec3, DVec3, bool)| t.2 || touched.is_empty() || touched.iter().any(|c| within(c.point, t));
            taken.iter().any(|t| lo.cmple(t.1).all() && hi.cmpge(t.0).all() && lay(t)).then_some(h)
        });
        for h in on.collect::<Vec<_>>() {
            if self.physics.body_pose(h).is_some_and(|b| b.4) {
                self.physics.wake_jointed(h);
                // (its rest counted from now: still for long enough before, it slept again before it had begun to fall)
                self.physics.hold_jointed_awake(h);
            }
        }
    }

    /// The resting objects on the supports of `regions` (matter taken from them, world boxes) that no longer stand fall
    /// (`checkSupports`): each a rigid body, and what rests on it checked in turn (a stack falls together).
    pub fn check_supports(&mut self, mut regions: Vec<SupportRegion>) {
        let mut released = true;
        while released {
            released = false;
            let ids: Vec<ObjectId> = self.objects.keys().collect();
            for oid in ids {
                let Some(o) = self.objects.get(oid) else { continue };
                let Some(rests) = o.rests_on else { continue };
                if o.mode != Mode::Static {
                    continue;
                }
                let (lo, hi) = o.world_aabb();
                let mut fell = false;
                for r in &regions {
                    if r.support != rests {
                        continue;
                    }
                    if (0..3).any(|a| r.lo[a] > hi[a] + 0.02 || r.hi[a] < lo[a] - 0.02) {
                        continue;
                    }
                    let region = (r.lo, r.hi);
                    if !self.supported(oid, Some(region)) {
                        fell = true;
                        break;
                    }
                }
                if fell {
                    self.release_resting(oid);
                    regions.push(SupportRegion { support: RestsOn::Object(oid), lo, hi });
                    released = true;
                }
            }
        }
        // (those that fell just now too)
        self.wake_on_the_taken(&regions);
    }

    /// A resting object that lost its ground: a rigid body, its footprint forgotten (`release`).
    pub(crate) fn release_resting(&mut self, oid: ObjectId) {
        // (a flying chunk at rest flies again, no body: `relaunch(o, null)`)
        if self.objects.get(oid).is_some_and(|o| o.chunk) {
            self.relaunch_chunk(oid, DVec3::ZERO, DVec3::ZERO);
            return;
        }
        // (a scattered one leaves its column: kept as a piece of matter, never made again)
        self.release_scattered(oid);
        let palette = std::sync::Arc::clone(&self.palette);
        let tick = self.tick;
        if let Some(o) = self.objects.get_mut(oid) {
            o.footprint = None;
            o.mass = o.estimate_mass(&palette);
            o.freed = Some(tick);
        }
        self.static_objects_dirty = true;
        if self.attach_dynamic_body(oid, DVec3::ZERO, DVec3::ZERO, false).is_none() {
            // (no shapes: no body; it falls nowhere but is no longer static matter that holds)
            if let Some(o) = self.objects.get_mut(oid) {
                o.mode = Mode::Rigid;
            }
        }
        let _ = oid.data();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nothing is looked at for a tool in hand put away, nor by a mirror, which never looks.
    #[test]
    fn what_bears_nothing_leaves_nothing_to_look_at() {
        let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
        let mut v = SparseVolume::new(IVec3::splat(16));
        v.set_uniform(BrickKey::new(0, 0, 0), 1);
        let made = |w: &mut VoxelWorld| w.add_object("block", Mode::Static, v.clone(), DVec3::ZERO, DQuat::IDENTITY);
        let block = made(&mut w);
        w.remove_object(block);
        assert_eq!(w.support_regions.len(), 1);
        w.support_regions.clear();
        let tool = made(&mut w);
        w.visual_objects.insert(tool);
        w.remove_object(tool);
        let theirs = made(&mut w);
        w.make_mirror();
        w.remove_object(theirs);
        assert!(w.support_regions.is_empty());
    }
}
