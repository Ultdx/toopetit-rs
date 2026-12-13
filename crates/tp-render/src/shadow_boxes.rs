//! The objects' shadows in the sun's maps follow them (the oracle's `trackShadows`): at each frame, an object whose box, turn, volume or
//! tree changed has its old and its new box traced again in the maps; one first drawn has its new box, one gone its old one. Before, an
//! object moved by its pose marked nothing, and an edited one asked for whole new maps, which every later edit started over: a vehicle
//! left its shadow where it was, a sliced rock's shadow stayed on the mountainside.
//!
//! The bodies near the eye are out of the maps (the oracle's O.1, `sunBodies`): the eight nearest within `SUN_RAYS` m, an actor by the
//! box of its parts, each with the rectangle of its silhouette seen from the sun (`P.movers`, `P.sunBoxes`). Where one can shadow a
//! point, the point traces its own ray to the sun against them (`bodyShade`): the shadow sharp and where the body is at each frame,
//! nothing traced again in the maps as it moves. A body that leaves the list goes back into the maps.

use glam::{DQuat, DVec3};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::objects::ObjectTreeEntry;
use crate::params::GpuParams;

/// How near the eye a body's shadow is traced (m: `sunRays`), the bodies listed at most, the widest silhouette (m) and its margin.
const SUN_RAYS: f64 = 24.0;
const MOVERS: usize = 8;
const BOX_MOST: f64 = 8.0;
const BOX_MARGIN: f64 = 0.08;

/// A body of the list: who it is (its actor, else its object), its world box, its distance from the eye, out of the maps or not.
struct Mover {
    key: String,
    lo: [f64; 3],
    hi: [f64; 3],
    d: f64,
    out: bool,
}

/// What an object was at the last frame it was drawn.
struct Seen {
    lo: [f64; 3],
    hi: [f64; 3],
    rotation: [f64; 4],
    revision: u64,
    root: usize,
    frame: u64,
}

/// The drawn objects as the sun's maps last saw them.
#[derive(Default)]
pub struct ShadowBoxes {
    seen: FxHashMap<String, Seen>,
    frame: u64,
    /// The objects drawn by their poses (bodies, actors' parts).
    bodies: FxHashSet<String>,
    /// This frame's list, the objects out of the maps now and at the last frame, the sun the list was made with.
    movers: Vec<Mover>,
    pub unmapped: FxHashSet<String>,
    was_unmapped: FxHashSet<String>,
    sun: [f64; 3],
    /// Bodies (by actor) drawn wider than their parts' box: how much more (m; a skirt, a cape: `skins.rs`).
    pub wider: FxHashMap<String, f64>,
    /// Bodies out of the maps (O.1): off, every object in the maps (`RenderOptions::sun_bodies`).
    pub out_of_maps: bool,
}

impl ShadowBoxes {
    /// Object `id` is drawn by its pose: a body.
    pub fn body(&mut self, id: &str) {
        if !self.bodies.contains(id) {
            self.bodies.insert(id.to_string());
        }
    }

    /// The bodies of this frame's list, the nearest the eye (before the objects' table is made: who is out of the maps, `unmapped`).
    pub fn choose(&mut self, entries: &[ObjectTreeEntry], eye: [f64; 3]) {
        std::mem::swap(&mut self.unmapped, &mut self.was_unmapped);
        self.unmapped.clear();
        self.movers.clear();
        let Some((u, v)) = sun_axes(self.sun) else { return };
        let mut groups: FxHashMap<&str, ([f64; 3], [f64; 3])> = FxHashMap::default();
        for e in entries.iter().filter(|e| !e.hidden && self.bodies.contains(&e.id)) {
            let (lo, hi) = world_box(e);
            // (an actor by the box of its parts: `actor/part`)
            let key = e.id.split_once('/').map_or(e.id.as_str(), |k| k.0);
            let g = groups.entry(key).or_insert((lo, hi));
            for a in 0..3 {
                g.0[a] = g.0[a].min(lo[a]);
                g.1[a] = g.1[a].max(hi[a]);
            }
        }
        let was: FxHashSet<&str> = self.was_unmapped.iter().map(|id| id.split_once('/').map_or(id.as_str(), |k| k.0)).collect();
        let mut list: Vec<Mover> = groups
            .into_iter()
            .map(|(key, (mut lo, mut hi))| {
                if let Some(w) = self.wider.get(key) {
                    (lo, hi) = (lo.map(|v| v - w), hi.map(|v| v + w));
                }
                let c = DVec3::from_array([0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a])));
                let d = c.distance(DVec3::from_array(eye));
                let r = 0.5 * DVec3::from_array(hi).distance(DVec3::from_array(lo)) + 0.1;
                let (w, h) = rect_size(lo, hi, u, v);
                // (out of the maps: near enough, a tenth farther once out (none going in and out at the limit), not too wide for a rectangle)
                let near = SUN_RAYS * if was.contains(key) { 1.1 } else { 1.0 };
                let out = self.out_of_maps && w <= BOX_MOST && h <= BOX_MOST && d + r <= near;
                Mover { key: key.to_string(), lo, hi, d, out }
            })
            .collect();
        list.sort_by(|a, b| a.d.total_cmp(&b.d));
        list.truncate(MOVERS);
        let out: FxHashSet<&str> = list.iter().filter(|m| m.out).map(|m| m.key.as_str()).collect();
        if !out.is_empty() {
            for e in entries.iter().filter(|e| self.bodies.contains(&e.id)) {
                if out.contains(e.id.split_once('/').map_or(e.id.as_str(), |k| k.0)) {
                    self.unmapped.insert(e.id.clone());
                }
            }
        }
        self.movers = list;
    }

    /// The bodies of the list out of the maps: their place in it and who they are.
    pub fn out(&self) -> impl Iterator<Item = (usize, &str)> {
        self.movers.iter().enumerate().filter(|(_, m)| m.out).map(|(k, m)| (k, m.key.as_str()))
    }

    /// The list into the frame's parameters (`P.movers`, `P.sunBoxes`, `P.moverInfo`, the axes `P.sunBoxU`, `P.sunBoxV`), the sun's direction
    /// now: the next frame's list is made with it.
    pub fn params(&mut self, p: &mut GpuParams, eye: [f64; 3], frame: u32) {
        self.sun = [0, 1, 2].map(|a| f64::from(p.sun_dir[a]));
        p.mover_info = [0.0, 30.0, ((frame * 13) & 31) as f32, ((frame * 7) & 31) as f32];
        let Some((u, v)) = sun_axes(self.sun) else { return };
        for a in 0..3 {
            (p.sun_box_u[a], p.sun_box_v[a]) = (u[a] as f32, v[a] as f32);
        }
        let e = DVec3::from_array(eye);
        for (k, m) in self.movers.iter().enumerate() {
            let (lo, hi) = (DVec3::from_array(m.lo), DVec3::from_array(m.hi));
            let c = 0.5 * (lo + hi);
            p.movers[k] = [c.x as f32, c.y as f32, c.z as f32, (0.5 * hi.distance(lo) + 0.1) as f32];
            p.sun_boxes[k] = if m.out {
                let (cu, cv) = ((c - e).dot(u), (c - e).dot(v));
                let (w, h) = rect_size(m.lo, m.hi, u, v);
                [(cu - 0.5 * w - BOX_MARGIN) as f32, (cv - 0.5 * h - BOX_MARGIN) as f32, (cu + 0.5 * w + BOX_MARGIN) as f32, (cv + 0.5 * h + BOX_MARGIN) as f32]
            } else {
                [0.0, 0.0, -1.0, -1.0]
            };
        }
        p.mover_info[0] = self.movers.len() as f32;
    }

    /// The objects drawn now (`entries`) against those of the last frame: the boxes whose shadows changed into `dirty` (world metres,
    /// as the terrain's nodes'); None: only noted (the maps are made whole anyway: a scene's load, its warm-up).
    pub fn track(&mut self, entries: &[ObjectTreeEntry], mut dirty: Option<&mut Vec<[f32; 6]>>) {
        self.frame += 1;
        let frame = self.frame;
        let mut mark = |lo: [f64; 3], hi: [f64; 3]| {
            if let Some(d) = dirty.as_deref_mut() {
                d.push([lo[0] as f32, lo[1] as f32, lo[2] as f32, hi[0] as f32, hi[1] as f32, hi[2] as f32]);
            }
        };
        for e in entries.iter().filter(|e| !e.hidden) {
            let (lo, hi) = world_box(e);
            // (a body out of the maps now and at the last frame: none of its moves in them; one going out or coming back: its box traced
            // again, without it or with it)
            let (out, was) = (self.unmapped.contains(&e.id), self.was_unmapped.contains(&e.id));
            if out != was {
                mark(lo, hi);
            }
            match self.seen.get_mut(&e.id) {
                None => {
                    if !out {
                        mark(lo, hi);
                    }
                    self.seen.insert(e.id.clone(), Seen { lo, hi, rotation: e.rotation, revision: e.revision, root: e.root, frame });
                }
                Some(s) => {
                    // (a regional object marks the nodes it samples itself, `sun_boxes`: a building's whole box at each of its edits
                    // would trace a hundred metres again for a hole)
                    let changed = (s.lo, s.hi, s.rotation) != (lo, hi, e.rotation)
                        || e.regional.is_none() && (s.revision, s.root) != (e.revision, e.root);
                    if changed && !(out && was) {
                        mark(s.lo, s.hi);
                        mark(lo, hi);
                    }
                    if changed {
                        (s.lo, s.hi, s.rotation, s.revision, s.root) = (lo, hi, e.rotation, e.revision, e.root);
                    }
                    s.frame = frame;
                }
            }
        }
        // (gone, or hidden again: its shadow out of the maps)
        self.seen.retain(|_, s| {
            if s.frame != frame {
                mark(s.lo, s.hi);
            }
            s.frame == frame
        });
        let seen = &self.seen;
        self.bodies.retain(|id| seen.contains_key(id));
    }
}

/// The axes of the sun's view (`sunBoxU`, `sunBoxV`: cross(y, L), cross(L, U)); None without a sun.
fn sun_axes(l: [f64; 3]) -> Option<(DVec3, DVec3)> {
    let l = DVec3::from_array(l);
    if l.length_squared() < 0.25 {
        return None;
    }
    let l = l.normalize();
    let u = if l.y.abs() > 0.99 { DVec3::new(0.0, -l.z, l.y) } else { DVec3::new(l.z, 0.0, -l.x) }.normalize();
    Some((u, l.cross(u)))
}

/// The width and height (m) of world box `lo`..`hi` seen from the sun, along `u` and `v`.
fn rect_size(lo: [f64; 3], hi: [f64; 3], u: DVec3, v: DVec3) -> (f64, f64) {
    let h = DVec3::from_array([0, 1, 2].map(|a| hi[a] - lo[a]));
    (h.dot(u.abs()), h.dot(v.abs()))
}

/// The world box (m) of object `e`'s occupied cells, turned as it is.
fn world_box(e: &ObjectTreeEntry) -> ([f64; 3], [f64; 3]) {
    let [x, y, z, w] = e.rotation;
    let q = DQuat::from_xyzw(x, y, z, w).normalize();
    let (lo, hi) = (e.occupied_lo.map(f64::from), e.occupied_hi.map(f64::from));
    let c = q * glam::DVec3::new(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]));
    let h = [0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1]), 0.5 * (hi[2] - lo[2])];
    let m = glam::DMat3::from_quat(q);
    let mut out = ([0.0; 3], [0.0; 3]);
    for a in 0..3 {
        let r = m.row(a);
        let ext = r.x.abs() * h[0] + r.y.abs() * h[1] + r.z.abs() * h[2];
        out.0[a] = e.position[a] + c[a] - ext;
        out.1[a] = e.position[a] + c[a] + ext;
    }
    out
}

#[cfg(test)]
mod tests {
    use glam::{DQuat, IVec3};
    use tp_voxel::{BrickTree, Palette, SparseVolume};

    use super::*;

    fn entry(store: &mut BrickTree, at: [f64; 3]) -> ObjectTreeEntry {
        let mut v = SparseVolume::new(IVec3::new(100, 50, 20));
        for z in 0..20 {
            for y in 0..50 {
                for x in 0..100 {
                    v.set(x, y, z, 1);
                }
            }
        }
        ObjectTreeEntry::from_volume("a".into(), v, at, DQuat::IDENTITY, None, store, &Palette::new()).unwrap()
    }

    #[test]
    fn a_moved_turned_or_removed_object_marks_its_old_and_new_boxes() {
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut e = vec![entry(&mut store, [10.0, 0.0, 0.0])];
        let (mut boxes, mut dirty) = (ShadowBoxes::default(), Vec::new());
        boxes.track(&e, None);
        boxes.track(&e, Some(&mut dirty));
        assert!(dirty.is_empty(), "nothing changed: {dirty:?}");
        // (moved 5 m: where it was, where it is)
        e[0].position = [15.0, 0.0, 0.0];
        boxes.track(&e, Some(&mut dirty));
        let near = |a: [f32; 6], b: [f32; 6]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);
        assert!(dirty.len() == 2 && near(dirty[0], [10.0, 0.0, 0.0, 11.0, 0.5, 0.2]) && near(dirty[1], [15.0, 0.0, 0.0, 16.0, 0.5, 0.2]), "{dirty:?}");
        // (turned a quarter about y: its box 0.2 m wide in x, 1 m in z)
        dirty.clear();
        let q = DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2);
        e[0].rotation = [q.x, q.y, q.z, q.w];
        boxes.track(&e, Some(&mut dirty));
        let b = dirty[1];
        assert!((b[3] - b[0] - 0.2).abs() < 1e-4 && (b[5] - b[2] - 1.0).abs() < 1e-4, "{b:?}");
        // (edited, then gone)
        dirty.clear();
        e[0].revision += 1;
        boxes.track(&e, Some(&mut dirty));
        assert_eq!(dirty.len(), 2);
        dirty.clear();
        boxes.track(&[], Some(&mut dirty));
        assert_eq!(dirty, vec![b]);
    }
}
