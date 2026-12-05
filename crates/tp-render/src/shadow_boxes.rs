//! The objects' shadows in the sun's maps follow them (the oracle's `trackShadows`): at each frame, an object whose box, turn, volume or
//! tree changed has its old and its new box traced again in the maps; one first drawn has its new box, one gone its old one. Before, an
//! object moved by its pose marked nothing, and an edited one asked for whole new maps, which every later edit started over: a vehicle
//! left its shadow where it was, a sliced rock's shadow stayed on the mountainside.

use glam::DQuat;
use rustc_hash::FxHashMap;

use crate::objects::ObjectTreeEntry;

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
}

impl ShadowBoxes {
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
            match self.seen.get_mut(&e.id) {
                None => {
                    mark(lo, hi);
                    self.seen.insert(e.id.clone(), Seen { lo, hi, rotation: e.rotation, revision: e.revision, root: e.root, frame });
                }
                Some(s) => {
                    // (a regional object marks the nodes it samples itself, `sun_boxes`: a building's whole box at each of its edits
                    // would trace a hundred metres again for a hole)
                    let changed = (s.lo, s.hi, s.rotation) != (lo, hi, e.rotation)
                        || e.regional.is_none() && (s.revision, s.root) != (e.revision, e.root);
                    if changed {
                        mark(s.lo, s.hi);
                        mark(lo, hi);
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
    }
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
        assert_eq!(dirty, vec![[10.0, 0.0, 0.0, 11.0, 0.5, 0.2], [15.0, 0.0, 0.0, 16.0, 0.5, 0.2]]);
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
