//! A body marked `WalkerResponse::Block` that hardly moves, for one on foot: its cells are in the way, not the boxes of its body, and one goes over what is lower than a step, as of
//! an object that stands. Those boxes fill the room between its boughs, and a walker's capsule bears on them: under a felled tree that took ten seconds to come to rest there was no
//! way out, and the capsule held it up. As soon as it moves again, its boxes stop and strike a walker as before; but where one still stands in them, it goes on by its cells
//! until it is past: its boxes back, the capsule stopped it again, and it leaned there for good over one who did not move.

use glam::{DQuat, DVec3};
use tp_physics::{ObjectId, StaticMatter};

use crate::world::VoxelWorld;

/// Met by its cells while no part of it moves faster than this (m/s), and until one does than that.
const STILL: f64 = 0.3;
const MOVES: f64 = 0.5;

/// Those bodies, beside the static matter: nothing but one on foot meets them so.
#[derive(Default)]
pub(crate) struct StillBodies {
    pub matter: StaticMatter,
    /// Where and as they were when it was made.
    told: Vec<(ObjectId, u64, DVec3, DQuat)>,
}

impl VoxelWorld {
    /// The blocking bodies that hardly move met by their cells from here on, the others by their boxes. Each step, before one walks.
    pub(crate) fn tell_still_bodies(&mut self) {
        let mut still = Vec::new();
        let blocking: Vec<_> = self.physics.blocking_bodies().collect();
        for (h, id) in blocking {
            let Some((p, q, v, w, asleep)) = self.physics.body_pose(h) else { continue };
            let Some(o) = self.objects.get(id) else { continue };
            // (its fastest part, no farther from its middle than the corners of its box)
            let fastest = v.length() + w.length() * 0.005 * o.volume.dims.as_dvec3().length();
            let was = self.still_bodies.told.iter().any(|s| s.0 == id);
            let on = asleep || fastest < if was { MOVES } else { STILL } || (was && self.physics.over_walker(h));
            self.physics.set_walker_by_cells(h, on);
            if on {
                still.push((id, o.revision, p, q));
            }
        }
        still.sort_unstable_by_key(|s| s.0);
        let same = |a: &(ObjectId, u64, DVec3, DQuat), b: &(ObjectId, u64, DVec3, DQuat)| (a.0, a.1) == (b.0, b.1) && a.2.distance(b.2) < 1e-3 && 1.0 - a.3.dot(b.3).abs() < 1e-8;
        let told = &self.still_bodies.told;
        if still.len() == told.len() && still.iter().zip(told).all(|(a, b)| same(a, b)) {
            return;
        }
        // (where the solver has them: the objects take their pose at the end of a step)
        let entries = still.iter().map(|&(id, _, p, q)| {
            let mut o = self.objects[id].as_static_entry();
            let half = 0.005 * self.objects[id].volume.dims.as_dvec3();
            let (mid, m) = (p + q * half, glam::DMat3::from_quat(q));
            let reach = m.x_axis.abs() * half.x + m.y_axis.abs() * half.y + m.z_axis.abs() * half.z;
            (o.position, o.inv_rotation, o.lo, o.hi) = (p, q.conjugate(), mid - reach, mid + reach);
            o
        });
        let entries = entries.collect();
        self.still_bodies.matter.light_of = self.static_matter.light_of;
        self.still_bodies.matter.set_objects(entries);
        self.still_bodies.told = still;
    }
}
