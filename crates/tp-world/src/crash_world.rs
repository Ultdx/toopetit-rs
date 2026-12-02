//! A crash's dent in the world (`VoxelWorld.dent` and the dents of `stepBlasts`, `voxel-world.ts`): `dentSize` of the blow's energy and
//! the body's mass; nothing under 1 cm nor for a fluid or flying body; a vehicle's crush by its plastic network (`CrushJob`), any other
//! body's by `DentJob`; queued, one job a step, `DENT_CELLS` cells of work a step (a count, never the clock: Yohan's answer to the
//! plan's question 1), its writes made between calls and its network refreshed by them.

use std::collections::VecDeque;

use glam::DVec3;
use tp_physics::{CrushJob, DentJob, ObjectFrame, ObjectId, PlasticNet, dent_size};
use tp_voxel::BrickKey;

use crate::object::Mode;
use crate::world::VoxelWorld;

/// The cells of work a dent or a crush does a step (`DENT_CELLS`, the oracle's 32 000 × its share: a share of 1).
pub const DENT_CELLS: usize = 32_000;

/// A dent or a crush under way on a body.
pub enum CrashJob {
    Dent(DentJob),
    Crush(Box<CrushJob>),
}

/// A body's dent queued (`dents`).
pub struct QueuedDent {
    pub body: ObjectId,
    pub job: CrashJob,
}

/// The dents queued and each vehicle's plastic network.
#[derive(Default)]
pub struct Dents {
    pub queue: VecDeque<QueuedDent>,
    pub nets: rustc_hash::FxHashMap<ObjectId, PlasticNet>,
    /// Cells changed by dents and crushes, cells a crush lost, crushes queued (the oracle's `dentCells`, `crushLost`, `crushes`).
    pub cells: u64,
    pub lost: u64,
    pub crushes: u64,
}

impl VoxelWorld {
    /// A blow into body `oid` (`dent`): `point` and `push` (the blow's way into the body) in the world, `energy` J. Its size by
    /// `dentSize`; a vehicle's crush by its plastic network, `foot` the obstacle's bounds (world; `None`: the ground, everything
    /// across), any other body's dent. False when nothing is dented.
    pub fn dent(&mut self, oid: ObjectId, point: DVec3, push: DVec3, energy: f64, foot: Option<[[f64; 3]; 2]>) -> bool {
        let Some(o) = self.objects.get(oid) else { return false };
        if matches!(o.mode, Mode::Fluid | Mode::Debris) || o.volume.solid_count == 0 {
            return false;
        }
        let size = dent_size(energy, o.mass);
        if size.depth < 0.01 {
            return false;
        }
        let local = o.rotation.conjugate() * (point - o.position);
        let way = o.rotation.conjugate() * push;
        let job = if o.vehicle_id.is_some() {
            if !self.dents.nets.contains_key(&oid) {
                let v = &o.volume;
                let net = PlasticNet::new(v, [v.dims.x, v.dims.y, v.dims.z]);
                self.dents.nets.insert(oid, net);
            }
            self.dents.crushes += 1;
            CrashJob::Crush(Box::new(CrushJob::new(local, way, energy, foot, size)))
        } else {
            let d = o.volume.dims;
            CrashJob::Dent(DentJob::new([d.x, d.y, d.z], local, way, size))
        };
        self.dents.queue.push_back(QueuedDent { body: oid, job });
        true
    }

    /// The first dent queued stepped (`stepBlasts`' dents): `DENT_CELLS` of work, its writes made in its body, its body's network
    /// refreshed by them; taken off the queue once done or once its body is gone.
    pub(crate) fn step_dents(&mut self) {
        let Some(oid) = self.dents.queue.front().map(|d| d.body) else { return };
        let Some(o) = self.objects.get(oid) else {
            self.dents.queue.pop_front();
            return;
        };
        let crush = matches!(self.dents.queue.front().map(|d| &d.job), Some(CrashJob::Crush(_)));
        if crush && !self.dents.nets.contains_key(&oid) {
            self.dents.queue.pop_front();
            return;
        }
        let frame = ObjectFrame { position: o.position, rotation: [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w] };
        let Some(front) = self.dents.queue.front_mut() else { return };
        let (writes, done, changed, lost) = match &mut front.job {
            CrashJob::Dent(j) => {
                let was = j.changed;
                let w = j.step(&o.volume, DENT_CELLS);
                (w, j.done(), j.changed - was, 0)
            }
            CrashJob::Crush(j) => {
                let net = &self.dents.nets[&oid];
                let (was, lost) = (j.changed, j.lost);
                let w = j.step(&o.volume, &frame, net, None, DENT_CELLS);
                (w, j.done(), j.changed - was, j.lost - lost)
            }
        };
        self.dents.cells += changed as u64;
        self.dents.lost += lost as u64;
        if done {
            self.dents.queue.pop_front();
        }
        if writes.is_empty() {
            return;
        }
        let keys: Vec<BrickKey> = writes.iter().map(|w| w.0).collect();
        let Some(o) = self.objects.get_mut(oid) else { return };
        let v = o.volume_mut();
        for (k, cells) in writes {
            v.replace_brick_cells(k, cells, None);
        }
        if let Some(net) = self.dents.nets.get_mut(&oid) {
            net.refresh(&o.volume, keys);
        }
        if o.mode == Mode::Static {
            self.static_objects_dirty = true;
        }
    }
}
