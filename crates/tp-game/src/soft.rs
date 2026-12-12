//! The soft objects drawn deformed (`deformation-cache.ts`): their surface cells carried by their lattice's nodes and written again as a
//! volume on a thread (`tp_physics::deform`), drawn in its place. At rest (no node 4 mm off) their own volume is drawn.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use glam::{DQuat, DVec3, IVec3};
use tp_physics::ObjectId;
use tp_physics::deform::{DEFORM_LEAST, forward_voxelize, surface_cells};
use tp_render::VoxelRenderer;
use tp_voxel::SparseVolume;
use tp_world::VoxelObject;

/// The room kept around a deformed volume (cells, a brick's side times this): its box stays the same from one deformation to the next, so
/// that only its bricks that changed are drawn again.
const ROOM: i32 = 16;

/// What is drawn of a soft object.
#[derive(Default)]
struct Drawn {
    /// The revision of its volume drawn, whether deformed, where the drawn volume's corner is in its frame (m).
    revision: u64,
    deformed: bool,
    offset: DVec3,
    /// The nodes the last deformation asked for was made of, the one being made.
    nodes: Vec<f32>,
    job: Option<Receiver<Option<(u64, SparseVolume, DVec3)>>>,
    /// Its surface, and the revision it was read at.
    surface: Option<(u64, Arc<Vec<(IVec3, u8)>>)>,
}

/// The soft objects as drawn.
#[derive(Default)]
pub struct SoftDraws {
    drawn: HashMap<ObjectId, Drawn>,
}

impl SoftDraws {
    /// Object `oid` drawn at pose (`position`, `rotation`), deformed as its lattice says; `known`: the renderer draws it already.
    pub fn sync(&mut self, oid: ObjectId, o: &VoxelObject, position: DVec3, rotation: DQuat, known: bool, renderer: &mut VoxelRenderer) {
        let Some(s) = o.soft.as_ref() else { return };
        let d = self.drawn.entry(oid).or_default();
        let q = [rotation.x, rotation.y, rotation.z, rotation.w];
        let at = |offset: DVec3| (position + rotation * offset).to_array();
        // (its cells changed, or never drawn: as it is at rest, at once; a hole shows before its deformation is made)
        if !known || d.revision != o.revision {
            renderer.update_object_volume(&o.name, &o.volume, position.to_array(), q);
            *d = Drawn { revision: o.revision, ..Default::default() };
        }
        if let Some(job) = &d.job {
            match job.try_recv() {
                Ok(done) => {
                    d.job = None;
                    if let Some((revision, volume, offset)) = done.filter(|r| r.0 == o.revision) {
                        renderer.update_object_volume(&o.name, &volume, at(offset), q);
                        (d.revision, d.deformed, d.offset) = (revision, true, offset);
                    }
                }
                Err(TryRecvError::Disconnected) => d.job = None,
                Err(TryRecvError::Empty) => {}
            }
        }
        if d.job.is_none() {
            let nodes = s.positions();
            if s.largest() < DEFORM_LEAST {
                if d.deformed {
                    renderer.update_object_volume(&o.name, &o.volume, position.to_array(), q);
                    (d.deformed, d.offset) = (false, DVec3::ZERO);
                }
                d.nodes.clear();
            } else if d.nodes.len() != nodes.len() || nodes.iter().zip(&d.nodes).any(|(a, b)| (a - b).abs() >= 0.001) {
                let surface = match &d.surface {
                    Some((r, cells)) if *r == o.revision => Arc::clone(cells),
                    _ => {
                        let cells = Arc::new(surface_cells(&o.volume));
                        d.surface = Some((o.revision, Arc::clone(&cells)));
                        cells
                    }
                };
                let (reply, job) = channel();
                let (dims, revision, of) = (o.volume.dims, o.revision, nodes.clone());
                rayon::spawn(move || {
                    let _ = reply.send(forward_voxelize(dims, &surface, &of).map(|r| {
                        let (volume, offset) = framed(dims, &r.volume, r.offset);
                        (revision, volume, offset)
                    }));
                });
                (d.nodes, d.job) = (nodes, Some(job));
            }
        }
        renderer.sync_object_pose(&o.name, at(d.offset), q);
    }

    /// Those gone forgotten.
    pub fn retain(&mut self, keep: impl Fn(ObjectId) -> bool) {
        self.drawn.retain(|id, _| keep(*id));
    }
}

/// A deformed volume `v` (its corner at `offset` m) put in a box of the object's `dims` with room around, wide enough for it: the box's
/// volume and where its corner is.
fn framed(dims: IVec3, v: &SparseVolume, offset: DVec3) -> (SparseVolume, DVec3) {
    let lo = (offset * 100.0).round().as_ivec3();
    let over = (-lo).max(lo + v.dims - dims).max_element().max(1);
    let room = (over + ROOM - 1).div_euclid(ROOM) * ROOM;
    let mut out = SparseVolume::new(dims + IVec3::splat(2 * room));
    v.each(|x, y, z, m| out.set(x + lo.x + room, y + lo.y + room, z + lo.z + room, m));
    (out, DVec3::splat(f64::from(-room) * 0.01))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_deformed_volume_keeps_its_cells_in_its_box() {
        let mut v = SparseVolume::new(IVec3::new(6, 4, 5));
        v.set(0, 0, 0, 3);
        v.set(5, 3, 4, 7);
        let (f, at) = framed(IVec3::new(10, 10, 10), &v, DVec3::new(-0.02, 0.0, 0.06));
        assert_eq!((f.dims, f.solid_count), (IVec3::splat(42), 2));
        assert_eq!(at, DVec3::splat(-0.16));
        assert_eq!((f.get(14, 16, 22), f.get(19, 19, 26)), (3, 7));
    }
}
