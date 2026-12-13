//! The soft objects drawn deformed (`deformation-cache.ts`): their surface cells carried by their lattice's nodes and written again as a
//! volume on a thread (`tp_physics::deform`), drawn in its place. At rest (no node 4 mm off) their own volume is drawn.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use glam::{DQuat, DVec3, IVec3};
use tp_physics::ObjectId;
use tp_physics::deform::{DEFORM_LEAST, forward_voxelize, surface_cells};
use tp_render::VoxelRenderer;
use tp_voxel::{ColourVolume, Paint, SparseVolume};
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
    surface: Option<(u64, Arc<Surface>)>,
}

/// The cells of an object's surface; their colours too, of a model whose palette is its own (the palette's name with them).
struct Surface {
    cells: Vec<(IVec3, u8)>,
    paint: Option<(String, Vec<(IVec3, u8)>)>,
}

impl Surface {
    fn of(v: &SparseVolume) -> Self {
        let cells = surface_cells(v);
        let paint = v.paint.as_ref().map(|p| {
            let colours = cells.iter().map(|&(c, _)| (c, p.colours.colour(c + p.at))).collect();
            (p.colours.palette().to_string(), colours)
        });
        Self { cells, paint }
    }

    /// The volume they make where the lattice's nodes are, with their colours carried as they are, and where its corner is.
    fn deformed(&self, dims: IVec3, nodes: &[f32]) -> Option<(SparseVolume, DVec3)> {
        let r = forward_voxelize(dims, &self.cells, nodes)?;
        let (mut volume, offset) = framed(dims, &r.volume, r.offset);
        if let Some((palette, colours)) = &self.paint {
            let c = forward_voxelize(dims, colours, nodes)?;
            let colours = framed(dims, &c.volume, c.offset).0;
            volume.paint = Some(Arc::new(Paint { colours: Arc::new(ColourVolume { palette: palette.clone(), colours }), at: IVec3::ZERO }));
        }
        Some((volume, offset))
    }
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
                        let cells = Arc::new(Surface::of(&o.volume));
                        d.surface = Some((o.revision, Arc::clone(&cells)));
                        cells
                    }
                };
                let (reply, job) = channel();
                let (dims, revision, of) = (o.volume.dims, o.revision, nodes.clone());
                rayon::spawn(move || {
                    let _ = reply.send(surface.deformed(dims, &of).map(|(volume, offset)| (revision, volume, offset)));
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

    #[test]
    fn a_painted_body_carries_its_colours_as_it_bends() {
        let dims = IVec3::splat(20);
        let mut v = SparseVolume::new(dims);
        let mut colours = SparseVolume::new(dims);
        for i in 0..8000 {
            let c = IVec3::new(i % 20, i / 20 % 20, i / 400);
            v.set(c.x, c.y, c.z, 9);
            colours.set(c.x, c.y, c.z, if c.x < 10 { 1 } else { 2 });
        }
        v.paint = Some(Arc::new(Paint { colours: Arc::new(ColourVolume { palette: "jelly".into(), colours }), at: IVec3::ZERO }));
        // (its lattice moved 5 cm along x, whole)
        let g = tp_physics::soft::GRID;
        let nodes: Vec<f32> = (0..g[0] * g[1] * g[2])
            .flat_map(|i| {
                let n = [i % g[0], i / g[0] % g[1], i / (g[0] * g[1])];
                [0, 1, 2].map(|a| (n[a] as f32 + 0.5) / g[a] as f32 * 0.2 + if a == 0 { 0.05 } else { 0.0 })
            })
            .collect();
        let (d, at) = Surface::of(&v).deformed(dims, &nodes).unwrap();
        let corner = (at * 100.0).round().as_ivec3();
        let p = d.paint.clone().unwrap();
        let (mut one, mut two) = (0, 0);
        d.each(|x, y, z, m| {
            let c = p.colours.colour(IVec3::new(x, y, z));
            assert_eq!(m, 9);
            let x = x + corner.x - 5;
            assert!(if x < 9 { c == 1 } else { x <= 11 || c == 2 }, "{x}: {c}");
            one += u32::from(c == 1);
            two += u32::from(c == 2);
        });
        assert!(one > 800 && two > 800, "{one}, {two}");
    }
}
