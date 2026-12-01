//! An actor's parts cut (`VoxelWorld.splitDisconnected` on an actor's part, phase 30.6; `flushFragments`, `makeFragment`): the cells taken
//! from a part are the seeds of a search over the pieces of matter beside them, explored whole (a part is a few thousand cells); the piece
//! nearest its bone's head stays the part (`headOf`: an upper arm cut in its middle keeps its shoulder side, whatever the sizes), the
//! others fall: dust under 4 cells, rubble up to `RUBBLE_VOXELS` (a grain per matter), else a body leaving with the part's velocity at its
//! centre (an animated part's: its drive's corner's plus its turn's). The actors look at the joints of the parts that changed at their
//! next step (`ModelActors::step`, `checkCuts`), a piece holding a joint's pivot joined there (`stump`).

use glam::{DVec3, IVec3};
use rustc_hash::FxHashSet;
use tp_physics::{CollisionFilterMeta, ObjectId};
use tp_voxel::SparseVolume;

use crate::model_actors::{PartPiece, oracle_mass};
use crate::object::{Mode, VoxelObject};
use crate::world::{RUBBLE_VOXELS, VoxelWorld};

/// The pieces of matter of `v` beside the seeds (6 neighbours each), each explored whole (`detachedIslands` with `finishAll`): their
/// cells (x, y, z, matter), in the order their first seed reached them.
pub fn pieces_beside(v: &SparseVolume, seeds: &[IVec3]) -> Vec<Vec<[i32; 4]>> {
    const N: [[i32; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
    let d = v.dims;
    let key = |x: i32, y: i32, z: i32| (x as i64) + d.x as i64 * (y as i64 + d.y as i64 * z as i64);
    let mut seen: FxHashSet<i64> = FxHashSet::default();
    let mut out = Vec::new();
    for s in seeds {
        for n in N {
            let (x, y, z) = (s.x + n[0], s.y + n[1], s.z + n[2]);
            let m = v.get(x, y, z);
            if m == 0 || !seen.insert(key(x, y, z)) {
                continue;
            }
            let mut piece = vec![[x, y, z, m as i32]];
            let mut i = 0;
            while i < piece.len() {
                let [px, py, pz, _] = piece[i];
                for n in N {
                    let (qx, qy, qz) = (px + n[0], py + n[1], pz + n[2]);
                    let m = v.get(qx, qy, qz);
                    if m != 0 && seen.insert(key(qx, qy, qz)) {
                        piece.push([qx, qy, qz, m as i32]);
                    }
                }
                i += 1;
            }
            out.push(piece);
        }
    }
    out
}

impl VoxelWorld {
    /// Cells taken from object `oid` (`setVoxel(…, 0)` each, in the order given): its volume, its mass as the oracle's changes it cell by
    /// cell, the cells listed for its island search. The number taken.
    pub fn take_cells(&mut self, oid: ObjectId, cells: &[IVec3]) -> usize {
        let palette = std::sync::Arc::clone(&self.palette);
        let Some(o) = self.objects.get_mut(oid) else { return 0 };
        let mut n = 0;
        let mut taken = Vec::new();
        for c in cells {
            let was = o.volume.get(c.x, c.y, c.z);
            if was == 0 {
                continue;
            }
            taken.push((*c, was));
        }
        if taken.is_empty() {
            return 0;
        }
        let v = o.volume_mut();
        for &(c, _) in &taken {
            v.set(c.x, c.y, c.z, 0);
            n += 1;
        }
        for &(_, was) in &taken {
            let rho = palette.material(was).map_or(0.0, |m| m.density);
            o.mass += (0.0 - rho) * 1e-6 * 1.0;
        }
        o.removed.extend(taken.iter().map(|t| t.0));
        if o.mode == Mode::Static {
            self.static_objects_dirty = true;
        }
        n
    }

    /// The actors' parts cut since the last look (`splitDisconnected` on them): what no longer holds to the piece nearest the part's
    /// bone's head falls.
    pub fn split_actor_parts(&mut self) {
        let mut cut: Vec<(usize, usize, ObjectId)> = self
            .model_actors
            .part_of
            .iter()
            .filter(|(o, _)| self.objects.get(**o).is_some_and(|x| !x.removed.is_empty()))
            .map(|(o, &(a, k))| (a, k, *o))
            .collect();
        if cut.is_empty() {
            return;
        }
        cut.sort_unstable_by_key(|c| (c.0, c.1));
        for (_, _, oid) in cut {
            let removed = std::mem::take(&mut self.objects[oid].removed);
            if self.objects[oid].volume.solid_count == 0 {
                continue;
            }
            let head = self.model_actors.head_of(oid);
            let mut pieces = pieces_beside(&self.objects[oid].volume, &removed);
            let falling: Vec<Vec<[i32; 4]>> = match head {
                // (the piece nearest its bone's head stays, the others fall; ties: the larger first)
                Some(h) if pieces.len() > 1 => {
                    let near = |p: &Vec<[i32; 4]>| {
                        p.iter().fold(f64::INFINITY, |m, c| m.min((c[0] as f64 - h[0]).powi(2) + (c[1] as f64 - h[1]).powi(2) + (c[2] as f64 - h[2]).powi(2)))
                    };
                    let mut keyed: Vec<(f64, Vec<[i32; 4]>)> = pieces.drain(..).map(|p| (near(&p), p)).collect();
                    keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(b.1.len().cmp(&a.1.len())));
                    keyed.into_iter().skip(1).map(|e| e.1).collect()
                }
                // (no bone: the largest stays)
                None if pieces.len() > 1 => {
                    pieces.sort_by_key(|p| std::cmp::Reverse(p.len()));
                    pieces.into_iter().skip(1).collect()
                }
                _ => Vec::new(),
            };
            for cells in falling {
                self.drop_part_piece(oid, cells);
            }
        }
    }

    /// A piece cut off part `oid` (`flushFragments`): out of the part (its mass as the oracle's, cell by cell), dust under 4 cells, rubble
    /// up to `RUBBLE_VOXELS`, else a body (`makeFragment`).
    fn drop_part_piece(&mut self, oid: ObjectId, cells: Vec<[i32; 4]>) {
        let palette = std::sync::Arc::clone(&self.palette);
        {
            let o = &mut self.objects[oid];
            let v = o.volume_mut();
            for c in &cells {
                v.set(c[0], c[1], c[2], 0);
            }
            for c in &cells {
                let rho = palette.material(c[3] as u8).map_or(0.0, |m| m.density);
                o.mass += (0.0 - rho) * 1e-6 * 1.0;
            }
        }
        if cells.len() < 4 {
            return;
        }
        let o = &self.objects[oid];
        let to_world = |o: &VoxelObject, l: [f64; 3]| o.position + o.rotation * DVec3::from_array(l);
        if cells.len() <= RUBBLE_VOXELS && self.granular.grains.len() + 4 < tp_physics::MAX_GRAINS {
            let mut by: Vec<(u8, DVec3, u32)> = Vec::new();
            for c in &cells {
                let at = DVec3::new(c[0] as f64 + 0.5, c[1] as f64 + 0.5, c[2] as f64 + 0.5);
                match by.iter_mut().find(|b| b.0 == c[3] as u8) {
                    Some(b) => {
                        b.1 += at;
                        b.2 += 1;
                    }
                    None => by.push((c[3] as u8, at, 1)),
                }
            }
            let vel = o.velocity;
            for (m, sum, n) in by {
                let at = to_world(o, (sum / n as f64 * 0.01).to_array());
                self.granular.spawn_grain(at, vel, self.tick, m, n, 0);
            }
            return;
        }
        let mut lo = [i32::MAX; 3];
        let mut hi = [0i32; 3];
        for c in &cells {
            for a in 0..3 {
                lo[a] = lo[a].min(c[a]);
                hi[a] = hi[a].max(c[a] + 1);
            }
        }
        let mut vol = SparseVolume::new(IVec3::new(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]));
        for c in &cells {
            vol.set(c[0] - lo[0], c[1] - lo[1], c[2] - lo[2], c[3] as u8);
        }
        // (its parent's corner, rotation and velocity; an animated part's: its drive's velocity at the piece's centre)
        let (p, q) = ([o.position.x, o.position.y, o.position.z], [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w]);
        let rotate = |v: [f64; 3]| tp_scene::models::pose::rotate_to(v[0], v[1], v[2], &q);
        let corner = rotate([lo[0] as f64 * 0.01, lo[1] as f64 * 0.01, lo[2] as f64 * 0.01]);
        let at = DVec3::new(p[0] + corner[0], p[1] + corner[1], p[2] + corner[2]);
        let mut vel = o.velocity;
        let ang = o.angular_velocity;
        if o.mode == Mode::Kinematic {
            let c = rotate([(lo[0] + hi[0]) as f64 * 0.005, (lo[1] + hi[1]) as f64 * 0.005, (lo[2] + hi[2]) as f64 * 0.005]);
            let r = [p[0] + c[0] - p[0], p[1] + c[1] - p[1], p[2] + c[2] - p[2]];
            let (v, w) = (o.velocity, o.angular_velocity);
            vel = DVec3::new(v.x + w.y * r[2] - w.z * r[1], v.y + w.z * r[0] - w.x * r[2], v.z + w.x * r[1] - w.y * r[0]);
        }
        let rot = o.rotation;
        let name = format!("{}-piece-{}", o.name, self.model_actors.pieces.len() + 1);
        let id = self.objects.insert_with_key(|id| {
            let mut x = VoxelObject::new(id, name, Mode::Rigid, vol);
            x.position = at;
            x.rotation = rot;
            x.velocity = vel;
            x.angular_velocity = ang;
            x.fragment = true;
            x.broken_of = Some(oid);
            x.mass = oracle_mass(&x.volume, &palette);
            x
        });
        self.model_actors.pieces.push(PartPiece { object: id, parent: oid, cut_at: lo, born: self.tick });
        let group = self.spawn_group_seq;
        self.spawn_group_seq += 1;
        if self.attach_dynamic_body(id, vel, ang, true).is_some() {
            self.physics.filter_meta.insert(
                id,
                CollisionFilterMeta { object: Some(id), is_fragment: true, born_tick: self.tick, parent_id: Some(oid), spawn_group: group, ..Default::default() },
            );
        }
    }
}

impl VoxelWorld {
    /// The matter of a sphere taken from an actor's part (`VoxelObject.damage`: `local` its centre in the part's frame, m): matter m
    /// goes where energy (1 − d / r) > 0.35 hardness, within r (1 − 0.35 hardness / energy) of the centre, cell centres compared. The
    /// cells taken (listed for its island search).
    pub fn damage_part(&mut self, oid: ObjectId, local: DVec3, radius: f64, energy: f64) -> usize {
        let Some(o) = self.objects.get(oid) else { return 0 };
        let reach2: Vec<f64> = (0..=255u8)
            .map(|m| {
                let h = self.palette.material(m).map_or(0.0, |x| x.hardness);
                let q = 1.0 - (0.35 * h) / energy;
                let r = radius * 100.0;
                if q > 0.0 { r * r * q.min(1.0) * q.min(1.0) } else { -1.0 }
            })
            .collect();
        let c = local * 100.0;
        let r = radius * 100.0;
        let d = o.volume.dims;
        let lo = [(c.x - r).floor().max(0.0) as i32, (c.y - r).floor().max(0.0) as i32, (c.z - r).floor().max(0.0) as i32];
        let hi = [((c.x + r).ceil() as i32).min(d.x), ((c.y + r).ceil() as i32).min(d.y), ((c.z + r).ceil() as i32).min(d.z)];
        let mut cells = Vec::new();
        for z in lo[2]..hi[2] {
            let dz = z as f64 + 0.5 - c.z;
            for y in lo[1]..hi[1] {
                let dy = y as f64 + 0.5 - c.y;
                for x in lo[0]..hi[0] {
                    let m = o.volume.get(x, y, z);
                    if m == 0 {
                        continue;
                    }
                    let dx = x as f64 + 0.5 - c.x;
                    if dx * dx + dy * dy + dz * dz < reach2[m as usize] {
                        cells.push(IVec3::new(x, y, z));
                    }
                }
            }
        }
        self.take_cells(oid, &cells)
    }
}
