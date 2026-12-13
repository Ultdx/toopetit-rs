//! An actor's parts cut (`VoxelWorld.splitDisconnected` on an actor's part, phase 30.6; `flushFragments`, `makeFragment`): the cells taken
//! from a part are the seeds of a search over the pieces of matter beside them, explored whole (a part is a few thousand cells); the piece
//! nearest its bone's head stays the part (`headOf`: an upper arm cut in its middle keeps its shoulder side, whatever the sizes), the
//! others fall: dust under 4 cells, rubble up to `RUBBLE_VOXELS` (a grain per matter), else a body leaving with the part's velocity at its
//! centre (an animated part's: its drive's corner's plus its turn's). The actors look at the joints of the parts that changed at their
//! next step (`ModelActors::step`, `checkCuts`), a piece holding a joint's pivot joined there (`stump`).

use glam::{DVec3, IVec3};
use rapier3d::prelude::Vector;
use rustc_hash::FxHashSet;
use tp_physics::{CollisionFilterMeta, ObjectId};
use tp_voxel::{BrickKey, SparseVolume};

use crate::commands::{Command, CommandOutcome, ModifyReport};
use crate::model_actors::{ActorHit, HitKind, PartPiece, Pose, oracle_mass, to_local_pose, transformed_bounds};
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

/// The cells of `v` in box `[lo, hi)` (inside it) whose matter m has its centre within `reach2[m]` (squared, cells) of `c`, in z, y, x
/// order ([`VoxelWorld::damage_cells`]): a brick looked up once for a row's run of cells in it, air skipped by the run, the box's
/// slices of z on all threads when it is large (a blast of 1.5 m in a regional building's wall: 27 million cells, 80 to 100 ms one by
/// one).
fn sphere_cells(v: &SparseVolume, c: DVec3, lo: [i32; 3], hi: [i32; 3], reach2: &[f64]) -> Vec<IVec3> {
    let slice = |z: i32, out: &mut Vec<IVec3>| {
        let dz = z as f64 + 0.5 - c.z;
        for y in lo[1]..hi[1] {
            let dy = y as f64 + 0.5 - c.y;
            let mut x = lo[0];
            while x < hi[0] {
                let end = ((x | 15) + 1).min(hi[0]);
                let key = BrickKey::from_voxel(x, y, z);
                let (brick, u) = (v.bricks.get(&key), v.uniform_at(key));
                if brick.is_some() || u != 0 {
                    let row = 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                    for x in x..end {
                        let m = brick.map_or(u, |b| b.cells[row + (x & 15) as usize]);
                        if m == 0 {
                            continue;
                        }
                        let dx = x as f64 + 0.5 - c.x;
                        if dx * dx + dy * dy + dz * dz < reach2[m as usize] {
                            out.push(IVec3::new(x, y, z));
                        }
                    }
                }
                x = end;
            }
        }
    };
    let n = (0..3).map(|a| (hi[a] - lo[a]).max(0) as i64).product::<i64>();
    // (rayon on the native targets only: the core crates build for wasm32)
    #[cfg(not(target_arch = "wasm32"))]
    if n > 1 << 18 {
        use rayon::prelude::*;
        let slices: Vec<Vec<IVec3>> = (lo[2]..hi[2])
            .into_par_iter()
            .map(|z| {
                let mut out = Vec::new();
                slice(z, &mut out);
                out
            })
            .collect();
        return slices.concat();
    }
    let _ = n;
    let mut out = Vec::new();
    for z in lo[2]..hi[2] {
        slice(z, &mut out);
    }
    out
}

impl VoxelWorld {
    /// Cells taken from object `oid` (`setVoxel(…, 0)` each, in the order given): its volume, its mass as the oracle's changes it cell by
    /// cell, the cells listed for its island search. The number taken.
    pub fn take_cells(&mut self, oid: ObjectId, cells: &[IVec3]) -> usize {
        let palette = std::sync::Arc::clone(&self.palette);
        let Some(o) = self.objects.get_mut(oid) else { return 0 };
        // (all read before any is written, then written, each a brick looked up once for a run of cells in it: a blast's crater in a
        // regional building takes millions, 40 to 150 ms one by one)
        let mut held = Vec::new();
        o.volume.read_cells(cells, &mut held);
        let taken: Vec<(IVec3, u8)> = cells.iter().zip(&held).filter(|&(_, &m)| m != 0).map(|(&c, &m)| (c, m)).collect();
        if taken.is_empty() {
            return 0;
        }
        let n = taken.len();
        let at: Vec<IVec3> = taken.iter().map(|t| t.0).collect();
        o.volume_mut().clear_cells(&at);
        for &(_, was) in &taken {
            let rho = palette.material(was).map_or(0.0, |m| m.density);
            o.mass += (0.0 - rho) * 1e-6 * 1.0;
        }
        o.removed.extend(at);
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
        if cells.len() <= RUBBLE_VOXELS {
            // (no room for its grains: gone, never a body)
            if self.granular.grains.len() + 4 >= tp_physics::MAX_GRAINS {
                return;
            }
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
        vol.paint = o.volume.paint_from(IVec3::from_array(lo));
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

/// What the Actor tool did (`VoxelWorld::actor_tool`).
#[derive(Debug, Clone, PartialEq)]
pub enum ActorToolOutcome {
    /// A model actor's part was under the ray: that actor gone limp.
    Limp(String),
    /// A voxel character spawned (`actor-spawn/v1`): its id and model.
    Spawned(String),
    /// The spawn refused (the scene declares no such model): the procedural humanoid's active ragdoll instead.
    Fallback { humanoid: u32, refused: String },
}

impl VoxelWorld {
    /// The Actor tool (`tp-app`'s tool 7, `tp-bench gpu --actor-tool`; the port's own, the oracle's page has none): a model actor's part
    /// under the ray made limp, shoved along it (`actor/v1`); else a voxel character `id` spawned where the ray meets the world
    /// (`actor-spawn/v1`: the first of [`crate::ACTOR_TOOL_MODELS`] the world's actors know, facing back along the ray). A scene's own
    /// models are known from its load, others once added (`add_model`: the tools add the first they can read); with none of them, the
    /// procedural humanoid's active ragdoll stands there instead (turned by `camera_yaw`, radians).
    pub fn actor_tool(&mut self, eye: DVec3, fwd: DVec3, id: &str, camera_yaw: f64) -> ActorToolOutcome {
        let hit = self.raycast(eye, fwd, 80.0);
        if let Some(crate::queries::WorldHitTarget::ActorPart(o)) = hit.as_ref().map(|h| &h.target) {
            if let Some(&(ai, _)) = self.model_actors.part_of.get(o) {
                let id = self.model_actors.list[ai].id.clone();
                let push = fwd.normalize_or_zero() * 120.0 + DVec3::new(0.0, 40.0, 0.0);
                self.apply_command(Command::ModelActor(serde_json::json!({
                    "type": "actor/v1", "id": id, "ragdoll": true, "impulse": [push.x, push.y, push.z]
                })));
                return ActorToolOutcome::Limp(id);
            }
        }
        let at = hit.map(|h| h.point + DVec3::new(0.0, 0.04, 0.0)).unwrap_or_else(|| self.find_spawn(eye.x + fwd.x * 4.0, eye.z + fwd.z * 4.0, 0.04));
        // (facing back along the ray: an actor's heading y turns its front to (sin y, cos y))
        let yaw_deg = ((-fwd.x).atan2(-fwd.z).to_degrees() + 360.0) % 360.0;
        let known = crate::ACTOR_TOOL_MODELS.iter().find(|(m, ..)| self.model_actors.model_data.get(*m).is_some_and(|d| d.skeleton.is_some()));
        let &(model, clip, _) = known.unwrap_or(&crate::ACTOR_TOOL_MODELS[1]);
        let spawn = serde_json::json!({
            "type": "actor-spawn/v1", "id": id, "model": model, "clip": clip, "position": [at.x, at.y, at.z], "yaw": yaw_deg
        });
        let refused = match self.apply_command(Command::ModelActor(spawn)) {
            CommandOutcome::Refused(e) => e,
            _ if self.model_actors.index_of(id).is_some() => return ActorToolOutcome::Spawned(format!("{id}: {model}")),
            _ => format!("Actor {id}: already there"),
        };
        let humanoid = self.spawn_humanoid(at, camera_yaw);
        self.apply_command(Command::ActorRagdoll { actor_id: humanoid, active: true, impulse: Some(DVec3::new(0.0, 0.5, 0.0)) });
        ActorToolOutcome::Fallback { humanoid, refused }
    }

    /// The matter of a sphere taken from an actor's part (`VoxelObject.damage`: `local` its centre in the part's frame, m): matter m
    /// goes where energy (1 − d / r) > 0.35 hardness, within r (1 − 0.35 hardness / energy) of the centre, cell centres compared. The
    /// cells taken (listed for its island search).
    pub fn damage_part(&mut self, oid: ObjectId, local: DVec3, radius: f64, energy: f64) -> usize {
        let cells = self.damage_cells(oid, local, radius, energy);
        self.take_cells(oid, &cells)
    }

    /// The cells [`Self::damage_part`] takes, not taken yet.
    pub(crate) fn damage_cells(&self, oid: ObjectId, local: DVec3, radius: f64, energy: f64) -> Vec<IVec3> {
        let Some(o) = self.objects.get(oid) else { return Vec::new() };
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
        sphere_cells(&o.volume, c, lo, hi, &reach2)
    }

    /// Where the page saw kinematic object `oid` at fractional step `tick` (`VoxelWorld.poseSeen`):
    /// for an animated actor part, recomputed from its clip (`ModelActors::pose_at`); `None` if `tick` is `None`,
    /// not `Mode::Kinematic`, limp, or older than the history ring.
    pub fn pose_seen(&mut self, oid: ObjectId, tick: Option<f64>) -> Option<Pose> {
        let t = tick?;
        if self.objects.get(oid).is_none_or(|o| o.mode != Mode::Kinematic) {
            return None;
        }
        self.model_actors.pose_at(oid, t)
    }

    /// Record a hit on an actor's part (`VoxelWorld.noteHit`). No-op if `oid` is not an actor's part.
    pub fn note_hit(&mut self, oid: ObjectId, point: [f64; 3], local: [f64; 3], kind: HitKind, cells: u64) {
        self.model_actors.note_hit(self.tick, oid, point, local, kind, cells);
    }

    /// Drain actor hits recorded since the last call (`world.actorHits.splice(0)`).
    pub fn take_actor_hits(&mut self) -> Vec<ActorHit> {
        self.model_actors.take_hits()
    }

    /// All parts of the actor reached by a sphere of `radius` m at `point` aimed at `oid` (`local` in it) at step `tick`
    /// (`VoxelWorld.reach` -> `Actors.reach`).
    pub fn reach_actor(
        &mut self,
        oid: ObjectId,
        local: [f64; 3],
        radius: f64,
        point: [f64; 3],
        tick: Option<f64>,
    ) -> Vec<(ObjectId, [f64; 3])> {
        self.model_actors.reach(oid, local, radius, point, tick, &self.objects)
    }

    /// Local point of world `point` inside object `oid` at optional past step `tick` (`pose_seen` fallback to current pose).
    fn local_at(&mut self, oid: ObjectId, point: DVec3, tick: Option<f64>) -> Option<[f64; 3]> {
        if let Some(seen) = self.pose_seen(oid, tick) {
            return Some(to_local_pose(point.to_array(), seen));
        }
        let o = self.objects.get(oid)?;
        let q = [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w];
        Some(to_local_pose(point.to_array(), (o.position.to_array(), q)))
    }

    /// Dig an actor part (and any neighbouring parts of the same actor reached at `tick`; `voxel-world.ts:dig`).
    pub fn dig_part_at(&mut self, oid: ObjectId, point: DVec3, local: DVec3, radius_m: f64, energy: f64, tick: Option<f64>) -> u64 {
        let reached = self.model_actors.reach(oid, local.to_array(), radius_m, point.to_array(), tick, &self.objects);
        let mut total = 0u64;
        for (part_oid, part_local) in reached {
            let n = self.damage_part(part_oid, DVec3::from_array(part_local), radius_m, energy) as u64;
            total += n;
            self.note_hit(part_oid, point.to_array(), part_local, HitKind::Dig, n);
        }
        total
    }

    /// Shoot an actor part (and any neighbouring parts reached at `tick`; `voxel-world.ts:shoot`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn shoot_part_at(
        &mut self,
        oid: ObjectId,
        point: DVec3,
        direction: DVec3,
        local: Option<DVec3>,
        radius_m: f64,
        energy: f64,
        impulse: f64,
        tick: Option<f64>,
    ) -> ModifyReport {
        let Some(local_arr) = local.map(|v| v.to_array()).or_else(|| self.local_at(oid, point, tick)) else {
            return ModifyReport::default();
        };
        let reached = self.model_actors.reach(oid, local_arr, radius_m, point.to_array(), tick, &self.objects);
        let mut report = ModifyReport::default();
        for (part_oid, part_local) in reached {
            let n = self.damage_part(part_oid, DVec3::from_array(part_local), radius_m, energy) as u64;
            report.cells_changed += n;
            if n > 0 {
                report.objects_touched += 1;
            }
            self.note_hit(part_oid, point.to_array(), part_local, HitKind::Shoot, n);
        }
        let dir = direction.normalize_or_zero();
        if let Some(h) = self.objects.get(oid).and_then(|o| o.body) {
            self.physics.apply_impulse_at_point(h, point, dir * impulse);
        }
        report
    }

    /// Evaluate an explosion on all actor parts at optional past step `tick` (`voxel-world.ts:3471-3485`):
    /// tests each part's bounds at `pose_seen(id, tick)` against `radius_m`, notes a `HitKind::Explode` (`cells = 0`),
    /// and carves its crater with `damage_part`.
    pub(crate) fn explode_actor_parts(&mut self, center: DVec3, radius_m: f64, energy: f64, tick: Option<f64>) -> u64 {
        let ids: Vec<ObjectId> = self.objects.keys().filter(|id| self.model_actors.part_of.contains_key(id)).collect();
        let c_arr = center.to_array();
        let mut removed = 0u64;
        for oid in ids {
            let seen = self.pose_seen(oid, tick);
            let Some((lo, hi, local)) = self.objects.get(oid).map(|o| {
                let d = o.volume.dims;
                let hi_m = [d.x as f64 * 0.01, d.y as f64 * 0.01, d.z as f64 * 0.01];
                let (lo, hi, local) = if let Some(pose) = seen {
                    let (a, b) = transformed_bounds(hi_m, pose.0, pose.1);
                    (DVec3::from_array(a), DVec3::from_array(b), to_local_pose(c_arr, pose))
                } else {
                    let q = [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w];
                    let p = o.position.to_array();
                    let (a, b) = transformed_bounds(hi_m, p, q);
                    (DVec3::from_array(a), DVec3::from_array(b), to_local_pose(c_arr, (p, q)))
                };
                (lo, hi, local)
            }) else {
                continue;
            };
            let closest = center.clamp(lo, hi);
            let dist = (closest - center).length();
            if dist > radius_m {
                continue;
            }
            self.note_hit(oid, c_arr, local, HitKind::Explode, 0);
            removed += self.damage_part(oid, DVec3::from_array(local), radius_m, energy) as u64;
        }
        removed
    }

    /// Push an object (`push/v1`): notes `HitKind::Push` on actor parts (animated or limp) when `note_hit` is true,
    /// then applies the impulse if the object has a dynamic body.
    pub fn push_object(&mut self, object: ObjectId, point: Option<DVec3>, impulse: DVec3, note_hit: bool) -> CommandOutcome {
        if note_hit {
            if let Some((pt, local)) = self.objects.get(object).map(|o| {
                let pt = point.unwrap_or(o.position);
                let q = [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w];
                let l = to_local_pose(pt.to_array(), (o.position.to_array(), q));
                (pt.to_array(), l)
            }) {
                self.note_hit(object, pt, local, HitKind::Push, 0);
            }
        }
        if let Some(h) = self.objects.get(object).and_then(|o| o.body) {
            if let Some(pt) = point {
                self.physics.apply_impulse_at_point(h, pt, impulse);
                if note_hit {
                    self.kick_soft(object, pt, impulse);
                }
            } else if let Some(rb) = self.physics.bodies.get_mut(h) {
                rb.apply_impulse(Vector::new(impulse.x as f32, impulse.y as f32, impulse.z as f32), true);
            }
            CommandOutcome::Ok
        } else {
            CommandOutcome::Refused("Target object has no dynamic body".into())
        }
    }

    /// Execute a command aimed at fractional step `tick` (`Command::Aimed`).
    pub(crate) fn apply_aimed(
        &mut self,
        tick: f64,
        aimed_object: Option<ObjectId>,
        local: Option<DVec3>,
        energy_override: Option<f64>,
        cmd: Command,
    ) -> CommandOutcome {
        match cmd {
            Command::Dig { center, radius_m, material: None } => {
                self.note_water_edit(center, radius_m + 0.1);
                if let Some(oid) = aimed_object.filter(|id| self.model_actors.part_of.contains_key(id)) {
                    let Some(l) = local.or_else(|| self.local_at(oid, center, Some(tick)).map(DVec3::from_array)) else {
                        return CommandOutcome::Modify(ModifyReport::default());
                    };
                    let cells = self.dig_part_at(oid, center, l, radius_m, energy_override.unwrap_or(3.0), Some(tick));
                    return CommandOutcome::Modify(ModifyReport {
                        cells_changed: cells,
                        objects_touched: usize::from(cells > 0),
                        ..Default::default()
                    });
                }
                // No target part specified: dig any actor parts whose pose at `tick` overlaps the sphere, plus normal world dig.
                let energy = energy_override.unwrap_or(3.0);
                let ids: Vec<ObjectId> = self.objects.keys().filter(|id| self.model_actors.part_of.contains_key(id)).collect();
                let c_arr = center.to_array();
                let mut cells = 0u64;
                let mut touched = 0usize;
                for oid in ids {
                    let seen = self.pose_seen(oid, Some(tick));
                    let Some((lo, hi, l)) = self.objects.get(oid).map(|o| {
                        let d = o.volume.dims;
                        let hi_m = [d.x as f64 * 0.01, d.y as f64 * 0.01, d.z as f64 * 0.01];
                        let pose = seen.unwrap_or_else(|| (o.position.to_array(), [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w]));
                        let (a, b) = transformed_bounds(hi_m, pose.0, pose.1);
                        (DVec3::from_array(a), DVec3::from_array(b), to_local_pose(c_arr, pose))
                    }) else {
                        continue;
                    };
                    if (center.clamp(lo, hi) - center).length() <= radius_m {
                        let n = self.damage_part(oid, DVec3::from_array(l), radius_m, energy) as u64;
                        self.note_hit(oid, c_arr, l, HitKind::Dig, n);
                        cells += n;
                        if n > 0 {
                            touched += 1;
                        }
                    }
                }
                CommandOutcome::Modify(ModifyReport { cells_changed: cells, objects_touched: touched, ..Default::default() })
            }
            Command::Bullet { point, direction, radius_m, energy, impulse, object } => {
                let target = object.or(aimed_object);
                let e = energy_override.unwrap_or(energy);
                CommandOutcome::Modify(self.bullet_hit_at(point, direction, radius_m, e, impulse, target, local, Some(tick)))
            }
            Command::Explode { center, radius_m, force, ignite, seed } => {
                self.note_water_edit(center, radius_m + 0.1);
                CommandOutcome::Explode(self.explode_at(center, radius_m, force, ignite, seed, Some(tick)))
            }
            other => self.apply_command(other),
        }
    }
}

#[cfg(test)]
mod sphere_cells_tests {
    use glam::{DVec3, IVec3};
    use tp_voxel::{BrickKey, SparseVolume};

    use super::sphere_cells;

    /// The cells as `damage_cells` listed them before (each read with `get`), in the same order.
    fn one_by_one(v: &SparseVolume, c: DVec3, lo: [i32; 3], hi: [i32; 3], reach2: &[f64]) -> Vec<IVec3> {
        let mut cells = Vec::new();
        for z in lo[2]..hi[2] {
            let dz = z as f64 + 0.5 - c.z;
            for y in lo[1]..hi[1] {
                let dy = y as f64 + 0.5 - c.y;
                for x in lo[0]..hi[0] {
                    let m = v.get(x, y, z);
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
        cells
    }

    /// A blast's cells by runs of bricks (on all threads past 2^18 cells) are those read one by one, in the same order: uniform, detailed
    /// and clipped bricks, matters of different reach, a sphere cut by the volume's sides.
    #[test]
    fn a_craters_cells_by_runs_of_bricks_are_those_read_one_by_one() {
        let mut v = SparseVolume::new(IVec3::new(150, 90, 170));
        for bz in 0..11u32 {
            for by in 0..6u32 {
                for bx in 0..10u32 {
                    let key = BrickKey::new(bx, by, bz);
                    match (bx * 3 + by * 5 + bz) % 4 {
                        0 => v.set_uniform(key, 1 + (bx % 3) as u8),
                        1 => {
                            for i in 0..4096i32 {
                                let (x, y, z) = (bx as i32 * 16 + i % 16, by as i32 * 16 + (i / 16) % 16, bz as i32 * 16 + i / 256);
                                if (x * 7 + y * 13 + z * 3) % 4 != 0 {
                                    v.set(x, y, z, 1 + ((x + 2 * y + z) % 3) as u8);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        let reach2: Vec<f64> = (0..256).map(|m| match m {
            1 => 60.0f64.powi(2),
            2 => 45.0f64.powi(2),
            3 => -1.0,
            _ => 70.0f64.powi(2),
        }).collect();
        for (c, r) in [(DVec3::new(75.3, 40.7, 88.1), 70.0), (DVec3::new(10.5, 85.2, 160.9), 60.0), (DVec3::new(30.0, 20.0, 30.0), 8.0)] {
            let lo = [(c.x - r).floor().max(0.0) as i32, (c.y - r).floor().max(0.0) as i32, (c.z - r).floor().max(0.0) as i32];
            let hi = [((c.x + r).ceil() as i32).min(150), ((c.y + r).ceil() as i32).min(90), ((c.z + r).ceil() as i32).min(170)];
            let fast = sphere_cells(&v, c, lo, hi, &reach2);
            assert!(fast.len() > 100, "{} cells", fast.len());
            assert_eq!(fast, one_by_one(&v, c, lo, hi, &reach2));
        }
    }
}
