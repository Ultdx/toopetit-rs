//! A vehicle of another scene added to a running world ([`VoxelWorld::add_vehicle`], from a [`VehicleKit`] read by
//! `tp_scene::read_scene_vehicle` on this world's palette): its chassis and parts made where asked, mounted as a scene's vehicle is
//! (`make_vehicle`), its scene's palette entries taken first.

use glam::{DQuat, DVec3};
use rustc_hash::FxHashMap;
use tp_physics::{ObjectId, VehicleSpec};
use tp_scene::ObjectMode;
use tp_scene::vehicles::VehicleKit;

use crate::object::Mode;
use crate::world::VoxelWorld;

/// How a world reads a vehicle of another scene (the scene, its object's id, this world's palette): from its host's files.
#[derive(Clone)]
pub struct KitSource(pub std::sync::Arc<dyn Fn(&str, &str, &tp_voxel::Palette) -> Result<std::sync::Arc<VehicleKit>, String> + Send + Sync>);

impl std::fmt::Debug for KitSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("KitSource")
    }
}

/// The vehicles a world holds at most by `Command::AddVehicle` (each a body with its wheels' rays and its ruts at every step).
pub const VEHICLES_MOST: usize = 48;

/// Why a vehicle was not added: the world's palette is no longer the one the kit was read on (read it again), or another reason.
#[derive(Debug, Clone, PartialEq)]
pub enum VehicleRefused {
    ReadAgain,
    Refused(String),
}

impl std::fmt::Display for VehicleRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ReadAgain => write!(f, "the vehicle was read on another palette: read it again"),
            Self::Refused(why) => write!(f, "{why}"),
        }
    }
}

/// A vehicle added: its number, its chassis' object, whether the world's palette grew for it (the renderer then takes it again).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AddedVehicle {
    pub id: u32,
    pub object: ObjectId,
    pub palette_grew: bool,
}

impl VoxelWorld {
    /// Vehicle `kit` added, named `name` (its parts `name/<their scene id>`): its chassis' centre over `at`, its lowest point (a wheel's
    /// bottom) at its height, its front turned toward `heading` (degrees: toward (sin, cos)). Refused when an object has that name, when its spec is not read, or when
    /// the world's palette is no longer the one the kit was read on (read it again).
    pub fn add_vehicle(&mut self, kit: &VehicleKit, name: &str, at: DVec3, heading: f64) -> Result<AddedVehicle, VehicleRefused> {
        let no = |why: String| VehicleRefused::Refused(why);
        if self.objects.values().any(|o| o.name == name) {
            return Err(no(format!("{name}: already there")));
        }
        let (mine, its) = (&*self.palette, &kit.palette);
        let same = its.len() >= mine.len() && (0..mine.len()).all(|i| {
            let i = i as u8;
            mine.material(i).map(|m| &m.id) == its.material(i).map(|m| &m.id)
        }) && mine.own().len() <= its.own().len() && mine.own().iter().zip(its.own()).all(|(a, b)| a == b);
        if !same {
            return Err(VehicleRefused::ReadAgain);
        }
        let spec: VehicleSpec = serde_json::from_value(kit.spec.clone()).map_err(|e| no(format!("{}: vehicle not read ({e})", kit.id)))?;
        let chassis = kit.objects.first().filter(|b| b.id == kit.id).ok_or_else(|| no(format!("{}: no chassis", kit.id)))?;
        let grew = its.len() > mine.len() || its.looks().len() > mine.looks().len();
        if grew {
            self.take_palette(kit.palette.clone());
        }
        // (the kit turned about its chassis' centre at the height of its lowest point: its heading in its scene to the one asked)
        let d = chassis.dims;
        let mut base = DVec3::from_array(chassis.position) + chassis.rotation * DVec3::new(d[0] as f64, d[1] as f64, d[2] as f64) * 0.005;
        base.y = kit.objects.iter().map(|b| lowest(b.position, b.rotation, b.dims)).fold(f64::INFINITY, f64::min);
        let front = chassis.rotation * DVec3::Z;
        let was = front.x.atan2(front.z);
        let turn = DQuat::from_rotation_y(heading.to_radians() - was);
        let mut ids: FxHashMap<String, ObjectId> = FxHashMap::default();
        for (k, b) in kit.objects.iter().enumerate() {
            let Some(volume) = b.volume.clone() else { continue };
            let mode = match b.mode {
                ObjectMode::Static => Mode::Static,
                ObjectMode::Rigid => Mode::Rigid,
                ObjectMode::Soft => Mode::Soft,
                ObjectMode::Kinematic => Mode::Kinematic,
            };
            let position = at + turn * (DVec3::from_array(b.position) - base);
            let rotation = (turn * b.rotation).normalize();
            let label = if k == 0 { name.to_string() } else { format!("{name}/{}", b.id) };
            let oid = self.add_object_with_density_scale(label, mode, volume, position, rotation, b.density_scale);
            ids.insert(b.id.clone(), oid);
        }
        let oid = *ids.get(&kit.id).ok_or_else(|| no(format!("{}: its chassis has no volume", kit.id)))?;
        let Some(body) = self.objects.get(oid).and_then(|o| o.body) else {
            for (_, o) in ids {
                self.remove_object(o);
            }
            return Err(no(format!("{}: its chassis is not a body", kit.id)));
        };
        let id = self.make_vehicle(oid, body, spec, &ids);
        Ok(AddedVehicle { id, object: oid, palette_grew: grew })
    }

    /// `Command::AddVehicle`: the vehicle read ([`VoxelWorld::vehicle_kits`]), put near `near` where it fits ([`Self::find_vehicle_spawn`]).
    pub(crate) fn add_vehicle_near(&mut self, scene: &str, vehicle: &str, name: Option<String>, near: DVec3, heading: f64) -> crate::commands::CommandOutcome {
        use crate::commands::CommandOutcome as Out;
        if !near.is_finite() || !heading.is_finite() {
            return Out::Refused("AddVehicle: a point and a heading expected".into());
        }
        if self.vehicles.len() >= VEHICLES_MOST {
            return Out::Refused(format!("{VEHICLES_MOST} vehicles at most"));
        }
        let Some(source) = self.vehicle_kits.clone() else { return Out::Refused("This world reads no vehicle of another scene".into()) };
        let kit = match (source.0)(scene, vehicle, &self.palette) {
            Ok(k) => k,
            Err(why) => return Out::Refused(why),
        };
        self.refresh_statics();
        let Some(at) = self.find_vehicle_spawn(near, heading, &kit) else { return Out::Refused(format!("No clear place for {vehicle} here")) };
        let name = name.unwrap_or_else(|| {
            loop {
                self.added_vehicles += 1;
                let n = format!("{vehicle}-{}", self.added_vehicles);
                if !self.objects.values().any(|o| o.name == n) {
                    break n;
                }
            }
        });
        match self.add_vehicle(&kit, &name, at + DVec3::Y * 0.05, heading) {
            Ok(v) => Out::Spawned(v.object),
            Err(e) => Out::Refused(e.to_string()),
        }
    }

    /// The palette grown by what another world's has beyond it (`PaletteState`: its server's, its save's): whether it grew; an error when
    /// the two disagree on an entry both have.
    pub fn grow_palette(&mut self, state: &tp_voxel::PaletteState) -> Result<bool, String> {
        let mut p = (*self.palette).clone();
        p.apply_state(state).map_err(|e| e.to_string())?;
        // Filling a reserved regional gap can leave all three table sizes unchanged.
        let grew = p.version() != self.palette.version();
        if grew {
            self.take_palette(p);
        }
        Ok(grew)
    }

    /// Search concentric rings around `near` for a clear, reasonably flat surface that fits `kit`
    /// oriented along `heading` (degrees) without clipping into trees, rocks, buildings, or cliffs.
    /// Returns the world point for the vehicle's lowest point, or `None` if no suitable spot exists.
    pub fn find_vehicle_spawn(&mut self, near: DVec3, heading: f64, kit: &VehicleKit) -> Option<DVec3> {
        let chassis = kit.objects.first().filter(|b| b.id == kit.id)?;
        let d = chassis.dims;
        let mut base = DVec3::from_array(chassis.position) + chassis.rotation * DVec3::new(d[0] as f64, d[1] as f64, d[2] as f64) * 0.005;
        base.y = kit.objects.iter().map(|b| lowest(b.position, b.rotation, b.dims)).fold(f64::INFINITY, f64::min);
        let front = chassis.rotation * DVec3::Z;
        let was = front.x.atan2(front.z);
        let turn = DQuat::from_rotation_y(heading.to_radians() - was);

        // Compute rotated local AABB of the entire kit relative to `base`.
        let mut local_lo = DVec3::splat(f64::INFINITY);
        let mut local_hi = DVec3::splat(f64::NEG_INFINITY);
        for b in &kit.objects {
            let sz = DVec3::new(b.dims[0] as f64, b.dims[1] as f64, b.dims[2] as f64) * 0.01;
            let pos = DVec3::from_array(b.position);
            for k in 0..8 {
                let c = DVec3::new(
                    if k & 1 == 0 { 0.0 } else { sz.x },
                    if k & 2 == 0 { 0.0 } else { sz.y },
                    if k & 4 == 0 { 0.0 } else { sz.z },
                );
                let p = turn * (pos + b.rotation * c - base);
                local_lo = local_lo.min(p);
                local_hi = local_hi.max(p);
            }
        }
        if !local_lo.x.is_finite() {
            return None;
        }

        let is_boat = serde_json::from_value::<VehicleSpec>(kit.spec.clone())
            .is_ok_and(|s| s.kind == tp_physics::VehicleKind::Plane && s.wheels.is_empty());

        let sample_ground = |w: &Self, x: f64, z: f64| -> Option<f64> {
            if let Some((h, _)) = w.terrain.column_surface(x, z) {
                return Some(h);
            }
            if let Some(h) = w.terrain.pristine_top_at(x, z) {
                return Some(h);
            }
            // Fallback for indoor/floor-object scenes without terrain relief (e.g. `lab`).
            let from = DVec3::new(x, near.y + 4.0, z);
            let mut cur = w.static_matter.cursor();
            cur.prepare(DVec3::new(x - 0.1, near.y - 8.0, z - 0.1), DVec3::new(x + 0.1, near.y + 4.1, z + 0.1), true, |_| false, false);
            cur.ray(from, DVec3::NEG_Y, 12.0, false).map(|h| from.y - h.t)
        };

        let radii = [0.0f64, 2.0, 4.0, 6.5, 9.5, 13.0];
        let origin = self.terrain.origin;
        for &r in &radii {
            let steps = if r == 0.0 { 1 } else { 12 };
            for i in 0..steps {
                let ang = heading.to_radians() + (i as f64) * (std::f64::consts::TAU / steps as f64);
                let cx = near.x + r * ang.sin();
                let cz = near.z + r * ang.cos();

                let pts = [
                    (cx, cz),
                    (cx + local_lo.x, cz + local_lo.z),
                    (cx + local_hi.x, cz + local_lo.z),
                    (cx + local_lo.x, cz + local_hi.z),
                    (cx + local_hi.x, cz + local_hi.z),
                ];
                let mut min_h = f64::INFINITY;
                let mut max_h = f64::NEG_INFINITY;
                let mut ok = true;
                for (px, pz) in pts {
                    let Some(h) = sample_ground(self, px, pz) else {
                        ok = false;
                        break;
                    };
                    min_h = min_h.min(h);
                    max_h = max_h.max(h);
                }
                if !ok {
                    continue;
                }
                if !is_boat && max_h - min_h > 0.65 {
                    continue;
                }
                if !is_boat && self.sea_level.is_some_and(|sl| min_h < sl - 0.15) {
                    continue;
                }
                let spawn_y = if is_boat {
                    self.sea_level.map_or(max_h, |sl| sl.max(max_h))
                } else {
                    max_h
                };

                // Ensure clearance above the surface against all live world objects (vehicles, walls, rocks, loaded trees).
                let box_lo = DVec3::new(cx + local_lo.x - 0.25, spawn_y + 0.28, cz + local_lo.z - 0.25);
                let box_hi = DVec3::new(cx + local_hi.x + 0.25, spawn_y + local_hi.y + 0.25, cz + local_hi.z + 0.25);
                let blocked_obj = self.objects.values().any(|o| {
                    // (a bush one drives through is in no one's way)
                    if o.volume.solid_count == 0 || o.lets_through() {
                        return false;
                    }
                    let (olo, ohi) = o.world_aabb();
                    // Ignore thin/low flat floor slabs below the clearance plane.
                    if ohi.y <= spawn_y + 0.28 {
                        return false;
                    }
                    olo.x <= box_hi.x && ohi.x >= box_lo.x
                        && olo.y <= box_hi.y && ohi.y >= box_lo.y
                        && olo.z <= box_hi.z && ohi.z >= box_lo.z
                });
                if blocked_obj {
                    continue;
                }

                // Also check unloaded terrain scattered objects (forest trees/boulders) via the terrain generator.
                let vlo = ((box_lo - origin) * 100.0).to_array();
                let vhi = ((box_hi - origin) * 100.0).to_array();
                let released = &self.released_scatter;
                let blocked_scatter = self
                    .terrain
                    .with_job(|job| {
                        job.warm_regions_lod(&[(vlo, vhi, 32)]);
                        let contacts = job.contact_rules();
                        let nothing = |rule: usize| contacts.get(rule).is_some_and(|c| c.as_ref().is_some_and(|c| c.nothing()));
                        job.instances_in_lod(vlo, vhi, 32, false).into_iter().any(|s| {
                            !nothing(s.rule_index)
                                && !released.contains(&s.id)
                                && s.lo[0] <= vhi[0] && s.hi[0] >= vlo[0]
                                && s.lo[1] <= vhi[1] && s.hi[1] >= vlo[1]
                                && s.lo[2] <= vhi[2] && s.hi[2] >= vlo[2]
                        })
                    })
                    .unwrap_or(false);
                if blocked_scatter {
                    continue;
                }

                return Some(DVec3::new(cx, spawn_y, cz));
            }
        }
        None
    }

    /// A vehicle and its mounted parts taken away (`name`: its chassis' object): whether there was one.
    pub fn remove_vehicle(&mut self, name: &str) -> bool {
        let Some(vi) = self.vehicles.iter().position(|v| self.objects.get(v.id).is_some_and(|o| o.name == name)) else { return false };
        let v = self.vehicles.remove(vi);
        self.vehicle_ids.remove(vi);
        for p in &v.parts {
            self.remove_object(p.object);
        }
        self.remove_object(v.id);
        true
    }
}

/// The lowest point (world m) of a box of `dims` cells with its corner at `position`, turned by `rotation`.
fn lowest(position: [f64; 3], rotation: DQuat, dims: [i32; 3]) -> f64 {
    let size = DVec3::new(dims[0] as f64, dims[1] as f64, dims[2] as f64) * 0.01;
    (0..8)
        .map(|k| {
            let c = DVec3::new(if k & 1 == 0 { 0.0 } else { size.x }, if k & 2 == 0 { 0.0 } else { size.y }, if k & 4 == 0 { 0.0 } else { size.z });
            position[1] + (rotation * c).y
        })
        .fold(f64::INFINITY, f64::min)
}
