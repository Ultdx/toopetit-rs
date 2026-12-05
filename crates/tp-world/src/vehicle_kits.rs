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
        });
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
