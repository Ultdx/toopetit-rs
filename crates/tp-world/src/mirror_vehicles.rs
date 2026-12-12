//! The vehicles of a client's world (`mirror.rs`): the server's, each with its number there, without a body: its chassis posed as any body
//! the server moves, its wheels, its parts and its riders posed here on it from what the server says of them ([`VehicleNet`]). What a
//! vehicle's state is on the network, read of a server's world ([`VoxelWorld::vehicle_net`]).

use glam::DVec3;
use rapier3d::prelude::RigidBodyHandle;
use tp_physics::{MountedPart, ObjectId, Vehicle, VehicleControls, VehicleSpec, part_pose, wheel_pose};

use crate::world::VoxelWorld;

/// A wheel as its client draws it: its steering (rad), its suspension's length (m), its turn's rate (rad/s), lost, its camber (rad) and
/// how far its hard point was pushed in by a crash (m).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WheelNet {
    pub steer: f64,
    pub length: f64,
    pub rate: f64,
    pub lost: bool,
    pub camber: f64,
    pub pushed: Option<DVec3>,
}

/// A vehicle's state besides its chassis' pose: the controls in effect, its engine's turn rate (rad/s), its wheels, its riders (seat,
/// who), whether wrecked.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct VehicleNet {
    pub controls: VehicleControls,
    pub rate: f64,
    pub wheels: Vec<WheelNet>,
    pub riders: Vec<(String, String)>,
    pub wrecked: bool,
}

impl VoxelWorld {
    /// Vehicle `i`'s state on the network; `turns`: its engine's and its wheels' angles `dt` s ago (their rates), now kept there.
    pub fn vehicle_net(&self, i: usize, turns: &mut Vec<f64>, dt: f64) -> Option<VehicleNet> {
        let v = self.vehicles.get(i)?;
        let now: Vec<f64> = std::iter::once(v.spin).chain(v.wheels.iter().map(|w| w.spin)).collect();
        let rate = |k: usize| match turns.get(k) {
            Some(was) if dt > 0.0 && turns.len() == now.len() => (now[k] - was) / dt,
            _ => 0.0,
        };
        let out = VehicleNet {
            controls: v.controls,
            rate: rate(0),
            wheels: v
                .wheels
                .iter()
                .enumerate()
                .map(|(k, w)| WheelNet { steer: w.steer, length: w.length, rate: rate(k + 1), lost: w.lost, camber: w.camber, pushed: w.pushed })
                .collect(),
            riders: v.riders.clone(),
            wrecked: v.wrecked,
        };
        *turns = now;
        Some(out)
    }

    /// The objects posed on the vehicles' chassis: their wheels still on and their carried parts (their clients pose them too).
    pub fn mounted_objects(&self) -> impl Iterator<Item = ObjectId> + '_ {
        self.vehicles.iter().flat_map(|v| v.parts.iter().filter(|p| p.wheel.is_none_or(|w| v.wheels.get(w).is_some_and(|s| !s.lost))).map(|p| p.object))
    }

    /// The vehicle of number `id` the server has on object `chassis`, put in this mirror (made again if it was there).
    pub fn add_mirror_vehicle(&mut self, id: u32, chassis: ObjectId, spec: VehicleSpec, parts: Vec<MountedPart>) {
        self.remove_mirror_vehicle(id);
        let mut v = Vehicle::new(chassis, RigidBodyHandle::invalid(), spec);
        v.parts = parts;
        if let Some(o) = self.objects.get_mut(chassis) {
            o.vehicle_id = Some(id);
        }
        self.vehicles.push(v);
        self.vehicle_ids.push(id);
    }

    /// The vehicle of number `id` taken out of this mirror's (its objects go as any other).
    pub fn remove_mirror_vehicle(&mut self, id: u32) {
        if let Some(i) = self.vehicle_ids.iter().position(|&v| v == id) {
            self.vehicles.remove(i);
            self.vehicle_ids.remove(i);
        }
    }

    /// Vehicle `id` as the server has it; its riders kept while this game's own seat taken or left is on its way there.
    pub fn set_mirror_vehicle(&mut self, id: u32, s: &VehicleNet) {
        let settled = self.mirror.as_mut().is_none_or(crate::mirror::MirrorLink::seats_settled);
        let Some(v) = self.vehicle_ids.iter().position(|&v| v == id).map(|i| &mut self.vehicles[i]) else { return };
        v.controls = s.controls;
        v.wrecked = s.wrecked;
        if settled {
            v.riders.clone_from(&s.riders);
        }
        for (w, n) in v.wheels.iter_mut().zip(&s.wheels) {
            (w.steer, w.length, w.lost, w.camber, w.pushed) = (n.steer, n.length, n.lost, n.camber, n.pushed);
        }
    }

    /// The mirror's vehicles' wheels and parts run on `dt` s at their rates and posed on their chassis where it is now, then their riders.
    pub fn pose_mirror_vehicles(&mut self, dt: f64, rates: impl Fn(u32) -> Option<VehicleNet>) {
        for i in 0..self.vehicles.len() {
            let id = self.vehicle_ids[i];
            let v = &mut self.vehicles[i];
            let Some(o) = self.objects.get(v.id) else { continue };
            let (p, q, velocity, angular) = (o.position, o.rotation, o.velocity, o.angular_velocity);
            v.speed = velocity.dot(q * DVec3::Z);
            if let Some(n) = rates(id) {
                let turn = std::f64::consts::TAU;
                v.spin = (v.spin + n.rate * dt) % turn;
                for (w, s) in v.wheels.iter_mut().zip(&n.wheels) {
                    w.spin = (w.spin + s.rate * dt) % turn;
                }
            }
            for m in &v.parts {
                let pose = match (m.wheel, m.rest) {
                    (Some(k), _) if v.wheels.get(k).is_some_and(|w| !w.lost) => wheel_pose(p, q, &v.spec.wheels[k], &v.wheels[k], m.dims),
                    (None, Some(rest)) => part_pose(p, q, rest, m.spin * v.spin, m.dims),
                    _ => continue,
                };
                if let Some(part) = self.objects.get_mut(m.object) {
                    (part.position, part.rotation) = pose;
                    (part.velocity, part.angular_velocity) = (velocity, angular);
                }
                if let Some(l) = self.mirror.as_mut() {
                    l.at_frame.insert(m.object);
                }
            }
        }
        self.mirror_riders();
    }
}
