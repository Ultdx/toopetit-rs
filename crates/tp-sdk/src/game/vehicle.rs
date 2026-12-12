//! Driving the world's vehicles (the oracle demo's `pilot.ts`): the player's controls turned into `vehicle/v1` commands for a vehicle's
//! kind (on wheels or tracks: throttle, brake, steering; a plane: its throttle held and raised by Shift, lowered by Ctrl, its nose and
//! roll by the motion keys; a boat, a plane without wheels: throttle and rudder), sent when they change and every quarter of a second;
//! the vehicle nearest a point; the chase view's target, heading and speed. A character that gets in rides a free seat (every vehicle
//! has one: the world gives a seatless one its `driver`), else, all taken, leaves the world until it gets out again, beside the vehicle.

use glam::DVec3;
use serde_json::{Value, json};
use tp_physics::{ObjectId, VehicleCommand};
use tp_world::{Command, CommandOutcome, SPAWN_DEFAULTS, SeatRequest, VoxelWorld, WorldQueries};

use super::character::CharacterController;
use super::input::Controls;

/// How a vehicle is driven.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VehicleKind {
    Wheels,
    Tracks,
    Plane,
    /// A plane without wheels: its thrust and rudder in the water.
    Boat,
}

/// A vehicle of the world: its number, its object and its name (its scene id), how it is driven.
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleInfo {
    pub id: u32,
    pub object: ObjectId,
    pub name: String,
    pub kind: VehicleKind,
}

/// The world's vehicles.
pub fn vehicles(world: &VoxelWorld) -> Vec<VehicleInfo> {
    world
        .vehicles
        .iter()
        .zip(&world.vehicle_ids)
        .filter_map(|(v, &id)| {
            let o = world.objects.get(v.id)?;
            let kind = match v.spec.kind {
                tp_physics::VehicleKind::Wheels => VehicleKind::Wheels,
                tp_physics::VehicleKind::Tracks => VehicleKind::Tracks,
                tp_physics::VehicleKind::Plane if v.spec.wheels.is_empty() => VehicleKind::Boat,
                tp_physics::VehicleKind::Plane => VehicleKind::Plane,
            };
            Some(VehicleInfo { id, object: v.id, name: o.name.clone(), kind })
        })
        .collect()
}

/// The objects of the vehicle on object `object`: its own, its mounted parts' and those of the characters who ride it (what a chase view
/// or its gun sees through).
pub fn with_riders(world: &VoxelWorld, object: ObjectId) -> Vec<ObjectId> {
    let mut own = vec![object];
    own.extend(world.vehicles.iter().filter(|v| v.id == object).flat_map(|v| v.parts.iter().map(|p| p.object)));
    if let Some(name) = world.objects.get(object).map(|o| o.name.as_str()) {
        let riders = world.model_actors.list.iter().filter(|a| a.riding.as_ref().is_some_and(|(v, _)| v == name));
        own.extend(riders.flat_map(|a| a.parts.iter().copied()));
    }
    own
}

/// The vehicle whose box comes within `reach` m of `point`, the nearest.
pub fn nearest_vehicle(world: &VoxelWorld, point: DVec3, reach: f64) -> Option<VehicleInfo> {
    let mut best: Option<(f64, VehicleInfo)> = None;
    for v in vehicles(world) {
        let (lo, hi) = world.objects[v.object].world_aabb();
        let d = (lo - point).max(point - hi).max(DVec3::ZERO).length();
        if d <= reach && best.as_ref().is_none_or(|(b, _)| d < *b) {
            best = Some((d, v));
        }
    }
    best.map(|(_, v)| v)
}

/// A vehicle's controls from the player's (a plane's throttle kept by the caller, 0 to 1).
pub fn vehicle_controls(kind: VehicleKind, c: &Controls, throttle: f64) -> VehicleCommand {
    let (f, s) = (c.forward.clamp(-1.0, 1.0), c.right.clamp(-1.0, 1.0));
    let brake = if c.jump { 1.0 } else { 0.0 };
    let (throttle, brake, steer, pitch, roll, yaw) = match kind {
        VehicleKind::Plane => ((throttle * 100.0).round() / 100.0, brake, s, -f, s, s * 0.4),
        // (no reverse: its thrust only pushes)
        VehicleKind::Boat => (f.max(0.0), 0.0, 0.0, 0.0, 0.0, s),
        VehicleKind::Wheels | VehicleKind::Tracks => (f, brake, s, 0.0, 0.0, 0.0),
    };
    VehicleCommand {
        throttle: Some(throttle),
        brake: Some(brake),
        steer: Some(steer),
        pitch: Some(pitch),
        roll: Some(roll),
        yaw: Some(yaw),
        ..Default::default()
    }
}

/// What a chase camera follows and a HUD shows: the vehicle's centre (world m), its heading (radians, a view's: its forward), its speed
/// along it (m/s), how far behind the camera stands (m: its size and 3 m); its first wheel's turns a minute at that speed (none without
/// wheels: a boat; the engine has no gearbox), the share of its matter lost since the driver got in (0 to 1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PilotView {
    pub target: DVec3,
    pub heading: f64,
    pub speed: f64,
    pub distance: f64,
    pub wheel_rpm: Option<f64>,
    pub damage: f64,
}

/// The view of a vehicle's object.
pub fn pilot_view(world: &VoxelWorld, object: ObjectId) -> Option<PilotView> {
    let o = world.objects.get(object)?;
    let d = o.volume.dims;
    let size = DVec3::new(d.x as f64, d.y as f64, d.z as f64) * 0.01;
    let f = o.rotation * DVec3::Z;
    let speed = o.velocity.dot(f);
    let radius = world.vehicles.iter().find(|v| v.id == object).and_then(|v| v.spec.wheels.first()).map(|w| w.radius).filter(|r| *r > 0.0);
    Some(PilotView {
        target: o.position + o.rotation * (size * 0.5),
        heading: f.x.atan2(-f.z),
        speed,
        distance: size.max_element() * 1.1 + 3.0,
        wheel_rpm: radius.map(|r| speed.abs() / (std::f64::consts::TAU * r) * 60.0),
        damage: 0.0,
    })
}

/// The character that came with the driver: seated, or out of the world (its spawn kept) until it gets out.
#[derive(Debug, Clone, PartialEq)]
enum Rider {
    Seated(String),
    Aside { id: String, spec: Value },
}

/// Someone at a vehicle's wheel.
#[derive(Debug, Clone)]
pub struct Pilot {
    pub vehicle: VehicleInfo,
    /// A plane's throttle (0 to 1), kept between presses.
    pub throttle: f64,
    rider: Option<Rider>,
    /// The vehicle's cells when the driver got in.
    cells: u64,
    /// The controls last sent, and the time since (s).
    sent: Option<VehicleCommand>,
    since: f64,
    /// Its chase target after the step before the last, and after the last (for sub-step chase interpolation).
    targets: Option<[DVec3; 2]>,
}

impl Pilot {
    /// At the wheel of `vehicle`; character `rider` with it, if any: in the vehicle's first free seat, else out of the world until it
    /// gets out (`actor-remove/v1`, its spawn kept).
    pub fn enter(world: &mut VoxelWorld, vehicle: VehicleInfo, rider: Option<&str>) -> Result<Pilot, String> {
        let rider = match rider {
            None => None,
            Some(who) => Some(Self::take_rider(world, &vehicle, who)?),
        };
        let cells = world.objects.get(vehicle.object).map_or(0, |o| o.volume.solid_count);
        Ok(Pilot { vehicle, throttle: 0.0, rider, cells, sent: None, since: 0.0, targets: None })
    }

    fn take_rider(world: &mut VoxelWorld, vehicle: &VehicleInfo, who: &str) -> Result<Rider, String> {
        let a = world.model_actors.list.iter().find(|a| a.id == who).ok_or_else(|| format!("{who}: gone"))?;
        if a.ragdoll {
            return Err(format!("{who}: limp"));
        }
        // (its walk stopped, at rest: it rides as it stands)
        CharacterController::new(who).release(world);
        let seats: Vec<String> = world
            .vehicles
            .iter()
            .find(|v| v.id == vehicle.object)
            .map(|v| v.spec.seats.iter().filter(|s| !v.riders.iter().any(|(r, _)| *r == s.id)).map(|s| s.id.clone()).collect())
            .unwrap_or_default();
        if let Some(seat) = seats.first() {
            let r = SeatRequest { vehicle: vehicle.name.clone(), seat: Some(seat.clone()), who: who.into(), ..Default::default() };
            match world.apply_command(Command::VehicleSeat(r)) {
                CommandOutcome::Seated(a) if a.taken => return Ok(Rider::Seated(who.into())),
                CommandOutcome::Refused(why) => return Err(why),
                _ => {}
            }
        }
        let a = world.model_actors.list.iter().find(|a| a.id == who).ok_or_else(|| format!("{who}: gone"))?;
        let mut spec = a.made.clone();
        if let Some(o) = spec.as_object_mut() {
            (o.remove("path"), o.remove("from"));
            o.insert("type".into(), json!("actor-spawn/v1"));
        }
        world.apply_command(Command::ModelActor(json!({ "type": "actor-remove/v1", "id": who })));
        Ok(Rider::Aside { id: who.into(), spec })
    }

    /// The character that came with the driver.
    pub fn rider(&self) -> Option<&str> {
        match self.rider.as_ref()? {
            Rider::Seated(id) | Rider::Aside { id, .. } => Some(id),
        }
    }

    /// Before a step: the player's controls sent to the vehicle when they change, and every quarter of a second (`dt`: the step's).
    /// `Err` when the vehicle is gone.
    pub fn before_step(&mut self, world: &mut VoxelWorld, c: &Controls, dt: f64) -> Result<(), String> {
        if !world.objects.contains_key(self.vehicle.object) {
            return Err(format!("{}: gone", self.vehicle.name));
        }
        // (a client's: its server gave the seat to another)
        if let Some(Rider::Seated(who)) = &self.rider {
            if world.model_actors.index_of(who).is_some_and(|i| world.model_actors.list[i].riding.is_none()) {
                return Err(format!("{}: out of the seat", self.vehicle.name));
            }
        }
        if self.vehicle.kind == VehicleKind::Plane {
            let up = f64::from(u8::from(c.sprint)) - f64::from(u8::from(c.slow));
            self.throttle = (self.throttle + up * dt * 0.6).clamp(0.0, 1.0);
        }
        let controls = vehicle_controls(self.vehicle.kind, c, self.throttle);
        self.since += dt;
        if self.sent.as_ref() == Some(&controls) && self.since < 0.25 {
            return Ok(());
        }
        self.since = 0.0;
        self.sent = Some(controls.clone());
        match world.apply_command(Command::Vehicle { vehicle_id: self.vehicle.id, command: controls }) {
            CommandOutcome::Refused(why) => Err(why),
            _ => Ok(()),
        }
    }

    /// After a step: remember the vehicle's chase target for sub-step camera interpolation.
    pub fn after_step(&mut self, world: &VoxelWorld) {
        if let Some(v) = pilot_view(world, self.vehicle.object) {
            self.targets = Some(match self.targets {
                Some([_, last]) => [last, v.target],
                None => [v.target, v.target],
            });
        }
    }

    /// What its chase camera follows and its HUD shows (its damage since the driver got in).
    pub fn view(&self, world: &VoxelWorld) -> Option<PilotView> {
        self.view_at(world, 1.0)
    }

    /// [`Self::view`] with its chase target interpolated at `alpha` (`0..=1`) between the last two steps.
    pub fn view_at(&self, world: &VoxelWorld, alpha: f64) -> Option<PilotView> {
        let mut v = pilot_view(world, self.vehicle.object)?;
        // (a client's vehicle is posed at the image's time already)
        if let Some([a, b]) = self.targets.filter(|_| !world.is_mirror()) {
            if a.distance_squared(b) < 25.0 {
                v.target = a.lerp(b, alpha.clamp(0.0, 1.0));
            }
        }
        let now = world.objects.get(self.vehicle.object).map_or(0, |o| o.volume.solid_count);
        if self.cells > 0 {
            v.damage = (1.0 - now as f64 / self.cells as f64).clamp(0.0, 1.0);
        }
        Some(v)
    }

    /// Out of the vehicle: its controls released, its brakes held (a car left on a slope rolled away); the character back beside it (its
    /// seat's exit, else a clear place by its side, behind or ahead). Where the driver stands now (`None`: nowhere clear, the
    /// character left out).
    pub fn leave(self, world: &mut VoxelWorld) -> Option<DVec3> {
        let stop = VehicleCommand { throttle: Some(0.0), brake: Some(1.0), steer: Some(0.0), pitch: Some(0.0), roll: Some(0.0), yaw: Some(0.0), ..Default::default() };
        world.apply_command(Command::Vehicle { vehicle_id: self.vehicle.id, command: stop });
        match self.rider {
            Some(Rider::Seated(who)) => {
                let r = SeatRequest { vehicle: self.vehicle.name.clone(), seat: None, who, ..Default::default() };
                match world.apply_command(Command::VehicleSeat(r)) {
                    CommandOutcome::Seated(a) => a.exit,
                    _ => None,
                }
            }
            Some(Rider::Aside { id, mut spec }) => {
                let at = exit_beside(world, self.vehicle.object)?;
                let yaw = pilot_view(world, self.vehicle.object).map_or(0.0, |v| v.heading.to_degrees().rem_euclid(360.0));
                if let Some(o) = spec.as_object_mut() {
                    o.insert("position".into(), json!([at.x, at.y, at.z]));
                    o.insert("yaw".into(), json!(yaw));
                }
                match world.apply_command(Command::ModelActor(spec)) {
                    CommandOutcome::Refused(why) => {
                        eprintln!("{id}: not back out of the vehicle ({why})");
                        Some(at)
                    }
                    _ => Some(at),
                }
            }
            None => exit_beside(world, self.vehicle.object),
        }
    }
}

/// A clear place to stand by a vehicle (`pilot.ts:exits`): a metre out of its left side, its right side, then behind and ahead of it.
pub fn exit_beside(world: &VoxelWorld, object: ObjectId) -> Option<DVec3> {
    let o = world.objects.get(object)?;
    let d = o.volume.dims;
    let (x, y, z) = (d.x as f64 * 0.01, d.y as f64 * 0.01, d.z as f64 * 0.01);
    let to_world = |l: DVec3| o.position + o.rotation * l;
    let tries = [DVec3::new(x + 1.0, y, z / 2.0), DVec3::new(-1.0, y, z / 2.0), DVec3::new(x / 2.0, y, -1.2), DVec3::new(x / 2.0, y, z + 1.2)];
    let q = WorldQueries::new(world);
    let options = tp_world::SpawnOptions { reach: 1.0, ..SPAWN_DEFAULTS };
    tries.into_iter().find_map(|t| q.find_spawn(to_world(t), &options).ok().flatten())
}
