//! The actors on seats and carried (`actors.ts`, phase 38; `vehicles.ts:seat`, phase 37.2): a vehicle's seat taken or left by `vehicle/v1`'s
//! `seat` (`Command::VehicleSeat`: one seat a rider, refused when another holds it unless `swap`, the exit a clear place to stand found by
//! the world's queries), an actor of the world on a seat carried by it (`ride`: its root where the seat is, its heading the vehicle's, its
//! body taken away) until it leaves, set down at the exit; and where the seats the actors ride are (`seatAt`), read once a step for the
//! actors that ride one.

use glam::DVec3;

use crate::commands::CommandOutcome;
use crate::model_actors::SeatPlaces;
use crate::world::VoxelWorld;
use crate::world_queries::{SPAWN_DEFAULTS, SpawnOptions, WorldQueries};

const DEG: f64 = std::f64::consts::PI / 180.0;

/// `vehicle/v1`'s `seat` (`VehicleCommand.seat`): `who` takes seat `seat` of vehicle `vehicle` (its object's id), or leaves its seat
/// (`seat: None`); `swap` takes a seat another holds, the two exchanging their seats at once; the body that gets out (`radius`, `height`,
/// m; a person's by default).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SeatRequest {
    pub vehicle: String,
    pub seat: Option<String>,
    pub who: String,
    pub swap: bool,
    pub radius: Option<f64>,
    pub height: Option<f64>,
}

/// A seat taken or left (`SeatAnswer`): the seat, whether taken, where it is (taken), the exit (left: a clear place to stand, `None`
/// when none), the other rider of an exchange.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SeatAnswer {
    pub seat: Option<String>,
    pub taken: bool,
    pub at: Option<DVec3>,
    pub exit: Option<DVec3>,
    pub swapped: Option<SeatSwapped>,
}

/// The other rider of an exchange: the seat it takes (where it is), or none (it leaves: its exit).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SeatSwapped {
    pub who: String,
    pub seat: Option<String>,
    pub at: Option<DVec3>,
    pub exit: Option<DVec3>,
}

/// A rider's seat in a vehicle's riders (seat, who), as the oracle's `Map` keeps them: set in place, added at the end, taken out.
fn set(riders: &mut Vec<(String, String)>, seat: &str, who: &str) {
    match riders.iter_mut().find(|(s, _)| s == seat) {
        Some(e) => e.1 = who.to_string(),
        None => riders.push((seat.to_string(), who.to_string())),
    }
}

impl VoxelWorld {
    /// Where each seat an actor rides is (`seatAt`): the seat's point in the world (`toWorld(at)`) and its vehicle's heading (degrees,
    /// its +z turned); none for a seat or a vehicle gone. Empty, and nothing read, when no actor rides.
    pub(crate) fn seat_places(&self) -> SeatPlaces {
        let mut out = SeatPlaces::default();
        for a in &self.model_actors.list {
            let Some((vehicle, seat)) = a.riding.as_ref() else { continue };
            let Some(v) = self.vehicles.iter().find(|v| self.objects.get(v.id).is_some_and(|o| o.name == *vehicle)) else { continue };
            let (Some(o), Some(s)) = (self.objects.get(v.id), v.spec.seats.iter().find(|s| s.id == *seat)) else { continue };
            let q = [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w];
            let f = rotate([0.0, 0.0, 1.0], q);
            let yaw = ((f[0].atan2(f[2]) / DEG) % 360.0 + 360.0) % 360.0;
            out.insert((vehicle.clone(), seat.clone()), (to_world(o.position.to_array(), q, s.at), yaw));
        }
        out
    }

    /// `vehicle/v1`'s `seat` (`VoxelWorld.applyCommand`, `Vehicles.seat`): the seat taken or left as the request says; its exit, the seat's
    /// own or a metre out of the side nearest it, then the other side, behind and ahead, the first where the queries find a place to stand
    /// (`findSpawn`, within a metre). An actor of the world named carried by its seat or set down at its exit, the other of an exchange
    /// too; refused a seat another holds, it stays where it was, riding or not.
    pub(crate) fn seat_command(&mut self, r: &SeatRequest) -> CommandOutcome {
        if self.vehicles.is_empty() {
            return CommandOutcome::Refused("No vehicle in this scene".into());
        }
        let Some(vi) = self.vehicles.iter().position(|v| self.objects.get(v.id).is_some_and(|o| o.name == r.vehicle)) else {
            return CommandOutcome::Refused(format!("Unknown vehicle: {}", r.vehicle));
        };
        if r.who.is_empty() {
            return CommandOutcome::Refused(format!("Vehicle {}: seat.who, who takes or leaves the seat", r.vehicle));
        }
        let v = &self.vehicles[vi];
        let o = &self.objects[v.id];
        let (p, q) = (o.position.to_array(), [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w]);
        let d = [o.volume.dims.x as f64 * 0.01, o.volume.dims.y as f64 * 0.01, o.volume.dims.z as f64 * 0.01];
        let seats = &v.spec.seats;
        let mut riders = v.riders.clone();
        let mine = riders.iter().find(|(_, w)| *w == r.who).map(|(s, _)| s.clone());
        let queries = WorldQueries::new(self);
        let options = SpawnOptions { reach: 1.0, radius: r.radius.unwrap_or(SPAWN_DEFAULTS.radius), height: r.height.unwrap_or(SPAWN_DEFAULTS.height), ..SPAWN_DEFAULTS };
        // (a seat's exit for a rider of that size: its own exit, then a metre out of the side nearest it, the other side, behind, ahead)
        let exit_of = |id: &str| -> Option<DVec3> {
            let seat = seats.iter().find(|s| s.id == id)?;
            let left = seat.at[0] < d[0] / 2.0;
            let mut tries: Vec<[f64; 3]> = seat.exit.into_iter().collect();
            tries.push([if left { -1.0 } else { d[0] + 1.0 }, 0.0, seat.at[2]]);
            tries.push([if left { d[0] + 1.0 } else { -1.0 }, 0.0, seat.at[2]]);
            tries.push([seat.at[0], 0.0, -1.0]);
            tries.push([seat.at[0], 0.0, d[2] + 1.0]);
            tries.into_iter().find_map(|t| queries.find_spawn(DVec3::from_array(to_world(p, q, t)), &options).ok().flatten())
        };
        let answer = match r.seat.as_deref() {
            None => match mine {
                None => SeatAnswer::default(),
                Some(mine) => {
                    riders.retain(|(s, _)| *s != mine);
                    let exit = exit_of(&mine);
                    SeatAnswer { seat: Some(mine), exit, ..Default::default() }
                }
            },
            Some(id) => {
                let Some(seat) = seats.iter().find(|s| s.id == id) else {
                    return CommandOutcome::Refused(format!("Vehicle {}: unknown seat {id}", r.vehicle));
                };
                let holder = riders.iter().find(|(s, _)| *s == seat.id).map(|(_, w)| w.clone());
                match holder {
                    Some(h) if h != r.who && !r.swap => SeatAnswer { seat: Some(seat.id.clone()), ..Default::default() },
                    holder => {
                        // (an exchange, at once: the holder takes who's seat, or leaves when who had none)
                        let mut swapped = None;
                        match (holder.filter(|h| *h != r.who), mine.as_deref()) {
                            (Some(h), Some(mine)) => {
                                set(&mut riders, mine, &h);
                                let at = seats.iter().find(|s| s.id == mine).map(|s| DVec3::from_array(to_world(p, q, s.at)));
                                swapped = Some(SeatSwapped { who: h, seat: Some(mine.to_string()), at, exit: None });
                            }
                            (Some(h), None) => swapped = Some(SeatSwapped { who: h, seat: None, at: None, exit: exit_of(&seat.id) }),
                            (None, Some(mine)) if mine != seat.id => riders.retain(|(s, _)| s != mine),
                            _ => {}
                        }
                        set(&mut riders, &seat.id, &r.who);
                        SeatAnswer { seat: Some(seat.id.clone()), taken: true, at: Some(DVec3::from_array(to_world(p, q, seat.at))), exit: None, swapped }
                    }
                }
            }
        };
        drop(queries);
        // (who sits at its first seat drives it: the player whose command this is, none once it is free)
        let first = self.vehicles[vi].spec.seats.first().map(|s| s.id.clone());
        let at_wheel = |l: &[(String, String)]| l.iter().find(|(s, _)| Some(s) == first.as_ref()).map(|(_, w)| w.clone());
        let (was, now) = (at_wheel(&self.vehicles[vi].riders), at_wheel(&riders));
        if was != now {
            let id = self.vehicle_ids[vi];
            match now {
                Some(_) => drop(self.vehicle_drivers.insert(id, (self.command_player.clone(), self.tick, true))),
                None => drop(self.vehicle_drivers.remove(&id)),
            }
        }
        self.vehicles[vi].riders = riders;
        // (an actor carried by its seat, or set down at its exit; the other of an exchange too)
        let on = |s: &str| Some((r.vehicle.clone(), s.to_string()));
        if self.model_actors.index_of(&r.who).is_some() {
            if answer.taken {
                self.model_actors.ride(&r.who, answer.seat.as_deref().and_then(on), None, &mut self.physics);
            } else if r.seat.is_none() {
                self.model_actors.ride(&r.who, None, answer.exit, &mut self.physics);
            }
        }
        if let Some(s) = answer.swapped.as_ref().filter(|s| self.model_actors.index_of(&s.who).is_some()) {
            match s.seat.as_deref() {
                Some(seat) => self.model_actors.ride(&s.who, on(seat), None, &mut self.physics),
                None => self.model_actors.ride(&s.who, None, s.exit, &mut self.physics),
            }
        }
        CommandOutcome::Seated(answer)
    }
}

/// `rotate(v, q)` of the oracle's `math.ts` (its groupings kept).
fn rotate(v: [f64; 3], q: [f64; 4]) -> [f64; 3] {
    tp_scene::models::pose::rotate_to(v[0], v[1], v[2], &q)
}

/// `VoxelObject.toWorld`: a point of an object's frame (m from its corner) in the world.
fn to_world(p: [f64; 3], q: [f64; 4], local: [f64; 3]) -> [f64; 3] {
    let r = rotate(local, q);
    [p[0] + r[0], p[1] + r[1], p[2] + r[2]]
}
