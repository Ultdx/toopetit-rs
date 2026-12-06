//! A vehicle's gun (the oracle demo's turret, `match.ts`: the gunner aims where the view looks, a press fires, a reload between shots):
//! a shell toward what the view's centre meets past the vehicle (not the vehicle, its parts or those who ride it), a blast where it
//! lands (`explode`), one every [`Turret::reload`] s of the world's time. The scenes' tanks have their gun in their hull: it does not
//! turn, the shell leaves its muzzle on the line to the aim.

use glam::DVec3;
use tp_physics::ObjectId;
use tp_world::{Command, CommandOutcome, VoxelWorld, WorldHitTarget};

use super::camera::{leaves, static_hit};
use super::events::GameEvent;
use super::tools::Aim;
use super::vehicle::with_riders;

/// A vehicle's gun and its shells.
#[derive(Debug, Clone, PartialEq)]
pub struct Turret {
    pub vehicle: ObjectId,
    /// Where the shell leaves (m, in the vehicle's frame from its corner).
    pub muzzle: DVec3,
    /// Its blast's radius (m) and force (the engine's units).
    pub radius: f64,
    pub force: f64,
    /// The world's seconds between two shots.
    pub reload: f64,
    /// How far it reaches (m).
    pub range: f64,
    fired_at: Option<f64>,
}

/// A shell fired: from the muzzle (world m) to where it landed, its blast.
#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    pub from: DVec3,
    pub to: DVec3,
    pub blast: GameEvent,
}

impl Turret {
    /// The gun of the vehicle on object `vehicle`: its muzzle over the middle of the vehicle's front quarter, 10 cm over its matter there
    /// (a tank's barrel, a car's bonnet); a blast of 0.9 m (a little over the Explode tool's 0.65: a blast of 1 m held a frame 29 to
    /// 61 ms) every 1.5 s, to 200 m. `None`: no such object.
    pub fn on(world: &VoxelWorld, vehicle: ObjectId) -> Option<Turret> {
        let v = &world.objects.get(vehicle)?.volume;
        let d = v.dims;
        let (x, z) = (d.x / 2, d.z * 3 / 4);
        let top = (0..d.y).rev().find(|&y| v.get(x, y, z) != 0).map_or(d.y, |y| y + 1);
        let muzzle = DVec3::new(x as f64, top as f64, z as f64) * 0.01 + DVec3::Y * 0.1;
        Some(Turret { vehicle, muzzle, radius: 0.9, force: 1600.0, reload: 1.5, range: 200.0, fired_at: None })
    }

    /// The seconds left before it fires again (0: ready).
    pub fn reloading(&self, world: &VoxelWorld) -> f64 {
        self.fired_at.map_or(0.0, |t| (t + self.reload - world.time_s).max(0.0))
    }

    /// Its muzzle in the world now.
    pub fn muzzle_now(&self, world: &VoxelWorld) -> Option<DVec3> {
        let o = world.objects.get(self.vehicle)?;
        Some(o.position + o.rotation * self.muzzle)
    }

    /// A shell toward what `aim` meets past the vehicle (the view: from the eye along its centre), a blast there; `seed` numbers its
    /// crater. When that is within the blast's radius of the vehicle's own ground (a view looking down through it), the shell leaves
    /// the muzzle along the view. Refused while it reloads, when the vehicle is gone, when nothing is within reach, or when the shell
    /// would land on the vehicle's own ground even so.
    pub fn fire(&mut self, world: &mut VoxelWorld, aim: &Aim, seed: u32) -> Result<Shot, String> {
        let left = self.reloading(world);
        if left > 0.0 {
            return Err(format!("Reloading ({left:.1} s)"));
        }
        let from = self.muzzle_now(world).ok_or("The vehicle is gone")?;
        let own = with_riders(world, self.vehicle);
        let boxes = own.iter().filter_map(|&o| world.objects.get(o)).map(|o| o.world_aabb());
        let (lo, hi) = boxes.fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), (a, b)| (lo.min(a), hi.max(b)));
        let (dir, reach) = (aim.dir.normalize_or_zero(), aim.reach.min(self.range));
        let near = |p: DVec3| (p.x - p.x.clamp(lo.x, hi.x)).hypot(p.z - p.z.clamp(lo.z, hi.z)) < self.radius;
        let mut to = past(world, aim.from, dir, reach, &own, (lo, hi)).ok_or("Nothing within reach")?;
        // (a view looking down through the vehicle meets the ground under it: the shell leaves the muzzle along the view instead, and
        // is refused only when that too would land on the vehicle's own ground)
        if near(to) {
            to = past(world, from, dir, reach, &own, (lo, hi)).filter(|&p| !near(p)).ok_or("Too close: aim past the vehicle")?;
        }
        let blast = Command::Explode { center: to, radius_m: self.radius, force: self.force, ignite: false, seed };
        let blast = match world.apply_command(blast) {
            CommandOutcome::Explode(r) => GameEvent::Blast {
                point: r.center,
                radius: r.radius_m,
                cells: r.terrain_cells_removed + r.object_cells_removed,
                broken: r.fractured_objects,
            },
            CommandOutcome::Refused(why) => return Err(why),
            _ => return Err("No blast".into()),
        };
        self.fired_at = Some(world.time_s);
        Ok(Shot { from, to, blast })
    }
}

/// Where a ray first meets something past `own` (the vehicle and its riders, their box `lo`..`hi`): cast from where it leaves their box
/// (a ray cast from inside a body meets it at once), then on through any of them it meets again; and the static matter cast alone, so
/// the ground inside their box is not stepped over.
fn past(world: &mut VoxelWorld, from: DVec3, dir: DVec3, reach: f64, own: &[ObjectId], (lo, hi): (DVec3, DVec3)) -> Option<DVec3> {
    let mut t = leaves(lo, hi, from, dir).map_or(0.0, |t| t + 0.01);
    let mut met = None;
    for _ in 0..16 {
        if t >= reach {
            break;
        }
        let Some(h) = world.reach(from + dir * t, dir, reach - t) else { break };
        let mine = match h.target {
            WorldHitTarget::ActorPart(o) | WorldHitTarget::DynamicBody(o) | WorldHitTarget::StaticObject(o) => own.contains(&o),
            WorldHitTarget::Terrain { .. } => false,
        };
        if !mine {
            met = Some(t + h.distance_m);
            break;
        }
        t += h.distance_m + 0.02;
    }
    let ground = static_hit(world, from, dir, met.unwrap_or(reach), own);
    let at = match (met, ground) {
        (Some(a), Some(b)) => a.min(b),
        (a, b) => a.or(b)?,
    };
    Some(from + dir * at)
}
