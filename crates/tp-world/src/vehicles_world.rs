//! The world's prints and vehicles: the ground pressed (`VoxelWorld.press`, `imprint.ts:pressGround`, written by bricks into the
//! terrain's loaded columns, holding), the scene's vehicles made (`Vehicles` constructor: a chassis' mass scaled to its spec, its
//! wheels' and carried parts mounted on it, without bodies), driven before the step (the adapter's `before`: an autopilot, the
//! wheels on the ground read in the voxels, a plane's air), their ruts pressed after it (`after`, `pressed`) and their parts posed
//! (`poseParts`); the characters' footfalls pressed after it (`physics-world.ts`: `footfalls`, `pressLater`).
//!
//! The port presses at once (the oracle without its pool of generation workers: `pressLater` presses in the step).
//!
//! A vehicle whose spec has no seat gets one, `driver` ([`default_seat`]), so a driver rides it in the world (the oracle's scenes give
//! their vehicles none; its demo's own cars have theirs).

use glam::{DQuat, DVec3, IVec3};
use rapier3d::prelude::{MassProperties, RigidBodyHandle};
use rustc_hash::{FxHashMap, FxHashSet};
use tp_physics::vehicles::rotate;
use tp_physics::{
    GroundProbe, GripTable, MountedPart, ObjectId, PhysicsEngine, PrintColumn, PrintGround, RapierChassis, Stamp, StampOwner,
    StampResult, VehicleCommand, VehicleSpec, WheelGround, part_pose, part_rest, press_ground, wheel_pose, write_print,
};
use tp_scene::LoadedScene;

use crate::terrain_stream::{COL_SIDE, TerrainStream};
use crate::world::VoxelWorld;

/// How deep a default seat is under the top of its vehicle's matter (m): a person's hips, the rest of it out.
const SEAT_DEPTH: f64 = 0.95;

/// The seat of a vehicle that has none (`driver`, m from its corner): over the middle of its box, sunk [`SEAT_DEPTH`] under the top of
/// its matter there, so its rider stands out of the roof, the hatch or the cockpit from the hips up, facing its front. Its exit is the
/// world's (a metre out of its side).
pub fn default_seat(volume: &tp_voxel::SparseVolume) -> tp_physics::SeatSpec {
    let d = volume.dims;
    let (x, z) = (d.x / 2, d.z / 2);
    let top = (0..d.y).rev().find(|&y| volume.get(x, y, z) != 0).map_or(d.y, |y| y + 1);
    let y = (top as f64 * 0.01 - SEAT_DEPTH).max(0.0);
    tp_physics::SeatSpec { id: "driver".into(), at: [x as f64 * 0.01, y, z as f64 * 0.01], exit: None }
}

/// The terrain as the stamps and the wheels read it: its loaded columns, its relief as generated where none is.
pub(crate) struct TerrainGround<'a> {
    pub terrain: &'a TerrainStream,
    pub floor: i32,
}

impl PrintGround for TerrainGround<'_> {
    fn origin(&self) -> DVec3 {
        self.terrain.origin
    }
    fn column(&self, cx: i32, cz: i32) -> Option<PrintColumn<'_>> {
        let c = self.terrain.columns.get(&(cx, cz))?;
        Some(PrintColumn { volume: &c.volume, offset: IVec3::new(cx * COL_SIDE, c.y_min_cm, cz * COL_SIDE), floor: self.floor })
    }
    fn surface_at(&self, x: f64, z: f64) -> Option<f64> {
        if let Some(j) = self.terrain.job_ro.as_ref() {
            j.height_at_world(x, z)
        } else if self.terrain.flat_ground {
            Some(self.terrain.origin.y)
        } else {
            None
        }
    }
}

impl TerrainGround<'_> {
    /// The cell under which a column is not pressed (`floor`: a terrain of blocks keeps its bottom brick, `fill`).
    pub(crate) fn of(terrain: &TerrainStream) -> TerrainGround<'_> {
        let blocks = terrain.gen_cfg.as_ref().is_some_and(|c| c.spec.blocks.is_some() || c.spec.band.is_some());
        TerrainGround { terrain, floor: if blocks { 16 } else { 0 } }
    }
}

/// What the prints did since the world began (`imprinted`): the stamps, the cells changed, the bricks written, the stamps that found
/// no loaded column.
#[derive(Debug, Clone, Copy, Default)]
pub struct Imprinted {
    pub stamps: u64,
    pub cells: u64,
    pub bricks: u64,
    pub missed: u64,
}

/// The vehicles' and prints' own state in the world: what each table reads of the palette, the probe, the counts.
#[derive(Debug, Clone)]
pub struct VehiclesState {
    pub grips: GripTable,
    pub probe: GroundProbe,
    pub imprinted: Imprinted,
}

impl VehiclesState {
    pub fn new(palette: &tp_voxel::Palette) -> Self {
        Self { grips: GripTable::from_palette(palette), probe: GroundProbe::new(), imprinted: Imprinted::default() }
    }
}

/// A body's colliders' masses and inertias scaled by `k` (`Vehicles.weigh`: its matter's density scaled, its centre of mass kept).
pub(crate) fn scale_mass(physics: &mut PhysicsEngine, h: RigidBodyHandle, k: f64) {
    let Some(rb) = physics.bodies.get(h) else { return };
    let handles = rb.colliders().to_vec();
    for ch in handles {
        if let Some(c) = physics.colliders.get_mut(ch) {
            let mp = c.mass_properties();
            c.set_mass_properties(MassProperties::with_principal_inertia_frame(
                mp.local_com,
                mp.mass() * k as f32,
                mp.principal_inertia() * k as f32,
                mp.principal_inertia_local_frame,
            ));
        }
    }
    if let Some(rb) = physics.bodies.get_mut(h) {
        rb.recompute_mass_properties_from_colliders(&physics.colliders);
    }
}

impl VoxelWorld {
    /// Contacts pressed into the ground (footfalls, wheels, tracks): written into the terrain's loaded columns by bricks, holding
    /// (nothing slides or detaches; a stamp beyond the loaded columns presses nothing). `results` receives one result per stamp
    /// (sinkage, compaction resistance, ground). Returns the cells changed.
    pub fn press(&mut self, stamps: &[Stamp], results: Option<&mut Vec<StampResult>>) -> u32 {
        if stamps.is_empty() {
            return 0;
        }
        // Grow loaded columns upward if any stamp or its raised rim approaches a column's top
        // (`terrain.ts:fitUp`: never loads unloaded columns, no-op when >= 16 cm headroom remains).
        // Skip `fit_up` when neither the stamp's target nor its swept start sits on an imprinting material.
        for s in stamps {
            let surf_at = self.terrain.column_surface(s.at.x, s.at.z);
            let surf_from = s.from.and_then(|f| self.terrain.column_surface(f.x, f.z));
            let can_imprint = surf_at.is_some_and(|(_, m)| self.imprint_table.imprints(m))
                || surf_from.is_some_and(|(_, m)| self.imprint_table.imprints(m));
            if !can_imprint {
                continue;
            }
            let reach = s.length.max(s.width) * 0.5 + 0.1;
            let mut x0 = s.at.x - reach;
            let mut x1 = s.at.x + reach;
            let mut z0 = s.at.z - reach;
            let mut z1 = s.at.z + reach;
            let mut max_y = s.at.y;
            if let Some(from) = s.from {
                x0 = x0.min(from.x - reach);
                x1 = x1.max(from.x + reach);
                z0 = z0.min(from.z - reach);
                z1 = z1.max(from.z + reach);
                max_y = max_y.max(from.y);
            }
            if let Some((surf_y, _)) = surf_at {
                max_y = max_y.max(surf_y);
            }
            if let Some((surf_y, _)) = surf_from {
                max_y = max_y.max(surf_y);
            }
            self.terrain.fit_up(
                DVec3::new(x0, 0.0, z0),
                DVec3::new(x1, 0.0, z1),
                max_y + 0.18,
                self.tick,
            );
        }
        let out = {
            let ground = TerrainGround::of(&self.terrain);
            let missed = stamps.iter().filter(|s| !self.terrain.columns.contains_key(&self.terrain.col_coords(s.at.x, s.at.z))).count();
            self.vehicles_state.imprinted.missed += missed as u64;
            press_ground(&self.imprint_table, &ground, stamps, results)
        };
        let mut n = 0;
        let mut written: FxHashSet<(i32, i32)> = FxHashSet::default();
        for c in &out.changes {
            let Some(col) = self.terrain.columns.get_mut(&c.column) else { continue };
            // (written only where a cell changes: a column's revision is its copy's)
            if c.before == c.after {
                continue;
            }
            n += write_print(c, col.volume_mut());
            written.insert(c.column);
        }
        for k in written {
            self.terrain.mark_written(k);
        }
        if n > 0 && self.holds_water() {
            for &(p, r) in &out.boxes {
                self.note_water_ground(p, r);
            }
        }
        let im = &mut self.vehicles_state.imprinted;
        im.stamps += stamps.len() as u64;
        im.cells += n as u64;
        im.bricks += out.bricks as u64;
        n
    }

    /// The scene's vehicles (`Vehicles` constructor): each `vehicle` of an object read, its mass scaled to the spec's, its wheels' and
    /// carried parts mounted on it (their bodies taken away: posed on the chassis after each step).
    pub(crate) fn setup_vehicles(&mut self, loaded: &LoadedScene, ids: &FxHashMap<String, ObjectId>) {
        for d in &loaded.description.objects {
            let Some(value) = d.vehicle.as_ref() else { continue };
            let spec: VehicleSpec = match serde_json::from_value(value.clone()) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("{}: vehicle not read ({e})", d.id);
                    continue;
                }
            };
            let Some(&oid) = ids.get(&d.id) else { continue };
            let Some(body) = self.objects.get(oid).and_then(|o| o.body) else { continue };
            self.make_vehicle(oid, body, spec, ids);
        }
    }

    /// A vehicle on object `oid`'s body: weighed, its parts mounted (`ids`: the scene's objects by id), a seat given when it has none,
    /// registered.
    pub(crate) fn make_vehicle(&mut self, oid: ObjectId, body: RigidBodyHandle, mut spec: VehicleSpec, ids: &FxHashMap<String, ObjectId>) -> u32 {
        if spec.seats.is_empty() {
            spec.seats.push(default_seat(&self.objects[oid].volume));
        }
        // (its matter scaled to its mass: a solid steel body of a car's size weighs 47 tonnes)
        if let Some(mass) = spec.mass {
            let had = self.objects[oid].mass;
            if had > 0.0 {
                scale_mass(&mut self.physics, body, mass / had);
                self.objects[oid].mass = mass;
            }
        }
        let (position, rotation) = (self.objects[oid].position, self.objects[oid].rotation);
        let mut parts = Vec::new();
        let mounted = spec.wheels.iter().enumerate().filter_map(|(i, w)| w.part.clone().map(|p| (p, Some(i), 0.0)));
        let carried = spec.parts.iter().map(|p| (p.id.clone(), None, p.spin.unwrap_or(0.0)));
        for (id, wheel, spin) in mounted.chain(carried).collect::<Vec<_>>() {
            let Some(&pid) = ids.get(&id) else { continue };
            let Some(part) = self.objects.get_mut(pid) else { continue };
            // (no collider: posed on the chassis after each step)
            if let Some(h) = part.body.take() {
                self.physics.remove_body(h);
            }
            part.mode = crate::object::Mode::Kinematic;
            let d = part.volume.dims;
            let dims = DVec3::new(d.x as f64, d.y as f64, d.z as f64);
            // (a carried part's rest: its centre in the chassis' frame, its rotation, as built)
            let rest = wheel.is_none().then(|| part_rest(position, rotation, part.position, part.rotation, dims));
            parts.push(MountedPart { object: pid, wheel, rest, spin, dims });
        }
        let vid = self.register_vehicle(oid, body, spec);
        if let Some(v) = self.vehicles.last_mut() {
            v.parts = parts;
        }
        vid
    }

    /// The vehicles before the step: each one's autopilot, wheels and air (its body awake or left asleep). Returns their bodies (the
    /// voxel contacts leave their chassis off the terrain: their wheels hold them).
    pub(crate) fn vehicles_before(&mut self, dt: f64) -> FxHashSet<RigidBodyHandle> {
        let mut chassis = FxHashSet::default();
        if self.vehicles.is_empty() {
            return chassis;
        }
        let ground = TerrainGround::of(&self.terrain);
        let has_terrain = self.terrain.gen_cfg.is_some() || !self.terrain.columns.is_empty();
        let mut probe = std::mem::take(&mut self.vehicles_state.probe);
        let statics = &self.static_matter;
        for v in self.vehicles.iter_mut() {
            chassis.insert(v.body);
            let Some(o) = self.objects.get(v.id) else { continue };
            let (position, rotation) = (o.position, o.rotation);
            let d = o.volume.dims;
            let dims = DVec3::new(d.x as f64, d.y as f64, d.z as f64);
            // (what a ray from a wheel meets besides the terrain: a body's collider, a static object's voxels)
            let physics = &self.physics;
            let mut cursor = statics.cursor();
            let body_handle = v.body;
            let mut rays: Vec<[Option<f64>; 2]> = Vec::with_capacity(v.spec.wheels.len());
            for (i, w) in v.spec.wheels.iter().enumerate() {
                let s = &v.wheels[i];
                let s0 = v.spec.suspension.unwrap_or_default();
                let reach = s0.rest.unwrap_or(0.3) + s0.travel.unwrap_or(0.2) + w.radius + 0.3;
                let at = DVec3::from_array(w.at);
                let hard = position + rotate(s.pushed.map_or(at, |p| at + p), rotation);
                let up = rotate(DVec3::Y, rotation);
                let hit = physics.cast_dynamic_ray(hard, -up, reach, Some(body_handle)).map(|h| h.0);
                let end = hard - up * reach;
                cursor.prepare(hard.min(end) - DVec3::splat(0.05), hard.max(end) + DVec3::splat(0.05), false, |_| false, false);
                let sh = cursor.ray(hard, -up, reach, false).map(|h| h.t);
                rays.push([hit, sh]);
            }
            let physics = &mut self.physics;
            let Some(rb) = physics.bodies.get_mut(v.body) else { continue };
            if !rb.is_dynamic() {
                continue;
            }
            let mut world = WheelGround { terrain: has_terrain.then_some(&ground), probe: &mut probe, table: &self.imprint_table, grips: &self.vehicles_state.grips };
            let ran = {
                let mut body = RapierChassis { rb, origin: &physics.origin };
                v.wheels_before(&mut body, position, rotation, dims, dt, &mut world, |i, _, _, _| rays.get(i).copied().unwrap_or([None, None]))
            };
            if ran {
                v.hull_before(rb, &physics.origin, &physics.colliders, dt, self.tick, &mut world);
            }
        }
        self.vehicles_state.probe = probe;
        chassis
    }

    /// The vehicles after the step: their wheels' and tracks' stamps pressed (their results their resistance and the stamp each sweeps
    /// from next), their parts posed on their chassis.
    pub(crate) fn vehicles_after(&mut self, dt: f64) {
        if self.vehicles.is_empty() {
            return;
        }
        let tick = self.tick;
        let mut stamps: Vec<Stamp> = Vec::new();
        let mut owners: Vec<(usize, StampOwner)> = Vec::new();
        let mut water_waves: Vec<[f64; 4]> = Vec::new();
        for (index, v) in self.vehicles.iter_mut().enumerate() {
            let Some(o) = self.objects.get(v.id) else { continue };
            // (asleep: nothing pressed, its parts where they are)
            if self.physics.bodies.get(v.body).is_some_and(|rb| rb.is_sleeping()) {
                continue;
            }
            if self.water_input.disturb_on && !self.water.tiles.is_empty() {
                let (lo, hi) = o.world_aabb();
                let mid = (lo + hi) * 0.5;
                if let Some(lvl) = self.water.surface_m_at(mid.x, mid.z) {
                    if lo.y < lvl + 0.12 && hi.y > lvl - 0.5 {
                        let hspeed = (o.velocity.x * o.velocity.x + o.velocity.z * o.velocity.z).sqrt();
                        let plunge = (-o.velocity.y).max(0.0);
                        if hspeed > 0.6 || plunge > 0.9 {
                            let span = ((hi.x - lo.x).max(hi.z - lo.z) * 0.55).clamp(0.7, 2.5);
                            let strength = (0.18 * hspeed + 0.45 * plunge).clamp(0.25, 2.5);
                            water_waves.push([mid.x, mid.z, span, strength]);
                        }
                    }
                }
            }
            let mut mine = Vec::new();
            let from = stamps.len();
            v.stamps_after(tick, index, o.rotation, o.velocity, o.mass, dt, &mut stamps, &mut mine);
            debug_assert_eq!(stamps.len() - from, mine.len());
            owners.extend(mine.into_iter().map(|m| (index, m)));
            // (its parts where its chassis is now)
            let (p, q) = (o.position, o.rotation);
            let poses: Vec<(ObjectId, DVec3, DQuat)> = v
                .parts
                .iter()
                .filter_map(|m| match (m.wheel, m.rest) {
                    (Some(i), _) if !v.wheels[i].lost => {
                        let (pp, pq) = wheel_pose(p, q, &v.spec.wheels[i], &v.wheels[i], m.dims);
                        Some((m.object, pp, pq))
                    }
                    (None, Some(rest)) => {
                        let (pp, pq) = part_pose(p, q, rest, m.spin * v.spin, m.dims);
                        Some((m.object, pp, pq))
                    }
                    _ => None,
                })
                .collect();
            let (velocity, spin) = (o.velocity, o.angular_velocity);
            for (id, pp, pq) in poses {
                if let Some(part) = self.objects.get_mut(id) {
                    part.velocity = if dt > 0.0 { (pp - part.position) / dt } else { velocity };
                    part.angular_velocity = spin;
                    part.position = pp;
                    part.rotation = pq;
                }
            }
        }
        for [wx, wz, r, s] in water_waves {
            self.disturb_water(wx, wz, r, s);
        }
        if stamps.is_empty() {
            return;
        }
        let mut results = Vec::new();
        self.press(&stamps, Some(&mut results));
        // (each vehicle's own stamps, results and owners, in its order)
        let mut by: FxHashMap<usize, (Vec<Stamp>, Vec<StampOwner>, Vec<StampResult>)> = FxHashMap::default();
        for ((s, (index, o)), r) in stamps.into_iter().zip(owners).zip(results) {
            let e = by.entry(index).or_default();
            e.0.push(s);
            e.1.push(o);
            e.2.push(r);
        }
        for (index, (s, o, r)) in by {
            self.vehicles[index].pressed(&s, &o, &r);
        }
    }

    /// The characters' footfalls of the step pressed (`footfalls`): the actors' walkers and the model actors' bodies.
    pub(crate) fn press_footfalls(&mut self, dt: f64) {
        if self.terrain.columns.is_empty() {
            return;
        }
        let mut stamps = Vec::new();
        for a in self.actors.list.iter_mut() {
            a.character.footfalls(dt, &mut stamps);
        }
        for c in self.physics.characters.iter_mut() {
            c.footfalls(dt, &mut stamps);
        }
        self.model_actors.footfalls(dt, &mut stamps);
        if !stamps.is_empty() {
            self.press(&stamps, None);
        }
    }

    /// The player giving controls (`command_player`) at vehicle `vehicle_id`'s wheel: refused while another is seated at its first seat,
    /// or drove it within the last second.
    pub(crate) fn takes_wheel(&mut self, vehicle_id: u32) -> Result<(), String> {
        let (who, tick) = (self.command_player.clone(), self.tick);
        let seated = match self.vehicle_drivers.get(&vehicle_id) {
            Some((other, last, seated)) if *other != who => {
                if *seated || tick.saturating_sub(*last) < 60 {
                    return Err("another player drives it".into());
                }
                false
            }
            Some((_, _, seated)) => *seated,
            None => false,
        };
        self.vehicle_drivers.insert(vehicle_id, (who, tick, seated));
        Ok(())
    }

    /// Player `who` gone (a server's): the vehicles it drove let go, their brakes held, its riders' seats freed (`riders`: whether an
    /// actor is its own).
    pub fn release_vehicles(&mut self, who: &str, riders: impl Fn(&str) -> bool) {
        let driven: Vec<u32> = self.vehicle_drivers.iter().filter(|(_, d)| d.0 == who).map(|(&id, _)| id).collect();
        for id in driven {
            self.vehicle_drivers.remove(&id);
            if let Some(i) = self.vehicle_ids.iter().position(|&v| v == id) {
                self.vehicles[i].controls = tp_physics::VehicleControls { brake: 1.0, ..Default::default() };
            }
        }
        for v in &mut self.vehicles {
            v.riders.retain(|(_, w)| !riders(w));
        }
    }

    /// `vehicle/v1` for the vehicle of number `vehicle_id`: its controls, its autopilot.
    pub fn command_vehicle(&mut self, vehicle_id: u32, c: &VehicleCommand) -> Result<(), String> {
        let idx = self.vehicle_ids.iter().position(|&id| id == vehicle_id).ok_or_else(|| format!("Vehicle {vehicle_id} not found"))?;
        self.vehicles[idx].command(c)
    }

    /// The number of the vehicle on object `name` (a scene's id).
    pub fn vehicle_named(&self, name: &str) -> Option<u32> {
        self.vehicles.iter().zip(&self.vehicle_ids).find(|(v, _)| self.objects.get(v.id).is_some_and(|o| o.name == name)).map(|(_, &id)| id)
    }

}

