//! The engine's commands on the wire (`schema.ts`): each [`Command`] coded by hand, an object named by its network handle or, for one
//! the client made itself (a scene's, a scattered one never sent), by its name; the names a client makes (its character, a structure)
//! made its own by the server (`name__<handle>`, [`own_name`]: an actor's id takes letters, digits, `_` and `-` only), and its own shown
//! back without the suffix ([`local_name`]).

use glam::DQuat;
use tp_physics::{HoldOptions, JointTone, ObjectId, VehicleCommand, VehicleControls};
use tp_world::{Command, ModifyOp, ModifyShape, Mode, PlaceLight, PlaceRequest, SeatRequest, UndoMode, VelocityBody, WeatherCommand};

use crate::codec::{FrameError, Read, Reader, Writer};

/// An object as a command names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObjRef {
    /// Its network handle (an object the server sent).
    Handle(u32),
    /// Its name (an object both sides made from the scene: the server finds it so).
    Name(String),
}

fn write_ref(w: &mut Writer, r: &ObjRef) {
    match r {
        ObjRef::Handle(h) => {
            w.u8(0);
            w.varint(u64::from(*h));
        }
        ObjRef::Name(n) => {
            w.u8(1);
            w.text(n);
        }
    }
}

fn read_ref(r: &mut Reader) -> Read<ObjRef> {
    Ok(match r.u8()? {
        0 => ObjRef::Handle(r.varint()? as u32),
        1 => ObjRef::Name(r.text()?),
        _ => return Err(FrameError("object reference")),
    })
}

/// How a server reads a client's names.
pub trait WireNames {
    /// The object a reference names (none: unknown to the server).
    fn object(&self, r: &ObjRef) -> Option<ObjectId>;
    /// A name the client makes (a new actor's, a structure's, a block's, a placed object's): the player's own.
    fn made(&self, name: &str) -> String;
    /// A name the client refers to (an actor, a vehicle's object): the server's, the player's own when it has one by that name.
    fn named(&self, name: &str) -> String;
}

/// Whether `name` is already a player's (`…__<digits>` before its end or a `/` or `:`).
pub fn is_owned(name: &str) -> bool {
    let mut rest = name;
    while let Some(i) = rest.find("__") {
        let after = &rest[i + 2..];
        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && (after.len() == digits || after[digits..].starts_with(['/', ':'])) {
            return true;
        }
        rest = &rest[i + 2..];
    }
    false
}

/// `name` made the player's (`suffix`: `__<handle>`): the suffix after its first segment (`player` → `player__3`, `player/hips` →
/// `player__3/hips`); a name already someone's is kept.
pub fn own_name(name: &str, suffix: &str) -> String {
    if is_owned(name) {
        return name.to_string();
    }
    match name.find(['/', ':']) {
        Some(i) => format!("{}{suffix}{}", &name[..i], &name[i..]),
        None => format!("{name}{suffix}"),
    }
}

/// A server's name as its own player sees it: its suffix taken out (`player__3/hips` → `player/hips` for player 3); another's kept.
pub fn local_name(name: &str, suffix: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut rest = name;
    while let Some(i) = rest.find(suffix) {
        let after = &rest[i + suffix.len()..];
        let ends = after.is_empty() || after.starts_with(['/', ':']);
        out.push_str(&rest[..i]);
        if !ends {
            out.push_str(suffix);
        }
        rest = after;
    }
    out.push_str(rest);
    out
}

fn mode_u8(m: Mode) -> u8 {
    match m {
        Mode::Static => 0,
        Mode::Rigid => 1,
        Mode::Soft => 2,
        Mode::Fluid => 3,
        Mode::Debris => 4,
        Mode::Kinematic => 5,
    }
}

pub fn mode_of(v: u8) -> Mode {
    match v {
        1 => Mode::Rigid,
        2 => Mode::Soft,
        3 => Mode::Fluid,
        4 => Mode::Debris,
        5 => Mode::Kinematic,
        _ => Mode::Static,
    }
}

pub fn write_mode(w: &mut Writer, m: Mode) {
    w.u8(mode_u8(m));
}

fn undo_u8(u: UndoMode) -> u8 {
    match u {
        UndoMode::Strict => 0,
        UndoMode::Live => 1,
        UndoMode::None => 2,
    }
}

fn undo_of(v: u8) -> UndoMode {
    match v {
        1 => UndoMode::Live,
        2 => UndoMode::None,
        _ => UndoMode::Strict,
    }
}

fn write_opt_text(w: &mut Writer, s: &Option<String>) {
    w.bool(s.is_some());
    if let Some(s) = s {
        w.text(s);
    }
}

fn read_opt_text(r: &mut Reader) -> Read<Option<String>> {
    Ok(if r.bool()? { Some(r.text()?) } else { None })
}

fn write_serde<T: serde::Serialize>(w: &mut Writer, v: &T) {
    w.text(&serde_json::to_string(v).unwrap_or_default());
}

fn read_serde<T: serde::de::DeserializeOwned>(r: &mut Reader) -> Read<T> {
    let b = r.clone().bytes()?;
    read_json(r)?;
    serde_json::from_slice(b).map_err(|_| FrameError("command field"))
}

/// A JSON value, its numbers looked at as the frame's own are.
fn read_json(r: &mut Reader) -> Read<serde_json::Value> {
    fn counted(v: &serde_json::Value) -> bool {
        match v {
            serde_json::Value::Number(n) => n.as_f64().is_none_or(|x| (x as f32).is_finite()),
            serde_json::Value::Array(a) => a.iter().all(counted),
            serde_json::Value::Object(o) => o.values().all(counted),
            _ => true,
        }
    }
    let v = r.json()?;
    r.out_of_range |= !counted(&v);
    Ok(v)
}

fn write_arr3(w: &mut Writer, a: [f64; 3]) {
    for v in a {
        w.f64(v);
    }
}

fn read_arr3(r: &mut Reader) -> Read<[f64; 3]> {
    Ok([r.f64()?, r.f64()?, r.f64()?])
}

fn write_opt_quat(w: &mut Writer, q: Option<DQuat>) {
    w.bool(q.is_some());
    if let Some(q) = q {
        w.dquat(q);
    }
}

fn read_opt_turn(r: &mut Reader) -> Read<Option<DQuat>> {
    Ok(if r.bool()? { Some(r.turn()?) } else { None })
}

/// Command `c` written for a server, its objects named by `refs` (`None` for an object it cannot name: the command is not written,
/// `false`).
pub fn write_command(w: &mut Writer, c: &Command, refs: &dyn Fn(ObjectId) -> Option<ObjRef>) -> bool {
    let start = w.len();
    let ok = write_command_inner(w, c, refs);
    if !ok {
        w.buf.truncate(start);
    }
    ok
}

fn write_command_inner(w: &mut Writer, c: &Command, refs: &dyn Fn(ObjectId) -> Option<ObjRef>) -> bool {
    macro_rules! obj {
        ($o:expr) => {
            match refs($o) {
                Some(r) => write_ref(w, &r),
                None => return false,
            }
        };
    }
    match c {
        Command::Slice { object, point, normal, apart_mps } => {
            w.u8(0);
            obj!(*object);
            w.dvec3(*point);
            w.dvec3(*normal);
            w.f64(*apart_mps);
        }
        Command::Dig { center, radius_m, material } => {
            w.u8(1);
            w.dvec3(*center);
            w.f64(*radius_m);
            w.bool(material.is_some());
            w.u8(material.unwrap_or(0));
        }
        Command::Shoot { origin, dir, speed_mps, radius_m, material } => {
            w.u8(2);
            w.dvec3(*origin);
            w.dvec3(*dir);
            w.f64(*speed_mps);
            w.f64(*radius_m);
            w.u8(*material);
        }
        Command::Bullet { point, direction, radius_m, energy, impulse, object } => {
            w.u8(3);
            w.dvec3(*point);
            w.dvec3(*direction);
            w.f64(*radius_m);
            w.f64(*energy);
            w.f64(*impulse);
            w.bool(object.is_some());
            if let Some(o) = object {
                obj!(*o);
            }
        }
        Command::Explode { center, radius_m, force, ignite, seed } => {
            w.u8(4);
            w.dvec3(*center);
            w.f64(*radius_m);
            w.f64(*force);
            w.bool(*ignite);
            w.u32(*seed);
        }
        Command::ModifyVolume { shape, op, material, only_materials, undo, targets } => {
            w.u8(5);
            match shape {
                ModifyShape::Sphere { center, radius_m } => {
                    w.u8(0);
                    write_arr3(w, *center);
                    w.f64(*radius_m);
                }
                ModifyShape::Box { min, max } => {
                    w.u8(1);
                    write_arr3(w, *min);
                    write_arr3(w, *max);
                }
                ModifyShape::Blade { center, normal, half_width_m, half_thickness_m } => {
                    w.u8(2);
                    write_arr3(w, *center);
                    write_arr3(w, *normal);
                    w.f64(*half_width_m);
                    w.f64(*half_thickness_m);
                }
                ModifyShape::Slab { center, half_extents, rotation } => {
                    w.u8(3);
                    write_arr3(w, *center);
                    write_arr3(w, *half_extents);
                    rotation.iter().for_each(|&x| w.f64(x));
                }
            }
            w.u8(match op {
                ModifyOp::Remove => 0,
                ModifyOp::Add => 1,
                ModifyOp::Replace => 2,
            });
            w.u8(*material);
            w.bool(only_materials.is_some());
            if let Some(m) = only_materials {
                w.bytes(m);
            }
            w.u8(undo_u8(*undo));
            w.bool(targets.is_some());
            if let Some(t) = targets {
                w.varint(t.len() as u64);
                for o in t {
                    obj!(*o);
                }
            }
        }
        Command::AddBlock { name, origin, rotation, dims_cm, material, mode, undo } => {
            w.u8(6);
            w.text(name);
            w.dvec3(*origin);
            w.dquat(*rotation);
            for d in dims_cm {
                w.svarint(i64::from(*d));
            }
            w.u8(*material);
            write_mode(w, *mode);
            w.u8(undo_u8(*undo));
        }
        Command::CreateStructure { id, name, position, rotation, dims, material } => {
            w.u8(7);
            write_opt_text(w, id);
            write_opt_text(w, name);
            w.dvec3(*position);
            w.dquat(*rotation);
            for d in dims {
                w.svarint(i64::from(*d));
            }
            w.u8(*material);
        }
        Command::Undo { mode } => {
            w.u8(8);
            w.u8(undo_u8(*mode));
        }
        Command::Redo => w.u8(9),
        Command::Recolor { object, center, radius_m, paint } => {
            w.u8(10);
            obj!(*object);
            w.dvec3(*center);
            w.f64(*radius_m);
            w.u8(*paint);
        }
        Command::Weather(c) => {
            w.u8(11);
            write_serde(w, c);
        }
        Command::Ignite { center, radius_m } => {
            w.u8(12);
            w.dvec3(*center);
            w.f64(*radius_m);
        }
        Command::Douse { center, radius_m } => {
            w.u8(13);
            w.dvec3(*center);
            w.f64(*radius_m);
        }
        Command::Push { object, impulse, point } | Command::PushSilent { object, impulse, point } => {
            w.u8(if matches!(c, Command::Push { .. }) { 14 } else { 15 });
            obj!(*object);
            w.dvec3(*impulse);
            w.opt_dvec3(*point);
        }
        Command::SetVelocity { object, linear, angular } => {
            w.u8(16);
            obj!(*object);
            w.dvec3(*linear);
            w.opt_dvec3(*angular);
        }
        Command::Velocity { bodies, contacts } => {
            w.u8(17);
            w.varint(bodies.len() as u64);
            for b in bodies {
                obj!(b.object);
                w.opt_dvec3(b.linear);
                w.opt_dvec3(b.angular);
            }
            w.bool(contacts.is_some());
            if let Some(h) = contacts {
                for v in [h.keep, h.floor_keep, h.out, h.turn, h.step] {
                    w.f64(v);
                }
            }
        }
        Command::VehicleSeat(s) => {
            w.u8(18);
            w.text(&s.vehicle);
            write_opt_text(w, &s.seat);
            w.text(&s.who);
            w.bool(s.swap);
            w.opt_f64(s.radius);
            w.opt_f64(s.height);
        }
        Command::SetTimeScale { scale } => {
            w.u8(19);
            w.f64(*scale);
        }
        Command::WaterPour { wx, wz, volume_m3 } => {
            w.u8(20);
            w.f64(*wx);
            w.f64(*wz);
            w.f64(*volume_m3);
        }
        Command::WaterSource { wx, wz, depth_cells } => {
            w.u8(21);
            w.f64(*wx);
            w.f64(*wz);
            w.f64(*depth_cells);
        }
        Command::WaterFlow { wx, wz, rate_l_per_s, drain } => {
            w.u8(22);
            w.f64(*wx);
            w.f64(*wz);
            w.f64(*rate_l_per_s);
            w.bool(*drain);
        }
        Command::WaterStop { wx, wz } => {
            w.u8(23);
            w.f64(*wx);
            w.f64(*wz);
        }
        Command::SetMotor { joint_id, target, aim, tone } => {
            w.u8(24);
            w.text(joint_id);
            w.opt_f64(*target);
            write_opt_quat(w, *aim);
            w.bool(tone.is_some());
            if let Some(t) = tone {
                write_serde(w, t);
            }
        }
        Command::SetPose { object, position, rotation } => {
            w.u8(25);
            obj!(*object);
            w.dvec3(*position);
            w.dquat(*rotation);
        }
        Command::VehicleDrive { vehicle_id, controls } => {
            w.u8(26);
            w.varint(u64::from(*vehicle_id));
            write_serde(w, controls);
        }
        Command::Vehicle { vehicle_id, command } => {
            w.u8(27);
            w.varint(u64::from(*vehicle_id));
            for v in [command.throttle, command.brake, command.steer, command.pitch, command.roll, command.yaw, command.pace] {
                w.opt_f64(v);
            }
            match &command.path {
                None => w.u8(0),
                Some(None) => w.u8(1),
                Some(Some(path)) => {
                    w.u8(2);
                    w.varint(path.len() as u64);
                    for p in path {
                        w.varint(p.len() as u64);
                        for v in p {
                            w.f64(*v);
                        }
                    }
                }
            }
        }
        Command::ActorRagdoll { actor_id, active, impulse } => {
            w.u8(28);
            w.varint(u64::from(*actor_id));
            w.bool(*active);
            w.opt_dvec3(*impulse);
        }
        Command::ActorRevive { actor_id } => {
            w.u8(29);
            w.varint(u64::from(*actor_id));
        }
        Command::ModelActor(v) => {
            w.u8(30);
            w.json(v);
        }
        Command::Aimed { tick, object, local, energy, command } => {
            w.u8(31);
            w.f64(*tick);
            w.bool(object.is_some());
            if let Some(o) = object {
                obj!(*o);
            }
            w.opt_dvec3(*local);
            w.opt_f64(*energy);
            if !write_command_inner(w, command, refs) {
                return false;
            }
        }
        Command::GrabStart { object, local_point, target, max_force } => {
            w.u8(32);
            obj!(*object);
            w.dvec3(*local_point);
            w.dvec3(*target);
            w.f64(*max_force);
        }
        Command::GrabMove { target } => {
            w.u8(33);
            w.dvec3(*target);
        }
        Command::GrabRelease => w.u8(34),
        Command::AddVehicle { scene, vehicle, name, near, heading } => {
            w.u8(37);
            w.text(scene);
            w.text(vehicle);
            write_opt_text(w, name);
            w.dvec3(*near);
            w.f64(*heading);
        }
        Command::RemoveVehicle { name } => {
            w.u8(38);
            w.text(name);
        }
        Command::SunHour { hour } => {
            w.u8(36);
            w.bool(hour.is_some());
            w.f32(hour.unwrap_or(0.0));
        }
        Command::PlaceGroup { requests, undo } => {
            w.u8(39);
            w.u8(undo_u8(*undo));
            w.varint(requests.len() as u64);
            for p in requests {
                write_place(w, p);
            }
        }
        Command::RemoveObject { object, undo } => {
            w.u8(40);
            obj!(*object);
            w.u8(undo_u8(*undo));
        }
        Command::Place(p) => {
            w.u8(35);
            write_place(w, p);
        }
    }
    true
}

fn write_place(w: &mut Writer, p: &PlaceRequest) {
    w.dvec3(p.point);
    write_serde(w, &p.prefab);
    w.bool(p.design.is_some());
    if let Some(d) = &p.design {
        write_serde(w, &**d);
    }
    write_opt_text(w, &p.material);
    w.bool(p.light.is_some());
    if let Some(l) = p.light {
        write_arr3(w, l.offset);
        write_arr3(w, l.color);
        w.f64(l.radius);
    }
    w.f64(p.yaw);
    write_opt_text(w, &p.name);
    write_opt_text(w, &p.object);
    w.bool(p.dry_run);
    w.bool(p.clear);
}

fn read_place(r: &mut Reader, names: &dyn WireNames) -> Read<PlaceRequest> {
    let point = r.place()?;
    let prefab = read_serde::<tp_scene::PartsPrefab>(r)?;
    let design = if r.bool()? { Some(Box::new(read_serde::<tp_scene::ObjectDocument>(r)?)) } else { None };
    let material = read_opt_text(r)?;
    let light = if r.bool()? { Some(PlaceLight { offset: read_arr3(r)?, color: read_arr3(r)?, radius: r.f64()? }) } else { None };
    let yaw = r.f64()?;
    let name = read_opt_text(r)?.map(|n| names.made(&n));
    let object = read_opt_text(r)?.map(|n| names.named(&n));
    Ok(PlaceRequest { point, prefab, design, material, light, yaw, name, object, dry_run: r.bool()?, clear: r.bool()? })
}

/// A client's command read back on the server (`None`: it names an object the server has not, or a name it cannot read).
pub fn read_command(r: &mut Reader, names: &dyn WireNames) -> Read<Option<Command>> {
    macro_rules! obj {
        () => {{
            let rf = read_ref(r)?;
            match names.object(&rf) {
                Some(o) => o,
                None => return Ok(None),
            }
        }};
    }
    let c = match r.u8()? {
        0 => Command::Slice { object: obj!(), point: r.place()?, normal: r.dvec3()?, apart_mps: r.f64()? },
        1 => {
            let (center, radius_m, some, m) = (r.place()?, r.f64()?, r.bool()?, r.u8()?);
            Command::Dig { center, radius_m, material: some.then_some(m) }
        }
        2 => Command::Shoot { origin: r.place()?, dir: r.dvec3()?, speed_mps: r.f64()?, radius_m: r.f64()?, material: r.u8()? },
        3 => {
            let (point, direction, radius_m, energy, impulse) = (r.place()?, r.dvec3()?, r.f64()?, r.f64()?, r.f64()?);
            let object = if r.bool()? { Some(obj!()) } else { None };
            Command::Bullet { point, direction, radius_m, energy, impulse, object }
        }
        4 => Command::Explode { center: r.place()?, radius_m: r.f64()?, force: r.f64()?, ignite: r.bool()?, seed: r.u32()? },
        5 => {
            let shape = match r.u8()? {
                0 => ModifyShape::Sphere { center: r.place()?.to_array(), radius_m: r.f64()? },
                1 => ModifyShape::Box { min: r.place()?.to_array(), max: r.place()?.to_array() },
                2 => ModifyShape::Blade { center: r.place()?.to_array(), normal: read_arr3(r)?, half_width_m: r.f64()?, half_thickness_m: r.f64()? },
                3 => ModifyShape::Slab { center: r.place()?.to_array(), half_extents: read_arr3(r)?, rotation: [r.f64()?, r.f64()?, r.f64()?, r.f64()?] },
                _ => return Err(FrameError("modify shape")),
            };
            let op = match r.u8()? {
                0 => ModifyOp::Remove,
                1 => ModifyOp::Add,
                _ => ModifyOp::Replace,
            };
            let material = r.u8()?;
            let only_materials = if r.bool()? { Some(r.bytes()?.to_vec()) } else { None };
            let undo = undo_of(r.u8()?);
            let targets = if r.bool()? {
                let n = r.count(2)?;
                let mut t = Vec::with_capacity(n);
                for _ in 0..n {
                    t.push(obj!());
                }
                Some(t)
            } else {
                None
            };
            Command::ModifyVolume { shape, op, material, only_materials, undo, targets }
        }
        6 => {
            let name = names.made(&r.text()?);
            let (origin, rotation) = (r.place()?, r.turn()?);
            let dims_cm = [r.svarint()? as i32, r.svarint()? as i32, r.svarint()? as i32];
            Command::AddBlock { name, origin, rotation, dims_cm, material: r.u8()?, mode: mode_of(r.u8()?), undo: undo_of(r.u8()?) }
        }
        7 => {
            let id = read_opt_text(r)?.map(|s| names.made(&s));
            let name = read_opt_text(r)?;
            let (position, rotation) = (r.place()?, r.turn()?);
            let dims = [r.svarint()? as i32, r.svarint()? as i32, r.svarint()? as i32];
            Command::CreateStructure { id, name, position, rotation, dims, material: r.u8()? }
        }
        8 => Command::Undo { mode: undo_of(r.u8()?) },
        9 => Command::Redo,
        10 => Command::Recolor { object: obj!(), center: r.place()?, radius_m: r.f64()?, paint: r.u8()? },
        11 => Command::Weather(read_serde::<WeatherCommand>(r)?),
        12 => Command::Ignite { center: r.place()?, radius_m: r.f64()? },
        13 => Command::Douse { center: r.place()?, radius_m: r.f64()? },
        t @ (14 | 15) => {
            let (object, impulse, point) = (obj!(), r.dvec3()?, if r.bool()? { Some(r.place()?) } else { None });
            if t == 14 { Command::Push { object, impulse, point } } else { Command::PushSilent { object, impulse, point } }
        }
        16 => Command::SetVelocity { object: obj!(), linear: r.dvec3()?, angular: r.opt_dvec3()? },
        17 => {
            let n = r.count(3)?;
            let mut bodies = Vec::with_capacity(n);
            for _ in 0..n {
                bodies.push(VelocityBody { object: obj!(), linear: r.opt_dvec3()?, angular: r.opt_dvec3()? });
            }
            let contacts =
                if r.bool()? { Some(HoldOptions { keep: r.f64()?, floor_keep: r.f64()?, out: r.f64()?, turn: r.f64()?, step: r.f64()? }) } else { None };
            Command::Velocity { bodies, contacts }
        }
        18 => {
            let vehicle = names.named(&r.text()?);
            let seat = read_opt_text(r)?;
            let who = names.named(&r.text()?);
            Command::VehicleSeat(SeatRequest { vehicle, seat, who, swap: r.bool()?, radius: r.opt_f64()?, height: r.opt_f64()? })
        }
        19 => Command::SetTimeScale { scale: r.f64()? },
        20 => Command::WaterPour { wx: r.along()?, wz: r.along()?, volume_m3: r.f64()? },
        21 => Command::WaterSource { wx: r.along()?, wz: r.along()?, depth_cells: r.f64()? },
        22 => Command::WaterFlow { wx: r.along()?, wz: r.along()?, rate_l_per_s: r.f64()?, drain: r.bool()? },
        23 => Command::WaterStop { wx: r.along()?, wz: r.along()? },
        24 => {
            let joint_id = r.text()?;
            let (target, aim) = (r.opt_f64()?, read_opt_turn(r)?);
            let tone = if r.bool()? { Some(read_serde::<JointTone>(r)?) } else { None };
            Command::SetMotor { joint_id, target, aim, tone }
        }
        25 => Command::SetPose { object: obj!(), position: r.place()?, rotation: r.turn()? },
        26 => {
            let (vehicle_id, c) = (r.varint()? as u32, read_serde::<VehicleControls>(r)?);
            let [throttle, steer, pitch, roll, yaw] = [c.throttle, c.steer, c.pitch, c.roll, c.yaw].map(|v| v.clamp(-1.0, 1.0));
            Command::VehicleDrive { vehicle_id, controls: VehicleControls { throttle, steer, pitch, roll, yaw, brake: c.brake.clamp(0.0, 1.0) } }
        }
        27 => {
            let vehicle_id = r.varint()? as u32;
            let mut v = [None; 7];
            for x in &mut v {
                *x = r.opt_f64()?;
            }
            let path = match r.u8()? {
                0 => None,
                1 => Some(None),
                _ => {
                    let n = r.count(1)?;
                    let mut path = Vec::with_capacity(n);
                    for _ in 0..n {
                        let k = r.count(8)?;
                        let mut p = Vec::with_capacity(k);
                        for _ in 0..k {
                            p.push(r.f64()?);
                        }
                        path.push(p);
                    }
                    Some(Some(path))
                }
            };
            let command =
                VehicleCommand { throttle: v[0], brake: v[1], steer: v[2], pitch: v[3], roll: v[4], yaw: v[5], pace: v[6], path };
            Command::Vehicle { vehicle_id, command }
        }
        28 => Command::ActorRagdoll { actor_id: r.varint()? as u32, active: r.bool()?, impulse: r.opt_dvec3()? },
        29 => Command::ActorRevive { actor_id: r.varint()? as u32 },
        30 => {
            let mut v = read_json(r)?;
            let spawn = v.get("type").and_then(|t| t.as_str()) == Some("actor-spawn/v1");
            if let Some(id) = v.get("id").and_then(|i| i.as_str()).map(str::to_string) {
                v["id"] = serde_json::Value::String(if spawn { names.made(&id) } else { names.named(&id) });
            }
            Command::ModelActor(v)
        }
        31 => {
            let tick = r.f64()?;
            let object = if r.bool()? { Some(obj!()) } else { None };
            let (local, energy) = (r.opt_dvec3()?, r.opt_f64()?);
            // (its kind looked at before it is read)
            if r.buf.get(r.pos) == Some(&31) {
                return Err(FrameError("aimed within aimed"));
            }
            let Some(inner) = read_command(r, names)? else { return Ok(None) };
            Command::Aimed { tick, object, local, energy, command: Box::new(inner) }
        }
        32 => Command::GrabStart { object: obj!(), local_point: r.dvec3()?, target: r.place()?, max_force: r.f64()? },
        33 => Command::GrabMove { target: r.place()? },
        34 => Command::GrabRelease,
        35 => Command::Place(Box::new(read_place(r, names)?)),
        39 => {
            let undo = undo_of(r.u8()?);
            let n = r.varint()? as usize;
            if n > tp_world::place::GROUP_MOST {
                return Err(FrameError("objects of a group"));
            }
            Command::PlaceGroup { requests: (0..n).map(|_| read_place(r, names)).collect::<Read<Vec<_>>>()?, undo }
        }
        40 => Command::RemoveObject { object: obj!(), undo: undo_of(r.u8()?) },
        37 => {
            let (scene, vehicle) = (r.text()?, r.text()?);
            let name = read_opt_text(r)?.map(|n| names.made(&n));
            Command::AddVehicle { scene, vehicle, name, near: r.place()?, heading: r.f64()? }
        }
        38 => Command::RemoveVehicle { name: names.named(&r.text()?) },
        36 => {
            let (some, h) = (r.bool()?, r.f32()?);
            Command::SunHour { hour: some.then_some(h) }
        }
        _ => return Err(FrameError("command kind")),
    };
    Ok(Some(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_made_and_shown_back() {
        assert_eq!(own_name("player", "__3"), "player__3");
        assert_eq!(own_name("player/hips", "__3"), "player__3/hips");
        assert_eq!(own_name("other__2", "__3"), "other__2");
        assert_eq!(own_name("my__box", "__3"), "my__box__3");
        assert_eq!(local_name("player__3", "__3"), "player");
        assert_eq!(local_name("player__3/hips", "__3"), "player/hips");
        assert_eq!(local_name("player__31", "__3"), "player__31");
        assert_eq!(local_name("player__2/hips", "__3"), "player__2/hips");
    }

    /// A cut's shape reaches its server as it was given: the cells it takes are read from its numbers on both sides.
    #[test]
    fn a_cuts_shape_comes_whole() {
        struct Nothing;
        impl WireNames for Nothing {
            fn object(&self, _: &ObjRef) -> Option<ObjectId> {
                None
            }
            fn made(&self, name: &str) -> String {
                name.into()
            }
            fn named(&self, name: &str) -> String {
                name.into()
            }
        }
        let rotation = DQuat::from_euler(glam::EulerRot::YXZ, 0.7, -0.4, 0.1).to_array();
        for shape in [
            ModifyShape::Sphere { center: [1.0, 2.0, 3.0], radius_m: 0.3 },
            ModifyShape::Box { min: [1.0, 2.0, 3.0], max: [1.1, 2.2, 3.3] },
            ModifyShape::Blade { center: [1.0, 2.0, 3.0], normal: [0.6, 0.0, 0.8], half_width_m: 2.0, half_thickness_m: 0.01 },
            ModifyShape::Slab { center: [1.0, 2.0, 3.0], half_extents: [1.0, 0.05, 1.3], rotation },
        ] {
            let c = Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: Some(vec![3, 4]), undo: UndoMode::None, targets: None };
            let mut w = Writer::new();
            assert!(write_command(&mut w, &c, &|_| None));
            let mut r = Reader::new(&w.buf);
            let Ok(Some(Command::ModifyVolume { shape: read, only_materials, .. })) = read_command(&mut r, &Nothing) else { panic!("{shape:?} not read") };
            assert!(read == shape && only_materials == Some(vec![3, 4]) && r.at_end(), "{shape:?} read as {read:?}");
        }
    }
}
