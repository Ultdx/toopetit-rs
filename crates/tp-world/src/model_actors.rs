//! A scene's actors made of models (`actors.ts:Actors`, phases 24, 29, 30, 37 and 38): each actor's parts the scene's KINEMATIC objects
//! `<actor>/<part>` (made by `tp_scene::models::resolve_models`), carried (no collider: its walking body is what touches the world),
//! posed at each step from its clip by the model's poser (`tp_scene::models::pose`), faded from the clip before; an actor farther than
//! `FAR` from every focus point posed one step in `FAR_EVERY`. `actor/v1` drives them (`command`): a clip and its fade, a clip played once
//! (`then`), a heading to face or keep, a direction to walk (`move`) or a path, an aim laid over the clip, a jump, a pose to go limp from,
//! joints cut (`sever`) and their tone (`tone`, `follow`, `upright`).
//!
//! Gone limp (`ragdoll`, `limpen`): each part a rigid object leaving with its drive's speed and a share of an impulse, a ball joint at its
//! bone's head between it and its parent part (`ActorJoint`, the machines' `addJoint`: kept here as specs, built in Rapier by the world,
//! `actor_physics.rs`). A part cut at a joint (`checkCuts`: no matter of either side within the reach both had in the model) makes the
//! subtree under it limp, the whole actor past `WHOLE_SHARE` of its cells; a piece of the parent that still holds the pivot is joined to
//! the subtree there (`stump`). What is cut off a part is split by the world (`actor_parts.rs`): the piece nearest its bone's head stays.

use std::sync::Arc;

use glam::{DQuat, DVec3, IVec3};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use slotmap::SlotMap;
use tp_math::{hypot2, hypot3, js_cos, js_sin};
use tp_physics::{CROSSED_HEIGHT, Character, Climb, Cross, Gesture, Medium, ObjectId, PhysicsEngine, StaticMatter, Swim, TRAVERSES, Traverse, WalkerInput, WalkerState, walk_step};
use tp_scene::models::feet::{FootPlace, Leg};
use tp_scene::models::gltf::js_hypot;
use tp_scene::models::pose::{PartFrames, Poser, multiply_q, part_pose, rotate_to, skeleton_data, yaw_q};
use tp_scene::models::skeleton::SkeletonData;
use tp_scene::models::{ModelData, ModelGenerator, actor_part_specs};
use tp_scene::SceneDescription;
use tp_voxel::SparseVolume;

use crate::actors::StaticWalkerQueries;
use crate::object::{Mode, VoxelObject};

/// The pace a clip of an actor plays at its own rate (m/s): a path walked faster plays it faster.
pub const WALK_SPEED: f64 = 1.4;
/// How fast an actor standing turns to a heading (degrees a second).
pub const ACTOR_TURN: f64 = 540.0;
/// An actor farther than `FAR` m from every focus point walks in simplified steps and has its parts posed one step in `FAR_EVERY`.
pub const FAR: f64 = 24.0;
pub const FAR_EVERY: u64 = 4;
/// Share of an actor's cells a severed subtree must reach for the whole actor to go limp.
pub const WHOLE_SHARE: f64 = 0.3;
/// Two parts whose matter is this near in the model as drawn (m) never touch; second: 0, every glued pair (`RAGDOLL_GLUED`).
pub const RAGDOLL_GLUED: [f64; 2] = [0.03, 0.0];
/// A limp actor's parts' damping, linear and angular per second (`physics-world.ts:RAGDOLL_DAMPING`).
pub const RAGDOLL_DAMPING: [f64; 2] = [0.1, 2.0];
const PAST: usize = 32;
const PAST_WORDS: usize = 13;
const DEG: f64 = std::f64::consts::PI / 180.0;

/// A part's pose: its corner in the world and its rotation.
pub type Pose = ([f64; 3], [f64; 4]);
const IDENTITY: Pose = ([0.0; 3], [0.0, 0.0, 0.0, 1.0]);

// ---- the oracle's arithmetic (`math.ts`, `kinematics.ts`), its groupings kept

#[inline]
fn rotate(v: [f64; 3], q: [f64; 4]) -> [f64; 3] {
    rotate_to(v[0], v[1], v[2], &q)
}
#[inline]
fn inv_q(q: [f64; 4]) -> [f64; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}
#[inline]
fn mul_q(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    multiply_q(&a, &b)
}
#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let l = hypot3(a[0], a[1], a[2]);
    mul3(a, 1.0 / if l == 0.0 { 1.0 } else { l })
}
/// `kinematics.ts:axisAngle`.
pub fn axis_angle(axis: [f64; 3], angle: f64) -> [f64; 4] {
    let n = normalize3(axis);
    let s = js_sin(angle / 2.0);
    [n[0] * s, n[1] * s, n[2] * s, js_cos(angle / 2.0)]
}
/// `kinematics.ts:anglesQ`: about x, then y, then z (degrees).
pub fn angles_q(a: [f64; 3]) -> [f64; 4] {
    mul_q(axis_angle([0.0, 0.0, 1.0], a[2] * DEG), mul_q(axis_angle([0.0, 1.0, 0.0], a[1] * DEG), axis_angle([1.0, 0.0, 0.0], a[0] * DEG)))
}
/// `kinematics.ts:clampAim`: a ball joint's target within its stops (a hinge's angle about its axis; a ball joint's turn by the
/// components Rapier's stops bound), normalised, w ≥ 0.
pub fn clamp_aim(stops: Option<&[f64]>, hinge: Option<[f64; 3]>, q: [f64; 4]) -> [f64; 4] {
    let l = js_hypot(&q);
    let l = if l == 0.0 { 1.0 } else { l };
    let s = if q[3] < 0.0 { -1.0 / l } else { 1.0 / l };
    let mut v = [q[0] * s, q[1] * s, q[2] * s, q[3] * s];
    if let Some(h) = hinge {
        let hl = js_hypot(&h);
        let along = (v[0] * h[0] + v[1] * h[1] + v[2] * h[2]) / hl;
        let mut angle = 2.0 * along.atan2(v[3]);
        if let Some(st) = stops {
            if angle < st[0] * DEG || angle > st[1] * DEG {
                let pi = std::f64::consts::PI;
                let wrap = |x: f64| ((((x + pi) % (2.0 * pi)) + 2.0 * pi) % (2.0 * pi) - pi).abs();
                angle = if wrap(angle - st[0] * DEG) <= wrap(angle - st[1] * DEG) { st[0] * DEG } else { st[1] * DEG };
            }
        }
        return axis_angle(h, angle);
    }
    let Some(st) = stops else { return v };
    for a in 0..3 {
        v[a] = js_sin((st[2 * a] * DEG) / 2.0).max(js_sin((st[2 * a + 1] * DEG) / 2.0).min(v[a]));
    }
    let n = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if n > 1.0 {
        let k = 1.0 / n.sqrt();
        return [v[0] * k, v[1] * k, v[2] * k, 0.0];
    }
    v[3] = (1.0 - n).sqrt();
    v
}
#[inline]
fn js_mod360(x: f64) -> f64 {
    ((x % 360.0) + 360.0) % 360.0
}
#[inline]
fn finite(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64).filter(|x| x.is_finite())
}
fn vec_of<const N: usize>(v: Option<&Value>) -> Option<[f64; N]> {
    let a = v?.as_array()?;
    if a.len() != N {
        return None;
    }
    let mut out = [0.0; N];
    for (k, x) in a.iter().enumerate() {
        out[k] = x.as_f64().filter(|x| x.is_finite())?;
    }
    Some(out)
}
/// A JS value's truth (`if (c.x)`).
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0 && !x.is_nan()),
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    }
}
/// A bone's name without its namespace (`mixamorig:Hips` → `Hips`).
fn bare(n: &str) -> &str {
    n.rsplit(':').next().unwrap_or(n)
}
/// `^(spine\d*|chest|upperchest|neck|head)(_\d+)?$`, case ignored: the bones an aim turns by default (`spine_01`, `neck_01` too: they turned nothing).
fn aims_by_default(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    let n = match n.rsplit_once('_') {
        Some((head, tail)) if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) => head.to_string(),
        _ => n,
    };
    if let Some(rest) = n.strip_prefix("spine") {
        return rest.bytes().all(|b| b.is_ascii_digit());
    }
    matches!(n.as_str(), "chest" | "upperchest" | "neck" | "head")
}

/// The oracle's mass of a volume (`computeMass`): its cells counted by palette entry, each entry's density, in entries' order.
pub fn oracle_mass(v: &SparseVolume, palette: &tp_voxel::Palette) -> f64 {
    let mut h = [0u64; 256];
    v.each(|_, _, _, m| h[m as usize] += 1);
    let mut mass = 0.0;
    for (m, &n) in h.iter().enumerate().skip(1) {
        if n != 0 {
            let rho = palette.material(m as u8).map_or(0.0, |x| x.density);
            mass += n as f64 * rho * 1e-6 * 1.0;
        }
    }
    mass
}

/// A model's parts made of their cells, in its order, with their masses: worked out for its first actor, shared by the others. Made cell by cell again for each, one that appeared in the
/// middle of a game cost its step tens of milliseconds.
pub struct ModelParts {
    data: Arc<ModelData>,
    /// Its colours' entries in the world's palette and what each weighs, and whether it has a palette of its own: what the cells and the masses come from.
    rows: [u8; 256],
    densities: Vec<f64>,
    painted: bool,
    parts: Vec<(Arc<SparseVolume>, f64)>,
    /// Which of them are glued to which (`gluedParts`).
    glued: Arc<Vec<bool>>,
}

impl ModelParts {
    fn colours(data: &ModelData, palette: &tp_voxel::Palette) -> Result<([u8; 256], Vec<f64>, bool), String> {
        let rows = palette.model_entries(&data.id, &data.palette).map_err(|e| e.to_string())?;
        let densities = rows[1..=data.palette.len().min(255)].iter().map(|&m| palette.material(m).map_or(0.0, |x| x.density)).collect();
        Ok((rows, densities, palette.own_of(&data.id).is_some()))
    }

    pub fn of(data: &Arc<ModelData>, palette: &tp_voxel::Palette) -> Result<Self, String> {
        let (rows, densities, painted) = Self::colours(data, palette)?;
        let make = |k: usize| -> Result<(Arc<SparseVolume>, f64), String> {
            let maker = ModelGenerator::from_palette(Arc::clone(data), Some(k), palette).map_err(|e| e.to_string())?;
            let volume = SparseVolume::from_generator(IVec3::from_array(maker.dims()), &maker, None).painted_as(data.paint(Some(k), palette));
            let mass = oracle_mass(&volume, palette);
            Ok((Arc::new(volume), mass))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let parts = {
            use rayon::prelude::*;
            (0..data.parts.len()).into_par_iter().map(make).collect::<Result<_, _>>()?
        };
        #[cfg(target_arch = "wasm32")]
        let parts = (0..data.parts.len()).map(make).collect::<Result<_, _>>()?;
        // (its skeleton and its clips out of their text too: kept with it)
        let _ = skeleton_data(data);
        Ok(Self { data: Arc::clone(data), rows, densities, painted, parts, glued: Self::glued_of(data) })
    }

    fn glued_of(data: &ModelData) -> Arc<Vec<bool>> {
        Arc::new(glued_parts(data, ((RAGDOLL_GLUED[0] / data.cell + 0.5).floor() as i32).max(1)))
    }

    /// Whether they are those of `data` with the colours of now.
    fn is_of(&self, data: &Arc<ModelData>, palette: &tp_voxel::Palette) -> bool {
        Arc::ptr_eq(&self.data, data) && Self::colours(data, palette).is_ok_and(|(r, d, p)| r == self.rows && d == self.densities && p == self.painted)
    }
}

// ---- ragdoll specs (phase 37)

/// How one joint of an actor goes limp: its stops (± a number on each axis, or six numbers), its tone, a hinge's axis.
#[derive(Debug, Clone, Default)]
pub struct RagdollJoint {
    pub stops: Option<Value>,
    pub stiffness: Option<f64>,
    pub damping: Option<f64>,
    pub hinge: Option<[f64; 3]>,
}

/// How an actor goes limp (`RagdollSpec`): every joint's, some by part, its parts apart or not, their damping.
#[derive(Debug, Clone, Default)]
pub struct RagdollSpec {
    pub all: RagdollJoint,
    pub bones: Vec<(String, RagdollJoint)>,
    pub self_collide: Option<bool>,
    pub linear_damping: Option<f64>,
    pub angular_damping: Option<f64>,
}

impl RagdollJoint {
    fn of(v: &Value) -> Self {
        Self {
            stops: v.get("stops").filter(|s| !s.is_null()).cloned(),
            stiffness: v.get("stiffness").and_then(Value::as_f64),
            damping: v.get("damping").and_then(Value::as_f64),
            hinge: vec_of::<3>(v.get("hinge")),
        }
    }
}

impl RagdollSpec {
    /// A model's spec then an actor's own (`limpSpecOf`: the own's fields over the model's, the bones merged by part).
    fn merged(model: Option<&Value>, own: Option<&Value>) -> Self {
        let mut r = Self::default();
        for v in [model, own].into_iter().flatten() {
            let j = RagdollJoint::of(v);
            if j.stops.is_some() {
                r.all.stops = j.stops;
            }
            if j.stiffness.is_some() {
                r.all.stiffness = j.stiffness;
            }
            if j.damping.is_some() {
                r.all.damping = j.damping;
            }
            if let Some(b) = v.get("selfCollide").and_then(Value::as_bool) {
                r.self_collide = Some(b);
            }
            if let Some(x) = v.get("linearDamping").and_then(Value::as_f64) {
                r.linear_damping = Some(x);
            }
            if let Some(x) = v.get("angularDamping").and_then(Value::as_f64) {
                r.angular_damping = Some(x);
            }
            if let Some(bones) = v.get("bones").and_then(Value::as_object) {
                for (name, b) in bones {
                    let j = RagdollJoint::of(b);
                    match r.bones.iter_mut().find(|(n, _)| n == name) {
                        Some(e) => e.1 = j,
                        None => r.bones.push((name.clone(), j)),
                    }
                }
            }
        }
        r
    }
    fn bone(&self, name: &str) -> Option<&RagdollJoint> {
        self.bones.iter().find(|(n, _)| n == name).map(|(_, j)| j)
    }
    /// Whether its joints take stops or tone (their zero then the model's rest pose: `alignedOf`).
    fn aligned(&self) -> bool {
        let on = |x: Option<f64>| x.unwrap_or(0.0) > 0.0;
        self.all.stops.is_some()
            || on(self.all.stiffness)
            || on(self.all.damping)
            || self.bones.iter().any(|(_, j)| j.stops.is_some() || j.hinge.is_some() || on(j.stiffness) || on(j.damping))
    }
}

/// A spec's stops as numbers (degrees), or none (`stopsOf`).
fn stops_of(s: Option<&Value>, hinge: bool) -> Option<Vec<f64>> {
    match s? {
        Value::Number(n) => {
            let s = n.as_f64()?;
            Some(if hinge { vec![-s, s] } else { vec![-s, s, -s, s, -s, s] })
        }
        Value::Array(a) => Some(a.iter().filter_map(Value::as_f64).collect()),
        _ => None,
    }
}

/// The most a ball joint's stop may be (degrees; `kinematics.ts:STOP_MOST`).
const STOP_MOST: f64 = 179.0;

/// Valid actor id (`^[A-Za-z0-9][A-Za-z0-9_-]*$`).
fn valid_actor_id(id: &str) -> bool {
    let mut bytes = id.bytes();
    let Some(first) = bytes.next() else { return false };
    first.is_ascii_alphanumeric() && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Validate a ball/hinge joint spec (`kinematics.ts:ballProblem`).
fn ball_problem(stops: Option<&Value>, stiffness: Option<&Value>, damping: Option<&Value>, hinge: Option<&Value>) -> Option<String> {
    if stops.is_none() && stiffness.is_none() && damping.is_none() && hinge.is_none() {
        return None;
    }
    let check_stops_array = |v: &Value, expected: usize| -> bool {
        let Some(a) = v.as_array() else { return false };
        if a.len() != expected {
            return false;
        }
        let mut nums = [0.0f64; 6];
        for (i, x) in a.iter().enumerate() {
            let Some(n) = x.as_f64().filter(|n| n.is_finite() && n.abs() <= STOP_MOST) else { return false };
            nums[i] = n;
        }
        (0..expected / 2).all(|p| nums[2 * p] <= nums[2 * p + 1])
    };
    if let Some(h) = hinge {
        let ok = vec_of::<3>(Some(h)).is_some_and(|v| js_hypot(&v) > 1e-9);
        if !ok {
            return Some("hinge [x, y, z]: non-zero axis expected".to_string());
        }
        if let Some(s) = stops {
            let ok = match s {
                Value::Number(n) => n.as_f64().is_some_and(|x| x.is_finite() && x >= 0.0 && x <= STOP_MOST),
                _ => check_stops_array(s, 2),
            };
            if !ok {
                return Some(format!("hinge stops [min, max] in degrees expected, within ±{STOP_MOST}"));
            }
        }
    } else if let Some(s) = stops {
        let ok = match s {
            Value::Number(n) => n.as_f64().is_some_and(|x| x.is_finite() && x >= 0.0 && x <= STOP_MOST),
            _ => check_stops_array(s, 6),
        };
        if !ok {
            return Some(format!("stops [min x, max x, min y, max y, min z, max z] in degrees expected, within ±{STOP_MOST}, min <= max"));
        }
    }
    for (name, v) in [("stiffness", stiffness), ("damping", damping)] {
        if let Some(x) = v {
            if !x.as_f64().is_some_and(|n| n.is_finite() && n >= 0.0) {
                return Some(format!("tone.{name} non-negative number expected"));
            }
        }
    }
    None
}

/// Validate a ragdoll spec (`actors.ts:ragdollProblem`): problem description, or `None`.
pub fn ragdoll_problem(r: Option<&Value>) -> Option<String> {
    let r = r?;
    let Some(obj) = r.as_object() else {
        return Some("ragdoll { stops, stiffness, damping, bones, selfCollide } expected".to_string());
    };
    if let Some(sc) = obj.get("selfCollide") {
        if !sc.is_boolean() {
            return Some("ragdoll.selfCollide true or false expected".to_string());
        }
    }
    for f in ["linearDamping", "angularDamping"] {
        if let Some(v) = obj.get(f) {
            if !v.as_f64().is_some_and(|n| n.is_finite() && n >= 0.0) {
                return Some(format!("ragdoll.{f} non-negative number expected"));
            }
        }
    }
    if let Some(bones) = obj.get("bones") {
        if !bones.is_object() {
            return Some("ragdoll.bones { bone: { stops, stiffness, damping } } expected".to_string());
        }
    }
    let check_joint = |name: &str, j: &Value| -> Option<String> {
        let where_str = if name.is_empty() { "ragdoll".to_string() } else { format!("ragdoll.bones.{name}") };
        let Some(jo) = j.as_object() else {
            return Some(format!("{where_str}: object expected"));
        };
        if let Some(Value::Number(n)) = jo.get("stops") {
            if !n.as_f64().is_some_and(|x| x.is_finite() && x >= 0.0) {
                return Some(format!("{where_str}.stops: non-negative angle expected"));
            }
        }
        if jo.contains_key("hinge") && name.is_empty() {
            return Some("ragdoll.hinge: only for a part (bones)".to_string());
        }
        if let Some(p) = ball_problem(jo.get("stops"), jo.get("stiffness"), jo.get("damping"), jo.get("hinge")) {
            return Some(format!("{where_str}: {p}"));
        }
        None
    };
    if let Some(p) = check_joint("", r) {
        return Some(p);
    }
    if let Some(bones) = obj.get("bones").and_then(Value::as_object) {
        for (name, j) in bones {
            if let Some(p) = check_joint(name, j) {
                return Some(p);
            }
        }
    }
    None
}

/// Validate a walker capsule `{ height, radius? }` against the radius it will have (`actors.ts:capsuleOf`).
pub fn capsule_of(id: &str, k: &Value, prev_radius: f64) -> Result<[f64; 2], String> {
    let bad = || format!("Actor {id}: capsule {{ height, radius }} in metres expected (height > 2 * radius + 0.05, at most 4 m)");
    let obj = k.as_object().ok_or_else(bad)?;
    let h = obj.get("height").and_then(Value::as_f64).filter(|x| x.is_finite()).ok_or_else(bad)?;
    let r = match obj.get("radius") {
        None | Some(Value::Null) => prev_radius,
        Some(v) => v.as_f64().filter(|x| x.is_finite()).ok_or_else(bad)?,
    };
    if !(r > 0.02 && h > 2.0 * r + 0.05 && h <= 4.0) {
        return Err(bad());
    }
    Ok([h, r])
}

/// Validate the steepest ground a character walks up (degrees).
pub fn max_slope_of(id: &str, k: &Value) -> Result<f64, String> {
    k.as_f64().filter(|d| (10.0..=89.0).contains(d)).ok_or_else(|| format!("Actor {id}: maxSlope: 10 to 89 degrees expected"))
}

/// What a character may do off the ground it walks on (`actor-spawn/v1`, `actor/v1`: `hoist`, `climb`, `swim`; `null`: no more), none of it by default:
/// see `tp_physics::walker_moves`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MoveLimits {
    pub hoist: Option<f64>,
    pub climb: Option<Climb>,
    pub swim: Option<Swim>,
    /// What it goes over without stopping (`traverse`), the first that fits.
    pub traverse: [Option<Traverse>; TRAVERSES],
}

/// The limits a command may carry, by their names.
const MOVE_LIMITS: [&str; 4] = ["hoist", "climb", "swim", "traverse"];

impl MoveLimits {
    /// Those a command names changed.
    pub fn take(&mut self, id: &str, c: &Value) -> Result<(), String> {
        let number = |v: &Value, what: &str, lo: f64, hi: f64| v.as_f64().filter(|n| (lo..=hi).contains(n)).ok_or_else(|| format!("Actor {id}: {what}: {lo} to {hi} expected"));
        let given = |k: &str| c.get(k);
        let mut to = *self;
        if let Some(v) = given("hoist") {
            to.hoist = if v.is_null() { None } else { Some(number(v, "hoist", 0.2, 6.0)?) };
        }
        if let Some(v) = given("climb") {
            to.climb = if v.is_null() {
                None
            } else {
                let most = v.get("most").filter(|m| !m.is_null()).map_or(Ok(f64::INFINITY), |m| number(m, "climb.most", 0.0, 10_000.0))?;
                Some(Climb { pace: number(&v["pace"], "climb.pace", 0.05, 10.0)?, most })
            };
        }
        if let Some(v) = given("swim") {
            to.swim = if v.is_null() {
                None
            } else {
                let surface = number(&v["surface"], "swim.surface", 0.05, 20.0)?;
                let or = |k: &str, what: &str| v.get(k).filter(|m| !m.is_null()).map_or(Ok(surface), |m| number(m, what, 0.05, 20.0));
                Some(Swim { depth: number(&v["depth"], "swim.depth", 0.3, 4.0)?, surface, under: or("under", "swim.under")?, sprint: or("sprint", "swim.sprint")? })
            };
        }
        if let Some(v) = given("traverse") {
            to.traverse = [None; TRAVERSES];
            let lines = match v {
                Value::Null => &[][..],
                Value::Array(a) if a.len() <= TRAVERSES => a,
                _ => return Err(format!("Actor {id}: traverse: a list of {TRAVERSES} gestures at most expected")),
            };
            for (line, v) in to.traverse.iter_mut().zip(lines) {
                let gesture = match v["gesture"].as_str() {
                    Some("stride") => Gesture::Stride,
                    Some("step-over") => Gesture::StepOver,
                    _ => return Err(format!("Actor {id}: traverse.gesture: \"stride\" or \"step-over\" expected")),
                };
                // (from and to, each end with its own default: what is not told is not bounded)
                let range = |k: &str, hi: f64, or: [f64; 2]| -> Result<[f64; 2], String> {
                    let Some(r) = v.get(k).filter(|r| !r.is_null()) else { return Ok(or) };
                    let end = |i: usize, or: f64| r.get(i).filter(|n| !n.is_null()).map_or(Ok(or), |n| number(n, &format!("traverse.{k}"), 0.0, hi));
                    Ok([end(0, 0.0)?, end(1, f64::INFINITY)?])
                };
                let thick = if gesture == Gesture::Stride { [0.4, f64::INFINITY] } else { [0.0, 0.4] };
                *line = Some(Traverse {
                    gesture,
                    height: range("height", CROSSED_HEIGHT, [0.35, 0.6])?,
                    thick: range("thick", 100.0, thick)?,
                    pace: range("pace", 100.0, [0.0, f64::INFINITY])?,
                });
            }
        }
        *self = to;
        Ok(())
    }
}

/// The feet of a character that stands on the ground as it is under each of them (`footing`), not on the level of its root: how far each goes from where its
/// clip has it, how far its hips come down for the lower one to reach, all of it little by little.
#[derive(Debug, Clone)]
pub struct Footing {
    legs: Vec<Leg>,
    places: Vec<FootPlace>,
    eased: Eased,
    /// Last animated ankles before planting. A foot lifted by the ground must not count as taking off.
    clip_ankles: Vec<DVec3>,
    /// The ground under each foot, from the eased height it is drawn at (m).
    under: Vec<f64>,
    down: f64,
    /// Its root at the last step, and how fast it goes (m/s).
    root: Option<DVec3>,
    pace: f64,
    /// Where they go over something (`Cross`), until they are its clip's again.
    over: Option<Over>,
}

/// The feet of a character that goes over something: one stands before it while the other goes onto it or behind it, then follows. Each is where it is by how
/// far the body has come: put down, it stays there. Along its way, over where it began and aside (m), its ankles.
#[derive(Debug, Clone)]
struct Over {
    cross: Cross,
    /// The leg that goes first, and where each was as it began.
    first: usize,
    were: [DVec3; 2],
    /// How much of their places is taken (0 to 1).
    share: f64,
}

/// How long its feet take to their first places, and to its clip's after (s).
const OVER_COMES: f64 = 0.08;
const OVER_GOES: f64 = 0.16;
/// Its toes and its heel from its ankle (m), how near the face it stands, how far its foot is put down on what it goes onto, and behind what it goes over.
const TOES: f64 = 0.17;
const HEEL: f64 = 0.08;
const BEFORE: f64 = 0.25;
const PUT_ON: f64 = 0.16;
const PUT_PAST: f64 = 0.18;
/// How far over an edge its soles go, the corners of its way not counted, and how far about each these are rounded (m).
const CLEAR: f64 = 0.09;
const ROUND: f64 = 0.14;

impl Over {
    /// Where leg `i`'s ankle is (along, over, aside) when the body has come `x` m; `rest`: where it is under a body that stands.
    fn foot(&self, i: usize, x: f64, rest: DVec3) -> DVec3 {
        let c = &self.cross;
        let stride = c.gesture == Gesture::Stride;
        let far = c.face + if stride { f64::INFINITY } else { c.thick };
        // (the first one down when the body is nearly over it)
        let (put, down) = if stride { (c.face + PUT_ON, c.face - 0.14) } else { (far + PUT_PAST, far - 0.06) };
        let down = down.max(0.35 * c.long);
        let (from, to, u) = if i == self.first {
            (self.were[i], put, x / down)
        } else {
            let stands = self.were[i].x.min(c.face - BEFORE);
            // (at a walk once the first is down; at a run before, both off the ground for a moment)
            let leaves = (stands + 0.3).max(0.9 * down - 0.2 * (c.pace - 1.5).clamp(0.0, 2.5)).min(c.long - 0.3);
            (DVec3::new(stands, rest.y, self.were[i].z), c.long + 0.2, (x - leaves) / (c.long - leaves))
        };
        if u <= 0.0 {
            return from;
        }
        // Its way: up before the face, over the top, down behind it or onto it; its corners rounded.
        let top = c.high + CLEAR + rest.y;
        let mut way = [[from.x, from.y], [(c.face - TOES).max(from.x - 0.1), top], [far + HEEL, top], [to, c.lands + rest.y]];
        if stride {
            way[2] = way[3];
        }
        let long = way.windows(2).map(|p| (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]));
        let long: [f64; 3] = std::array::from_fn(|k| long.clone().nth(k).unwrap());
        let total: f64 = long.iter().sum();
        let at = |mut s: f64| {
            for (k, l) in long.iter().enumerate() {
                if s <= *l || k == 2 {
                    let share = if *l > 0.0 { (s / l).min(1.0) } else { 1.0 };
                    return [0, 1].map(|i| way[k][i] + (way[k + 1][i] - way[k][i]) * share);
                }
                s -= l;
            }
            way[3]
        };
        let u = u.min(1.0);
        let s = 0.5 * (u + u * u * (3.0 - 2.0 * u)) * total;
        let round = ROUND.min(s).min(total - s);
        let [along, high] = (-3..=3).map(|k| at(s + round * k as f64 / 3.0)).fold([0.0; 2], |m, p| [m[0] + p[0] / 7.0, m[1] + p[1] / 7.0]);
        DVec3::new(along, high, from.z + (rest.x - from.z) * s / total)
    }
}

/// The height a character is drawn at, which follows its walker's in a tenth of a second: on broken rock the walker goes up and down by 4 to 11 cm from a step to
/// the next. It follows how fast it rises too, so that a slope leaves it no lag; a jump or a fall is followed as it is.
#[derive(Debug, Clone, Copy, Default)]
struct Eased {
    /// How far over its walker it is drawn (m), and how fast what is drawn rises (m a step).
    over: f64,
    rises: f64,
    /// Its walker's height at the last step, and how far its speed told it would go.
    was: Option<f64>,
    told: f64,
}

/// The shares of what is missing given back each step, to the height and to how fast it rises: as fast as it can be without going past it.
const EASES: f64 = 0.15;
const EASES_RISE: f64 = 0.012;
/// The most it is drawn under its walker, which went up a step of rock in one of its own, and over it (m).
const EASED_UNDER: f64 = 0.35;
const EASED_OVER: f64 = 0.2;

impl Eased {
    /// `falls`: how far it went up or down by itself in this step, where it is in the air (none: on the ground).
    fn step(&mut self, y: f64, falls: Option<f64>) {
        let by = self.was.map_or(0.0, |was| y - was);
        self.was = Some(y);
        let told = std::mem::replace(&mut self.told, falls.unwrap_or(0.0));
        // (put elsewhere: with its walker)
        if by.abs() > 1.0 {
            (self.over, self.rises) = (0.0, 0.0);
            return;
        }
        // (in the air, its jump and its fall as they are, what was left given back; but a step of rock gone up or down is eased too, though its walker is told in the
        // air at that very step: what its own speed does not tell, this step's nor the last's, which its height may still be at)
        if let Some(own) = falls {
            let own = if (by - own).abs() < (by - told).abs() { own } else { told };
            let stepped = if (by - own).abs() > 0.02 { by - own } else { 0.0 };
            (self.over, self.rises) = (((self.over - stepped) * (1.0 - EASES)).clamp(-EASED_UNDER, EASED_OVER), 0.0);
            return;
        }
        let missing = by - self.over - self.rises;
        self.over = (-missing * (1.0 - EASES)).clamp(-EASED_UNDER, EASED_OVER);
        self.rises += missing * EASES_RISE;
        // (there: with its walker to the bit)
        if by == 0.0 && self.over.abs() < 1e-4 && self.rises.abs() < 1e-4 {
            (self.over, self.rises) = (0.0, 0.0);
        }
    }
}

/// How far over and under its root a foot looks for the ground (m), how far apart its sole's slope is read, the steepest it turns to (m a metre).
const FOOT_OVER: f64 = 0.4;
const FOOT_UNDER: f64 = 0.45;
const SOLE: f64 = 0.09;
const SOLE_SLOPE: f64 = 0.75;
/// How fast hips, feet and soles follow a change of support (a share a second). Slow steps track the ground directly up to this speed (m/s).
const FOOT_COMES: f64 = 12.0;
const FOOT_RISES: f64 = 3.0;
/// Running, a foot is on the ground while its clip has its ankle no higher than this over where it is standing, and wholly up past this (m): a run's
/// clip keeps it 2 to 7 cm over it all the while it stands on it.
const RUN_FOOT_DOWN: f64 = 0.06;
const RUN_FOOT_UP: f64 = 0.12;
/// The transition from both feet following the ground to only the supporting foot (m/s).
const FOOT_PACES: [f64; 2] = [1.6, 4.0];

impl Footing {
    fn of(s: &tp_scene::models::skeleton::SkeletonData) -> Option<Self> {
        let legs = tp_scene::models::feet::legs_of(s);
        (!legs.is_empty()).then(|| Self { places: vec![FootPlace::default(); legs.len()], eased: Eased::default(), clip_ankles: Vec::with_capacity(legs.len()), under: vec![0.0; legs.len()], legs, down: 0.0, root: None, pace: 0.0, over: None })
    }
}

/// Where a character is and what holds it, as its walker's step left it, or as its server tells it (a mirror's characters of others).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Stance {
    pub medium: Medium,
    /// The way out of the wall it climbs or goes over (a unit vector).
    pub wall: Option<[f64; 2]>,
    /// How far it is over the ledge it goes over, 0 to 1.
    pub hoist: Option<f64>,
    /// How fast it goes up (m/s).
    pub vy: f64,
    /// What it is going over without stopping.
    pub cross: Option<Cross>,
}

impl Stance {
    fn of(w: &WalkerState) -> Self {
        Self { cross: w.moves.cross, medium: w.moves.medium, wall: w.moves.wall, hoist: w.moves.hoisting(), vy: w.vy }
    }
}

/// Normalize an `actor-spawn/v1` command into the published `SceneActor` spec (`actors.ts:469`).
fn normalize_spawn_spec(c: &Value) -> Value {
    let mut m = serde_json::Map::new();
    if let Some(v) = c.get("id") {
        m.insert("id".into(), v.clone());
    }
    if let Some(v) = c.get("model") {
        m.insert("model".into(), v.clone());
    }
    if let Some(v) = c.get("position") {
        m.insert("position".into(), v.clone());
    }
    for key in ["yaw", "clip", "speed", "pace", "boxBudget", "maxSlope", "footing"].into_iter().chain(MOVE_LIMITS) {
        if let Some(v) = c.get(key) {
            if !v.is_null() {
                m.insert(key.into(), v.clone());
            }
        }
    }
    if let Some(p) = c.get("path").filter(|v| truthy(Some(v))) {
        m.insert("path".into(), p.clone());
    }
    if let Some(r) = c.get("ragdoll").filter(|v| truthy(Some(v))) {
        m.insert("ragdoll".into(), r.clone());
    }
    if c.get("exact") == Some(&Value::Bool(true)) {
        m.insert("exact".into(), Value::Bool(true));
    }
    if let Some(k) = c.get("capsule").filter(|v| truthy(Some(v))) {
        let mut cm = serde_json::Map::new();
        if let Some(h) = k.get("height") {
            cm.insert("height".into(), h.clone());
        }
        if let Some(r) = k.get("radius") {
            if !r.is_null() {
                cm.insert("radius".into(), r.clone());
            }
        }
        m.insert("capsule".into(), Value::Object(cm));
    }
    if let Some(f) = c.get("from").filter(|v| truthy(Some(v))) {
        let mut fm = serde_json::Map::new();
        for key in ["poses", "tick", "blend"] {
            if let Some(v) = f.get(key) {
                fm.insert(key.into(), v.clone());
            }
        }
        m.insert("from".into(), Value::Object(fm));
    }
    Value::Object(m)
}

/// Maximum actor hits kept per state or per rule step (`voxel-world.ts:4704-4706`).
pub const MAX_ACTOR_HITS: usize = 256;

/// Kind of command that hit an actor's part (`ActorHit['kind']`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HitKind {
    Dig,
    Shoot,
    Explode,
    Push,
}

/// A hit on an actor's part (`ActorHit`, phase 38): step, actor id, part name, kind, world point,
/// local point (metres from the part's corner at the step aimed at), cells taken, optional player id.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActorHit {
    pub tick: u64,
    pub actor: String,
    pub part: String,
    pub kind: HitKind,
    pub point: [f64; 3],
    pub local: [f64; 3],
    pub cells: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
}

/// Actors added and removed since the last state (`Actors.takeChanges`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ActorChanges {
    pub spawned: Vec<Value>,
    pub despawned: Vec<String>,
}

// ---- joints (the machines' joints an actor makes: `Machines.addJoint`)

/// A ball joint between two rigid objects made while the world runs (a limp actor's): `pivot` in a's frame (m), its stops, tone, zero
/// and hinge as the spec says (`ballOf`), its objects' poses when made (`restA`, `restB`); its tone and target as told since
/// (`set-motor/v1`), the revision of what was told; once built in Rapier, its handle.
#[derive(Debug, Clone)]
pub struct ActorJoint {
    pub id: String,
    pub a: ObjectId,
    pub b: ObjectId,
    pub pivot: [f64; 3],
    pub stops: Option<Vec<f64>>,
    pub tone_spec: Option<[f64; 2]>,
    pub aligned: bool,
    pub hinge: Option<[f64; 3]>,
    pub rest_a: Pose,
    pub rest_b: Pose,
    /// Its tone now (stiffness, damping: each told or not).
    pub tone: Option<[Option<f64>; 2]>,
    pub aim: Option<[f64; 4]>,
    pub tone_revision: Option<u64>,
    /// Built in Rapier (`actor_physics.rs`): its handle and bodies, the tone revision configured.
    pub built: Option<crate::actor_physics::BuiltActorJoint>,
}

impl ActorJoint {
    /// `set-motor/v1` on a ball joint of a rigid child: its tone, a target within its stops (`rotation` null drops it).
    fn set_motor(&mut self, stiffness: Option<f64>, damping: Option<f64>, aim: Option<Option<[f64; 4]>>) {
        let t = self.tone.get_or_insert([None, None]);
        if let Some(k) = stiffness.filter(|x| x.is_finite() && *x >= 0.0) {
            t[0] = Some(k);
        }
        if let Some(c) = damping.filter(|x| x.is_finite() && *x >= 0.0) {
            t[1] = Some(c);
        }
        if let Some(aim) = aim {
            self.aim = aim.map(|q| clamp_aim(self.stops.as_deref(), self.hinge, q));
        }
        self.tone_revision = Some(self.tone_revision.unwrap_or(0) + 1);
    }
    /// A part's turn from its model's rest pose as this joint's target (`fromRest`).
    fn from_rest(&self, rest: [f64; 4]) -> [f64; 4] {
        if self.aligned {
            return rest;
        }
        let z = mul_q(inv_q(self.rest_a.1), self.rest_b.1);
        mul_q(inv_q(z), rest)
    }
}

/// A limb severed: the step, the part whose joint was cut, the parts gone limp with it, whether the whole actor went limp.
#[derive(Debug, Clone, PartialEq)]
pub struct Severed {
    pub tick: u64,
    pub part: String,
    pub parts: Vec<String>,
    pub whole: bool,
}

/// An actor's upright pull (`tone.upright`): an external couple turning a part's up to the world's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Upright {
    pub part: usize,
    pub stiffness: f64,
    pub damping: f64,
}

/// A part's drive (`Machines.addSourced`): its pose as last placed, its velocity and spin over the steps since it last moved.
#[derive(Debug, Clone)]
pub struct PartDrive {
    pub pose: Pose,
    pub velocity: [f64; 3],
    pub spin: [f64; 3],
    moved_at: Option<u64>,
}

/// A model's joints in its parts' cells (`Actors.joints`), the same for every actor of a model: each bone's head in its part's cells and
/// in its parent part's, the radius around the pivot where both parts have matter in the model as drawn (-1: none within 6 cells).
#[derive(Debug, Clone)]
pub struct ModelJoints {
    pub heads: Vec<f64>,
    pub pivots: Vec<f64>,
    pub reach: Vec<i8>,
}

/// A piece cut off an actor's part (`makeFragment`): its object, the part it came from, its corner in the part's cells, its step.
#[derive(Debug, Clone, Copy)]
pub struct PartPiece {
    pub object: ObjectId,
    pub parent: ObjectId,
    pub cut_at: [i32; 3],
    pub born: u64,
}

/// An actor of the scene, made of a model.
pub struct ModelActor {
    pub id: String,
    /// Its number in the physics' contact filter (its parts never touch each other where the model says so).
    pub key: u32,
    pub data: Arc<ModelData>,
    pub skeleton: Option<Arc<SkeletonData>>,
    poser: Option<Poser>,
    frames: PartFrames,
    pub parents: Vec<i32>,
    /// Its parts' objects, in its model's parts' order.
    pub parts: Vec<ObjectId>,
    pub clip: usize,
    pub time: f64,
    pub speed: f64,
    pub from: i32,
    pub from_time: f64,
    pub fade: f64,
    pub fade_left: f64,
    /// Its root (its feet) and its heading (degrees about +y).
    pub p: [f64; 3],
    pub yaw: f64,
    pub ragdoll: bool,
    /// Its parts' poses as last computed (one step in `FAR_EVERY` when far).
    pub poses: Vec<Pose>,
    pub body: Option<Character>,
    pub leg: usize,
    pub path: Option<Vec<[f64; 2]>>,
    pub pace: Option<f64>,
    revisions: Vec<u64>,
    skin_p: Vec<f64>,
    skin_q: Vec<f64>,
    pub joints: Arc<ModelJoints>,
    /// Its parts gone limp alone, the parts whose joint with their parent was cut, its limbs severed.
    pub limp: Vec<bool>,
    pub cut: Vec<bool>,
    pub severed: Vec<Severed>,
    past: Vec<f64>,
    past_head: usize,
    past_count: usize,
    /// The clip after the one played once (-1: none) and its fade; the heading it turns to (NaN: none).
    pub then: i32,
    pub then_fade: f64,
    pub face: f64,
    pub limp_spec: RagdollSpec,
    pub aligned: bool,
    /// The direction it walks (`move`) and its pace.
    pub mv: Option<[f64; 2]>,
    pub move_pace: f64,
    pub jump: bool,
    jump_wait: u32,
    airborne: i32,
    /// The heading it keeps whatever it walks (NaN: none).
    pub heading: f64,
    /// The clip its joints follow while limp (-1: none), its upright pull, its tone's hold on the ground.
    pub follow: i32,
    pub upright: Option<Upright>,
    pub ground: Option<bool>,
    /// Its aim (yaw, pitch, degrees) and the bones it turns.
    pub aim: Option<[f64; 2]>,
    pub(crate) aim_bones: Option<Vec<bool>>,
    pub aim_names: Option<Vec<String>>,
    /// The poses its parts fade from (stood up): 7 numbers a part, from step `tick`, over `blend` s.
    stand_from: Option<(Vec<f64>, u64, f64)>,
    pub capsule: Option<[f64; 2]>,
    /// The steepest ground it walks up (`maxSlope`, degrees): it slides down what is steeper; without one, it climbs all that rises less
    /// than its step.
    pub max_slope: Option<f64>,
    /// What it may do off the ground, and which way it is asked to go up or down there (`rise`, -1 to 1: in water, on a wall).
    pub moves: MoveLimits,
    pub rise: f64,
    pub stance: Stance,
    /// Its feet put on the ground under each (`footing`); none: where its clips have them.
    pub footing: Option<Box<Footing>>,
    /// The player whose walking character carries it (`carrier`: its id, `""` the local player's; `None`: carried by none).
    pub carrier: Option<String>,
    /// The seat it rides (`riding`): its vehicle's object name and the seat's id.
    pub riding: Option<(String, String)>,
    /// The spec it was made from (revive, stand).
    pub made: Value,
    /// Its parts' drives while they are animated (none once limp).
    pub drives: Vec<Option<PartDrive>>,
    /// Its model's ragdoll spec, and its parts' volumes as made (an actor made again: `revive`, `stand`).
    model_ragdoll: Option<Value>,
    originals: Vec<Arc<SparseVolume>>,
}

impl ModelActor {
    /// The skin poses for its clips' times and its aim, then each part's pose for root `p` turned by `yaw` (`posesOf`).
    #[allow(clippy::too_many_arguments)]
    fn poses_with(&mut self, clip: usize, time: f64, from: i32, from_time: f64, w: f64, p: [f64; 3], yaw: f64, aim: Option<[f64; 2]>, tick: f64, current: bool) -> Vec<Pose> {
        self.aim_of(aim);
        let posed = match self.poser.as_mut() {
            Some(ps) => {
                ps.pose(clip, time, from, from_time, w, self.data.scale, &mut self.skin_p, &mut self.skin_q);
                if let Some(f) = &mut self.footing {
                    // A historical pose for a hit test must not change the next step's support.
                    if current {
                        f.clip_ankles.clear();
                        f.clip_ankles.extend(f.legs.iter().map(|l| ps.head(l.foot, self.data.scale)));
                    }
                    ps.plant(&f.legs, &f.places, self.data.scale, &mut self.skin_p, &mut self.skin_q);
                }
                true
            }
            None => false,
        };
        let rq = yaw_q(yaw);
        let p = [p[0], p[1] - self.footing.as_ref().map_or(0.0, |f| f.down - f.eased.over), p[2]];
        let mut out = Vec::with_capacity(self.parts.len());
        for k in 0..self.parts.len() {
            let mut pose = part_pose(&self.frames, k, &rq, &p, &self.skin_p, &self.skin_q, posed);
            self.faded(k, tick, &mut pose);
            out.push(pose);
        }
        out
    }
    /// Its parts' poses as its clips and root say now (`poses_now`): a mirror poses an animated actor's parts itself (`tp-net`).
    pub fn animated_poses(&mut self, tick: u64) -> Vec<Pose> {
        self.poses_now(tick)
    }

    /// Whether part `k`'s cells are no longer those it was made with.
    pub fn part_changed(&self, k: usize, volume: &Arc<SparseVolume>) -> bool {
        self.originals.get(k).is_none_or(|o| !Arc::ptr_eq(o, volume))
    }

    /// Its parts' poses faded from `poses` (7 numbers a part: where they lay), from step `tick`, over `blend` s (a mirror's actor up again).
    pub(crate) fn fade_from(&mut self, poses: Vec<f64>, tick: u64, blend: f64) {
        self.stand_from = Some((poses, tick, blend));
    }

    /// Its poses now: its clip, the one it fades from, its root, heading and aim.
    fn poses_now(&mut self, tick: u64) -> Vec<Pose> {
        let from = if self.fade_left > 0.0 { self.from } else { -1 };
        let w = if self.fade_left > 0.0 && self.fade > 0.0 { 1.0 - self.fade_left / self.fade } else { 1.0 };
        self.poses_with(self.clip, self.time, from, self.from_time, w, self.p, self.yaw, self.aim, tick as f64, true)
    }
    /// Whether its feet are being put over something, or coming back from it.
    pub(crate) fn goes_over(&self) -> bool {
        self.stance.cross.is_some() || self.footing.as_ref().is_some_and(|f| f.over.is_some())
    }
    /// The leg it goes over something with first, while its feet do.
    pub fn leads_with(&self) -> Option<u8> {
        self.footing.as_ref()?.over.as_ref().map(|o| o.first as u8)
    }
    /// Its feet put on the ground from now on, or left where its clips have them (a model whose legs are not found: always).
    pub fn set_footing(&mut self, on: bool) {
        if on != self.footing.is_some() {
            self.footing = on.then(|| self.skeleton.as_deref().and_then(Footing::of).map(Box::new)).flatten();
        }
    }

    /// Where its walker's feet are drawn: over or under where they are, its height eased (`footing`). What a camera follows.
    pub fn drawn_at(&self) -> DVec3 {
        DVec3::from_array(self.p) + DVec3::Y * self.footing.as_ref().map_or(0.0, |f| f.eased.over)
    }

    /// Where its ankles are as it is drawn, left and right as its skeleton has them (m); none without legs. For a game's footprints, dust and sounds: its
    /// legs are looked for at each call.
    pub fn ankles(&self) -> Vec<DVec3> {
        let (Some(s), Some(ps)) = (self.skeleton.as_deref(), self.poser.as_ref()) else { return Vec::new() };
        let (q, root) = (DQuat::from_array(yaw_q(self.yaw)), DVec3::from_array(self.p) - DVec3::Y * self.footing.as_ref().map_or(0.0, |f| f.down - f.eased.over));
        tp_scene::models::feet::legs_of(s).iter().map(|l| root + q * ps.head(l.foot, self.data.scale)).collect()
    }

    /// The ground looked for under each foot, where its clip last had them, and its legs brought to it over this step (`Footing`): all the way standing or walking,
    /// less as it runs, not at all off the ground.
    pub fn find_its_feet(&mut self, statics: &StaticMatter, dt: f64) {
        let (Some(f), Some(ps)) = (self.footing.as_deref_mut(), self.poser.as_ref()) else { return };
        let root = DVec3::from_array(self.p);
        let pace = f.root.map_or(0.0, |r| (root - r).with_y(0.0).length() / dt);
        f.pace += (pace - f.pace) * (8.0 * dt).min(1.0);
        f.root = Some(root);
        let holds = !self.ragdoll && self.riding.is_none() && self.carrier.is_none() && self.stance.medium == Medium::Ground;
        let share = if holds { ((FOOT_PACES[1] - f.pace) / (FOOT_PACES[1] - FOOT_PACES[0])).clamp(0.0, 1.0) } else { 0.0 };
        // (running, the foot it stands on: as low as its clip puts it standing, or nearly; the one in the air as its clip has it. Left to the clip at a
        // run, the foot it stood on floated over a slope or went into it)
        let ankle = |i, leg: &Leg| f.clip_ankles.get(i).copied().unwrap_or_else(|| ps.head(leg.foot, self.data.scale));
        let shares: Vec<f64> = f
            .legs
            .iter()
            .enumerate()
            .map(|(i, leg)| {
                let up = ankle(i, leg).y - ps.rest(leg.foot, self.data.scale).y;
                let on = 1.0 - ((up - RUN_FOOT_DOWN) / (RUN_FOOT_UP - RUN_FOOT_DOWN)).clamp(0.0, 1.0);
                if holds { share.max(on * on * (3.0 - 2.0 * on)) } else { 0.0 }
            })
            .collect();
        f.eased.step(root.y, (!holds).then_some(self.stance.vy * dt));
        let mut to = vec![FootPlace::default(); f.legs.len()];
        if shares.iter().any(|&s| s > 0.0) {
            let q = DQuat::from_array(yaw_q(self.yaw));
            let mut cur = statics.cursor();
            let m = DVec3::new(1.2, 0.0, 1.2);
            cur.prepare(root - m - DVec3::Y * (FOOT_UNDER + 0.1), root + m + DVec3::Y * (FOOT_OVER + 0.1), true, |_| false, true);
            let mut ground = |at: DVec3| {
                let t = cur.ray(DVec3::new(at.x, root.y + FOOT_OVER, at.z), DVec3::NEG_Y, FOOT_OVER + FOOT_UNDER, false)?.t;
                (t > 1e-6).then_some(FOOT_OVER - t)
            };
            for (i, ((leg, to), &share)) in f.legs.iter().zip(&mut to).zip(&shares).enumerate() {
                if share <= 0.0 {
                    continue;
                }
                let at = root + q * ankle(i, leg).with_y(0.0);
                // (over the edge of what it stands on, its foot stays where its clip has it)
                let Some(under) = ground(at) else { continue };
                // (its height the mean of the sole's, a cell's steps smoothed; a step's edge is no slope)
                let (mut sum, mut n) = (under, 1.0);
                let slopes = [DVec3::X, DVec3::Z].map(|axis| {
                    let Some((a, b)) = ground(at + q * axis * SOLE).zip(ground(at - q * axis * SOLE)) else { return 0.0 };
                    let s = (a - b) / (2.0 * SOLE);
                    if s.abs() > 1.5 {
                        return 0.0;
                    }
                    (sum, n) = (sum + a + b, n + 2.0);
                    s.clamp(-SOLE_SLOPE, SOLE_SLOPE)
                });
                *to = FootPlace { lift: (sum / n - f.eased.over) * share, slope: slopes.map(|s| s * share), ..Default::default() };
            }
        }
        // Filter contact changes in the drawn frame. Applying the walker's raw steps after filtering would put the jolts back in.
        let come = (FOOT_COMES * dt).min(1.0);
        let plant = share + (1.0 - share) * come;
        for (is, to) in f.under.iter_mut().zip(&to) {
            *is += ((to.lift - *is) * plant).clamp(-FOOT_RISES * dt, FOOT_RISES * dt);
        }
        // A foot taking off has its target back at zero. Let the hips follow that release at the same rate.
        let down = f.under.iter().fold(0.0f64, |d, u| d.max(-u));
        f.down += (down - f.down) * come;
        for ((is, to), under) in f.places.iter_mut().zip(&to).zip(&f.under) {
            // (from its hips as they are now)
            is.lift = under + f.down;
            (0..2).for_each(|k| is.slope[k] += (to.slope[k] - is.slope[k]) * come);
        }
        // Over something: where it goes over it, then little by little its clip's.
        let (q, drawn) = (DQuat::from_array(yaw_q(self.yaw)), root + DVec3::Y * (f.eased.over - f.down));
        let held = self.stance.cross.filter(|_| f.legs.len() == 2 && !self.ragdoll);
        if let Some(c) = held.filter(|c| f.over.as_ref().is_none_or(|o| o.cross.from != c.from)) {
            let were = [0, 1].map(|i| {
                let p = drawn + q * ps.head(f.legs[i].foot, self.data.scale) - c.from;
                DVec3::new(p.x * c.dir[0] + p.z * c.dir[1], p.y, p.x * c.dir[1] - p.z * c.dir[0])
            });
            // (as its server has it: seen to begin a step or two later, in the middle of its stride, the other leg was behind, and its feet were put down the other way round)
            let first = c.first.map_or_else(|| usize::from(were[1].x < were[0].x), usize::from);
            f.over = Some(Over { cross: c, first, were, share: 0.0 });
        }
        if let Some(o) = f.over.as_mut() {
            o.share = (o.share + if held.is_some() { dt / OVER_COMES } else { -dt / OVER_GOES }).clamp(0.0, 1.0);
            let c = o.cross;
            let x = (root.x - c.from.x) * c.dir[0] + (root.z - c.from.z) * c.dir[1];
            for (i, (leg, is)) in f.legs.iter().zip(&mut f.places).enumerate() {
                let at = o.foot(i, x, ps.rest(leg.foot, self.data.scale));
                (is.at, is.share) = (q.inverse() * (c.at(at.x, at.y, at.z) - drawn), o.share);
            }
            if o.share == 0.0 {
                f.over = None;
            }
        }
        // (there, or nearly: where its clips have them, to the bit)
        if shares.iter().all(|&s| s == 0.0) && f.over.is_none() && f.down < 1e-4 && f.places.iter().all(FootPlace::none) {
            f.down = 0.0;
            f.under.fill(0.0);
            f.places.iter_mut().for_each(|p| *p = FootPlace::default());
        }
    }

    /// Its aim given to its poser (`aimOf`): its whole turn (yaw about its up, then pitch about its right), a share on each bone.
    fn aim_of(&mut self, aim: Option<[f64; 2]>) {
        let Some(ps) = self.poser.as_mut() else { return };
        let (Some(aim), Some(bones)) = (aim, self.aim_bones.as_ref()) else {
            ps.aim_mask = None;
            return;
        };
        let n = bones.iter().filter(|&&b| b).count();
        if n == 0 {
            ps.aim_mask = None;
            return;
        }
        let q = mul_q(yaw_q(aim[0]), axis_angle([1.0, 0.0, 0.0], -aim[1] * DEG));
        let l = js_hypot(&[q[0], q[1], q[2]]);
        let angle = 2.0 * l.atan2(q[3]);
        let s = if l > 1e-12 { js_sin(angle / n as f64 / 2.0) / l } else { 0.0 };
        ps.aim_mask = Some(bones.clone());
        ps.aim_q = [q[0] * s, q[1] * s, q[2] * s, js_cos(angle / n as f64 / 2.0)];
    }
    /// Part k's pose faded from the pose it lay in (stood up), over the blend from its step (`faded`).
    fn faded(&mut self, k: usize, tick: f64, part: &mut Pose) {
        let Some((poses, at, blend)) = self.stand_from.as_ref() else { return };
        let t = (tick - *at as f64) / 60.0 / blend.max(1e-3);
        if t >= 1.0 || t.is_nan() {
            self.stand_from = None;
            return;
        }
        let w = if t <= 0.0 { 0.0 } else { t * t * (3.0 - 2.0 * t) };
        let o = 7 * k;
        if o + 6 >= poses.len() {
            return;
        }
        for i in 0..3 {
            part.0[i] = poses[o + i] + (part.0[i] - poses[o + i]) * w;
        }
        let q = &mut part.1;
        let d = poses[o + 3] * q[0] + poses[o + 4] * q[1] + poses[o + 5] * q[2] + poses[o + 6] * q[3];
        let sgn = if d < 0.0 { -1.0 } else { 1.0 };
        let mut l = 0.0;
        for i in 0..4 {
            q[i] = poses[o + 3 + i] + (sgn * q[i] - poses[o + 3 + i]) * w;
            l += q[i] * q[i];
        }
        let l = if l.sqrt() == 0.0 { 1.0 } else { l.sqrt() };
        for x in q.iter_mut() {
            *x /= l;
        }
    }
    /// The bones its aim turns: those named, or its spine, neck and head (`aimMask`).
    pub(crate) fn aim_mask(&mut self, names: Option<Vec<String>>) {
        let (Some(s), Some(ps)) = (self.skeleton.as_ref(), self.poser.as_ref()) else { return };
        let mask = s
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| {
                ps.needed[i]
                    && match names.as_ref() {
                        Some(want) => want.iter().any(|n| n == bare(&b.name)),
                        None => aims_by_default(bare(&b.name)),
                    }
            })
            .collect();
        self.aim_bones = Some(mask);
        self.aim_names = names;
    }
    /// Turned toward `heading` (degrees), `ACTOR_TURN` a second at most.
    fn turn_to(&mut self, heading: f64, dt: f64) {
        let turn = ((heading - self.yaw + 540.0) % 360.0) - 180.0;
        let most = ACTOR_TURN * dt;
        self.yaw = (self.yaw + (-most).max(most.min(turn)) + 360.0) % 360.0;
    }
    /// Turned toward its way, 360° a second at most.
    fn turn_along(&mut self, dir: [f64; 2], dt: f64) {
        let want = (dir[0].atan2(dir[1]) / DEG + 360.0) % 360.0;
        let turn = ((want - self.yaw + 540.0) % 360.0) - 180.0;
        self.yaw = (self.yaw + (-360.0 * dt).max((360.0 * dt).min(turn)) + 360.0) % 360.0;
    }
    /// Whether its body jumps at this step, and how long its root follows its body (`jumped`).
    fn jumped(&mut self) -> bool {
        let grounded = self.body.as_ref().is_some_and(|b| b.state.grounded);
        if self.airborne > 0 {
            self.airborne = if grounded && self.airborne < 170 { 0 } else { self.airborne - 1 };
        }
        if !self.jump {
            return false;
        }
        if !grounded {
            self.jump_wait += 1;
            if self.jump_wait > 60 {
                self.jump = false;
                self.jump_wait = 0;
            }
            return false;
        }
        self.jump = false;
        self.jump_wait = 0;
        self.airborne = 180;
        true
    }
    /// Its root and clips at step `tick`, kept in its ring of the last `PAST` steps (`remember`).
    fn remember(&mut self, tick: u64) {
        let n = if self.past_count < PAST {
            self.past_count += 1;
            self.past_count - 1
        } else {
            self.past_head = (self.past_head + 1) % PAST;
            PAST - 1
        };
        let e = ((self.past_head + n) % PAST) * PAST_WORDS;
        let fading = self.fade_left > 0.0;
        let v = &mut self.past[e..e + PAST_WORDS];
        v[0] = tick as f64;
        v[1] = self.p[0];
        v[2] = self.p[1];
        v[3] = self.p[2];
        v[4] = self.yaw;
        v[5] = self.clip as f64;
        v[6] = self.time;
        v[7] = self.speed;
        v[8] = if fading { self.from as f64 } else { -1.0 };
        v[9] = self.from_time;
        v[10] = if fading && self.fade > 0.0 { 1.0 - self.fade_left / self.fade } else { 1.0 };
        v[11] = self.aim.map_or(f64::NAN, |a| a[0]);
        v[12] = self.aim.map_or(f64::NAN, |a| a[1]);
    }
    /// Its parts' poses at step `tick` (fractional), from its root and clips kept for it (`posesAt`): none for a limp actor or a step
    /// older than those kept.
    pub fn poses_at(&mut self, tick: f64) -> Option<Vec<Pose>> {
        if self.ragdoll || self.past_count == 0 || !tick.is_finite() {
            return None;
        }
        let at = |i: usize, h: usize| ((h + i) % PAST) * PAST_WORDS;
        let h = self.past_head;
        if tick < self.past[at(0, h)] {
            return None;
        }
        let mut i = self.past_count - 1;
        while i > 0 && self.past[at(i, h)] > tick {
            i -= 1;
        }
        let e = at(i, h);
        let v = self.past.clone();
        let next = if i + 1 < self.past_count { Some(at(i + 1, h)) } else { None };
        let f = match next {
            Some(n) if v[n] > v[e] => ((tick - v[e]) / (v[n] - v[e])).min(1.0),
            _ => 0.0,
        };
        let turn = next.map_or(0.0, |n| ((v[n + 4] - v[e + 4] + 540.0) % 360.0) - 180.0);
        let p = match next {
            Some(n) => [v[e + 1] + (v[n + 1] - v[e + 1]) * f, v[e + 2] + (v[n + 2] - v[e + 2]) * f, v[e + 3] + (v[n + 3] - v[e + 3]) * f],
            None => [v[e + 1], v[e + 2], v[e + 3]],
        };
        let dt = (tick - v[e]) / 60.0;
        let aim = if v[e + 11].is_nan() { None } else { Some([v[e + 11], v[e + 12]]) };
        Some(self.poses_with(v[e + 5] as usize, v[e + 6] + dt * v[e + 7], v[e + 8] as i32, v[e + 9] + dt * v[e + 7], v[e + 10], p, v[e + 4] + turn * f, aim, tick, false))
    }
    /// Part `k`'s index by name.
    pub fn part_index(&self, name: &str) -> Option<usize> {
        self.data.parts.iter().position(|p| p.name == name)
    }
    fn clip_index(&self, name: &str) -> Option<usize> {
        self.skeleton.as_ref()?.clips.iter().position(|c| c.name == name)
    }
    /// Its subtree under part k (k first), the parts already limp left out or not.
    fn subtree(&self, k: usize, skip_limp: bool) -> Vec<usize> {
        let mut out = vec![k];
        let mut i = 0;
        while i < out.len() {
            for (c, &p) in self.parents.iter().enumerate() {
                if p == out[i] as i32 && !(skip_limp && self.limp[c]) {
                    out.push(c);
                }
            }
            i += 1;
        }
        out
    }
    /// Whether its body goes on without being asked to: in the air, sliding down what is too steep, or just landed lower than its root.
    fn falling(&self) -> bool {
        self.body.as_ref().is_some_and(|b| !b.state.grounded || b.state.steep.is_some() || (b.state.position.y - self.p[1]).abs() > 0.05)
    }
    /// Its body's walking input and root, or its root moved straight without one.
    fn walk(&mut self, dir: [f64; 2], pace: f64, dt: f64) {
        if self.body.is_some() {
            let jump = self.jumped();
            let b = self.body.as_mut().unwrap();
            b.state.input = WalkerInput { move_xz: dir, speed: pace, jump, seq: None, step: None };
            self.p = b.state.position.to_array();
        } else {
            self.p = [self.p[0] + dir[0] * pace * dt, self.p[1], self.p[2] + dir[1] * pace * dt];
        }
    }
}

/// A hit's or a pick's part: the actor and part indices.
pub type PartAt = (usize, usize);

/// The nearest matter of an actor's part along a ray (`pick`, the parts only).
#[derive(Debug, Clone)]
pub struct PartPick {
    pub object: ObjectId,
    pub actor: usize,
    pub part: usize,
    pub t: f64,
    pub point: [f64; 3],
    pub local: [f64; 3],
    pub voxel: [i32; 3],
    pub material: u8,
}

/// The scene's actors made of models.
pub struct ModelActors {
    pub list: Vec<ModelActor>,
    /// By model, its parts as its next actors take them.
    parts_made: FxHashMap<String, ModelParts>,
    /// Whether a walking actor walks on a body (true: the world's walker, its root that body's feet); false, its path walked straight
    /// at its pace, as the oracle's world without physics walks it (its tests).
    pub bodies: bool,
    /// The ball joints its actors made (limp, stumps), in the order made.
    pub joints: Vec<ActorJoint>,
    /// Each part's actor and index.
    pub part_of: FxHashMap<ObjectId, PartAt>,
    /// The pieces cut off its parts, in the order made.
    pub pieces: Vec<PartPiece>,
    /// Joints dropped since the world last built them (their Rapier joints to remove).
    pub dropped: Vec<crate::actor_physics::BuiltActorJoint>,
    models: FxHashMap<usize, Arc<ModelJoints>>,
    /// Each model's glued parts (`gluedParts`, computed once per model).
    glued: FxHashMap<usize, Arc<Vec<bool>>>,
    /// The volume revision each limp part's body was built from (`actor_physics.rs`: built again when it moved).
    pub body_revision: FxHashMap<ObjectId, u64>,
    next_key: u32,
    /// The scene's models and their ragdoll specs (for `actor-spawn/v1` while the world runs).
    pub model_data: FxHashMap<String, Arc<ModelData>>,
    pub model_ragdolls: FxHashMap<String, Value>,
    /// Actors added and removed since the last `take_changes` (incremental events).
    pub spawned: Vec<Value>,
    pub removed: Vec<String>,
    /// All actors added while running (insertion-ordered) and scene actors removed (for full state).
    extra: Vec<(String, Value)>,
    gone: Vec<String>,
    /// One-entry cache of `poses_at` for back-to-back queries (`poseSeen`, `reach`) at the same actor and tick.
    seen: Option<(usize, f64, Vec<Pose>)>,
    /// Hits on actors' parts since the last state (`take_hits`, capped at 256) and since the last rules step (`step_hits`).
    pub actor_hits: Vec<ActorHit>,
    pub step_hits: Vec<ActorHit>,
    pub hits_dropped: u64,
    /// Optional player id owning the command currently being applied (stamped into `ActorHit::by`).
    pub command_player: Option<String>,
    /// The bodies `velocity/v1` set with `contacts`, to hold off the static matter together at the next step (`holdVelocities`).
    pub velocity_holds: Vec<(Vec<ObjectId>, tp_physics::HoldOptions)>,
}

impl Default for ModelActors {
    fn default() -> Self {
        Self {
            list: Vec::new(),
            parts_made: FxHashMap::default(),
            bodies: true,
            joints: Vec::new(),
            part_of: FxHashMap::default(),
            pieces: Vec::new(),
            dropped: Vec::new(),
            models: FxHashMap::default(),
            glued: FxHashMap::default(),
            body_revision: FxHashMap::default(),
            next_key: 0x4000_0000,
            model_data: FxHashMap::default(),
            model_ragdolls: FxHashMap::default(),
            spawned: Vec::new(),
            removed: Vec::new(),
            extra: Vec::new(),
            gone: Vec::new(),
            seen: None,
            actor_hits: Vec::new(),
            step_hits: Vec::new(),
            hits_dropped: 0,
            command_player: None,
            velocity_holds: Vec::new(),
        }
    }
}

fn place(o: &mut VoxelObject, (p, q): Pose) {
    o.position = DVec3::from_array(p);
    o.rotation = DQuat::from_xyzw(q[0], q[1], q[2], q[3]);
}
fn pose_of(o: &VoxelObject) -> Pose {
    (o.position.to_array(), [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w])
}

/// Matter of a volume within r cells (a cube) of its cell (x, y, z) (`nearVolume`).
fn near_volume(v: &SparseVolume, x: f64, y: f64, z: f64, r: i32) -> bool {
    let (cx, cy, cz) = (x.floor() as i32, y.floor() as i32, z.floor() as i32);
    for k in -r..=r {
        for j in -r..=r {
            for i in -r..=r {
                if v.get(cx + i, cy + j, cz + k) != 0 {
                    return true;
                }
            }
        }
    }
    false
}
/// Matter of part `part` of a model as drawn within r cells of the point at `at` in `cells` (`nearModel`).
fn near_model(d: &ModelData, part: usize, cells: &[f64], at: usize, r: i32) -> bool {
    let (cx, cy, cz) = (cells[at].floor() as i32, cells[at + 1].floor() as i32, cells[at + 2].floor() as i32);
    for k in -r..=r {
        for j in -r..=r {
            for i in -r..=r {
                if d.cell_of(part, cx + i, cy + j, cz + k) != 0 {
                    return true;
                }
            }
        }
    }
    false
}
/// Matter of object o within 2 cm of world point p (`near`).
fn near_point(o: &VoxelObject, p: [f64; 3]) -> bool {
    let l = rotate(sub3(p, o.position.to_array()), inv_q([o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w]));
    let l = l.map(|v| (v * 100.0).floor() as i32);
    for z in -2..=2 {
        for y in -2..=2 {
            for x in -2..=2 {
                if o.volume.get(l[0] + x, l[1] + y, l[2] + z) != 0 {
                    return true;
                }
            }
        }
    }
    false
}

/// Which parts of a model have matter within `r` cells of each other in the model as drawn (n × n: glued; `gluedParts`).
pub fn glued_parts(d: &ModelData, r: i32) -> Vec<bool> {
    let n = d.parts.len();
    let [nx, ny, nz] = d.dims;
    let mut grid = vec![-1i32; (nx * ny * nz).max(0) as usize];
    let mut out = vec![false; n * n];
    for k in 0..n {
        let lo = d.parts[k].lo;
        for (&key, cells) in d.bricks(Some(k)) {
            let (bx, by, bz) = ((key & 1023) as i32 * 16 + lo[0], ((key >> 10) & 1023) as i32 * 16 + lo[1], (key >> 20) as i32 * 16 + lo[2]);
            for (i, &c) in cells.iter().enumerate() {
                if c == 0 {
                    continue;
                }
                let (x, y, z) = (bx + (i & 15) as i32, by + ((i >> 4) & 15) as i32, bz + (i >> 8) as i32);
                if x < nx && y < ny && z < nz {
                    grid[(x + nx * (y + ny * z)) as usize] = k as i32;
                }
            }
        }
    }
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let k = grid[(x + nx * (y + ny * z)) as usize];
                if k < 0 {
                    continue;
                }
                for c in (z - r).max(0)..=(z + r).min(nz - 1) {
                    for b in (y - r).max(0)..=(y + r).min(ny - 1) {
                        for a in (x - r).max(0)..=(x + r).min(nx - 1) {
                            let j = grid[(a + nx * (b + ny * c)) as usize];
                            if j >= 0 && j != k {
                                out[k as usize * n + j as usize] = true;
                                out[j as usize * n + k as usize] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// What a step of the actors asks of the world.
pub struct ActorWorld<'a> {
    pub objects: &'a mut SlotMap<ObjectId, VoxelObject>,
    pub statics: &'a StaticMatter,
    /// The bodies that hardly move, met by their cells (`still_bodies.rs`).
    pub still: &'a StaticMatter,
    pub physics: &'a mut PhysicsEngine,
    pub palette: &'a tp_voxel::Palette,
    /// Where the seats the actors ride are (`seatAt`, by vehicle and seat: the seat's point in the world, the vehicle's heading in
    /// degrees); a seat gone or its vehicle: none.
    pub seats: &'a SeatPlaces,
    /// How high the water is (world m) over each character that may swim, where there is some.
    pub waters: &'a WaterPlaces,
}

/// The water's surface over the characters that may swim, by their names ([`crate::VoxelWorld::water_places`]).
pub type WaterPlaces = FxHashMap<String, f64>;

/// The seats the actors ride, where they are (`seatAt`).
pub type SeatPlaces = FxHashMap<(String, String), ([f64; 3], f64)>;

/// The walking character of player `id` (`world.playerBody`): the port's players are the physics' characters, `""` the first (the
/// local player's), then each by its number, as `players()` names them.
pub fn player_body<'p>(physics: &'p PhysicsEngine, id: &str) -> Option<&'p Character> {
    let i = if id.is_empty() { 0 } else { id.parse::<usize>().ok().filter(|&i| i > 0)? };
    physics.characters.get(i)
}

impl ModelActors {
    /// The scene's actors (`description.actors`), their parts found by id among the world's objects (`add`); their parts' bodies
    /// dropped (carried: no collider) and posed at their clips' start.
    pub fn of_scene(
        desc: &SceneDescription,
        ids: &FxHashMap<String, ObjectId>,
        objects: &mut SlotMap<ObjectId, VoxelObject>,
        physics: &mut PhysicsEngine,
        palette: &tp_voxel::Palette,
    ) -> Self {
        let mut me = Self::default();
        me.model_data = desc.model_data.clone();
        let ragdolls: FxHashMap<String, Value> = desc
            .models
            .iter()
            .flatten()
            .filter_map(|m| Some((m.get("id")?.as_str()?.to_string(), m.get("ragdoll")?.clone())))
            .collect();
        me.model_ragdolls = ragdolls.clone();
        for spec in desc.actors.as_deref().unwrap_or_default() {
            let (Some(id), Some(model)) = (spec.get("id").and_then(Value::as_str), spec.get("model").and_then(Value::as_str)) else { continue };
            let Some(data) = desc.model_data.get(model) else { continue };
            let parts: Option<Vec<ObjectId>> = data.parts.iter().map(|p| ids.get(&format!("{id}/{}", p.name)).copied()).collect();
            let Some(parts) = parts else { continue };
            me.add(spec, Arc::clone(data), parts, ragdolls.get(model), 0, objects, physics, palette);
        }
        me
    }

    /// `actor-spawn/v1` (phase 37): add an actor while the world runs, making its parts with the same `ModelGenerator` /
    /// `actor_part_specs` maker used at load. Returns `Ok(1)` when added, `Ok(0)` when `id` is already taken, or `Err` on an
    /// invalid id, position, unknown model, model without skeleton, invalid ragdoll spec, or invalid capsule.
    pub fn spawn(&mut self, c: &Value, tick: u64, quiet: bool, w: &mut ActorWorld) -> Result<u32, String> {
        let spec = normalize_spawn_spec(c);
        let id = spec.get("id").and_then(Value::as_str).unwrap_or_default();
        if !valid_actor_id(id) {
            return Err(format!("Actor: invalid id ({id})"));
        }
        let pos = vec_of::<3>(spec.get("position"))
            .ok_or_else(|| format!("Actor {id}: position [x, y, z] expected"))?;
        let model = spec.get("model").and_then(Value::as_str).unwrap_or_default();
        let data = self
            .model_data
            .get(model)
            .cloned()
            .ok_or_else(|| format!("Actor {id}: unknown model {model}"))?;
        if data.skeleton.is_none() {
            return Err(format!("Actor {id}: model {model} has no skeleton"));
        }
        if let Some(problem) = ragdoll_problem(spec.get("ragdoll")) {
            return Err(format!("Actor {id}: {problem}"));
        }
        if self.index_of(id).is_some() {
            return Ok(0);
        }
        if let Some(k) = spec.get("maxSlope").filter(|v| !v.is_null()) {
            let _ = max_slope_of(id, k)?;
        }
        MoveLimits::default().take(id, &spec)?;
        if let Some(cap) = spec.get("capsule") {
            let _ = capsule_of(id, cap, 0.22)?;
        }
        // Each part as a scene makes it (`actor_part_specs`, `ModelGenerator`): the cells of its model's, which all its actors share until one of theirs is written.
        let part_specs = actor_part_specs(&spec, model, &data)
            .map_err(|e| format!("Actor {id}: {e}"))?;
        let model = model.to_string();
        self.prepare(&model, w.palette).map_err(|e| format!("Actor {id}: {e}"))?;
        let mut parts = Vec::with_capacity(part_specs.len());
        for (ps, (volume, mass)) in part_specs.into_iter().zip(&self.parts_made[&model].parts) {
            let oid = w.objects.insert_with_key(|oid| {
                let mut obj = VoxelObject::new(oid, ps.id, Mode::Kinematic, Arc::clone(volume));
                obj.position = DVec3::from_array(pos);
                obj.rotation = DQuat::IDENTITY;
                obj.mass = *mass;
                obj
            });
            parts.push(oid);
        }
        let model_ragdoll = self.model_ragdolls.get(&model).cloned();
        self.add(&spec, data, parts, model_ragdoll.as_ref(), tick, w.objects, w.physics, w.palette);
        self.extra_set(id.to_string(), spec.clone());
        if !quiet {
            self.spawned.push(spec);
        }
        Ok(1)
    }

    /// The parts of `model` made now, for its next actors (`actor-spawn/v1`) to appear without making them. Nothing to do when they are kept, of the same data and the same colours.
    pub fn prepare(&mut self, model: &str, palette: &tp_voxel::Palette) -> Result<(), String> {
        let data = self.model_data.get(model).ok_or_else(|| format!("unknown model {model}"))?;
        if !self.parts_made.get(model).is_some_and(|p| p.is_of(data, palette)) {
            let made = ModelParts::of(data, palette)?;
            self.keep_parts(model, made);
        }
        Ok(())
    }

    /// `parts`, made elsewhere ([`ModelParts::of`], on any thread), kept for the next actors of `model`.
    pub fn keep_parts(&mut self, model: &str, parts: ModelParts) {
        self.glued.insert(Arc::as_ptr(&parts.data) as usize, Arc::clone(&parts.glued));
        self.parts_made.insert(model.to_string(), parts);
    }

    /// `actor-remove/v1` (phase 37): remove an actor, animated or limp — its walking body, its joints (including stumps),
    /// and all of its part objects from the world. Returns `1` when removed, `0` when unknown.
    pub fn remove(&mut self, id: &str, quiet: bool, w: &mut ActorWorld) -> u32 {
        let Some(ai) = self.index_of(id) else { return 0 };
        let mut a = self.list.remove(ai);
        Self::drop_body(&mut a, w.physics);
        let prefix = format!("{}:", a.id);
        let gone_joints: Vec<String> = self.joints.iter().filter(|j| j.id.starts_with(&prefix)).map(|j| j.id.clone()).collect();
        for jid in gone_joints {
            self.remove_joint(&jid);
        }
        for &oid in &a.parts {
            self.part_of.remove(&oid);
            self.body_revision.remove(&oid);
            w.physics.filter_meta.remove(&oid);
            if let Some(obj) = w.objects.remove(oid) {
                if let Some(h) = obj.body {
                    w.physics.remove_body(h);
                }
            }
        }
        self.rebuild_part_of();
        self.seen = None;
        if !self.extra_remove(id) {
            self.gone_insert(id);
        }
        if !quiet {
            self.removed.push(id.to_string());
        }
        1
    }

    /// Actors added and removed since the last call (or all runtime-spawned and scene-removed actors when `full` is true;
    /// `Actors.takeChanges`).
    pub fn take_changes(&mut self, full: bool) -> ActorChanges {
        let spawned = if full {
            self.extra.iter().map(|(_, v)| v.clone()).collect()
        } else {
            std::mem::take(&mut self.spawned)
        };
        let despawned = if full {
            self.gone.clone()
        } else {
            std::mem::take(&mut self.removed)
        };
        if full {
            self.spawned.clear();
            self.removed.clear();
        }
        ActorChanges { spawned, despawned }
    }

    /// Actors added and removed for saves (`Actors.saved`), `None` when empty.
    pub fn saved_changes(&self) -> Option<ActorChanges> {
        if self.extra.is_empty() && self.gone.is_empty() {
            return None;
        }
        Some(ActorChanges {
            spawned: self.extra.iter().map(|(_, v)| v.clone()).collect(),
            despawned: self.gone.clone(),
        })
    }

    /// Apply despawned then spawned actor changes quietly (`Actors.apply`).
    pub fn apply_changes(&mut self, spawned: &[Value], despawned: &[String], tick: u64, w: &mut ActorWorld) -> Result<(), String> {
        for id in despawned {
            self.remove(id, true, w);
        }
        for spec in spawned {
            let id = spec.get("id").and_then(Value::as_str).unwrap_or_default();
            if self.index_of(id).is_none() {
                self.spawn(spec, tick, true, w)?;
            }
        }
        Ok(())
    }

    fn extra_set(&mut self, id: String, spec: Value) {
        if let Some(e) = self.extra.iter_mut().find(|(k, _)| k == &id) {
            e.1 = spec;
        } else {
            self.extra.push((id, spec));
        }
    }

    fn extra_remove(&mut self, id: &str) -> bool {
        if let Some(i) = self.extra.iter().position(|(k, _)| k == id) {
            self.extra.remove(i);
            true
        } else {
            false
        }
    }

    fn gone_insert(&mut self, id: &str) {
        if !self.gone.iter().any(|k| k == id) {
            self.gone.push(id.to_string());
        }
    }

    fn rebuild_part_of(&mut self) {
        self.part_of.clear();
        for (i, b) in self.list.iter().enumerate() {
            for (k, &o) in b.parts.iter().enumerate() {
                self.part_of.insert(o, (i, k));
            }
        }
    }

    /// Cached `poses_at` for actor `ai` at fractional step `tick` (`Actors.posesAt`).
    pub fn poses_at(&mut self, ai: usize, tick: f64) -> Option<Vec<Pose>> {
        if let Some((cached_ai, cached_tick, ref poses)) = self.seen {
            if cached_ai == ai && cached_tick == tick {
                return Some(poses.clone());
            }
        }
        let poses = self.list.get_mut(ai)?.poses_at(tick)?;
        self.seen = Some((ai, tick, poses.clone()));
        Some(poses)
    }

    /// Part `oid`'s pose at fractional step `tick` (`Actors.poseAt`), `None` if limp or not animated.
    pub fn pose_at(&mut self, oid: ObjectId, tick: f64) -> Option<Pose> {
        let &(ai, k) = self.part_of.get(&oid)?;
        if self.list[ai].limp[k] {
            return None;
        }
        self.poses_at(ai, tick).and_then(|p| p.get(k).copied())
    }

    /// All parts of the actor touched by a sphere of `radius` m at world `point` aimed at part `oid` (`local` in it) at optional
    /// step `tick` (`Actors.reach`), each with its local coordinates at that step.
    pub fn reach(
        &mut self,
        oid: ObjectId,
        local: [f64; 3],
        radius: f64,
        point: [f64; 3],
        tick: Option<f64>,
        objects: &SlotMap<ObjectId, VoxelObject>,
    ) -> Vec<(ObjectId, [f64; 3])> {
        let mut out = vec![(oid, local)];
        let Some(&(ai, _)) = self.part_of.get(&oid) else { return out };
        let poses = tick.and_then(|t| self.poses_at(ai, t));
        let a = &self.list[ai];
        let r2 = radius * radius;
        for (k, &part_oid) in a.parts.iter().enumerate() {
            if part_oid == oid {
                continue;
            }
            let Some(part) = objects.get(part_oid) else { continue };
            let pose = match poses.as_ref() {
                Some(ps) if !a.limp[k] => ps[k],
                _ => pose_of(part),
            };
            let l = rotate(sub3(point, pose.0), inv_q(pose.1));
            let d = part.volume.dims;
            let dims_m = [d.x as f64 * 0.01, d.y as f64 * 0.01, d.z as f64 * 0.01];
            let mut gap = 0.0;
            for i in 0..3 {
                let g = 0.0_f64.max(-l[i]).max(l[i] - dims_m[i]);
                gap += g * g;
            }
            if gap <= r2 && part.volume.solid_count > 0 {
                out.push((part_oid, l));
            }
        }
        out
    }

    /// Record a hit on an actor's part (`VoxelWorld.noteHit`, capped at 256 per state / per step).
    pub fn note_hit(&mut self, tick: u64, oid: ObjectId, point: [f64; 3], local: [f64; 3], kind: HitKind, cells: u64) {
        let Some(&(ai, k)) = self.part_of.get(&oid) else { return };
        let a = &self.list[ai];
        let h = ActorHit {
            tick,
            actor: a.id.clone(),
            part: a.data.parts[k].name.clone(),
            kind,
            point,
            local,
            cells,
            by: self.command_player.as_ref().filter(|s| !s.is_empty()).cloned(),
        };
        if self.actor_hits.len() < MAX_ACTOR_HITS {
            self.actor_hits.push(h.clone());
        } else {
            self.hits_dropped += 1;
        }
        if self.step_hits.len() < MAX_ACTOR_HITS {
            self.step_hits.push(h);
        }
    }

    /// Drain all actor hits recorded since the last call (`world.actorHits.splice(0)`).
    pub fn take_hits(&mut self) -> Vec<ActorHit> {
        std::mem::take(&mut self.actor_hits)
    }

    /// Their bodies' footfalls of the last step (`footfalls`).
    pub fn footfalls(&mut self, dt: f64, out: &mut Vec<tp_physics::Stamp>) {
        for a in &mut self.list {
            if let Some(b) = a.body.as_mut() {
                b.footfalls(dt, out);
            }
        }
    }

    /// An actor of the world from its spec, its parts the given objects (`add`).
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        spec: &Value,
        data: Arc<ModelData>,
        parts: Vec<ObjectId>,
        model_ragdoll: Option<&Value>,
        tick: u64,
        objects: &mut SlotMap<ObjectId, VoxelObject>,
        physics: &mut PhysicsEngine,
        palette: &tp_voxel::Palette,
    ) {
        let id = spec.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
        let skeleton = skeleton_data(&data);
        let clip_name = spec.get("clip").and_then(Value::as_str);
        let clip = skeleton.as_ref().map_or(0, |s| s.clips.iter().position(|c| Some(c.name.as_str()) == clip_name).unwrap_or(0));
        let path: Option<Vec<[f64; 2]>> = spec.get("path").and_then(Value::as_array).map(|a| {
            a.iter()
                .filter_map(|g| {
                    let g = g.as_array()?;
                    Some([g.first()?.as_f64()?, g.last()?.as_f64()?])
                })
                .collect()
        });
        // (a clip whose walk was taken off walks a path at its own pace unless told another, its time at the pace's rate)
        let natural = data.skeleton.as_ref().and_then(|s| s.clips.get(clip)).and_then(|c| c.pace);
        let given = spec.get("pace").and_then(Value::as_f64);
        let pace = if path.is_some() && given.is_none() && natural.is_some_and(|n| n != 0.0) { natural } else { given };
        let walking = path.is_some() && pace.is_some_and(|x| x != 0.0 && !x.is_nan());
        let speed = spec.get("speed").and_then(Value::as_f64).unwrap_or(if walking {
            pace.unwrap() / natural.filter(|n| *n != 0.0 && !n.is_nan()).unwrap_or(WALK_SPEED)
        } else {
            1.0
        });
        let frames = PartFrames::of(&data);
        let n = skeleton.as_ref().map_or(0, |s| s.bones.len());
        let poser = skeleton.as_ref().map(|s| {
            // (its feet posed too where no part is theirs, their cells a shin's: `Footing` reads where they are)
            let feet = tp_scene::models::feet::legs_of(s).into_iter().map(|l| l.foot);
            let bones: Vec<usize> = frames.bones.iter().filter(|&&b| b >= 0).map(|&b| b as usize).chain(feet).collect();
            Poser::new(Arc::clone(s), &bones)
        });
        let position = spec.get("position").and_then(Value::as_array).map_or([0.0; 3], |a| [0, 1, 2].map(|k| a.get(k).and_then(Value::as_f64).unwrap_or(0.0)));
        let limp_spec = RagdollSpec::merged(model_ragdoll, spec.get("ragdoll"));
        let np = parts.len();
        let stand_from = spec.get("from").and_then(|f| {
            let poses: Vec<f64> = f.get("poses")?.as_array()?.iter().filter_map(Value::as_f64).collect();
            Some((poses, f.get("tick")?.as_f64()? as u64, f.get("blend")?.as_f64()?))
        });
        let capsule = spec.get("capsule").and_then(|k| Some([k.get("height")?.as_f64()?, k.get("radius").and_then(Value::as_f64).unwrap_or(0.22)]));
        let key = self.next_key;
        self.next_key += 1;
        let mut a = ModelActor {
            id: id.clone(),
            key,
            data: Arc::clone(&data),
            skeleton: skeleton.clone(),
            poser,
            parents: data.parts.iter().map(|p| p.parent).collect(),
            frames,
            parts: parts.clone(),
            clip,
            time: 0.0,
            speed,
            from: -1,
            from_time: 0.0,
            fade: 0.0,
            fade_left: 0.0,
            p: position,
            yaw: spec.get("yaw").and_then(Value::as_f64).unwrap_or(0.0),
            ragdoll: false,
            poses: Vec::new(),
            body: None,
            leg: 0,
            path,
            pace,
            revisions: parts.iter().map(|&o| objects.get(o).map_or(0, |x| x.revision)).collect(),
            skin_p: vec![0.0; 3 * n],
            skin_q: vec![0.0; 4 * n],
            joints: Arc::new(ModelJoints { heads: vec![f64::NAN; 3 * np], pivots: vec![f64::NAN; 3 * np], reach: vec![-1; np] }),
            limp: vec![false; np],
            cut: vec![false; np],
            severed: Vec::new(),
            past: vec![0.0; PAST * PAST_WORDS],
            past_head: 0,
            past_count: 0,
            then: -1,
            then_fade: 0.0,
            face: f64::NAN,
            aligned: limp_spec.aligned(),
            limp_spec,
            mv: None,
            move_pace: 0.0,
            jump: false,
            jump_wait: 0,
            airborne: 0,
            heading: f64::NAN,
            follow: -1,
            upright: None,
            ground: None,
            aim: None,
            aim_bones: None,
            aim_names: None,
            stand_from,
            capsule,
            max_slope: spec.get("maxSlope").and_then(Value::as_f64),
            moves: {
                let mut m = MoveLimits::default();
                // (what a scene's actor asks wrongly is left out; a command's was refused before)
                let _ = m.take("", spec);
                m
            },
            rise: 0.0,
            stance: Stance::default(),
            footing: (spec.get("footing") == Some(&Value::Bool(true))).then(|| skeleton.as_deref().and_then(Footing::of).map(Box::new)).flatten(),
            carrier: None,
            riding: None,
            made: spec.clone(),
            drives: Vec::new(),
            model_ragdoll: model_ragdoll.cloned(),
            originals: parts.iter().map(|&o| objects.get(o).map_or_else(|| Arc::new(SparseVolume::new(glam::IVec3::ONE)), |x| Arc::clone(&x.volume))).collect(),
        };
        // (its parts: carried, kinematic, no body; the parts glued to each in the model never touch it; their mass the oracle's)
        let apart = a.limp_spec.self_collide == Some(false);
        let glued = Arc::clone(
            self.glued
                .entry(Arc::as_ptr(&data) as usize)
                .or_insert_with(|| ModelParts::glued_of(&data)),
        );
        // (weighed already, those of its model as it was made)
        let made = self.parts_made.get(&data.id).filter(|m| Arc::ptr_eq(&m.data, &data));
        for (k, &o) in parts.iter().enumerate() {
            if let Some(x) = objects.get_mut(o) {
                if let Some(h) = x.body.take() {
                    physics.remove_body(h);
                }
                x.mode = Mode::Kinematic;
                x.mass = made.and_then(|m| m.parts.get(k)).filter(|m| Arc::ptr_eq(&m.0, &x.volume)).map_or_else(|| oracle_mass(&x.volume, palette), |m| m.1);
                // (an actor's part: the queries meet it only when their filter asks for actors, `o.actor`)
                x.actor_id = Some(key);
            }
            let parent = a.parents[k];
            let meta = tp_physics::CollisionFilterMeta {
                object: Some(o),
                actor_id: Some(key),
                actor_apart: apart,
                actor_parent: (parent >= 0).then(|| parts[parent as usize]),
                actor_glued: (0..np).filter(|&j| glued[k * np + j]).map(|j| parts[j]).collect(),
                ..Default::default()
            };
            physics.filter_meta.insert(o, meta);
        }
        for (k, &o) in parts.iter().enumerate() {
            self.part_of.insert(o, (self.list.len(), k));
        }
        a.poses = a.poses_now(tick);
        for (k, &o) in parts.iter().enumerate() {
            if let Some(x) = objects.get_mut(o) {
                place(x, a.poses[k]);
            }
        }
        a.drives = a.poses.iter().map(|&pose| Some(PartDrive { pose, velocity: [0.0; 3], spin: [0.0; 3], moved_at: None })).collect();
        a.joints = self.joints_of(&mut a);
        self.list.push(a);
    }

    /// Its joints in its parts' cells (`joints`), from the poses just computed: computed once per model, by its first actor.
    fn joints_of(&mut self, a: &mut ModelActor) -> Arc<ModelJoints> {
        let key = Arc::as_ptr(&a.data) as usize;
        if let Some(j) = self.models.get(&key) {
            return Arc::clone(j);
        }
        let np = a.parts.len();
        let mut j = ModelJoints { heads: vec![f64::NAN; 3 * np], pivots: vec![f64::NAN; 3 * np], reach: vec![-1; np] };
        let Some(gp) = a.poser.as_ref().map(|p| p.gp.clone()) else {
            return Arc::new(j);
        };
        let rq = yaw_q(a.yaw);
        let s = a.data.scale;
        let cell = a.data.cell;
        for k in 0..np {
            let b = a.frames.bones[k];
            if b < 0 {
                continue;
            }
            let b = b as usize;
            let head = add3(a.p, rotate([gp[3 * b] * s, gp[3 * b + 1] * s, gp[3 * b + 2] * s], rq));
            let cells = |pose: &Pose| {
                let l = rotate(sub3(head, pose.0), inv_q(pose.1));
                [l[0] / cell, l[1] / cell, l[2] / cell]
            };
            j.heads[3 * k..3 * k + 3].copy_from_slice(&cells(&a.poses[k]));
            let up = a.parents[k];
            if up < 0 {
                continue;
            }
            let up = up as usize;
            j.pivots[3 * k..3 * k + 3].copy_from_slice(&cells(&a.poses[up]));
            for r in [2, 3, 4, 6] {
                if near_model(&a.data, k, &j.heads, 3 * k, r) && near_model(&a.data, up, &j.pivots, 3 * k, r) {
                    j.reach[k] = r as i8;
                    break;
                }
            }
        }
        let j = Arc::new(j);
        self.models.insert(key, Arc::clone(&j));
        j
    }

    /// The actor of id `id`.
    pub fn index_of(&self, id: &str) -> Option<usize> {
        self.list.iter().position(|a| a.id == id)
    }

    /// An actor on a seat (`ride`: its body taken away, its root carried by the seat, its walk dropped) or off it, standing at `exit`.
    pub fn ride(&mut self, id: &str, on: Option<(String, String)>, exit: Option<DVec3>, physics: &mut PhysicsEngine) {
        let Some(a) = self.list.iter_mut().find(|a| a.id == id) else { return };
        if on.is_some() {
            a.riding = on;
            a.mv = None;
            Self::drop_body(a, physics);
            return;
        }
        a.riding = None;
        if let Some(e) = exit {
            a.p = e.to_array();
        }
    }

    /// The parts of the limp actors whose tone holds their drive on the ground (`grounded`: `tone.ground`), their cut parts left out.
    pub fn grounded(&self) -> Vec<ObjectId> {
        let mut out = Vec::new();
        for a in self.list.iter().filter(|a| a.ground == Some(true) && a.ragdoll) {
            out.extend(a.parts.iter().enumerate().filter(|&(k, _)| !a.cut[k]).map(|(_, &o)| o));
        }
        out
    }

    /// Actor `id`'s parts touching the static matter at the last step, by name (`touching`): a limp part's body's contacts; an animated
    /// actor's feet, toes and legs when its walking body (or the character carrying it) is on the ground.
    pub fn touching(&self, id: &str, objects: &SlotMap<ObjectId, VoxelObject>, physics: &PhysicsEngine) -> Vec<String> {
        let Some(a) = self.list.iter().find(|a| a.id == id) else { return Vec::new() };
        if !a.ragdoll && !a.limp.iter().any(|&l| l) {
            let body = a.body.as_ref().or_else(|| a.carrier.as_deref().and_then(|c| player_body(physics, c)));
            if !body.is_some_and(|b| b.state.grounded) {
                return Vec::new();
            }
            let low = |n: &str| {
                let n = n.to_ascii_lowercase();
                n.contains("foot") || n.contains("toe") || n.contains("leg")
            };
            return a.data.parts.iter().filter(|p| low(&p.name)).map(|p| p.name.clone()).collect();
        }
        a.parts
            .iter()
            .enumerate()
            .filter(|&(_, &o)| objects.get(o).and_then(|x| x.body).is_some_and(|h| physics.contacts.enabled_count.get(&h).is_some_and(|&n| n > 0)))
            .map(|(k, _)| a.data.parts[k].name.clone())
            .collect()
    }

    /// Where part o is held (`headOf`): its bone's head in its cells; none without a bone.
    pub fn head_of(&self, o: ObjectId) -> Option<[f64; 3]> {
        let &(ai, k) = self.part_of.get(&o)?;
        let h = &self.list[ai].joints.heads;
        h[3 * k].is_finite().then(|| [h[3 * k], h[3 * k + 1], h[3 * k + 2]])
    }

    /// One step (`advance`, then the drives placed: `Machines.advance`): a walking actor's body follows its path or its move, its root
    /// its body's feet, its clip's time advances (a fade, a clip played once), its parts posed (one step in `FAR_EVERY` when far from
    /// every focus point); the joints checked (a limp actor's, an animated one's: a limb cut off); a limp actor following a clip has its
    /// joints' targets set. Then each animated part's drive placed, its velocity over the steps since it last moved, given to its part.
    pub fn step(&mut self, dt: f64, tick: u64, focus: &[DVec3], w: &mut ActorWorld) {
        self.seen = None;
        for k in 0..self.list.len() {
            self.step_actor(k, dt, tick, focus, w);
        }
        // (the drives placed: each animated part where its actor's poses say, its velocity since it last moved)
        for a in &mut self.list {
            for (k, d) in a.drives.iter_mut().enumerate() {
                let Some(d) = d.as_mut() else { continue };
                let now = a.poses.get(k).copied().unwrap_or(IDENTITY);
                let was = d.pose;
                let moving = now.0 != was.0 || now.1 != was.1;
                d.pose = now;
                if moving {
                    let span = d.moved_at.map_or(1, |m| tick.saturating_sub(m).clamp(1, 8));
                    d.moved_at = Some(tick);
                    let elapsed = dt * span as f64;
                    let inv = 1.0 / elapsed;
                    d.velocity = [(now.0[0] - was.0[0]) * inv, (now.0[1] - was.0[1]) * inv, (now.0[2] - was.0[2]) * inv];
                    let r = mul_q(now.1, inv_q(was.1));
                    let s = if r[3] < 0.0 { -1.0 } else { 1.0 };
                    let half = hypot3(r[0], r[1], r[2]).atan2(s * r[3]);
                    let l = hypot3(r[0], r[1], r[2]);
                    let kk = (s * 2.0 * half) / (l * elapsed);
                    d.spin = if l > 1e-12 { [r[0] * kk, r[1] * kk, r[2] * kk] } else { [0.0; 3] };
                } else {
                    d.velocity = [0.0; 3];
                    d.spin = [0.0; 3];
                }
                if let Some(o) = w.objects.get_mut(a.parts[k]) {
                    place(o, now);
                    o.velocity = DVec3::from_array(d.velocity);
                    o.angular_velocity = DVec3::from_array(d.spin);
                }
            }
        }
    }

    /// Actor `k`'s step (`step`'s own for each actor): its cuts looked at, its walk or ride or carrier, its body's walker step, its
    /// clips' time, its poses.
    fn step_actor(&mut self, k: usize, dt: f64, tick: u64, focus: &[DVec3], w: &mut ActorWorld) {
        if self.list[k].ragdoll {
            self.list[k].stance = Stance::default();
            self.check_joints(k, w.objects);
            if self.list[k].follow >= 0 {
                self.follow_clip(k, dt, tick);
            }
            return;
        }
        // (before its time moves on: the parts are where the last step placed them)
        self.check_cuts(k, tick, w);
        if self.list[k].ragdoll {
            return;
        }
        let bodies = self.bodies;
        let a = &mut self.list[k];
        if a.riding.is_some() {
            // (riding a seat: its root where the seat is, its heading the vehicle's; its body away)
            match a.riding.as_ref().and_then(|(v, s)| w.seats.get(&(v.clone(), s.clone()))) {
                Some(&(p, yaw)) => {
                    a.p = p;
                    a.yaw = yaw;
                }
                None => a.riding = None,
            }
            Self::drop_body(a, w.physics);
        } else if let Some(c) = a.carrier.clone() {
            // (carried by a player's walking character: its root on its feet, turned to its heading or its way; its own body away.
            // The actors move before the characters take their step: its root is its carrier's feet of the step before)
            Self::drop_body(a, w.physics);
            if let Some(feet) = player_body(w.physics, &c).map(|b| b.state.position) {
                let (dx, dz) = (feet.x - a.p[0], feet.z - a.p[2]);
                a.p = feet.to_array();
                if !a.heading.is_nan() {
                    a.turn_to(a.heading, dt);
                } else if dx * dx + dz * dz > 1e-6 {
                    a.turn_to((dx.atan2(dz) / DEG + 360.0) % 360.0, dt);
                }
            }
        } else if let Some(m) = a.mv {
            if bodies {
                Self::body_of(a, w.statics, w.physics);
            }
            let l = hypot2(m[0], m[1]);
            let share = l.min(1.0);
            let dir = if l > 1e-6 { [m[0] / l, m[1] / l] } else { [0.0, 0.0] };
            let pace = a.move_pace;
            a.walk([dir[0] * share, dir[1] * share], pace, dt);
            if !a.heading.is_nan() {
                a.turn_to(a.heading, dt);
            } else if let Some(c) = a.stance.cross {
                a.turn_along(c.dir, dt);
            } else if let Some(out) = a.stance.wall {
                // (to the wall it is on, whichever way it goes along it)
                a.turn_along([-out[0], -out[1]], dt);
            } else if l > 1e-6 {
                a.turn_along(dir, dt);
            }
        } else if a.path.as_ref().is_some_and(|p| !p.is_empty()) && a.pace.is_some_and(|x| x != 0.0 && !x.is_nan()) {
            if bodies {
                Self::body_of(a, w.statics, w.physics);
            }
            let path = a.path.as_ref().unwrap();
            let goal = path[a.leg % path.len()];
            let from = a.body.as_ref().map_or(a.p, |b| b.state.position.to_array());
            let d = [goal[0] - from[0], goal[1] - from[2]];
            let l = hypot2(d[0], d[1]);
            if l < 0.3 {
                a.leg = (a.leg + 1) % path.len();
            }
            let dir = if l > 1e-6 { [d[0] / l, d[1] / l] } else { [0.0, 0.0] };
            let pace = a.pace.unwrap();
            a.walk(dir, pace, dt);
            if !a.heading.is_nan() {
                a.turn_to(a.heading, dt);
            } else {
                a.turn_along(dir, dt);
            }
        } else if a.jump || a.airborne > 0 || a.jump_wait > 0 || a.falling() {
            // (a jump where it stands, its body made if it had none; its root on its body's feet until it lands, as that of one left to fall
            // or to slide)
            if bodies {
                Self::body_of(a, w.statics, w.physics);
            }
            if a.body.is_some() {
                a.walk([0.0, 0.0], 0.0, dt);
            } else {
                a.jump = false;
            }
            if !a.heading.is_nan() {
                a.turn_to(a.heading, dt);
            }
        } else if !a.heading.is_nan() {
            a.turn_to(a.heading, dt);
        } else if !a.face.is_nan() {
            let turn = ((a.face - a.yaw + 540.0) % 360.0) - 180.0;
            let most = ACTOR_TURN * dt;
            a.yaw = (a.yaw + (-most).max(most.min(turn)) + 360.0) % 360.0;
            if turn.abs() <= most {
                a.face = f64::NAN;
            }
        }
        // Retry a blocked capsule stand-up on an existing body even while standing still.
        if bodies && a.body.is_some() {
            Self::body_of(a, w.statics, w.physics);
        }
        // (its body's own step: the walker; its feet read at the next)
        if let Some(b) = a.body.as_mut() {
            let mut q = StaticWalkerQueries::new(w.statics, w.still, w.physics);
            b.state.max_slope = a.max_slope.map_or(f64::INFINITY, |d| d.to_radians().tan());
            let m = &mut b.state.moves;
            (m.hoist, m.climb, m.swim, m.traverse, m.rise) = (a.moves.hoist, a.moves.climb, a.moves.swim, a.moves.traverse, a.rise);
            m.water = w.waters.get(&a.id).copied();
            walk_step(&mut b.state, &mut q, dt);
            a.stance = Stance::of(&b.state);
            b.sync_kinematic(&mut w.physics.bodies, &w.physics.origin);
        } else {
            a.stance = Stance::default();
        }
        a.time += dt * a.speed;
        if a.fade_left > 0.0 {
            a.fade_left = (a.fade_left - dt).max(0.0);
            a.from_time += dt * a.speed;
        }
        // (a clip played once, near its end: the next one fades in as it finishes)
        if a.then >= 0 {
            let duration = a.skeleton.as_ref().map_or(0.0, |s| s.clips[a.clip].duration);
            if a.time >= duration - a.then_fade * a.speed {
                a.from = a.clip as i32;
                a.from_time = a.time;
                a.clip = a.then as usize;
                a.time = 0.0;
                a.fade = a.then_fade;
                a.fade_left = a.then_fade;
                a.speed = 1.0;
                a.then = -1;
            }
        }
        a.remember(tick);
        // (far: posed in turns, one step in FAR_EVERY, the actors spread over them)
        let far = !focus.is_empty() && focus.iter().all(|f| (f.x - a.p[0]).powi(2) + (f.z - a.p[2]).powi(2) > FAR * FAR);
        if let Some(b) = a.body.as_mut() {
            b.far = far;
        }
        // (seen from afar, its feet are its clip's, but for those it is putting over something: left there, they would stay so)
        if !far || a.goes_over() {
            a.find_its_feet(w.statics, dt);
        }
        if !far || (tick + k as u64) % FAR_EVERY == 0 {
            a.poses = a.poses_now(tick);
        }
    }

    /// Only actor `id` stepped (its walk, its body's walker step, its clips, its poses), its parts placed where its poses say: a mirror's
    /// own character, foreseen where the server will put it (`tp-net`). Whether it was stepped.
    pub fn step_only(&mut self, id: &str, dt: f64, tick: u64, w: &mut ActorWorld) -> bool {
        let Some(k) = self.index_of(id) else { return false };
        if self.list[k].ragdoll {
            return false;
        }
        self.seen = None;
        self.step_actor(k, dt, tick, &[], w);
        true
    }

    /// Its walking body, made with its capsule if it has none, resized in place when its capsule changed (`bodyOf`; taller only
    /// where there is overhead room, retried on the next step).
    fn body_of(a: &mut ModelActor, statics: &StaticMatter, physics: &mut PhysicsEngine) {
        let [h, r] = a.capsule.unwrap_or([1.7, 0.22]);
        if a.body.is_none() {
            let exact = a.made.get("exact") == Some(&Value::Bool(true));
            let feet = if exact { DVec3::from_array(a.p) } else { DVec3::new(a.p[0], a.p[1] + 0.05, a.p[2]) };
            a.body = Some(Character::spawn(
                &mut physics.bodies,
                &mut physics.colliders,
                &physics.origin,
                feet,
                r,
                h,
                0.35,
                1.1,
                false,
            ));
            return;
        }
        if let Some(b) = a.body.as_mut() {
            if b.state.height != h || b.state.radius != r {
                Self::resize_character(b, h, r, statics, physics);
            }
        }
    }

    /// Resize a walking character's capsule in place (`Character.resize`), verifying overhead clearance with five upward rays
    /// when growing taller.
    fn resize_character(b: &mut Character, height: f64, radius: f64, statics: &StaticMatter, physics: &mut PhysicsEngine) -> bool {
        if !(height > 2.0 * radius + 0.05) || !(radius > 0.02) || height > 4.0 {
            return false;
        }
        if height > b.state.height {
            let p = b.state.position;
            let r = 0.7 * radius.max(b.state.radius);
            let max_t = height - b.state.height + 0.05;
            let lo = DVec3::new(p.x - r - 0.01, p.y + b.state.height - 0.06, p.z - r - 0.01);
            let hi = DVec3::new(p.x + r + 0.01, p.y + height + 0.06, p.z + r + 0.01);
            let mut cur = statics.cursor();
            cur.prepare(lo, hi, true, |_| b.ghost, false);
            for [dx, dz] in [[0.0, 0.0], [r, 0.0], [-r, 0.0], [0.0, r], [0.0, -r]] {
                let origin = DVec3::new(p.x + dx, p.y + b.state.height - 0.05, p.z + dz);
                if cur.ray(origin, DVec3::Y, max_t, false).is_some() {
                    return false;
                }
                if physics.cast_dynamic_ray(origin, DVec3::Y, max_t, Some(b.body)).is_some() {
                    return false;
                }
            }
        }
        b.set_capsule_size(&mut physics.bodies, &mut physics.colliders, &physics.origin, height, radius)
    }
    fn drop_body(a: &mut ModelActor, physics: &mut PhysicsEngine) {
        if let Some(b) = a.body.take() {
            physics.remove_body(b.body);
        }
    }

    // ---- actor/v1, actor-spawn/v1, actor-remove/v1

    /// `actor/v1`, `actor-spawn/v1`, `actor-remove/v1` (`command`): 1 when applied, 0 otherwise; a command refused (an unknown
    /// model, clip, part or bone; an invalid id, ragdoll, capsule, tone or aim): its reason.
    pub fn command(&mut self, c: &Value, tick: u64, w: &mut ActorWorld) -> Result<u32, String> {
        match c.get("type").and_then(Value::as_str) {
            Some("actor-spawn/v1") => return self.spawn(c, tick, false, w),
            Some("actor-remove/v1") => {
                let id = c.get("id").and_then(Value::as_str).unwrap_or_default();
                return Ok(self.remove(id, false, w));
            }
            _ => {}
        }
        let id = c.get("id").and_then(Value::as_str).unwrap_or_default();
        // (stood up where it lies, its parts' poses faded to its clip's)
        if let Some(st) = c.get("stand") {
            return Ok(self.stand_up(id, st, tick, w));
        }
        // (made again from its spec, standing where told)
        if let Some(r) = c.get("revive") {
            let Some(ai) = self.index_of(id) else { return Ok(0) };
            let Some(position) = vec_of::<3>(r.get("position")) else { return Ok(0) };
            let mut spec = self.list[ai].made.clone();
            if let Some(o) = spec.as_object_mut() {
                o.remove("path");
                o.remove("from");
                o.insert("position".into(), Value::from(position.to_vec()));
                if let Some(y) = r.get("yaw").filter(|y| !y.is_null()) {
                    o.insert("yaw".into(), y.clone());
                }
                if let Some(k) = r.get("clip").filter(|k| !k.is_null()) {
                    o.insert("clip".into(), k.clone());
                }
            }
            self.respawn(ai, spec, tick, w);
            return Ok(1);
        }
        let Some(ai) = self.index_of(id) else { return Ok(0) };
        let severs: Vec<String> = match c.get("sever") {
            None => Vec::new(),
            Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
            Some(v) => v.as_str().map(|s| vec![s.to_string()]).unwrap_or_default(),
        };
        let sever_after = truthy(c.get("ragdoll")) && !self.list[ai].ragdoll;
        if let Some(t) = c.get("tone") {
            self.tone_of(ai, t)?;
        }
        if !sever_after {
            for name in &severs {
                self.sever(ai, name, tick, w)?;
            }
        }
        if self.list[ai].ragdoll {
            return Ok(if c.get("tone").is_some() || c.get("sever").is_some() { 1 } else { 0 });
        }
        let a = &mut self.list[ai];
        if let Some(k) = c.get("maxSlope") {
            a.max_slope = match k {
                Value::Null => None,
                _ => Some(max_slope_of(&a.id, k)?),
            };
            if let Some(m) = a.made.as_object_mut() {
                match a.max_slope {
                    Some(d) => m.insert("maxSlope".into(), serde_json::json!(d)),
                    None => m.remove("maxSlope"),
                };
            }
        }
        a.moves.take(&a.id, c)?;
        if let Some(m) = a.made.as_object_mut() {
            for key in MOVE_LIMITS {
                match c.get(key) {
                    Some(Value::Null) => drop(m.remove(key)),
                    Some(v) => drop(m.insert(key.into(), v.clone())),
                    None => {}
                }
            }
        }
        if let Some(on) = c.get("footing") {
            let on = on == &Value::Bool(true);
            a.set_footing(on);
            if let Some(m) = a.made.as_object_mut() {
                m.insert("footing".into(), Value::Bool(on));
            }
        }
        if let Some(r) = finite(c.get("rise")) {
            a.rise = r.clamp(-1.0, 1.0);
        }
        if let Some(k) = c.get("capsule") {
            if k.is_null() {
                a.capsule = None;
                if let Some(m) = a.made.as_object_mut() {
                    m.remove("capsule");
                }
            } else {
                let prev_r = a.capsule.map_or(0.22, |x| x[1]);
                let cap = capsule_of(&a.id, k, prev_r)?;
                a.capsule = Some(cap);
                if let Some(m) = a.made.as_object_mut() {
                    m.insert("capsule".into(), serde_json::json!({ "height": cap[0], "radius": cap[1] }));
                }
            }
            if a.body.is_some() {
                Self::body_of(a, w.statics, w.physics);
            }
        }
        // (carried by a player's walking character: on a server, a client binds an actor to its own character only, `""` from it its
        // own; the server's rules and a local game, to any)
        if let Some(p) = c.get("player") {
            if p.is_null() {
                a.carrier = None;
            } else {
                let by = self.command_player.as_deref();
                let who = match (p.as_str(), by) {
                    (Some(""), Some(b)) => Some(b),
                    (s, _) => s,
                };
                match who {
                    Some(who) if by.is_none_or(|b| b == who) => a.carrier = Some(who.to_string()),
                    _ => return Err(format!("Actor {}: carried only by the character of the one who asks", a.id)),
                }
            }
        }
        if let Some(h) = c.get("heading") {
            a.heading = match h.as_f64().filter(|x| x.is_finite()) {
                Some(x) => js_mod360(x),
                None => f64::NAN,
            };
        }
        if let Some(aim) = c.get("aim") {
            Self::aim_at(a, aim)?;
        }
        if truthy(c.get("jump")) {
            a.jump = true;
        }
        if let Some(clip) = c.get("clip") {
            let name = clip.as_str().unwrap_or_default();
            let k = a.clip_index(name).ok_or_else(|| format!("Actor {}: unknown clip {name}", a.id))?;
            let fade = finite(c.get("fade")).unwrap_or(0.25).max(0.0);
            if k != a.clip || c.get("then").is_some() {
                a.from = a.clip as i32;
                a.from_time = a.time;
                a.clip = k;
                a.time = 0.0;
                a.fade = fade;
                a.fade_left = fade;
            }
            let next = match c.get("then") {
                Some(t) => {
                    let name = t.as_str().unwrap_or_default();
                    a.clip_index(name).ok_or_else(|| format!("Actor {}: unknown clip {name}", a.id))? as i32
                }
                None => -1,
            };
            a.then = next;
            a.then_fade = fade;
        }
        if let Some(s) = finite(c.get("speed")) {
            a.speed = s;
        }
        if let Some(f) = finite(c.get("face")) {
            a.face = js_mod360(f);
        }
        let path = c.get("path");
        if path.is_some_and(|p| p.is_array()) {
            a.face = f64::NAN;
        }
        if let Some(p) = path {
            a.path = p.as_array().map(|g| {
                g.iter()
                    .filter_map(|x| {
                        let x = x.as_array()?;
                        Some([x.first()?.as_f64()?, x.last()?.as_f64()?])
                    })
                    .collect()
            });
            if let Some(pace) = c.get("pace").and_then(Value::as_f64) {
                a.pace = Some(pace);
            }
            a.leg = 0;
        }
        let stop = |a: &mut ModelActor| {
            if let Some(b) = a.body.as_mut() {
                b.state.input = WalkerInput { move_xz: [0.0, 0.0], speed: 0.0, jump: false, seq: None, step: None };
            }
        };
        if path.is_some_and(Value::is_null) {
            stop(a);
        }
        let mv = c.get("move");
        if mv.is_some() || path.is_some() {
            a.mv = vec_of::<2>(mv);
            if a.mv.is_some() {
                a.face = f64::NAN;
                let natural = a.data.skeleton.as_ref().and_then(|s| s.clips.get(a.clip)).and_then(|x| x.pace);
                let or = |x: f64| (x != 0.0 && !x.is_nan()).then_some(x);
                a.move_pace = c.get("pace").and_then(Value::as_f64).unwrap_or_else(|| or(a.move_pace).or(natural.and_then(or)).unwrap_or(WALK_SPEED));
            } else if mv.is_some_and(Value::is_null) && !truthy(path) {
                stop(a);
            }
        }
        if truthy(c.get("ragdoll")) {
            // (from its clip's pose at a time: its parts put there first)
            if let Some(pose) = c.get("pose") {
                let name = pose.get("clip").and_then(Value::as_str).unwrap_or_default();
                let k = a.clip_index(name).ok_or_else(|| format!("Actor {}: unknown clip {name}", a.id))?;
                a.clip = k;
                a.time = finite(pose.get("time")).unwrap_or(0.0);
                a.fade_left = 0.0;
                a.from = -1;
                a.poses = a.poses_now(tick);
                for (i, &o) in a.parts.iter().enumerate() {
                    if let Some(x) = w.objects.get_mut(o) {
                        place(x, a.poses[i]);
                    }
                    if let Some(d) = a.drives[i].as_mut() {
                        d.pose = a.poses[i];
                    }
                }
            }
            let impulse = vec_of::<3>(c.get("impulse")).unwrap_or([0.0; 3]);
            self.ragdoll(ai, impulse, w);
            if sever_after {
                if let Some(t) = c.get("tone") {
                    self.tone_of(ai, t)?;
                }
                for name in &severs {
                    self.sever(ai, name, tick, w)?;
                }
            }
        }
        Ok(1)
    }

    /// An actor taken away and made again from `spec` (`remove` then `spawn`, its parts the same objects): its body, its joints and its
    /// parts' bodies gone, its parts' volumes as made, kinematic and carried again; last in the list, as a spawned actor is.
    fn respawn(&mut self, ai: usize, spec: Value, tick: u64, w: &mut ActorWorld) {
        let mut a = self.list.remove(ai);
        Self::drop_body(&mut a, w.physics);
        let prefix = format!("{}:", a.id);
        let gone: Vec<String> = self.joints.iter().filter(|j| j.id.starts_with(&prefix)).map(|j| j.id.clone()).collect();
        for id in gone {
            self.remove_joint(&id);
        }
        for (k, &o) in a.parts.iter().enumerate() {
            if let Some(x) = w.objects.get_mut(o) {
                if let Some(h) = x.body.take() {
                    w.physics.remove_body(h);
                }
                x.volume = Arc::clone(&a.originals[k]);
                x.revision = x.revision.wrapping_add(1);
                x.removed.clear();
                x.velocity = DVec3::ZERO;
                x.angular_velocity = DVec3::ZERO;
            }
        }
        self.rebuild_part_of();
        self.seen = None;
        if !self.extra_remove(&a.id) {
            self.gone_insert(&a.id);
        }
        self.removed.push(a.id.clone());
        let ragdoll = a.model_ragdoll.take();
        self.add(&spec, Arc::clone(&a.data), a.parts.clone(), ragdoll.as_ref(), tick, w.objects, w.physics, w.palette);
        self.extra_set(a.id, spec.clone());
        self.spawned.push(spec);
    }

    /// `stand` (`standUp`): a limp actor up again where it lies, on the ground under its hips (a ray down from 0.3 m over them, 3 m at
    /// most; else 0.9 m under them), its heading its hips' or the one given, its clip the one given or its first; made again, its parts'
    /// poses faded from those it lay in over `blend` s (0.6 by default).
    fn stand_up(&mut self, id: &str, st: &Value, tick: u64, w: &mut ActorWorld) -> u32 {
        let Some(ai) = self.index_of(id) else { return 0 };
        let a = &self.list[ai];
        let root = a.parents.iter().position(|&p| p < 0).unwrap_or(0);
        let Some(hips) = w.objects.get(a.parts[root]) else { return 0 };
        let d = hips.volume.dims;
        let c = hips.position + hips.rotation * (DVec3::new(d.x as f64, d.y as f64, d.z as f64) * 0.005);
        let mut cursor = w.statics.cursor();
        let from = c + DVec3::new(0.0, 0.3, 0.0);
        let (lo, hi) = (from - DVec3::new(0.5, 3.0, 0.5), from + DVec3::new(0.5, 0.0, 0.5));
        cursor.prepare(lo, hi, true, |_| false, true);
        let feet = match cursor.ray(from, DVec3::NEG_Y, 3.0, false) {
            Some(h) => from - DVec3::new(0.0, h.t, 0.0),
            None => c - DVec3::new(0.0, 0.9, 0.0),
        };
        let f = hips.rotation * DVec3::Z;
        let yaw = st.get("yaw").and_then(Value::as_f64).unwrap_or((((f.x.atan2(f.z) / DEG) % 360.0) + 360.0) % 360.0);
        let mut poses = Vec::with_capacity(7 * a.parts.len());
        for &o in &a.parts {
            let (p, q) = w.objects.get(o).map_or(IDENTITY, pose_of);
            poses.extend_from_slice(&p);
            poses.extend_from_slice(&q);
        }
        let blend = st.get("blend").and_then(Value::as_f64).unwrap_or(0.6).max(0.0);
        let mut spec = a.made.clone();
        if let Some(o) = spec.as_object_mut() {
            o.remove("path");
            o.remove("from");
            o.insert("position".into(), Value::from(feet.to_array().to_vec()));
            o.insert("yaw".into(), Value::from(yaw));
            if let Some(k) = st.get("clip").filter(|k| !k.is_null()) {
                o.insert("clip".into(), k.clone());
            }
            if blend > 0.0 {
                o.insert("from".into(), serde_json::json!({ "poses": poses, "tick": tick, "blend": blend }));
            }
        }
        self.respawn(ai, spec, tick, w);
        1
    }

    /// Its aim (degrees) over the bones asked or its spine, neck and head; null drops it (`aimAt`).
    fn aim_at(a: &mut ModelActor, aim: &Value) -> Result<(), String> {
        if aim.is_null() {
            a.aim = None;
            return Ok(());
        }
        let bad = || format!("Actor {}: aim {{ yaw, pitch, bones }} in degrees expected", a.id);
        if !aim.is_object() {
            return Err(bad());
        }
        let num = |k: &str| match aim.get(k) {
            None => Ok(None),
            Some(v) => v.as_f64().filter(|x| x.is_finite()).map(Some).ok_or_else(bad),
        };
        let (yaw, pitch) = (num("yaw")?, num("pitch")?);
        let Some(s) = a.skeleton.clone() else { return Ok(()) };
        if a.poser.is_none() {
            return Ok(());
        }
        let names: Option<Vec<String>> = aim.get("bones").and_then(Value::as_array).map(|b| b.iter().filter_map(|x| x.as_str().map(str::to_string)).collect());
        for n in names.iter().flatten() {
            if !s.bones.iter().any(|b| bare(&b.name) == n) {
                return Err(format!("Actor {}: unknown bone {n}", a.id));
            }
        }
        a.aim_mask(names);
        a.aim = Some([yaw.unwrap_or(0.0), pitch.unwrap_or(0.0)]);
        Ok(())
    }

    /// `tone` (`toneOf`): its joints' stiffness and damping, every joint's and some by part, kept in its spec and given now to the
    /// joints it has; `follow` its clip's pose as their targets; `upright` a pull of a part's up to the world's.
    fn tone_of(&mut self, ai: usize, t: &Value) -> Result<(), String> {
        let a = &mut self.list[ai];
        let ok = |v: Option<&Value>| v.is_none_or(|x| x.as_f64().is_some_and(|x| x.is_finite() && x >= 0.0));
        if !t.is_object() || !ok(t.get("stiffness")) || !ok(t.get("damping")) {
            return Err(format!("Actor {}: tone {{ stiffness, damping, bones }} positive expected", a.id));
        }
        let bones = t.get("bones").and_then(Value::as_object);
        for (name, j) in bones.into_iter().flatten() {
            if a.part_index(name).is_none() {
                return Err(format!("Actor {}: unknown part {name}", a.id));
            }
            if !ok(j.get("stiffness")) || !ok(j.get("damping")) {
                return Err(format!("Actor {}: tone.bones.{name} {{ stiffness, damping }} positive expected", a.id));
            }
            let rot_bad = j.get("rotation").is_some_and(|r| !r.is_null() && vec_of::<4>(Some(r)).is_none());
            if rot_bad || (j.get("angles").is_some() && vec_of::<3>(j.get("angles")).is_none()) || (j.get("angle").is_some() && finite(j.get("angle")).is_none()) {
                return Err(format!("Actor {}: tone.bones.{name}: rotation [x, y, z, w], angles [x, y, z] or angle in degrees", a.id));
            }
        }
        let follow = t.get("follow");
        if let Some(f) = follow.and_then(Value::as_str) {
            if a.clip_index(f).is_none() {
                return Err(format!("Actor {}: tone.follow, unknown clip {f}", a.id));
            }
        }
        if let Some(u) = t.get("upright").filter(|u| !u.is_null()) {
            let stiff = u.get("stiffness").and_then(Value::as_f64);
            let part = u.get("part").and_then(Value::as_str);
            if !stiff.is_some_and(|k| k.is_finite() && k >= 0.0) || !ok(u.get("damping")) || part.is_some_and(|p| a.part_index(p).is_none()) {
                return Err(format!("Actor {}: tone.upright {{ part, stiffness, damping }} expected", a.id));
            }
        }
        if let Some(g) = t.get("ground") {
            a.ground = Some(g.as_bool().ok_or_else(|| format!("Actor {}: tone.ground true or false", a.id))?);
        }
        if let Some(f) = follow {
            a.follow = match f {
                Value::Null | Value::Bool(false) => -1,
                Value::Bool(true) => a.clip as i32,
                Value::String(s) => a.clip_index(s).map_or(-1, |k| k as i32),
                _ => a.follow,
            };
        }
        if let Some(u) = t.get("upright") {
            a.upright = if u.is_null() {
                None
            } else {
                let stiffness = u.get("stiffness").and_then(Value::as_f64).unwrap_or(0.0);
                let root = a.parents.iter().position(|&p| p < 0);
                let part = match u.get("part").and_then(Value::as_str) {
                    Some(p) => a.part_index(p).unwrap_or(0),
                    None => root.unwrap_or(0),
                };
                Some(Upright { part, stiffness, damping: u.get("damping").and_then(Value::as_f64).unwrap_or(2.0 * stiffness.sqrt()) })
            };
        }
        let r = &mut a.limp_spec;
        if let Some(k) = t.get("stiffness").and_then(Value::as_f64) {
            r.all.stiffness = Some(k);
        }
        if let Some(c) = t.get("damping").and_then(Value::as_f64) {
            r.all.damping = Some(c);
        }
        for (name, j) in bones.into_iter().flatten() {
            let e = match r.bones.iter().position(|(n, _)| n == name) {
                Some(i) => &mut r.bones[i].1,
                None => {
                    r.bones.push((name.clone(), RagdollJoint::default()));
                    &mut r.bones.last_mut().unwrap().1
                }
            };
            if let Some(k) = j.get("stiffness").and_then(Value::as_f64) {
                e.stiffness = Some(k);
            }
            if let Some(c) = j.get("damping").and_then(Value::as_f64) {
                e.damping = Some(c);
            }
        }
        if !a.ragdoll && !a.limp.iter().any(|&l| l) {
            a.aligned = a.limp_spec.aligned();
        }
        // (its clip no longer followed: its targets dropped first, those of the bones named here set after)
        let prefix = format!("{}:", a.id);
        if matches!(follow, Some(Value::Null) | Some(Value::Bool(false))) {
            for k in 0..a.parts.len() {
                let id = format!("{prefix}{k}");
                if let Some(j) = self.joints.iter_mut().find(|j| j.id == id) {
                    j.set_motor(None, None, Some(None));
                }
            }
        }
        let a = &self.list[ai];
        for k in 0..a.parts.len() {
            let id = format!("{prefix}{k}");
            let Some(j) = self.joints.iter_mut().find(|j| j.id == id) else { continue };
            let name = &a.data.parts[k].name;
            let own = a.limp_spec.bone(name);
            let r = &a.limp_spec.all;
            let aim = bones.and_then(|b| b.get(name));
            let target = aim.and_then(|x| {
                let rot = x.get("rotation");
                if rot.is_some_and(Value::is_null) {
                    return Some(None);
                }
                if let Some(rest) = vec_of::<4>(rot).or_else(|| vec_of::<3>(x.get("angles")).map(angles_q)) {
                    return Some(Some(j.from_rest(rest)));
                }
                // (a hinge's angle: none for a ball joint)
                let deg = x.get("angle").and_then(Value::as_f64)?;
                j.hinge.map(|h| Some(axis_angle(h, deg * DEG)))
            });
            let stiffness = own.and_then(|o| o.stiffness).or(r.stiffness).unwrap_or(0.0);
            let damping = own.and_then(|o| o.damping).or(r.damping).unwrap_or(0.0);
            j.set_motor(Some(stiffness), Some(damping), target);
        }
        Ok(())
    }

    /// `sever` (`sever`): the joint between part `name` and its parent cut: animated, its subtree goes limp (the whole actor past
    /// `WHOLE_SHARE` of its cells); limp, the joint is dropped. Told as a limb severed.
    fn sever(&mut self, ai: usize, name: &str, tick: u64, w: &mut ActorWorld) -> Result<(), String> {
        let a = &mut self.list[ai];
        let k = a.part_index(name).ok_or_else(|| format!("Actor {}: unknown part {name}", a.id))?;
        let up = a.parents[k];
        if up < 0 || a.cut[k] {
            return Ok(());
        }
        let up = up as usize;
        a.cut[k] = true;
        let name_of = |a: &ModelActor, c: usize| w.objects.get(a.parts[c]).map_or_else(String::new, |o| o.name.clone());
        if a.ragdoll || (a.limp[k] && a.limp[up]) {
            let subtree = a.subtree(k, false);
            let e = Severed { tick, part: name_of(a, k), parts: subtree.iter().map(|&c| name_of(a, c)).collect(), whole: false };
            a.severed.push(e);
            let id = format!("{}:{k}", a.id);
            self.remove_joint(&id);
            return Ok(());
        }
        let subtree = a.subtree(k, true);
        let total = a.data.parts.iter().map(|p| p.count).sum::<u64>().max(1) as f64;
        let whole = subtree.iter().map(|&c| a.data.parts[c].count).sum::<u64>() as f64 >= WHOLE_SHARE * total;
        let parts = if whole { (0..a.parts.len()).filter(|&c| !a.limp[c]).map(|c| name_of(a, c)).collect() } else { subtree.iter().map(|&c| name_of(a, c)).collect() };
        a.severed.push(Severed { tick, part: name_of(a, k), parts, whole });
        if whole {
            self.ragdoll(ai, [0.0; 3], w);
        } else {
            self.limpen(ai, &subtree, [0.0; 3], w);
        }
        Ok(())
    }

    /// Limp (`ragdoll`): each part a rigid object leaving with the speed it had, its body (the walker) taken away, the impulse shared by
    /// the parts as their masses.
    pub fn ragdoll(&mut self, ai: usize, impulse: [f64; 3], w: &mut ActorWorld) {
        let a = &mut self.list[ai];
        a.ragdoll = true;
        a.carrier = None;
        Self::drop_body(a, w.physics);
        let list: Vec<usize> = (0..a.parts.len()).filter(|&k| !a.limp[k]).collect();
        self.limpen(ai, &list, impulse, w);
        let a = &mut self.list[ai];
        a.revisions = a.parts.iter().map(|&o| w.objects.get(o).map_or(0, |x| x.revision)).collect();
    }

    /// Parts `list` go limp (`limpen`): each a rigid object leaving with its drive's speed and a share of `impulse`, a ball joint at its
    /// bone's head with its parent part when that one is limp too and their joint was not cut, and with its children already limp.
    fn limpen(&mut self, ai: usize, list: &[usize], impulse: [f64; 3], w: &mut ActorWorld) {
        let a = &mut self.list[ai];
        let mass = list.iter().map(|&k| w.objects.get(a.parts[k]).map_or(0.0, |o| o.mass)).fold(0.0, |t, m| t + m);
        let mass = if mass == 0.0 || mass.is_nan() { 1.0 } else { mass };
        let share = mul3(impulse, 1.0 / mass);
        for &k in list {
            let d = a.drives[k].take();
            if let Some(o) = w.objects.get_mut(a.parts[k]) {
                o.velocity = DVec3::from_array(add3(d.as_ref().map_or([0.0; 3], |d| d.velocity), share));
                o.angular_velocity = DVec3::from_array(d.as_ref().map_or([0.0; 3], |d| d.spin));
                o.mode = Mode::Rigid;
            }
            a.limp[k] = true;
        }
        let mut made = Vec::new();
        for k in 0..a.parts.len() {
            let up = a.parents[k];
            if up < 0 {
                continue;
            }
            let up = up as usize;
            if a.cut[k] || !a.limp[k] || !a.limp[up] || (!list.contains(&k) && !list.contains(&up)) {
                continue;
            }
            let j = &a.joints;
            if !j.pivots[3 * k].is_finite() {
                continue;
            }
            let c = a.data.cell;
            let pivot = [(j.pivots[3 * k] + 0.0) * c, (j.pivots[3 * k + 1] + 0.0) * c, (j.pivots[3 * k + 2] + 0.0) * c];
            made.push((format!("{}:{k}", a.id), a.parts[up], a.parts[k], pivot, k));
        }
        for (id, pa, pb, pivot, k) in made {
            let ball = self.ball_of(ai, k);
            self.add_joint(id, pa, pb, pivot, ball, w.objects);
        }
    }

    /// Part k's ball joint as its ragdoll's spec makes it (`ballOf`): its stops and tone, its zero the model's rest pose; nothing
    /// without a spec.
    fn ball_of(&self, ai: usize, k: usize) -> (Option<Vec<f64>>, Option<[f64; 2]>, bool, Option<[f64; 3]>) {
        let a = &self.list[ai];
        if !a.aligned {
            return (None, None, false, None);
        }
        let r = &a.limp_spec;
        let own = r.bone(&a.data.parts[k].name).cloned().unwrap_or_default();
        let stops = stops_of(own.stops.as_ref().or(r.all.stops.as_ref()), own.hinge.is_some());
        let stiffness = own.stiffness.or(r.all.stiffness).unwrap_or(0.0);
        let damping = own.damping.or(r.all.damping).unwrap_or(0.0);
        let stops = match (own.hinge, stops) {
            (Some(_), Some(s)) if s.len() == 6 => Some(vec![s[0], s[1]]),
            (_, s) => s,
        };
        let tone = (stiffness > 0.0 || damping > 0.0).then_some([stiffness, damping]);
        (stops, tone, true, own.hinge)
    }

    /// A joint added (`Machines.addJoint`, replacing one of the same id): its objects' poses now its rest.
    fn add_joint(&mut self, id: String, a: ObjectId, b: ObjectId, pivot: [f64; 3], ball: (Option<Vec<f64>>, Option<[f64; 2]>, bool, Option<[f64; 3]>), objects: &SlotMap<ObjectId, VoxelObject>) {
        self.remove_joint(&id);
        let (Some(oa), Some(ob)) = (objects.get(a), objects.get(b)) else { return };
        let (stops, tone_spec, aligned, hinge) = ball;
        self.joints.push(ActorJoint {
            id,
            a,
            b,
            pivot,
            stops,
            tone: tone_spec.map(|t| [Some(t[0]), Some(t[1])]),
            tone_revision: tone_spec.map(|_| 0),
            tone_spec,
            aligned,
            hinge,
            rest_a: pose_of(oa),
            rest_b: pose_of(ob),
            aim: None,
            built: None,
        });
    }

    /// A joint taken away (a limb torn off): the world drops its Rapier joint at its next step.
    pub fn remove_joint(&mut self, id: &str) -> bool {
        let Some(i) = self.joints.iter().position(|j| j.id == id) else { return false };
        let j = self.joints.remove(i);
        if let Some(b) = j.built {
            self.dropped.push(b);
        }
        true
    }

    /// Its clip played on while limp (`followClip`): each joint's target its part's turn against its parent in the clip's pose.
    fn follow_clip(&mut self, ai: usize, dt: f64, tick: u64) {
        let a = &mut self.list[ai];
        if a.skeleton.is_none() {
            return;
        }
        a.time += dt * a.speed;
        let poses = a.poses_with(a.follow as usize, a.time, -1, 0.0, 1.0, a.p, a.yaw, a.aim, tick as f64, false);
        for k in 0..a.parts.len() {
            let up = a.parents[k];
            if up < 0 {
                continue;
            }
            let id = format!("{}:{k}", a.id);
            let Some(j) = self.joints.iter_mut().find(|j| j.id == id) else { continue };
            let (qa, qb) = (poses[up as usize].1, poses[k].1);
            if j.aim.is_none() {
                j.tone_revision = Some(j.tone_revision.unwrap_or(0) + 1);
            }
            j.aim = Some(clamp_aim(j.stops.as_deref(), j.hinge, j.from_rest(mul_q(inv_q(qa), qb))));
        }
    }

    /// The parts whose volume changed since the last look (their revisions moved).
    fn changed(a: &mut ModelActor, objects: &SlotMap<ObjectId, VoxelObject>) -> Vec<usize> {
        let mut out = Vec::new();
        for k in 0..a.parts.len() {
            let r = objects.get(a.parts[k]).map_or(0, |o| o.revision);
            if r != a.revisions[k] {
                a.revisions[k] = r;
                out.push(k);
            }
        }
        out
    }

    /// A limp actor's joints (`checkJoints`): one whose pivot has no matter of its part nor of its parent within 2 cm is dropped.
    fn check_joints(&mut self, ai: usize, objects: &SlotMap<ObjectId, VoxelObject>) {
        let changed = Self::changed(&mut self.list[ai], objects);
        if !changed.is_empty() {
            self.drop_torn(ai, &changed, objects);
        }
    }

    /// The joints between limp parts touching parts `changed` (`dropTorn`): dropped where the matter around their pivot is gone.
    fn drop_torn(&mut self, ai: usize, changed: &[usize], objects: &SlotMap<ObjectId, VoxelObject>) {
        let a = &self.list[ai];
        let mut gone = Vec::new();
        for &k in changed {
            let mut pairs = vec![(k, a.parents[k])];
            pairs.extend(a.parents.iter().enumerate().filter(|&(_, &p)| p == k as i32).map(|(c, _)| (c, k as i32)));
            for (part, other) in pairs {
                if other < 0 {
                    continue;
                }
                let id = format!("{}:{part}", a.id);
                let Some(j) = self.joints.iter().find(|j| j.id == id) else { continue };
                let (Some(up), Some(me)) = (objects.get(a.parts[other as usize]), objects.get(a.parts[part])) else { continue };
                let pivot = add3(up.position.to_array(), rotate(j.pivot, [up.rotation.x, up.rotation.y, up.rotation.z, up.rotation.w]));
                if !near_point(me, pivot) || !near_point(up, pivot) {
                    gone.push(id);
                }
            }
        }
        for id in gone {
            self.remove_joint(&id);
        }
    }

    /// An animated actor's joints after its parts changed (`checkCuts`): a joint whose pivot has no matter of its part or of its parent
    /// part within the reach both had in the model is cut, the subtree under it goes limp (the whole actor past `WHOLE_SHARE` of its
    /// cells); a piece cut off the parent part that holds the pivot is joined to the subtree there.
    fn check_cuts(&mut self, ai: usize, tick: u64, w: &mut ActorWorld) {
        let changed = Self::changed(&mut self.list[ai], w.objects);
        if changed.is_empty() {
            return;
        }
        if self.list[ai].limp.iter().any(|&l| l) {
            self.drop_torn(ai, &changed, w.objects);
        }
        let n = self.list[ai].parts.len();
        for k in 0..n {
            let a = &self.list[ai];
            let up = a.parents[k];
            let r = a.joints.reach[k];
            if up < 0 || r < 0 || a.cut[k] || a.limp[k] || a.limp[up as usize] || (!changed.contains(&k) && !changed.contains(&(up as usize))) {
                continue;
            }
            let up = up as usize;
            let j = &a.joints;
            let mine = w.objects.get(a.parts[k]).is_some_and(|o| near_volume(&o.volume, j.heads[3 * k], j.heads[3 * k + 1], j.heads[3 * k + 2], r as i32));
            let theirs = w.objects.get(a.parts[up]).is_some_and(|o| near_volume(&o.volume, j.pivots[3 * k], j.pivots[3 * k + 1], j.pivots[3 * k + 2], r as i32));
            if mine && theirs {
                continue;
            }
            let subtree = a.subtree(k, true);
            let total = a.data.parts.iter().map(|p| p.count).sum::<u64>().max(1) as f64;
            let whole = subtree.iter().map(|&c| a.data.parts[c].count).sum::<u64>() as f64 >= WHOLE_SHARE * total;
            let name_of = |c: usize| w.objects.get(a.parts[c]).map_or_else(String::new, |o| o.name.clone());
            let parts = if whole { (0..n).filter(|&c| !a.limp[c]).map(name_of).collect() } else { subtree.iter().map(|&c| name_of(c)).collect() };
            let e = Severed { tick, part: name_of(k), parts, whole };
            let a = &mut self.list[ai];
            a.cut[k] = true;
            a.severed.push(e);
            if whole {
                self.ragdoll(ai, [0.0; 3], w);
                return;
            }
            self.limpen(ai, &subtree, [0.0; 3], w);
            if mine && !theirs {
                self.stump(ai, k, tick, w.objects);
            }
        }
    }

    /// A piece cut off part k's parent part in the last second holding the pivot of k's joint: joined to k there (`stump`).
    fn stump(&mut self, ai: usize, k: usize, tick: u64, objects: &SlotMap<ObjectId, VoxelObject>) {
        let a = &self.list[ai];
        let up = a.parts[a.parents[k] as usize];
        let (v, r) = (&a.joints.pivots, a.joints.reach[k] as i32);
        for p in &self.pieces {
            if p.parent != up || p.born + 60 < tick {
                continue;
            }
            let Some(f) = objects.get(p.object) else { continue };
            if f.mode != Mode::Rigid {
                continue;
            }
            let (x, y, z) = (v[3 * k] + 0.0 - p.cut_at[0] as f64, v[3 * k + 1] + 0.0 - p.cut_at[1] as f64, v[3 * k + 2] + 0.0 - p.cut_at[2] as f64);
            if !near_volume(&f.volume, x, y, z, r) {
                continue;
            }
            let c = a.data.cell;
            let (id, fb, pb) = (format!("{}:{k}:stump", a.id), p.object, a.parts[k]);
            let ball = self.ball_of(ai, k);
            self.add_joint(id, fb, pb, [x * c, y * c, z * c], ball, objects);
            return;
        }
    }

    /// The nearest matter of an actor's part along a ray (`pick`, accepting the actors' parts only), within `max`.
    pub fn pick(&self, objects: &SlotMap<ObjectId, VoxelObject>, ro: [f64; 3], rd: [f64; 3], max: f64) -> Option<PartPick> {
        self.pick_past(objects, ro, rd, max, &[])
    }

    /// [`Self::pick`] past the actors of these ids.
    pub fn pick_past(&self, objects: &SlotMap<ObjectId, VoxelObject>, ro: [f64; 3], rd: [f64; 3], max: f64, ignore: &[&str]) -> Option<PartPick> {
        let mut best: Option<PartPick> = None;
        for (ai, a) in self.list.iter().enumerate().filter(|(_, a)| !ignore.contains(&a.id.as_str())) {
            for (k, &oid) in a.parts.iter().enumerate() {
                let Some(o) = objects.get(oid) else { continue };
                let p = o.position.to_array();
                let d = o.volume.dims;
                let (dx, dy, dz) = (p[0] - ro[0], p[1] - ro[1], p[2] - ro[2]);
                let reach = max + 0.01 * ((d.x * d.x + d.y * d.y + d.z * d.z) as f64).sqrt();
                if dx * dx + dy * dy + dz * dz > reach * reach || o.volume.solid_count == 0 {
                    continue;
                }
                let q = [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w];
                let (lo, hi) = transformed_bounds([d.x as f64 * 0.01, d.y as f64 * 0.01, d.z as f64 * 0.01], p, q);
                let Some(range) = ray_box(ro, rd, lo, hi) else { continue };
                let iq = inv_q(q);
                let local_ro = rotate(sub3(ro, p), iq);
                let local_rd = rotate(rd, iq);
                let mut t = range[0] + 0.00001;
                while t <= range[1].min(best.as_ref().map_or(max, |b| b.t)) {
                    let lp = add3(local_ro, mul3(local_rd, t));
                    let v = lp.map(|n| (n * 100.0).floor() as i32);
                    let m = o.volume.get(v[0], v[1], v[2]);
                    if m != 0 {
                        let point = add3(ro, mul3(rd, t));
                        let local = rotate(sub3(point, p), iq);
                        let voxel = local.map(|n| (n * 100.0).floor() as i32);
                        let at = o.volume.get(voxel[0], voxel[1], voxel[2]);
                        if at != 0 {
                            best = Some(PartPick { object: oid, actor: ai, part: k, t, point, local, voxel, material: at });
                        }
                        break;
                    }
                    let present = v.iter().all(|&c| c >= 0) && o.volume.has_brick(tp_voxel::BrickKey::new((v[0] >> 4) as u32, (v[1] >> 4) as u32, (v[2] >> 4) as u32));
                    let step = if present { 0.01 } else { 0.16 };
                    let mut advance = f64::INFINITY;
                    for a in 0..3 {
                        if local_rd[a].abs() < 1e-9 {
                            continue;
                        }
                        let boundary = ((lp[a] / step).floor() + if local_rd[a] > 0.0 { 1.0 } else { 0.0 }) * step;
                        advance = advance.min((boundary - lp[a]) / local_rd[a]);
                    }
                    t += advance.max(0.000001) + 0.00001;
                }
            }
        }
        best
    }
}

/// Transform a world point into a pose's local frame (`rotate(sub(point, p), inv_q(q))`).
pub(crate) fn to_local_pose(point: [f64; 3], (p, q): Pose) -> [f64; 3] {
    rotate(sub3(point, p), inv_q(q))
}

/// `math.ts:transformedBounds` of the box [0, hi) at a pose.
pub(crate) fn transformed_bounds(hi: [f64; 3], pos: [f64; 3], q: [f64; 4]) -> ([f64; 3], [f64; 3]) {
    let (qx, qy, qz, qw) = (q[0], q[1], q[2], q[3]);
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for c in 0..8 {
        let x = if c & 1 != 0 { hi[0] } else { 0.0 };
        let y = if c & 2 != 0 { hi[1] } else { 0.0 };
        let z = if c & 4 != 0 { hi[2] } else { 0.0 };
        let (tx, ty, tz) = (2.0 * (qy * z - qz * y), 2.0 * (qz * x - qx * z), 2.0 * (qx * y - qy * x));
        let p = [pos[0] + (x + qw * tx + qy * tz - qz * ty), pos[1] + (y + qw * ty + qz * tx - qx * tz), pos[2] + (z + qw * tz + qx * ty - qy * tx)];
        for a in 0..3 {
            if p[a] < min[a] {
                min[a] = p[a];
            }
            if p[a] > max[a] {
                max[a] = p[a];
            }
        }
    }
    (min, max)
}

/// `math.ts:rayBox`.
fn ray_box(ro: [f64; 3], rd: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> Option<[f64; 2]> {
    let (mut near, mut far) = (0.0f64, f64::INFINITY);
    for a in 0..3 {
        if rd[a].abs() < 1e-9 {
            if ro[a] < lo[a] || ro[a] > hi[a] {
                return None;
            }
            continue;
        }
        let (mut t1, mut t2) = ((lo[a] - ro[a]) / rd[a], (hi[a] - ro[a]) / rd[a]);
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        near = near.max(t1);
        far = far.min(t2);
        if near > far {
            return None;
        }
    }
    Some([near, far])
}

#[cfg(test)]
mod eased {
    use super::Eased;

    /// The heights of a walker at a trot on broken rock (mm, a step each, as a game measured them): drawn several times steadier, never far from them.
    #[test]
    fn broken_rock_is_eased() {
        let told = [-205.0, -117.0, -77.0, -107.0, -67.0, -67.0, -127.0, -77.0, -77.0, -157.0, -67.0];
        let (mut e, mut walked, mut drawn) = (Eased::default(), Vec::new(), Vec::new());
        for k in 0..240 {
            let y = told[k % told.len()] * 1e-3;
            e.step(y, None);
            walked.push(y);
            drawn.push(y + e.over);
        }
        let shakes = |h: &[f64]| (h[40..].windows(3).map(|w| (w[2] - 2.0 * w[1] + w[0]).powi(2)).sum::<f64>() / (h.len() - 42) as f64).sqrt();
        let far = walked.iter().zip(&drawn).skip(40).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        println!("{:.1} mm a step a step walked, {:.1} drawn, {:.0} mm apart at most", 1e3 * shakes(&walked), 1e3 * shakes(&drawn), 1e3 * far);
        assert!(shakes(&drawn) < 0.2 * shakes(&walked) && far < 0.12);
    }

    /// A step of rock gone up in one step, its walker told in the air at once (mm, as a game measured it), and one gone down: eased. A jump and a fall: as they are.
    #[test]
    fn a_step_of_rock_is_eased_a_jump_is_not() {
        for (climbs, what) in [(0.29, "up"), (-0.12, "down")] {
            let (mut e, mut y, mut last, mut most) = (Eased::default(), 0.0, 0.0, 0.0f64);
            e.step(y, None);
            for k in 0..40 {
                let own = if (1..4).contains(&k) { -0.003 * k as f64 } else { 0.0 };
                y += own + if k == 0 { climbs } else { 0.0 };
                e.step(y, (k < 4).then_some(own));
                most = most.max((y + e.over - last).abs());
                last = y + e.over;
            }
            println!("{what} {climbs} m: {:.0} mm a step at most as drawn, {:.1} left", 1e3 * most, 1e3 * e.over);
            assert!(most < 0.3 * climbs.abs() + 0.005 && e.over.abs() < 0.012, "{what}: {most}, {}", e.over);
        }
        // (a jump at 4.6 m/s from broken ground, then its fall)
        let (mut e, mut y, mut vy) = (Eased::default(), 0.0, 4.6);
        e.step(y, None);
        for _ in 0..80 {
            vy -= 9.81 / 60.0;
            y += vy / 60.0;
            e.step(y, Some(vy / 60.0));
            assert!(e.over.abs() < 1e-9, "{} m from its walker in the air", e.over);
        }
    }
}

#[cfg(test)]
mod aim_tests {
    /// The bones an aim turns by default, however a skeleton numbers them.
    #[test]
    fn a_spine_numbered_after_a_stroke_is_turned_by_default() {
        for n in ["Spine", "spine2", "spine_01", "SPINE_03", "neck_01", "Head", "upperChest", "chest"] {
            assert!(super::aims_by_default(n), "{n}");
        }
        for n in ["spine_", "spine_a", "spineX", "neck_01_end", "upperarm_r", "hips"] {
            assert!(!super::aims_by_default(n), "{n}");
        }
    }
}
