//! A scene's actors made of models (`actors.ts:Actors`, its animated path, phases 24 and 29): each actor's parts the scene's KINEMATIC
//! objects `<actor>/<part>` (made by `tp_scene::models::resolve_models`), carried (no collider: its walking body is what touches the
//! world), posed at each step from its clip by the model's poser (`tp_scene::models::pose`). An actor with a path walks it at its
//! pace on a walker body (its root that body's feet), turned toward its way at most 360° a second; its clip's time runs at its pace
//! over the walk's (`WALK_SPEED`, or the clip's own pace when its walk was taken off). Its ragdoll, cuts, seats and commands are the
//! oracle's still to port: the procedural humanoid (`actors.rs`) keeps its own.

use std::sync::Arc;

use glam::{DQuat, DVec3};
use rustc_hash::FxHashMap;
use serde_json::Value;
use slotmap::SlotMap;
use tp_physics::{Character, ObjectId, PhysicsEngine, StaticMatter, WalkerInput, walk_step};
use tp_scene::models::ModelData;
use tp_scene::models::pose::{PartFrames, Poser, decode_skeleton, part_pose, yaw_q};
use tp_scene::SceneDescription;

use crate::actors::StaticWalkerQueries;
use crate::object::VoxelObject;

/// The pace a clip of an actor plays at its own rate (m/s): a path walked faster plays it faster.
pub const WALK_SPEED: f64 = 1.4;

/// An actor of the scene, made of a model.
pub struct ModelActor {
    pub id: String,
    pub data: Arc<ModelData>,
    poser: Option<Poser>,
    frames: PartFrames,
    /// Its parts' objects, in its model's parts' order.
    pub parts: Vec<ObjectId>,
    pub clip: usize,
    pub time: f64,
    pub speed: f64,
    /// Its root (its feet) and its heading (degrees about +y).
    pub p: [f64; 3],
    pub yaw: f64,
    path: Vec<[f64; 2]>,
    pace: f64,
    leg: usize,
    pub body: Option<Character>,
    skin_p: Vec<f64>,
    skin_q: Vec<f64>,
}

impl ModelActor {
    /// Its parts' poses now (`posesOf`): the poser's skin poses, each part placed by its root.
    fn poses(&mut self) -> Vec<([f64; 3], [f64; 4])> {
        let posed = match self.poser.as_mut() {
            Some(p) => {
                p.pose(self.clip, self.time, -1, 0.0, 1.0, self.data.scale, &mut self.skin_p, &mut self.skin_q);
                true
            }
            None => false,
        };
        let rq = yaw_q(self.yaw);
        (0..self.parts.len()).map(|k| part_pose(&self.frames, k, &rq, &self.p, &self.skin_p, &self.skin_q, posed)).collect()
    }
}

/// The scene's actors made of models.
pub struct ModelActors {
    pub list: Vec<ModelActor>,
    /// Whether a walking actor walks on a body (true: the world's walker, its root that body's feet); false, its path walked straight
    /// at its pace, as the oracle's world without physics walks it (its tests).
    pub bodies: bool,
}

impl Default for ModelActors {
    fn default() -> Self {
        Self { list: Vec::new(), bodies: true }
    }
}

fn place(o: &mut VoxelObject, (p, q): ([f64; 3], [f64; 4])) {
    o.position = DVec3::from_array(p);
    o.rotation = DQuat::from_xyzw(q[0], q[1], q[2], q[3]);
}

impl ModelActors {
    /// The scene's actors (`description.actors`), their parts found by id among the world's objects; their parts' bodies dropped
    /// (carried: no collider) and their parts posed at their clips' start.
    pub fn of_scene(
        desc: &SceneDescription,
        ids: &FxHashMap<String, ObjectId>,
        objects: &mut SlotMap<ObjectId, VoxelObject>,
        physics: &mut PhysicsEngine,
    ) -> Self {
        let mut list = Vec::new();
        for spec in desc.actors.as_deref().unwrap_or_default() {
            let (Some(id), Some(model)) = (spec.get("id").and_then(Value::as_str), spec.get("model").and_then(Value::as_str)) else { continue };
            let Some(data) = desc.model_data.get(model) else { continue };
            let parts: Option<Vec<ObjectId>> = data.parts.iter().map(|p| ids.get(&format!("{id}/{}", p.name)).copied()).collect();
            let Some(parts) = parts else { continue };
            let skeleton = decode_skeleton(data).map(Arc::new);
            let clip_name = spec.get("clip").and_then(Value::as_str);
            let clip = skeleton.as_ref().map_or(0, |s| s.clips.iter().position(|c| Some(c.name.as_str()) == clip_name).unwrap_or(0));
            let path: Vec<[f64; 2]> = spec
                .get("path")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|g| {
                            let g = g.as_array()?;
                            Some([g.first()?.as_f64()?, g.last()?.as_f64()?])
                        })
                        .collect()
                })
                .unwrap_or_default();
            // (a clip whose walk was taken off walks a path at its own pace unless told another, its time at the pace's rate)
            let natural = data.skeleton.as_ref().and_then(|s| s.clips.get(clip)).and_then(|c| c.pace);
            let given = spec.get("pace").and_then(Value::as_f64);
            let pace = if !path.is_empty() && given.is_none() { natural.unwrap_or(0.0) } else { given.unwrap_or(0.0) };
            let speed = spec.get("speed").and_then(Value::as_f64).unwrap_or(if !path.is_empty() && pace != 0.0 {
                pace / natural.filter(|n| *n != 0.0).unwrap_or(WALK_SPEED)
            } else {
                1.0
            });
            let frames = PartFrames::of(data);
            let n = skeleton.as_ref().map_or(0, |s| s.bones.len());
            let poser = skeleton.map(|s| {
                let bones: Vec<usize> = frames.bones.iter().filter(|&&b| b >= 0).map(|&b| b as usize).collect();
                Poser::new(s, &bones)
            });
            let position = spec.get("position").and_then(Value::as_array).map_or([0.0; 3], |a| [0, 1, 2].map(|k| a.get(k).and_then(Value::as_f64).unwrap_or(0.0)));
            for &o in &parts {
                if let Some(h) = objects.get_mut(o).and_then(|x| x.body.take()) {
                    physics.remove_body(h);
                }
            }
            let mut a = ModelActor {
                id: id.to_string(),
                data: Arc::clone(data),
                poser,
                frames,
                parts,
                clip,
                time: 0.0,
                speed,
                p: position,
                yaw: spec.get("yaw").and_then(Value::as_f64).unwrap_or(0.0),
                path,
                pace,
                leg: 0,
                body: None,
                skin_p: vec![0.0; 3 * n],
                skin_q: vec![0.0; 4 * n],
            };
            for (k, pose) in a.poses().into_iter().enumerate() {
                if let Some(o) = objects.get_mut(a.parts[k]) {
                    place(o, pose);
                }
            }
            list.push(a);
        }
        Self { list, bodies: true }
    }

    /// One step (`advance`): a walking actor's body follows its path, its root its body's feet, its clip's time advances, its parts
    /// posed.
    /// Their bodies' footfalls of the last step (`footfalls`).
    pub fn footfalls(&mut self, dt: f64, out: &mut Vec<tp_physics::Stamp>) {
        for a in &mut self.list {
            if let Some(b) = a.body.as_mut() {
                b.footfalls(dt, out);
            }
        }
    }

    pub fn step(&mut self, dt: f64, objects: &mut SlotMap<ObjectId, VoxelObject>, statics: &StaticMatter, physics: &mut PhysicsEngine) {
        for a in &mut self.list {
            if !a.path.is_empty() && a.pace != 0.0 && !self.bodies {
                // (no body: its path walked straight)
                let goal = a.path[a.leg % a.path.len()];
                let d = [goal[0] - a.p[0], goal[1] - a.p[2]];
                let l = tp_math::hypot2(d[0], d[1]);
                if l < 0.3 {
                    a.leg = (a.leg + 1) % a.path.len();
                }
                let dir = if l > 1e-6 { [d[0] / l, d[1] / l] } else { [0.0, 0.0] };
                a.p = [a.p[0] + dir[0] * a.pace * dt, a.p[1], a.p[2] + dir[1] * a.pace * dt];
                let want = (dir[0].atan2(dir[1]) / (std::f64::consts::PI / 180.0) + 360.0) % 360.0;
                let turn = ((want - a.yaw + 540.0) % 360.0) - 180.0;
                a.yaw = (a.yaw + turn.clamp(-360.0 * dt, 360.0 * dt) + 360.0) % 360.0;
            } else if !a.path.is_empty() && a.pace != 0.0 {
                // (made 5 cm over its feet, as the oracle's `actorBody`: it settles on the ground)
                let body = a.body.get_or_insert_with(|| {
                    Character::spawn(
                        &mut physics.bodies,
                        &mut physics.colliders,
                        &physics.origin,
                        DVec3::new(a.p[0], a.p[1] + 0.05, a.p[2]),
                        0.22,
                        1.7,
                        0.35,
                        1.1,
                        false,
                    )
                });
                let from = body.state.position;
                let goal = a.path[a.leg % a.path.len()];
                let d = [goal[0] - from.x, goal[1] - from.z];
                let l = tp_math::hypot2(d[0], d[1]);
                if l < 0.3 {
                    a.leg = (a.leg + 1) % a.path.len();
                }
                let dir = if l > 1e-6 { [d[0] / l, d[1] / l] } else { [0.0, 0.0] };
                body.state.input = WalkerInput { move_xz: dir, speed: a.pace, jump: false, seq: None, step: None };
                a.p = from.to_array();
                // (turned toward its way, at most 360° a second)
                let want = (dir[0].atan2(dir[1]) / (std::f64::consts::PI / 180.0) + 360.0) % 360.0;
                let turn = ((want - a.yaw + 540.0) % 360.0) - 180.0;
                a.yaw = (a.yaw + turn.clamp(-360.0 * dt, 360.0 * dt) + 360.0) % 360.0;
                let mut q = StaticWalkerQueries { cursor: statics.cursor() };
                walk_step(&mut body.state, &mut q, dt);
                body.sync_kinematic(&mut physics.bodies, &physics.origin);
            }
            a.time += dt * a.speed;
            for (k, pose) in a.poses().into_iter().enumerate() {
                if let Some(o) = objects.get_mut(a.parts[k]) {
                    place(o, pose);
                }
            }
        }
    }
}
