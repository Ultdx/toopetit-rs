//! `place/v1` (`placeObject`, phases 37.2 and 38): a small parts prefab put down at a point at runtime (a torch, a crate), on the terrain's
//! column there or on a named object: a static object whose voxels are its truth (no generator, kept: never recycled), resting on what it
//! was put on and falling when that ground is gone; it may carry a light. Answered by the object it made ([`PlaceReport`]); `clear`:
//! refused where its own cells meet matter (the queries' `shape_free`, its bottom centimetre left out); `dry_run`: the same checks,
//! nothing placed. Refusals in English.

use std::sync::Arc;

use glam::{DQuat, DVec3, Vec3};
use tp_math::{js_cos, js_sin};
use tp_physics::static_matter::to_local;
use tp_scene::PartsPrefab;
use tp_voxel::SparseVolume;

use crate::commands::UndoMode;
use crate::object::{Mode, ObjectLight, VoxelObject};
use crate::supports::RestsOn;
use crate::transactions::{ObjectsEdit, TransactionEntry};
use crate::world::VoxelWorld;
use crate::world_queries::{Pending, QueryFilter, WorldQueries};

/// A placed object's light (`light` of `place/v1`): its offset (local m), color and radius.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaceLight {
    pub offset: [f64; 3],
    pub color: [f64; 3],
    pub radius: f64,
}

impl Default for PlaceLight {
    fn default() -> Self {
        Self { offset: [0.0; 3], color: [1.6, 1.1, 0.55], radius: 3.0 }
    }
}

/// Cells on each axis of a placed object at most (a larger construction: `Command::CreateStructure`).
pub const PLACE_MOST: i32 = 1024;
/// Objects of a group put down at once at most.
pub const GROUP_MOST: usize = 256;

/// What a pose answers (`PlaceReport`): the object made (its name and id; none when refused or tried), its cells, whether it was (or
/// would be) placed, and why not.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaceReport {
    pub id: Option<String>,
    pub object: Option<tp_physics::ObjectId>,
    pub cells: u64,
    pub ok: bool,
    pub reason: Option<String>,
}

/// `place/v1`'s request.
#[derive(Debug, Clone)]
pub struct PlaceRequest {
    pub point: DVec3,
    pub prefab: PartsPrefab,
    /// A design (`voxel-object`: a piece of furniture) put down instead of the prefab's parts.
    pub design: Option<Box<tp_scene::ObjectDocument>>,
    pub material: Option<String>,
    pub light: Option<PlaceLight>,
    pub yaw: f64,
    pub name: Option<String>,
    /// The object to put it on (its scene id), else the terrain's column under the point.
    pub object: Option<String>,
    pub dry_run: bool,
    pub clear: bool,
}

fn refused(reason: impl Into<String>) -> PlaceReport {
    PlaceReport { id: None, object: None, cells: 0, ok: false, reason: Some(reason.into()) }
}

impl VoxelWorld {
    /// Several objects put down at once, all of them or none (a footbridge of planks, a camp): each checked where it goes before any is,
    /// one standing on another of the group by its point alone. The answers in the requests' order; undone by one `Undo` unless `undo` is
    /// `None`.
    pub fn place_group(&mut self, requests: &[PlaceRequest], undo: UndoMode) -> Vec<PlaceReport> {
        if requests.is_empty() || requests.len() > GROUP_MOST {
            return vec![refused(format!("Place: 1 to {GROUP_MOST} objects at once"))];
        }
        let tried: Vec<PlaceReport> = requests.iter().map(|r| self.place_object(&PlaceRequest { dry_run: true, ..r.clone() })).collect();
        if tried.iter().any(|t| !t.ok) || requests.iter().any(|r| r.dry_run) {
            return tried;
        }
        let made: Vec<PlaceReport> = requests.iter().map(|r| self.place_object(&PlaceRequest { clear: false, ..r.clone() })).collect();
        let there: Vec<tp_physics::ObjectId> = made.iter().filter_map(|m| m.object).collect();
        // (one of them empty after all: the others taken back)
        if there.len() < made.len() {
            there.into_iter().for_each(|o| self.remove_object(o));
            return made.into_iter().map(|m| if m.ok { refused("Place: another of the group could not be placed") } else { m }).collect();
        }
        self.note_objects("place-group", ObjectsEdit { there, gone: Vec::new() }, undo);
        made
    }

    /// An object taken out of the world whole: its cells, its envelope, its body, nothing of it left in a save. Not an actor's part nor a
    /// vehicle's (`Command::RemoveVehicle`).
    pub fn take_out(&mut self, object: tp_physics::ObjectId, undo: UndoMode) -> Result<(), String> {
        let Some(o) = self.objects.get(object) else { return Err("Remove: no such object".into()) };
        if self.model_actors.part_of.contains_key(&object) || o.actor_id.is_some() {
            return Err("Remove: part of a character".into());
        }
        if o.vehicle_id.is_some() || o.is_machine {
            return Err("Remove: part of a vehicle or a machine".into());
        }
        let gone = vec![self.kept(object)];
        self.remove_object(object);
        self.note_objects("remove-object", ObjectsEdit { there: Vec::new(), gone }, undo);
        Ok(())
    }

    /// An object as it is kept out of the world: without its body.
    fn kept(&self, object: tp_physics::ObjectId) -> VoxelObject {
        let o = self.objects[object].clone();
        VoxelObject { body: None, damped: None, rest_at: None, rest_tried: None, ..o }
    }

    pub(crate) fn note_objects(&mut self, label: &str, edit: ObjectsEdit, undo: UndoMode) {
        if undo == UndoMode::None {
            return;
        }
        // (what it keeps alive: the cells of the objects taken out)
        let bytes = edit.gone.iter().map(|o| 4096 * o.volume.bricks.len() + 256).sum();
        let id = self.transactions.allocate_id();
        self.transactions.push(TransactionEntry { id, label: label.into(), deltas: Vec::new(), slice: None, objects: Some(Box::new(edit)), bytes });
    }

    /// An edit of whole objects the other way: those it left taken out, those it took out put back; what undoes that again.
    pub(crate) fn turn_back(&mut self, edit: ObjectsEdit) -> ObjectsEdit {
        let mut gone = Vec::new();
        for id in edit.there {
            if self.objects.contains_key(id) {
                gone.push(self.kept(id));
                self.remove_object(id);
            }
        }
        let mut back = Vec::new();
        let there: Vec<tp_physics::ObjectId> = edit
            .gone
            .into_iter()
            .map(|o| {
                let id = self.add_object(o.name.clone(), o.mode, (*o.volume).clone(), o.position, o.rotation);
                if let Some(n) = self.objects.get_mut(id) {
                    (n.label, n.lights, n.anchors, n.rests_on, n.footprint) = (o.label, o.lights, o.anchors, o.rests_on, o.footprint);
                    (n.fragment, n.chunk, n.cut_planes) = (o.fragment, o.chunk, o.cut_planes);
                    // (a scattered one is an object of its own from now on, no more its column's)
                    n.scatter = o.scatter.map(|m| crate::object::ScatterMark { born: u64::MAX, ..m });
                }
                back.push((o.id, id));
                id
            })
            .collect();
        // (what stands on one of them still, or came back with it, stands on it under its new id: under the old one it held nothing)
        for o in self.objects.values_mut() {
            if let Some(RestsOn::Object(on)) = &mut o.rests_on {
                if let Some(b) = back.iter().find(|b| b.0 == *on) {
                    *on = b.1;
                }
            }
        }
        ObjectsEdit { there, gone }
    }

    /// `place/v1`: the prefab put down at `r.point`.
    pub fn place_object(&mut self, r: &PlaceRequest) -> PlaceReport {
        if r.prefab.parts.is_empty() && r.design.is_none() {
            return refused("Place: a prefab with parts expected");
        }
        if !r.point.is_finite() {
            return refused("Place: a point [x, y, z] expected");
        }
        let dims = match &r.design {
            Some(d) => tp_scene::geometry_size(d, 1.0),
            None => match tp_scene::prefab_size(&r.prefab) {
                Ok(d) => d,
                Err(_) => return refused("Place: a prefab with parts expected"),
            },
        };
        if dims.iter().any(|&n| n < 1) {
            return refused("Place: a prefab with parts expected");
        }
        if dims.iter().any(|&n| n > PLACE_MOST) {
            return refused(format!("Place: too large, {PLACE_MOST} cells per axis at most"));
        }
        let material = r.material.as_deref().unwrap_or("wood");
        if self.palette.material_index(material).is_err() {
            return refused(format!("Place: unknown matter {material}"));
        }
        // (what it rests on: the named object, else the terrain's column under the point)
        let rests_on = match &r.object {
            Some(id) => match self.objects.iter().find(|(_, o)| &o.name == id) {
                Some((oid, _)) => RestsOn::Object(oid),
                None => return refused(format!("Place: unknown object {id}")),
            },
            None => {
                if self.terrain.gen_cfg.is_none() && !self.terrain.flat_ground {
                    return refused("Place: no terrain column under this point");
                }
                let (cx, cz) = self.terrain.col_coords(r.point.x, r.point.z);
                self.terrain.ensure_column(cx, cz, self.tick);
                RestsOn::Terrain
            }
        };
        // (a design's matter: its own, `material` where it says none; its document checked as a scene's is)
        let palette = Arc::clone(&self.palette);
        let design = match &r.design {
            None => None,
            Some(d) => {
                let m = palette.material_index(material).unwrap_or(1);
                let root = serde_json::to_string(&d.root).map_or(usize::MAX, |s| s.len());
                if root > 65_536 {
                    return refused("Place: a design of 64 KB at most");
                }
                if let Err(e) = tp_scene::validate_geometry(d, "design", Some(&palette)) {
                    return refused(format!("Place: {e}"));
                }
                match tp_scene::compile_geometry(d, &palette, m, 1.0, self.seed, true) {
                    Ok(g) => Some(g),
                    Err(e) => return refused(format!("Place: {e}")),
                }
            }
        };
        let h = r.yaw * std::f64::consts::PI / 360.0;
        let rotation = DQuat::from_xyzw(0.0, js_sin(h), 0.0, js_cos(h));
        let half = to_local(rotation, DVec3::new(dims[0] as f64 * 0.005, 0.0, dims[2] as f64 * 0.005));
        let corner = r.point - half;
        if r.clear {
            self.refresh_statics();
            let free = match &design {
                Some(g) => Ok(WorldQueries::new(self).matter_free(g, dims, r.point, r.yaw, &QueryFilter::default())),
                None => WorldQueries::new(self).shape_free(&r.prefab, r.point, r.yaw, &QueryFilter::default()),
            };
            match free {
                Ok(Ok(true)) => {}
                Ok(Ok(false)) => return refused("Place: the place is taken"),
                Ok(Err(Pending)) => return refused("Place: columns not loaded yet"),
                Err(e) => return refused(format!("Place: {e}")),
            }
        }
        if r.dry_run {
            return PlaceReport { id: None, object: None, cells: 0, ok: true, reason: None };
        }
        let volume = match &design {
            Some(g) => SparseVolume::from_generator(glam::IVec3::from_array(dims), g, None),
            None => {
                let Ok(shape) = tp_scene::compile_prefab(&r.prefab, |m| {
                    palette.material_index(m).map_err(|e| tp_scene::SceneError::validation(format!("{e}")))
                }) else {
                    return refused("Place: a prefab with parts expected");
                };
                SparseVolume::from_generator(glam::IVec3::from_array(dims), &shape, None)
            }
        };
        if volume.solid_count == 0 {
            return refused("Place: nothing in it");
        }
        let cells = volume.solid_count;
        self.placed_seq += 1;
        let id = format!("placed-{}", self.placed_seq);
        let name = r.name.clone().unwrap_or_else(|| "Object".into());
        let oid = self.add_object(id.clone(), Mode::Static, volume, corner, rotation);
        if let Some(o) = self.objects.get_mut(oid) {
            o.label = Some(name);
            o.fragment = true;
            o.rests_on = Some(rests_on);
            if let Some(l) = r.light {
                o.lights.push(ObjectLight {
                    local_pos: Vec3::new(l.offset[0] as f32, l.offset[1] as f32, l.offset[2] as f32),
                    color: Vec3::new(l.color[0] as f32, l.color[1] as f32, l.color[2] as f32),
                    intensity: 1.0,
                    radius: l.radius as f32,
                });
            }
        }
        PlaceReport { id: Some(id), object: Some(oid), cells, ok: true, reason: None }
    }
}
