//! A cut worked out before it is made ([`VoxelWorld::prepare_cuts`]). A game often knows a blow a second before it lands: it gives the commands the blow will ask for,
//! and what each takes, what becomes of the object, its pieces, their masses and boxes are made beside the steps meanwhile.
//!
//! The blow then asks for the same commands as ever, and has the same answers: one that was prepared, on an object nothing has changed since, takes what is ready, to
//! the same matter; any other is worked out as if nothing had been prepared (`WorldStats::cuts_ahead` counts both). What is ready is shared out in the step of the blow,
//! where a large one that is not takes a few (`CUT_CELLS`): of its pieces, those past the world's budget of bodies (`fragment_budget`) are grains, as in any step.

use std::sync::{Arc, Mutex, mpsc};

use glam::{DQuat, DVec3, IVec3};
use tp_physics::ObjectId;
use tp_voxel::SparseVolume;

use crate::commands::{Command, ModifyOp, ModifyShape, UndoMode};
use crate::cut_resting::{Cut, CutPlan, Line, begin_beside};
use crate::object::VoxelObject;
use crate::taken::Taken;
use crate::transactions::{TargetVolume, apply_shape_to_volume, shape_changes_volume};
use crate::world::VoxelWorld;

/// What a command takes of an object, and of which matters.
type Ask = (ModifyShape, Option<Vec<u8>>);

/// What a command prepared leaves: the object's matter, the cells it took.
struct Step {
    volume: Arc<SparseVolume>,
    cells: u64,
    removed: Vec<IVec3>,
}

/// All the commands of a blow to one object, one after the other, and what becomes of it after the last.
struct Made {
    steps: Vec<Step>,
    plan: Option<CutPlan>,
}

/// An object whose cut is being prepared, or is ready.
pub(crate) struct Ahead {
    oid: ObjectId,
    /// Kept until this step, unless it is used before.
    until: u64,
    asks: Arc<Vec<Ask>>,
    /// As it was read: its matter now, once some of the commands came.
    volume: Arc<SparseVolume>,
    at: (DVec3, DQuat),
    bottom: Arc<Vec<(i32, i32)>>,
    least: usize,
    told: Mutex<mpsc::Receiver<Made>>,
    made: Option<Made>,
    /// How many of its commands came.
    next: usize,
}

impl Ahead {
    /// Whether it is ready, and of this object.
    pub(crate) fn of(&self, oid: ObjectId) -> bool {
        self.oid == oid && self.made.is_some()
    }

    /// What is ready, if it is.
    fn made(&mut self) -> Option<&mut Made> {
        if self.made.is_none() {
            self.made = self.told.get_mut().unwrap_or_else(|e| e.into_inner()).try_recv().ok();
        }
        self.made.as_mut()
    }
}

/// What a command prepared took of its object.
pub(crate) struct Ready {
    pub volume: Arc<SparseVolume>,
    pub cells: u64,
    pub removed: Vec<IVec3>,
}

impl VoxelWorld {
    /// Works out, beside the steps, what `commands` will do to the resting objects they name, for the blow that will ask for them within `seconds`. Only commands
    /// that take matter from one object named in `targets`, and are not undone, are prepared; the others are left as they are. Nothing changes in the world, and a
    /// mirror, which cuts nothing itself, prepares nothing. Asked again for an object, what was prepared for it before is let go. What an object stands on is read as
    /// it is prepared, where a first cut reads it once made: one that falls may tip a little otherwise, as one notched before does.
    pub fn prepare_cuts(&mut self, commands: &[Command], seconds: f64) {
        if self.mirror.is_some() {
            return;
        }
        let until = self.tick + (seconds.clamp(0.0, 60.0) * 60.0).ceil() as u64;
        let mut by: Vec<(ObjectId, Vec<Ask>)> = Vec::new();
        for c in commands {
            let Command::ModifyVolume { shape, op: ModifyOp::Remove, only_materials, undo: UndoMode::None, targets: Some(t), .. } = c else { continue };
            let &[oid] = t.as_slice() else { continue };
            if !self.objects.get(oid).is_some_and(|o| Self::cut_resting(o) && o.regional.is_none() && o.removed.is_empty()) || self.model_actors.part_of.contains_key(&oid) {
                continue;
            }
            let k = by.iter().position(|b| b.0 == oid).unwrap_or_else(|| {
                by.push((oid, Vec::new()));
                by.len() - 1
            });
            by[k].1.push((*shape, only_materials.clone()));
        }
        for (oid, asks) in by {
            self.cuts_ahead.retain(|a| a.oid != oid);
            let bottom = Arc::new(self.anchors_of(oid));
            let o = &self.objects[oid];
            let cut = Cut::of(o, &self.palette, self.least_piece);
            let (volume, at, asks, (tell, told)) = (Arc::clone(&o.volume), (o.position, o.rotation), Arc::new(asks), mpsc::channel());
            let (v, a, b) = (Arc::clone(&volume), Arc::clone(&asks), Arc::clone(&bottom));
            begin_beside(Line::Objects, move || drop(tell.send(make(oid, &cut, v, at, &a, &b))));
            self.cuts_ahead.push(Ahead { oid, until, asks, volume, at, bottom, least: self.least_piece, told: told.into(), made: None, next: 0 });
        }
    }

    /// What command `(shape, only)` takes of object `oid`, if that was prepared and the object is as it was read. (`Some` of no cell: nothing.)
    pub(crate) fn cut_ahead(&mut self, oid: ObjectId, shape: &ModifyShape, only: Option<&[u8]>) -> Option<Ready> {
        let k = self.cuts_ahead.iter().position(|a| a.oid == oid)?;
        let o = self.objects.get(oid)?;
        let a = &mut self.cuts_ahead[k];
        let (asks, same) = (Arc::clone(&a.asks), Arc::ptr_eq(&a.volume, &o.volume) && a.at == (o.position, o.rotation) && Self::cut_resting(o));
        let mut next = a.next;
        let ready = a.made().filter(|_| same).and_then(|made| {
            // (those that take nothing may not have been asked for: no command goes to an object out of its reach)
            while next < asks.len() && !(asks[next].0 == *shape && asks[next].1.as_deref() == only) && made.steps[next].cells == 0 {
                next += 1;
            }
            let (ask, step) = (asks.get(next)?, made.steps.get_mut(next)?);
            let hit = ask.0 == *shape && ask.1.as_deref() == only;
            hit.then(|| Ready { volume: Arc::clone(&step.volume), cells: step.cells, removed: std::mem::take(&mut step.removed) })
        });
        match &ready {
            Some(r) => {
                self.stats.cuts_ahead[0] += 1;
                (a.next, a.volume) = (next + 1, Arc::clone(&r.volume));
            }
            None => {
                self.stats.cuts_ahead[1] += 1;
                self.cuts_ahead.swap_remove(k);
            }
        }
        ready
    }

    /// What becomes of object `oid`, its cells `removed` all taken by commands prepared (`Some(None)`: it is one piece still); `None`: to be worked out.
    pub(crate) fn plan_ahead(&mut self, oid: ObjectId, removed: usize, bottom: &[(i32, i32)]) -> Option<Option<CutPlan>> {
        let k = self.cuts_ahead.iter().position(|a| a.oid == oid)?;
        let mut a = self.cuts_ahead.swap_remove(k);
        let o = self.objects.get(oid)?;
        let same = Arc::ptr_eq(&a.volume, &o.volume) && a.at == (o.position, o.rotation) && a.least == self.least_piece && *a.bottom == bottom;
        let made = a.made.take().filter(|_| same)?;
        let all: u64 = made.steps.iter().map(|s| s.cells).sum();
        (made.steps[a.next..].iter().all(|s| s.cells == 0) && all == removed as u64).then_some(made.plan)
    }

    /// Those nobody asked for in time let go.
    pub(crate) fn forget_cuts_ahead(&mut self) {
        let (tick, objects) = (self.tick, &self.objects);
        self.cuts_ahead.retain(|a| tick < a.until && objects.contains_key(a.oid));
    }
}

/// The commands `asks` on object `oid` of matter `v`, one after the other.
fn make(oid: ObjectId, cut: &Cut, v: Arc<SparseVolume>, at: (DVec3, DQuat), asks: &[Ask], bottom: &[(i32, i32)]) -> Made {
    let (mut now, mut steps, mut removed) = (v, Vec::with_capacity(asks.len()), Vec::new());
    for (shape, only) in asks {
        let (mut taken, mut cells) = (Taken::default(), 0);
        if shape_changes_volume(&now, at.0, at.1, shape, ModifyOp::Remove, 0, only.as_deref()) {
            let v = Arc::make_mut(&mut now);
            cells = apply_shape_to_volume(TargetVolume::Object(oid), v, at.0, at.1, shape, ModifyOp::Remove, 0, only.as_deref(), None, 0, Some(&mut taken));
        }
        let taken = taken.into_cells();
        removed.extend_from_slice(&taken);
        steps.push(Step { volume: Arc::clone(&now), cells, removed: taken });
    }
    let plan = if removed.is_empty() || now.solid_count == 0 { None } else { cut.plan(&now, &removed, bottom) };
    Made { steps, plan }
}

impl Cut {
    /// How object `o` is shared out.
    pub(crate) fn of(o: &VoxelObject, palette: &Arc<tp_voxel::Palette>, least: usize) -> Self {
        Self { palette: Arc::clone(palette), least, scale: o.density_scale, felled: o.rests_on.is_some(), many_boxes: o.many_boxes }
    }
}
