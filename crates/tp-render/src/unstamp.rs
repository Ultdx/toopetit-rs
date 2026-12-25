//! Scattered objects taken out of the terrain's render tree (`tree-lod.ts`: `stamped`, `unstamp`; phase 11.5).
//!
//! A scattered object is stamped into the tree's nodes by the generator and not drawn as an object while it is intact (static,
//! unwritten, in place). At its first change it is taken out of the tree and drawn as an object: one representation at a time.
//! Its id joins the generator's `unstamped` (no node made after stamps it again), then the resident nodes its matter reaches, at
//! every level, lose it:
//! - a node nothing else fills (over the relief, no other scattered object's matter in it, no edit) is emptied at once, its subtree
//!   freed: nine tenths of a tree's nodes, its crown in the air;
//! - the others are made again by the GPU generator (`RenderTreeLod::submit_refresh`, the nearest first): the relief and the other
//!   objects there, as they were generated, their normals and coverage too;
//! - where an edit is stored (the edits waiting there applied first), its cells are what the world's column holds there (the column never held the object,
//!   and a crater dug in it is in it, not in the generator), and the edited nodes over it are made again from the generator and from
//!   their edited children: by the GPU's, all the levels at once (`EditQueue::ask_anew`), once for all the objects that left them. Made on the CPU in the
//!   frame, with all their plants, one of 160 m took 10 s where the ground was dug far from the eye.
//!
//! The oracle makes every level-0 brick under the object again on its GPU generator and stores each as an edit. Done on the CPU, a forest's
//! oak took 11,000 to 15,000 bricks: 400 to 900 ms, 3 ms a frame, the tree standing beside the one that fell for 2 to 5 seconds, then its
//! bricks kept as edits (4 KB each, at every level) for good.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use glam::DQuat;
use rustc_hash::FxHashSet;
use tp_scene::RegionInstance;
use tp_scene::scatter::instance_cell;
use tp_voxel::{BRICK_CELLS, NodeContent, SparseVolume};

use crate::objects::Stamped;
use crate::tree_lod::{OCT, RenderTreeLod, TerrainRuntime};

/// A parent whose children are made again: its node and stamp, its level and brick, its distance from the eye (in its cells).
pub(crate) type Refresh = (usize, u32, u8, [i32; 3], f64);

/// A scattered object being taken out: its instance record and its variant.
pub(crate) struct Unstamping {
    inst: RegionInstance,
    /// Its rule and its seed, and the volume they make (none until it is built, on a thread of its own).
    variant: (usize, i32),
    volume: Option<Arc<SparseVolume>>,
    /// Something is drawn in its place once it has left: itself as an object, its pieces.
    replaced: bool,
    /// When it was told to leave, and how many were with it by then.
    told: Instant,
    nth: usize,
    /// The batches sent when it began: those still in flight may hold it.
    since: u64,
    /// The last batch made with it since, for an edit under it: it leaves once that one is back.
    with: u64,
    /// It leaves as soon as it is: no more is made with it.
    due: bool,
    /// The edited nodes its matter reaches, the finest first, still to make again; `None` until the tree is walked.
    edited: Option<VecDeque<(u8, [i32; 3])>>,
    /// Those asked of the generator, the finest first; and those made again.
    asked: Vec<(u8, [i32; 3])>,
    made: FxHashSet<(u8, [i32; 3])>,
    /// Edits waited in its box as it left: the nodes over them, reduced since, may hold it again.
    early: bool,
}

impl Unstamping {
    /// The level of the edited nodes it is at; none before it has left, or once they are all made.
    fn level(&self) -> Option<u8> {
        self.asked.first().or_else(|| self.edited.as_ref()?.front()).map(|n| n.0)
    }

    /// Whether the image has it in the terrain's nodes alone: what is drawn in its place waits for it to have left them. For `most` seconds: none holds its nodes
    /// for good, whatever it waits for.
    fn alone_there(&self, most: f32) -> bool {
        self.replaced && self.edited.is_none() && self.told.elapsed().as_secs_f32() < most
    }
}

impl TerrainRuntime {
    /// The scattered objects told to leave that the image still has in these nodes alone, `most` seconds each.
    pub(crate) fn standing(&self, most: f32) -> Vec<RegionInstance> {
        self.unstamping.iter().filter(|u| u.alone_there(most)).map(|u| u.inst.clone()).collect()
    }

    /// Those of them with matter in this box.
    pub(crate) fn standing_within(&mut self, most: f32, lo: [f64; 3], hi: [f64; 3]) -> Vec<RegionInstance> {
        let there = |u: &&Unstamping| u.alone_there(most) && (0..3).all(|a| u.inst.lo[a] < hi[a] && u.inst.hi[a] > lo[a]);
        let near: Vec<RegionInstance> = self.unstamping.iter().filter(there).map(|u| u.inst.clone()).collect();
        near.into_iter().filter(|s| self.job.instance_touches(s, lo, hi)).collect()
    }

    /// What `f` finds of the scattered objects, those still standing among them: a batch an edit asks for is made with them. Made without, it took them out of the
    /// image before what is drawn in their place; and an edit does not wait for them, the ground would stay closed. [`Self::leave_after`] once it is sent. Not those
    /// that only wait for such batches.
    pub(crate) fn with_standing<T>(&mut self, most: f32, f: impl FnOnce(&mut Self) -> T) -> T {
        let ids: Vec<String> = self.unstamping.iter().filter(|u| u.alone_there(most) && !u.due).map(|u| u.inst.id.clone()).collect();
        ids.iter().for_each(|id| {
            self.job.unstamped.remove(id);
        });
        let found = f(self);
        ids.into_iter().for_each(|id| {
            self.job.unstamped.insert(id);
        });
        found
    }

    /// Those standing in one of `nodes` leave once batch `n`, made with them, is back.
    pub(crate) fn leave_after(&mut self, n: u64, most: f32, nodes: &[(u8, i32, i32, i32)]) {
        let meets = |s: &RegionInstance, &(k, x, y, z): &(u8, i32, i32, i32)| {
            let cell = (1i64 << k) as f64;
            [x, y, z].iter().enumerate().all(|(a, &b)| s.lo[a] < (f64::from(b) * 16.0 + 17.0) * cell && s.hi[a] > (f64::from(b) * 16.0 - 1.0) * cell)
        };
        for u in self.unstamping.iter_mut().filter(|u| u.alone_there(most) && !u.due && nodes.iter().any(|b| meets(&u.inst, b))) {
            u.with = n;
        }
    }

    /// Whether one of `standing` has matter in the children of node `(k, b)`.
    pub(crate) fn stands_in(&mut self, standing: &[RegionInstance], k: u8, b: [i32; 3]) -> bool {
        let cell = (1i64 << (k - 1)) as f64;
        let lo = b.map(|v| (v as f64 * 32.0 - 1.0) * cell);
        let hi = lo.map(|v| v + 34.0 * cell);
        standing.iter().any(|s| (0..3).all(|a| s.lo[a] < hi[a] && s.hi[a] > lo[a]) && self.job.instance_touches(s, lo, hi))
    }
}

/// The level-0 bricks the box of `inst` meets, from the first to past the last, one wider.
fn bricks_of(inst: &RegionInstance) -> ([i32; 3], [i32; 3]) {
    ([0, 1, 2].map(|a| (inst.lo[a] / 16.0).floor() as i32 - 1), [0, 1, 2].map(|a| (inst.hi[a] / 16.0).ceil() as i32 + 1))
}

/// The record of scattered object `o`, as the generator makes it.
fn instance(rt: &mut TerrainRuntime, o: &Stamped) -> RegionInstance {
    let q = o.rotation;
    rt.job.instance_of(&o.id, o.rule, o.seed, o.column, o.position, DQuat::from_xyzw(q[0], q[1], q[2], q[3]), o.dims)
}

/// How long a scattered object that may leave waits at the most for those that share its nodes (seconds): [`RenderTreeLod::together_s`].
pub(crate) const TOGETHER_S: f32 = 0.5;
/// And how long the nodes it still stands in are kept for it at the most, in those times: neither made again nor finer meanwhile.
pub(crate) const STANDS: f32 = 4.0;

/// Whether the boxes of two objects meet, within a cell of the coarsest nodes that show one by the eye.
fn meet(a: &RegionInstance, b: &RegionInstance) -> bool {
    (0..3).all(|k| a.lo[k] < b.hi[k] + 32.0 && b.lo[k] < a.hi[k] + 32.0)
}

/// The objects of `list` still in the nodes, by groups whose boxes meet, in the order of the list: they leave in one image. No node is made with an object told to
/// leave: the bushes gone first, their nodes made again took with them what a pine that still waited had there, and the image had it nowhere.
/// One with nothing to draw in its place is alone in its own: it waits for those it touches, nothing waits for it. In one group, the grass a blast tore off
/// held the whole meadow back. They come after the others, to leave in the same image as those they touch, not in the next.
fn together(list: &[Unstamping]) -> Vec<Vec<usize>> {
    let still = |i: &usize| list[*i].edited.is_none();
    let mut out: Vec<Vec<usize>> = Vec::new();
    let alone = (0..list.len()).filter(|&i| !list[i].replaced).filter(still).map(|i| vec![i]);
    let mut rest: Vec<usize> = (0..list.len()).filter(|&i| list[i].replaced).filter(still).collect();
    while !rest.is_empty() {
        let mut group = vec![rest.remove(0)];
        let mut n = 0;
        while n < group.len() {
            let at = &list[group[n]].inst;
            let (near, far): (Vec<usize>, Vec<usize>) = rest.iter().partition(|&&i| meet(at, &list[i].inst));
            group.extend(near);
            rest = far;
            n += 1;
        }
        out.push(group);
    }
    out.extend(alone);
    out
}

impl RenderTreeLod {
    /// Whether scattered object `id` was taken out of the terrain's tree (or there is no terrain).
    pub fn unstamped(&self, id: &str) -> bool {
        self.terrain.as_ref().is_none_or(|rt| rt.job.unstamped.contains(id))
    }

    /// Scattered object `o` taken out of the terrain's tree (`unstamp`): no node made from now on holds it, and it leaves those there
    /// (`pump_unstamps`). False if it was out already.
    pub fn unstamp(&mut self, o: &Stamped) -> bool {
        self.unstamp_as(o, true)
    }

    /// The same, told whether something is drawn in its place.
    pub(crate) fn unstamp_as(&mut self, o: &Stamped, replaced: bool) -> bool {
        self.walked_whole = None;
        let Some(rt) = self.terrain.as_mut() else { return false };
        if !rt.job.unstamped.insert(o.id.clone()) {
            return false;
        }
        rt.left.push(o.clone());
        let (inst, nth) = (instance(rt, o), rt.left.len());
        rt.unstamping.push(Unstamping {
            nth,
            inst,
            variant: (o.rule, o.seed),
            volume: None,
            replaced,
            told: Instant::now(),
            since: self.batches_sent,
            with: 0,
            due: false,
            edited: None,
            asked: Vec::new(),
            made: FxHashSet::default(),
            early: false,
        });
        true
    }

    /// Scattered object `o` will leave the terrain's tree: what that takes is made meanwhile ([`Self::prepare_to_leave`]).
    pub(crate) fn foresee(&mut self, o: &Stamped) {
        if let Some(rt) = self.terrain.as_mut().filter(|rt| !rt.job.unstamped.contains(&o.id)) {
            let inst = instance(rt, o);
            rt.foreseen.push(((inst.lo, inst.hi, 0), (o.rule, o.seed, false)));
        }
    }

    /// Once an image: what the objects leaving the tree, or about to, are made of and what stands about them, asked for together. Asked one after the other, a
    /// variant built at a time, a grove cut at one blow waited for each.
    pub(crate) fn prepare_to_leave(&mut self) {
        let detach = self.detach_scatter;
        let Some(rt) = self.terrain.as_mut().filter(|_| detach) else { return };
        let of = |u: &Unstamping| ((u.inst.lo, u.inst.hi, 0), (u.variant.0, u.variant.1, false));
        let (boxes, variants): (Vec<_>, Vec<_>) = rt.foreseen.iter().copied().chain(rt.unstamping.iter().filter(|u| u.volume.is_none()).map(of)).unzip();
        if boxes.is_empty() {
            return;
        }
        let (regions, made) = (!rt.ask_regions(&boxes, crate::tree_lod::Need::Now), rt.job.warm_variants_detached(&variants));
        if regions && made {
            rt.foreseen.clear();
        }
    }

    /// Whether scattered object `id` still stands in the terrain's tree, on its way out: no node lost it yet.
    pub(crate) fn stands(&self, id: &str) -> bool {
        self.terrain.as_ref().is_some_and(|rt| rt.unstamping.iter().any(|u| u.edited.is_none() && u.inst.id == id))
    }

    /// Nodes of the scattered objects being taken out, still to make again.
    pub fn unstamps_waiting(&self) -> usize {
        self.terrain.as_ref().map_or(0, |rt| {
            rt.refresh_queue.len() + rt.unstamping.iter().map(|u| u.edited.as_ref().map_or(1, |e| (e.len() + u.asked.len()).max(1))).sum::<usize>()
        })
    }

    /// What waits of the scattered objects being taken out, in words (a test's, a bench's).
    pub fn leaving(&self) -> String {
        let Some(rt) = self.terrain.as_ref() else { return String::new() };
        let of = |f: &dyn Fn(&Unstamping) -> bool| rt.unstamping.iter().filter(|u| f(u)).count();
        let nodes: usize = rt.unstamping.iter().map(|u| u.edited.as_ref().map_or(0, |e| e.len() + u.asked.len())).sum();
        format!(
            "{} leave: {} with no volume yet, {} still in the nodes, {nodes} edited nodes to make again; {} parents to refresh, {} batches in flight",
            rt.unstamping.len(), of(&|u| u.volume.is_none()), of(&|u| u.edited.is_none()), rt.refresh_queue.len(), self.batches_sent - self.batches_done
        )
    }

    /// The scattered objects being taken out leave the tree's nodes, for `ms` at most; `truth` reads the world's terrain at a voxel of the
    /// terrain's frame (None where no column is loaded). Returns the nodes left.
    pub fn pump_unstamps(&mut self, ms: f64, truth: &dyn Fn(i32, i32, i32) -> Option<u8>) -> usize {
        let start = Instant::now();
        let mut list = match self.terrain.as_mut() {
            Some(rt) => std::mem::take(&mut rt.unstamping),
            None => return 0,
        };
        // (all of them out of the nodes first, the largest before the others, their edited nodes made again after: taken one after the other, a tree cut among
        // twenty bushes stood whole until each of those was done, some forty frames)
        let size = |u: &Unstamping| (0..3).map(|a| u.inst.hi[a] - u.inst.lo[a]).product::<f64>();
        list.sort_by(|a, b| a.edited.is_some().cmp(&b.edited.is_some()).then(size(b).total_cmp(&size(a))));
        list.retain_mut(|u| u.edited.is_some() || self.prepare(u));
        let mut left = false;
        for group in together(&list) {
            // (one that waits for what it needs: those that share nodes with it wait too, for a while)
            let waits = group.iter().any(|&i| {
                let u = &list[i];
                !self.may_leave(u) || (!u.replaced && list.iter().any(|o| o.replaced && o.edited.is_none() && meet(&u.inst, &o.inst) && !(self.may_leave(o) && self.batches_done >= o.with)))
            });
            if start.elapsed().as_secs_f64() * 1e3 > ms {
                break;
            }
            let may = |i: usize| self.may_leave(&list[i]) && (!waits || list[i].told.elapsed().as_secs_f32() > self.together_s);
            let (going, others): (Vec<usize>, Vec<usize>) = group.into_iter().partition(|&i| may(i));
            // (once what was made with them meanwhile is back, in none sent from now on: under a ground that goes on being dug there is always one more)
            others.into_iter().for_each(|i| list[i].due = false);
            going.iter().for_each(|&i| list[i].due = true);
            if going.iter().any(|&i| self.batches_done < list[i].with) {
                continue;
            }
            // (those they touch that stay a while: in no node made from now on, they are not to lose the ones they are in)
            let stays = |(i, o): &(usize, &Unstamping)| o.alone_there(STANDS * self.together_s) && !going.contains(i) && going.iter().any(|&g| meet(&o.inst, &list[g].inst));
            let staying: Vec<RegionInstance> = list.iter().enumerate().filter(stays).map(|(_, o)| o.inst.clone()).collect();
            for i in going {
                let (lo, hi) = bricks_of(&list[i].inst);
                list[i].early = self.edit_queue.waits_within(lo, hi);
                list[i].edited = Some(self.leave_nodes(&list[i].inst, list[i].since, &staying));
                left = true;
            }
        }
        if left {
            self.tidy_refresh();
        }
        let mut keep = vec![true; list.len()];
        for i in 0..list.len() {
            // (a level once all those about it are done with the ones under it: made again for one and then for the next, the nodes a meadow shares were as many
            // times as it has patches there)
            let level = list[i].level().unwrap_or(0);
            let last = level > 0 && list[i].asked.is_empty() && list.iter().any(|o| o.level().is_some_and(|l| l < level) && meet(&o.inst, &list[i].inst));
            // (nor while one still stands there: they would be made without it)
            let last = last || list[i].edited.is_some() && list.iter().any(|o| o.alone_there(STANDS * self.together_s) && meet(&o.inst, &list[i].inst));
            keep[i] = last || self.remake_level(&mut list[i], start, ms, truth);
        }
        let mut keep = keep.into_iter();
        list.retain(|_| keep.next().unwrap());
        if let Some(rt) = self.terrain.as_mut() {
            list.append(&mut rt.unstamping);
            rt.unstamping = list;
            if rt.unstamping.is_empty() {
                rt.refreshed.clear();
                rt.remade.clear();
            }
        }
        self.unstamps_waiting()
    }

    /// The edited nodes `u` left made again, up to those the generator is asked for. False once all are.
    fn remake_level(&mut self, u: &mut Unstamping, start: Instant, ms: f64, truth: &dyn Fn(i32, i32, i32) -> Option<u8>) -> bool {
        if u.edited.is_none() || start.elapsed().as_secs_f64() * 1e3 > ms {
            return true;
        }
        let (edited, volume) = (u.edited.as_mut().unwrap(), u.volume.as_ref().unwrap());
        loop {
            // (a level once those under it are there: each is reduced from its children)
            if u.asked.iter().any(|&(k, b)| self.edit_queue.asked_anew(k, b)) {
                return true;
            }
            u.made.extend(u.asked.drain(..).filter(|n| n.0 > 0));
            let Some(&(k, b)) = edited.front() else { break };
            // (made again for another since this one was told to leave: without it too)
            if k == 0 && self.terrain.as_ref().is_some_and(|rt| rt.remade.get(&b).is_some_and(|&n| n >= u.nth)) {
                edited.pop_front();
                u.made.insert((k, b));
                continue;
            }
            if k > 0 && !self.made_here(k, b) {
                // (all the levels at once: they are back the finest first, each reduced from those under it. A trip to the card a level, the light grid read the
                // grass a blast tore off in its cells of 16 cm for most of a second after it had left the image, and the crater's floor was dark)
                while let Some((k, b)) = edited.pop_front() {
                    self.edit_queue.ask_anew(k, b);
                    u.asked.push((k, b));
                }
                return true;
            }
            if k == 0 && !self.stamps_ready(b) {
                return true;
            }
            // (no column there to read what it held: the relief there asked too, for all such bricks at once)
            let bare = |this: &Self, b: [i32; 3]| truth(b[0] * 16, b[1] * 16, b[2] * 16).is_some() || this.edit_queue.bare.contains_key(&b) || this.made_here(0, b);
            if k == 0 && !bare(self, b) {
                let asked: Vec<[i32; 3]> = edited.iter().filter(|n| n.0 == 0 && !bare(self, n.1)).map(|n| n.1).collect();
                asked.iter().for_each(|&b| self.edit_queue.ask_anew(0, b));
                u.asked.extend(asked.into_iter().map(|b| (0, b)));
                return true;
            }
            edited.pop_front();
            self.remake_edited(k, b, &u.inst, volume, truth);
            u.made.insert((k, b));
            if start.elapsed().as_secs_f64() * 1e3 > ms {
                return true;
            }
        }
        // (its nodes all made again: those edited since, reduced from nodes that still held it; all those over the finest where edits waited as it
        // left, one made again then may have been reduced since from one that was not. The finest are the column's and never hold it)
        let (lo, hi) = bricks_of(&u.inst);
        if self.terrain.as_ref().is_some_and(|rt| rt.refreshing()) || self.edit_queue.waits_within(lo, hi) {
            return true;
        }
        if std::mem::take(&mut u.early) {
            u.made.retain(|n| n.0 == 0);
            u.made.extend(self.edits.level(0).filter(|b| (0..3).all(|a| b[a] >= lo[a] && b[a] < hi[a])).map(|b| (0, *b)));
        }
        edited.extend(self.edited_under(&u.inst).into_iter().filter(|n| !u.made.contains(n)));
        !edited.is_empty()
    }

    /// What `u` is made of, and what stands about it, asked for: made on threads of their own where they are not there, far from the eye most often. False when
    /// there is no such plant.
    fn prepare(&mut self, u: &mut Unstamping) -> bool {
        if u.volume.is_none() {
            match self.its_volume(u) {
                Some(Ok(v)) => u.volume = Some(v),
                Some(Err(())) => return false,
                None => {}
            }
        }
        true
    }

    /// Whether `u` may leave the nodes now. The batch in flight when it was told to was made with it: in the tree before the tree is walked. The edits waiting
    /// there, a crater's that cut it, are not waited for: a second or two, it stood whole beside its pieces. They come after, and what they leave of it.
    fn may_leave(&self, u: &Unstamping) -> bool {
        u.volume.is_some() && self.batches_done >= u.since
    }

    /// The volume scattered object `u` was stamped with; none while it is built, or the regions of plants about it placed, off the frame. `Err`: no such
    /// variant.
    fn its_volume(&mut self, u: &Unstamping) -> Option<Result<Arc<SparseVolume>, ()>> {
        let detach = self.detach_scatter;
        let rt = self.terrain.as_mut()?;
        let (rule, seed) = u.variant;
        if detach && (rt.ask_regions(&[(u.inst.lo, u.inst.hi, 0)], crate::tree_lod::Need::Now) || !rt.job.warm_variants_detached(&[(rule, seed, false)])) {
            return None;
        }
        Some(rt.job.variant_volume(rule, seed, false).map_err(|_| ()))
    }

    /// The resident nodes the matter of `inst` reaches: those nothing else fills emptied, the parents of the others queued to be made
    /// again, but for those asked of the generator already after batch `since`, made without it then. `staying`: those told to leave too that stay in them for now.
    /// Returns the edited ones, the finest first.
    fn leave_nodes(&mut self, inst: &RegionInstance, since: u64, staying: &[RegionInstance]) -> VecDeque<(u8, [i32; 3])> {
        let mut edited = Vec::new();
        let Some(rt) = self.terrain.as_mut() else { return edited.into() };
        let g = rt.origin;
        // (the sun's shadows there traced again)
        let at = |v: [f64; 3]| [0, 1, 2].map(|a| (g[a] + v[a] * 0.01) as f32);
        let (lo, hi) = (at(inst.lo), at(inst.hi));
        self.sun_dirty_boxes.push([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]);

        // (the objects whose box meets its own, and the edits under it)
        let mut others = rt.job.instances_in_lod(inst.lo, inst.hi, 0, false);
        others.extend(staying.iter().cloned());
        let (blo, bhi) = bricks_of(inst);
        let dug: Vec<[i32; 3]> = self.edits.level(0).filter(|b| (0..3).all(|a| b[a] >= blo[a] && b[a] < bhi[a])).copied().collect();

        let mut stack: Vec<(usize, u8, [i32; 3])> = Vec::new();
        for (slot, c) in rt.slot_coords.iter().enumerate() {
            if let (Some(c), Some(&id)) = (*c, self.store.roots.get(slot)) {
                if id > 0 {
                    stack.push((id as usize, rt.root_level, c));
                }
            }
        }
        let mut emptied = Vec::new();
        while let Some((id, k, b)) = stack.pop() {
            let first = self.store.child[id];
            if first <= 0 {
                continue;
            }
            let cell = (1i64 << (k - 1)) as f64;
            let size = 16.0 * cell;
            let mut again = false;
            for (o, d) in OCT.iter().enumerate() {
                let c = first as usize + o;
                let cb = [2 * b[0] + d[0], 2 * b[1] + d[1], 2 * b[2] + d[2]];
                // (a cell wider: a coarse cell reads the object's at its centre, reduced)
                let lo = cb.map(|v| v as f64 * size - cell);
                let hi = lo.map(|v| v + size + 2.0 * cell);
                if (0..3).any(|a| inst.lo[a] >= hi[a] || inst.hi[a] <= lo[a]) || !rt.job.instance_touches(inst, lo, hi) {
                    continue;
                }
                stack.push((c, k - 1, cb));
                if self.edits.has(k - 1, cb) {
                    edited.push((k - 1, cb));
                    continue;
                }
                if self.store.kind[c] == 0 && self.store.child[c] == 0 {
                    continue;
                }
                let up = 1i32 << (k - 1);
                let alone = rt.is_provably_empty_sky(k - 1, cb[0], cb[1], cb[2])
                    && !dug.iter().any(|e| (0..3).all(|a| e[a].div_euclid(up) == cb[a]))
                    && !others.iter().any(|s| {
                        (0..3).all(|a| s.lo[a] < hi[a] && s.hi[a] > lo[a]) && rt.job.instance_touches(s, lo, hi)
                    });
                if alone {
                    stack.pop();
                    emptied.push(c);
                } else {
                    again = true;
                }
            }
            if again && !rt.refreshed.get(&id).is_some_and(|r| r.0 == self.store.stamp[id] && r.1 > since) {
                let away = (0..3).map(|a| {
                    let lo = b[a] as f64 * 2.0 * size;
                    (lo - rt.eye_v_now[a]).max(rt.eye_v_now[a] - lo - 2.0 * size).max(0.0).powi(2)
                });
                rt.refresh_queue.push((id, self.store.stamp[id], k, b, away.sum::<f64>().sqrt() / cell));
            }
        }
        for id in emptied {
            self.empty_node(id);
        }
        edited.sort_unstable();
        edited.dedup();
        edited.into()
    }

    /// The parents to make again once each, whatever the objects that leave them: those whose children the image shows first, then the nearest (taken from the
    /// end). Each asked for by each of them, a meadow's were made again as many times as it had patches of grass over a place, and the ground under it after them all.
    fn tidy_refresh(&mut self) {
        let Some(rt) = self.terrain.as_mut() else { return };
        let mut seen = FxHashSet::default();
        rt.refresh_queue.retain(|r| self.store.stamp.get(r.0) == Some(&r.1) && seen.insert(r.0));
        let child = &self.store.child;
        let shown = |r: &Refresh| (child[r.0].max(0) as usize..).take(8).any(|c| child[c] <= 0);
        rt.refresh_queue.sort_by_cached_key(|r| (shown(r), std::cmp::Reverse((r.4 * 16.0) as u64)));
    }

    /// The edited nodes the matter of `inst` reaches, the finest first.
    fn edited_under(&mut self, inst: &RegionInstance) -> Vec<(u8, [i32; 3])> {
        let mut out = Vec::new();
        let Some(rt) = self.terrain.as_mut() else { return out };
        for k in 0..=rt.root_level {
            let cell = (1i64 << k) as f64;
            for &b in self.edits.level(k) {
                let lo = b.map(|v| v as f64 * 16.0 * cell - cell);
                let hi = lo.map(|v| v + 18.0 * cell);
                if (0..3).all(|a| inst.lo[a] < hi[a] && inst.hi[a] > lo[a]) && rt.job.instance_touches(inst, lo, hi) {
                    out.push((k, b));
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// Edited node `(k, b)` without the cells of `inst` (its volume `v`): at level 0 what the column holds there, over it what the
    /// generator makes there, its edited children reduced into it.
    fn remake_edited(&mut self, k: u8, b: [i32; 3], inst: &RegionInstance, v: &SparseVolume, truth: &dyn Fn(i32, i32, i32) -> Option<u8>) {
        // (the generator skips what `unstamped` holds: the relief and the other objects only)
        let made = |this: &mut Self| -> Option<Box<[u8; BRICK_CELLS]>> {
            this.edit_stats.2 += 1;
            Some(match this.terrain.as_mut()?.job.generate_node(k as u32, b[0], b[1], b[2], true).ok()?.content {
                NodeContent::Empty => Box::new([0; BRICK_CELLS]),
                NodeContent::Uniform(m) => Box::new([m; BRICK_CELLS]),
                NodeContent::Detailed(c) => c,
            })
        };
        let mut cells: Box<[u8; BRICK_CELLS]>;
        if k == 0 {
            let Some(stored) = self.edits.get(0, b) else { return };
            cells = Box::new(*stored);
            // (made only if a cell of it has no column, and it was not asked: far from the eye it was)
            let mut without = self.edit_queue.bare.remove(&b);
            let o = b.map(|x| x * 16);
            if truth(o[0], o[1], o[2]).is_some() {
                // (its column is there: all of it as the column has it, once for all that left it)
                for (i, c) in cells.iter_mut().enumerate().filter(|c| *c.1 != 0) {
                    *c = truth(o[0] + (i & 15) as i32, o[1] + (i >> 4 & 15) as i32, o[2] + (i >> 8) as i32).unwrap_or(*c);
                }
                if let Some(rt) = self.terrain.as_mut() {
                    rt.remade.insert(b, rt.left.len());
                }
            } else {
                let lo = |a: usize| 0.max(inst.lo[a].floor() as i32 - 1 - o[a]);
                let hi = |a: usize| 16.min(inst.hi[a].ceil() as i32 + 1 - o[a]);
                for z in lo(2)..hi(2) {
                    for y in lo(1)..hi(1) {
                        for x in lo(0)..hi(0) {
                            if instance_cell(v, inst, o[0] + x, o[1] + y, o[2] + z) != 0 {
                                let i = (x + 16 * y + 256 * z) as usize;
                                // (no column there: what the edit emptied stays empty)
                                cells[i] = match truth(o[0] + x, o[1] + y, o[2] + z) {
                                    Some(m) => m,
                                    None if cells[i] == 0 => 0,
                                    None => {
                                        if without.is_none() {
                                            without = made(self);
                                        }
                                        let Some(w) = without.as_ref() else { return };
                                        w[i]
                                    }
                                };
                            }
                        }
                    }
                }
            }
            // (the plants still there keep theirs)
            self.keep_stamped(b, &mut cells);
        } else {
            let Some(m) = made(self) else { return };
            cells = m;
            self.edits.generated_for_edit(k, &mut cells);
            for (o, d) in OCT.iter().enumerate() {
                self.edits.reduce_child(&mut cells, o, k - 1, [2 * b[0] + d[0], 2 * b[1] + d[1], 2 * b[2] + d[2]]);
            }
        }
        self.store_edited(k, b, cells);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
    use tp_scene::{FsAssetSource, LoadedScene, load_scene};

    /// `test-plants` seen from the foot of a pine, among what grows there: those plants, with for each some points of the world where the image has its cells.
    struct Among {
        ctx: GpuContext,
        target: OffscreenTarget,
        r: VoxelRenderer,
        cam: Camera,
        scene: LoadedScene,
        plants: Vec<RegionInstance>,
        cells: Vec<Vec<[f64; 3]>>,
        images: u32,
    }

    /// The volume two of them share.
    fn within(a: &RegionInstance, b: &RegionInstance) -> f64 {
        (0..3).map(|k| (a.hi[k].min(b.hi[k]) - a.lo[k].max(b.lo[k])).max(0.0)).product()
    }

    impl Among {
        /// The land made there down to level `least`; at 0, some images more.
        fn new(least: u8) -> Option<Self> {
            let ctx = GpuContext::for_tests()?;
            let target = OffscreenTarget::new(&ctx.device, 480, 270);
            let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
            let source = FsAssetSource::new(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
            let scene = load_scene("test-plants", &source).expect("load scene");
            let mut cam = r.load_scene(&ctx, &scene).expect("renderer load_scene");
            let rt = r.tree_lod.terrain.as_mut().unwrap();
            let origin = rt.origin;
            let about = scene.description.camera.as_ref().expect("its camera").target;
            let mid = [0, 1, 2].map(|a| (about[a] - origin[a]) * 100.0);
            let pine = rt.job.instances_in_lod(mid.map(|v| v - 3000.0), mid.map(|v| v + 3000.0), 150, false).into_iter().find(|s| s.rule_index == 0).expect("a pine");
            let foot = [0.5 * (pine.lo[0] + pine.hi[0]), pine.lo[1], 0.5 * (pine.lo[2] + pine.hi[2])];
            let e = [foot[0] + 130.0, foot[1] + 180.0, foot[2] + 170.0];
            cam.eye = [0, 1, 2].map(|a| origin[a] + e[a] * 0.01);
            if least == 0 {
                r.warm_up(&ctx, &cam, target.width, target.height, 16).expect("warm_up");
            } else {
                let there = [0, 1, 2].map(|a| origin[a] + foot[a] * 0.01);
                for _ in 0..16 {
                    r.warm_up(&ctx, &cam, target.width, target.height, 1).expect("warm_up");
                    if r.tree_lod.shown_at(there).is_some_and(|c| c.0 <= least) {
                        break;
                    }
                }
            }
            let mut g = Self { ctx, target, r, cam, scene, plants: Vec::new(), cells: Vec::new(), images: 0 };
            for _ in 0..if least == 0 { 40 } else { 0 } {
                g.image();
            }
            let rt = g.r.tree_lod.terrain.as_mut().unwrap();
            g.plants = rt.job.instances_in_lod(e.map(|v| v - 500.0), e.map(|v| v + 500.0), 20, false);
            g.plants.retain(|s| within(s, s) < 5e6);
            for s in &g.plants {
                let v = g.r.tree_lod.terrain.as_mut().unwrap().job.variant_volume(s.rule_index, s.seed, false).unwrap();
                let mut out = Vec::new();
                let [x, y, z] = [0, 1, 2].map(|a| (s.lo[a].floor() as i32)..(s.hi[a].ceil() as i32));
                for (k, (z, y, x)) in z.flat_map(|z| y.clone().map(move |y| (z, y))).flat_map(|(z, y)| x.clone().map(move |x| (z, y, x))).enumerate() {
                    if k % 7 == 0 && instance_cell(&v, s, x, y, z) != 0 {
                        let at = [0, 1, 2].map(|a| origin[a] + (f64::from([x, y, z][a]) + 0.5) * 0.01);
                        out.extend(g.r.tree_lod.shown_at(at).filter(|c| c.1 != 0).map(|_| at));
                    }
                }
                g.cells.push(out);
            }
            Some(g)
        }

        fn image(&mut self) {
            let time = 10.0 + self.images as f32 * 0.016;
            self.r.render_frame(&self.ctx, &self.cam, &self.target.view, self.target.width, self.target.height, time).expect("render_frame");
            let _ = self.ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            self.images += 1;
            std::thread::sleep(std::time::Duration::from_millis(2));
        }

        /// How much of plant `i` the image has.
        fn shown(&self, i: usize) -> f64 {
            self.cells[i].iter().filter(|p| self.r.tree_lod.shown_at(**p).is_some_and(|c| c.1 != 0)).count() as f64 / self.cells[i].len() as f64
        }

        fn leave(&mut self, i: usize) {
            let (s, q) = (&self.plants[i], self.plants[i].rotation);
            let told = Stamped { id: s.id.clone(), rule: s.rule_index, seed: s.seed, column: (s.col_x, s.col_z), position: s.position, rotation: [q.x, q.y, q.z, q.w], dims: s.dims };
            assert!(self.r.tree_lod.unstamp(&told), "it was there");
        }

        /// Plant `i` may leave once batch `n` is back (`u64::MAX`: never, as one whose volume is still being made).
        fn ready_from(&mut self, i: usize, n: u64) {
            let id = &self.plants[i].id;
            self.r.tree_lod.terrain.as_mut().unwrap().unstamping.iter_mut().filter(|u| u.inst.id == *id).for_each(|u| u.since = n);
        }

        fn stands(&self, i: usize) -> bool {
            self.r.tree_lod.stands(&self.plants[i].id)
        }

        /// Images until `done`; the least of plant `i` in them.
        fn until(&mut self, i: usize, most: usize, truth: &dyn Fn(i32, i32, i32) -> Option<u8>, done: impl Fn(&Self) -> bool) -> f64 {
            let mut least = 1.0f64;
            for _ in 0..most {
                self.r.tree_lod.pump_unstamps(3.0, truth);
                self.image();
                least = least.min(self.shown(i));
                if done(self) {
                    return least;
                }
            }
            panic!("not done after {most} images: {}", self.r.tree_lod.leaving());
        }
    }

    /// Two plants told to leave that touch, as the nodes of one gone before them are made again: the first waits for the second, and is in the image all that time, in the nodes. They
    /// were made without it, and it was in no image until it left: what is drawn in its place waited for that.
    #[test]
    fn a_plant_that_waits_to_leave_stays_in_the_nodes_made_again_meanwhile() {
        let Some(mut g) = Among::new(0) else { return };
        // (the one that waits and the one gone first, the most in one another; the one waited for, that touches it)
        let n = g.plants.len();
        let share = |g: &Among, &(a, b): &(usize, usize)| within(&g.plants[a], &g.plants[b]) / within(&g.plants[b], &g.plants[b]);
        let third = |g: &Among, &(a, b): &(usize, usize)| (0..n).find(|&i| i != a && i != b && meet(&g.plants[i], &g.plants[b]));
        let many: Vec<usize> = (0..n).filter(|&i| g.cells[i].len() > 100).collect();
        let two = many.iter().flat_map(|&a| many.iter().map(move |&b| (a, b))).filter(|(a, b)| a != b);
        let two = two.max_by(|a, b| third(&g, a).is_some().cmp(&third(&g, b).is_some()).then(share(&g, a).total_cmp(&share(&g, b)))).expect("two plants");
        assert!(share(&g, &two) > 0.1, "{:.2} of it in the other's box", share(&g, &two));
        let ((gone, waits), late) = (two, third(&g, &two).expect("one that touches it"));
        println!("{} waits for {}, {} gone before it", g.plants[waits].id, g.plants[late].id, g.plants[gone].id);

        g.r.tree_lod.together_s = 60.0;
        g.leave(gone);
        for _ in 0..600 {
            g.r.tree_lod.pump_unstamps(1000.0, &|_, _, _| None);
            if !g.stands(gone) {
                break;
            }
            g.image();
        }
        assert!(!g.stands(gone) && g.r.tree_lod.terrain.as_ref().unwrap().refreshing(), "gone, the nodes it was in still to make again");
        g.leave(waits);
        g.leave(late);
        g.ready_from(late, u64::MAX);
        let from = g.images;
        let least = g.until(waits, 60, &|_, _, _| None, |g| g.images == from + 60);
        assert!(g.stands(waits), "it waits");
        println!("{:.0} % of it in the image at the least while it waits; {}", 100.0 * least, g.r.tree_lod.leaving());

        // (the one waited for never comes: the other leaves without it, and what is to be made again where it stands does not wait for good)
        g.r.tree_lod.together_s = 0.05;
        g.until(waits, 600, &|_, _, _| None, |g| !g.stands(waits) && !g.r.tree_lod.terrain.as_ref().unwrap().refreshing());
        assert!(g.stands(late) && g.r.tree_lod.terrain.as_ref().unwrap().standing(STANDS * g.r.tree_lod.together_s).is_empty());

        // (then it leaves too)
        g.ready_from(late, 0);
        g.until(waits, 600, &|_, _, _| None, |g| g.r.tree_lod.unstamps_waiting() == 0);
        println!("{:.0} % of its cells still have matter, another's", 100.0 * g.shown(waits));
        assert!(least > 0.99, "{:.0} % of it in the image", 100.0 * least);
        assert!([gone, waits, late].iter().all(|&i| !g.stands(i)) && g.shown(waits) < 0.5);
    }

    /// The same where snow comes meanwhile: the nodes it lies in are made again, and were without the plant.
    #[test]
    fn a_plant_that_waits_to_leave_stays_as_the_snow_comes() {
        let Some(mut g) = Among::new(0) else { return };
        let i = (0..g.plants.len()).max_by_key(|&i| g.cells[i].len()).expect("a plant");
        g.r.tree_lod.together_s = 60.0;
        g.leave(i);
        g.ready_from(i, u64::MAX);
        let desc = &g.scene.description;
        let mut weather = tp_scene::weather::Weather::from_value(desc.environment.as_ref().and_then(|e| e.weather.as_ref()), desc.seed);
        weather.add(serde_json::from_str(r#"{"at": 0, "fade": 0, "lying": 14}"#).unwrap());
        g.r.sync_weather(&weather);
        let least = g.until(i, 1500, &|_, _, _| None, |g| g.r.tree_lod.snow_depth() == 14 && g.r.tree_lod.snow_queue_len() == 0);
        println!("{:.0} % of {} in the image at the least as the snow came, {} images", 100.0 * least, g.plants[i].id, g.images);

        // (once it has left, the snow where it stood)
        g.ready_from(i, 0);
        g.until(i, 1500, &|_, _, _| None, |g| {
            let rt = g.r.tree_lod.terrain.as_ref().unwrap();
            g.r.tree_lod.unstamps_waiting() == 0 && rt.snow_held.is_empty() && rt.snow_queue.is_empty()
        });
        assert!(least > 0.99, "{:.0} % of it in the image", 100.0 * least);
        assert!(!g.stands(i) && g.shown(i) < 0.5, "{:.0} % of its cells still have matter", 100.0 * g.shown(i));
    }

    /// The same in a crater dug under it, the land there still coarse: the finer nodes the crater asks for, those over them, and its own bricks, were made without the plant.
    #[test]
    fn a_plant_that_waits_to_leave_stays_in_the_crater_dug_under_it() {
        // (as one nobody cut: the finer nodes have fewer of the cells the coarse ones showed, a leaf a cell thin is in none of 2 cm)
        let Some(uncut) = over_a_crater(false) else { return };
        let Some(least) = over_a_crater(true) else { return };
        assert!(uncut > 0.5 && least > uncut - 0.01, "{:.0} % of it in the image, {:.0} % of one nobody cut", 100.0 * least, 100.0 * uncut);
    }

    /// What is left of a plant in the image at the least over 90 images, a crater 1 m across dug at its foot; `cut`: told to leave, and waiting all that time.
    fn over_a_crater(cut: bool) -> Option<f64> {
        let mut g = Among::new(3)?;
        let i = (0..g.plants.len()).max_by_key(|&i| g.cells[i].len()).expect("a plant");
        let s = &g.plants[i];
        let foot = [0.5 * (s.lo[0] + s.hi[0]), s.lo[1], 0.5 * (s.lo[2] + s.hi[2])].map(|v| v.round() as i32);
        let mut w = tp_world::VoxelWorld::from_loaded_scene(&g.scene);
        w.focus = glam::DVec3::from_array(g.cam.eye);
        for _ in 0..3000 {
            w.step(tp_world::FIXED_DT);
            if [-60, 60].iter().all(|d| w.terrain.terrain_cell(foot[0] + d, foot[1], foot[2] + d).is_some()) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        const R: i32 = 50;
        let deep = |x: i32, y: i32, z: i32| (x - foot[0]).pow(2) + (y - foot[1]).pow(2) + (z - foot[2]).pow(2) < R * R;
        let truth = |x: i32, y: i32, z: i32| w.terrain.terrain_cell(x, y, z).map(|m| if deep(x, y, z) { 0 } else { m });
        let mut edits = Vec::new();
        let [x, y, z] = foot.map(|v| (v - R).div_euclid(16)..=(v + R).div_euclid(16));
        for b in z.flat_map(|z| y.clone().map(move |y| (z, y))).flat_map(|(z, y)| x.clone().map(move |x| [x, y, z])) {
            let of = |n: i32| [b[0] * 16 + (n & 15), b[1] * 16 + (n >> 4 & 15), b[2] * 16 + (n >> 8)];
            if (0..4096).map(of).any(|[x, y, z]| deep(x, y, z) && w.terrain.terrain_cell(x, y, z).is_some_and(|m| m != 0)) {
                let mut cells = Box::new([0u8; BRICK_CELLS]);
                (0..4096).for_each(|n| cells[n as usize] = { let [x, y, z] = of(n); truth(x, y, z).unwrap_or(0) });
                edits.push((b, NodeContent::Detailed(cells)));
            }
        }
        assert!(edits.len() > 20, "{} bricks dug", edits.len());

        if cut {
            g.r.tree_lod.together_s = 60.0;
            g.leave(i);
            g.ready_from(i, u64::MAX);
        }
        g.r.tree_lod.queue_terrain_edits(edits);
        let from = g.images;
        let least = g.until(i, 90, &truth, |g| g.images == from + 90);
        let under = [0, 1, 2].map(|a| g.r.tree_lod.terrain.as_ref().unwrap().origin[a] + (f64::from(foot[a] - [0, 30, 0][a]) + 0.5) * 0.01);
        println!("{:.0} % of {} in the image at the least over its crater, cut: {cut}; under it {:?}", 100.0 * least, g.plants[i].id, g.r.tree_lod.shown_at(under));
        assert!(g.r.tree_lod.shown_at(under).is_some_and(|c| c.1 == 0), "the crater open: {:?}", g.r.tree_lod.shown_at(under));
        if !cut {
            return Some(least);
        }

        // (once it has left, the crater alone)
        g.ready_from(i, 0);
        g.until(i, 1500, &truth, |g| g.r.tree_lod.unstamps_waiting() == 0 && g.r.tree_lod.edit_queue.settled());
        assert!(g.r.tree_lod.shown_at(under).is_some_and(|c| c.1 == 0), "the crater open: {:?}", g.r.tree_lod.shown_at(under));
        assert!(!g.stands(i) && g.shown(i) < 0.5, "{:.0} % of its cells still have matter", 100.0 * g.shown(i));
        Some(least)
    }
}
