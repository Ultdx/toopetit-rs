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
//! - where an edit is stored (the edits waiting there applied first), only the object's cells change, to what the world's column holds there (the column never held the object,
//!   and a crater dug in it is in it, not in the generator), and the edited nodes over it are made again from the generator and from
//!   their edited children.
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
use tp_voxel::{BRICK_CELLS, NodeCellsRef, NodeContent, SparseVolume, ThinMode, reduce_octant};

use crate::objects::Stamped;
use crate::tree_lod::{OCT, RenderTreeLod};

/// A parent whose children are made again: its node and stamp, its level and brick, its distance from the eye (in its cells).
pub(crate) type Refresh = (usize, u32, u8, [i32; 3], f64);

/// A scattered object being taken out: its instance record and its variant.
pub(crate) struct Unstamping {
    inst: RegionInstance,
    volume: Arc<SparseVolume>,
    /// The generator's batches taken in when it began: the one in flight then may still hold it.
    since: u64,
    /// The edited nodes its matter reaches, the finest first, still to make again; `None` until the tree is walked.
    edited: Option<VecDeque<(u8, [i32; 3])>>,
    /// Those made again.
    made: FxHashSet<(u8, [i32; 3])>,
}

/// The level-0 bricks the box of `inst` meets, from the first to past the last, one wider.
fn bricks_of(inst: &RegionInstance) -> ([i32; 3], [i32; 3]) {
    ([0, 1, 2].map(|a| (inst.lo[a] / 16.0).floor() as i32 - 1), [0, 1, 2].map(|a| (inst.hi[a] / 16.0).ceil() as i32 + 1))
}

impl RenderTreeLod {
    /// Whether scattered object `id` was taken out of the terrain's tree (or there is no terrain).
    pub fn unstamped(&self, id: &str) -> bool {
        self.terrain.as_ref().is_none_or(|rt| rt.job.unstamped.contains(id))
    }

    /// Scattered object `o` taken out of the terrain's tree (`unstamp`): no node made from now on holds it, and it leaves those there
    /// (`pump_unstamps`). False if it was out already.
    pub fn unstamp(&mut self, o: &Stamped) -> bool {
        let Some(rt) = self.terrain.as_mut() else { return false };
        if !rt.job.unstamped.insert(o.id.clone()) {
            return false;
        }
        rt.left.push(o.clone());
        let q = o.rotation;
        let inst = rt.job.instance_of(&o.id, o.rule, o.seed, o.column, o.position, DQuat::from_xyzw(q[0], q[1], q[2], q[3]), o.dims);
        let Ok(volume) = rt.job.variant_volume(o.rule, o.seed, false) else { return true };
        rt.unstamping.push(Unstamping { inst, volume, since: self.harvested, edited: None, made: FxHashSet::default() });
        true
    }

    /// Nodes of the scattered objects being taken out, still to make again.
    pub fn unstamps_waiting(&self) -> usize {
        self.terrain.as_ref().map_or(0, |rt| {
            rt.refresh_queue.len() + rt.unstamping.iter().map(|u| u.edited.as_ref().map_or(1, |e| e.len().max(1))).sum::<usize>()
        })
    }

    /// The scattered objects being taken out leave the tree's nodes, for `ms` at most; `truth` reads the world's terrain at a voxel of the
    /// terrain's frame (None where no column is loaded). Returns the nodes left.
    pub fn pump_unstamps(&mut self, ms: f64, truth: &dyn Fn(i32, i32, i32) -> Option<u8>) -> usize {
        let start = Instant::now();
        let mut list = match self.terrain.as_mut() {
            Some(rt) => std::mem::take(&mut rt.unstamping),
            None => return 0,
        };
        list.retain_mut(|u| {
            if start.elapsed().as_secs_f64() * 1e3 > ms {
                return true;
            }
            // (the batch in flight when it began was made with it: in the tree before the tree is walked; and the edits waiting there, a
            // crater's that cut it, applied: the nodes over them would keep it as they are reduced)
            if u.edited.is_none() {
                let (lo, hi) = bricks_of(&u.inst);
                if self.generating() && self.harvested == u.since || self.edit_queue.waits_within(lo, hi) {
                    return true;
                }
                u.edited = Some(self.leave_nodes(&u.inst));
            }
            let edited = u.edited.as_mut().unwrap();
            while let Some((k, b)) = edited.pop_front() {
                self.remake_edited(k, b, &u.inst, &u.volume, truth);
                u.made.insert((k, b));
                if start.elapsed().as_secs_f64() * 1e3 > ms {
                    return true;
                }
            }
            // (its nodes all made again: those edited since, reduced from nodes that still held it)
            let (lo, hi) = bricks_of(&u.inst);
            if self.terrain.as_ref().is_some_and(|rt| rt.refreshing()) || self.edit_queue.waits_within(lo, hi) {
                return true;
            }
            edited.extend(self.edited_under(&u.inst).into_iter().filter(|n| !u.made.contains(n)));
            !edited.is_empty()
        });
        if let Some(rt) = self.terrain.as_mut() {
            list.append(&mut rt.unstamping);
            rt.unstamping = list;
        }
        self.unstamps_waiting()
    }

    /// The resident nodes the matter of `inst` reaches: those nothing else fills emptied, the parents of the others queued to be made
    /// again. Returns the edited ones, the finest first.
    fn leave_nodes(&mut self, inst: &RegionInstance) -> VecDeque<(u8, [i32; 3])> {
        let mut edited = Vec::new();
        let Some(rt) = self.terrain.as_mut() else { return edited.into() };
        let g = rt.origin;
        // (the sun's shadows there traced again)
        let at = |v: [f64; 3]| [0, 1, 2].map(|a| (g[a] + v[a] * 0.01) as f32);
        let (lo, hi) = (at(inst.lo), at(inst.hi));
        self.sun_dirty_boxes.push([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]);

        // (the objects whose box meets its own, and the edits under it)
        let others = rt.job.instances_in_lod(inst.lo, inst.hi, 0, false);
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
            if again {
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
        // (furthest first, taken from the end)
        if let Some(rt) = self.terrain.as_mut() {
            rt.refresh_queue.sort_by(|a, b| b.4.total_cmp(&a.4));
        }
        edited.sort_unstable();
        edited.dedup();
        edited.into()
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
        let Some(rt) = self.terrain.as_mut() else { return };
        // (the generator skips what `unstamped` holds: the relief and the other objects only)
        let Ok(made) = rt.job.generate_node(k as u32, b[0], b[1], b[2], true) else { return };
        let mut cells: Box<[u8; BRICK_CELLS]> = match made.content {
            NodeContent::Empty => Box::new([0; BRICK_CELLS]),
            NodeContent::Uniform(m) => Box::new([m; BRICK_CELLS]),
            NodeContent::Detailed(c) => c,
        };
        if k == 0 {
            let Some(stored) = self.edits.get(0, b) else { return };
            let without = std::mem::replace(&mut cells, Box::new(*stored));
            let o = b.map(|x| x * 16);
            let lo = |a: usize| 0.max(inst.lo[a].floor() as i32 - 1 - o[a]);
            let hi = |a: usize| 16.min(inst.hi[a].ceil() as i32 + 1 - o[a]);
            for z in lo(2)..hi(2) {
                for y in lo(1)..hi(1) {
                    for x in lo(0)..hi(0) {
                        if instance_cell(v, inst, o[0] + x, o[1] + y, o[2] + z) != 0 {
                            let i = (x + 16 * y + 256 * z) as usize;
                            // (no column there: what the edit emptied stays empty)
                            cells[i] = truth(o[0] + x, o[1] + y, o[2] + z).unwrap_or(if cells[i] == 0 { 0 } else { without[i] });
                        }
                    }
                }
            }
            // (the plants still there keep theirs)
            self.keep_stamped(b, &mut cells);
        } else {
            for (o, d) in OCT.iter().enumerate() {
                if let Some(c) = self.edits.get(k - 1, [2 * b[0] + d[0], 2 * b[1] + d[1], 2 * b[2] + d[2]]) {
                    reduce_octant(&mut cells, o, NodeCellsRef::Detailed(c), ThinMode::Off);
                }
            }
        }
        self.store_edited(k, b, cells);
    }
}
