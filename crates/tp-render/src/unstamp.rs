//! Scattered objects taken out of the terrain's render tree (`tree-lod.ts`: `stamped`, `unstamp`; phase 11.5).
//!
//! A scattered object is stamped into the tree's nodes by the generator and not drawn as an object while it is intact (static,
//! unwritten, in place). At its first change it is taken out of the tree and drawn as an object: one representation at a time.
//! Its id joins the generator's `unstamped` (no node made after stamps it again); the level-0 bricks under its variant's occupied
//! bricks (`instanceBricks`) are made again without it, the relief and the other objects there again, and go to the tree as edits
//! (`queue_terrain_edits`: stored, written into the resident nodes, reduced into every ancestor, so a felled tree leaves the coarse
//! nodes too). Where an edit is already stored for a brick, only the object's cells change, to what the world's column holds there
//! (the column never held the object, and a crater dug in it is in it, not in the generator).
//!
//! The oracle makes those bricks on its GPU generator; here they are made on the CPU, a few milliseconds a frame (`pump_unstamps`),
//! the bricks nearest the eye first (the blow shows there). Not ported: the oracle's wait for the object's own tree to be whole for
//! the eye before taking it out (session 67, `unstampWhole`), so a tree hit by an axe may blink while its own tree arrives.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use glam::DQuat;
use tp_scene::RegionInstance;
use tp_scene::scatter::instance_cell;
use tp_voxel::{BRICK_CELLS, NodeContent, SparseVolume};

use crate::tree_lod::RenderTreeLod;

/// A scattered object being taken out: its instance record, its variant and the bricks left to make again.
pub(crate) struct Unstamping {
    inst: RegionInstance,
    volume: Arc<SparseVolume>,
    bricks: VecDeque<[i32; 3]>,
}

/// A scattered object as the world knows it (`instanceOf`'s inputs): its id (the generator's instance id), rule, seed, column, the
/// pose it was stamped at (world metres) and its dimensions (voxels).
pub struct ScatteredObject<'a> {
    pub id: &'a str,
    pub rule: usize,
    pub seed: i32,
    pub column: (i32, i32),
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub dims: [i32; 3],
}

impl RenderTreeLod {
    /// Whether scattered object `id` was taken out of the terrain's tree (or there is no terrain).
    pub fn unstamped(&self, id: &str) -> bool {
        self.terrain.as_ref().is_none_or(|rt| rt.job.unstamped.contains(id))
    }

    /// Scattered object `o` taken out of the terrain's tree (`unstamp`): its bricks queued to be made again without it, the
    /// nearest `eye` (world metres) first. False if it was out already.
    pub fn unstamp(&mut self, o: &ScatteredObject, eye: Option<[f64; 3]>) -> bool {
        let Some(rt) = self.terrain.as_mut() else { return false };
        if !rt.job.unstamped.insert(o.id.to_string()) {
            return false;
        }
        let q = o.rotation;
        let inst = rt.job.instance_of(o.id, o.rule, o.seed, o.column, o.position, DQuat::from_xyzw(q[0], q[1], q[2], q[3]), o.dims);
        let (Ok(volume), Ok(mut list)) = (rt.job.variant_volume(o.rule, o.seed, false), rt.job.instance_bricks(&inst)) else {
            return true;
        };
        if let Some(e) = eye {
            let g = rt.origin;
            let e = [(e[0] - g[0]) / 0.01, (e[1] - g[1]) / 0.01, (e[2] - g[2]) / 0.01];
            let far = |b: &[i32; 3]| (0..3).map(|a| (b[a] as f64 * 16.0 + 8.0 - e[a]).powi(2)).sum::<f64>();
            list.sort_by(|a, b| far(a).total_cmp(&far(b)));
        }
        rt.unstamping.push(Unstamping { inst, volume, bricks: list.into() });
        true
    }

    /// Bricks of the scattered objects being taken out, still to make again.
    pub fn unstamps_waiting(&self) -> usize {
        self.terrain.as_ref().map_or(0, |rt| rt.unstamping.iter().map(|u| u.bricks.len()).sum())
    }

    /// The bricks of the scattered objects being taken out made again for `ms` at most and queued as the terrain's edits; `truth`
    /// reads the world's terrain at a voxel of the terrain's frame (None where no column is loaded). Returns the bricks left.
    pub fn pump_unstamps(&mut self, ms: f64, truth: &dyn Fn(i32, i32, i32) -> Option<u8>) -> usize {
        let start = Instant::now();
        let mut out: Vec<([i32; 3], NodeContent)> = Vec::new();
        if let Some(rt) = self.terrain.as_mut() {
            while let Some(u) = rt.unstamping.first_mut() {
                let Some(b) = u.bricks.pop_front() else {
                    rt.unstamping.remove(0);
                    continue;
                };
                // (the generator skips what `unstamped` holds: the relief and the other objects only)
                let Ok(g) = rt.job.generate_node(0, b[0], b[1], b[2], true) else { continue };
                // (an edit still waiting is the latest: read from the store alone, the crater of the blast that changed the object was not
                // there yet, and the relief came back whole over it for good, in blocks of 16 cm)
                let content = match self.edit_queue.cells(b).or_else(|| self.edits.get(0, b).map(|c| Box::new(*c))) {
                    None => g.content,
                    Some(stored) => {
                        let without: Box<[u8; BRICK_CELLS]> = match g.content {
                            NodeContent::Empty => Box::new([0; BRICK_CELLS]),
                            NodeContent::Uniform(m) => Box::new([m; BRICK_CELLS]),
                            NodeContent::Detailed(c) => c,
                        };
                        let mut cells = stored;
                        let (inst, v) = (&u.inst, &*u.volume);
                        let o = [b[0] * 16, b[1] * 16, b[2] * 16];
                        let lo = |a: usize| 0.max(inst.lo[a].floor() as i32 - 1 - o[a]);
                        let hi = |a: usize| 16.min(inst.hi[a].ceil() as i32 + 1 - o[a]);
                        for z in lo(2)..hi(2) {
                            for y in lo(1)..hi(1) {
                                for x in lo(0)..hi(0) {
                                    if instance_cell(v, inst, o[0] + x, o[1] + y, o[2] + z) != 0 {
                                        let i = (x + 16 * y + 256 * z) as usize;
                                        cells[i] = truth(o[0] + x, o[1] + y, o[2] + z).unwrap_or(if cells[i] == 0 { 0 } else { without[i] });
                                    }
                                }
                            }
                        }
                        NodeContent::Detailed(cells)
                    }
                };
                out.push((b, content));
                if start.elapsed().as_secs_f64() * 1e3 > ms {
                    break;
                }
            }
        }
        if !out.is_empty() {
            self.queue_terrain_edits(out);
        }
        self.unstamps_waiting()
    }
}
