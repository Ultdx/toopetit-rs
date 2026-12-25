//! Crowns drawn in fronds near the eye: their voxels are air to the view's rays there, and whole to every other ray (the sun's, the
//! sky's), which stops at their cells of 4 cm (the nodes of 1 and 2 cm hold their wood alone, `TerrainChunkJob::set_bare`). A departure
//! from the oracle, which draws its fronds over its crowns.
//!
//! The tree's occupancy masks count the crowns: a view ray going through one went down into each of its emptied nodes. These masks, read
//! by the view's rays alone, do not count them.

use rustc_hash::FxHashSet;
use tp_voxel::{BrickTree, clear_around, raise_occupancy, subblock_mask};

#[derive(Default)]
pub(crate) struct CrownMasks {
    /// The entries of the crowns, and whether there is one.
    entries: Vec<bool>,
    pub on: bool,
    mask: Vec<u32>,
    own: Vec<u32>,
    gpu: Vec<u32>,
    dirty: FxHashSet<usize>,
    /// The nodes of 4 cm cells holding one: a ray that sees the crowns stops there.
    holding: FxHashSet<usize>,
}

impl CrownMasks {
    pub fn set(&mut self, crowns: &[Option<u8>]) {
        *self = Self::default();
        self.entries = vec![false; 256];
        for &c in crowns.iter().flatten() {
            self.entries[c as usize] = true;
            self.on = true;
        }
    }

    /// Room for `nodes` nodes ([`BrickTree::reserve`]).
    pub fn reserve(&mut self, nodes: usize) {
        if self.on {
            self.mask.reserve_exact((nodes * 2).saturating_sub(self.mask.len()));
            self.own.reserve_exact((nodes * 2).saturating_sub(self.own.len()));
            self.gpu.reserve_exact((nodes * 4).saturating_sub(self.gpu.len()));
        }
    }

    /// The sub-blocks of node `id` with matter but its crowns; `None` when it holds none.
    fn without(&self, store: &BrickTree, id: usize) -> Option<[u32; 2]> {
        match store.kind[id] {
            _ if store.level[id] < 2 => None,
            0 => None,
            m if m > 0 => self.entries[m as usize].then_some([0, 0]),
            _ => {
                let cells = store.cells(id)?;
                if !cells.iter().any(|&m| self.entries[m as usize]) {
                    return None;
                }
                let mut left = cells.into_owned();
                left.iter_mut().filter(|m| self.entries[**m as usize]).for_each(|m| *m = 0);
                Some(subblock_mask(&left))
            }
        }
    }

    /// The masks of the nodes that changed, and of those over them; `own`: the nodes' own cells, crowns counted (`occupancy`).
    pub fn update(&mut self, store: &BrickTree, changed: &[usize], own: &[u32], nodes: Option<&[i32]>) {
        if !self.on {
            return;
        }
        self.mask.resize(own.len(), 0);
        self.own.resize(own.len(), 0);
        self.gpu.resize(own.len() * 2, 0);
        for &id in changed {
            // Edited ancestors hold real materials, even at the byte of a frond alias.
            let without = if nodes.is_some_and(|rows| rows[4 * id + 2] < -1) { None } else { self.without(store, id) };
            if without.is_some() && store.level[id] == 2 {
                self.holding.insert(id);
            } else {
                self.holding.remove(&id);
            }
            let [lo, hi] = without.unwrap_or([own[2 * id], own[2 * id + 1]]);
            (self.own[2 * id], self.own[2 * id + 1]) = (lo, hi);
        }
        raise_occupancy(store, changed.to_vec(), &mut self.mask, &self.own, Some(&mut self.dirty));
        for &id in &self.dirty {
            let (lo, hi) = (self.mask[2 * id], self.mask[2 * id + 1]);
            let [ca, cb] = clear_around(lo, hi);
            self.gpu[4 * id..4 * id + 4].copy_from_slice(&[lo, hi, ca, cb]);
        }
    }

    /// Does a ray that sees the crowns stop at node `id`?
    pub fn stops(&self, id: usize) -> bool {
        self.holding.contains(&id)
    }

    /// The masks that changed sent after the others, `at` nodes further in `buffer`; all of the first `count` when `whole`.
    pub fn upload(&mut self, queue: &wgpu::Queue, buffer: &wgpu::Buffer, at: usize, count: usize, whole: bool) {
        if !self.on {
            return;
        }
        let end = (count * 4).min(self.gpu.len());
        if whole || self.dirty.len() * 4 >= count {
            queue.write_buffer(buffer, at as u64 * 16, bytemuck::cast_slice(&self.gpu[..end]));
        } else {
            for (lo, hi) in crate::tree_lod::coalesce_dirty_runs(&self.dirty, count) {
                queue.write_buffer(buffer, (at + lo) as u64 * 16, bytemuck::cast_slice(&self.gpu[lo * 4..hi * 4]));
            }
        }
        self.dirty.clear();
    }
}
