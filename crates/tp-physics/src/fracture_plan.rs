//! The plans of a fracture (`VoxelWorld.fractureBody`, `voxel-world.ts`): what a blast breaks around it, or a body hit hard breaks whole,
//! from the matter's `fracture`; and the scene's limits on what comes of it.

use glam::DVec3;
use tp_math::{js_cbrt, js_round};
use tp_voxel::materials::FractureSpec;

use crate::fracture::{FractureMask, FracturePlan};

/// The edge of what a blast breaks (`BLAST_ROUGH`).
pub const BLAST_ROUGH: f64 = 0.3;
/// A piece with no body under this many cells is a lump (`LUMP_CELLS`).
pub const LUMP_CELLS: usize = 65_536;

/// How many pieces a fracture makes and how many of them are bodies, or fly (the world's `fracture…`, `blast…`, `fragmentBudget`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FractureSettings {
    /// The most pieces of a fracture, and of a blast's.
    pub pieces: usize,
    pub blast_pieces: usize,
    /// The most bodies of a fracture, of a blast's, and of the world's fragments.
    pub bodies: usize,
    pub blast_bodies: usize,
    pub budget: usize,
    /// The most pieces that fly without a body.
    pub chunks: usize,
    /// The pieces each of a blast's seeds within half its reach is split in.
    pub blast_split: usize,
    /// The blasts' fractures waiting in one regional object at most (two in any other).
    pub regional: usize,
}

impl Default for FractureSettings {
    fn default() -> Self {
        Self { pieces: 48, blast_pieces: 16, bodies: 12, blast_bodies: 4, budget: 16, chunks: 36, blast_split: 3, regional: 4 }
    }
}

/// The seed of a fracture at `point` (cells): the world's, its step, the place.
pub fn plan_seed(point: DVec3, tick: u64, world_seed: u32) -> u32 {
    let at = js_round(point.x) + 73.0 * js_round(point.y) + 179.0 * js_round(point.z);
    (tick as u32).wrapping_add(1).wrapping_mul(0x9e37_79b1) ^ (at as i64 as u32).wrapping_mul(0x85eb_ca6b) ^ world_seed
}

/// What a blast at `local` (m, in the object) breaks within `reach` m: its `core` (m) the crater's, or the cells of a structure's wave
/// only (`mask`: all of them, with a plain edge).
pub fn blast_plan(f: &FractureSpec, s: &FractureSettings, local: DVec3, reach: f64, core: f64, mask: Option<FractureMask>, tick: u64, seed: u32) -> FracturePlan {
    let point = DVec3::new(local.x * 100.0, local.y * 100.0, local.z * 100.0);
    let split = if mask.is_some() { 0 } else { s.blast_split };
    FracturePlan {
        point,
        reach: reach * 100.0,
        fine: reach * 100.0,
        spacing: (f.piece[0] + f.piece[1]) / 2.0,
        most: if mask.is_some() { s.pieces } else { s.blast_pieces },
        seed: plan_seed(point, tick, seed),
        coarse: false,
        rough: if mask.is_some() { 0.0 } else { BLAST_ROUGH },
        mask,
        core: core * 100.0,
        split,
        split_reach: (split > 0).then_some(reach * 50.0),
    }
}

/// A body of `count` cells hit at `local` (m, in it) with `energy` J, broken whole: its pieces the matter's own near the blow, larger
/// beyond; by whole bricks when large.
pub fn whole_plan(f: &FractureSpec, s: &FractureSettings, local: DVec3, energy: f64, count: usize, bodies: usize, tick: u64, seed: u32) -> FracturePlan {
    let point = DVec3::new(local.x * 100.0, local.y * 100.0, local.z * 100.0);
    let coarse = count > s.bodies * LUMP_CELLS;
    FracturePlan {
        point,
        reach: f64::INFINITY,
        fine: f.piece[1].max((f.piece[1] * js_cbrt(energy / f.energy)).min(300.0)),
        spacing: (f.piece[0] + f.piece[1]) / 2.0,
        most: if coarse { bodies + s.chunks } else { s.pieces },
        seed: plan_seed(point, tick, seed),
        coarse,
        mask: None,
        rough: 0.0,
        core: 0.0,
        split: 0,
        split_reach: None,
    }
}
