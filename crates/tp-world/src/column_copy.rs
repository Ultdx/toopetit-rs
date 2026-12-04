//! A column as generated, in runs (`TerrainField.copies`, `copyColumn`): made with the column by the thread that generated it,
//! kept with it while it is loaded, then in the stream's copies when it leaves (the least recently left forgotten past a byte
//! budget); a column wanted again is decoded from its copy instead of generated (by the stream's threads when it has them),
//! then carved by the craters as a generated one is. Never its edits, craters or growth: the column as its generator makes it
//! (a vehicle's circuit asked the same columns at each lap).

use tp_math::IVec3;
use tp_voxel::{BRICK_CELLS, Brick, BrickKey, SparseVolume, decode_brick_rle, encode_brick_rle};

use crate::terrain_stream::COL_SIDE;

/// A column as generated, its bricks in runs end to end.
pub struct ColumnCopy {
    pub y_min_cm: i32,
    pub height: i32,
    pub under: Option<(i32, u8)>,
    /// Rounded snow depth (cm) this copy was generated with.
    pub snow: i32,
    /// Whether this copy was generated shallow (without cave depth, `SHALLOW_FAR`).
    pub shallow: bool,
    /// Number of oracle terrain craters already carved into this copy at generation time.
    pub craters: usize,
    solid: u64,
    runs: Vec<u8>,
    /// Each detailed brick: its key, where its runs end, its solid cells.
    detailed: Vec<(BrickKey, u32, u32)>,
    uniform: Vec<(BrickKey, u8)>,
}

impl ColumnCopy {
    /// The copy of a column's volume as generated.
    pub fn of(
        volume: &SparseVolume,
        y_min_cm: i32,
        under: Option<(i32, u8)>,
        snow: i32,
        shallow: bool,
        craters: usize,
    ) -> Self {
        let mut runs = Vec::with_capacity(volume.bricks.len() * 256);
        let mut detailed = Vec::with_capacity(volume.bricks.len());
        for (&k, b) in &volume.bricks {
            encode_brick_rle(&b.cells, &mut runs);
            detailed.push((k, runs.len() as u32, volume.brick_count_ref(k)));
        }
        let uniform = volume.uniform.iter().map(|(&k, &m)| (k, m)).collect();
        Self {
            y_min_cm,
            height: volume.dims.y,
            under,
            snow,
            shallow,
            craters,
            solid: volume.solid_count,
            runs,
            detailed,
            uniform,
        }
    }

    /// The bytes it holds.
    pub fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.runs.len() + self.detailed.len() * 12 + self.uniform.len() * 16
    }

    /// The column's volume again, as generated.
    pub fn volume(&self) -> SparseVolume {
        let mut v = SparseVolume::new(IVec3::new(COL_SIDE, self.height, COL_SIDE));
        let mut from = 0usize;
        for &(k, end, solid) in &self.detailed {
            let mut cells = Box::new([0u8; BRICK_CELLS]);
            decode_brick_rle(&self.runs[from..end as usize], &mut cells);
            from = end as usize;
            v.bricks.insert(k, Brick::from_box(cells));
            v.counts.insert(k, solid);
        }
        // (a column's uniform bricks are whole: 64 × 64 wide, its height a multiple of 64)
        for &(k, m) in &self.uniform {
            v.uniform.insert(k, m);
            v.counts.insert(k, BRICK_CELLS as u32);
        }
        // (as `SparseVolume::from_generator` leaves it)
        v.solid_count = self.solid;
        v.revision = 1;
        v
    }
}
