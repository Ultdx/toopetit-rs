//! Units conversion helpers (Phase 21 SDK — `units.ts` parity).

use serde::{Deserialize, Serialize};
use tp_math::IVec3;
use tp_voxel::VOXEL;

pub use tp_voxel::VOXEL as VOXEL_SIZE;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Unit {
    M,
    Cm,
    Voxels,
}

impl Unit {
    #[inline]
    pub const fn metres(self) -> f64 {
        match self {
            Unit::M => 1.0,
            Unit::Cm => 0.01,
            Unit::Voxels => VOXEL,
        }
    }
}

#[inline]
pub fn convert(value: f64, from: Unit, to: Unit) -> f64 {
    value * (from.metres() / to.metres())
}

#[inline]
pub fn convert_vec3(value: [f64; 3], from: Unit, to: Unit) -> [f64; 3] {
    let k = from.metres() / to.metres();
    [value[0] * k, value[1] * k, value[2] * k]
}

#[inline]
pub fn to_meters(value: f64, from: Unit) -> f64 {
    convert(value, from, Unit::M)
}

#[inline]
pub fn to_centimeters(value: f64, from: Unit) -> f64 {
    convert(value, from, Unit::Cm)
}

#[inline]
pub fn to_voxels(value: f64, from: Unit) -> f64 {
    convert(value, from, Unit::Voxels)
}

/// Voxel cell holding a local-frame point (metres).
#[inline]
pub fn cell_of(local: [f64; 3]) -> IVec3 {
    IVec3::new(
        (local[0] / VOXEL).floor() as i32,
        (local[1] / VOXEL).floor() as i32,
        (local[2] / VOXEL).floor() as i32,
    )
}

/// Local-frame center of a voxel cell (metres).
#[inline]
pub fn cell_centre(cell: IVec3) -> [f64; 3] {
    [
        (cell.x as f64 + 0.5) * VOXEL,
        (cell.y as f64 + 0.5) * VOXEL,
        (cell.z as f64 + 0.5) * VOXEL,
    ]
}
