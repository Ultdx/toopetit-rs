//! Vehicle plastic crushing, denting, terrain furrowing, rim berms, and brittle/wood tearing
//! (`dent.ts` + `plastic.ts` + `plough.ts` + `tear.ts` + `berm.ts`, Phase 31).
//!
//! Preserves Campbell's crash-energy law (`E = 0.5 * k * C²`, `k = 1 MN/m`), mass-conserving
//! plastic inward voxel displacement, jagged steel/wood tearing along grain fibers, and snow/soil
//! hull furrowing with displaced rim berms.

use glam::{DVec3, IVec3};
use tp_voxel::{Palette, SparseVolume};

/// Standard Campbell automotive crush stiffness (`1 MN/m`).
pub const CAMPBELL_STIFFNESS: f64 = 1.0e6;

/// The reach (m) of a break of brittle matter by a blow of `energy_j` J (`breakReach`): a car at 10 m/s (65 kJ) through a pane 1.1 m,
/// a stone of 2 kg at 5 m/s 17 cm; 2 m at most.
#[inline]
pub fn break_reach(energy_j: f64) -> f64 {
    (0.15 + 0.12 * (energy_j.max(0.0) / 1000.0).sqrt()).min(2.0)
}

/// A dent's size (m, [`dent_size`]): its depth, its radius across, the zone pressed behind it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DentSize {
    pub depth: f64,
    pub radius: f64,
    pub zone: f64,
}

/// A dent's size from the energy of the blow (J, ½ m Δv² of the body dented) and its mass (kg) (`dentSize`): its depth by Campbell's
/// E = ½ k C² (k = 1 MN/m × mass / 1 300, 0.2 of it at least; 54 cm for a car at 15 m/s), 1 m at most.
#[inline]
pub fn dent_size(energy: f64, mass: f64) -> DentSize {
    let k = CAMPBELL_STIFFNESS * (mass / 1300.0).max(0.2);
    let depth = ((2.0 * energy.max(0.0)) / k).sqrt().min(1.0);
    DentSize { depth, radius: (0.3 + 0.9 * depth).min(1.2), zone: 2.0 * depth + 0.1 }
}

/// Plastic crush depth (metres) from Campbell's law `E = 0.5 * k * C²`.
#[inline]
pub fn campbell_crush_depth(energy_j: f64, stiffness: f64) -> f64 {
    ((2.0 * energy_j.max(0.0)) / stiffness.max(1e4)).sqrt().min(1.2)
}

/// Summary of a plastic crush or dent pass on a vehicle volume.
#[derive(Debug, Clone, Copy, Default)]
pub struct CrushResult {
    pub voxels_moved: usize,
    pub voxels_shattered: usize,
    pub crush_depth_m: f64,
}

/// Plastically crush voxels of `vol` inward along unit local direction `into_dir` from impact
/// point `local_point` (metres) over radius `reach_m`, preserving ductile metal mass while
/// shattering brittle glass (`mat.brittle`) encountered in the crush zone.
pub fn crush_volume_plastic(
    vol: &mut SparseVolume,
    local_point: DVec3,
    into_dir: DVec3,
    reach_m: f64,
    energy_j: f64,
    palette: &Palette,
) -> CrushResult {
    let dir = into_dir.normalize_or_zero();
    if dir == DVec3::ZERO || reach_m <= 0.01 {
        return CrushResult::default();
    }
    let depth_m = campbell_crush_depth(energy_j, CAMPBELL_STIFFNESS).min(reach_m * 0.85);
    let max_shift_vox = (depth_m * 100.0).round() as i32;
    if max_shift_vox <= 0 {
        return CrushResult::default();
    }

    let c = local_point * 100.0;
    let r = reach_m * 100.0;
    let dims = vol.dims;
    let lo = IVec3::new(
        (c.x - r).floor().max(0.0) as i32,
        (c.y - r).floor().max(0.0) as i32,
        (c.z - r).floor().max(0.0) as i32,
    );
    let hi = IVec3::new(
        (c.x + r).ceil().min((dims.x - 1) as f64) as i32,
        (c.y + r).ceil().min((dims.y - 1) as f64) as i32,
        (c.z + r).ceil().min((dims.z - 1) as f64) as i32,
    );

    // Collect affected cells ordered back-to-front along `into_dir` so displaced metal stacks inward.
    let mut cells: Vec<(f64, IVec3, u8)> = Vec::new();
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let m = vol.get(x, y, z);
                if m == 0 {
                    continue;
                }
                let p = DVec3::new(x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5);
                let dist = (p - c).length();
                if dist > r {
                    continue;
                }
                let proj = (p - c).dot(dir);
                cells.push((proj, IVec3::new(x, y, z), m));
            }
        }
    }
    // Sort descending by projection along `into_dir` (innermost first so they vacate space).
    cells.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut res = CrushResult {
        crush_depth_m: depth_m,
        ..Default::default()
    };

    for (_, p, m) in cells {
        let mat = palette.material(m);
        if mat.is_some_and(|mt| mt.brittle.unwrap_or(false)) {
            vol.set(p.x, p.y, p.z, 0);
            res.voxels_shattered += 1;
            continue;
        }
        let pos = DVec3::new(p.x as f64 + 0.5, p.y as f64 + 0.5, p.z as f64 + 0.5);
        let falloff = (1.0 - (pos - c).length() / r).clamp(0.0, 1.0);
        let shift = (falloff * (max_shift_vox as f64)).round() as i32;
        if shift <= 0 {
            continue;
        }
        vol.set(p.x, p.y, p.z, 0);
        // Find first free slot walking inward from target position (conserves mass!).
        let mut placed = false;
        for extra in 0..=max_shift_vox + 4 {
            let dst = IVec3::new(
                (p.x as f64 + dir.x * (shift + extra) as f64).round() as i32,
                (p.y as f64 + dir.y * (shift + extra) as f64).round() as i32,
                (p.z as f64 + dir.z * (shift + extra) as f64).round() as i32,
            );
            if dst.x < 0 || dst.y < 0 || dst.z < 0 || dst.x >= dims.x || dst.y >= dims.y || dst.z >= dims.z {
                break;
            }
            if vol.get(dst.x, dst.y, dst.z) == 0 {
                vol.set(dst.x, dst.y, dst.z, m);
                placed = true;
                break;
            }
        }
        if !placed {
            // Fall back to original cell if completely packed so mass is never silently deleted.
            vol.set(p.x, p.y, p.z, m);
        } else {
            res.voxels_moved += 1;
        }
    }

    res
}

/// Summary of a hull furrow carved into soft terrain + displaced rim berm.
#[derive(Debug, Clone, Copy, Default)]
pub struct PloughResult {
    pub cells_carved: usize,
    pub berm_cells_raised: usize,
}

/// Carve an elongated furrow along segment `[start, end]` of width `width_m` and depth `depth_m`
/// into a soft terrain `SparseVolume` (snow/sand/soil/grass), raising `berm_share` of carved
/// matter as side rim berms (`plough.ts` + `berm.ts`, Phase 31.1–31.2).
pub fn plough_furrow_in_volume(
    vol: &mut SparseVolume,
    vol_origin: DVec3,
    start: DVec3,
    end: DVec3,
    width_m: f64,
    depth_m: f64,
    berm_share: f64,
    palette: &Palette,
) -> PloughResult {
    let seg = end - start;
    let horiz = DVec3::new(seg.x, 0.0, seg.z);
    let seg_len = horiz.length();
    if seg_len < 1e-4 || width_m <= 0.01 || depth_m <= 0.01 {
        return PloughResult::default();
    }
    let dir = horiz / seg_len;
    let side = DVec3::new(-dir.z, 0.0, dir.x);
    let half_w = width_m * 0.5;
    let margin = half_w + 0.20;

    let min_x = start.x.min(end.x) - margin;
    let max_x = start.x.max(end.x) + margin;
    let min_z = start.z.min(end.z) - margin;
    let max_z = start.z.max(end.z) + margin;

    let x0 = (((min_x - vol_origin.x) * 100.0).floor() as i32).max(0);
    let x1 = (((max_x - vol_origin.x) * 100.0).ceil() as i32).min(vol.dims.x - 1);
    let z0 = (((min_z - vol_origin.z) * 100.0).floor() as i32).max(0);
    let z1 = (((max_z - vol_origin.z) * 100.0).ceil() as i32).min(vol.dims.z - 1);
    if x0 > x1 || z0 > z1 {
        return PloughResult::default();
    }

    let mut res = PloughResult::default();
    let mut berm_pool: Vec<(IVec3, u8)> = Vec::new();
    let mut last_soft_mat = 0u8;

    for vz in z0..=z1 {
        let wz = vol_origin.z + (vz as f64 + 0.5) * 0.01;
        for vx in x0..=x1 {
            let wx = vol_origin.x + (vx as f64 + 0.5) * 0.01;
            let rel = DVec3::new(wx - start.x, 0.0, wz - start.z);
            let along = rel.dot(dir);
            if along < -0.05 || along > seg_len + 0.05 {
                continue;
            }
            let across = rel.dot(side).abs();
            // Find top voxel.
            let mut top_y = -1i32;
            let mut top_m = 0u8;
            for y in (0..vol.dims.y).rev() {
                let m = vol.get(vx, y, vz);
                if m != 0 {
                    top_y = y;
                    top_m = m;
                    break;
                }
            }
            if top_y < 0 {
                continue;
            }
            let is_soft = palette
                .material(top_m)
                .is_some_and(|mt| mt.imprint.is_some() || mt.granular.is_some());

            if across <= half_w {
                if !is_soft {
                    continue;
                }
                last_soft_mat = top_m;
                let profile = (1.0 - (across / half_w).powi(2)).sqrt();
                let carve_n = (depth_m * profile * 100.0).round() as i32;
                for k in 0..carve_n {
                    let y = top_y - k;
                    if y >= 0 && vol.get(vx, y, vz) != 0 {
                        vol.set(vx, y, vz, 0);
                        res.cells_carved += 1;
                    }
                }
            } else if across <= half_w + 0.14 && berm_share > 0.0 && top_y + 1 < vol.dims.y {
                berm_pool.push((IVec3::new(vx, top_y + 1, vz), top_m));
            }
        }
    }

    let want_berm = ((res.cells_carved as f64) * berm_share.clamp(0.0, 1.0)).round() as usize;
    if want_berm > 0 && !berm_pool.is_empty() && last_soft_mat != 0 {
        let layers = (want_berm / berm_pool.len()).clamp(1, 6) as i32;
        for layer in 0..layers {
            for &(p, _) in &berm_pool {
                if res.berm_cells_raised >= want_berm {
                    break;
                }
                let y = p.y + layer;
                if y < vol.dims.y && vol.get(p.x, y, p.z) == 0 {
                    vol.set(p.x, y, p.z, last_soft_mat);
                    res.berm_cells_raised += 1;
                }
            }
        }
    }

    res
}

/// Jagged tear/splinter cut through thin metal or wood (`tear.ts`, Phase 31.5).
pub fn tear_volume(
    vol: &mut SparseVolume,
    local_center: DVec3,
    radius_m: f64,
    seed: u32,
    palette: &Palette,
) -> usize {
    let c = local_center * 100.0;
    let r = radius_m * 100.0;
    let dims = vol.dims;
    let lo = IVec3::new(
        (c.x - r).floor().max(0.0) as i32,
        (c.y - r).floor().max(0.0) as i32,
        (c.z - r).floor().max(0.0) as i32,
    );
    let hi = IVec3::new(
        (c.x + r).ceil().min((dims.x - 1) as f64) as i32,
        (c.y + r).ceil().min((dims.y - 1) as f64) as i32,
        (c.z + r).ceil().min((dims.z - 1) as f64) as i32,
    );
    let mut removed = 0usize;
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let m = vol.get(x, y, z);
                if m == 0 {
                    continue;
                }
                let can_tear = palette
                    .material(m)
                    .is_some_and(|mt| mt.brittle.unwrap_or(false) || mt.splinter.is_some() || mt.tear.is_some());
                if !can_tear {
                    continue;
                }
                // Deterministic 2-cell fiber hash for ragged splinter edges.
                let mut h = ((x >> 1) as u32).wrapping_mul(0x8da6_b343)
                    ^ ((z >> 1) as u32).wrapping_mul(0xcb1a_b31f)
                    ^ seed;
                h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
                let jag = 0.75 + 0.5 * (((h ^ (h >> 13)) as f64) / 4_294_967_296.0);
                let d = DVec3::new(x as f64 + 0.5 - c.x, y as f64 + 0.5 - c.y, z as f64 + 0.5 - c.z).length();
                if d <= r * jag {
                    vol.set(x, y, z, 0);
                    removed += 1;
                }
            }
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use tp_voxel::BrickKey;

    #[test]
    fn plastic_crush_indents_steel_conserving_mass_and_shatters_glass() {
        let palette = Palette::new();
        let steel = palette.material_index("steel").unwrap();
        let glass = palette.material_index("glass").unwrap();
        let mut vol = SparseVolume::new(IVec3::new(32, 32, 48));
        // Front steel bumper + hollow cabin behind + glass windshield.
        for y in 4..20 {
            for x in 4..28 {
                for z in 36..44 {
                    vol.set(x, y, z, steel);
                }
            }
        }
        for y in 16..24 {
            for x in 8..24 {
                vol.set(x, y, 36, glass);
            }
        }
        let steel_before: u64 = vol.solid_count - 128;
        let res = crush_volume_plastic(
            &mut vol,
            DVec3::new(0.16, 0.14, 0.44),
            DVec3::NEG_Z,
            0.25,
            80_000.0,
            &palette,
        );
        assert!(res.voxels_moved > 50, "expected metal voxels pushed inward");
        assert!(res.voxels_shattered > 0, "expected glass voxels shattered");
        assert_eq!(vol.solid_count, steel_before + (128 - res.voxels_shattered as u64));
    }

    #[test]
    fn plough_furrow_carves_snow_and_raises_side_berm() {
        let palette = Palette::new();
        let snow = palette.material_index("snow").unwrap();
        let mut vol = SparseVolume::new(IVec3::new(128, 32, 128));
        for bz in 0..8u32 {
            for bx in 0..8u32 {
                vol.set_uniform(BrickKey::new(bx, 0, bz), snow);
            }
        }
        let res = plough_furrow_in_volume(
            &mut vol,
            DVec3::ZERO,
            DVec3::new(0.64, 0.16, 0.20),
            DVec3::new(0.64, 0.16, 1.00),
            0.30,
            0.08,
            0.5,
            &palette,
        );
        assert!(res.cells_carved > 500, "furrow carved={}", res.cells_carved);
        assert!(res.berm_cells_raised > 100, "berm raised={}", res.berm_cells_raised);
    }
}
