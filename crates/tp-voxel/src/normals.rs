//! Octahedral `2³`-block normal encoding (`1024 B/brick`), `brick_normals`,
//! and `changed_blocks` matching `brick-tree.ts` bit-for-bit.

use crate::brick::BRICK_CELLS;

/// Bytes per brick of `2³`-block octahedral normals (`512` blocks × 2 bytes).
pub const NORMAL_BYTES: usize = 1024;
/// Bytes per brick including `512` exact-surface distance bytes (`1024 + 512`).
pub const SURFACE_NORMAL_BYTES: usize = 1536;

/// Encode any non-zero normal `(x, y, z)` to two octahedral bytes in `1..=255` (`[0, 0]` = none),
/// bit-exact with `brick-tree.ts:encodeNormal`.
#[inline]
pub fn encode_normal(x: f32, y: f32, z: f32) -> [u8; 2] {
    let l = x.abs() + y.abs() + z.abs();
    if l < 1e-6 {
        return [0, 0];
    }
    let mut u = x / l;
    let mut v = z / l;
    if y < 0.0 {
        let a = (1.0 - v.abs()) * if u < 0.0 { -1.0 } else { 1.0 };
        v = (1.0 - u.abs()) * if v < 0.0 { -1.0 } else { 1.0 };
        u = a;
    }
    // JS Math.round(x) rounds half towards +∞; for non-negative values in [0, 254], (x + 0.5).floor() matches JS Math.round.
    let a = (1.0 + ((u * 0.5 + 0.5) * 254.0 + 0.5).floor()) as u8;
    let b = (1.0 + ((v * 0.5 + 0.5) * 254.0 + 0.5).floor()) as u8;
    [a, b]
}

/// Decode two octahedral bytes back into a unit normal, matching `brick-tree.ts:decodeNormal`.
#[inline]
pub fn decode_normal(a: u8, b: u8) -> [f32; 3] {
    if a == 0 && b == 0 {
        return [0.0, 0.0, 0.0];
    }
    let u = (a as f32 - 1.0) / 127.0 - 1.0;
    let v = (b as f32 - 1.0) / 127.0 - 1.0;
    let y = 1.0 - u.abs() - v.abs();
    let w = (-y).max(0.0);
    let x = u + if u >= 0.0 { -w } else { w };
    let z = v + if v >= 0.0 { -w } else { w };
    let l = (x * x + y * y + z * z).sqrt();
    let inv = if l > 0.0 { 1.0 / l } else { 1.0 };
    [x * inv, y * inv, z * inv]
}

/// Previous cell content of a brick before an edit (for [`changed_blocks`]).
pub enum BrickBefore<'a> {
    Uniform(u8),
    Cells(&'a [u8; BRICK_CELLS]),
}

/// Compute the `2³`-block normal mask (512 bits in `[u32; 16]`) affected by editing a brick:
/// every `2³` block containing a changed cell, dilated by 1 block along X, Y, Z.
/// Returns `None` if more than `most` blocks changed. Matches `brick-tree.ts:changedBlocks`.
pub fn changed_blocks(
    before: BrickBefore<'_>,
    after: &[u8; BRICK_CELLS],
    most: usize,
) -> Option<[u32; 16]> {
    let mut hit = [0u8; 512];
    let mut any = false;
    match before {
        BrickBefore::Uniform(m) => {
            for (i, &v) in after.iter().enumerate() {
                if v != m {
                    let b = ((i & 15) >> 1) | (((i >> 5) & 7) << 3) | (((i >> 9) & 7) << 6);
                    hit[b] = 1;
                    any = true;
                }
            }
        }
        BrickBefore::Cells(prev) => {
            for i in 0..BRICK_CELLS {
                if after[i] != prev[i] {
                    let b = ((i & 15) >> 1) | (((i >> 5) & 7) << 3) | (((i >> 9) & 7) << 6);
                    hit[b] = 1;
                    any = true;
                }
            }
        }
    }
    let mut out = [0u32; 16];
    if !any {
        return Some(out);
    }
    let mut grow_a = [0u8; 512];
    let mut grow_b = [0u8; 512];
    for j in 0..512 {
        let x = j & 7;
        grow_a[j] = hit[j] | if x > 0 { hit[j - 1] } else { 0 } | if x < 7 { hit[j + 1] } else { 0 };
    }
    for j in 0..512 {
        let y = (j >> 3) & 7;
        grow_b[j] =
            grow_a[j] | if y > 0 { grow_a[j - 8] } else { 0 } | if y < 7 { grow_a[j + 8] } else { 0 };
    }
    let mut count = 0usize;
    for j in 0..512 {
        let z = j >> 6;
        let v =
            grow_b[j] | if z > 0 { grow_b[j - 64] } else { 0 } | if z < 7 { grow_b[j + 64] } else { 0 };
        if v == 0 {
            continue;
        }
        out[j >> 5] |= 1u32 << (j & 31);
        count += 1;
        if count > most {
            return None;
        }
    }
    Some(out)
}

/// Compute `2³`-block octahedral normals (`1024` bytes) for a `16³` brick from its `3×3×3`
/// neighbourhood gradient, matching `brick-tree.ts:brickNormals`.
///
/// - `outside(x, y, z)` returns whether a cell outside `0..16` (in `-1..=16`) is solid.
/// - `octants`: 8-bit mask of octants to recompute (`0xff` for all).
/// - `previous`: optional previous 1024-byte normal table (preserved outside `octants`/`blocks`).
/// - `given`: optional per-cell override normal (e.g. stamped variant normal).
/// - `blocks`: optional 512-bit block mask (from [`changed_blocks`]); blocks with bit 0 keep `previous`.
pub fn brick_normals<F>(
    cells: &[u8; BRICK_CELLS],
    mut outside: F,
    octants: u8,
    previous: Option<&[u8; NORMAL_BYTES]>,
    mut given: Option<&mut dyn FnMut(usize, usize, usize) -> Option<[f32; 3]>>,
    blocks: Option<&[u32; 16]>,
) -> [u8; NORMAL_BYTES]
where
    F: FnMut(i32, i32, i32) -> bool,
{
    let mut out = match previous {
        Some(prev) if octants != 0xff || blocks.is_some() => *prev,
        _ => [0u8; NORMAL_BYTES],
    };
    let mut sum = [0.0_f32; 512 * 3];
    let mut occ_cache = [2u8; 18 * 18 * 18];

    let mut occ = |x: i32, y: i32, z: i32| -> u8 {
        let i = (x + 1 + 18 * (y + 1 + 18 * (z + 1))) as usize;
        let mut v = occ_cache[i];
        if v == 2 {
            v = if (0..16).contains(&x) && (0..16).contains(&y) && (0..16).contains(&z) {
                (cells[(x + 16 * y + 256 * z) as usize] != 0) as u8
            } else {
                outside(x, y, z) as u8
            };
            occ_cache[i] = v;
        }
        v
    };

    for bz in 0..8usize {
        for by in 0..8usize {
            for bx in 0..8usize {
                let jb = bx + 8 * by + 64 * bz;
                let oct = (bx >> 2) + 2 * (by >> 2) + 4 * (bz >> 2);
                if ((octants >> oct) & 1) == 0 {
                    continue;
                }
                if let Some(bm) = blocks {
                    if ((bm[jb >> 5] >> (jb & 31)) & 1) == 0 {
                        continue;
                    }
                }
                for c in 0..8usize {
                    let x = 2 * bx + (c & 1);
                    let y = 2 * by + ((c >> 1) & 1);
                    let z = 2 * bz + (c >> 2);
                    if cells[x + 16 * y + 256 * z] == 0 {
                        continue;
                    }
                    let xi = x as i32;
                    let yi = y as i32;
                    let zi = z as i32;
                    if occ(xi + 1, yi, zi) != 0
                        && occ(xi - 1, yi, zi) != 0
                        && occ(xi, yi + 1, zi) != 0
                        && occ(xi, yi - 1, zi) != 0
                        && occ(xi, yi, zi + 1) != 0
                        && occ(xi, yi, zi - 1) != 0
                    {
                        continue;
                    }
                    if let Some(ref mut gfn) = given {
                        if let Some(n) = gfn(x, y, z) {
                            let j = 3 * jb;
                            sum[j] += n[0];
                            sum[j + 1] += n[1];
                            sum[j + 2] += n[2];
                            continue;
                        }
                    }
                    let mut gx = 0.0_f64;
                    let mut gy = 0.0_f64;
                    let mut gz = 0.0_f64;
                    for dz in -1..=1i32 {
                        for dy in -1..=1i32 {
                            for dx in -1..=1i32 {
                                if (dx == 0 && dy == 0 && dz == 0) || occ(xi + dx, yi + dy, zi + dz) == 0
                                {
                                    continue;
                                }
                                let d = (dx * dx + dy * dy + dz * dz) as f64;
                                gx -= (dx as f64) / d;
                                gy -= (dy as f64) / d;
                                gz -= (dz as f64) / d;
                            }
                        }
                    }
                    let l = (gx * gx + gy * gy + gz * gz).sqrt();
                    if l < 1e-6 {
                        continue;
                    }
                    let j = 3 * jb;
                    sum[j] += (gx / l) as f32;
                    sum[j + 1] += (gy / l) as f32;
                    sum[j + 2] += (gz / l) as f32;
                }
            }
        }
    }

    for j in 0..512usize {
        let oct = ((j & 7) >> 2) + 2 * (((j >> 3) & 7) >> 2) + 4 * ((j >> 6) >> 2);
        if ((octants >> oct) & 1) == 0 {
            continue;
        }
        if let Some(bm) = blocks {
            if ((bm[j >> 5] >> (j & 31)) & 1) == 0 {
                continue;
            }
        }
        let [a, b] = encode_normal(sum[3 * j], sum[3 * j + 1], sum[3 * j + 2]);
        out[2 * j] = a;
        out[2 * j + 1] = b;
    }

    out
}
