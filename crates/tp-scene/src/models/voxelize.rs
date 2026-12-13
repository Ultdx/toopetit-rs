//! A model's triangles as voxels (`models/voxelize.ts`), ported verbatim: full, not a shell. The surface: each triangle sampled every
//! half cell, the cells it meets take its colour (texture × vertex colour × base colour, averaged) and its strongest joint. The inside:
//! per column along y, the triangles crossing its centre counted by orientation (winding number), from below and from above. An inside
//! cell takes the colour and joint of the nearest surface cell below it. Colours reduced to a palette (median cut in sRGB). The
//! oracle's `Float32Array`s (colour sums, bone weights, crossing heights, the sRGB-to-linear table) round to `f32` where it stores in
//! them; its `Math.round` rounds halves up, `Math.hypot` is V8's.

use super::gltf::{GltfModel, js_hypot, js_round};
use crate::error::SceneError;

pub struct VoxelizeOptions {
    pub cell: f64,
    pub scale: f64,
    pub colors: usize,
    /// The matter deeper than `skin` cells from the air takes this colour (linear RGB), a colour of its own after the palette's.
    pub interior: Option<([f64; 3], f64)>,
    /// A mask over the same texture coordinates (`mask`, phase 38): each cell's group its last sample's, the palette reduced group
    /// by group.
    pub mask: Option<VoxelMask>,
    /// Each surface cell's joints and their weights kept (`VoxelModel::shares`: a skin that bends, `skin.rs`), not its strongest alone.
    pub shares: bool,
    /// The materials whose cells are told apart (`VoxelModel::apart`: cloth named by its material, `cloth.rs`).
    pub apart: Vec<i32>,
}

/// A mask of colour groups (`VoxelizeOptions.mask`): its image (RGBA, row by row) and the colour that tells each group apart (sRGB
/// 0–255); a sample's group the label nearest its pixel (the first of equals).
#[derive(Debug, Clone, Default)]
pub struct VoxelMask {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
    pub labels: Vec<[u8; 3]>,
}

pub struct VoxelModel {
    pub dims: [i32; 3],
    /// The corner of cell [0, 0, 0] in the model's space (m).
    pub origin: [f64; 3],
    pub cell: f64,
    /// Per cell (x + nx (y + ny z)): 0 empty, else its colour's index + 1.
    pub cells: Vec<u8>,
    /// Linear RGB of each colour.
    pub palette: Vec<[f64; 3]>,
    /// Per cell: its joint's index in the skin + 1 (0: none), when the model is skinned.
    pub bones: Option<Vec<u8>>,
    /// The joints of each cell its surface crosses and their weights (the mean of its samples', the four greatest), in the cells' order.
    pub shares: Option<Vec<(u32, super::skin::Shares)>>,
    /// Per cell: which of `VoxelizeOptions::apart` coloured it last, + 1 (an inside cell: the nearest that has a sample), when there are some.
    pub apart: Option<Vec<u8>>,
    /// The interior's colour index + 1 in `cells` (its colour last in `palette`), 0 without one.
    pub interior: usize,
    /// With a mask: each palette entry's group, its index in the mask's labels (-1: none).
    pub labels: Option<Vec<i32>>,
    pub triangles: usize,
    pub open: usize,
    pub color_error: f64,
}

pub const MAX_CELLS: usize = 32 << 20;

/// Squared distance from point p to the triangle (0, b, c) (Ericson, Real-Time Collision Detection).
#[allow(clippy::too_many_arguments)]
fn triangle_distance2(px: f64, py: f64, pz: f64, bx: f64, by: f64, bz: f64, cx: f64, cy: f64, cz: f64) -> f64 {
    let d1 = bx * px + by * py + bz * pz;
    let d2 = cx * px + cy * py + cz * pz;
    let (qx, qy, qz);
    if d1 <= 0.0 && d2 <= 0.0 {
        (qx, qy, qz) = (0.0, 0.0, 0.0);
    } else {
        let (bpx, bpy, bpz) = (px - bx, py - by, pz - bz);
        let d3 = bx * bpx + by * bpy + bz * bpz;
        let d4 = cx * bpx + cy * bpy + cz * bpz;
        let (cpx, cpy, cpz) = (px - cx, py - cy, pz - cz);
        let d5 = bx * cpx + by * cpy + bz * cpz;
        let d6 = cx * cpx + cy * cpy + cz * cpz;
        let vc = d1 * d4 - d3 * d2;
        let vb = d5 * d2 - d1 * d6;
        let va = d3 * d6 - d5 * d4;
        if d3 >= 0.0 && d4 <= d3 {
            (qx, qy, qz) = (bx, by, bz);
        } else if d6 >= 0.0 && d5 <= d6 {
            (qx, qy, qz) = (cx, cy, cz);
        } else if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            let v = d1 / (d1 - d3);
            (qx, qy, qz) = (bx * v, by * v, bz * v);
        } else if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            let w = d2 / (d2 - d6);
            (qx, qy, qz) = (cx * w, cy * w, cz * w);
        } else if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
            let w = (d4 - d3) / (d4 - d3 + (d5 - d6));
            (qx, qy, qz) = (bx + (cx - bx) * w, by + (cy - by) * w, bz + (cz - bz) * w);
        } else {
            let den = 1.0 / (va + vb + vc);
            let (v, w) = (vb * den, vc * den);
            (qx, qy, qz) = (bx * v + cx * w, by * v + cy * w, bz * v + cz * w);
        }
    }
    (px - qx) * (px - qx) + (py - qy) * (py - qy) + (pz - qz) * (pz - qz)
}

/// Where p is against the edge from a to b (x, z), from the edge's lower end whichever way it is walked: the two triangles sharing an
/// edge get exactly opposite values.
#[inline]
fn edge(ax: f64, az: f64, bx: f64, bz: f64, px: f64, pz: f64) -> f64 {
    if ax < bx || (ax == bx && az < bz) {
        (bx - ax) * (pz - az) - (bz - az) * (px - ax)
    } else {
        -((ax - bx) * (pz - bz) - (az - bz) * (px - bx))
    }
}

pub fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb8(c: f64) -> u8 {
    let v = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    js_round(255.0 * v.clamp(0.0, 1.0).min(1.0)) as u8
}

pub fn voxelize(model: &GltfModel, o: &VoxelizeOptions) -> Result<VoxelModel, SceneError> {
    let (cell, scale) = (o.cell, o.scale);
    let linear: Vec<f32> = (0..256).map(|i| srgb_to_linear(i as f64 / 255.0) as f32).collect();
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let mut triangles = 0usize;
    for m in &model.meshes {
        triangles += m.indices.len() / 3;
        for p in m.positions.chunks_exact(3) {
            for a in 0..3 {
                let v = p[a] as f64 * scale;
                lo[a] = lo[a].min(v);
                hi[a] = hi[a].max(v);
            }
        }
    }
    if triangles == 0 {
        return Err(SceneError::validation("model: no triangle"));
    }
    // One cell of margin around the box.
    let origin = lo.map(|v| ((v / cell).floor() - 1.0) * cell);
    let dims: [i32; 3] = [0, 1, 2].map(|a| ((hi[a] - origin[a]) / cell).ceil() as i32 + 1);
    let (nx, ny, nz) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
    let n_cells = nx * ny * nz;
    if n_cells > MAX_CELLS {
        return Err(SceneError::validation(format!(
            "model: {n_cells} cells at {} cm ({MAX_CELLS} at most): a larger cell or a smaller scale",
            cell * 100.0
        )));
    }
    let mut sum = vec![0.0f32; n_cells * 3];
    let mut hits = vec![0u32; n_cells];
    let mut shell = vec![0u8; n_cells];
    let skinned = model.meshes.iter().any(|m| m.joints.is_some() && m.weights.is_some());
    let mut bone = skinned.then(|| vec![0u8; n_cells]);
    let mut bone_weight = skinned.then(|| vec![0.0f32; n_cells]);
    let mut apart = (!o.apart.is_empty()).then(|| vec![0u8; n_cells]);
    let mut all_weights: Option<rustc_hash::FxHashMap<u32, Vec<(u8, f64)>>> = (skinned && o.shares).then(Default::default);
    let inv = 1.0 / cell;
    let (ox, oy, oz) = (origin[0], origin[1], origin[2]);
    // (phase 38: each cell's group in the mask, + 1, its last sample's)
    let mask = o.mask.as_ref();
    let mut group_of = mask.map(|_| vec![0u8; n_cells]);
    let mut w12 = [0.0f32; 12];
    let mut j12 = [0i32; 12];
    // Surface: samples every half cell over each triangle.
    for m in &model.meshes {
        let (p, ix) = (&m.positions, &m.indices);
        let mat = if m.material >= 0 { model.materials.get(m.material as usize) } else { None };
        let ones = vec![1.0, 1.0, 1.0, 1.0];
        let factor = mat.map_or(&ones, |x| &x.color);
        let tex = mat.and_then(|x| x.texture).and_then(|t| model.textures.get(t)).and_then(Option::as_ref);
        let cutoff = mat.and_then(|x| x.cutoff).unwrap_or(0.0);
        let (uv, col, jt, wt) = (m.uvs.as_deref(), m.colors.as_deref(), m.joints.as_deref(), m.weights.as_deref());
        for t in (0..ix.len().saturating_sub(2)).step_by(3) {
            let (a, b, c) = (ix[t] as usize, ix[t + 1] as usize, ix[t + 2] as usize);
            let pf = |i: usize| p[i] as f64 * scale;
            let (ax, ay, az) = (pf(3 * a), pf(3 * a + 1), pf(3 * a + 2));
            let (bx, by, bz) = (pf(3 * b) - ax, pf(3 * b + 1) - ay, pf(3 * b + 2) - az);
            let (cx, cy, cz) = (pf(3 * c) - ax, pf(3 * c + 1) - ay, pf(3 * c + 2) - az);
            let longest = js_hypot(&[bx, by, bz]).max(js_hypot(&[cx, cy, cz])).max(js_hypot(&[bx - cx, by - cy, bz - cz]));
            let n = 1.0f64.max((longest / (cell * 0.5)).ceil()) as usize;
            let (nx_, ny_, nz_) = (by * cz - bz * cy, bz * cx - bx * cz, bx * cy - by * cx);
            let nl = js_hypot(&[nx_, ny_, nz_]);
            let back = -1e-3 / if nl == 0.0 || nl.is_nan() { 1.0 } else { nl };
            let (sx, sy, sz) = (nx_ * back, ny_ * back, nz_ * back);
            for i in 0..=n {
                for j in 0..=(n - i) {
                    let u = i as f64 / n as f64;
                    let v = j as f64 / n as f64;
                    let w = 1.0 - u - v;
                    let x = ((ax + bx * u + cx * v - ox) * inv + sx).floor();
                    let y = ((ay + by * u + cy * v - oy) * inv + sy).floor();
                    let z = ((az + bz * u + cz * v - oz) * inv + sz).floor();
                    if x < 0.0 || y < 0.0 || z < 0.0 || x >= nx as f64 || y >= ny as f64 || z >= nz as f64 {
                        continue;
                    }
                    let (x, y, z) = (x as usize, y as usize, z as usize);
                    let k = x + nx * (y + ny * z);
                    let (mut r, mut g, mut bl) = (factor[0], factor[1], factor[2]);
                    let mut alpha = factor.get(3).copied().unwrap_or(1.0);
                    if let Some(cc) = col {
                        let f = |q: usize| cc[q] as f64;
                        r *= f(4 * a) * w + f(4 * b) * u + f(4 * c) * v;
                        g *= f(4 * a + 1) * w + f(4 * b + 1) * u + f(4 * c + 1) * v;
                        bl *= f(4 * a + 2) * w + f(4 * b + 2) * u + f(4 * c + 2) * v;
                    }
                    if let (Some(tex), Some(uv)) = (tex, uv) {
                        let f = |q: usize| uv[q] as f64;
                        let s = f(2 * a) * w + f(2 * b) * u + f(2 * c) * v;
                        let q = f(2 * a + 1) * w + f(2 * b + 1) * u + f(2 * c + 1) * v;
                        let (tw, th) = (tex.width as f64, tex.height as f64);
                        let px = ((((s - s.floor()) * tw).floor() % tw) + tw) % tw;
                        let py = ((((q - q.floor()) * th).floor() % th) + th) % th;
                        let o = 4 * (px as usize + tex.width * py as usize);
                        r *= linear[tex.data[o] as usize] as f64;
                        g *= linear[tex.data[o + 1] as usize] as f64;
                        bl *= linear[tex.data[o + 2] as usize] as f64;
                        alpha *= tex.data[o + 3] as f64 / 255.0;
                        if let (Some(go), Some(mk)) = (group_of.as_mut(), mask) {
                            let (mw, mh) = (mk.width as f64, mk.height as f64);
                            let mx = ((((s - s.floor()) * mw).floor() % mw) + mw) % mw;
                            let my = ((((q - q.floor()) * mh).floor() % mh) + mh) % mh;
                            let mo = 4 * (mx as usize + mk.width * my as usize);
                            let (mut best, mut bd) = (0usize, f64::INFINITY);
                            for (li, c) in mk.labels.iter().enumerate() {
                                let d = (0..3).map(|a| (mk.data[mo + a] as f64 - c[a] as f64).powi(2)).sum::<f64>();
                                if d < bd {
                                    bd = d;
                                    best = li;
                                }
                            }
                            go[k] = (best + 1) as u8;
                        }
                    }
                    // (a sample of an alpha mask under its opacity is no matter)
                    if alpha < cutoff {
                        continue;
                    }
                    if shell[k] == 0 {
                        let px = ox + (x as f64 + 0.5) * cell - ax;
                        let py = oy + (y as f64 + 0.5) * cell - ay;
                        let pz = oz + (z as f64 + 0.5) * cell - az;
                        if nx_ * px + ny_ * py + nz_ * pz <= 1e-6 * cell * nl
                            && triangle_distance2(px, py, pz, bx, by, bz, cx, cy, cz) <= cell * cell * 0.2501
                        {
                            shell[k] = 1;
                        }
                    }
                    sum[3 * k] = (sum[3 * k] as f64 + r) as f32;
                    sum[3 * k + 1] = (sum[3 * k + 1] as f64 + g) as f32;
                    sum[3 * k + 2] = (sum[3 * k + 2] as f64 + bl) as f32;
                    hits[k] += 1;
                    if let Some(a) = apart.as_mut() {
                        a[k] = o.apart.iter().position(|&i| i == m.material).map_or(0, |i| i as u8 + 1);
                    }
                    if let (Some(bone), Some(bw_all), Some(jj), Some(ww)) = (bone.as_mut(), bone_weight.as_mut(), jt, wt) {
                        // (its joints' weights at the sample, from its three vertices: the strongest)
                        let mut used = 0usize;
                        for (vtx, f) in [(a, w), (b, u), (c, v)] {
                            for q in 0..4 {
                                let id = jj[4 * vtx + q] as i32;
                                let wv = ww[4 * vtx + q] as f64 * f;
                                if wv <= 0.0 {
                                    continue;
                                }
                                let mut s = 0;
                                while s < used && j12[s] != id {
                                    s += 1;
                                }
                                if s == used {
                                    j12[used] = id;
                                    w12[used] = 0.0;
                                    used += 1;
                                }
                                w12[s] = (w12[s] as f64 + wv) as f32;
                            }
                        }
                        let (mut best, mut bw) = (-1i32, 0.0f64);
                        // (equal weights, at a joint's ring: the lower joint, whatever the order of a vertex's joints)
                        for s in 0..used {
                            let ws = w12[s] as f64;
                            if ws > bw + 1e-6 || (ws > bw - 1e-6 && j12[s] < best) {
                                bw = bw.max(ws);
                                best = j12[s];
                            }
                        }
                        if best >= 0 && bw > bw_all[k] as f64 {
                            bw_all[k] = bw as f32;
                            bone[k] = (best + 1) as u8;
                        }
                        if let Some(all) = all_weights.as_mut() {
                            let cell = all.entry(k as u32).or_default();
                            for s in 0..used {
                                match cell.iter_mut().find(|c| c.0 as i32 == j12[s]) {
                                    Some(c) => c.1 += w12[s] as f64,
                                    None => cell.push((j12[s] as u8, w12[s] as f64)),
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Inside: the crossings of each column's centre, counted then listed (y, orientation: +1 entering going up).
    let columns = nx * nz;
    let mut count = vec![0u32; columns + 1];
    let crossings = |fill: Option<(&mut Vec<f32>, &mut Vec<i8>, &mut Vec<u32>)>, count: &mut Vec<u32>| {
        let mut fill = fill;
        for m in &model.meshes {
            // (an alpha mask's faces are cards, not the skin of a volume: they make no inside)
            if m.material >= 0 && model.materials.get(m.material as usize).and_then(|x| x.cutoff).is_some_and(|c| c != 0.0) {
                continue;
            }
            let (p, ix) = (&m.positions, &m.indices);
            let pf = |i: usize| p[i] as f64 * scale;
            for t in (0..ix.len().saturating_sub(2)).step_by(3) {
                let (i0, i1, i2) = (ix[t] as usize, ix[t + 1] as usize, ix[t + 2] as usize);
                let (ax, ay, az) = (pf(3 * i0), pf(3 * i0 + 1), pf(3 * i0 + 2));
                let (bx, by, bz) = (pf(3 * i1), pf(3 * i1 + 1), pf(3 * i1 + 2));
                let (cx, cy, cz) = (pf(3 * i2), pf(3 * i2 + 1), pf(3 * i2 + 2));
                let area = (bx - ax) * (cz - az) - (bz - az) * (cx - ax);
                if area == 0.0 {
                    continue;
                }
                let s: f64 = if area > 0.0 { 1.0 } else { -1.0 };
                let x0 = 0f64.max(((ax.min(bx).min(cx) - ox) * inv - 0.5).ceil());
                let x1 = (nx as f64 - 1.0).min(((ax.max(bx).max(cx) - ox) * inv - 0.5).floor());
                let z0 = 0f64.max(((az.min(bz).min(cz) - oz) * inv - 0.5).ceil());
                let z1 = (nz as f64 - 1.0).min(((az.max(bz).max(cz) - oz) * inv - 0.5).floor());
                if x1 < x0 || z1 < z0 {
                    continue;
                }
                for z in z0 as usize..=z1 as usize {
                    for x in x0 as usize..=x1 as usize {
                        let px = ox + (x as f64 + 0.5) * cell;
                        let pz = oz + (z as f64 + 0.5) * cell;
                        let e0 = edge(ax, az, bx, bz, px, pz) * s;
                        let e1 = edge(bx, bz, cx, cz, px, pz) * s;
                        let e2 = edge(cx, cz, ax, az, px, pz) * s;
                        // (inside, edges shared by two triangles counted once: the top-left rule on ties)
                        if e0 < 0.0 || e1 < 0.0 || e2 < 0.0 {
                            continue;
                        }
                        if (e0 == 0.0 && !(bz - az > 0.0 || (bz == az && bx - ax < 0.0)))
                            || (e1 == 0.0 && !(cz - bz > 0.0 || (cz == bz && cx - bx < 0.0)))
                            || (e2 == 0.0 && !(az - cz > 0.0 || (az == cz && ax - cx < 0.0)))
                        {
                            continue;
                        }
                        let colm = x + nx * z;
                        match fill.as_mut() {
                            None => count[colm + 1] += 1,
                            Some((ys, signs, at)) => {
                                let (u, v) = (e1 / (area * s), e2 / (area * s));
                                let k = at[colm] as usize;
                                at[colm] += 1;
                                ys[k] = (ay * u + by * v + cy * (1.0 - u - v)) as f32;
                                signs[k] = s as i8;
                            }
                        }
                    }
                }
            }
        }
    };
    crossings(None, &mut count);
    for c in 0..columns {
        count[c + 1] += count[c];
    }
    let mut ys = vec![0.0f32; count[columns] as usize];
    let mut signs = vec![0i8; count[columns] as usize];
    let mut at = count[..columns].to_vec();
    {
        let mut dummy = Vec::new();
        crossings(Some((&mut ys, &mut signs, &mut at)), &mut dummy);
    }
    let mut cells = vec![0u8; n_cells];
    let mut open = 0usize;
    for k in 0..n_cells {
        if shell[k] != 0 {
            cells[k] = 255;
        }
    }
    for z in 0..nz {
        for x in 0..nx {
            let colm = x + nx * z;
            let (s0, s1) = (count[colm] as usize, count[colm + 1] as usize);
            if s1 == s0 {
                continue;
            }
            // (sorted by height; the total of the orientations: 0 when the column is closed)
            for i in s0 + 1..s1 {
                let (y, s) = (ys[i], signs[i]);
                let mut j = i as isize - 1;
                while j >= s0 as isize && ys[j as usize] > y {
                    ys[j as usize + 1] = ys[j as usize];
                    signs[j as usize + 1] = signs[j as usize];
                    j -= 1;
                }
                ys[(j + 1) as usize] = y;
                signs[(j + 1) as usize] = s;
            }
            let total: i32 = signs[s0..s1].iter().map(|&s| s as i32).sum();
            if total != 0 {
                open += 1;
            }
            let need = total.max(0);
            let (mut up, mut i) = (0i32, s0);
            for y in 0..ny {
                let cy = oy + (y as f64 + 0.5) * cell;
                while i < s1 && (ys[i] as f64) < cy {
                    up += signs[i] as i32;
                    i += 1;
                }
                let k = x + nx * (y + ny * z);
                if up > need && cells[k] == 0 {
                    cells[k] = if hits[k] != 0 { 253 } else { 254 };
                }
            }
        }
    }
    // Colours: the surface cells' averages reduced to a palette (median cut in sRGB), the inside cells the colour of the surface below.
    let mut srgb: Vec<u8> = Vec::new();
    let mut where_: Vec<usize> = Vec::new();
    for k in 0..n_cells {
        if (cells[k] == 255 || cells[k] == 253) && hits[k] != 0 {
            for a in 0..3 {
                srgb.push(linear_to_srgb8(sum[3 * k + a] as f64 / hits[k] as f64));
            }
            where_.push(k);
        }
    }
    let shown = where_.len();
    // (phase 38, a mask: the colours reduced group by group, each group its first box, in the order of its label)
    let mut groups: Vec<Vec<usize>> = match group_of.as_ref() {
        None => vec![(0..shown).collect()],
        Some(go) => {
            let mut by: std::collections::BTreeMap<u8, Vec<usize>> = std::collections::BTreeMap::new();
            for (i, &k) in where_.iter().enumerate() {
                by.entry(go[k]).or_default().push(i);
            }
            by.into_values().collect()
        }
    };
    // (200 colours at most: 254 and 255 mark the cells while they are filled)
    while groups.len() < o.colors.min(200) {
        // (the group with the widest channel, split at its median)
        let (mut best, mut axis, mut width) = (usize::MAX, 0usize, 0u8);
        for (gi, g) in groups.iter().enumerate() {
            if g.len() < 2 {
                continue;
            }
            for a in 0..3 {
                let (mut mn, mut mx) = (255u8, 0u8);
                for &i in g {
                    mn = mn.min(srgb[3 * i + a]);
                    mx = mx.max(srgb[3 * i + a]);
                }
                if mx.saturating_sub(mn) > width {
                    width = mx - mn;
                    best = gi;
                    axis = a;
                }
            }
        }
        if best == usize::MAX || width == 0 {
            break;
        }
        let mut g = std::mem::take(&mut groups[best]);
        g.sort_by_key(|&p| srgb[3 * p + axis]);
        let half = g.len() >> 1;
        let second = g.split_off(half);
        groups.splice(best..best + 1, [g, second]);
    }
    let mut palette: Vec<[f64; 3]> = Vec::new();
    let mut labels: Vec<i32> = Vec::new();
    let mut index = vec![0u8; shown];
    let mut error = 0.0f64;
    for (gi, g) in groups.iter().enumerate() {
        let mut mean = [0.0f64; 3];
        for &i in g {
            for a in 0..3 {
                mean[a] += srgb[3 * i + a] as f64 / g.len() as f64;
            }
        }
        let q = mean.map(js_round);
        palette.push(q.map(|v| srgb_to_linear(v / 255.0)));
        if let Some(go) = group_of.as_ref() {
            labels.push(g.first().map_or(-1, |&i| go[where_[i]] as i32 - 1));
        }
        for &i in g {
            index[i] = gi as u8;
            for a in 0..3 {
                error += (srgb[3 * i + a] as f64 - q[a]).abs() / 3.0;
            }
        }
    }
    for i in 0..shown {
        cells[where_[i]] = index[i] + 1;
    }
    // (a kept cell without a sample of its own: inside, coloured from below)
    for c in cells.iter_mut() {
        if *c >= 253 {
            *c = 254;
        }
    }
    // Inside cells: the colour of the surface cell under them (walked up each column); the joint of the nearest cell that has one,
    // spread through the matter.
    for z in 0..nz {
        for x in 0..nx {
            let mut colour = 1u8;
            for y in 0..ny {
                let k = x + nx * (y + ny * z);
                let v = cells[k];
                if v == 0 {
                    continue;
                }
                if v != 254 {
                    colour = v;
                    continue;
                }
                cells[k] = colour;
                if let Some(b) = bone.as_mut() {
                    if hits[k] == 0 {
                        b[k] = 0;
                    }
                }
            }
        }
    }
    let plane = nx * ny;
    if let Some(b) = bone.as_mut() {
        let mut queue = vec![0usize; n_cells];
        let (mut head, mut tail) = (0, 0);
        for k in 0..n_cells {
            if cells[k] != 0 && b[k] != 0 {
                queue[tail] = k;
                tail += 1;
            }
        }
        while head < tail {
            let k = queue[head];
            head += 1;
            let bk = b[k];
            let (x, y, z) = (k % nx, (k / nx) % ny, k / plane);
            for (ok, j) in [
                (x > 0, k.wrapping_sub(1)),
                (x < nx - 1, k + 1),
                (y > 0, k.wrapping_sub(nx)),
                (y < ny - 1, k + nx),
                (z > 0, k.wrapping_sub(plane)),
                (z < nz - 1, k + plane),
            ] {
                if ok && cells[j] != 0 && b[j] == 0 {
                    b[j] = bk;
                    queue[tail] = j;
                    tail += 1;
                }
            }
        }
    }
    // The interior: the matter's distance to the air or to another bone's cells (6-connected), deeper than the skin: its own colour.
    let mut deep = 0usize;
    if let Some((color, skin)) = o.interior {
        if palette.len() < 255 {
            let skin = 1u8.max(js_round(skin) as u8);
            let mut depth = vec![0u8; n_cells];
            let mut queue = vec![0usize; n_cells];
            let at_entry = (palette.len() + 1) as u8;
            let (mut head, mut tail) = (0, 0);
            for k in 0..n_cells {
                if cells[k] == 0 {
                    continue;
                }
                let (x, y, z) = (k % nx, (k / nx) % ny, k / plane);
                let border = x == 0
                    || y == 0
                    || z == 0
                    || x == nx - 1
                    || y == ny - 1
                    || z == nz - 1
                    || cells[k - 1] == 0
                    || cells[k + 1] == 0
                    || cells[k - nx] == 0
                    || cells[k + nx] == 0
                    || cells[k - plane] == 0
                    || cells[k + plane] == 0;
                let other = !border
                    && bone.as_ref().is_some_and(|b| {
                        b[k - 1] != b[k] || b[k + 1] != b[k] || b[k - nx] != b[k] || b[k + nx] != b[k] || b[k - plane] != b[k] || b[k + plane] != b[k]
                    });
                if border || other {
                    depth[k] = 1;
                    queue[tail] = k;
                    tail += 1;
                }
            }
            while head < tail {
                let k = queue[head];
                head += 1;
                let d = depth[k];
                if d > skin {
                    continue;
                }
                for j in [k as isize - 1, k as isize + 1, k as isize - nx as isize, (k + nx) as isize, k as isize - plane as isize, (k + plane) as isize] {
                    if j >= 0 && (j as usize) < n_cells {
                        let j = j as usize;
                        if cells[j] != 0 && depth[j] == 0 {
                            depth[j] = d + 1;
                            queue[tail] = j;
                            tail += 1;
                        }
                    }
                }
            }
            for k in 0..n_cells {
                if cells[k] != 0 && (depth[k] == 0 || depth[k] > skin) {
                    cells[k] = at_entry;
                    deep += 1;
                }
            }
            if deep > 0 {
                palette.push(color);
            }
        }
    }
    if group_of.is_some() && deep > 0 {
        labels.push(-1);
    }
    let interior = if deep > 0 { palette.len() } else { 0 };
    if let Some(a) = apart.as_mut() {
        let mut queue: Vec<usize> = (0..n_cells).filter(|&k| cells[k] != 0 && hits[k] != 0).collect();
        let mut i = 0;
        while let Some(&k) = queue.get(i) {
            i += 1;
            // (a margin of a cell around the box: the neighbours of a cell are in it)
            for j in [k - 1, k + 1, k - nx, k + nx, k - plane, k + plane] {
                if cells[j] != 0 && hits[j] == 0 {
                    (a[j], hits[j]) = (a[k], 1);
                    queue.push(j);
                }
            }
        }
    }
    let shares = all_weights.map(|all| {
        let mut list: Vec<(u32, super::skin::Shares)> =
            all.into_iter().filter(|(k, _)| cells[*k as usize] != 0).filter_map(|(k, mut w)| Some((k, super::skin::Shares::of(&mut w)?))).collect();
        list.sort_unstable_by_key(|l| l.0);
        list
    });
    Ok(VoxelModel {
        dims,
        origin,
        cell,
        cells,
        palette,
        bones: bone,
        shares,
        apart,
        interior,
        labels: group_of.is_some().then_some(labels),
        triangles,
        open,
        color_error: if shown > 0 { error / shown as f64 } else { 0.0 },
    })
}
