//! Toroidal ground splat map (Phase 42.3) for height-blended triplanar terrain surface shading.
//!
//! Stores per texel (`rgba16uint` on GPU): top 3 surface material palette entries with blend weights,
//! surface curvature (`128` = flat, `> 128` = crest), and shoreline wetness (`0..255`).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SplatHalo {
    pub rule: String,
    pub surface: String,
    pub radius: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SplatShore {
    pub band: f64,
    pub darken: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SplatLook {
    #[serde(default = "default_splat_cell")]
    pub cell: f64,
    #[serde(default = "default_splat_texels")]
    pub texels: usize,
    #[serde(default = "default_splat_depth")]
    pub depth: f64,
    #[serde(default = "default_splat_soft")]
    pub soft: f64,
    #[serde(default)]
    pub halos: Vec<SplatHalo>,
    #[serde(default)]
    pub curvature: Option<f64>,
    #[serde(default)]
    pub shore: Option<SplatShore>,
}

fn default_splat_cell() -> f64 {
    0.5
}
fn default_splat_texels() -> usize {
    256
}
fn default_splat_depth() -> f64 {
    0.35
}
fn default_splat_soft() -> f64 {
    0.06
}

impl Default for SplatLook {
    fn default() -> Self {
        Self {
            cell: 0.5,
            texels: 256,
            depth: 0.35,
            soft: 0.06,
            halos: Vec::new(),
            curvature: None,
            shore: None,
        }
    }
}

/// Toroidal CPU-maintained splat texture ready to upload as `Rgba16Uint`.
pub struct SplatMap {
    pub n: usize,
    pub cell: f64,
    pub data: Vec<u16>,
    held: Vec<Option<(i32, i32)>>,
    order: Vec<(i16, i16)>,
    at: usize,
    out: [f64; 32],
    pub centre_x: i32,
    pub centre_z: i32,
    pub dirty: bool,
}

impl SplatMap {
    pub fn new(look: &SplatLook) -> Self {
        let n = look.texels.clamp(16, 1024);
        let total = n * n;
        let h = (n >> 1) as i32;
        let mut list = Vec::with_capacity(total);
        for dz in -h..(n as i32 - h) {
            for dx in -h..(n as i32 - h) {
                list.push((dx as i16, dz as i16));
            }
        }
        let mut idx: Vec<usize> = (0..total).collect();
        idx.sort_by_key(|&a| {
            let (dx, dz) = list[a];
            (dx.abs().max(dz.abs()), a)
        });
        let order = idx.into_iter().map(|k| list[k]).collect();
        Self {
            n,
            cell: look.cell,
            data: vec![0u16; total * 4],
            held: vec![None; total],
            order,
            at: 0,
            out: [0.0; 32],
            centre_x: 0,
            centre_z: 0,
            dirty: false,
        }
    }

    #[inline]
    pub fn texel(&self, ix: i32, iz: i32) -> usize {
        let n = self.n as i32;
        ix.rem_euclid(n) as usize + self.n * (iz.rem_euclid(n) as usize)
    }

    /// Incrementally populate splat texels around `(eye_x, eye_z)` until `stop()` returns true
    /// or `most` texels have been computed.
    ///
    /// `weights(x, z, &mut out, 3)` writes `(entry, weight)` pairs into `out[0..6]`, returns pair
    /// count, and optionally writes `out[29]` (non-zero = incomplete), `out[30]` (curvature in
    /// `-1..=1`), and `out[31]` (wetness in `0..=1`).
    pub fn step<W, S>(
        &mut self,
        eye_x: f64,
        eye_z: f64,
        mut weights: W,
        mut stop: S,
        most: usize,
    ) -> usize
    where
        W: FnMut(f64, f64, &mut [f64; 32], usize) -> usize,
        S: FnMut() -> bool,
    {
        let total = self.n * self.n;
        let cx = (eye_x / self.cell).floor() as i32;
        let cz = (eye_z / self.cell).floor() as i32;
        if cx != self.centre_x || cz != self.centre_z {
            self.centre_x = cx;
            self.centre_z = cz;
            self.at = 0;
            // Clear stale wrapped texels that now lie outside the new window so the shader
            // never splats terrain materials from the opposite edge while incremental fill catches up.
            let h = (self.n >> 1) as i32;
            let x_lo = cx - h;
            let x_hi = x_lo + self.n as i32;
            let z_lo = cz - h;
            let z_hi = z_lo + self.n as i32;
            for t in 0..total {
                if let Some((hx, hz)) = self.held[t] {
                    if hx < x_lo || hx >= x_hi || hz < z_lo || hz >= z_hi {
                        self.held[t] = None;
                        let o = 4 * t;
                        self.data[o] = 0;
                        self.data[o + 1] = 0;
                        self.data[o + 2] = 0;
                        // 128 encodes zero curvature in the low byte, 0 wetness in the high byte.
                        self.data[o + 3] = 128;
                        self.dirty = true;
                    }
                }
            }
        }
        let mut done = 0usize;
        for _ in 0..total {
            if done >= most {
                break;
            }
            let i = self.at;
            self.at = (i + 1) % total;
            let (dx, dz) = self.order[i];
            let ix = cx + dx as i32;
            let iz = cz + dz as i32;
            let t = self.texel(ix, iz);
            if self.held[t] == Some((ix, iz)) {
                continue;
            }
            if (done & 15) == 0 && done > 0 && stop() {
                break;
            }
            self.out[29] = 0.0;
            self.out[30] = 0.0;
            self.out[31] = 0.0;
            let k = weights(
                (ix as f64 + 0.5) * self.cell,
                (iz as f64 + 0.5) * self.cell,
                &mut self.out,
                3,
            );
            let o = 4 * t;
            let entry = |j: usize| -> u16 {
                if j < k { (self.out[2 * j] as u32 & 255) as u16 } else { 0 }
            };
            let weight = |j: usize| -> u16 {
                if j < k {
                    (self.out[2 * j + 1].clamp(0.0, 1.0) * 255.0).round() as u16
                } else {
                    0
                }
            };
            self.data[o] = entry(0) | (entry(1) << 8);
            self.data[o + 1] = entry(2) | (weight(1) << 8);
            self.data[o + 2] = weight(2);
            let curv = (128.0 + 127.0 * self.out[30].clamp(-1.0, 1.0)).round() as u16;
            let wet = (255.0 * self.out[31].clamp(0.0, 1.0)).round() as u16;
            self.data[o + 3] = curv | (wet << 8);
            self.held[t] = if self.out[29] != 0.0 { None } else { Some((ix, iz)) };
            self.dirty = true;
            done += 1;
        }
        done
    }
}
