//! Ground grass tufts (Phase 42.4): multi-species descriptions, validation, CPU antialiased tile
//! rasterizer (`TileCanvas`, `draw_tuft`), coverage-preserving mipmap pyramid (`tuft_mips`),
//! GPU uniform table packer (`tuft_tables`), and toroidal ground height/entry map (`TuftMap`).

use std::sync::OnceLock;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use tp_math::{hypot2, js_cos, js_sin};

pub const TUFT_SPECIES: usize = 8;
pub const TUFT_PROFILES: usize = 8;
pub const SPECIES_ROWS: usize = 2;
pub const PROFILE_ROWS: usize = 7;
pub const TUFT_TILE: usize = 256;
pub const TUFT_CELL: f64 = 0.5;
pub const TUFT_NONE: f32 = -1e9;
pub const TUFT_HEAD: usize = 8;
pub const TUFT_ROWS: usize = TUFT_HEAD + TUFT_SPECIES * SPECIES_ROWS + TUFT_PROFILES * PROFILE_ROWS + 64;

#[derive(Debug, Clone, Copy)]
pub struct TuftDefaults {
    pub radius: f64,
    pub spacing: f64,
    pub clump: f64,
    pub clump_scale: f64,
    pub patch: f64,
    pub patch_scale: f64,
    pub fade: f64,
    pub lean: f64,
    pub breeze: f64,
    pub ao: f64,
}

pub const TUFT_DEFAULTS: TuftDefaults = TuftDefaults {
    radius: 35.0,
    spacing: 0.25,
    clump: 0.6,
    clump_scale: 1.6,
    patch: 0.5,
    patch_scale: 4.0,
    fade: 0.6,
    lean: 0.03,
    breeze: 1.2,
    ao: 0.25,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TuftHeadShape {
    Ear,
    Disc,
    Dots,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TuftHeads {
    pub shape: TuftHeadShape,
    pub size: f64,
    pub color: [f64; 3],
    #[serde(default)]
    pub share: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TuftSpecies {
    pub id: String,
    pub height: [f64; 2],
    #[serde(default)]
    pub width: Option<f64>,
    #[serde(default)]
    pub planes: Option<u32>,
    #[serde(default)]
    pub blades: Option<u32>,
    #[serde(default)]
    pub spread: Option<f64>,
    #[serde(default)]
    pub curl: Option<f64>,
    #[serde(default)]
    pub thickness: Option<f64>,
    pub color: [f64; 3],
    #[serde(default)]
    pub tip: Option<[f64; 3]>,
    #[serde(default)]
    pub heads: Option<TuftHeads>,
    #[serde(default)]
    pub leaflets: Option<u32>,
    #[serde(default)]
    pub translucency: Option<f64>,
    #[serde(default)]
    pub stiffness: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TuftProfile {
    pub on: Vec<String>,
    #[serde(default)]
    pub density: Option<f64>,
    pub mix: FxHashMap<String, f64>,
    #[serde(default)]
    pub dry: Option<FxHashMap<String, f64>>,
    #[serde(default)]
    pub wet: Option<FxHashMap<String, f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TuftLook {
    pub species: Vec<TuftSpecies>,
    pub profiles: Vec<TuftProfile>,
    #[serde(default)]
    pub radius: Option<f64>,
    #[serde(default)]
    pub spacing: Option<f64>,
    #[serde(default)]
    pub clump: Option<f64>,
    #[serde(default)]
    pub clump_scale: Option<f64>,
    #[serde(default)]
    pub patch: Option<f64>,
    #[serde(default)]
    pub patch_scale: Option<f64>,
    #[serde(default)]
    pub fade: Option<f64>,
    #[serde(default)]
    pub lean: Option<f64>,
    #[serde(default)]
    pub breeze: Option<f64>,
    #[serde(default)]
    pub ao: Option<f64>,
}

fn valid_rgb(c: [f64; 3]) -> bool {
    c.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
}

fn within(v: Option<f64>, lo: f64, hi: f64) -> bool {
    v.is_none_or(|x| x.is_finite() && x >= lo && x <= hi)
}

fn validate_weights(w: &FxHashMap<String, f64>, ids: &FxHashSet<&str>) -> Result<(), String> {
    for (k, &v) in w {
        if !ids.contains(k.as_str()) {
            return Err(format!("grass: unknown species '{k}'"));
        }
        if !v.is_finite() || v < 0.0 {
            return Err(format!("grass: weight for '{k}' must be non-negative"));
        }
    }
    Ok(())
}

/// Validate a scene's `TuftLook` grass specification.
pub fn validate_tufts(t: &TuftLook) -> Result<(), String> {
    if t.species.is_empty() || t.species.len() > TUFT_SPECIES {
        return Err(format!("grass: expected 1 to {TUFT_SPECIES} species"));
    }
    let mut ids = FxHashSet::default();
    for s in &t.species {
        if s.id.is_empty() || !ids.insert(s.id.as_str()) {
            return Err(format!("grass: unique species id required ('{}')", s.id));
        }
        if !(s.height[0] > 0.0) || !(s.height[1] >= s.height[0]) || s.height[1] > 3.0 {
            return Err(format!(
                "grass '{}': height must be [min, max] in metres (0 < min <= max <= 3)",
                s.id
            ));
        }
        if !within(s.width, 0.02, 3.0)
            || s.planes.is_some_and(|p| p != 2 && p != 3)
        {
            return Err(format!(
                "grass '{}': width must be in 0.02..=3 m and planes 2 or 3",
                s.id
            ));
        }
        if s.blades.is_some_and(|b| !(1..=32).contains(&b))
            || !within(s.spread, 0.0, 1.0)
            || !within(s.curl, 0.0, 1.0)
            || !within(s.thickness, 0.005, 0.3)
            || s.leaflets.is_some_and(|l| l > 24)
        {
            return Err(format!(
                "grass '{}': invalid blades/spread/curl/thickness/leaflets range",
                s.id
            ));
        }
        if !valid_rgb(s.color) || s.tip.is_some_and(|c| !valid_rgb(c)) {
            return Err(format!(
                "grass '{}': colors must be [r, g, b] in 0..=1",
                s.id
            ));
        }
        if !within(s.translucency, 0.0, 1.0) || !within(s.stiffness, 0.0, 1.0) {
            return Err(format!(
                "grass '{}': translucency and stiffness must be in 0..=1",
                s.id
            ));
        }
        if let Some(ref h) = s.heads {
            if !(0.01..=0.4).contains(&h.size)
                || !valid_rgb(h.color)
                || !within(h.share, 0.0, 1.0)
            {
                return Err(format!(
                    "grass '{}': invalid head size (0.01..=0.4), color, or share",
                    s.id
                ));
            }
        }
    }
    if t.profiles.is_empty() || t.profiles.len() > TUFT_PROFILES {
        return Err(format!("grass: expected 1 to {TUFT_PROFILES} profiles"));
    }
    for p in &t.profiles {
        if p.on.is_empty() {
            return Err("grass: profile must name at least one entry in 'on'".into());
        }
        if !within(p.density, 0.0, 1.0) {
            return Err("grass: profile density must be in 0..=1".into());
        }
        validate_weights(&p.mix, &ids)?;
        if let Some(ref d) = p.dry {
            validate_weights(d, &ids)?;
        }
        if let Some(ref w) = p.wet {
            validate_weights(w, &ids)?;
        }
    }
    if !within(t.radius, 4.0, 80.0)
        || !within(t.spacing, 0.08, 2.0)
        || !within(t.clump, 0.0, 1.0)
        || !within(t.clump_scale, 0.2, 50.0)
        || !within(t.patch, 0.0, 1.0)
        || !within(t.patch_scale, 0.5, 200.0)
        || !within(t.fade, 0.0, 0.95)
        || !within(t.ao, 0.0, 1.0)
    {
        return Err(
            "grass: radius (4..=80), spacing (0.08..=2), clump/patch/ao (0..=1), fade (0..=0.95) out of range".into(),
        );
    }
    let radius = t.radius.unwrap_or(TUFT_DEFAULTS.radius);
    let spacing = t.spacing.unwrap_or(TUFT_DEFAULTS.spacing);
    if radius * 2.0 / spacing > 640.0 {
        return Err("grass: at most 640 tufts per side (2 * radius / spacing <= 640)".into());
    }
    Ok(())
}

/// Deterministic integer hash to `[0, 1)`, bit-identical to TS `tufts.ts::rand`.
#[inline]
pub fn tile_rand(a: i32, b: i32, c: i32) -> f64 {
    let mut h = (a as u32)
        .wrapping_mul(1597334677)
        ^ (b as u32).wrapping_mul(3812015801)
        ^ (c as u32).wrapping_mul(2246822519);
    h = (h ^ (h >> 15)).wrapping_mul(2246822519);
    h = (h ^ (h >> 13)).wrapping_mul(3266489917);
    ((h ^ (h >> 16)) as f64) / 4_294_967_296.0
}

fn srgb_tables() -> (&'static [u8; 4097], &'static [f32; 256]) {
    static TABLES: OnceLock<([u8; 4097], [f32; 256])> = OnceLock::new();
    let (to, from) = TABLES.get_or_init(|| {
        let mut to = [0u8; 4097];
        for (i, slot) in to.iter_mut().enumerate() {
            let v = i as f64 / 4096.0;
            let s = if v <= 0.0031308 {
                12.92 * v
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            };
            *slot = (255.0 * s).round().clamp(0.0, 255.0) as u8;
        }
        let mut from = [0.0f32; 256];
        for (b, slot) in from.iter_mut().enumerate() {
            let v = b as f64 / 255.0;
            let l = if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            };
            *slot = l as f32;
        }
        (to, from)
    });
    (to, from)
}

#[inline]
pub fn linear_to_srgb_u8(v: f64) -> u8 {
    let (to, _) = srgb_tables();
    let idx = (4096.0 * v.clamp(0.0, 1.0)).round() as usize;
    to[idx.min(4096)]
}

#[inline]
pub fn srgb_u8_to_linear(b: u8) -> f32 {
    let (_, from) = srgb_tables();
    from[b as usize]
}

/// Output of drawing a tuft or frond tile on the CPU.
#[derive(Debug, Clone)]
pub struct DrawnTile {
    pub rgba: Vec<u8>,
    pub mean: [f64; 3],
    pub coverage: f64,
}

/// Antialiased CPU tile canvas shared by tuft and frond rasterizers.
pub struct TileCanvas {
    pub n: usize,
    pub cov: Vec<f32>,
    pub col: Vec<f32>,
}

impl TileCanvas {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            cov: vec![0.0; n * n],
            col: vec![0.0; n * n * 3],
        }
    }

    pub fn disc(&mut self, x: f64, y: f64, r: f64, cr: f64, cg: f64, cb: f64) {
        let n = self.n as i32;
        let x0 = ((x - r - 1.0).floor() as i32).max(0);
        let x1 = ((x + r + 1.0).ceil() as i32).min(n - 1);
        let y0 = ((y - r - 1.0).floor() as i32).max(0);
        let y1 = ((y + r + 1.0).ceil() as i32).min(n - 1);
        let far = (r + 0.5) * (r + 0.5);
        for py in y0..=y1 {
            for px in x0..=x1 {
                let dx = px as f64 + 0.5 - x;
                let dy = py as f64 + 0.5 - y;
                let d2 = dx * dx + dy * dy;
                if d2 >= far {
                    continue;
                }
                let a = (r + 0.5 - d2.sqrt()).min(1.0) as f32;
                let k = (py as usize) * self.n + (px as usize);
                let was = self.cov[k];
                self.cov[k] = was + a * (1.0 - was);
                self.col[3 * k] += (cr as f32 - self.col[3 * k]) * a;
                self.col[3 * k + 1] += (cg as f32 - self.col[3 * k + 1]) * a;
                self.col[3 * k + 2] += (cb as f32 - self.col[3 * k + 2]) * a;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ellipse(
        &mut self,
        x: f64,
        y: f64,
        dx: f64,
        dy: f64,
        len: f64,
        wide: f64,
        cr: f64,
        cg: f64,
        cb: f64,
    ) {
        let steps = (len / (wide * 0.5).max(0.6)).ceil().max(2.0) as i32;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let r = wide * (1.0 - (2.0 * t - 1.0).powi(2)).max(0.0).sqrt();
            self.disc(x + dx * len * t, y + dy * len * t, r.max(0.35), cr, cg, cb);
        }
    }

    pub fn finish(&self) -> DrawnTile {
        let count = self.n * self.n;
        let mut w = 0.0f64;
        let mut mean = [0.0f64; 3];
        for k in 0..count {
            let c = self.cov[k] as f64;
            mean[0] += self.col[3 * k] as f64 * c;
            mean[1] += self.col[3 * k + 1] as f64 * c;
            mean[2] += self.col[3 * k + 2] as f64 * c;
            w += c;
        }
        let inv = 1.0 / w.max(1e-6);
        for m in &mut mean {
            *m *= inv;
        }
        let mut rgba = vec![0u8; count * 4];
        let mut covered = 0usize;
        for k in 0..count {
            let a = self.cov[k] as f64;
            let c = if a > 0.02 {
                [
                    self.col[3 * k] as f64,
                    self.col[3 * k + 1] as f64,
                    self.col[3 * k + 2] as f64,
                ]
            } else {
                mean
            };
            rgba[4 * k] = linear_to_srgb_u8(c[0]);
            rgba[4 * k + 1] = linear_to_srgb_u8(c[1]);
            rgba[4 * k + 2] = linear_to_srgb_u8(c[2]);
            rgba[4 * k + 3] = (255.0 * a).round().clamp(0.0, 255.0) as u8;
            if a >= 0.5 {
                covered += 1;
            }
        }
        DrawnTile {
            rgba,
            mean,
            coverage: covered as f64 / count as f64,
        }
    }
}

/// Rasterize a grass tuft species into an sRGB+alpha tile on the CPU.
pub fn draw_tuft(s: &TuftSpecies, size: usize, seed: i32) -> DrawnTile {
    let n = size as f64;
    let mut canvas = TileCanvas::new(size);
    let blades = s.blades.unwrap_or(12) as i32;
    let spread = s.spread.unwrap_or(0.5);
    let curl = s.curl.unwrap_or(0.3);
    let thick = s.thickness.unwrap_or(0.035) * n;
    let tip = s.tip.unwrap_or(s.color);
    let leaflets = s.leaflets.unwrap_or(0) as i32;
    let margin = 2.0
        + thick
        + s.heads.as_ref().map_or(0.0, |h| {
            h.size * n * if h.shape == TuftHeadShape::Ear { 1.0 } else { 0.8 }
        })
        + if leaflets > 0 { n * 0.12 } else { 0.0 };

    for b in 0..blades {
        let r1 = tile_rand(seed, b, 1);
        let r2 = tile_rand(seed, b, 2);
        let r3 = tile_rand(seed, b, 3);
        let r4 = tile_rand(seed, b, 4);
        let fx = n * (0.5 + (r1 - 0.5) * 0.25 * (0.3 + spread));
        let angle = (r2 - 0.5) * 2.0 * spread * 1.22;
        let len = n * (0.55 + 0.43 * r3) * (1.0 - (0.25 * angle.abs()) / 1.22);
        let bend = (if angle >= 0.0 { 1.0 } else { -1.0 }) * curl * (0.4 + 0.8 * r4);
        let shade = 0.82 + 0.36 * tile_rand(seed, b, 5);
        let ax = fx;
        let ay = n - 1.0;

        let mut bx = ax + js_sin(angle) * len * 0.5;
        let mut by = ay - js_cos(angle) * len * 0.5;
        let mut ex = ax + js_sin(angle + bend) * len;
        let mut ey = ay - js_cos(angle + bend) * len * (1.0 - 0.25 * bend.abs());
        let lo = bx.min(ex);
        let hi = bx.max(ex);
        let top = by.min(ey);
        let kx = 1.0f64
            .min(if lo < margin { (ax - margin) / (ax - lo).max(1e-3) } else { 1.0 })
            .min(if hi > n - margin { (n - margin - ax) / (hi - ax).max(1e-3) } else { 1.0 });
        let ky = 1.0f64
            .min(if top < margin { (ay - margin) / (ay - top).max(1e-3) } else { 1.0 });
        bx = ax + (bx - ax) * kx;
        ex = ax + (ex - ax) * kx;
        by = ay + (by - ay) * ky;
        ey = ay + (ey - ay) * ky;

        let c0 = s.color[0] * shade;
        let c1 = s.color[1] * shade;
        let c2 = s.color[2] * shade;
        let t0 = tip[0] * shade;
        let t1 = tip[1] * shade;
        let t2 = tip[2] * shade;
        let steps = (len / (thick * 0.25).max(0.6)).ceil() as i32;
        let every = if leaflets > 0 {
            (steps / (leaflets + 1)).max(1)
        } else {
            0
        };

        let mut px = ax;
        let mut py = ay;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let u = 1.0 - t;
            let x = u * u * ax + 2.0 * u * t * bx + t * t * ex;
            let y = u * u * ay + 2.0 * u * t * by + t * t * ey;
            let cr = c0 + (t0 - c0) * t;
            let cg = c1 + (t1 - c1) * t;
            let cb = c2 + (t2 - c2) * t;
            canvas.disc(x, y, ((thick / 2.0) * (1.0 - t).powf(0.7)).max(0.4), cr, cg, cb);
            if every > 0 && i > 0 && i % every == 0 && t < 0.95 {
                let dx = x - px;
                let dy = y - py;
                let dl = {
                    let h = hypot2(dx, dy);
                    if h == 0.0 { 1.0 } else { h }
                };
                let tx = dx / dl;
                let ty = dy / dl;
                let ll = len * 0.32 * (1.0 - t) + 2.0;
                for side in [-1.0f64, 1.0f64] {
                    let a = 0.9 * side;
                    let lx = tx * js_cos(a) - ty * js_sin(a);
                    let ly = tx * js_sin(a) + ty * js_cos(a);
                    canvas.ellipse(x, y, lx, ly, ll, (ll * 0.18).max(0.6), cr, cg, cb);
                }
            }
            px = x;
            py = y;
        }

        if let Some(ref h) = s.heads {
            if tile_rand(seed, b, 6) < h.share.unwrap_or(1.0) {
                let dx = ex - bx;
                let dy = ey - by;
                let dl = {
                    let d = hypot2(dx, dy);
                    if d == 0.0 { 1.0 } else { d }
                };
                let tx = dx / dl;
                let ty = dy / dl;
                let sz = h.size * n;
                let [hr, hg, hb] = h.color;
                match h.shape {
                    TuftHeadShape::Ear => {
                        canvas.ellipse(
                            ex - tx * sz * 0.2,
                            ey - ty * sz * 0.2,
                            tx,
                            ty,
                            sz,
                            sz * 0.22,
                            hr,
                            hg,
                            hb,
                        );
                    }
                    TuftHeadShape::Disc => {
                        for k in 0..6 {
                            let ang = (k as f64) * std::f64::consts::PI / 3.0;
                            canvas.disc(
                                ex + js_cos(ang) * sz * 0.45,
                                ey + js_sin(ang) * sz * 0.45,
                                sz * 0.38,
                                hr,
                                hg,
                                hb,
                            );
                        }
                        canvas.disc(
                            ex,
                            ey,
                            sz * 0.3,
                            hr * 0.45 + 0.25,
                            hg * 0.45 + 0.25,
                            hb * 0.45 + 0.25,
                        );
                    }
                    TuftHeadShape::Dots => {
                        for k in 0..6 {
                            let t = 0.55 + 0.4 * (k as f64 / 5.0);
                            let u = 1.0 - t;
                            let x = u * u * ax + 2.0 * u * t * bx + t * t * ex;
                            let y = u * u * ay + 2.0 * u * t * by + t * t * ey;
                            let side = if (k & 1) != 0 { 1.0 } else { -1.0 };
                            canvas.disc(x + side * thick * 0.6, y, sz * 0.5, hr, hg, hb);
                        }
                    }
                }
            }
        }
    }
    canvas.finish()
}

/// Generate coverage-preserving mipmap pyramid from an sRGB+alpha tile down to `1×1`.
pub fn tuft_mips(rgba: &[u8], size: usize) -> Vec<Vec<u8>> {
    let mut n = size;
    let mut wanted = 0usize;
    for k in 0..(n * n) {
        if rgba[4 * k + 3] >= 128 {
            wanted += 1;
        }
    }
    let wanted_share = wanted as f64 / (n * n) as f64;
    let mut out = vec![rgba.to_vec()];
    let mut lin = vec![0.0f32; n * n * 4];
    for k in 0..(n * n) {
        let a = rgba[4 * k + 3] as f32 / 255.0;
        for j in 0..3 {
            lin[4 * k + j] = srgb_u8_to_linear(rgba[4 * k + j]) * a;
        }
        lin[4 * k + 3] = a;
    }
    while n > 1 {
        let m = n >> 1;
        let mut next = vec![0.0f32; m * m * 4];
        for y in 0..m {
            for x in 0..m {
                for j in 0..4 {
                    next[4 * (y * m + x) + j] = (lin[4 * (2 * y * n + 2 * x) + j]
                        + lin[4 * (2 * y * n + 2 * x + 1) + j]
                        + lin[4 * ((2 * y + 1) * n + 2 * x) + j]
                        + lin[4 * ((2 * y + 1) * n + 2 * x + 1) + j])
                        * 0.25;
                }
            }
        }
        let mut bins = [0u32; 1025];
        let want = (wanted_share * (m * m) as f64).round() as u32;
        for i in 0..(m * m) {
            let b = ((next[4 * i + 3] as f64 * 1024.0).floor() as usize).min(1024);
            bins[b] += 1;
        }
        let mut seen = 0u32;
        let mut at = 1024usize;
        while at > 0 && seen + bins[at] < want {
            seen += bins[at];
            at -= 1;
        }
        let hi = 0.5 / (at as f64 / 1024.0).max(1.0 / 2048.0);
        let k_scale = if want > 0 { hi } else { 1.0 };
        let mut img = vec![0u8; m * m * 4];
        for i in 0..(m * m) {
            let a = next[4 * i + 3] as f64;
            for j in 0..3 {
                let c = if a > 1e-4 {
                    next[4 * i + j] as f64 / a
                } else {
                    0.0
                };
                img[4 * i + j] = linear_to_srgb_u8(c);
            }
            img[4 * i + 3] = (255.0 * (a * k_scale).min(1.0)).round().clamp(0.0, 255.0) as u8;
        }
        out.push(img);
        lin = next;
        n = m;
    }
    out
}

/// GPU-ready tables packed for the tufts pass.
pub struct TuftTables {
    pub species: Vec<f32>,
    pub profiles: Vec<f32>,
    pub entry_profile: [u32; 256],
}

/// Build the GPU species, profile, and palette-entry lookup tables for `TuftLook`.
pub fn tuft_tables(t: &TuftLook, entries: &[(&str, &str)]) -> TuftTables {
    let mut species = vec![0.0f32; TUFT_SPECIES * SPECIES_ROWS * 4];
    let mut profiles = vec![0.0f32; TUFT_PROFILES * PROFILE_ROWS * 4];
    let mut entry_profile = [0u32; 256];
    let index: FxHashMap<&str, usize> = t
        .species
        .iter()
        .enumerate()
        .map(|(i, s)| (s.id.as_str(), i))
        .collect();

    for (i, s) in t.species.iter().enumerate().take(TUFT_SPECIES) {
        let o = i * SPECIES_ROWS * 4;
        species[o] = s.height[0] as f32;
        species[o + 1] = s.height[1] as f32;
        species[o + 2] = s.width.unwrap_or((s.height[0] + s.height[1]) * 0.5) as f32;
        species[o + 3] = s.planes.unwrap_or(2) as f32;
        species[o + 4] = s.translucency.unwrap_or(0.4) as f32;
        species[o + 5] = s.stiffness.unwrap_or(0.3) as f32;
        species[o + 6] = i as f32;
        species[o + 7] = 0.0;
    }

    for (i, p) in t.profiles.iter().enumerate().take(TUFT_PROFILES) {
        let o = i * PROFILE_ROWS * 4;
        profiles[o] = p.density.unwrap_or(1.0) as f32;
        for (weights, row) in [
            (Some(&p.mix), 1usize),
            (p.dry.as_ref(), 3usize),
            (p.wet.as_ref(), 5usize),
        ] {
            if let Some(map) = weights {
                for (id, &v) in map {
                    if let Some(&idx) = index.get(id.as_str()) {
                        profiles[o + 4 * row + idx] = v as f32;
                    }
                }
            }
        }
    }

    for (m, &(id, matter)) in entries.iter().enumerate().take(256) {
        if m == 0 {
            continue;
        }
        if let Some(k) = t
            .profiles
            .iter()
            .position(|p| p.on.iter().any(|s| s == id || s == matter))
        {
            entry_profile[m] = (k + 1) as u32;
        }
    }

    TuftTables {
        species,
        profiles,
        entry_profile,
    }
}

/// Toroidal ground height + palette entry map around the camera for grass tuft placement.
pub struct TuftMap {
    pub n: usize,
    pub cell: f64,
    pub data: Vec<f32>,
    held: Vec<Option<(i32, i32)>>,
    order: Vec<(i16, i16)>,
    at: usize,
    renew: usize,
    pub centre_x: i32,
    pub centre_z: i32,
    pub dirty: bool,
}

impl TuftMap {
    pub fn new(n: usize, cell: f64) -> Self {
        let total = n * n;
        let mut data = vec![0.0f32; total * 2];
        for t in 0..total {
            data[2 * t] = TUFT_NONE;
            data[2 * t + 1] = -1.0;
        }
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
            cell,
            data,
            held: vec![None; total],
            order,
            at: 0,
            renew: 0,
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

    /// Incrementally fill missing texels (nearest first) and refresh nearby texels until `stop()` returns true.
    pub fn step<R, S>(
        &mut self,
        eye_x: f64,
        eye_z: f64,
        mut read: R,
        mut stop: S,
        again: usize,
        near: usize,
    ) -> usize
    where
        R: FnMut(f64, f64) -> (f64, f32),
        S: FnMut() -> bool,
    {
        let total = self.n * self.n;
        let cx = (eye_x / self.cell).floor() as i32;
        let cz = (eye_z / self.cell).floor() as i32;
        if cx != self.centre_x || cz != self.centre_z {
            self.centre_x = cx;
            self.centre_z = cz;
            self.at = 0;
            // Clear stale wrapped texels outside the new window so tufts never briefly appear at wrapped heights.
            let h = (self.n >> 1) as i32;
            let x_lo = cx - h;
            let x_hi = x_lo + self.n as i32;
            let z_lo = cz - h;
            let z_hi = z_lo + self.n as i32;
            for t in 0..total {
                if let Some((hx, hz)) = self.held[t] {
                    if hx < x_lo || hx >= x_hi || hz < z_lo || hz >= z_hi {
                        self.held[t] = None;
                        self.data[2 * t] = TUFT_NONE;
                        self.data[2 * t + 1] = -1.0;
                        self.dirty = true;
                    }
                }
            }
        }
        let mut done = 0usize;
        let mut take = |this: &mut Self, done: &mut usize, i: usize| {
            let (dx, dz) = this.order[i];
            let ix = cx + dx as i32;
            let iz = cz + dz as i32;
            let t = this.texel(ix, iz);
            let (raw_h, e) = read((ix as f64 + 0.5) * this.cell, (iz as f64 + 0.5) * this.cell);
            let h = if raw_h.is_finite() { raw_h as f32 } else { TUFT_NONE };
            if this.data[2 * t] != h || this.data[2 * t + 1] != e {
                this.data[2 * t] = h;
                this.data[2 * t + 1] = e;
                this.dirty = true;
            }
            this.held[t] = Some((ix, iz));
            *done += 1;
        };

        for _ in 0..total {
            let i = self.at;
            self.at = (i + 1) % total;
            let (dx, dz) = self.order[i];
            let ix = cx + dx as i32;
            let iz = cz + dz as i32;
            if self.held[self.texel(ix, iz)] == Some((ix, iz)) {
                continue;
            }
            if (done & 15) == 15 && stop() {
                return done;
            }
            take(self, &mut done, i);
        }

        let square = total.min(4 * near * near);
        if square > 0 {
            for k in 0..again {
                if (k & 15) == 15 && stop() {
                    break;
                }
                let i = self.renew;
                self.renew = (i + 1) % square;
                take(self, &mut done, i);
            }
        }
        done
    }
}
