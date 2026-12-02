//! Tree crown fronds (Phase 42.6): frond shape descriptions, validation, CPU tile rasterizer
//! (`draw_frond`), anchor packing (`pack_anchors`), instance seed (`foliage_seed`), and GPU shape
//! table builder (`foliage_tables`).

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use tp_math::{hypot2, hypot3, js_cos, js_sin};

use crate::tufts::{DrawnTile, TileCanvas, tile_rand};

pub const ANCHOR_WORDS: usize = 12;
pub const FROND_SHAPES: usize = 8;
pub const FROND_ROWS: usize = 2;
pub const FROND_TILE: usize = 256;
pub const FOLIAGE_HEAD: usize = 4;
pub const FOLIAGE_ROWS: usize = FOLIAGE_HEAD + FROND_SHAPES * FROND_ROWS;
pub const ANCHOR_VEC4: usize = 4;
pub const INSTANCE_VEC4: usize = 3;

#[derive(Debug, Clone, Copy)]
pub struct FoliageDefaults {
    pub range: f64,
    pub fade: f64,
    pub sway: f64,
    pub breeze: f64,
    pub ao: f64,
}

pub const FOLIAGE_DEFAULTS: FoliageDefaults = FoliageDefaults {
    range: 30.0,
    fade: 0.7,
    sway: 0.025,
    breeze: 1.0,
    ao: 0.55,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LeafKind {
    Needle,
    Leaf,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FrondShape {
    pub id: String,
    #[serde(default)]
    pub twigs: Option<u32>,
    #[serde(default)]
    pub fan: Option<f64>,
    #[serde(default)]
    pub droop: Option<f64>,
    #[serde(default)]
    pub leaves: Option<u32>,
    #[serde(default)]
    pub length: Option<f64>,
    #[serde(default)]
    pub width: Option<f64>,
    #[serde(default)]
    pub angle: Option<f64>,
    #[serde(default)]
    pub leaf: Option<LeafKind>,
    pub color: [f64; 3],
    #[serde(default)]
    pub tip: Option<[f64; 3]>,
    #[serde(default)]
    pub twig: Option<[f64; 3]>,
    #[serde(default)]
    pub size: Option<f64>,
    #[serde(default)]
    pub planes: Option<u32>,
    #[serde(default)]
    pub count: Option<u32>,
    #[serde(default)]
    pub translucency: Option<f64>,
    #[serde(default)]
    pub stiffness: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FoliageLook {
    pub shapes: Vec<FrondShape>,
    pub rules: FxHashMap<String, String>,
    #[serde(default)]
    pub range: Option<f64>,
    #[serde(default)]
    pub fade: Option<f64>,
    #[serde(default)]
    pub sway: Option<f64>,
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

/// Validate a scene's `environment.foliage` specification against scatter rule IDs.
pub fn validate_foliage(f: &FoliageLook, scatter_rules: &[&str]) -> Result<(), String> {
    if f.shapes.is_empty() || f.shapes.len() > FROND_SHAPES {
        return Err(format!("foliage: expected 1 to {FROND_SHAPES} shapes"));
    }
    let mut ids = FxHashSet::default();
    for s in &f.shapes {
        if s.id.is_empty() || !ids.insert(s.id.as_str()) {
            return Err(format!("foliage: unique shape id required ('{}')", s.id));
        }
        if s.twigs.is_some_and(|v| !(1..=12).contains(&v))
            || !within(s.fan, 0.0, 1.0)
            || !within(s.droop, 0.0, 1.0)
        {
            return Err(format!(
                "foliage '{}': twigs (1..=12), fan/droop (0..=1) out of range",
                s.id
            ));
        }
        if s.leaves.is_some_and(|v| v > 40)
            || !within(s.length, 0.01, 0.5)
            || !within(s.width, 0.02, 1.0)
            || !within(s.angle, 5.0, 90.0)
        {
            return Err(format!(
                "foliage '{}': leaves/length/width/angle out of range",
                s.id
            ));
        }
        if !valid_rgb(s.color)
            || s.tip.is_some_and(|c| !valid_rgb(c))
            || s.twig.is_some_and(|c| !valid_rgb(c))
        {
            return Err(format!(
                "foliage '{}': colors must be [r, g, b] in 0..=1",
                s.id
            ));
        }
        if !within(s.size, 0.2, 6.0)
            || s.planes.is_some_and(|v| !(1..=3).contains(&v))
            || s.count.is_some_and(|v| !(1..=6).contains(&v))
        {
            return Err(format!(
                "foliage '{}': size (0.2..=6), planes (1..=3), count (1..=6) out of range",
                s.id
            ));
        }
        if !within(s.translucency, 0.0, 1.0) || !within(s.stiffness, 0.0, 1.0) {
            return Err(format!(
                "foliage '{}': translucency and stiffness must be in 0..=1",
                s.id
            ));
        }
    }
    for (rule, shape) in &f.rules {
        if !ids.contains(shape.as_str()) {
            return Err(format!("foliage: unknown shape '{shape}'"));
        }
        if !scatter_rules.is_empty() && !scatter_rules.contains(&rule.as_str()) {
            return Err(format!("foliage: unknown scatter rule '{rule}'"));
        }
    }
    if !within(f.range, 4.0, 80.0)
        || !within(f.fade, 0.0, 0.95)
        || !within(f.sway, 0.0, 0.2)
        || !within(f.breeze, 0.0, 10.0)
        || !within(f.ao, 0.0, 1.0)
    {
        return Err(
            "foliage: range (4..=80), fade (0..=0.95), sway (0..=0.2), breeze (0..=10), ao (0..=1) out of range".into(),
        );
    }
    Ok(())
}

/// Rasterize a frond shape into an sRGB+alpha tile on the CPU.
pub fn draw_frond(s: &FrondShape, size: usize, seed: i32) -> DrawnTile {
    let n = size as f64;
    let mut canvas = TileCanvas::new(size);
    let needle = s.leaf.unwrap_or(LeafKind::Needle) == LeafKind::Needle;
    let twigs = s.twigs.unwrap_or(5) as i32;
    let fan = s.fan.unwrap_or(0.5);
    let droop = s.droop.unwrap_or(0.3);
    let leaves = s.leaves.unwrap_or(if needle { 18 } else { 6 }) as i32;
    let leaf_len = s.length.unwrap_or(if needle { 0.09 } else { 0.16 }) * n;
    let leaf_wide = s.width.unwrap_or(if needle { 0.07 } else { 0.42 });
    let angle = s.angle.unwrap_or(if needle { 55.0 } else { 40.0 }).to_radians();
    let tip = s.tip.unwrap_or(s.color);
    let twig = s.twig.unwrap_or([0.16, 0.11, 0.07]);
    let margin = 2.0 + leaf_len;

    for b in 0..twigs {
        let r1 = tile_rand(seed, b, 11);
        let r2 = tile_rand(seed, b, 12);
        let r3 = tile_rand(seed, b, 13);
        let r4 = tile_rand(seed, b, 14);
        let fx = n * (0.5 + (r1 - 0.5) * 0.12);
        let a = if twigs == 1 {
            (r2 - 0.5) * 0.15
        } else {
            ((b as f64 + 0.5) / twigs as f64 - 0.5 + (r2 - 0.5) / twigs as f64) * 2.0 * fan * 1.22
        };
        let len = n * (0.62 + 0.33 * r3) * (1.0 - (0.28 * a.abs()) / 1.22);
        let bend = (if a >= 0.0 { 1.0 } else { -1.0 }) * droop * (0.4 + 0.8 * r4);
        let ax = fx;
        let ay = n - 1.0;

        let mut bx = ax + js_sin(a) * len * 0.5;
        let mut by = ay - js_cos(a) * len * 0.5;
        let mut ex = ax + js_sin(a + bend) * len;
        let mut ey = ay - js_cos(a + bend) * len * (1.0 - 0.25 * bend.abs());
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

        let at = |t: f64| -> (f64, f64) {
            let u = 1.0 - t;
            (
                u * u * ax + 2.0 * u * t * bx + t * t * ex,
                u * u * ay + 2.0 * u * t * by + t * t * ey,
            )
        };

        let steps = (len / 0.7).ceil() as i32;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let (x, y) = at(t);
            canvas.disc(
                x,
                y,
                (n * 0.007 * (1.0 - t).powf(0.6)).max(0.45),
                twig[0],
                twig[1],
                twig[2],
            );
        }

        for i in 0..leaves {
            let t = 0.06 + (0.9 * (i as f64 + 0.5)) / leaves as f64;
            let (x, y) = at(t);
            let (x2, y2) = at((t + 0.02).min(1.0));
            let dl = {
                let d = hypot2(x2 - x, y2 - y);
                if d == 0.0 { 1.0 } else { d }
            };
            let tx = (x2 - x) / dl;
            let ty = (y2 - y) / dl;
            let ll = leaf_len * (1.0 - 0.45 * t) * (0.85 + 0.3 * tile_rand(seed, b * 64 + i, 15));
            for side in [-1i32, 1i32] {
                let shade = 0.82 + 0.34 * tile_rand(seed, b * 64 + i, side + 17);
                let cr = (s.color[0] + (tip[0] - s.color[0]) * t) * shade;
                let cg = (s.color[1] + (tip[1] - s.color[1]) * t) * shade;
                let cb = (s.color[2] + (tip[2] - s.color[2]) * t) * shade;
                let q = (side as f64) * angle * (0.85 + 0.3 * tile_rand(seed, b * 64 + i, side + 20));
                let lx = tx * js_cos(q) - ty * js_sin(q);
                let ly = tx * js_sin(q) + ty * js_cos(q);
                canvas.ellipse(x, y, lx, ly, ll, (ll * leaf_wide * 0.5).max(0.5), cr, cg, cb);
            }
        }

        if leaves > 0 {
            let (x, y) = at(0.96);
            let (x2, y2) = at(1.0);
            let dl = {
                let d = hypot2(x2 - x, y2 - y);
                if d == 0.0 { 1.0 } else { d }
            };
            canvas.ellipse(
                x,
                y,
                (x2 - x) / dl,
                (y2 - y) / dl,
                leaf_len * 0.55,
                (leaf_len * 0.55 * leaf_wide * 0.5).max(0.5),
                tip[0],
                tip[1],
                tip[2],
            );
        }
    }

    canvas.finish()
}

/// Pack tree generator anchors (`ANCHOR_WORDS` floats each) into GPU `ANCHOR_VEC4` `vec4<f32>` records.
pub fn pack_anchors(anchors: &[f32]) -> Vec<f32> {
    let count = anchors.len() / ANCHOR_WORDS;
    let mut out = vec![0.0f32; count * ANCHOR_VEC4 * 4];
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for i in 0..count {
        let o = i * ANCHOR_WORDS;
        let w = anchors[o + 6] as f64;
        for a in 0..3 {
            let c = anchors[o + a] as f64;
            lo[a] = lo[a].min(c - w);
            hi[a] = hi[a].max(c + w);
        }
    }
    let mid = [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ];
    let half = [
        ((hi[0] - lo[0]) * 0.5).max(1.0),
        ((hi[1] - lo[1]) * 0.5).max(1.0),
        ((hi[2] - lo[2]) * 0.5).max(1.0),
    ];

    for i in 0..count {
        let o = i * ANCHOR_WORDS;
        let p = i * ANCHOR_VEC4 * 4;
        let q = [
            (anchors[o] as f64 - mid[0]) / half[0],
            (anchors[o + 1] as f64 - mid[1]) / half[1],
            (anchors[o + 2] as f64 - mid[2]) / half[2],
        ];
        let g = [q[0] / half[0], q[1] / half[1], q[2] / half[2]];
        let gl = hypot3(g[0], g[1], g[2]);
        let dl = hypot3(anchors[o + 3] as f64, anchors[o + 4] as f64, anchors[o + 5] as f64);
        let way = if gl > 1e-9 {
            [g[0] / gl, g[1] / gl, g[2] / gl]
        } else if dl > 1e-9 {
            [
                anchors[o + 3] as f64 / dl,
                anchors[o + 4] as f64 / dl,
                anchors[o + 5] as f64 / dl,
            ]
        } else {
            [0.0, 1.0, 0.0]
        };
        let reach = 1.0 / hypot3(way[0] / half[0], way[1] / half[1], way[2] / half[2]);
        let depth = (1.0 - hypot3(q[0], q[1], q[2])).max(0.0) * reach;

        out[p] = anchors[o];
        out[p + 1] = anchors[o + 1];
        out[p + 2] = anchors[o + 2];
        out[p + 3] = anchors[o + 6];
        out[p + 4] = anchors[o + 3];
        out[p + 5] = anchors[o + 4];
        out[p + 6] = anchors[o + 5];
        out[p + 7] = anchors[o + 8];
        out[p + 8] = way[0] as f32;
        out[p + 9] = way[1] as f32;
        out[p + 10] = way[2] as f32;
        out[p + 11] = depth as f32;
        out[p + 12] = anchors[o + 9];
        out[p + 13] = anchors[o + 10];
        out[p + 14] = anchors[o + 11];
        out[p + 15] = anchors[o + 7];
    }
    out
}

/// Deterministic 22-bit instance seed for foliage fronds, bit-identical to TS `foliageSeed`.
#[inline]
pub fn foliage_seed(cx: i32, cz: i32, i: i32) -> u32 {
    let mut h = (cx as u32).wrapping_mul(73856093)
        ^ (cz as u32).wrapping_mul(19349663)
        ^ (i as u32).wrapping_mul(83492791);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    (h ^ (h >> 16)) & 0x3f_ffff
}

/// GPU shape table and scatter-rule -> shape index mapping.
pub struct FoliageTables {
    pub table: Vec<f32>,
    pub rule_shape: Vec<i32>,
}

pub fn foliage_tables(f: &FoliageLook, rule_ids: &[Option<&str>]) -> FoliageTables {
    let mut table = vec![0.0f32; FOLIAGE_ROWS * 4];
    let index: FxHashMap<&str, usize> = f
        .shapes
        .iter()
        .enumerate()
        .map(|(i, s)| (s.id.as_str(), i))
        .collect();
    for (i, s) in f.shapes.iter().enumerate().take(FROND_SHAPES) {
        let o = (FOLIAGE_HEAD + i * FROND_ROWS) * 4;
        table[o] = s.size.unwrap_or(1.6) as f32;
        table[o + 1] = s.planes.unwrap_or(2) as f32;
        table[o + 2] = s.count.unwrap_or(2) as f32;
        table[o + 3] = s.translucency.unwrap_or(0.45) as f32;
        table[o + 4] = s.stiffness.unwrap_or(0.5) as f32;
        table[o + 5] = i as f32;
    }
    let rule_shape = rule_ids
        .iter()
        .map(|rid| {
            rid.and_then(|r| f.rules.get(r))
                .and_then(|sid| index.get(sid.as_str()))
                .map_or(-1, |&idx| idx as i32)
        })
        .collect();
    FoliageTables { table, rule_shape }
}
