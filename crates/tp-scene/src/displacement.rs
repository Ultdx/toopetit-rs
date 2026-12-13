//! The terrain's displacement: a relief in volume, with fissures, ledges and overhangs, out of a map of heights.
//!
//! A heightmap holds one height a column: `p` is matter when `p.y < h(p.x, p.z)`. Displaced, the map is read beside the point instead:
//! `p.y < h(p.x + u, p.z + v)`. Read further up the slope, the rock comes out of the wall; read further down, it goes back.
//!
//! The rock is cut by two families of near-vertical joints, at right angles (`turn`). Each is looked at from its side: what the rules make
//! of it, `depth`, depends on the place **along** the joints' wall and on the height, not on the place **into** the rock. So the rock that
//! stands out goes on, at the same place along the wall, into the rock behind it: nothing can hang in the air, whatever the rules. A wall
//! facing one family shows that family's rules; one facing between them, both.
//!
//! What gives each family its sign and its share is the way the wall faces, read once a few metres around (`guides`), so that a fissure is a
//! hollow on both sides of a ridge.
//!
//! Its rules add up:
//! - `columns`: pillars between fissures that run up the wall, each broken at its own heights;
//! - `strata`: beds that run along the wall, each broken at its own places;
//! - `blocks`: no fissure runs through, three meet at each corner (a Voronoi lattice);
//! - `ridged` and `fractal`: continuous noises, for buttresses and porches, then for the grain of the rock.
//!
//! Rock is not a brickwork: most blocks are flush and few stand out (their draw cubed), a fissure opens and closes along its way, the edges of
//! a block are worn as far as it stands out or its fissure is open, and whole parts of a wall are left massive (`patchy`).
//!
//! All of it is in integers (1/16 of a voxel), the same on the CPU and in `terrain_gen.wgsl`; only the relief itself is read in floats.

use std::sync::Arc;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use tp_math::{js_cos, js_sin, rule_hash};

use crate::error::SceneError;
use crate::zones::{ZoneMaps, add_zone, each_node, zone_raw, zone_span, zone_weight};

/// Rules at most in a terrain, and the frame they share (the GPU's uniform holds as many).
pub const MAX_DISPLACEMENTS: usize = 8;
/// Words of a rule for the GPU (six `vec4<i32>`).
pub const DISPLACE_WORDS: usize = 24;
/// The largest block, and how far it may stand out or go back (voxels).
const SIZE_MOST: i32 = 2048;
const DEPTH_MOST: i32 = 512;
/// The longest wave of a noise (voxels).
const WAVE_MOST: i32 = 65536;
/// What tells the two families' draws apart.
const FAMILY: i32 = 0x3c6e_f35f;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DisplacementShape {
    Columns,
    Strata,
    Blocks,
    Ridged,
    Fractal,
}

/// One rule (lengths in voxels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct DisplacementRule {
    pub shape: DisplacementShape,
    /// Size of its blocks or waves, along the wall and up it.
    pub size: [i32; 2],
    /// How far a block stands out or goes back at most, a noise's amplitude.
    pub depth: i32,
    /// How far its fissures are from an even spacing, 0 to 1 (default 0.8).
    #[serde(default)]
    pub irregular: Option<f64>,
    /// How far a block's face leans, 0 to 1 (default 0).
    #[serde(default)]
    pub tilt: Option<f64>,
    /// How far its fissures (its beds) are from upright (from level), -1 to 1 (default 0): two rules that lean differently cross askew.
    #[serde(default)]
    pub lean: Option<f64>,
    /// How much of the wall is left without it, by large patches, 0 to 1 (default 0.5).
    #[serde(default)]
    pub patchy: Option<f64>,
    /// Its fissures: how far each side of one opens at the face, and how deep it goes, for the largest; most are tighter.
    #[serde(default)]
    pub crack: Option<[i32; 2]>,
    /// How far the edges of its blocks are worn round (default 0).
    #[serde(default)]
    pub wear: Option<i32>,
    /// Octaves of a noise, 1 to 4 (default 3).
    #[serde(default)]
    pub octaves: Option<i32>,
    #[serde(default)]
    pub seed: Option<i32>,
}

/// How the fissures wander: the lengths of their bends and how far these go, along the wall and up it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DisplacementBend {
    pub size: [i32; 2],
    pub by: [i32; 2],
}

/// `terrain.generator.params.displacement`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct DisplacementSpec {
    /// Where it acts: the zone's weight scales it.
    pub zone: String,
    /// A zone it keeps out of (a path, a landing).
    #[serde(default)]
    pub outside: Option<String>,
    /// Direction of the first family of joints, degrees about the vertical (default 0: along x).
    #[serde(default)]
    pub turn: Option<f64>,
    /// Slope of the beds along the two families, a quarter at most (default flat).
    #[serde(default)]
    pub dip: Option<[f64; 2]>,
    /// How far around the way a wall faces is read (default 250).
    #[serde(default)]
    pub span: Option<i32>,
    #[serde(default)]
    pub bend: Option<DisplacementBend>,
    pub rules: Vec<DisplacementRule>,
}

/// A compiled rule.
#[derive(Debug, Clone)]
pub struct Displacement {
    pub shape: DisplacementShape,
    pub size: [i32; 2],
    pub depth: i32,
    /// In 1/512 of a block (0.42 of one at most: two fissures never cross).
    irregular: i32,
    /// In 1/256.
    tilt: i32,
    lean: i32,
    patchy: i32,
    crack: [i32; 2],
    wear: i32,
    octaves: i32,
    seed: i32,
    /// Its smallest size: none of it in cells over a quarter of it.
    least: i32,
}

/// The rules of a terrain.
#[derive(Debug, Clone)]
pub struct Displacements {
    pub list: Vec<Displacement>,
    zone: i32,
    /// -1: none.
    outside: i32,
    /// The zones that hold which way the walls face, a family each.
    guides: [i32; 2],
    /// In 1/512.
    cos: i32,
    sin: i32,
    /// In 1/256.
    dip: [i32; 2],
    bend: [i32; 2],
    by: [i32; 2],
    seed: i32,
    /// How far it moves the surface at most, across.
    reach: i32,
    /// How far a family's rules bring the rock out at most, and take it back.
    sides: [i32; 2],
    zones: Arc<ZoneMaps>,
}

/// A column where the rules act: its place along each family's walls and its beds' height, how much each family moves it (1/1024).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Weights {
    at: [i32; 2],
    up: i32,
    share: [i32; 2],
    /// The zone's weight there, 0 to 256.
    pub most: i32,
}

/// What the displacement reads of the relief, its places in 1/16 of a voxel.
pub trait ReliefSource {
    /// Its height.
    fn height(&self, x: i32, z: i32) -> f64;
    /// Whether a point at height `y` (voxels) is under it.
    fn under(&self, x: i32, y: i32, z: i32) -> bool;
    /// Sure bounds of it over a box of voxel columns.
    fn span(&self, x: [i64; 2], z: [i64; 2]) -> [f64; 2];
}

/// The part of the rules' depths the rock bears, every [`Thickness::STEP`] voxels over a zone: a needle moved as far as it is thick, from all
/// its sides, would be cut from its foot, its top left in the air. Only what stands alone: judged by how thin the rock is one way, the
/// steps and spurs of a cliff were as thin, and lost their fissures.
struct Thickness {
    at: [i32; 2],
    n: [usize; 2],
    bears: Vec<f32>,
}

impl Thickness {
    const STEP: i32 = 32;
    /// How many times the rules' depths together the rock is wide to move as they say, and how many times them under a place it is measured.
    const WHOLE: f32 = 6.0;
    const UNDER: f32 = 2.0;

    /// `depths`: the rules' together.
    fn new(at: [i32; 2], size: [i32; 2], depths: f64, height: &(impl Fn(f64, f64) -> f64 + Sync)) -> Self {
        let n = size.map(|v| (v / Self::STEP + 1) as usize);
        let place = |k: usize, a: usize| (at[a] + [k % n[0], k / n[0]][a] as i32 * Self::STEP) as f64;
        let heights = each_node(n[0] * n[1], |k| height(place(k, 0), place(k, 1)) as f32);
        let depths = (depths as f32).max(1.0);
        // (how much rock stands about a place at the level `under` below it, all that it holds to there: the places taken from the highest
        // down, joined to those beside them)
        let mut order: Vec<u32> = (0..heights.len() as u32).collect();
        order.sort_unstable_by(|&a, &b| heights[b as usize].total_cmp(&heights[a as usize]).then(a.cmp(&b)));
        let (mut of, mut area) = (vec![u32::MAX; heights.len()], vec![0u32; heights.len()]);
        fn top(of: &mut [u32], mut k: u32) -> u32 {
            while of[k as usize] != k {
                of[k as usize] = of[of[k as usize] as usize];
                k = of[k as usize];
            }
            k
        }
        let mut bears = vec![1.0f32; heights.len()];
        let mut next = 0;
        for &q in &order {
            let level = heights[q as usize] - Self::UNDER * depths;
            while next < order.len() && heights[order[next] as usize] >= level {
                let k = order[next];
                (of[k as usize], area[k as usize]) = (k, 1);
                let (x, z) = ((k as usize % n[0]) as i64, (k as usize / n[0]) as i64);
                for (i, j) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    if (0..n[0] as i64).contains(&(x + i)) && (0..n[1] as i64).contains(&(z + j)) {
                        let b = (x + i) as usize + n[0] * (z + j) as usize;
                        if of[b] != u32::MAX {
                            let (a, b) = (top(&mut of, k), top(&mut of, b as u32));
                            if a != b {
                                let (a, b) = if area[a as usize] >= area[b as usize] { (a, b) } else { (b, a) };
                                of[b as usize] = a;
                                area[a as usize] += area[b as usize];
                            }
                        }
                    }
                }
                next += 1;
            }
            // (a disc of that much rock: how wide it is)
            let wide = 2.0 * (area[top(&mut of, q) as usize] as f32 / std::f32::consts::PI).sqrt();
            bears[q as usize] = (wide * Self::STEP as f32 / (Self::WHOLE * depths)).min(1.0);
        }
        // (growing again away from it little by little: the ground beside a needle, moved more than the needle, showed a part of it there
        // too, apart from it)
        let grow = Self::STEP as f32 / depths;
        let reach = |b: &mut Vec<f32>, k: usize, from: [(i64, i64); 4]| {
            let (x, z) = ((k % n[0]) as i64, (k / n[0]) as i64);
            for (i, j) in from {
                if (0..n[0] as i64).contains(&(x + i)) && (0..n[1] as i64).contains(&(z + j)) {
                    let d = if i != 0 && j != 0 { 1.4142 } else { 1.0 };
                    b[k] = b[k].min(b[(x + i) as usize + n[0] * (z + j) as usize] + d * grow);
                }
            }
        };
        for k in 0..bears.len() {
            reach(&mut bears, k, [(-1, 0), (-1, -1), (0, -1), (1, -1)]);
        }
        for k in (0..bears.len()).rev() {
            reach(&mut bears, k, [(1, 0), (1, 1), (0, 1), (-1, 1)]);
        }
        Self { at, n, bears }
    }

    /// The least of it within `r` voxels of a place on both axes.
    fn about(&self, x: i32, z: i32, r: i32) -> f64 {
        let span = |v: i32, a: usize| {
            let end = |v: i32| v.div_euclid(Self::STEP).clamp(0, self.n[a] as i32 - 1) as usize;
            end(v - r - self.at[a] + Self::STEP - 1)..=end(v + r - self.at[a])
        };
        span(z, 1).flat_map(|j| span(x, 0).map(move |i| (i, j))).map(|(i, j)| self.bears[i + self.n[0] * j]).fold(1.0f32, f32::min) as f64
    }
}

/// The zones that hold which way the walls face, made once the relief is known (`height`, its curves and rivers counted): per family, how
/// much the ground rises that way within `span`, 0 (all of it down) to 255 (all of it up); less where the rock is thin ([`Thickness`]).
pub fn make_guides(spec: &DisplacementSpec, zones: &mut ZoneMaps, height: impl Fn(f64, f64) -> f64 + Sync) -> Result<(), SceneError> {
    let Some(zone) = zones.index_of(&spec.zone) else { return Ok(()) };
    let head = zones.heads[zone];
    let cell = head.cell.max(64);
    if cell > 512 {
        return Err(SceneError::validation("terrain.displacement.zone: its cell is 512 voxels at most".to_string()));
    }
    let (nx, nz) = ((head.nx * head.cell).div_euclid(cell) + 2, (head.nz * head.cell).div_euclid(cell) + 2);
    let a = spec.turn.unwrap_or(0.0).to_radians();
    // (the same on every machine: its zones are made by a server and by each of its clients)
    let (sin, cos) = (js_sin(a), js_cos(a));
    let span = spec.span.unwrap_or(250) as f64;
    let thick = Thickness::new([head.x0, head.z0], [nx * cell, nz * cell], spec.rules.iter().map(|r| r.depth as f64).sum(), &height);
    let told = each_node((nx * nz) as usize, |k| {
        let (x, z) = ((head.x0 + (k as i32 % nx) * cell) as f64, (head.z0 + (k as i32 / nx) * cell) as f64);
        // (a disc of it: rings of eight at a half and the whole of the span)
        let mut g = [0.0f64; 2];
        for n in 0..16 {
            let a = (n % 8) as f64 * std::f64::consts::FRAC_PI_4 + if n < 8 { 0.0 } else { std::f64::consts::FRAC_PI_8 };
            let r = if n < 8 { span } else { 0.5 * span };
            let (c, s) = (js_cos(a), js_sin(a));
            let h = height(x + r * c, z + r * s);
            g[0] += h * c * span / r;
            g[1] += h * s * span / r;
        }
        // (a rise per voxel: 8 of the 16 samples tell each axis)
        let g = g.map(|v| v / (8.0 * span));
        let l = (g[0] * g[0] + g[1] * g[1]).sqrt();
        let way = [cos * g[0] + sin * g[1], cos * g[1] - sin * g[0]];
        // (as far as this cell counts between its neighbours)
        let bears = thick.about(x as i32, z as i32, cell);
        way.map(|w| (128.0 + 127.0 * (bears * (1.5 * w / (l + 0.15)).clamp(-1.0, 1.0))).round() as u8)
    });
    let out = [0, 1].map(|f| told.iter().map(|v| v[f]).collect::<Vec<u8>>());
    for (f, g) in out.iter().enumerate() {
        add_zone(zones, &format!("{GUIDE}{f}"), head.x0, head.z0, nx, nz, cell, g)?;
    }
    Ok(())
}

/// The guides' ids: no scene's zone may have one.
const GUIDE: &str = "\u{1}displacement-";

pub fn build_displacements(spec: Option<&DisplacementSpec>, zones: &Arc<ZoneMaps>) -> Result<Option<Displacements>, SceneError> {
    let Some(spec) = spec.filter(|s| !s.rules.is_empty()) else {
        return Ok(None);
    };
    let w = "terrain.displacement";
    let bad = |what: String| SceneError::validation(format!("{w}.{what}"));
    if spec.rules.len() >= MAX_DISPLACEMENTS {
        return Err(bad(format!("rules: {} at most", MAX_DISPLACEMENTS - 1)));
    }
    let zone_of = |id: &str, name: &str| zones.index_of(id).map(|z| z as i32).ok_or_else(|| bad(format!("{name}: unknown zone '{id}'")));
    let zone = zone_of(&spec.zone, "zone")?;
    let outside = spec.outside.as_deref().map_or(Ok(-1), |id| zone_of(id, "outside"))?;
    let turn = spec.turn.unwrap_or(0.0);
    if !turn.is_finite() {
        return Err(bad("turn: degrees".into()));
    }
    let dip = spec.dip.unwrap_or([0.0; 2]);
    // (the GPU's table about a node holds its beds as steep as that at most)
    if dip.iter().any(|v| !v.is_finite() || v.abs() > 0.25) {
        return Err(bad("dip: slopes in -0.25..=0.25".into()));
    }
    if spec.span.is_some_and(|v| !(16..=4096).contains(&v)) {
        return Err(bad("span: 16..=4096 voxels".into()));
    }
    let (mut bend, mut by) = ([0; 2], [0; 2]);
    if let Some(b) = &spec.bend {
        if b.size.iter().any(|v| !(16..=WAVE_MOST).contains(v)) || b.by.iter().zip(&b.size).any(|(v, l)| !(0..=256.min(l / 4)).contains(v)) {
            return Err(bad(format!("bend: sizes of 16..={WAVE_MOST} voxels, by 0..=256, a quarter of them at most")));
        }
        (bend, by) = (b.size, b.by);
    }
    let mut list = Vec::with_capacity(spec.rules.len());
    let (mut out, mut back) = (0, 0);
    for (k, s) in spec.rules.iter().enumerate() {
        let bad = |what: &str| bad(format!("rules[{k}].{what}"));
        let noise = matches!(s.shape, DisplacementShape::Fractal | DisplacementShape::Ridged);
        let most = if noise { WAVE_MOST } else { SIZE_MOST };
        if s.size.iter().any(|v| !(8..=most).contains(v)) {
            return Err(bad(&format!("size: 8..={most} voxels along the wall and up it")));
        }
        if !(0..=DEPTH_MOST).contains(&s.depth) {
            return Err(bad(&format!("depth: 0..={DEPTH_MOST} voxels")));
        }
        let unit = |v: Option<f64>, def: f64, name: &str| {
            let v = v.unwrap_or(def);
            if v.is_finite() && (0.0..=1.0).contains(&v) { Ok(v) } else { Err(bad(&format!("{name}: 0..=1"))) }
        };
        let irregular = (unit(s.irregular, 0.8, "irregular")? * 215.0).round() as i32;
        let tilt = (unit(s.tilt, 0.0, "tilt")? * 256.0).round() as i32;
        let patchy = (unit(s.patchy, if noise { 0.0 } else { 0.5 }, "patchy")? * 256.0).round() as i32;
        let lean = s.lean.unwrap_or(0.0);
        if !(lean.is_finite() && lean.abs() <= 1.0) {
            return Err(bad("lean: -1..=1"));
        }
        let lean = (lean * 256.0).round() as i32;
        let crack = s.crack.unwrap_or([0; 2]);
        if !(0..=64).contains(&crack[0]) || !(0..=DEPTH_MOST).contains(&crack[1]) {
            return Err(bad(&format!("crack: 0..=64 voxels each side, 0..={DEPTH_MOST} deep")));
        }
        let wear = s.wear.unwrap_or(0);
        if !(0..=64).contains(&wear) {
            return Err(bad("wear: 0..=64 voxels"));
        }
        if noise && (s.crack.is_some() || s.wear.is_some() || s.tilt.is_some() || s.irregular.is_some()) {
            return Err(bad("shape: a noise has no blocks to crack, wear, lean or space"));
        }
        let octaves = s.octaves.unwrap_or(3);
        if !(1..=4).contains(&octaves) {
            return Err(bad("octaves: 1..=4"));
        }
        // (a leaning block: by half its size at each end, the largest nearly twice its rule's)
        let slant = tilt * (s.size[0] + s.size[1]) / 256;
        let rule = Displacement {
            shape: s.shape,
            size: s.size,
            depth: s.depth,
            irregular,
            tilt,
            lean,
            patchy,
            crack,
            wear,
            octaves,
            seed: s.seed.unwrap_or(0).wrapping_add(k as i32 * 7919),
            least: s.size[0].min(s.size[1]),
        };
        out += s.depth + slant;
        back += s.depth + slant + crack[1] * 3 / 2 + 2 * wear;
        list.push(rule);
    }
    // (the two families together, a voxel for the rounding)
    let reach = out.max(back) * 3 / 2 + 2;
    if reach > 2000 {
        return Err(bad("rules: together they move the surface by 13 m at most".into()));
    }
    let guide = |f: usize| zones.index_of(&format!("{GUIDE}{f}")).map_or(-1, |z| z as i32);
    let a = turn.to_radians();
    Ok(Some(Displacements {
        list,
        zone,
        outside,
        guides: [guide(0), guide(1)],
        cos: (512.0 * js_cos(a)).round() as i32,
        sin: (512.0 * js_sin(a)).round() as i32,
        dip: dip.map(|v| (v * 256.0).round() as i32),
        bend,
        by,
        seed: spec.rules[0].seed.unwrap_or(0),
        reach,
        sides: [out, back],
        zones: Arc::clone(zones),
    }))
}

/// Value noise, -16384 to 16384, over a lattice of `size` voxels, smoothed between its nodes.
#[inline]
fn noise(x: i32, y: i32, size: [i32; 2], seed: i32) -> i32 {
    let part = |v: i32, l: i32| {
        let c = v.div_euclid(l);
        let t = (v - c * l) * 4096 / l;
        (c, ((t * t) >> 12) * (3 * 4096 - 2 * t) >> 12)
    };
    let ((cx, fx), (cy, fy)) = (part(x, size[0]), part(y, size[1]));
    let at = |i: i32, j: i32| (rule_hash(cx + i, cy + j, seed) & 32767) as i32;
    let mix = |a: i32, b: i32, t: i32| a + (((b - a) * t) >> 12);
    mix(mix(at(0, 0), at(1, 0), fx), mix(at(0, 1), at(1, 1), fx), fy) - 16384
}

/// The whole part of a square root, the same on both sides whatever the precision of theirs.
#[inline]
fn root(v: i32) -> i32 {
    let mut r = (v as f32).sqrt() as i32;
    while r * r > v {
        r -= 1;
    }
    while (r + 1) * (r + 1) <= v {
        r += 1;
    }
    r
}

/// How open a fissure is along its way, 0 to 256: closed over a good part of it.
#[inline]
fn open_along(edge: i32, along: i32, l: i32, seed: i32) -> i32 {
    let c = along.div_euclid(l);
    let t = (along - c * l) * 256 / l;
    let f = ((t * t) >> 8) * (3 * 256 - 2 * t) >> 8;
    let at = |c: i32| (rule_hash(c, edge, seed) & 1023) as i32;
    ((at(c) * (256 - f) + at(c + 1) * f) / 512 - 224).clamp(0, 256)
}

/// [`noise`] at `N` heights of one place: the lattice's values on either side worked out once for each of its rows.
#[inline]
fn noise_run<const N: usize>(x: i32, at: &[i32; N], size: [i32; 2], seed: i32) -> [i32; N] {
    let cx = x.div_euclid(size[0]);
    let t = (x - cx * size[0]) * 4096 / size[0];
    let fx = ((t * t) >> 12) * (3 * 4096 - 2 * t) >> 12;
    let row = |j: i32| {
        let at = |i: i32| (rule_hash(cx + i, j, seed) & 32767) as i32;
        let (a, b) = (at(0), at(1));
        a + (((b - a) * fx) >> 12)
    };
    let l = size[1];
    let mut c = at[0].div_euclid(l);
    let (mut a, mut b) = (row(c), row(c + 1));
    let mut from = c * l;
    at.map(|y| {
        // (the heights go up)
        while y >= from + l {
            (c, from) = (c + 1, from + l);
            (a, b) = (b, row(c + 1));
        }
        let t = (y - from) * 4096 / l;
        let fy = ((t * t) >> 12) * (3 * 4096 - 2 * t) >> 12;
        a + (((b - a) * fy) >> 12) - 16384
    })
}

/// The fissures of one axis about a place, kept from a height to the next: four of them, by their numbers.
struct Lines {
    l: i32,
    irregular: i32,
    i: i32,
    at: [i32; 4],
    hash: [u32; 4],
}

impl Lines {
    fn new(l: i32, irregular: i32) -> Self {
        Self { l, irregular, i: i32::MIN, at: [0; 4], hash: [0; 4] }
    }

    /// [`between`], and the hash of the nearer fissure. (`i` forgotten when the fissures are no longer the same ones.)
    #[inline]
    fn between(&mut self, p: i32, hash: impl Fn(i32) -> u32) -> (Between, u32) {
        let l = self.l;
        if self.i == i32::MIN || p < self.i * l || p >= (self.i + 1) * l {
            self.i = p.div_euclid(l);
            for k in 0..4 {
                let n = self.i - 1 + k as i32;
                self.hash[k] = hash(n);
                self.at[k] = n * l + ((((self.hash[k] & 1023) as i32 - 512) * self.irregular * (l >> 6)) >> 12);
            }
        }
        let (a, b) = (self.at[1], self.at[2]);
        let k = if p < a { 0 } else if p >= b { 2 } else { 1 };
        let (lo, hi) = (self.at[k], self.at[k + 1]);
        let block = self.i - 1 + k as i32;
        let (n, far) = if p - lo < hi - p { (k, p - lo) } else { (k + 1, hi - p) };
        (Between { block, mid: (lo + hi) >> 1, edge: self.i - 1 + n as i32, far }, self.hash[n])
    }
}

/// The sites of a lattice about a place, kept from a height to the next: nine of them.
struct Near {
    l: [i32; 2],
    irregular: i32,
    seed: i32,
    cell: [i32; 2],
    sites: [([i32; 2], u32); 9],
    per: [f64; 2],
}

impl Near {
    fn new(l: [i32; 2], irregular: i32, seed: i32) -> Self {
        Self { l, irregular, seed, cell: [i32::MIN; 2], sites: [([0; 2], 0); 9], per: l.map(|l| 4096.0 / l as f64) }
    }

    /// The squared distances of the nearest site and of the next (in 1/4096 of a block), how far the nearest is (1/16 of a voxel), their
    /// hashes.
    #[inline]
    fn sites(&mut self, p: [i32; 2]) -> (i32, i32, [i32; 2], [u32; 2]) {
        let (l, c) = (self.l, self.cell);
        if c[0] == i32::MIN || (0..2).any(|k| p[k] < c[k] * l[k] || p[k] >= (c[k] + 1) * l[k]) {
            self.cell = [0, 1].map(|k| p[k].div_euclid(l[k]));
            for (n, site) in self.sites.iter_mut().enumerate() {
                let at = [self.cell[0] + n as i32 % 3 - 1, self.cell[1] + n as i32 / 3 - 1];
                let h = rule_hash(at[0], at[1], self.seed);
                let drawn = [h & 1023, (h >> 10) & 1023];
                *site = ([0, 1].map(|k| at[k] * l[k] + l[k] / 2 + (((drawn[k] as i32 - 512) * self.irregular * (l[k] >> 6)) >> 12)), h);
            }
        }
        // (`from * 4096 / l`, its fraction dropped: never within 1/32768 of a whole number unless it is one)
        let part = |v: i32, per: f64| (v as f64 * per + if v < 0 { -1e-6 } else { 1e-6 }) as i32;
        let (mut best, mut next) = ((i32::MAX, 0), (i32::MAX, 0));
        for (n, (at, _)) in self.sites.iter().enumerate() {
            let (x, y) = (part(p[0] - at[0], self.per[0]), part(p[1] - at[1], self.per[1]));
            let d = x * x + y * y;
            if d < best.0 {
                next = best;
                best = (d, n);
            } else if d < next.0 {
                next = (d, n);
            }
        }
        let (at, h) = self.sites[best.1];
        (best.0, next.0, [p[0] - at[0], p[1] - at[1]], [h, self.sites[next.1].1])
    }
}

/// A place between the fissures of one axis: the block, its two ends and the nearer of the two fissures, all in 1/16 of a voxel.
struct Between {
    block: i32,
    mid: i32,
    /// The nearer fissure's number, and how far it is.
    edge: i32,
    far: i32,
}

/// Where `p` is among fissures `l` apart, each drawn aside by `hash`.
#[inline]
fn between(p: i32, l: i32, irregular: i32, hash: impl Fn(i32) -> u32) -> Between {
    let at = |i: i32| i * l + ((((hash(i) & 1023) as i32 - 512) * irregular * (l >> 6)) >> 12);
    let i = p.div_euclid(l);
    let (a, b) = (at(i), at(i + 1));
    let (block, lo, hi) = if p < a { (i - 1, at(i - 1), a) } else if p >= b { (i + 1, b, at(i + 2)) } else { (i, a, b) };
    let (edge, far) = if p - lo < hi - p { (block, p - lo) } else { (block + 1, hi - p) };
    Between { block, mid: (lo + hi) >> 1, edge, far }
}

/// How open a fissure is at its most, 0 to 254: few are.
#[inline]
fn strength(hash: u32) -> i32 {
    let v = ((hash >> 10) & 255) as i32;
    (v * v) >> 8
}

impl Displacement {
    #[inline]
    fn shown(&self, s: i32) -> bool {
        4 * s <= self.least
    }

    /// What it adds at a place along the wall and up it (voxels; `bent`: the same in 1/16, its fissures' bends counted), in 1/16 of a voxel.
    fn depth_at(&self, p: [i32; 2], bent: [i32; 2], family: i32, s: i32) -> i32 {
        let seed = self.seed ^ (family * FAMILY);
        // (its part of the wall: all of it, or less down to none over the patches it leaves massive)
        let part = if self.patchy == 0 {
            256
        } else {
            let n = noise(p[0], p[1], self.size.map(|l| 4 * l), seed ^ 0x3ad7);
            256 - ((self.patchy * (128 - n / 48).clamp(0, 256)) >> 8)
        };
        // (askew: the two families the other way about)
        let lean = self.lean * (1 - 2 * family);
        let (p, bent) = if self.shape == DisplacementShape::Strata {
            ([p[0], p[1] + ((lean * p[0]) >> 8)], [bent[0], bent[1] + ((lean * bent[0]) >> 8)])
        } else {
            ([p[0] + ((lean * p[1]) >> 8), p[1]], [bent[0] + ((lean * bent[1]) >> 8), bent[1]])
        };
        if matches!(self.shape, DisplacementShape::Ridged | DisplacementShape::Fractal) {
            let (mut v, mut sum) = (0, 0);
            for o in 0..self.octaves {
                let g = 1 << (self.octaves - 1 - o);
                sum += g;
                if o > 0 && (self.least >> o) < 2 * s {
                    continue;
                }
                let n = noise(p[0], p[1], self.size.map(|l| (l >> o).max(2)), seed ^ (o + 1).wrapping_mul(0x1656_67b1));
                v += g * if self.shape == DisplacementShape::Ridged { 16384 - 2 * n.abs() } else { n };
            }
            return (((self.depth * (v / sum)) >> 10) * part) >> 8;
        }
        if self.shape == DisplacementShape::Blocks {
            return (self.block_at(bent, seed, s) * part) >> 8;
        }
        // (its fissures that run through, then those of the block between them)
        let (main, other) = if self.shape == DisplacementShape::Columns { (0, 1) } else { (1, 0) };
        let l = self.size.map(|v| 16 * v);
        let through = |i: i32| rule_hash(i, 17, seed);
        let a = between(bent[main], l[main], self.irregular, through);
        let own = |j: i32| rule_hash(j, a.block, seed ^ 0x51ed_270b);
        let b = between(bent[other], l[other], self.irregular, own);
        (self.pillar(&a, through(a.edge), &b, own(b.edge), bent[main], bent[other], l[other], seed, s) * part) >> 8
    }

    /// What a rule of columns or of strata adds between its fissures: those that run through (`a`, their hash), the block's own (`b`), the
    /// place along each axis.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn pillar(&self, a: &Between, ha: u32, b: &Between, hb: u32, main: i32, other: i32, l: i32, seed: i32, s: i32) -> i32 {
        let h = rule_hash(a.block, b.block, seed ^ 0x2c1b_3c6d);
        let (d, out) = self.face(h, [main - a.mid, other - b.mid]);
        // (how open they are where it is: a fissure that runs through over half its blocks' length, the others by their own draw)
        let crack = strength(ha);
        let open = if a.far < (16 * self.crack[0]).max(32 * self.wear) && crack > 0 { open_along(a.edge, other, (l * 3) >> 2, seed ^ 0x0b5f) } else { 0 };
        d - self.worn(a.far, crack * open >> 8, out, 1, s) - self.worn(b.far, strength(hb), out, 2, s)
    }

    /// [`Self::depth_at`] added at `N` heights of one place.
    fn add_run<const N: usize>(&self, p: i32, at: &[i32; N], bent: &[[i32; N]; 2], family: i32, s: i32, out: &mut [i32; N]) {
        let seed = self.seed ^ (family * FAMILY);
        let part: [i32; N] = if self.patchy == 0 {
            [256; N]
        } else {
            noise_run(p, at, self.size.map(|l| 4 * l), seed ^ 0x3ad7).map(|n| 256 - ((self.patchy * (128 - n / 48).clamp(0, 256)) >> 8))
        };
        let lean = self.lean * (1 - 2 * family);
        if matches!(self.shape, DisplacementShape::Ridged | DisplacementShape::Fractal) {
            if lean != 0 {
                for n in 0..N {
                    out[n] += self.depth_at([p, at[n]], [bent[0][n], bent[1][n]], family, s);
                }
                return;
            }
            let (mut v, mut sum) = ([0; N], 0);
            for o in 0..self.octaves {
                let g = 1 << (self.octaves - 1 - o);
                sum += g;
                if o > 0 && (self.least >> o) < 2 * s {
                    continue;
                }
                let told: [i32; N] = noise_run(p, at, self.size.map(|l| (l >> o).max(2)), seed ^ (o + 1).wrapping_mul(0x1656_67b1));
                for (v, n) in v.iter_mut().zip(told) {
                    *v += g * if self.shape == DisplacementShape::Ridged { 16384 - 2 * n.abs() } else { n };
                }
            }
            for n in 0..N {
                out[n] += (((self.depth * (v[n] / sum)) >> 10) * part[n]) >> 8;
            }
            return;
        }
        let l = self.size.map(|v| 16 * v);
        if self.shape == DisplacementShape::Blocks {
            let mut near = Near::new(l, self.irregular, seed);
            for n in 0..N {
                let b = [bent[0][n] + ((lean * bent[1][n]) >> 8), bent[1][n]];
                let (best, next, from, hashes) = near.sites(b);
                out[n] += (self.block_face(best, next, from, hashes, s) * part[n]) >> 8;
            }
            return;
        }
        let up = self.shape == DisplacementShape::Strata;
        let (main, other) = if up { (1, 0) } else { (0, 1) };
        let (mut through, mut own, mut of) = (Lines::new(l[main], self.irregular), Lines::new(l[other], self.irregular), i32::MIN);
        for n in 0..N {
            let b = if up { [bent[0][n], bent[1][n] + ((lean * bent[0][n]) >> 8)] } else { [bent[0][n] + ((lean * bent[1][n]) >> 8), bent[1][n]] };
            let (a, ha) = through.between(b[main], |i| rule_hash(i, 17, seed));
            if a.block != of {
                (of, own.i) = (a.block, i32::MIN);
            }
            let (c, hc) = own.between(b[other], |j| rule_hash(j, of, seed ^ 0x51ed_270b));
            out[n] += (self.pillar(&a, ha, &c, hc, b[main], b[other], l[other], seed, s) * part[n]) >> 8;
        }
    }

    /// A block's face: how far it stands out at a place (1/16 of a voxel from its middle), and how much of its rule's depth that is, 0 to 256
    /// (none when it is flush or goes back).
    #[inline]
    fn face(&self, h: u32, from: [i32; 2]) -> (i32, i32) {
        let v = (h & 1023) as i32 * 2 - 1023;
        let v = (((v * v) >> 10) * v) >> 10;
        let mut d = v * (16 * self.depth) / 1023;
        if self.tilt > 0 {
            for (k, p) in from.into_iter().enumerate() {
                let turn = ((h >> (10 + 10 * k)) & 1023) as i32 - 512;
                d += (((turn * self.tilt) >> 5) * (p >> 4)) >> 8;
            }
        }
        (d, (v >> 2).clamp(0, 256))
    }

    /// What a rule of `blocks` adds at a place (1/16 of a voxel).
    fn block_at(&self, p: [i32; 2], seed: i32, s: i32) -> i32 {
        let (best, next, from, hashes) = Near::new(self.size.map(|v| 16 * v), self.irregular, seed).sites(p);
        self.block_face(best, next, from, hashes, s)
    }

    /// The same from its site and the next one: their squared distances (in 1/4096 of a block), how far its own is, their hashes.
    #[inline]
    fn block_face(&self, best: i32, next: i32, from: [i32; 2], [h, hn]: [u32; 2], s: i32) -> i32 {
        // (how far from the line between the two blocks)
        let far = (root(next) - root(best)) * self.size[0].min(self.size[1]) >> 9;
        let (d, out) = self.face(h.wrapping_mul(0x9e37_79b1) ^ (h >> 7), from);
        let edge = h.wrapping_add(hn).wrapping_mul(0x85eb_ca6b);
        d - self.worn(far, strength(edge ^ (edge >> 15)), out, 1, s)
    }

    /// How far a place `t` from its nearer fissure is hollowed: by the fissure, as open as `f` (0 to 256; `part`: those of a block half as
    /// deep), then by the edge worn round, as far as the block stands out (`stands`) or the fissure is open.
    #[inline]
    fn worn(&self, t: i32, f: i32, stands: i32, part: i32, s: i32) -> i32 {
        let mut out = 0;
        if self.crack[0] >= s && f > 0 {
            let w = (self.crack[0] * (64 + ((f * 3) >> 2))) >> 4;
            if t < w {
                out += ((self.crack[1] * f) >> 4) / part * (w - t) / w;
            }
        }
        if 2 * self.wear >= s && self.wear > 0 {
            let r = 32 * self.wear;
            if t < r {
                let q = r - t;
                out += ((16 * self.wear * (q * q / r) / r) * f.max(stands)) >> 8;
            }
        }
        out
    }

    fn words(&self) -> [i32; DISPLACE_WORDS] {
        let shape = match self.shape {
            DisplacementShape::Columns => 0,
            DisplacementShape::Strata => 1,
            DisplacementShape::Ridged => 2,
            DisplacementShape::Fractal => 3,
            DisplacementShape::Blocks => 4,
        };
        let mut out = [0; DISPLACE_WORDS];
        out[..14].copy_from_slice(&[
            shape,
            self.size[0],
            self.size[1],
            self.depth,
            self.irregular,
            self.tilt,
            self.crack[0],
            self.crack[1],
            self.wear,
            self.octaves,
            self.seed,
            self.least,
            self.lean,
            self.patchy,
        ]);
        out
    }
}

impl Displacements {
    /// The column of voxels `(x, z)`, or none where the rules do not act (the relief there is the map's, untouched).
    pub fn weights(&self, x: i32, z: i32) -> Option<Weights> {
        let maps = &*self.zones;
        let mut v = zone_weight(maps, self.zone as usize, x as f64, z as f64) as i32;
        if self.outside >= 0 && v > 0 {
            v = v * (255 - zone_weight(maps, self.outside as usize, x as f64, z as f64) as i32) / 255;
        }
        if v == 0 {
            return None;
        }
        let most = v + (v >> 7);
        let share = self.guides.map(|g| {
            if g < 0 {
                return 0;
            }
            let (v, cc) = zone_raw(maps, g as usize, x, z);
            ((v * 8 / cc - 1024) * most) >> 8
        });
        let (a, b) = ((x * self.cos + z * self.sin) >> 9, (z * self.cos - x * self.sin) >> 9);
        // (a family's fissures go into the rock along its own direction: their place along the wall is the other's)
        let wander = |p: i32, q: i32, seed: i32| {
            if self.by[0] == 0 { p } else { p + (self.by[0] * noise(q, p, [2 * self.bend[0], 8 * self.bend[0]], self.seed ^ seed)) / 16384 }
        };
        Some(Weights { at: [wander(b, a, 0x7a3d), wander(a, b, 0x19e5)], up: (self.dip[0] * a + self.dip[1] * b) >> 8, share, most })
    }

    /// How far it moves the surface across at most (voxels).
    pub fn reach(&self) -> i32 {
        self.reach
    }

    /// How far the surface may move over a box of voxel columns; none where no rule acts.
    pub fn reach_over(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> Option<i32> {
        let span = |zone: i32| zone_span(&self.zones, zone as usize, x0, x1, z0, z1);
        (span(self.zone)[1] > 0 && (self.outside < 0 || span(self.outside)[0] < 255)).then_some(self.reach)
    }

    /// What the rules make of a place along a family's walls and up them (beds' height), in 1/16 of a voxel: out of the wall, or into it.
    pub fn depth(&self, family: usize, p: i32, y: i32, s: i32) -> i32 {
        let f = family as i32;
        let mut bent = [16 * p, 16 * y];
        if self.by != [0; 2] {
            for (k, bent) in bent.iter_mut().enumerate() {
                let seed = self.seed ^ (f * FAMILY) ^ (0x2545 + 0x6c8e * k as i32);
                let n = 4 * noise(p, y, self.bend, seed) + 2 * noise(p, y, self.bend.map(|l| (l / 3).max(2)), seed ^ 0x1357) + noise(p, y, self.bend.map(|l| (l / 9).max(2)), seed ^ 0x2468);
                *bent += self.by[k] * (n / 7) / 1024;
            }
        }
        let d: i32 = self.list.iter().filter(|r| r.shown(s)).map(|r| r.depth_at([p, y], bent, f, s)).sum();
        d.clamp(-32000, 32000)
    }

    /// Where the relief is read for a column moved by `d` (its two families' depths), in 1/16 of a voxel.
    #[inline]
    fn read_at(&self, x: i32, z: i32, w: &Weights, d: [i32; 2]) -> [i32; 2] {
        let (u, v) = ((d[0] * w.share[0]) >> 10, (d[1] * w.share[1]) >> 10);
        [16 * x + ((u * self.cos - v * self.sin) >> 9), 16 * z + ((u * self.sin + v * self.cos) >> 9)]
    }

    /// What the rules make of column `w` at height `y`, by family: read in cells of `s` voxels, along its walls as up them; in cells of a
    /// voxel, between the places told every second one ([`Self::run`]).
    fn depths(&self, w: &Weights, y: i32, s: i32) -> [i32; 2] {
        let half = (s - 1) >> 1;
        let row = y.div_euclid(s) + w.up.div_euclid(s);
        [0, 1].map(|f| {
            if w.share[f] == 0 {
                0
            } else if s == 1 {
                let (p, r) = (w.at[f], row);
                let told = [p >> 1, (p + 1) >> 1].map(|l| [r >> 1, (r + 1) >> 1].map(|r| self.depth(f, 2 * l, 2 * r, 1)));
                (told[0][0] + told[1][0] + told[0][1] + told[1][1] + 2) >> 2
            } else {
                self.depth(f, w.at[f].div_euclid(s) * s + half, row * s + half, s)
            }
        })
    }

    /// [`Self::depth`] at `N` heights of one place along the walls, `by` voxels apart from `y` up: what they share worked out once.
    fn run<const N: usize>(&self, family: usize, p: i32, y: i32, by: i32, s: i32) -> [i32; N] {
        let f = family as i32;
        let at: [i32; N] = std::array::from_fn(|k| y + k as i32 * by);
        let mut bent = [[16 * p; N], at.map(|y| 16 * y)];
        if self.by != [0; 2] {
            for (k, bent) in bent.iter_mut().enumerate() {
                let seed = self.seed ^ (f * FAMILY) ^ (0x2545 + 0x6c8e * k as i32);
                let a: [i32; N] = noise_run(p, &at, self.bend, seed);
                let b: [i32; N] = noise_run(p, &at, self.bend.map(|l| (l / 3).max(2)), seed ^ 0x1357);
                let c: [i32; N] = noise_run(p, &at, self.bend.map(|l| (l / 9).max(2)), seed ^ 0x2468);
                for n in 0..N {
                    bent[n] += self.by[k] * ((4 * a[n] + 2 * b[n] + c[n]) / 7) / 1024;
                }
            }
        }
        let mut out = [0; N];
        for r in self.list.iter().filter(|r| r.shown(s)) {
            r.add_run(p, &at, &bent, f, s, &mut out);
        }
        out.map(|d| d.clamp(-32000, 32000))
    }

    /// Whether the cell of `s` voxels centred on `p` is matter.
    fn filled<R: ReliefSource + ?Sized>(&self, r: &R, p: [i32; 3], w: &Weights, s: i32) -> bool {
        let d = self.depths(w, p[1], s);
        let [x, z] = self.read_at(p[0], p[2], w, d);
        r.under(x, p[1] - ((s - 1) >> 1), z)
    }

    /// [`Self::filled`] for one voxel of the world.
    pub fn solid<R: ReliefSource + ?Sized>(&self, r: &R, p: [i32; 3], weights: &Weights) -> bool {
        self.filled(r, p, weights, 1)
    }

    /// [`Self::solid`] at `N` heights of column `(x, z)`, `by` voxels apart (an even number) from `y` up: what they share worked out once.
    pub fn solids<const N: usize, R: ReliefSource + ?Sized>(&self, r: &R, [x, z]: [i32; 2], w: &Weights, y: i32, by: i32) -> [bool; N] {
        debug_assert!(by % 2 == 0);
        let row = y + w.up;
        let d = [0, 1].map(|f| {
            let mut sum = [2i32; N];
            if w.share[f] != 0 {
                // (between the places told every second voxel: [`Self::depths`])
                let sides = |v: i32| if v & 1 == 0 { ([v >> 1; 2], 1) } else { ([v >> 1, (v >> 1) + 1], 2) };
                let ((lanes, nl), (rows, nr)) = (sides(w.at[f]), sides(row));
                for l in &lanes[..nl] {
                    for t in &rows[..nr] {
                        let told: [i32; N] = self.run(f, 2 * l, 2 * t, by, 1);
                        sum.iter_mut().zip(told).for_each(|(s, v)| *s += v * (4 / (nl * nr)) as i32);
                    }
                }
            }
            sum.map(|s| s >> 2)
        });
        std::array::from_fn(|k| {
            let [qx, qz] = self.read_at(x, z, w, [d[0][k], d[1][k]]);
            r.under(qx, y + k as i32 * by, qz)
        })
    }

    /// [`Self::solids`] to a voxel or two: each height read at its own place, not between those told about it. Some twice as fast.
    pub fn solids_about<const N: usize, R: ReliefSource + ?Sized>(&self, r: &R, [x, z]: [i32; 2], w: &Weights, y: i32, by: i32) -> [bool; N] {
        let d = [0, 1].map(|f| if w.share[f] == 0 { [0; N] } else { self.run(f, w.at[f], y + w.up, by, 1) });
        std::array::from_fn(|k| {
            let [qx, qz] = self.read_at(x, z, w, [d[0][k], d[1][k]]);
            r.under(qx, y + k as i32 * by, qz)
        })
    }

    /// Bounds of the relief that column `(x, z)` may be drawn from (voxels): matter under them, none over.
    pub fn bounds<R: ReliefSource + ?Sized>(&self, r: &R, [x, z]: [i32; 2], w: &Weights) -> [f64; 2] {
        let mut reach = [[i32::MAX, i32::MIN]; 2];
        for a in [-16 * self.sides[1], 16 * self.sides[0]] {
            for b in [-16 * self.sides[1], 16 * self.sides[0]] {
                for (r, v) in reach.iter_mut().zip(self.read_at(x, z, w, [a, b])) {
                    *r = [r[0].min(v), r[1].max(v)];
                }
            }
        }
        let [x, z] = reach.map(|[a, b]| [(a - 1) as i64 >> 4, ((b + 1) as i64 >> 4) + 1]);
        r.span(x, z)
    }

    /// How far over the displaced surface a point is, up (voxels).
    fn over<R: ReliefSource + ?Sized>(&self, r: &R, p: [i32; 3], s: i32) -> f64 {
        let [x, z] = match self.weights(p[0], p[2]) {
            None => [16 * p[0], 16 * p[2]],
            Some(w) => self.read_at(p[0], p[2], &w, self.depths(&w, p[1], s)),
        };
        p[1] as f64 - r.height(x, z)
    }

    /// The displaced surface's normal near point `p`, in cells of `s` voxels: the way out of the matter, read a cell or two around.
    pub fn normal<R: ReliefSource + ?Sized>(&self, r: &R, p: [i32; 3], s: i32) -> Option<[f64; 3]> {
        let e = s.max(2);
        let g = [0, 1, 2].map(|a| {
            let at = |v: i32| {
                let mut q = p;
                q[a] += v;
                self.over(r, q, s)
            };
            at(e) - at(-e)
        });
        let l = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        (l > 1e-9).then(|| g.map(|v| v / l))
    }

    /// The frame of the rules, then the rules, for the GPU.
    pub fn words(&self) -> Vec<[i32; DISPLACE_WORDS]> {
        let mut frame = [0; DISPLACE_WORDS];
        frame[..16].copy_from_slice(&[
            self.zone,
            self.outside,
            self.guides[0],
            self.guides[1],
            self.cos,
            self.sin,
            self.dip[0],
            self.dip[1],
            self.bend[0],
            self.bend[1],
            self.by[0],
            self.by[1],
            self.seed,
            self.reach,
            0,
            0,
        ]);
        std::iter::once(frame).chain(self.list.iter().map(Displacement::words)).collect()
    }
}

/// The displaced surface of a block of columns: for each one it moves, the heights (cells) where matter starts and ends.
#[derive(Debug, Clone, Default)]
pub struct DisplacedColumns {
    /// Where each column's edges begin in `edges` (one more than the columns); none: the column is the relief's.
    start: Vec<u32>,
    /// Matter under the first edge, none to the second, matter to the third...: an odd number of them.
    edges: Vec<i32>,
}

/// The block of columns to displace: `w` by `d` of them, cells of `s` voxels, the first at cell `(x0, z0)`.
pub struct DisplacedBlock<'a> {
    pub w: usize,
    pub d: usize,
    pub s: i32,
    pub x0: i32,
    pub z0: i32,
    /// Columns left to the relief (a pyramid's).
    pub kept: Option<&'a [u8]>,
}

/// Cells of a run looked at together, and of a lane's.
const RUN: i32 = 16;

/// What the rules make of a run of cells up one lane of a family's walls: its least, its most and each.
#[derive(Clone)]
struct LaneRun {
    least: i32,
    most: i32,
    at: [i16; RUN as usize],
}

/// Places told a run: every second voxel of it.
const TOLD: usize = RUN as usize / 2;
/// The runs told so far, by family, lane and run (both of every second voxel): a column's lanes go on into its neighbours'.
pub type LaneRuns = FxHashMap<(u8, i32, i32), Arc<Told>>;

/// A run of places told, their least and their most.
pub struct Told {
    least: i32,
    most: i32,
    at: [i16; TOLD],
}
/// How many of them are kept (12 MB).
const RUNS_KEPT: usize = 1 << 18;

/// The lanes a block of columns reads, by family: each the runs it goes through, told when asked.
struct Lanes<'a, 'k> {
    rules: &'a Displacements,
    s: i32,
    /// The first run of every lane, how many of them; the first lane of each family.
    first: i32,
    n: usize,
    from: [i32; 2],
    runs: [Vec<Option<Box<LaneRun>>>; 2],
    /// In cells of a voxel: the places told every second one, those of this block by the same numbers.
    told: [Vec<Option<Arc<Told>>>; 2],
    kept: &'k mut LaneRuns,
}

impl Lanes<'_, '_> {
    /// The places told of run `k` of every second lane `half`.
    fn told(&mut self, family: usize, half: i32, k: i32) -> &Told {
        let slot = (half - (self.from[family] >> 1)) as usize * (self.n + 1) + (k - self.first) as usize;
        let (rules, kept) = (self.rules, &mut *self.kept);
        self.told[family][slot].get_or_insert_with(|| {
            let make = || {
                let at: [i32; TOLD] = rules.run(family, 2 * half, k * RUN, 2, 1);
                let (least, most) = at.iter().fold((i32::MAX, i32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
                Arc::new(Told { least, most, at: at.map(|v| v as i16) })
            };
            Arc::clone(kept.entry((family as u8, half, k)).or_insert_with(make))
        })
    }

    /// Bounds of lanes `a` to `b` over runs `from` to `to`.
    fn bounds(&mut self, family: usize, [a, b]: [i32; 2], [from, to]: [i32; 2]) -> [i32; 2] {
        let mut out = [i32::MAX, i32::MIN];
        let lanes = if self.s == 1 { (a >> 1)..=((b + 1) >> 1) } else { a..=b };
        for lane in lanes {
            for k in from..=to {
                let (least, most) = if self.s == 1 {
                    let t = self.told(family, lane, k);
                    (t.least, t.most)
                } else {
                    let t = self.run(family, lane, k);
                    (t.least, t.most)
                };
                out = [out[0].min(least), out[1].max(most)];
            }
        }
        out
    }

    /// Run `k` of lane `lane`.
    fn run(&mut self, family: usize, lane: i32, k: i32) -> &LaneRun {
        let slot = (lane - self.from[family]) as usize * self.n + (k - self.first) as usize;
        if self.runs[family][slot].is_none() {
            let (rules, s) = (self.rules, self.s);
            let at: [i32; RUN as usize] = if s == 1 {
                // (the two lanes on either side, the row over the run's last with them)
                let mut sides = [[0i32; TOLD + 1]; 2];
                for (side, half) in sides.iter_mut().zip([lane >> 1, (lane + 1) >> 1]) {
                    side[..TOLD].iter_mut().zip(&self.told(family, half, k).at).for_each(|(a, &v)| *a = v as i32);
                    side[TOLD] = self.told(family, half, k + 1).at[0] as i32;
                }
                std::array::from_fn(|c| (sides[0][c >> 1] + sides[1][c >> 1] + sides[0][(c + 1) >> 1] + sides[1][(c + 1) >> 1] + 2) >> 2)
            } else {
                let half = (s - 1) >> 1;
                rules.run(family, lane * s + half, k * RUN * s + half, s, s)
            };
            let (least, most) = at.iter().fold((i32::MAX, i32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            self.runs[family][slot] = Some(Box::new(LaneRun { least, most, at: at.map(|v| v as i16) }));
        }
        self.runs[family][slot].as_deref().unwrap()
    }
}

impl Lanes<'_, '_> {
    /// Cells `from` to `to` of column `(x, z)` that are matter, set in its `bits` (the first of them cell `y0`).
    fn read<R: ReliefSource + ?Sized>(&mut self, r: &R, weight: &Weights, [x, z]: [i32; 2], [from, to]: [i32; 2], y0: i32, bits: &mut [u64]) {
        let (rules, s) = (self.rules, self.s);
        let up = weight.up.div_euclid(s);
        let mut y = from;
        while y < to {
            // (to the end of its lanes' run)
            let k = (y + up).div_euclid(RUN);
            let end = (k * RUN + RUN - up).min(to);
            let mut box_: [[i32; 2]; 2] = [[0; 2]; 2];
            let mut at = [[0i16; RUN as usize]; 2];
            for f in 0..2 {
                if weight.share[f] != 0 {
                    let run = self.run(f, weight.at[f].div_euclid(s), k);
                    box_[f] = [run.least, run.most];
                    at[f] = run.at;
                }
            }
            // (where it may read the relief: its corners)
            let mut reach = [[i32::MAX, i32::MIN]; 2];
            for a in box_[0] {
                for b in box_[1] {
                    let q = rules.read_at(x, z, weight, [a, b]);
                    for (r, v) in reach.iter_mut().zip(q) {
                        *r = [r[0].min(v), r[1].max(v)];
                    }
                }
            }
            let wide = reach.map(|[a, b]| [(a - 1) as i64 >> 4, ((b + 1) as i64 >> 4) + 1]);
            let [lo, hi] = r.span(wide[0], wide[1]);
            if (((end - 1) * s) as f64) < lo {
                fill_bits(bits, y - y0, end - y0);
            } else if ((y * s) as f64) < hi {
                for cy in y..end {
                    let n = (cy + up - k * RUN) as usize;
                    let [qx, qz] = rules.read_at(x, z, weight, [at[0][n] as i32, at[1][n] as i32]);
                    if r.under(qx, cy * s, qz) {
                        bits[((cy - y0) >> 6) as usize] |= 1 << ((cy - y0) & 63);
                    }
                }
            }
            y = end;
        }
    }
}

impl DisplacedColumns {
    /// The edges of column `i`, or none where it is the relief's own.
    #[inline]
    pub fn edges(&self, i: usize) -> Option<&[i32]> {
        let (a, b) = (self.start[i] as usize, self.start[i + 1] as usize);
        (b > a).then(|| &self.edges[a..b])
    }

    /// Whether the displacement reaches column `i`.
    #[inline]
    pub fn moved(&self, i: usize) -> bool {
        self.start[i + 1] > self.start[i]
    }

    /// The surface of a block of columns under the displacement, or none where no rule reaches any of them. `kept`: what the rules make of the
    /// walls, from a column to the next (in cells of a voxel).
    pub fn build<R: ReliefSource + ?Sized>(rules: &Displacements, r: &R, block: &DisplacedBlock<'_>, kept_runs: &mut LaneRuns) -> Option<Self> {
        let &DisplacedBlock { w, d, s, x0, z0, kept } = block;
        let half = (s - 1) >> 1;
        let vx = |i: usize| (x0 + i as i32) * s + half;
        let vz = |j: usize| (z0 + j as i32) * s + half;
        let ra = rules.reach_over(vx(0) as f64, vx(w - 1) as f64, vz(0) as f64, vz(d - 1) as f64)?;
        let weights: Vec<Option<Weights>> =
            (0..w * d).map(|c| if kept.is_some_and(|k| k[c] != 0) { None } else { rules.weights(vx(c % w), vz(c / w)) }).collect();
        if weights.iter().all(Option::is_none) {
            return None;
        }
        // (a column's cell `y` stands at cell `y + up` of its lanes)
        let up_of = |w: &Weights| w.up.div_euclid(s);
        let a = ra as i64;
        let [lo, hi] = r.span([vx(0) as i64 - a, vx(w - 1) as i64 + a], [vz(0) as i64 - a, vz(d - 1) as i64 + a]);
        let y0 = ((lo / s as f64).floor() as i32 - 1).div_euclid(RUN) * RUN;
        let y1 = (hi / s as f64).ceil() as i32 + 1;
        let words = ((y1 - y0).max(1) + RUN + 1).div_euclid(64) as usize + 1;
        let spread = |of: &dyn Fn(&Weights) -> i32| weights.iter().flatten().fold((i32::MAX, i32::MIN), |(a, b), w| (a.min(of(w)), b.max(of(w))));
        let (least, most) = spread(&up_of);
        let first = (y0 + least).div_euclid(RUN);
        let n = ((y1 + 2 * RUN + most).div_euclid(RUN) - first + 2) as usize;
        let span = [0, 1].map(|f| spread(&|w: &Weights| w.at[f].div_euclid(s)));
        if kept_runs.len() > RUNS_KEPT {
            kept_runs.clear();
        }
        let runs = span.map(|(a, b)| vec![None; (b - a + 1) as usize * n]);
        let told = span.map(|(a, b)| if s == 1 { vec![None; (((b + 1) >> 1) - (a >> 1) + 1) as usize * (n + 1)] } else { Vec::new() });
        let mut lanes = Lanes { rules, s, first, n, from: span.map(|s| s.0), runs, told, kept: kept_runs };
        let mut bits = vec![0u64; words * w * d];
        let groups = Groups::of(&weights, w, d, s);
        let tile = RUN as usize;
        let mut stack: Vec<(usize, usize, usize)> = Vec::new();
        for tj in (0..d).step_by(tile) {
            for ti in (0..w).step_by(tile) {
                if groups.at(tile, ti, tj).is_none() {
                    continue;
                }
                // (the runs its columns may have matter and air in: bounds of the relief around it)
                let [lo, hi] = r.span([vx(ti) as i64 - a, vx((ti + tile).min(w) - 1) as i64 + a], [vz(tj) as i64 - a, vz((tj + tile).min(d) - 1) as i64 + a]);
                let from = ((lo / s as f64).floor() as i32 - 1).max(y0).div_euclid(RUN) * RUN;
                let to = ((hi / s as f64).ceil() as i32 + 1).min(y1);
                for j in tj..(tj + tile).min(d) {
                    for i in ti..(ti + tile).min(w) {
                        if weights[i + w * j].is_some() {
                            fill_bits(&mut bits[words * (i + w * j)..][..words], 0, from - y0);
                        }
                    }
                }
                for y in (from..to).step_by(RUN as usize) {
                    let end = y + RUN;
                    // (the tile's columns together, then its quarters, down to 4 by 4; then each)
                    stack.push((ti, tj, tile));
                    while let Some((i0, j0, n)) = stack.pop() {
                        let Some(g) = groups.at(n, i0, j0) else { continue };
                        let (i1, j1) = ((i0 + n).min(w), (j0 + n).min(d));
                        let k = [(y + g.up[0]).div_euclid(RUN), (end + g.up[1]).div_euclid(RUN)];
                        let moved = [0, 1].map(|f| if g.share[f] == [0, 0] { [0, 0] } else { product(lanes.bounds(f, g.lanes[f], k), g.share[f]) });
                        let [u, v] = moved;
                        let (c, t) = (rules.cos, rules.sin);
                        let (x, z) = (sum(scaled(u, c), scaled(v, -t)), sum(scaled(u, t), scaled(v, c)));
                        let wide = |[a, b]: [i32; 2], p0: i32, p1: i32| [(p0 + ((a - 16) >> 13)) as i64 - 1, (p1 + ((b + 16) >> 13)) as i64 + 1];
                        let [lo, hi] = r.span(wide(x, vx(i0), vx(i1 - 1)), wide(z, vz(j0), vz(j1 - 1)));
                        let on = (((end - 1) * s) as f64) < lo;
                        if !on && ((y * s) as f64) >= hi {
                            continue;
                        }
                        if !on && n > 4 {
                            let h = n / 2;
                            stack.extend([(i0, j0, h), (i0 + h, j0, h), (i0, j0 + h, h), (i0 + h, j0 + h, h)]);
                            continue;
                        }
                        for j in j0..j1 {
                            for i in i0..i1 {
                                let Some(weight) = &weights[i + w * j] else { continue };
                                let column = &mut bits[words * (i + w * j)..][..words];
                                if on {
                                    fill_bits(column, y - y0, end - y0);
                                } else {
                                    lanes.read(r, weight, [vx(i), vz(j)], [y, end], y0, column);
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut out = DisplacedColumns { start: Vec::with_capacity(w * d + 1), edges: Vec::new() };
        out.start.push(0);
        for (c, weight) in weights.iter().enumerate() {
            if weight.is_some() {
                edges_of(&bits[words * c..][..words], y0, &mut out.edges);
            }
            out.start.push(out.edges.len() as u32);
        }
        Some(out)
    }
}

/// An interval times another, over 1 024; an interval times a number; two added.
#[inline]
fn product(a: [i32; 2], b: [i32; 2]) -> [i32; 2] {
    let all = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]];
    [all.iter().copied().min().unwrap_or(0) >> 10, (all.iter().copied().max().unwrap_or(0) >> 10) + 1]
}
#[inline]
fn scaled(a: [i32; 2], k: i32) -> [i32; 2] {
    if k < 0 { [a[1] * k, a[0] * k] } else { [a[0] * k, a[1] * k] }
}
#[inline]
fn sum(a: [i32; 2], b: [i32; 2]) -> [i32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

/// What the columns of a square of a block share: the lanes they read of each family, how far up, how much each family moves them.
#[derive(Clone, Copy)]
struct Group {
    lanes: [[i32; 2]; 2],
    up: [i32; 2],
    share: [[i32; 2]; 2],
}

/// The squares of 16, 8 and 4 columns of a block; none where no column of one is displaced.
struct Groups {
    w: [usize; 3],
    all: [Vec<Option<Group>>; 3],
}

impl Groups {
    fn of(weights: &[Option<Weights>], w: usize, d: usize, s: i32) -> Self {
        let widths = [16, 8, 4].map(|n| w.div_ceil(n));
        let mut all: [Vec<Option<Group>>; 3] = [16, 8, 4].map(|n| vec![None; w.div_ceil(n) * d.div_ceil(n)]);
        let join = |a: [i32; 2], b: [i32; 2]| [a[0].min(b[0]), a[1].max(b[1])];
        for (c, weight) in weights.iter().enumerate() {
            let Some(q) = weight else { continue };
            let one = |v: i32| [v, v];
            let own = Group { lanes: q.at.map(|v| one(v.div_euclid(s))), up: one(q.up.div_euclid(s)), share: q.share.map(one) };
            for (k, n) in [16, 8, 4].into_iter().enumerate() {
                let to = &mut all[k][(c % w) / n + widths[k] * ((c / w) / n)];
                *to = Some(match *to {
                    None => own,
                    Some(g) => Group { lanes: [0, 1].map(|f| join(g.lanes[f], own.lanes[f])), up: join(g.up, own.up), share: [0, 1].map(|f| join(g.share[f], own.share[f])) },
                });
            }
        }
        Self { w: widths, all }
    }

    #[inline]
    fn at(&self, n: usize, i: usize, j: usize) -> Option<&Group> {
        let k = match n {
            16 => 0,
            8 => 1,
            _ => 2,
        };
        self.all[k].get(i / n + self.w[k] * (j / n)).filter(|_| i / n < self.w[k])?.as_ref()
    }
}

/// A square of the relief read every few voxels: its heights, and bounds of it within each of its cells.
pub struct HeightTile {
    nodes: Vec<f32>,
    /// Per cell: how far the relief may be from its corners' plane, the lowest and highest it may be.
    off: Vec<f32>,
    low: Vec<f32>,
    high: Vec<f32>,
    /// The same by squares of 8 cells, then over the whole of it.
    wide: [[f32; 2]; 16],
    whole: [f32; 2],
}

/// Cells of a tile on each side.
pub const TILE: i32 = 32;

impl HeightTile {
    /// Tile `(tx, tz)` of cells of `g` voxels. `fine`: how far the relief's finest waves may take it from its corners' plane; `sure`:
    /// bounds of it over a cell from its first corner, where its corners tell too little.
    pub fn read(tx: i32, tz: i32, g: i32, fine: f64, height: impl Fn(f64, f64) -> f64, sure: impl Fn(f64, f64) -> Option<[f64; 2]>) -> Self {
        let n = TILE as usize;
        let m = n + 3;
        let (x0, z0) = (tx * TILE * g, tz * TILE * g);
        let mut h = vec![0.0f64; m * m];
        for j in 0..m {
            for i in 0..m {
                h[i + m * j] = height((x0 + (i as i32 - 1) * g) as f64, (z0 + (j as i32 - 1) * g) as f64);
            }
        }
        let at = |i: usize, j: usize| h[i + m * j];
        let bend = |i: usize, j: usize| ((at(i - 1, j) - 2.0 * at(i, j) + at(i + 1, j)).abs(), (at(i, j - 1) - 2.0 * at(i, j) + at(i, j + 1)).abs());
        let nodes = (0..(n + 1) * (n + 1)).map(|k| at(k % (n + 1) + 1, k / (n + 1) + 1) as f32).collect();
        let (mut off, mut low, mut high) = (vec![0.0f32; n * n], vec![0.0f32; n * n], vec![0.0f32; n * n]);
        for j in 0..n {
            for i in 0..n {
                let (mut lo, mut hi, mut bx, mut bz) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64, 0.0f64);
                for (a, b) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
                    let v = at(i + a, j + b);
                    (lo, hi) = (lo.min(v), hi.max(v));
                    let (x, z) = bend(i + a, j + b);
                    (bx, bz) = (bx.max(x), bz.max(z));
                }
                // (a fold between two nodes: a quarter of what the line turns there)
                let e = 0.25 * (bx + bz) + fine + 0.05;
                let [lo, hi, e] = match sure((x0 + i as i32 * g) as f64, (z0 + j as i32 * g) as f64) {
                    Some([a, b]) => [a.min(lo), b.max(hi), b.max(hi) - a.min(lo)],
                    None => [lo - e, hi + e, e],
                };
                off[i + n * j] = e as f32;
                low[i + n * j] = lo as f32;
                high[i + n * j] = hi as f32;
            }
        }
        let mut wide = [[f32::INFINITY, f32::NEG_INFINITY]; 16];
        let mut whole = [f32::INFINITY, f32::NEG_INFINITY];
        for k in 0..n * n {
            for to in [&mut wide[(k % n) / 8 + 4 * ((k / n) / 8)], &mut whole] {
                *to = [to[0].min(low[k]), to[1].max(high[k])];
            }
        }
        Self { nodes, off, low, high, wide, whole }
    }
}

/// The tiles of the relief around a block of columns, side by side.
pub struct HeightField {
    pub g: i32,
    /// The first tile, how many on each side.
    pub t0: [i32; 2],
    pub n: [i32; 2],
    pub tiles: Vec<Arc<HeightTile>>,
}

impl HeightField {
    #[inline]
    fn cell(&self, cx: i32, cz: i32) -> Option<(&HeightTile, usize)> {
        let (tx, tz) = (cx.div_euclid(TILE) - self.t0[0], cz.div_euclid(TILE) - self.t0[1]);
        if tx < 0 || tz < 0 || tx >= self.n[0] || tz >= self.n[1] {
            return None;
        }
        Some((&self.tiles[(tx + self.n[0] * tz) as usize], (cx.rem_euclid(TILE) + TILE * cz.rem_euclid(TILE)) as usize))
    }

    /// The relief's height at a place (1/16 of a voxel) by its cell's corners, and how far from it it may be.
    #[inline]
    pub fn near(&self, x: i32, z: i32) -> Option<(f64, f64)> {
        let side = 16 * self.g;
        let (cx, cz) = (x.div_euclid(side), z.div_euclid(side));
        let (t, k) = self.cell(cx, cz)?;
        let g = side as f32;
        let (fx, fz) = ((x - cx * side) as f32 / g, (z - cz * side) as f32 / g);
        let row = TILE as usize + 1;
        let at = cx.rem_euclid(TILE) as usize + row * cz.rem_euclid(TILE) as usize;
        let h = &t.nodes;
        let a = h[at] + (h[at + 1] - h[at]) * fx;
        let b = h[at + row] + (h[at + row + 1] - h[at + row]) * fx;
        Some(((a + (b - a) * fz) as f64, t.off[k] as f64))
    }

    /// Bounds of the relief over a box of voxel columns.
    pub fn span(&self, x: [i64; 2], z: [i64; 2]) -> Option<[f64; 2]> {
        let g = self.g as i64;
        let c = |v: i64| v.div_euclid(g) as i32;
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        // (a wide box by larger squares: bounds all the same)
        let side = (c(z[1]) - c(z[0])).max(c(x[1]) - c(x[0]));
        if side > 12 {
            let by = if side > 80 { TILE } else { 8 };
            for bz in c(z[0]).div_euclid(by)..=c(z[1]).div_euclid(by) {
                for bx in c(x[0]).div_euclid(by)..=c(x[1]).div_euclid(by) {
                    let (t, k) = self.cell(bx * by, bz * by)?;
                    let [a, b] = if by == TILE { t.whole } else { t.wide[(k % TILE as usize) / 8 + 4 * ((k / TILE as usize) / 8)] };
                    (lo, hi) = (lo.min(a), hi.max(b));
                }
            }
            return Some([lo as f64, hi as f64]);
        }
        for cz in c(z[0])..=c(z[1]) {
            for cx in c(x[0])..=c(x[1]) {
                let (t, k) = self.cell(cx, cz)?;
                lo = lo.min(t.low[k]);
                hi = hi.max(t.high[k]);
            }
        }
        Some([lo as f64, hi as f64])
    }
}

/// Cells `from` to `to` of a column set, a word at a time.
fn fill_bits(words: &mut [u64], from: i32, to: i32) {
    let (from, to) = (from.max(0) as usize, (to.max(0) as usize).min(words.len() * 64));
    if from >= to {
        return;
    }
    let (a, b) = (from >> 6, (to - 1) >> 6);
    let (first, last) = (u64::MAX << (from & 63), u64::MAX >> (63 - ((to - 1) & 63)));
    if a == b {
        words[a] |= first & last;
        return;
    }
    words[a] |= first;
    words[a + 1..b].fill(u64::MAX);
    words[b] |= last;
}

/// The heights where a column's matter starts and ends, matter under its first cell and none in its last: where a cell differs from the one
/// under it.
fn edges_of(words: &[u64], y0: i32, out: &mut Vec<i32>) {
    let mut under = 1u64;
    for (k, &word) in words.iter().enumerate() {
        let mut turns = word ^ ((word << 1) | under);
        under = word >> 63;
        while turns != 0 {
            out.push(y0 + (k * 64) as i32 + turns.trailing_zeros() as i32);
            turns &= turns - 1;
        }
    }
    debug_assert!(under == 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Heights read together are those read one by one, whatever the rules.
    #[test]
    fn a_run_is_its_places() {
        let spec: DisplacementSpec = serde_json::from_str(
            r#"{"zone": "z", "bend": {"size": [70, 90], "by": [17, 20]}, "rules": [
            {"shape": "ridged", "size": [300, 500], "depth": 90, "octaves": 4},
            {"shape": "columns", "size": [60, 90], "depth": 40, "tilt": 0.3, "lean": 0.3, "crack": [9, 60], "wear": 12, "irregular": 1, "seed": 2},
            {"shape": "strata", "size": [90, 40], "depth": 30, "crack": [4, 20], "wear": 6, "lean": -0.2, "seed": 3},
            {"shape": "blocks", "size": [26, 40], "depth": 20, "tilt": 0.2, "crack": [3, 20], "wear": 5, "irregular": 1, "lean": 0.4, "seed": 4},
            {"shape": "fractal", "size": [30, 24], "depth": 9, "lean": 0.1, "seed": 5}]}"#,
        )
        .unwrap();
        let zone: Vec<crate::zones::ZoneSpec> = serde_json::from_str(r#"[{"id": "z", "box": [0, 0, 1000, 1000]}]"#).unwrap();
        let zones = Arc::new(crate::zones::build_zone_maps(Some(&zone)).unwrap());
        let rules = build_displacements(Some(&spec), &zones).unwrap().unwrap();
        for p in (-700..900).step_by(37) {
            for family in 0..2 {
                for (by, s) in [(2, 1), (4, 4), (8, 8)] {
                    let y = 13 * p - 400;
                    let run: [i32; 16] = rules.run(family, p, y, by, s);
                    assert_eq!(run, std::array::from_fn(|k| rules.depth(family, p, y + k as i32 * by, s)), "family {family}, place {p}, by {by}");
                }
            }
        }
        // (and those of a column told together, one by one)
        struct Slope;
        impl ReliefSource for Slope {
            fn height(&self, x: i32, z: i32) -> f64 {
                (3 * x + z) as f64 / 16.0
            }
            fn under(&self, x: i32, y: i32, z: i32) -> bool {
                (y as f64) < self.height(x, z)
            }
            fn span(&self, x: [i64; 2], z: [i64; 2]) -> [f64; 2] {
                [(3 * x[0] + z[0]) as f64, (3 * x[1] + z[1]) as f64]
            }
        }
        for k in 0..60 {
            let at = [301 + 7 * k, 420 + 3 * k];
            let w = Weights { at: [at[1], at[0]], up: k - 30, share: [900, -300], most: 256 };
            let y = 3 * at[0] + at[1] - 32 + k;
            let all: [bool; 16] = rules.solids(&Slope, at, &w, y, 4);
            assert_eq!(all, std::array::from_fn(|n| rules.solid(&Slope, [at[0], y + 4 * n as i32, at[1]], &w)));
            let [lo, hi] = rules.bounds(&Slope, at, &w);
            assert!(rules.solid(&Slope, [at[0], lo as i32 - 1, at[1]], &w) && !rules.solid(&Slope, [at[0], hi as i32 + 1, at[1]], &w));
        }
    }

    #[test]
    fn a_columns_cells_are_filled_and_read_by_words() {
        let mut rng = tp_math::Mulberry32::new(11);
        let mut n = |m: usize| (rng.next_f64() * m as f64) as usize;
        for _ in 0..400 {
            let rows = 1 + n(300);
            let mut words = vec![0u64; (rows + 1).div_ceil(64)];
            let mut cells = vec![false; rows + 1];
            for _ in 0..n(6) {
                let (a, b) = (n(rows + 1) as i32 - 3, n(rows + 1) as i32);
                fill_bits(&mut words, a, b);
                (a.max(0)..b).for_each(|k| cells[k as usize] = true);
            }
            let mut want = Vec::new();
            let mut solid = true;
            for (k, &on) in cells.iter().enumerate() {
                if on != solid {
                    want.push(k as i32 - 7);
                    solid = on;
                }
            }
            let mut got = Vec::new();
            edges_of(&words, -7, &mut got);
            assert_eq!(got, want);
        }
    }
}
