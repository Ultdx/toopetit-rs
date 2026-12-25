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
//! **Level ground** reads the same height wherever the map is read beside a point: nothing there moves. A rule of `slabs` cuts it from above
//! instead: cells seen from over them, each at its own height and its own tilt, gaps between them. How far a column is cut does not depend
//! on the height, so nothing hangs there either. It fades out where the ground steepens, the walls' rules taking over.
//!
//! **Several recipes** may share a terrain, each with its zone, its frame and its rules. The first of the list whose zone holds a place has
//! it, the next ones what it leaves, as the surface's rules. Where two meet, one rock turns into the other over as far as they are deep
//! (`territories`): cut off at the border of their zones, a wall would end in the air there, and left to the map it would show a smooth seam.
//!
//! All of it is in integers (1/16 of a voxel), the same on the CPU and in `terrain_gen.wgsl`; only the relief itself is read in floats.

use std::sync::Arc;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use tp_math::{js_cos, js_sin, rule_hash};

use crate::error::SceneError;
use crate::heightmap::HeightGrid;
use crate::zones::{ZONE_NODES, ZoneMaps, add_zone, each_node, zone_raw, zone_span, zone_weight};

/// Recipes of a terrain at most, and the rules of them all together (the GPU's uniform holds as many).
pub const MAX_RECIPES: usize = 12;
pub const MAX_DISPLACEMENTS: usize = 64;
/// Rules of a recipe at most: those of its walls, those of its ground.
const WALL_RULES: usize = 7;
const GROUND_RULES: usize = 3;
/// Words of a rule for the GPU (four `vec4<i32>`), and of a recipe's frame (five).
pub const DISPLACE_WORDS: usize = 16;
pub const RECIPE_WORDS: usize = 20;
/// Recipes that may move a column across: where three meet, the third is left out (`Displacements::sides_at`).
const SIDES: usize = 2;
/// The largest block, and how far it may stand out or go back (voxels).
const SIZE_MOST: i32 = 2048;
const DEPTH_MOST: i32 = 512;
/// How far a slab may stand over or under the ground.
const STEP_MOST: i32 = 256;
/// The longest wave of a noise (voxels).
const WAVE_MOST: i32 = 65536;
/// The cosine between a wall's plane ([`Displacements::normal`]) and the way out of the cells about it under which the cells are believed: where the rules
/// move the wall by several voxels from one bed or block to the next, the plane is read across the step, and told neither side of it.
pub(crate) const PLANE_TRUE: f64 = 0.9;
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
    /// Level ground cut from above.
    Slabs,
}

/// One rule (lengths in voxels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct DisplacementRule {
    pub shape: DisplacementShape,
    /// Size of its blocks or waves, along the wall and up it; of its slabs, along the recipe's two directions.
    pub size: [i32; 2],
    /// How far a block stands out or goes back at most, a slab stands over the ground or under it; a noise's amplitude.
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

/// What a terrain asks for: one recipe (an object), or a list of them, the first whose zone holds a place having it.
#[derive(Debug, Clone, PartialEq)]
pub struct DisplacementSpecs(pub Vec<DisplacementSpec>);

impl Serialize for DisplacementSpecs {
    fn serialize<S: Serializer>(&self, to: S) -> Result<S::Ok, S::Error> {
        match &self.0[..] {
            [one] => one.serialize(to),
            list => list.serialize(to),
        }
    }
}

impl<'de> Deserialize<'de> for DisplacementSpecs {
    /// (by hand: told apart by trying one then the other, a wrong field was answered by "no variant matched")
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        struct Either;
        impl<'de> de::Visitor<'de> for Either {
            type Value = DisplacementSpecs;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a recipe of displacement, or a list of them")
            }
            fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                Ok(DisplacementSpecs(vec![DisplacementSpec::deserialize(de::value::MapAccessDeserializer::new(map))?]))
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut list = Vec::new();
                while let Some(one) = seq.next_element()? {
                    list.push(one);
                }
                Ok(DisplacementSpecs(list))
            }
        }
        from.deserialize_any(Either)
    }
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

/// One recipe: a frame and its rules.
#[derive(Debug, Clone)]
pub struct Recipe {
    /// The rules of its walls, then those of its ground.
    walls: Vec<Displacement>,
    ground: Vec<Displacement>,
    /// Where it acts: its zone, or beside another's rock the one that holds its part of it.
    zone: i32,
    /// -1: none.
    outside: i32,
    /// The zones that hold which way the walls face, a family each (-1: no rule of its walls).
    guides: [i32; 2],
    /// The zone that holds how much of its slabs a place has (-1: none).
    floor: i32,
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
    /// How far down its slabs cut the ground at most, and how far over it they stand.
    cuts: [i32; 2],
    /// The smallest size of the largest of its walls' rules: none of them is told in cells over a quarter of it.
    most: i32,
}

/// The recipes of a terrain.
#[derive(Debug, Clone)]
pub struct Displacements {
    pub recipes: Vec<Recipe>,
    /// How far they move the surface at most, across.
    reach: i32,
    zones: Arc<ZoneMaps>,
}

/// What one recipe makes of a column: its place along each family's walls and its beds' height, how much each family moves it (1/1024).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Side {
    recipe: u8,
    at: [i32; 2],
    up: i32,
    share: [i32; 2],
}

/// A column where the rules act: the recipes that move it across, how far down its ground is cut (1/16 of a voxel; over it: negative).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Weights {
    sides: [Side; SIDES],
    n: u8,
    cut: i32,
}

impl Weights {
    #[inline]
    fn sides(&self) -> &[Side] {
        &self.sides[..self.n as usize]
    }

    /// How far down its ground is cut, in voxels.
    #[inline]
    fn down(&self) -> f64 {
        self.cut as f64 * 0.0625
    }
}

/// How far a column's two recipes move it, by family.
type Moves = [[i32; 2]; SIDES];

/// What the displacement reads of the relief, its places in 1/16 of a voxel.
pub trait ReliefSource {
    /// Its height.
    fn height(&self, x: i32, z: i32) -> f64;
    /// Whether a point at height `y` (voxels) is under it.
    fn under(&self, x: i32, y: f64, z: i32) -> bool;
    /// Sure bounds of it over a box of voxel columns.
    fn span(&self, x: [i64; 2], z: [i64; 2]) -> [f64; 2];
}

/// The part of the rules' depths the rock bears, every few voxels (`step`) over a zone: a needle moved as far as it is thick, from all
/// its sides, would be cut from its foot, its top left in the air. Only what stands alone: judged by how thin the rock is one way, the
/// steps and spurs of a cliff were as thin, and lost their fissures.
pub(crate) struct Thickness {
    at: [i32; 2],
    n: [usize; 2],
    step: i32,
    pub(crate) bears: Vec<f32>,
}

impl Thickness {
    /// Over a scene's own zone.
    const STEP: i32 = 32;
    /// How many times the rules' depths together the rock is wide to move as they say, and how many times them under a place it is measured.
    const WHOLE: f32 = 6.0;
    const UNDER: f32 = 2.0;

    /// Over a box of voxel columns, every [`Self::STEP`].
    fn over(at: [i32; 2], size: [i32; 2], depths: f64, height: &(impl Fn(f64, f64) -> f64 + Sync)) -> Self {
        let n = size.map(|v| (v / Self::STEP + 1) as usize);
        let place = |k: usize, a: usize| (at[a] + [k % n[0], k / n[0]][a] as i32 * Self::STEP) as f64;
        Self::new(at, n, Self::STEP, depths, each_node(n[0] * n[1], |k| height(place(k, 0), place(k, 1)) as f32))
    }

    /// As much of the rock about a place as tells a cliff from a needle, in steps.
    pub(crate) fn margin(depths: f64, step: i32) -> i32 {
        (0.5 * Self::WHOLE as f64 * depths / step as f64).ceil() as i32
    }

    /// `n` places a side `step` voxels apart, their heights; `depths`: the rules' together.
    pub(crate) fn new(at: [i32; 2], n: [usize; 2], step: i32, depths: f64, heights: Vec<f32>) -> Self {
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
            bears[q as usize] = (wide * step as f32 / (Self::WHOLE * depths)).min(1.0);
        }
        // (growing again away from it little by little: the ground beside a needle, moved more than the needle, showed a part of it there
        // too, apart from it)
        let grow = step as f32 / depths;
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
        Self { at, n, step, bears }
    }

    /// The least of it within `r` voxels of a place on both axes.
    fn about(&self, x: i32, z: i32, r: i32) -> f64 {
        let span = |v: i32, a: usize| {
            let end = |v: i32| v.div_euclid(self.step).clamp(0, self.n[a] as i32 - 1) as usize;
            end(v - r - self.at[a] + self.step - 1)..=end(v + r - self.at[a])
        };
        span(z, 1).flat_map(|j| span(x, 0).map(move |i| (i, j))).map(|(i, j)| self.bears[i + self.n[0] * j]).fold(1.0f32, f32::min) as f64
    }
}

/// What tells which way the walls of a recipe face.
pub(crate) struct Facing {
    cos: f64,
    sin: f64,
    /// How far around it is read.
    span: f64,
}

impl Facing {
    /// Which way they face at a place: per family, how much the ground rises that way about it, 128 none; less where the rock `bears` less.
    pub(crate) fn at(&self, height: &impl Fn(f64, f64) -> f64, [x, z]: [f64; 2], bears: f64) -> [u8; 2] {
        let &Self { cos, sin, span } = self;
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
        way.map(|w| (128.0 + 127.0 * (bears * (1.5 * w / (l + 0.15)).clamp(-1.0, 1.0))).round() as u8)
    }
}

impl DisplacementSpec {
    /// (the same on every machine: its zones are made by a server and by each of its clients)
    pub(crate) fn facing(&self) -> Facing {
        let a = self.turn.unwrap_or(0.0).to_radians();
        Facing { cos: js_cos(a), sin: js_sin(a), span: self.span.unwrap_or(250) as f64 }
    }

    pub(crate) fn slabs(&self) -> impl Iterator<Item = &DisplacementRule> {
        self.rules.iter().filter(|r| r.shape == DisplacementShape::Slabs)
    }

    pub(crate) fn walls(&self) -> impl Iterator<Item = &DisplacementRule> {
        self.rules.iter().filter(|r| r.shape != DisplacementShape::Slabs)
    }

    fn cracks(&self) -> bool {
        self.slabs().next().is_some()
    }

    /// The depths of its walls' rules together (voxels).
    pub(crate) fn depths(&self) -> f64 {
        self.walls().map(|r| r.depth as f64).sum()
    }
}

/// The ids of the zones made for a recipe, which no scene's zone may have: which way its walls face, by family; its part of the rock, where
/// that meets another's; how much of its slabs a place has.
pub(crate) fn guide_id(recipe: usize, family: usize) -> String {
    format!("\u{1}displacement-{family}{}", if recipe == 0 { String::new() } else { format!("-{recipe}") })
}
fn part_id(recipe: usize) -> String {
    format!("\u{1}displacement-part-{recipe}")
}
pub(crate) fn floor_id(recipe: usize) -> String {
    format!("\u{1}displacement-floor-{recipe}")
}

/// The finest cells of the guides (voxels).
pub(crate) const GUIDE_CELL: i32 = 64;

/// How much of the rock is one recipe's, every `cell` voxels over a box, 0 to 1.
struct Territory {
    at: [i32; 2],
    n: [usize; 2],
    cell: i32,
    part: Vec<f32>,
}

/// A grid averaged over `r` nodes on each side of each, twice, one way then the other.
fn averaged(mut g: Vec<f32>, n: [usize; 2], r: usize) -> Vec<f32> {
    let mut sums = Vec::new();
    for (lines, len, next, step) in [(n[1], n[0], n[0], 1), (n[0], n[1], 1, n[0])] {
        for line in 0..lines {
            for _ in 0..2 {
                sums.clear();
                sums.push(0.0f64);
                for k in 0..len {
                    sums.push(sums[k] + g[line * next + k * step] as f64);
                }
                for k in 0..len {
                    g[line * next + k * step] = ((sums[(k + r + 1).min(len)] - sums[k.saturating_sub(r)]) / (2 * r + 1) as f64) as f32;
                }
            }
        }
    }
    g
}

/// The part of the rock of each recipe that moves walls, where it stands by another's; none for one that stands alone, whose zone says it.
///
/// A place is the first recipe's whose zone holds it, the next ones have what it leaves. Then each border is made as wide as the rocks are
/// deep on either side, whatever the zones' own: two boxes that touch change from one rock to the other within a cell, and a wall cut that
/// short ends in the air. What they hold together stays what their zones do: nothing is moved beyond them.
fn territories(specs: &[DisplacementSpec], zones: &ZoneMaps) -> Result<Vec<Option<Territory>>, SceneError> {
    let mut out: Vec<Option<Territory>> = specs.iter().map(|_| None).collect();
    let list: Vec<(usize, usize)> = specs.iter().enumerate().filter(|(_, s)| s.walls().next().is_some()).filter_map(|(r, s)| Some((r, zones.index_of(&s.zone)?))).collect();
    if list.len() < 2 {
        return Ok(out);
    }
    // (one lattice for all of them: their parts then add up to the whole between its nodes too)
    let cell = list.iter().map(|&(_, z)| zones.heads[z].cell).fold(GUIDE_CELL, i32::max);
    let deepest = list.iter().map(|&(r, _)| specs[r].depths()).fold(0.0, f64::max);
    let wide = ((0.5 * deepest / cell as f64).ceil() as i32).max(1);
    // (the nodes of each, as far out as another's border may change them)
    let boxes: Vec<[i32; 4]> = list
        .iter()
        .map(|&(_, z)| {
            let h = &zones.heads[z];
            let (a, m) = ([h.x0, h.z0], 2 * wide + 1);
            let b = [h.x0 + h.nx * h.cell, h.z0 + h.nz * h.cell];
            [a[0].div_euclid(cell) - m, a[1].div_euclid(cell) - m, b[0].div_euclid(cell) + 1 + m, b[1].div_euclid(cell) + 1 + m]
        })
        .collect();
    let meet = |a: &[i32; 4], b: &[i32; 4]| a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
    let mut of: Vec<usize> = (0..list.len()).collect();
    for a in 0..list.len() {
        for b in a + 1..list.len() {
            if meet(&boxes[a], &boxes[b]) && of[a] != of[b] {
                let (to, from) = (of[a].min(of[b]), of[a].max(of[b]));
                of.iter_mut().filter(|v| **v == from).for_each(|v| *v = to);
            }
        }
    }
    for first in 0..list.len() {
        let group: Vec<usize> = (0..list.len()).filter(|&k| of[k] == first).collect();
        if group.len() < 2 {
            continue;
        }
        let all = group.iter().map(|&k| boxes[k]).reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]).unwrap();
        let n = [(all[2] - all[0] + 1) as usize, (all[3] - all[1] + 1) as usize];
        if n[0] * n[1] > ZONE_NODES {
            return Err(SceneError::validation(format!("terrain.displacement: {} x {} nodes for the recipes side by side, {ZONE_NODES} at most: give their zones larger cells", n[0], n[1])));
        }
        let mut left = vec![255i32; n[0] * n[1]];
        let mut held = vec![0.0f32; left.len()];
        let mut near = Vec::new();
        for &k in &group {
            let zone = list[k].1;
            let own = each_node(left.len(), |k| {
                let (i, j) = ((k % n[0]) as i32, (k / n[0]) as i32);
                (zone_weight(zones, zone, ((all[0] + i) * cell) as f64, ((all[1] + j) * cell) as f64) as i32).min(left[k])
            });
            left.iter_mut().zip(&own).for_each(|(l, v)| *l -= v);
            let own: Vec<f32> = own.into_iter().map(|v| v as f32 / 255.0).collect();
            held.iter_mut().zip(&own).for_each(|(h, v)| *h += v);
            near.push(averaged(own, n, wide as usize));
        }
        let mut parts = vec![vec![0.0f32; left.len()]; group.len()];
        for k in 0..left.len() {
            let sum: f32 = near.iter().map(|g| g[k]).sum();
            if held[k] <= 0.0 || sum <= 0.0 {
                continue;
            }
            // (two of them at a place: where three meet, each less the third's, which goes out without a step)
            let mut top = [0.0f32; 3];
            for g in &near {
                let v = g[k] / sum;
                if v > top[0] {
                    top = [v, top[0], top[1]];
                } else if v > top[1] {
                    top = [top[0], v, top[1]];
                } else if v > top[2] {
                    top[2] = v;
                }
            }
            for (part, g) in parts.iter_mut().zip(&near) {
                part[k] = held[k] * (g[k] / sum - top[2]).max(0.0);
            }
        }
        for (&m, part) in group.iter().zip(parts) {
            // (the nodes it has something of, one more about them)
            let mut own = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
            for (k, _) in part.iter().enumerate().filter(|(_, v)| **v > 0.0) {
                let (i, j) = ((k % n[0]) as i32, (k / n[0]) as i32);
                own = [own[0].min(i - 1), own[1].min(j - 1), own[2].max(i + 1), own[3].max(j + 1)];
            }
            if own[0] > own[2] {
                own = [0, 0, 1, 1];
            }
            let size = [(own[2] - own[0] + 1) as usize, (own[3] - own[1] + 1) as usize];
            let at = |k: usize| {
                let (i, j) = (own[0] + (k % size[0]) as i32, own[1] + (k / size[0]) as i32);
                if i < 0 || j < 0 || i >= n[0] as i32 || j >= n[1] as i32 { 0.0 } else { part[i as usize + n[0] * j as usize] }
            };
            let part = (0..size[0] * size[1]).map(at).collect();
            out[list[m].0] = Some(Territory { at: [(all[0] + own[0]) * cell, (all[1] + own[1]) * cell], n: size, cell, part });
        }
    }
    Ok(out)
}

/// The zones the rules read, made once the relief is known (`height`, its curves and rivers counted). For each recipe that moves walls, which
/// way they face: per family, how much the ground rises that way within `span`, 0 (all of it down) to 255 (all of it up); less where the
/// rock is thin ([`Thickness`]); and where it stands by another, its part of the rock ([`territories`]). For each that cracks the ground,
/// how much of its slabs a place has.
///
/// Where its zone is the given relief's (`map`), they are made as they are asked instead ([`crate::guides`]).
pub fn make_guides(specs: &DisplacementSpecs, zones: &mut ZoneMaps, map: Option<&HeightGrid>, height: impl Fn(f64, f64) -> f64 + Sync) -> Result<(), SceneError> {
    let mut parts = territories(&specs.0, zones)?;
    let given = |zones: &ZoneMaps, z: usize| zones.heads[z].offset < 0;
    for (r, spec) in specs.0.iter().enumerate() {
        if let Some(zone) = zones.index_of(&spec.zone).filter(|&z| spec.walls().next().is_some() && !given(zones, z)) {
            walls_of(r, spec, zone, parts[r].take(), zones, &height)?;
        }
    }
    // (the ground of each, the first of the list before the others)
    let mut before: Vec<usize> = Vec::new();
    for (r, spec) in specs.0.iter().enumerate() {
        if let Some(zone) = zones.index_of(&spec.zone).filter(|_| spec.cracks()) {
            if !given(zones, zone) {
                floor_of(r, zone, &before, zones, &height)?;
            }
            before.push(zone);
        }
    }
    if let Some(map) = map {
        crate::guides::GuideTiles::add(specs, map, zones);
    }
    Ok(())
}

/// Recipe `r`'s two guides, and its part of the rock.
fn walls_of(r: usize, spec: &DisplacementSpec, zone: usize, part: Option<Territory>, zones: &mut ZoneMaps, height: &(impl Fn(f64, f64) -> f64 + Sync)) -> Result<(), SceneError> {
    let head = zones.heads[zone];
    let (at, n, cell) = match &part {
        Some(t) => (t.at, t.n.map(|v| v as i32), t.cell),
        None => {
            let cell = head.cell.max(GUIDE_CELL);
            ([head.x0, head.z0], [(head.nx * head.cell).div_euclid(cell) + 2, (head.nz * head.cell).div_euclid(cell) + 2], cell)
        }
    };
    if cell > 512 {
        return Err(SceneError::validation("terrain.displacement.zone: its cell is 512 voxels at most".to_string()));
    }
    let (nx, nz) = (n[0], n[1]);
    let (facing, depths) = (spec.facing(), spec.depths());
    // (beside another's, as much of the rock about it as tells a cliff from a needle)
    let more = if part.is_some() { Thickness::margin(depths, Thickness::STEP) * Thickness::STEP } else { 0 };
    let thick = Thickness::over(at.map(|v| v - more), [nx * cell + 2 * more, nz * cell + 2 * more], depths, height);
    // (only where it has a part of it, a node about it)
    let near = |t: &Territory, k: i32| (-1..=1).any(|j| (-1..=1).any(|i| (0..nx).contains(&(k % nx + i)) && (0..nz).contains(&(k / nx + j)) && t.part[(k + i + nx * j) as usize] > 0.0));
    let told = each_node((nx * nz) as usize, |k| {
        if part.as_ref().is_some_and(|t| !near(t, k as i32)) {
            return [128, 128];
        }
        let [x, z] = [at[0] + (k as i32 % nx) * cell, at[1] + (k as i32 / nx) * cell];
        // (as far as this cell counts between its neighbours)
        facing.at(height, [x as f64, z as f64], thick.about(x, z, cell))
    });
    for f in 0..2 {
        let g: Vec<u8> = told.iter().map(|v| v[f]).collect();
        add_zone(zones, &guide_id(r, f), at[0], at[1], nx, nz, cell, &g)?;
    }
    if let Some(t) = part {
        // (never over the whole between them)
        let g: Vec<u8> = t.part.iter().map(|v| (255.0 * v + 1e-3) as u8).collect();
        add_zone(zones, &part_id(r), at[0], at[1], nx, nz, cell, &g)?;
    }
    Ok(())
}

/// How steep the ground is where slabs begin to go, and where none is left (a rise per voxel).
const FLOOR_SLOPES: [f64; 2] = [0.4, 0.8];
/// How far on each side of a place that is read (voxels).
pub(crate) const SLOPE_REACH: f64 = 48.0;

/// What the slope of the ground leaves of `own`, the weight of a recipe's slabs at a place: read `far` on each side of it.
pub(crate) fn floor_left(height: &impl Fn(f64, f64) -> f64, [x, z]: [f64; 2], far: f64, own: i32) -> u8 {
    if own == 0 {
        return 0;
    }
    let rise = [height(x + far, z) - height(x - far, z), height(x, z + far) - height(x, z - far)].map(|v| v / (2.0 * far));
    let slope = (rise[0] * rise[0] + rise[1] * rise[1]).sqrt();
    (own as f64 * ((FLOOR_SLOPES[1] - slope) / (FLOOR_SLOPES[1] - FLOOR_SLOPES[0])).clamp(0.0, 1.0)).round() as u8
}

/// How much of recipe `r`'s slabs each place of its zone has: what the recipes `before` it leave of it, all of it on level ground, none on a
/// wall.
fn floor_of(r: usize, zone: usize, before: &[usize], zones: &mut ZoneMaps, height: &(impl Fn(f64, f64) -> f64 + Sync)) -> Result<(), SceneError> {
    let head = zones.heads[zone];
    let nodes = |cell: i32| [(head.nx * head.cell).div_euclid(cell) + 2, (head.nz * head.cell).div_euclid(cell) + 2];
    let mut cell = head.cell.max(32);
    while nodes(cell).iter().map(|&v| v as usize).product::<usize>() > ZONE_NODES {
        cell *= 2;
    }
    let [nx, nz] = nodes(cell);
    let maps = &*zones;
    let told = each_node((nx * nz) as usize, |k| {
        let (x, z) = ((head.x0 + (k as i32 % nx) * cell) as f64, (head.z0 + (k as i32 / nx) * cell) as f64);
        let left = before.iter().fold(255, |left, &q| left - (zone_weight(maps, q, x, z) as i32).min(left));
        floor_left(height, [x, z], SLOPE_REACH, (zone_weight(maps, zone, x, z) as i32).min(left))
    });
    add_zone(zones, &floor_id(r), head.x0, head.z0, nx, nz, cell, &told)
}

/// The recipes compiled, their zones found; none where no rule is asked for. (Before the guides are made too: what is wrong is told then.)
pub fn build_displacements(specs: Option<&DisplacementSpecs>, zones: &Arc<ZoneMaps>) -> Result<Option<Displacements>, SceneError> {
    let specs = match specs {
        Some(DisplacementSpecs(list)) if !list.is_empty() && !(list.len() == 1 && list[0].rules.is_empty()) => &list[..],
        _ => return Ok(None),
    };
    let w = "terrain.displacement";
    if specs.len() > MAX_RECIPES {
        return Err(SceneError::validation(format!("{w}: {MAX_RECIPES} recipes at most")));
    }
    if specs.iter().map(|s| s.rules.len()).sum::<usize>() > MAX_DISPLACEMENTS {
        return Err(SceneError::validation(format!("{w}: {MAX_DISPLACEMENTS} rules at most, the recipes together")));
    }
    let one = specs.len() == 1;
    let movers: Vec<_> = specs.iter().filter(|s| s.walls().next().is_some()).collect();
    if movers.len() > 1 && movers.iter().any(|s| zones.index_of(&s.zone).is_some_and(|z| zones.heads[z].offset < 0)) {
        // (where two rocks meet is worked out over the whole of their zones)
        return Err(SceneError::validation(format!("{w}: one recipe at most moves walls where a zone of theirs is the given relief's")));
    }
    let recipes: Vec<Recipe> =
        specs.iter().enumerate().map(|(r, s)| compile(r, s, zones, one, &if one { w.to_string() } else { format!("{w}[{r}]") })).collect::<Result<_, _>>()?;
    let reach = recipes.iter().map(|r| r.reach).max().unwrap_or(0);
    Ok(Some(Displacements { recipes, reach, zones: Arc::clone(zones) }))
}

/// Recipe `r` compiled (`one`: the terrain's only one); `w`: where it is written, for what is wrong.
fn compile(r: usize, spec: &DisplacementSpec, zones: &ZoneMaps, one: bool, w: &str) -> Result<Recipe, SceneError> {
    let bad = |what: String| SceneError::validation(format!("{w}.{what}"));
    if spec.rules.is_empty() {
        return Err(bad("rules: one at least (to keep the ground as the map has it, name its zone in 'outside')".into()));
    }
    let of_walls = spec.walls().count();
    if of_walls > WALL_RULES || spec.rules.len() - of_walls > GROUND_RULES {
        return Err(bad(format!("rules: {WALL_RULES} at most for the walls, {GROUND_RULES} of slabs")));
    }
    let zone_of = |id: &str, name: &str| zones.index_of(id).map(|z| z as i32).ok_or_else(|| bad(format!("{name}: unknown zone '{id}'")));
    let zone = zone_of(&spec.zone, "zone")?;
    let outside = spec.outside.as_deref().map_or(Ok(-1), |id| zone_of(id, "outside"))?;
    if of_walls > 0 && zones.heads[zone as usize].cell > 512 {
        return Err(bad("zone: its cell is 512 voxels at most".into()));
    }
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
    let (mut walls, mut ground) = (Vec::new(), Vec::new());
    let (mut out, mut back) = (0, 0);
    let mut cuts = [0; 2];
    for (k, s) in spec.rules.iter().enumerate() {
        let bad = |what: &str| bad(format!("rules[{k}].{what}"));
        let noise = matches!(s.shape, DisplacementShape::Fractal | DisplacementShape::Ridged);
        let slabs = s.shape == DisplacementShape::Slabs;
        let most = if noise { WAVE_MOST } else { SIZE_MOST };
        if s.size.iter().any(|v| !(8..=most).contains(v)) {
            return Err(bad(&format!("size: 8..={most} voxels along the wall and up it")));
        }
        let deepest = if slabs { STEP_MOST } else { DEPTH_MOST };
        if !(0..=deepest).contains(&s.depth) {
            return Err(bad(&format!("depth: 0..={deepest} voxels")));
        }
        let unit = |v: Option<f64>, def: f64, name: &str| {
            let v = v.unwrap_or(def);
            if v.is_finite() && (0.0..=1.0).contains(&v) { Ok(v) } else { Err(bad(&format!("{name}: 0..=1"))) }
        };
        let irregular = (unit(s.irregular, 0.8, "irregular")? * 215.0).round() as i32;
        let tilt = (unit(s.tilt, 0.0, "tilt")? * 256.0).round() as i32;
        let patchy = (unit(s.patchy, if noise || slabs { 0.0 } else { 0.5 }, "patchy")? * 256.0).round() as i32;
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
        if slabs && s.octaves.is_some() {
            return Err(bad("octaves: slabs have none"));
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
        if slabs {
            if slant > STEP_MOST {
                return Err(bad(&format!("tilt: the far side of a slab of that size is over {STEP_MOST} voxels up")));
            }
            cuts = [cuts[0] + crack[1].max(s.depth + slant + wear) + 1, cuts[1] + s.depth + slant + 1];
            ground.push(rule);
        } else {
            out += s.depth + slant;
            back += s.depth + slant + crack[1] * 3 / 2 + 2 * wear;
            walls.push(rule);
        }
    }
    // (the two families together, a voxel for the rounding)
    let reach = if walls.is_empty() { 0 } else { out.max(back) * 3 / 2 + 2 };
    if reach > 2000 {
        return Err(bad("rules: together they move the surface by 13 m at most".into()));
    }
    let found = |id: String| zones.index_of(&id).map_or(-1, |z| z as i32);
    let part = found(part_id(r));
    let a = turn.to_radians();
    Ok(Recipe {
        zone: if part >= 0 { part } else { zone },
        outside,
        guides: [0, 1].map(|f| found(guide_id(r, f))),
        floor: found(floor_id(r)),
        cos: (512.0 * js_cos(a)).round() as i32,
        sin: (512.0 * js_sin(a)).round() as i32,
        dip: dip.map(|v| (v * 256.0).round() as i32),
        bend,
        by,
        seed: spec.rules[0].seed.unwrap_or(0),
        reach,
        sides: [out, back],
        cuts,
        most: if one && zones.heads[zone as usize].offset >= 0 { i32::MAX } else { walls.iter().map(|r| r.least).max().unwrap_or(0) },
        walls,
        ground,
    })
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

/// The slabs about a place seen from above, kept from a column to the next: the sites of the 25 cells about its own.
///
/// A row of cells out of two is set half a cell aside: corners where four slabs meet, as a grid's, are rare then. And each site has its own
/// weight, so that some slabs are several times as large as others, which they leave hardly any room or none.
#[derive(Clone)]
struct Slabs {
    cell: [i32; 2],
    sites: [([i32; 2], u32); 25],
}

impl Slabs {
    const NONE: Self = Self { cell: [i32::MIN; 2], sites: [([0; 2], 0); 25] };

    /// Those about `p` (1/16 of a voxel): cells of `l`, each site drawn aside.
    #[inline]
    fn about(&mut self, p: [i32; 2], l: [i32; 2], irregular: i32, seed: i32) {
        let cell = [0, 1].map(|k| p[k].div_euclid(l[k]));
        if cell == self.cell {
            return;
        }
        self.cell = cell;
        for (n, site) in self.sites.iter_mut().enumerate() {
            let at = [cell[0] + n as i32 % 5 - 2, cell[1] + n as i32 / 5 - 2];
            let h = rule_hash(at[0], at[1], seed);
            let drawn = [h & 1023, (h >> 10) & 1023];
            let aside = [((at[1] & 1) * 2 - 1) * (l[0] / 4), 0];
            *site = ([0, 1].map(|k| at[k] * l[k] + l[k] / 2 + aside[k] + (((drawn[k] as i32 - 512) * irregular * (l[k] >> 6)) >> 12)), h);
        }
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

    /// Its part of a place: all of it (256), or less down to none over the patches it leaves massive.
    #[inline]
    fn part_at(&self, p: [i32; 2], seed: i32) -> i32 {
        if self.patchy == 0 {
            return 256;
        }
        let n = noise(p[0], p[1], self.size.map(|l| 4 * l), seed ^ 0x3ad7);
        256 - ((self.patchy * (128 - n / 48).clamp(0, 256)) >> 8)
    }

    /// How far down a rule of `slabs` cuts the ground at a place seen from above, along the recipe's two directions (voxels; `bent`: the
    /// same in 1/16, the bends of its joints counted), in 1/16 of a voxel: over the ground, negative.
    fn slab_at(&self, kept: &mut Slabs, p: [i32; 2], bent: [i32; 2], seed: i32, s: i32) -> i32 {
        let seed = seed ^ self.seed;
        let part = self.part_at(p, seed);
        if part == 0 {
            return 0;
        }
        let l = self.size.map(|v| 16 * v);
        let q = [bent[0] + ((self.lean * bent[1]) >> 8), bent[1]];
        kept.about(q, l, self.irregular, seed);
        // (how far each site is, in 1/4096 of a cell: squared, its weight taken off)
        let from = |n: usize| {
            let (at, h) = kept.sites[n];
            let e = [0, 1].map(|k| (q[k] - at[k]) * 4096 / l[k]);
            (e, e[0] * e[0] + e[1] * e[1] - ((h >> 20) & 1023) as i32 * self.irregular * 16, h)
        };
        let (mut own, mut e, mut best, mut h) = (0, [0; 2], i32::MAX, 0);
        for n in [6, 7, 8, 11, 12, 13, 16, 17, 18] {
            let (f, d, g) = from(n);
            if d < best {
                (own, e, best, h) = (n, f, d, g);
            }
        }
        // (its top: each slab at its own height, few far from the ground's, and leaning its own way)
        let drawn = h.wrapping_mul(0x9e37_79b1) ^ (h >> 7);
        let v = (drawn & 1023) as i32 * 2 - 1023;
        let v = (v + (((v * v) >> 10) * v >> 10)) >> 1;
        let mut top = -(v * (16 * self.depth) / 1023);
        for k in 0..2 {
            let turn = ((drawn >> (10 + 10 * k)) & 1023) as i32 - 512;
            top -= (((turn * self.tilt) >> 5) * ((q[k] - kept.sites[own].0[k]) >> 4)) >> 8;
        }
        // (its joints: how far each is, straight to the line between the two sites, so that one is as wide all along and where three meet)
        let least = self.size[0].min(self.size[1]);
        let way = noise(p[0], p[1], self.size.map(|l| (l >> 1).max(8)), seed ^ 0x6e1b);
        let (mut gap, mut floor, mut worn) = (0, 0, 0);
        let (gaps, edges) = (2 * self.crack[0] >= s && self.crack[0] > 0, 2 * self.wear >= s && self.wear > 0);
        for (j, i) in (-1..=1).flat_map(|j| (-1..=1).map(move |i| (j, i))).filter(|&o| o != (0, 0) && (gaps || edges)) {
            let (f, d, g) = from((own as i32 + i + 5 * j) as usize);
            let n = [0, 1].map(|k| (f[k] - e[k]) * least / self.size[k]);
            let t = (((d - best).max(0) / (2 * root(n[0] * n[0] + n[1] * n[1]).max(1))).min(32767) * least) >> 8;
            // (some open wide, one in five tight, each more here and less there)
            let edge = h.wrapping_add(g).wrapping_mul(0x85eb_ca6b);
            let open = (((((((edge ^ (edge >> 15)) >> 10) & 255) as i32 * 5) >> 2) - 64).clamp(0, 256) * (176 + way / 80).clamp(0, 256)) >> 8;
            let w = (self.crack[0] * open) >> 4;
            if gaps && t < w {
                let a = (w - t) * 256 / w;
                let down = 256 - (((256 - a) * (256 - a)) >> 8);
                if down > gap {
                    (gap, floor) = (down, (self.crack[1] * (128 + (open >> 1))) >> 4);
                }
            }
            let r = 32 * self.wear;
            if edges && t < r {
                let a = r - t;
                worn = worn.max(16 * self.wear * (a * a / r) / r);
            }
        }
        top += worn;
        if floor > top {
            top += ((floor - top) * gap) >> 8;
        }
        (top * part) >> 8
    }

    /// What it adds at a place along the wall and up it (voxels; `bent`: the same in 1/16, its fissures' bends counted), in 1/16 of a voxel.
    fn depth_at(&self, p: [i32; 2], bent: [i32; 2], family: i32, s: i32) -> i32 {
        let seed = self.seed ^ (family * FAMILY);
        let part = self.part_at(p, seed);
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
            DisplacementShape::Slabs => 5,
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

impl Recipe {
    /// Whether it moves walls in cells of `s` voxels.
    #[inline]
    fn moves(&self, s: i32) -> bool {
        self.guides[0] >= 0 && 4 * s as i64 <= self.most as i64
    }

    /// What its `outside` leaves of `v` (0 to 255) at a column, as a share of 256.
    #[inline]
    fn left(&self, maps: &ZoneMaps, mut v: i32, x: i32, z: i32) -> i32 {
        if self.outside >= 0 && v > 0 {
            v = v * (255 - zone_weight(maps, self.outside as usize, x as f64, z as f64) as i32) / 255;
        }
        v + (v >> 7)
    }

    /// How much each family moves column `(x, z)`; none where it does not act (the relief there is the map's, untouched).
    #[inline]
    fn share(&self, maps: &ZoneMaps, x: i32, z: i32) -> Option<[i32; 2]> {
        let most = self.left(maps, zone_weight(maps, self.zone as usize, x as f64, z as f64) as i32, x, z);
        if most == 0 {
            return None;
        }
        Some(self.guides.map(|g| {
            let (v, cc) = zone_raw(maps, g as usize, x, z);
            ((v * 8 / cc - 1024) * most) >> 8
        }))
    }

    /// Column `(x, z)` along each family's walls, and its beds' height.
    fn side(&self, recipe: usize, x: i32, z: i32, share: [i32; 2]) -> Side {
        let (a, b) = ((x * self.cos + z * self.sin) >> 9, (z * self.cos - x * self.sin) >> 9);
        // (a family's fissures go into the rock along its own direction: their place along the wall is the other's)
        let wander = |p: i32, q: i32, seed: i32| {
            if self.by[0] == 0 { p } else { p + (self.by[0] * noise(q, p, [2 * self.bend[0], 8 * self.bend[0]], self.seed ^ seed)) / 16384 }
        };
        Side { recipe: recipe as u8, at: [wander(b, a, 0x7a3d), wander(a, b, 0x19e5)], up: (self.dip[0] * a + self.dip[1] * b) >> 8, share }
    }

    /// How far down its slabs cut column `(x, z)`, in cells of `s` voxels (1/16 of a voxel).
    fn cut(&self, maps: &ZoneMaps, kept: &mut [Slabs], x: i32, z: i32, s: i32) -> i32 {
        if self.floor < 0 {
            return 0;
        }
        let most = self.left(maps, zone_weight(maps, self.floor as usize, x as f64, z as f64) as i32, x, z);
        if most == 0 {
            return 0;
        }
        let at = [(x * self.cos + z * self.sin) >> 5, (z * self.cos - x * self.sin) >> 5];
        let p = at.map(|v| v >> 4);
        let mut bent = at;
        if self.by[0] != 0 {
            let l = self.bend[0];
            for (k, bent) in bent.iter_mut().enumerate() {
                let seed = self.seed ^ (0x71c3 + 0x6c8e * k as i32);
                let n = |l: i32, with: i32| noise(p[0], p[1], [l.max(2); 2], seed ^ with);
                *bent += self.by[0] * ((4 * n(l, 0) + 2 * n(l / 3, 0x1357) + n(l / 9, 0x2468)) / 7) / 1024;
            }
        }
        let d: i32 = self.ground.iter().zip(kept).filter(|(r, _)| r.shown(s)).map(|(r, kept)| r.slab_at(kept, p, bent, self.seed, s)).sum();
        (d * most) >> 8
    }

    /// Whether its walls' rules may act over a box of voxel columns, and whether its slabs may.
    fn acts_over(&self, maps: &ZoneMaps, x0: f64, x1: f64, z0: f64, z1: f64) -> [bool; 2] {
        let span = |zone: i32| zone_span(maps, zone as usize, x0, x1, z0, z1);
        let open = self.outside < 0 || span(self.outside)[0] < 255;
        [open && self.guides[0] >= 0 && span(self.zone)[1] > 0, open && self.floor >= 0 && span(self.floor)[1] > 0]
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
        let d: i32 = self.walls.iter().filter(|r| r.shown(s)).map(|r| r.depth_at([p, y], bent, f, s)).sum();
        d.clamp(-32000, 32000)
    }

    /// How far aside the relief is read for a column its families move by `d`, in 1/16 of a voxel.
    #[inline]
    fn aside(&self, share: [i32; 2], d: [i32; 2]) -> [i32; 2] {
        let (u, v) = ((d[0] * share[0]) >> 10, (d[1] * share[1]) >> 10);
        [(u * self.cos - v * self.sin) >> 9, (u * self.sin + v * self.cos) >> 9]
    }

    /// Bounds of that over the corners of what its families may do.
    fn aside_over(&self, share: [i32; 2], d: [[i32; 2]; 2]) -> [[i32; 2]; 2] {
        let mut reach = [[i32::MAX, i32::MIN]; 2];
        for a in d[0] {
            for b in d[1] {
                for (r, v) in reach.iter_mut().zip(self.aside(share, [a, b])) {
                    *r = [r[0].min(v), r[1].max(v)];
                }
            }
        }
        reach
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
        for r in self.walls.iter().filter(|r| r.shown(s)) {
            r.add_run(p, &at, &bent, f, s, &mut out);
        }
        out.map(|d| d.clamp(-32000, 32000))
    }

    /// Its frame for the GPU: its rules' places in the list of all of them, from `first`.
    fn words(&self, first: usize) -> [i32; RECIPE_WORDS] {
        [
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
            first as i32,
            self.walls.len() as i32,
            self.most,
            self.floor,
            self.ground.len() as i32,
            self.cuts[0],
            self.cuts[1],
        ]
    }
}

/// The cells one over the other that are worked out together ([`Displacements::cells`]).
const CELLS: usize = 16;

/// The cells of a column asked one after the other ([`Displacements::cells`]).
pub struct Cells<'a, R: ?Sized> {
    rules: &'a Displacements,
    relief: &'a R,
    at: [i32; 2],
    weights: &'a Weights,
    /// Two runs of cells and where each begins, the one used last.
    first: [i32; 2],
    moves: [[Moves; CELLS]; 2],
    last: usize,
}

impl<R: ReliefSource + ?Sized> Cells<'_, R> {
    /// Whether cell `y` of the column is matter.
    pub fn solid(&mut self, y: i32) -> bool {
        if y < 0 {
            return true;
        }
        let first = y & !(CELLS as i32 - 1);
        if self.first[self.last] != first {
            self.last ^= 1;
            if self.first[self.last] != first {
                self.first[self.last] = first;
                self.moves[self.last] = self.rules.row(self.weights, first);
            }
        }
        let [x, z] = self.rules.read_at(self.at[0], self.at[1], self.weights, &self.moves[self.last][(y - first) as usize]);
        self.relief.under(x, f64::from(y) + self.weights.down(), z)
    }
}

/// The slabs kept about a column, by recipe and rule.
struct Grounds(Vec<[Slabs; GROUND_RULES]>);

impl Displacements {
    /// Where a block of columns starts with none kept.
    fn grounds(&self) -> Grounds {
        let n = self.recipes.iter().rposition(|r| !r.ground.is_empty()).map_or(0, |k| k + 1);
        Grounds(vec![[const { Slabs::NONE }; GROUND_RULES]; n])
    }

    /// Whether a recipe has slabs.
    pub fn cracks(&self) -> bool {
        self.recipes.iter().any(|r| !r.ground.is_empty())
    }

    /// The recipes that move walls, by their places in the list.
    pub fn movers(&self) -> impl Iterator<Item = usize> {
        self.recipes.iter().enumerate().filter(|(_, r)| !r.walls.is_empty()).map(|(k, _)| k)
    }

    /// The column of voxels `(x, z)`, or none where the rules do not act (the relief there is the map's, untouched).
    pub fn weights(&self, x: i32, z: i32) -> Option<Weights> {
        self.weights_at(x, z, 1)
    }

    /// The same in cells of `s` voxels, `(x, z)` their middle.
    pub fn weights_at(&self, x: i32, z: i32, s: i32) -> Option<Weights> {
        self.column(x, z, s, u32::MAX, &mut self.grounds())
    }

    /// The same, of the recipes whose bit `among` has.
    fn column(&self, x: i32, z: i32, s: i32, among: u32, grounds: &mut Grounds) -> Option<Weights> {
        let maps = &*self.zones;
        let mut out = Weights { sides: [Side::default(); SIDES], n: 0, cut: 0 };
        // (the two that move it most, how much the third would)
        let mut top = [(0, 0usize, [0i32; 2]); SIDES];
        let (mut n, mut third) = (0, 0);
        for (r, recipe) in self.recipes.iter().enumerate().filter(|(r, _)| among >> r & 1 != 0) {
            if recipe.moves(s) {
                if let Some(share) = recipe.share(maps, x, z) {
                    let one = (share[0].abs().max(share[1].abs()), r, share);
                    n += 1;
                    if n == 1 || one.0 > top[0].0 {
                        third = top[1].0;
                        top = [one, top[0]];
                    } else if n == 2 || one.0 > top[1].0 {
                        third = top[1].0;
                        top[1] = one;
                    } else {
                        third = third.max(one.0);
                    }
                }
            }
            if let Some(kept) = grounds.0.get_mut(r) {
                out.cut += recipe.cut(maps, kept, x, z, s);
            }
        }
        for (much, r, share) in top.into_iter().take(n) {
            // (where three meet, each less the third, which goes out without a step)
            let share = if third == 0 { share } else { share.map(|v| v * (much - third) / much) };
            out.sides[out.n as usize] = self.recipes[r].side(r, x, z, share);
            out.n += 1;
        }
        (out.n > 0 || out.cut != 0).then_some(out)
    }

    /// How far it moves the surface across at most (voxels).
    pub fn reach(&self) -> i32 {
        self.reach
    }

    /// Maximum cut and lift from all ground recipes together, without reading any zone weights.
    pub(crate) fn max_cuts(&self) -> [f64; 2] {
        [0, 1].map(|i| self.recipes.iter().map(|recipe| recipe.cuts[i] as f64).sum())
    }

    /// The recipes that may act over a box of voxel columns, a bit each: those that move walls there, those that cut the ground.
    fn among(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> [u32; 2] {
        let mut out = [0; 2];
        for (r, recipe) in self.recipes.iter().enumerate() {
            for (bits, on) in out.iter_mut().zip(recipe.acts_over(&self.zones, x0, x1, z0, z1)) {
                *bits |= (on as u32) << r;
            }
        }
        out
    }

    /// How far the surface may move across over a box of voxel columns; none where no rule acts.
    pub fn reach_over(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> Option<i32> {
        let [walls, ground] = self.among(x0, x1, z0, z1);
        (walls | ground != 0).then(|| self.recipes.iter().enumerate().filter(|(r, _)| walls >> r & 1 != 0).map(|(_, q)| q.reach).max().unwrap_or(0))
    }

    /// How far down the ground may be cut over a box of voxel columns, and how far over it a slab may stand.
    pub fn cuts_over(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> [i32; 2] {
        let ground = self.among(x0, x1, z0, z1)[1];
        self.recipes.iter().enumerate().filter(|(r, _)| ground >> r & 1 != 0).fold([0; 2], |a, (_, q)| [a[0] + q.cuts[0], a[1] + q.cuts[1]])
    }

    /// Where the relief is read for a column moved by `d` (by recipe, its two families' depths), in 1/16 of a voxel.
    #[inline]
    fn read_at(&self, x: i32, z: i32, w: &Weights, d: &Moves) -> [i32; 2] {
        let mut at = [16 * x, 16 * z];
        for (side, d) in w.sides().iter().zip(d) {
            let [a, b] = self.recipes[side.recipe as usize].aside(side.share, *d);
            at = [at[0] + a, at[1] + b];
        }
        at
    }

    /// What the rules make of column `w` at height `y`, by recipe and family: read in cells of `s` voxels, along its walls as up them; in
    /// cells of a voxel, between the places told every second one ([`Recipe::run`]).
    fn depths(&self, w: &Weights, y: i32, s: i32) -> Moves {
        let half = (s - 1) >> 1;
        let mut out = [[0; 2]; SIDES];
        for (side, out) in w.sides().iter().zip(&mut out) {
            let rules = &self.recipes[side.recipe as usize];
            let row = y.div_euclid(s) + side.up.div_euclid(s);
            *out = [0, 1].map(|f| {
                if side.share[f] == 0 {
                    0
                } else if s == 1 {
                    let (p, r) = (side.at[f], row);
                    let told = [p >> 1, (p + 1) >> 1].map(|l| [r >> 1, (r + 1) >> 1].map(|r| rules.depth(f, 2 * l, 2 * r, 1)));
                    (told[0][0] + told[1][0] + told[0][1] + told[1][1] + 2) >> 2
                } else {
                    rules.depth(f, side.at[f].div_euclid(s) * s + half, row * s + half, s)
                }
            });
        }
        out
    }

    /// Whether the cell of `s` voxels centred on `p` is matter.
    fn filled<R: ReliefSource + ?Sized>(&self, r: &R, p: [i32; 3], w: &Weights, s: i32) -> bool {
        let d = self.depths(w, p[1], s);
        let [x, z] = self.read_at(p[0], p[2], w, &d);
        // (all matter under the terrain's floor, however deep its ground is cut)
        let y = p[1] - ((s - 1) >> 1);
        y < 0 || r.under(x, y as f64 + w.down(), z)
    }

    /// [`Self::filled`] for one voxel of the world.
    pub fn solid<R: ReliefSource + ?Sized>(&self, r: &R, p: [i32; 3], weights: &Weights) -> bool {
        self.filled(r, p, weights, 1)
    }

    /// [`Self::solid`] at `N` heights of column `(x, z)`, `by` voxels apart (an even number) from `y` up: what they share worked out once.
    pub fn solids<const N: usize, R: ReliefSource + ?Sized>(&self, r: &R, [x, z]: [i32; 2], w: &Weights, y: i32, by: i32) -> [bool; N] {
        debug_assert!(by % 2 == 0);
        let mut d = [[[0i32; 2]; SIDES]; N];
        for (n, side) in w.sides().iter().enumerate() {
            let rules = &self.recipes[side.recipe as usize];
            let row = y + side.up;
            for f in 0..2 {
                if side.share[f] == 0 {
                    continue;
                }
                let mut sum = [2i32; N];
                // (between the places told every second voxel: [`Self::depths`])
                let sides = |v: i32| if v & 1 == 0 { ([v >> 1; 2], 1) } else { ([v >> 1, (v >> 1) + 1], 2) };
                let ((lanes, nl), (rows, nr)) = (sides(side.at[f]), sides(row));
                for l in &lanes[..nl] {
                    for t in &rows[..nr] {
                        let told: [i32; N] = rules.run(f, 2 * l, 2 * t, by, 1);
                        sum.iter_mut().zip(told).for_each(|(s, v)| *s += v * (4 / (nl * nr)) as i32);
                    }
                }
                d.iter_mut().zip(sum).for_each(|(d, s)| d[n][f] = s >> 2);
            }
        }
        std::array::from_fn(|k| {
            let [qx, qz] = self.read_at(x, z, w, &d[k]);
            let y = y + k as i32 * by;
            y < 0 || r.under(qx, y as f64 + w.down(), qz)
        })
    }

    /// [`Self::solid`] cell after cell about a height of column `at`, for one that looks up and down a few voxels: what sixteen cells one over the other share is worked out once.
    pub fn cells<'a, R: ReliefSource + ?Sized>(&'a self, relief: &'a R, at: [i32; 2], weights: &'a Weights) -> Cells<'a, R> {
        Cells { rules: self, relief, at, weights, first: [i32::MIN; 2], moves: [[[[0; 2]; SIDES]; CELLS]; 2], last: 0 }
    }

    /// What the rules make of column `w` at [`CELLS`] heights one over the other from `y` up: [`Self::depths`] of each.
    fn row(&self, w: &Weights, y: i32) -> [Moves; CELLS] {
        let mut out = [[[0; 2]; SIDES]; CELLS];
        for (n, side) in w.sides().iter().enumerate() {
            let rules = &self.recipes[side.recipe as usize];
            let row = y + side.up;
            for f in 0..2 {
                if side.share[f] == 0 {
                    continue;
                }
                let (lane, from) = (side.at[f], row >> 1);
                // (the places told every second voxel, along the wall and up it)
                let one: [i32; CELLS / 2 + 1] = rules.run(f, 2 * (lane >> 1), 2 * from, 2, 1);
                let other = if lane & 1 == 0 { one } else { rules.run(f, 2 * ((lane + 1) >> 1), 2 * from, 2, 1) };
                for (k, out) in out.iter_mut().enumerate() {
                    let r = row + k as i32;
                    let (a, b) = (((r >> 1) - from) as usize, (((r + 1) >> 1) - from) as usize);
                    out[n][f] = (one[a] + other[a] + one[b] + other[b] + 2) >> 2;
                }
            }
        }
        out
    }

    /// [`Self::solids`] to a voxel or two: each height read at its own place, not between those told about it. Some twice as fast.
    pub fn solids_about<const N: usize, R: ReliefSource + ?Sized>(&self, r: &R, [x, z]: [i32; 2], w: &Weights, y: i32, by: i32) -> [bool; N] {
        let mut d = [[[0i32; 2]; SIDES]; N];
        for (n, side) in w.sides().iter().enumerate() {
            for f in 0..2 {
                if side.share[f] != 0 {
                    let told: [i32; N] = self.recipes[side.recipe as usize].run(f, side.at[f], y + side.up, by, 1);
                    d.iter_mut().zip(told).for_each(|(d, v)| d[n][f] = v);
                }
            }
        }
        std::array::from_fn(|k| {
            let [qx, qz] = self.read_at(x, z, w, &d[k]);
            let y = y + k as i32 * by;
            y < 0 || r.under(qx, y as f64 + w.down(), qz)
        })
    }

    /// Bounds of the relief that column `(x, z)` may be drawn from, as far as its ground is cut (voxels): matter under them, none over.
    pub fn bounds<R: ReliefSource + ?Sized>(&self, r: &R, [x, z]: [i32; 2], w: &Weights) -> [f64; 2] {
        let mut reach = [[16 * x; 2], [16 * z; 2]];
        for side in w.sides() {
            let rules = &self.recipes[side.recipe as usize];
            let most = [-16 * rules.sides[1], 16 * rules.sides[0]];
            for (r, v) in reach.iter_mut().zip(rules.aside_over(side.share, [most; 2])) {
                *r = [r[0] + v[0], r[1] + v[1]];
            }
        }
        let [x, z] = reach.map(|[a, b]| [(a - 1) as i64 >> 4, ((b + 1) as i64 >> 4) + 1]);
        r.span(x, z).map(|h| h - w.down())
    }

    /// The height of column `(x, z)` where nothing moves it across: the relief's own, its ground cut.
    pub fn level<R: ReliefSource + ?Sized>(&self, r: &R, [x, z]: [i32; 2], w: &Weights) -> Option<f64> {
        (w.n == 0).then(|| (r.height(16 * x, 16 * z) - w.down()).max(0.0))
    }

    /// How far over the displaced surface a point is, up (voxels).
    fn over<R: ReliefSource + ?Sized>(&self, r: &R, p: [i32; 3], s: i32) -> f64 {
        let ([x, z], down) = match self.weights_at(p[0], p[2], s) {
            None => ([16 * p[0], 16 * p[2]], 0.0),
            Some(w) => (self.read_at(p[0], p[2], &w, &self.depths(&w, p[1], s)), w.down()),
        };
        p[1] as f64 - (r.height(x, z) - down)
    }

    /// The displaced surface's normal near point `p`, in cells of `s` voxels: the way out of the matter, read a cell or two around. Where it is not the way out of
    /// the cells there ([`PLANE_TRUE`]), these are believed.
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

    /// For the GPU: the recipes' frames, then all their rules.
    pub fn words(&self) -> (Vec<[i32; RECIPE_WORDS]>, Vec<[i32; DISPLACE_WORDS]>) {
        let mut rules = Vec::new();
        let frames = self
            .recipes
            .iter()
            .map(|r| {
                let first = rules.len();
                rules.extend(r.walls.iter().chain(&r.ground).map(Displacement::words));
                r.words(first)
            })
            .collect();
        (frames, rules)
    }
}

/// The displaced surface of a block of columns: for each one it moves, the heights (cells) where matter starts and ends.
#[derive(Debug, Clone, Default)]
pub struct DisplacedColumns {
    /// Where each column's edges begin in `edges` (one more than the columns); none: the column is the relief's.
    start: Vec<u32>,
    /// Matter under the first edge, none to the second, matter to the third...: an odd number of them.
    edges: Vec<i32>,
    /// How far down each column's ground is cut (1/16 of a voxel), and whether nothing else is done to it; none where no slab is near.
    cuts: Vec<(i32, bool)>,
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
/// The runs told so far, by recipe and family, lane and run (both of every second voxel): a column's lanes go on into its neighbours'.
pub type LaneRuns = FxHashMap<(u8, i32, i32), Arc<Told>>;

/// A run of places told, their least and their most.
pub struct Told {
    least: i32,
    most: i32,
    at: [i16; TOLD],
}
/// How many of them are kept (12 MB).
const RUNS_KEPT: usize = 1 << 18;

/// The lanes a block of columns reads of one recipe, by family: each the runs it goes through, told when asked.
struct RecipeLanes {
    /// The first run of every lane, how many of them; the first lane of each family.
    first: i32,
    n: usize,
    from: [i32; 2],
    runs: [Vec<Option<Box<LaneRun>>>; 2],
    /// In cells of a voxel: the places told every second one, those of this block by the same numbers.
    told: [Vec<Option<Arc<Told>>>; 2],
}

/// Those of every recipe, the ones that move none of its columns left out.
struct Lanes<'a, 'k> {
    rules: &'a Displacements,
    s: i32,
    of: Vec<Option<RecipeLanes>>,
    kept: &'k mut LaneRuns,
}

impl RecipeLanes {
    /// The places told of run `k` of every second lane `half` (`rules`: recipe `r`).
    fn told(&mut self, rules: &Recipe, r: usize, kept: &mut LaneRuns, family: usize, half: i32, k: i32) -> &Told {
        let slot = (half - (self.from[family] >> 1)) as usize * (self.n + 1) + (k - self.first) as usize;
        self.told[family][slot].get_or_insert_with(|| {
            let make = || {
                let at: [i32; TOLD] = rules.run(family, 2 * half, k * RUN, 2, 1);
                let (least, most) = at.iter().fold((i32::MAX, i32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
                Arc::new(Told { least, most, at: at.map(|v| v as i16) })
            };
            Arc::clone(kept.entry(((2 * r + family) as u8, half, k)).or_insert_with(make))
        })
    }

    /// Run `k` of lane `lane`, in cells of `s` voxels.
    fn run(&mut self, rules: &Recipe, r: usize, kept: &mut LaneRuns, s: i32, family: usize, lane: i32, k: i32) -> &LaneRun {
        let slot = (lane - self.from[family]) as usize * self.n + (k - self.first) as usize;
        if self.runs[family][slot].is_none() {
            let at: [i32; RUN as usize] = if s == 1 {
                // (the two lanes on either side, the row over the run's last with them)
                let mut sides = [[0i32; TOLD + 1]; 2];
                for (side, half) in sides.iter_mut().zip([lane >> 1, (lane + 1) >> 1]) {
                    side[..TOLD].iter_mut().zip(&self.told(rules, r, kept, family, half, k).at).for_each(|(a, &v)| *a = v as i32);
                    side[TOLD] = self.told(rules, r, kept, family, half, k + 1).at[0] as i32;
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
    /// Bounds of recipe `r`'s lanes `a` to `b` over runs `from` to `to`.
    fn bounds(&mut self, r: usize, family: usize, [a, b]: [i32; 2], [from, to]: [i32; 2]) -> [i32; 2] {
        let (rules, s) = (&self.rules.recipes[r], self.s);
        let of = self.of[r].as_mut().expect("a recipe of the block");
        let mut out = [i32::MAX, i32::MIN];
        let lanes = if s == 1 { (a >> 1)..=((b + 1) >> 1) } else { a..=b };
        for lane in lanes {
            for k in from..=to {
                let (least, most) = if s == 1 {
                    let t = of.told(rules, r, self.kept, family, lane, k);
                    (t.least, t.most)
                } else {
                    let t = of.run(rules, r, self.kept, s, family, lane, k);
                    (t.least, t.most)
                };
                out = [out[0].min(least), out[1].max(most)];
            }
        }
        out
    }

    /// Cells `from` to `to` of column `(x, z)` that are matter, set in its `bits` (the first of them cell `y0`).
    fn read<R: ReliefSource + ?Sized>(&mut self, r: &R, weight: &Weights, at: [i32; 2], span: [i32; 2], y0: i32, bits: &mut [u64]) {
        // (made apart for one recipe, as most columns are)
        match weight.sides() {
            [one] => self.read_of(r, &[*one], weight.down(), at, span, y0, bits),
            _ => self.read_of(r, &weight.sides, weight.down(), at, span, y0, bits),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn read_of<const N: usize, R: ReliefSource + ?Sized>(&mut self, r: &R, sides: &[Side; N], down: f64, [x, z]: [i32; 2], [from, to]: [i32; 2], y0: i32, bits: &mut [u64]) {
        let (rules, s) = (self.rules, self.s);
        let recipes = sides.map(|q| &rules.recipes[q.recipe as usize]);
        let mut y = from;
        while y < to {
            // (to the end of its lanes' run, of the first to end)
            let mut end = to;
            let mut at = [[[0i16; RUN as usize]; 2]; N];
            let mut first = [0; N];
            // (where it may read the relief: its corners)
            let mut reach = [[16 * x; 2], [16 * z; 2]];
            for (n, side) in sides.iter().enumerate() {
                let (which, up) = (side.recipe as usize, side.up.div_euclid(s));
                let recipe = recipes[n];
                let k = (y + up).div_euclid(RUN);
                end = end.min(k * RUN + RUN - up);
                first[n] = k * RUN - up;
                let mut box_: [[i32; 2]; 2] = [[0; 2]; 2];
                for f in 0..2 {
                    if side.share[f] != 0 {
                        let run = self.of[which].as_mut().expect("a recipe of the block").run(recipe, which, self.kept, s, f, side.at[f].div_euclid(s), k);
                        box_[f] = [run.least, run.most];
                        at[n][f] = run.at;
                    }
                }
                for (r, v) in reach.iter_mut().zip(recipe.aside_over(side.share, box_)) {
                    *r = [r[0] + v[0], r[1] + v[1]];
                }
            }
            let wide = reach.map(|[a, b]| [(a - 1) as i64 >> 4, ((b + 1) as i64 >> 4) + 1]);
            let [lo, hi] = r.span(wide[0], wide[1]).map(|h| h - down);
            if (((end - 1) * s) as f64) < lo {
                fill_bits(bits, y - y0, end - y0);
            } else if ((y * s) as f64) < hi {
                for cy in y..end {
                    let mut q = [16 * x, 16 * z];
                    for (n, side) in sides.iter().enumerate() {
                        let c = (cy - first[n]) as usize & (RUN as usize - 1);
                        let [a, b] = recipes[n].aside(side.share, [at[n][0][c] as i32, at[n][1][c] as i32]);
                        q = [q[0] + a, q[1] + b];
                    }
                    if r.under(q[0], (cy * s) as f64 + down, q[1]) {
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

    /// Whether the ground of any column may be cut.
    pub fn cracked(&self) -> bool {
        !self.cuts.is_empty()
    }

    /// How far down the ground of column `i` is cut (1/16 of a voxel).
    #[inline]
    pub fn cut(&self, i: usize) -> i32 {
        self.cuts.get(i).map_or(0, |c| c.0)
    }

    /// The same where the column is moved in no other way: one height, cut or raised from the relief's.
    #[inline]
    pub fn level(&self, i: usize) -> Option<i32> {
        self.cuts.get(i).filter(|c| c.1).map(|c| c.0)
    }

    /// The surface of a block of columns under the displacement, or none where no rule reaches any of them. `kept`: what the rules make of the
    /// walls, from a column to the next (in cells of a voxel).
    pub fn build<R: ReliefSource + ?Sized>(rules: &Displacements, r: &R, block: &DisplacedBlock<'_>, kept_runs: &mut LaneRuns) -> Option<Self> {
        let &DisplacedBlock { w, d, s, x0, z0, kept } = block;
        let half = (s - 1) >> 1;
        let vx = |i: usize| (x0 + i as i32) * s + half;
        let vz = |j: usize| (z0 + j as i32) * s + half;
        let over = [vx(0) as f64, vx(w - 1) as f64, vz(0) as f64, vz(d - 1) as f64];
        let ra = rules.reach_over(over[0], over[1], over[2], over[3])?;
        let [walls, ground] = rules.among(over[0], over[1], over[2], over[3]);
        let [down, up] = rules.cuts_over(over[0], over[1], over[2], over[3]).map(|v| v as f64);
        let mut grounds = if ground != 0 { rules.grounds() } else { Grounds(Vec::new()) };
        let weights: Vec<Option<Weights>> =
            (0..w * d).map(|c| if kept.is_some_and(|k| k[c] != 0) { None } else { rules.column(vx(c % w), vz(c / w), s, walls | ground, &mut grounds) }).collect();
        if weights.iter().all(Option::is_none) {
            return None;
        }
        let a = ra as i64;
        // (as far as the ground may be cut under it, or stand over it)
        let span = |x: [i64; 2], z: [i64; 2]| {
            let [lo, hi] = r.span([x[0] - a, x[1] + a], [z[0] - a, z[1] + a]);
            [if down > 0.0 { (lo - down).max(0.0) } else { lo }, hi + up]
        };
        let [lo, hi] = span([vx(0) as i64, vx(w - 1) as i64], [vz(0) as i64, vz(d - 1) as i64]);
        let y0 = ((lo / s as f64).floor() as i32 - 1).div_euclid(RUN) * RUN;
        let y1 = (hi / s as f64).ceil() as i32 + 1;
        let words = ((y1 - y0).max(1) + RUN + 1).div_euclid(64) as usize + 1;
        if kept_runs.len() > RUNS_KEPT {
            kept_runs.clear();
        }
        let of = (0..rules.recipes.len())
            .map(|which| {
                // (a column's cell `y` stands at cell `y + up` of its lanes)
                let sides = || weights.iter().flatten().flat_map(|w| w.sides()).filter(|q| q.recipe as usize == which);
                sides().next()?;
                let spread = |of: &dyn Fn(&Side) -> i32| sides().fold((i32::MAX, i32::MIN), |(a, b), q| (a.min(of(q)), b.max(of(q))));
                let (least, most) = spread(&|q| q.up.div_euclid(s));
                let first = (y0 + least).div_euclid(RUN);
                let n = ((y1 + 2 * RUN + most).div_euclid(RUN) - first + 2) as usize;
                let span = [0, 1].map(|f| spread(&|q: &Side| q.at[f].div_euclid(s)));
                let runs = span.map(|(a, b)| vec![None; (b - a + 1) as usize * n]);
                let told = span.map(|(a, b)| if s == 1 { vec![None; (((b + 1) >> 1) - (a >> 1) + 1) as usize * (n + 1)] } else { Vec::new() });
                Some(RecipeLanes { first, n, from: span.map(|s| s.0), runs, told })
            })
            .collect();
        let mut lanes = Lanes { rules, s, of, kept: kept_runs };
        let mut bits = vec![0u64; words * w * d];
        // (where the ground alone is cut: the relief at the column's own place)
        for (c, weight) in weights.iter().enumerate() {
            if let Some(weight) = weight.as_ref().filter(|w| w.n == 0) {
                let h = (r.height(16 * vx(c % w), 16 * vz(c / w)) - weight.down()).max(0.0);
                fill_bits(&mut bits[words * c..][..words], 0, (h / s as f64).ceil() as i32 - y0);
            }
        }
        // (a cut never goes through the terrain's floor)
        if down > 0.0 && y0 < 0 {
            (0..w * d).filter(|&c| weights[c].is_some()).for_each(|c| fill_bits(&mut bits[words * c..][..words], 0, -y0));
        }
        let groups = Groups::of(&weights, w, d, s);
        let tile = RUN as usize;
        let mut stack: Vec<(usize, usize, usize)> = Vec::new();
        for tj in (0..d).step_by(tile) {
            for ti in (0..w).step_by(tile) {
                if groups.at(tile, ti, tj).is_none() {
                    continue;
                }
                // (the runs its columns may have matter and air in: bounds of the relief around it)
                let [lo, hi] = span([vx(ti) as i64, vx((ti + tile).min(w) - 1) as i64], [vz(tj) as i64, vz((tj + tile).min(d) - 1) as i64]);
                let from = ((lo / s as f64).floor() as i32 - 1).max(y0).div_euclid(RUN) * RUN;
                let to = ((hi / s as f64).ceil() as i32 + 1).min(y1);
                for j in tj..(tj + tile).min(d) {
                    for i in ti..(ti + tile).min(w) {
                        if weights[i + w * j].is_some_and(|w| w.n > 0) {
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
                        let (mut on, mut off) = (false, false);
                        if !g.many {
                            let (mut x, mut z, mut pad) = ([0; 2], [0; 2], 0);
                            for p in g.parts() {
                                let k = [(y + p.up[0]).div_euclid(RUN), (end + p.up[1]).div_euclid(RUN)];
                                // (none of it in the columns the recipe does not move)
                                let share = if p.columns < g.columns { p.share.map(|s| [s[0].min(0), s[1].max(0)]) } else { p.share };
                                let moved = [0, 1].map(|f| if share[f] == [0, 0] { [0, 0] } else { product(lanes.bounds(p.recipe, f, p.lanes[f], k), share[f]) });
                                let [u, v] = moved;
                                let (c, t) = (rules.recipes[p.recipe].cos, rules.recipes[p.recipe].sin);
                                (x, z, pad) = (sum(x, sum(scaled(u, c), scaled(v, -t))), sum(z, sum(scaled(u, t), scaled(v, c))), pad + 16);
                            }
                            let wide = |[a, b]: [i32; 2], p0: i32, p1: i32| [(p0 + ((a - pad) >> 13)) as i64 - 1, (p1 + ((b + pad) >> 13)) as i64 + 1];
                            let [lo, hi] = r.span(wide(x, vx(i0), vx(i1 - 1)), wide(z, vz(j0), vz(j1 - 1)));
                            on = (((end - 1) * s) as f64) < lo - g.cut[1] as f64 * 0.0625;
                            off = ((y * s) as f64) >= hi - g.cut[0] as f64 * 0.0625;
                        }
                        if !on && off {
                            continue;
                        }
                        if !on && n > 4 {
                            let h = n / 2;
                            stack.extend([(i0, j0, h), (i0 + h, j0, h), (i0, j0 + h, h), (i0 + h, j0 + h, h)]);
                            continue;
                        }
                        for j in j0..j1 {
                            for i in i0..i1 {
                                let Some(weight) = weights[i + w * j].as_ref().filter(|w| w.n > 0) else { continue };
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
        let mut out = DisplacedColumns { start: Vec::with_capacity(w * d + 1), edges: Vec::new(), cuts: Vec::new() };
        if ground != 0 {
            out.cuts = weights.iter().map(|w| w.as_ref().map_or((0, false), |w| (w.cut, w.n == 0))).collect();
        }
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

/// What the columns of a square of a block share of one recipe: the lanes they read of each family, how far up, how much each family moves
/// them; how many of them it moves.
#[derive(Clone, Copy)]
struct Part {
    recipe: usize,
    lanes: [[i32; 2]; 2],
    up: [i32; 2],
    share: [[i32; 2]; 2],
    columns: u32,
}

/// No value yet, and two spans of them joined.
const NOTHING: [i32; 2] = [i32::MAX, i32::MIN];
#[inline]
fn join(a: [i32; 2], b: [i32; 2]) -> [i32; 2] {
    [a[0].min(b[0]), a[1].max(b[1])]
}

impl Part {
    #[inline]
    fn join(&mut self, o: &Part) {
        for f in 0..2 {
            self.lanes[f] = join(self.lanes[f], o.lanes[f]);
            self.share[f] = join(self.share[f], o.share[f]);
        }
        (self.up, self.columns) = (join(self.up, o.up), self.columns + o.columns);
    }
}

/// Recipes told apart in a square: with more, its quarters are looked at, then its columns.
const PARTS: usize = 3;

/// The columns of a square of a block that a recipe moves across: how many, the recipes, how far down their ground is cut.
#[derive(Clone, Copy)]
struct Group {
    parts: [Part; PARTS],
    n: usize,
    many: bool,
    columns: u32,
    cut: [i32; 2],
}

impl Group {
    #[inline]
    fn parts(&self) -> &[Part] {
        &self.parts[..self.n]
    }

    /// Nothing yet.
    const NONE: Self = Self { parts: [Part { recipe: 0, lanes: [NOTHING; 2], up: NOTHING, share: [NOTHING; 2], columns: 0 }; PARTS], n: 0, many: false, columns: 0, cut: NOTHING };

    /// The part of `recipe`, begun if there is room for it.
    #[inline]
    fn part(&mut self, recipe: usize) -> Option<&mut Part> {
        let k = self.parts().iter().position(|p| p.recipe == recipe).unwrap_or_else(|| {
            self.n += 1;
            self.n - 1
        });
        if k == PARTS {
            (self.n, self.many) = (PARTS, true);
            return None;
        }
        self.parts[k].recipe = recipe;
        Some(&mut self.parts[k])
    }

    /// A column added to it.
    #[inline]
    fn add(&mut self, w: &Weights, s: i32) {
        let one = |v: i32| [v, v];
        for q in w.sides() {
            if let Some(p) = self.part(q.recipe as usize) {
                p.join(&Part { recipe: 0, lanes: q.at.map(|v| one(v.div_euclid(s))), up: one(q.up.div_euclid(s)), share: q.share.map(one), columns: 1 });
            }
        }
        (self.columns, self.cut) = (self.columns + 1, join(self.cut, one(w.cut)));
    }

    /// A square within it added to it.
    fn join(&mut self, o: &Group) {
        for q in o.parts() {
            if let Some(p) = self.part(q.recipe) {
                p.join(q);
            }
        }
        (self.columns, self.cut, self.many) = (self.columns + o.columns, join(self.cut, o.cut), self.many | o.many);
    }
}

/// The squares of 16, 8 and 4 columns of a block; none where no column of one is moved across.
struct Groups {
    w: [usize; 3],
    all: [Vec<Option<Group>>; 3],
}

impl Groups {
    fn of(weights: &[Option<Weights>], w: usize, d: usize, s: i32) -> Self {
        let widths = [16, 8, 4].map(|n| w.div_ceil(n));
        let mut all: [Vec<Option<Group>>; 3] = [16, 8, 4].map(|n| vec![None; w.div_ceil(n) * d.div_ceil(n)]);
        for (c, weight) in weights.iter().enumerate() {
            if let Some(q) = weight.as_ref().filter(|w| w.n > 0) {
                all[2][(c % w) / 4 + widths[2] * ((c / w) / 4)].get_or_insert(Group::NONE).add(q, s);
            }
        }
        // (those of 4 into those of 8, these into those of 16)
        for k in [1, 0] {
            let (wide, fine) = all.split_at_mut(k + 1);
            for (c, g) in fine[0].iter().enumerate().filter_map(|(c, g)| Some((c, g.as_ref()?))) {
                wide[k][(c % widths[k + 1]) / 2 + widths[k] * ((c / widths[k + 1]) / 2)].get_or_insert(Group::NONE).join(g);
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
        let mut other = spec.clone();
        (other.turn, other.dip, other.rules) = (Some(40.0), Some([0.2, -0.1]), spec.rules[1..4].to_vec());
        let all = build_displacements(Some(&DisplacementSpecs(vec![spec, other])), &zones).unwrap().unwrap();
        let rules = &all.recipes[0];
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
            fn under(&self, x: i32, y: f64, z: i32) -> bool {
                y < self.height(x, z)
            }
            fn span(&self, x: [i64; 2], z: [i64; 2]) -> [f64; 2] {
                [(3 * x[0] + z[0]) as f64, (3 * x[1] + z[1]) as f64]
            }
        }
        for k in 0..60 {
            let at = [301 + 7 * k, 420 + 3 * k];
            // (one recipe, then two that share it, its ground cut)
            let one = Side { recipe: 0, at: [at[1], at[0]], up: k - 30, share: [900, -300] };
            let two = Side { recipe: 1, at: [at[0] - 90, at[1] + 7], up: 12 - k, share: [-250, 420] };
            let half = Side { share: [450, -150], ..one };
            for w in [Weights { sides: [one; 2], n: 1, cut: 0 }, Weights { sides: [half, two], n: 2, cut: 5 * k - 90 }, Weights { sides: [one; 2], n: 0, cut: 37 }] {
                let y = 3 * at[0] + at[1] - 32 + k;
                let told: [bool; 16] = all.solids(&Slope, at, &w, y, 4);
                assert_eq!(told, std::array::from_fn(|n| all.solid(&Slope, [at[0], y + 4 * n as i32, at[1]], &w)));
                // (and one after the other, up and down past the ends of a run)
                let mut cells = all.cells(&Slope, at, &w);
                for n in (0..40).chain((-24..56).rev()).chain([-60, 70, 3]) {
                    assert_eq!(cells.solid(y + n), all.solid(&Slope, [at[0], y + n, at[1]], &w), "{at:?}, {n} over {y}");
                }
                assert!(cells.solid(-1), "all matter under the terrain's floor");
                let [lo, hi] = all.bounds(&Slope, at, &w);
                assert!(all.solid(&Slope, [at[0], lo as i32 - 1, at[1]], &w) && !all.solid(&Slope, [at[0], hi as i32 + 1, at[1]], &w));
            }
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
