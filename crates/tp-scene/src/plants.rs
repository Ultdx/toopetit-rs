//! What tells a scatter rule's plants apart, and what of them stops what meets them: the sizes and the tints its variants draw (`scale`,
//! `tint`), and the matters one goes through (`solid`) or the shape that stands for them (`collider`).
//!
//! **A variant is a drawing, a size and a tint.** A plant names its variant by a rule and a seed, as before: the size and the tint are the
//! seed's, so the cells of every level, the object a plant becomes, the network and the saves have them without a word more. A rule draws as
//! many of each as it has `variants`, the sizes spread evenly between its least and its most.
//!
//! **A size is made once, at 1 cm** ([`resized`]): a cell cannot be three quarters of one. What is a cell thick stays so at every size and
//! what touches stays joined (a stalk neither breaks nor doubles every fourth cell, as the nearest cell would have it); what is thicker
//! grows or shrinks. A prefab, a block, an egg-shaped stone are made at their size instead: nothing is resampled.
//!
//! **A tint is entries of the palette** ([`write_tints`]): a cell is one byte, its colour its entry's. The tinted entries are copies of the
//! plants' own with another colour, the same matter, so the reductions to the far levels carry them like any other.

use std::sync::Arc;

use rustc_hash::FxHashMap;
use serde_json::Value;
use tp_math::IVec3;
use tp_voxel::{BRICK_CELLS, BrickKey, LookDraft, LookRef, LookSpec, MaterialRef, Palette, SparseVolume, VoxelGenerator};

use crate::error::SceneError;
use crate::format::{
    GeneratorSpec, Prefab, ScatterCollider, ScatterRule, ScatterScale, ScatterSolid, ScatterTint, ScatterTints, ScatteredModels, TerrainSpec, TintSpec,
};
use crate::scatter::{build_rule_generator, rule_design_dims, scatter_mix};

/// The variants of a rule that does not say how many.
pub(crate) const VARIANTS: u32 = 8;
/// The least and the most a plant is scaled by: under half, two cells of a leaf's width are one; over twice, its sheets would open.
pub const SIZES: [f64; 2] = [0.5, 2.0];
/// The tints of a rule at most, and those it has when it does not say.
pub const TINTS_MOST: u32 = 8;
const TINTS: u32 = 3;

/// The size and the tint of a variant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PlantLook {
    pub size: f64,
    pub tint: usize,
}

impl PlantLook {
    const AS_DRAWN: PlantLook = PlantLook { size: 1.0, tint: 0 };
}

/// A variant `(rule, seed)`.
pub(crate) type VariantKey = (usize, i32);

/// What a job reads of a rule's plants, worked out once.
#[derive(Debug, Clone, Default)]
pub(crate) struct RulePlants {
    /// The dims of its drawing at its own size (`None`: it cannot be made).
    drawn: Option<[i32; 3]>,
    /// The dims of its largest plant.
    pub most: Option<[i32; 3]>,
    /// The mean of its plants' sizes, and of the squares of these (the ground they cover).
    pub mean: [f64; 2],
    sizes: Option<[f64; 2]>,
    tints: usize,
    /// Its variants, where they differ by more than their drawing: by seed, the look of each and its dims.
    looks: FxHashMap<i32, (PlantLook, [i32; 3])>,
    /// It is made at its size, not resampled.
    exact: bool,
}

/// What a terrain's scatter rules make, by rule, and the variants that are the same cells: one of them stands for all.
#[derive(Debug, Clone, Default)]
pub(crate) struct Plants {
    pub rules: Vec<RulePlants>,
    same: FxHashMap<VariantKey, VariantKey>,
}

/// The seed of variant `v` of rule `r`.
pub(crate) fn variant_seed(seed: i32, r: usize, v: u32) -> i32 {
    (scatter_mix(&[seed, r as i32 + 1, 1000 + v as i32]) & 0x7fff_ffff) as i32
}

impl Plants {
    pub fn of(spec: &TerrainSpec, seed: i32, palette: &Palette, prefabs: &FxHashMap<String, Prefab>) -> Self {
        let rules = spec.scatter.as_deref().unwrap_or(&[]);
        let mut made: Vec<RulePlants> = Vec::with_capacity(rules.len());
        let mut first: FxHashMap<String, VariantKey> = FxHashMap::default();
        let mut same = FxHashMap::default();
        for (r, rule) in rules.iter().enumerate() {
            let tints = spec.tints.0.get(r).filter(|t| !t.is_empty());
            let one = RulePlants::of(rule, r, seed, tints.map_or(1, Vec::len), palette, prefabs, &spec.models);
            // (a model is the same cells whatever the seed: the variants of a rule, and the rules, that scatter the same one share it)
            if let Some(what) = model_of(rule) {
                for v in 0..rule.variants.unwrap_or(VARIANTS) {
                    let key = (r, variant_seed(seed, r, v));
                    let look = one.look(key.1);
                    let tint = tints.map(|t| &t[look.tint]);
                    let whole = format!("{what}/{}/{tint:?}/{}", look.size, rule.smooth != Some(false));
                    same.insert(key, *first.entry(whole).or_insert(key));
                }
            }
            made.push(one);
        }
        same.retain(|a, b| a != b);
        Self { rules: made, same }
    }

    /// The variant whose cells are those of `key`: itself, or the first of those that are the same.
    #[inline]
    pub fn same(&self, key: VariantKey) -> VariantKey {
        if self.same.is_empty() { key } else { self.same.get(&key).copied().unwrap_or(key) }
    }

    /// The dims of variant `(r, seed)`.
    #[inline]
    pub fn dims(&self, r: usize, seed: i32) -> Option<[i32; 3]> {
        self.rules.get(r)?.dims(seed)
    }
}

/// What a rule that scatters a model makes, in words (`None`: something else, which its seed changes).
fn model_of(rule: &ScatterRule) -> Option<String> {
    let model = |g: &Option<GeneratorSpec>| g.as_ref().filter(|g| g.kind == "model").and_then(|g| serde_json::to_string(&g.params).ok());
    let own = model(&rule.generator)?;
    let fine = match &rule.fine {
        None => String::new(),
        Some(f) => model(&f.generator)?,
    };
    Some(format!("{own}/{fine}/{:?}", rule.dims))
}

/// Whether a rule's object is made at the size asked rather than resampled: a prefab drawn by its shapes, a block or an egg that fills its
/// box. (A generator's prefab, or a tree, keeps its parameters' measures whatever its box.)
fn exact_size(rule: &ScatterRule, prefabs: &FxHashMap<String, Prefab>) -> bool {
    if rule.fine.is_some() {
        return false;
    }
    match (&rule.prefab, &rule.generator) {
        (Some(p), _) => rule.dims.is_none() && matches!(prefabs.get(p), Some(Prefab::Parts(_) | Prefab::Document(_))),
        (None, Some(g)) => matches!(g.kind.as_str(), "solid" | "superellipsoid"),
        (None, None) => false,
    }
}

impl RulePlants {
    fn of(
        rule: &ScatterRule,
        r: usize,
        scene: i32,
        tints: usize,
        palette: &Palette,
        prefabs: &FxHashMap<String, Prefab>,
        models: &ScatteredModels,
    ) -> Self {
        let exact = exact_size(rule, prefabs);
        let dims = |size: f64| rule_design_dims(rule, size, palette, prefabs, models).ok();
        let drawn = dims(1.0);
        let sizes = match rule.scale {
            Some(ScatterScale::Between(s)) => Some(s),
            _ => None,
        };
        let mut one = Self { drawn, most: drawn, mean: [1.0, 1.0], sizes, tints, looks: FxHashMap::default(), exact };
        let (Some(own), true) = (drawn, sizes.is_some() || tints > 1) else { return one };
        let of = |size: f64| if exact { dims(size).unwrap_or(own) } else { resized_dims(own, size) };
        let n = rule.variants.unwrap_or(VARIANTS);
        for v in 0..n {
            let look = one.draw((v as f64 + 0.5) / n as f64, (v as f64 * 0.618_033_988_75 + 0.5).fract());
            one.looks.insert(variant_seed(scene, r, v), (look, of(look.size)));
        }
        if let Some([_, most]) = sizes {
            one.most = Some(of(most));
            let all: Vec<f64> = if n == 0 { vec![one.draw(0.5, 0.5).size] } else { one.looks.values().map(|l| l.0.size).collect() };
            let mean = |f: fn(f64) -> f64| all.iter().map(|&s| f(s)).sum::<f64>() / all.len() as f64;
            one.mean = [mean(|s| s), mean(|s| s * s)];
        }
        one
    }

    /// The look `u` and `t` (0 to 1) draw: a size that far between the two ends, by its logarithm, and a tint.
    fn draw(&self, u: f64, t: f64) -> PlantLook {
        let size = self.sizes.map_or(1.0, |[a, b]| ((a.ln() + (b.ln() - a.ln()) * u).exp() * 1000.0).round() / 1000.0);
        PlantLook { size, tint: ((t * self.tints as f64) as usize).min(self.tints.saturating_sub(1)) }
    }

    /// The size and tint of its variant `seed`: one of those it counts, or the seed's own (`"variants": 0`: each plant its own).
    pub fn look(&self, seed: i32) -> PlantLook {
        if self.sizes.is_none() && self.tints <= 1 {
            return PlantLook::AS_DRAWN;
        }
        self.looks.get(&seed).map_or_else(
            || {
                let h = scatter_mix(&[seed, 0x517e]);
                self.draw(((h & 15) as f64 + 0.5) / 16.0, ((h >> 8) & 255) as f64 / 256.0)
            },
            |l| l.0,
        )
    }

    pub fn dims(&self, seed: i32) -> Option<[i32; 3]> {
        if self.looks.is_empty() && self.sizes.is_none() {
            return self.drawn;
        }
        self.looks.get(&seed).map(|l| l.1).or_else(|| self.drawn.map(|d| resized_dims(d, self.look(seed).size)))
    }

    /// The size its generator is asked for its variant `seed`, and that its cells are then resampled by.
    pub fn made_at(&self, seed: i32) -> (f64, f64) {
        let size = self.look(seed).size;
        if self.exact && self.looks.contains_key(&seed) { (size, 1.0) } else { (1.0, size) }
    }
}

/// The dims of a volume of `dims` at `size` times its own.
pub(crate) fn resized_dims(dims: [i32; 3], size: f64) -> [i32; 3] {
    if size == 1.0 { dims } else { dims.map(|d| ((d as f64 * size).ceil() as i32).max(1)) }
}

/// Volume `v` at `size` times its own ([`SIZES`]): each cell put where it falls; enlarged, the place left between two cells that touched
/// filled with them (by a face, an edge or a corner: a sheet a cell thick has no hole, and stays a cell thick). Where two cells fall on one,
/// the denser matter stays: a branch is not cut by its leaves.
pub fn resized(v: &SparseVolume, size: f64, palette: &Palette) -> SparseVolume {
    if size == 1.0 {
        return v.clone();
    }
    let dims = resized_dims(v.dims.to_array(), size);
    let weight: Vec<f64> = (0..256).map(|m| palette.material(m as u8).map_or(0.0, |e| e.density)).collect();
    // (where the middle of each cell of an axis falls, on an edge the cell before it: the first one stays the first; one past the end, as far
    // as it would)
    let at: [Vec<i32>; 3] = [0, 1, 2].map(|a| (0..v.dims[a] + 2).map(|x| ((x as f64 + 0.5) * size).ceil() as i32 - 1).collect());
    let gap = |a: usize, x: i32| x >= 0 && at[a][x as usize + 1] - at[a][x as usize] > 1;
    let mut out = Cells { bricks: FxHashMap::default(), weight: &weight };
    // (the cells that come after a cell among the 26 about it: each pair looked at once)
    let after: Vec<[i32; 3]> = (0..27).map(|i| [i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1]).filter(|d| (d[2], d[1], d[0]) > (0, 0, 0)).collect();
    let mut keys: Vec<BrickKey> = v.bricks.keys().chain(v.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, _)| k)).copied().collect();
    keys.sort_unstable_by_key(|k| k.0);
    for key in keys {
        let o = key.coords().map(|c| c as i32 * 16);
        let (cells, one) = (v.bricks.get(&key).map(|b| &*b.cells), v.uniform_at(key));
        let here = |p: [i32; 3]| cells.map_or(one, |c| c[(p[0] + 16 * p[1] + 256 * p[2]) as usize]);
        for i in 0..BRICK_CELLS as i32 {
            let l = [i & 15, (i >> 4) & 15, i >> 8];
            let m = here(l);
            let c = [0, 1, 2].map(|a| o[a] + l[a]);
            if m == 0 || (0..3).any(|a| c[a] >= v.dims[a]) {
                continue;
            }
            let p = [0, 1, 2].map(|a| at[a][c[a] as usize]);
            out.put(p, m);
            if size < 1.0 {
                continue;
            }
            let (next, before) = ([0, 1, 2].map(|a| gap(a, c[a])), [0, 1, 2].map(|a| gap(a, c[a] - 1)));
            if !next.iter().chain(&before).any(|&g| g) {
                continue;
            }
            for d in &after {
                let (mut q, mut between) = (p, false);
                for a in 0..3 {
                    if (d[a] > 0 && next[a]) || (d[a] < 0 && before[a]) {
                        (q[a], between) = (p[a] + d[a], true);
                    }
                }
                if !between {
                    continue;
                }
                let n = [0, 1, 2].map(|a| l[a] + d[a]);
                let other = if n.iter().all(|&i| (0..16).contains(&i)) { here(n) } else { v.get(o[0] + n[0], o[1] + n[1], o[2] + n[2]) };
                if other != 0 {
                    out.put(q, if weight[other as usize] > weight[m as usize] { other } else { m });
                }
            }
        }
    }
    out.volume(IVec3::from_array(dims))
}

/// Cells being written by bricks, the denser matter kept where two fall.
struct Cells<'a> {
    bricks: FxHashMap<BrickKey, Box<[u8; BRICK_CELLS]>>,
    weight: &'a [f64],
}

impl Cells<'_> {
    #[inline]
    fn put(&mut self, p: [i32; 3], m: u8) {
        let key = BrickKey::new((p[0] >> 4) as u32, (p[1] >> 4) as u32, (p[2] >> 4) as u32);
        let b = self.bricks.entry(key).or_insert_with(|| Box::new([0; BRICK_CELLS]));
        let c = &mut b[((p[0] & 15) + 16 * (p[1] & 15) + 256 * (p[2] & 15)) as usize];
        if *c == 0 || self.weight[m as usize] > self.weight[*c as usize] {
            *c = m;
        }
    }

    fn volume(self, dims: IVec3) -> SparseVolume {
        let mut out = SparseVolume::new(dims);
        let mut list: Vec<_> = self.bricks.into_iter().collect();
        list.sort_unstable_by_key(|(k, _)| k.0);
        for (key, cells) in list {
            out.replace_brick_cells(key, cells, None);
        }
        as_made(out)
    }
}

/// A volume written here as its generator would have made it: no brick of it edited.
fn as_made(mut v: SparseVolume) -> SparseVolume {
    v.revision = 1;
    v.dirty.clear();
    v
}

/// Volume `v` with the entries of `pairs` changed for their tinted ones.
pub fn retinted(v: &mut SparseVolume, pairs: &[(u8, u8)]) {
    if pairs.is_empty() {
        return;
    }
    let mut map: [u8; 256] = std::array::from_fn(|i| i as u8);
    for &(from, to) in pairs {
        map[from as usize] = to;
    }
    for b in v.bricks.values_mut() {
        for c in b.cells.iter_mut() {
            *c = map[*c as usize];
        }
    }
    for m in v.uniform.values_mut() {
        *m = map[*m as usize];
    }
}

/// Volume `v` without its cells of the entries `gone` tells.
pub(crate) fn without(v: &SparseVolume, gone: impl Fn(u8) -> bool) -> SparseVolume {
    let mut out = SparseVolume::new(v.dims);
    for (&key, b) in &v.bricks {
        let mut cells = b.cells.to_box();
        let mut left = false;
        for c in cells.iter_mut() {
            if *c != 0 && gone(*c) {
                *c = 0;
            }
            left |= *c != 0;
        }
        if left {
            out.replace_brick_cells(key, cells, None);
        }
    }
    for (&key, &u) in &v.uniform {
        if u != 0 && !gone(u) {
            out.replace_brick_uniform(key, u);
        }
    }
    out
}

// ============================================================================
// What stops what meets a plant
// ============================================================================

/// What of an object stops what meets it: a walker, a body, a wheel, a sight ray.
#[derive(Debug, Clone, Default)]
pub enum Contact {
    /// Its cells.
    #[default]
    Cells,
    /// Nothing: one goes through it.
    Nothing,
    /// These cells, in its frame: its own without those one goes through, or the shape that stands for them.
    Shape(Arc<SparseVolume>),
}

/// What a rule says of its plants' contacts (`solid`, `collider`).
#[derive(Debug, Clone)]
pub struct ContactRule {
    what: Touched,
    /// How deep its plants stand in the ground (voxels).
    sink: f64,
    /// The entries a body goes through anyway (leaves), by entry.
    light: Vec<bool>,
}

#[derive(Debug, Clone)]
enum Touched {
    Nothing,
    /// All but these entries.
    Except(Vec<bool>),
    /// An upright cylinder at the foot of the trunk: its radius and its height over the ground (voxels).
    Cylinder([f64; 2]),
}

impl ContactRule {
    /// A rule's, `None` when its plants' cells are their contacts. (`tints`: its tinted entries, each as its own entry.)
    pub fn of(rule: &ScatterRule, palette: &Palette, tints: &[Vec<(u8, u8)>]) -> Option<Self> {
        let what = match (&rule.solid, &rule.collider) {
            (_, Some(ScatterCollider::Named(_))) | (Some(ScatterSolid::All(false)), _) => Touched::Nothing,
            (_, Some(ScatterCollider::Cylinder(c))) => Touched::Cylinder(c.cylinder.map(|v| v * 100.0)),
            (Some(ScatterSolid::Except(e)), _) => {
                let named = |m: u8| palette.material(m).is_some_and(|x| e.except.contains(&x.id));
                let mut through: Vec<bool> = (0..=255u8).map(|m| m != 0 && (named(m) || named(palette.matter_of(m)))).collect();
                for &(from, to) in tints.iter().flatten() {
                    through[to as usize] = through[from as usize];
                }
                Touched::Except(through)
            }
            _ => return None,
        };
        let light = palette.cover_entries().map(|c| c != 0).to_vec();
        Some(Self { what, sink: (rule.sink.unwrap_or(0.0) * 100.0).max(0.0), light })
    }

    /// Nothing of its plants stops anything.
    pub fn nothing(&self) -> bool {
        matches!(self.what, Touched::Nothing)
    }

    /// The contacts of a plant as it grew (`v` its cells), `size` times its drawing.
    pub fn of_plant(&self, v: &SparseVolume, size: f64) -> Contact {
        match &self.what {
            Touched::Cylinder([radius, height]) => Contact::Shape(Arc::new(self.trunk(v, radius * size, height * size))),
            _ => self.of_written(v),
        }
    }

    /// The contacts of one that was cut, dug or blasted: no shape says what is left of it, its cells do.
    pub fn of_written(&self, v: &SparseVolume) -> Contact {
        match &self.what {
            Touched::Nothing => Contact::Nothing,
            Touched::Cylinder(_) => Contact::Cells,
            Touched::Except(through) => {
                let left = without(v, |m| through[m as usize]);
                if left.solid_count == 0 { Contact::Nothing } else { Contact::Shape(Arc::new(left)) }
            }
        }
    }

    /// The cylinder that stands for plant `v`: about the middle of what is heavy in it from 10 to 40 cm over the ground, within 60 cm of its
    /// own middle (a branch that comes down so low does so farther out), of the matter most of that is.
    fn trunk(&self, v: &SparseVolume, radius: f64, height: f64) -> SparseVolume {
        let ground = self.sink as i32;
        let middle = v.dims / 2;
        let (mut n, mut x, mut z) = (0.0, 0.0, 0.0);
        let mut counts = [0u32; 256];
        for reach in [60, v.dims.max_element()] {
            for cz in (middle.z - reach).max(0)..(middle.z + reach).min(v.dims.z) {
                for cx in (middle.x - reach).max(0)..(middle.x + reach).min(v.dims.x) {
                    for y in (ground + 10..(ground + 40).min(v.dims.y)).step_by(5) {
                        let m = v.get(cx, y, cz);
                        if m != 0 && !self.light[m as usize] {
                            (n, x, z) = (n + 1.0, x + cx as f64 + 0.5, z + cz as f64 + 0.5);
                            counts[m as usize] += 1;
                        }
                    }
                }
            }
            if n > 0.0 {
                break;
            }
        }
        // (nothing of it that high: a low plant, about its middle, of the first matter it has)
        let (axis, matter) = if n > 0.0 {
            ([x / n, z / n], (1..256).rev().max_by_key(|&m| counts[m]).unwrap_or(1) as u8)
        } else {
            let any = v.bricks.values().flat_map(|b| b.cells.iter()).chain(v.uniform.values()).copied().filter(|&m| m != 0).min();
            ([v.dims.x as f64 * 0.5, v.dims.z as f64 * 0.5], any.unwrap_or(1))
        };
        let top = ((ground as f64 + height).round() as i32).min(v.dims.y);
        SparseVolume::from_generator(v.dims, &Cylinder { axis, radius, top, matter }, None)
    }
}

/// An upright cylinder from the bottom of its box.
struct Cylinder {
    axis: [f64; 2],
    radius: f64,
    top: i32,
    matter: u8,
}

impl VoxelGenerator for Cylinder {
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let (dx, dz) = (x as f64 + 0.5 - self.axis[0], z as f64 + 0.5 - self.axis[1]);
        if y >= 0 && y < self.top && dx * dx + dz * dz <= self.radius * self.radius { self.matter } else { 0 }
    }

    fn classify(&self, lo: IVec3, hi: IVec3) -> i16 {
        let r = self.radius + 1.0;
        let out = |a: i32, b: i32, c: f64| (b as f64) < c - r || a as f64 > c + r;
        if lo.y >= self.top || out(lo.x, hi.x, self.axis[0]) || out(lo.z, hi.z, self.axis[1]) { 0 } else { -1 }
    }

    fn fill(&self, lo: IVec3, hi: IVec3, cells: &mut [u8; BRICK_CELLS]) -> u32 {
        let mut n = 0;
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    let m = self.at(x, y, z);
                    if m != 0 {
                        cells[((x & 15) + 16 * (y & 15) + 256 * (z & 15)) as usize] = m;
                        n += 1;
                    }
                }
            }
        }
        n
    }
}

// ============================================================================
// The scene's rules: checked, their tints written
// ============================================================================

/// What is wrong with a rule's `scale`, `tint`, `solid`, `collider`, `align` or `densityZone` (the names of zones and matters apart).
pub(crate) fn check_plants(rule: &ScatterRule) -> Result<(), String> {
    let several = matches!(rule.scale, Some(ScatterScale::Between([a, b])) if a < b) || rule.tint.is_some();
    if several && rule.variants == Some(1) {
        return Err("scale and tint: each variant draws its own, \"variants\" must be 2 or more (8 when it is left out)".into());
    }
    if several && rule.variants.is_some_and(|n| n > 64) {
        return Err("scale and tint: at most 64 variants (each is a plant of its own in memory)".into());
    }
    match rule.scale {
        Some(ScatterScale::Of(s)) if !(s.is_finite() && s > 0.0) => return Err("scale: a number over 0 required".into()),
        Some(ScatterScale::Between([a, b])) if !(a >= SIZES[0] && b >= a && b <= SIZES[1]) => {
            return Err(format!("scale: [least, most] required, in {}..={}", SIZES[0], SIZES[1]));
        }
        _ => {}
    }
    if let Some(t) = &rule.tint {
        let TintSpec { from, to, steps, .. } = tint_spec(t)?;
        if !from.iter().chain(&to).all(|v| *v > 0.0 && *v <= 4.0) {
            return Err("tint: from and to multiply a colour, three numbers in (0, 4] each".into());
        }
        if !(2..=TINTS_MOST).contains(&steps.unwrap_or(TINTS)) {
            return Err(format!("tint: steps must be in 2..={TINTS_MOST}"));
        }
    }
    if rule.sway.is_some_and(|s| !(0.0..=4.0).contains(&s)) {
        return Err("sway multiplies its leaves' own, in 0..=4".into());
    }
    if rule.collider.is_some() && rule.solid.is_some() {
        return Err("solid and collider are mutually exclusive (a collider stands for the whole plant)".into());
    }
    if let Some(ScatterCollider::Cylinder(c)) = &rule.collider {
        let [r, h] = c.cylinder;
        if !(r > 0.0 && r <= 5.0 && h > 0.0 && h <= 40.0) {
            return Err("collider: cylinder is [radius, height] in metres, in (0, 5] and (0, 40]".into());
        }
    }
    if matches!(&rule.solid, Some(ScatterSolid::Except(e)) if e.except.is_empty()) {
        return Err("solid: except must name a matter or an entry at least".into());
    }
    if rule.align.is_some_and(|a| !(0.0..=1.0).contains(&a)) {
        return Err("align must be in 0..=1".into());
    }
    if rule.density_zone.as_ref().and_then(|d| d.share).is_some_and(|s| !s.iter().all(|s| (0.0..=1.0).contains(s))) {
        return Err("densityZone: share is [where its weight is nothing, where it is whole], each in 0..=1".into());
    }
    Ok(())
}

fn tint_spec(t: &ScatterTint) -> Result<TintSpec, String> {
    match t {
        ScatterTint::Shade(s) if *s > 0.0 && *s < 1.0 => Ok(TintSpec { from: [1.0 - s; 3], to: [1.0 + s; 3], steps: None, of: None }),
        ScatterTint::Shade(_) => Err("tint: a number in (0, 1) required".into()),
        ScatterTint::Between(t) => Ok(t.clone()),
    }
}

/// Write the tinted entries of a terrain's scatter rules at the end of the palette, the scene's own entries staying where they are: for
/// each tint, a copy of each entry it changes, shared by the rules that ask for the same. A rule's `sway` is written so too: copies of its leaves' entries.
pub(crate) fn write_tints(spec: &mut TerrainSpec, seed: i32, palette: &mut Palette, prefabs: &FxHashMap<String, Prefab>) -> Result<(), SceneError> {
    let rules = spec.scatter.as_deref().unwrap_or(&[]);
    let sways = |r: &ScatterRule| r.sway.filter(|s| *s != 1.0);
    if rules.iter().all(|r| r.tint.is_none() && sways(r).is_none()) {
        return Ok(());
    }
    let mut all: Vec<Vec<Vec<(u8, u8)>>> = Vec::with_capacity(rules.len());
    for (i, rule) in rules.iter().enumerate() {
        if rule.tint.is_none() && sways(rule).is_none() {
            all.push(Vec::new());
            continue;
        }
        let name = rule.id.clone().unwrap_or_else(|| i.to_string());
        let fail = |e: String| SceneError::validation(format!("terrain '{}', scatter[{name}]: {e}", spec.id));
        check_plants(rule).map_err(fail)?;
        let mut steps: Vec<Vec<(u8, u8)>> = Vec::new();
        if let Some(t) = &rule.tint {
            let t = tint_spec(t).map_err(fail)?;
            let entries = tinted_entries(rule, &t, seed, palette, prefabs, &spec.models).map_err(|e| fail(format!("tint: {e}")))?;
            let n = t.steps.unwrap_or(TINTS);
            for k in 0..n {
                let f = k as f64 / (n - 1) as f64;
                let by = [0, 1, 2].map(|a| ((t.from[a] + (t.to[a] - t.from[a]) * f) * 1000.0).round() / 1000.0);
                let mut pairs = Vec::new();
                for &entry in entries.iter().filter(|_| by != [1.0; 3]) {
                    let to = tinted(palette, entry, by).map_err(|e| {
                        fail(format!("tint: {e}. Each tint of each matter is an entry of the palette, 255 in all: give it fewer \"steps\" or \"of\" fewer matters"))
                    })?;
                    pairs.push((entry, to));
                }
                steps.push(pairs);
            }
        }
        if let Some(by) = sways(rule) {
            let (made, dims) = build_rule_generator(rule, seed, false, 1.0, palette, prefabs, &spec.models).map_err(|e| fail(format!("sway: {e}")))?;
            // (near the eye a generated tree's crown is fronds, which have a movement of their own)
            let crown = made.crown();
            let leaves: Vec<u8> = made_of(&made, dims).into_iter().filter(|m| Some(*m) != crown).collect();
            if steps.is_empty() {
                steps.push(Vec::new());
            }
            for pairs in &mut steps {
                for &entry in &leaves {
                    let at = pairs.iter().position(|p| p.0 == entry);
                    let to = swaying(palette, at.map_or(entry, |k| pairs[k].1), by).map_err(|e| {
                        fail(format!("sway: {e}. Each matter of leaves it changes is an entry of the palette more, 255 in all"))
                    })?;
                    match at {
                        Some(k) => pairs[k].1 = to,
                        None if to != entry => pairs.push((entry, to)),
                        None => {}
                    }
                }
            }
        }
        all.push(steps);
    }
    spec.tints = ScatterTints(Arc::new(all));
    Ok(())
}

/// The entries a rule's tint changes: those it names, or all its plants are made of.
fn tinted_entries(
    rule: &ScatterRule,
    t: &TintSpec,
    seed: i32,
    palette: &Palette,
    prefabs: &FxHashMap<String, Prefab>,
    models: &ScatteredModels,
) -> Result<Vec<u8>, SceneError> {
    let (made, dims) = build_rule_generator(rule, seed, false, 1.0, palette, prefabs, models)?;
    let crown = made.crown();
    let mut found: Vec<u8> = match &t.of {
        Some(of) if of.is_empty() => return Err(SceneError::validation("of must name a matter or an entry at least")),
        Some(of) => of.iter().map(|id| palette.material_index(MaterialRef::Id(id)).map_err(SceneError::from)).collect::<Result<_, _>>()?,
        None if crown.is_some() => {
            return Err(SceneError::validation("a generated tree's needs \"of\", the matters of its wood (its crown is fronds near the eye, of their own colour)"));
        }
        None => made_of(&made, dims),
    };
    if crown.is_some_and(|c| found.contains(&c)) {
        return Err(SceneError::validation("a generated tree's crown cannot be: near the eye it is fronds, of their own colour (environment.foliage); a model's can"));
    }
    found.sort_unstable();
    found.dedup();
    Ok(found)
}

/// The entries a plant is made of.
fn made_of(made: &crate::procedural::BuiltGenerator, dims: [i32; 3]) -> Vec<u8> {
    let v = SparseVolume::from_generator(IVec3::from_array(dims), made, None);
    let mut there = [false; 256];
    v.bricks.values().flat_map(|b| b.cells.iter()).chain(v.uniform.values()).for_each(|&m| there[m as usize] = true);
    (1..=255u8).filter(|&m| there[m as usize]).collect()
}

/// Entry `entry` with its colours multiplied by `by`: the one there is, or one more.
fn tinted(palette: &mut Palette, entry: u8, by: [f64; 3]) -> Result<u8, tp_voxel::PaletteError> {
    let times = |c: [f64; 3]| [0, 1, 2].map(|a| (c[a] * by[a]).clamp(0.0, 1.0));
    copied(palette, entry, format!("~{},{},{}", by[0], by[1], by[2]), |d| {
        d.color = times(d.color);
        for layer in d.layers.iter_mut().flatten() {
            (layer.color, layer.low) = (layer.color.map(times), layer.low.map(times));
        }
    })
}

/// Entry `entry` with its look's sway multiplied by `by`: itself when it has none or it does not change.
fn swaying(palette: &mut Palette, entry: u8, by: f64) -> Result<u8, tp_voxel::PaletteError> {
    let own = palette.look(palette.look_of(entry)).and_then(|l| l.sway).unwrap_or(0.0);
    let sway = ((own * by).min(1.0) * 1000.0).round() / 1000.0;
    if own <= 0.0 || sway == own {
        return Ok(entry);
    }
    copied(palette, entry, format!("~sway{sway}"), |d| d.sway = Some(sway))
}

/// A copy of entry `entry`, its look changed, its id with `mark` after it: the one there is, or one more.
fn copied(palette: &mut Palette, entry: u8, mark: String, change: impl FnOnce(&mut LookDraft)) -> Result<u8, tp_voxel::PaletteError> {
    let look = palette.look(palette.look_of(entry)).cloned().ok_or_else(|| tp_voxel::PaletteError::UnknownLook(entry.to_string()))?;
    let id = format!("{}{mark}", palette.material(entry).map_or("", |m| m.id.as_str()));
    // (the look another rule made, of the same id: the same one)
    let there = palette.look_index_ref(LookRef::Id(&id)).ok();
    let mut draft = LookDraft {
        id: Some(id.clone()),
        name: look.name,
        color: look.color,
        smooth: look.smooth,
        roughness: look.roughness,
        metallic: look.metallic,
        opacity: look.opacity,
        tint: look.tint,
        emission: look.emission,
        intensity: look.intensity,
        variation: look.variation,
        sway: look.sway,
        outline: look.outline,
        blend: look.blend,
        layers: look.layers,
        surface: look.surface,
        translucency: look.translucency,
        wear: look.wear,
        grain: look.grain,
        cut: look.cut,
    };
    change(&mut draft);
    palette.define_paint(MaterialRef::Index(entry), there.map_or(LookSpec::Inline(draft), LookSpec::Index), Some(&id))
}

/// The share of a rule's density kept where its zone's weight is `w` of 255.
pub(crate) fn density_share(share: Option<[f64; 2]>, w: u8) -> f64 {
    let [none, whole] = share.unwrap_or([0.0, 1.0]);
    none + (whole - none) * w as f64 / 255.0
}

/// The parameters of the generator of prefab `name`: its rule's own `scale`, or the size of one of its plants.
pub(crate) fn prefab_params(name: &str, scale: Option<ScatterScale>, size: f64) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    m.insert("name".into(), Value::String(name.into()));
    let s = match scale {
        Some(ScatterScale::Of(s)) => Some(s),
        _ => (size != 1.0).then_some(size),
    };
    if let Some(s) = s {
        m.insert("scale".into(), Value::from(s));
    }
    m
}
