//! The fresh water a game gives its land besides the scene's (`LoadedScene::give_fresh_water`): rivers and lakes that stand where they are told, seen as
//! far as the land is and swum in, never stepped. For a relief made of tiles as it is read (`GivenRelief`), whose generator knows its water whole.

use std::sync::Arc;

use rustc_hash::FxHashMap;

use crate::error::SceneError;
use crate::map_tiles::{GivenRelief, ReliefTile, TILE_NODES, TileAt, ZONE_SIDE, ZONE_STRIDE};

/// Rivers and lakes, in the world's metres.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FreshWater {
    pub rivers: Vec<River>,
    pub lakes: Vec<Lake>,
}

/// A river: x, z, its water's level and half its width at each of its points, upstream first; straight from one to the next, its level and its width too. Its
/// water ends at that width, or before, where the ground stands over it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct River {
    pub points: Vec<[f64; 4]>,
}

/// A lake, or a pool: the line round it (x, z) and its water's level. Its water ends at that line, or before, where the ground stands over it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Lake {
    pub contour: Vec<[f64; 2]>,
    pub level: f64,
}

/// The points of rivers given at most, and of a lake's line.
pub const RIVER_POINTS: usize = 65_536;
pub const LAKE_POINTS: usize = 4096;

impl FreshWater {
    /// What is wrong with it, told by its place in the lists.
    pub fn check(&self) -> Result<(), SceneError> {
        let wrong = |what: String| Err(SceneError::validation(format!("fresh water: {what}")));
        for (i, r) in self.rivers.iter().enumerate() {
            if r.points.len() < 2 {
                return wrong(format!("river {i}: two points at least expected"));
            }
            if let Some(p) = r.points.iter().find(|p| p.iter().any(|v| !v.is_finite()) || !(0.05..=5000.0).contains(&p[3])) {
                return wrong(format!("river {i}: {p:?}: x, z, a level and half a width of 0.05 to 5000 m expected"));
            }
        }
        if self.rivers.iter().map(|r| r.points.len()).sum::<usize>() > RIVER_POINTS {
            return wrong(format!("{RIVER_POINTS} points of rivers at most"));
        }
        for (i, l) in self.lakes.iter().enumerate() {
            if !(3..=LAKE_POINTS).contains(&l.contour.len()) || !l.level.is_finite() || l.contour.iter().flatten().any(|v| !v.is_finite()) {
                return wrong(format!("lake {i}: a level and 3 to {LAKE_POINTS} points round it expected"));
            }
        }
        Ok(())
    }
}

impl Lake {
    /// Whether `(x, z)` is within its line.
    pub fn holds(&self, x: f64, z: f64) -> bool {
        let n = self.contour.len();
        (0..n).fold(false, |within, i| {
            let ([ax, az], [bx, bz]) = (self.contour[i], self.contour[(i + 1) % n]);
            within ^ ((az > z) != (bz > z) && x < ax + (z - az) / (bz - az) * (bx - ax))
        })
    }

    /// Where the line `z` goes through it: from x to x, each time.
    pub fn across(&self, z: f64) -> Vec<[f64; 2]> {
        let n = self.contour.len();
        let mut at: Vec<f64> = (0..n)
            .filter_map(|i| {
                let ([ax, az], [bx, bz]) = (self.contour[i], self.contour[(i + 1) % n]);
                ((az > z) != (bz > z)).then(|| ax + (z - az) / (bz - az) * (bx - ax))
            })
            .collect();
        at.sort_by(f64::total_cmp);
        at.chunks_exact(2).map(|p| [p[0], p[1]]).collect()
    }

    /// Its box: the least and the most x, z.
    pub fn bounds(&self) -> [[f64; 2]; 2] {
        let fold = |f: fn(f64, f64) -> f64, from: f64| [0, 1].map(|a| self.contour.iter().map(|p| p[a]).fold(from, f));
        [fold(f64::min, f64::INFINITY), fold(f64::max, f64::NEG_INFINITY)]
    }
}

/// Where the fresh water of a land stands: its rivers, a segment each, and its lakes, found by squares.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WaterMap {
    /// x, z, level and half width at one end; x, z, level and half width at the other (0: the scene's, as wide all along, drawn and felt over its bed alone);
    /// the directions of the segments before and after it.
    segs: Vec<[f64; 12]>,
    lakes: Vec<Lake>,
    /// The segments, then the lakes, by the squares they meet.
    squares: FxHashMap<(i32, i32), Vec<u32>>,
}

/// The side of the squares the rivers and the lakes are found by (m).
const SQUARE: f64 = 64.0;
impl WaterMap {
    /// Of these segments and what a game gave; `None` without any.
    pub fn new(mut segs: Vec<[f64; 12]>, fresh: Option<&FreshWater>) -> Option<Self> {
        for r in fresh.iter().flat_map(|f| &f.rivers) {
            let p = &r.points;
            let dir = |a: &[f64; 4], b: &[f64; 4]| {
                let l = tp_math::hypot2(b[0] - a[0], b[1] - a[1]);
                if l > 0.0 { [(b[0] - a[0]) / l, (b[1] - a[1]) / l] } else { [0.0, 0.0] }
            };
            for k in 1..p.len() {
                let (a, b) = (p[k - 1], p[k]);
                let prev = if k > 1 { dir(&p[k - 2], &a) } else { [0.0; 2] };
                let next = if k + 1 < p.len() { dir(&b, &p[k + 1]) } else { [0.0; 2] };
                segs.push([a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], prev[0], prev[1], next[0], next[1]]);
            }
        }
        let lakes = fresh.map_or_else(Vec::new, |f| f.lakes.clone());
        if segs.is_empty() && lakes.is_empty() {
            return None;
        }
        let mut squares: FxHashMap<(i32, i32), Vec<u32>> = FxHashMap::default();
        let boxes = segs.iter().map(|s| {
            let w = s[3].max(s[7]);
            [[s[0].min(s[4]) - w, s[1].min(s[5]) - w], [s[0].max(s[4]) + w, s[1].max(s[5]) + w]]
        });
        for (i, [lo, hi]) in boxes.chain(lakes.iter().map(Lake::bounds)).enumerate() {
            for x in square(lo[0])..=square(hi[0]) {
                for z in square(lo[1])..=square(hi[1]) {
                    squares.entry((x, z)).or_default().push(i as u32);
                }
            }
        }
        Some(Self { segs, lakes, squares })
    }

    pub fn segs(&self) -> &[[f64; 12]] {
        &self.segs
    }

    pub fn lakes(&self) -> &[Lake] {
        &self.lakes
    }

    /// Whether some of it may be between `lo` and `hi` (m).
    pub fn meets(&self, lo: [f64; 2], hi: [f64; 2]) -> bool {
        let (a, b) = (lo.map(square), hi.map(square));
        if (b[0] - a[0] + 1) as usize * (b[1] - a[1] + 1) as usize > self.squares.len() {
            return self.squares.keys().any(|&(x, z)| (a[0]..=b[0]).contains(&x) && (a[1]..=b[1]).contains(&z));
        }
        (a[0]..=b[0]).any(|x| (a[1]..=b[1]).any(|z| self.squares.contains_key(&(x, z))))
    }

    /// The surface over world `(x, z)` (m), the lowest where rivers meet, and whether the game gave it; `None` off them.
    pub fn over(&self, x: f64, z: f64) -> Option<(f64, bool)> {
        let mut low: Option<(f64, bool)> = None;
        let mut lower = |y: f64, given: bool| {
            if low.is_none_or(|l| y < l.0) {
                low = Some((y, given));
            }
        };
        for &i in self.squares.get(&(square(x), square(z)))? {
            let Some(s) = self.segs.get(i as usize) else {
                let l = &self.lakes[i as usize - self.segs.len()];
                if l.holds(x, z) {
                    lower(l.level, true);
                }
                continue;
            };
            let (dx, dz) = (s[4] - s[0], s[5] - s[1]);
            let l2 = dx * dx + dz * dz;
            let mut t = if l2 > 0.0 { ((x - s[0]) * dx + (z - s[1]) * dz) / l2 } else { 0.0 };
            if t < 0.0 {
                if (x - s[0]) * s[8] + (z - s[1]) * s[9] < 0.0 {
                    continue;
                }
                t = 0.0;
            } else if t > 1.0 {
                if (x - s[4]) * s[10] + (z - s[5]) * s[11] > 0.0 {
                    continue;
                }
                t = 1.0;
            }
            let half = if s[7] > 0.0 { s[3] + t * (s[7] - s[3]) } else { s[3] };
            if tp_math::hypot2(x - s[0] - t * dx, z - s[1] - t * dz) <= half {
                lower(s[2] + t * (s[6] - s[2]), s[7] > 0.0);
            }
        }
        low
    }
}

fn square(v: f64) -> i32 {
    (v / SQUARE).floor() as i32
}

/// The zone a given relief has where the fresh water stands, for what is drawn from afar (`TerrainChunkJob::canopy_rules`).
pub(crate) const WATER_ZONE: &str = "(fresh water)";

/// A given relief with the land's fresh water as one more zone: the share of water about each of its nodes.
pub(crate) struct Watered {
    pub land: Arc<dyn GivenRelief>,
    water: Arc<WaterMap>,
    /// The terrain's origin (m), its relief told in voxels from there.
    origin: [f64; 2],
    zones: Vec<String>,
    print: u64,
}

impl Watered {
    pub(crate) fn new(land: Arc<dyn GivenRelief>, water: Arc<WaterMap>, origin: [f64; 2]) -> Self {
        use std::hash::{Hash, Hasher};
        let mut h = rustc_hash::FxHasher::default();
        land.print().hash(&mut h);
        for v in water.segs.iter().flatten().chain(water.lakes.iter().flat_map(|l| l.contour.iter().flatten().chain([&l.level]))) {
            v.to_bits().hash(&mut h);
        }
        let zones = land.zones().iter().cloned().chain([WATER_ZONE.to_string()]).collect();
        Self { land, water, origin, zones, print: h.finish() }
    }
}

impl GivenRelief for Watered {
    fn print(&self) -> u64 {
        self.print
    }
    fn step(&self) -> i32 {
        self.land.step()
    }
    fn extent(&self) -> [[i32; 2]; 2] {
        self.land.extent()
    }
    fn zones(&self) -> &[String] {
        &self.zones
    }
    fn tile(&self, at: TileAt, out: &mut ReliefTile) {
        self.land.tile(at, out);
        let (from, n) = (self.land.extent()[0], ZONE_SIDE as i32);
        let step = f64::from(ZONE_STRIDE) * f64::from(self.land.step()) * f64::from(1u32 << at.level) * 0.01;
        let first = [0, 1].map(|a| self.origin[a] + f64::from(from[a]) * 0.01 + f64::from([at.x, at.z][a]) * f64::from(TILE_NODES / ZONE_STRIDE) * step);
        let last = first.map(|v| v + f64::from(n - 1) * step);
        if !self.water.meets(first.map(|v| v - step), last.map(|v| v + step)) {
            return;
        }
        // (four by four looks about each node, as far as halfway to the next ones)
        let looks = [-0.375, -0.125, 0.125, 0.375];
        let share = |k: i32| {
            let [x, z] = [first[0] + f64::from(k % n) * step, first[1] + f64::from(k / n) * step];
            let wet = looks.iter().flat_map(|u| looks.iter().map(move |v| (u, v))).filter(|(u, v)| self.water.over(x + *u * step, z + *v * step).is_some()).count();
            (wet * 255 / 16) as u8
        };
        let w: Vec<u8> = (0..n * n).map(share).collect();
        if w.iter().any(|&v| v > 0) {
            out.zones.push(((self.zones.len() - 1) as u8, w));
        }
    }
}

impl crate::LoadedScene {
    /// The fresh water of its land, given by the game (in `Game::scene_loaded`: the same on every machine), in place of what was given before.
    pub fn give_fresh_water(&mut self, water: FreshWater) -> Result<(), SceneError> {
        water.check()?;
        if let Some(t) = self.description.terrain.as_mut() {
            t.water = WaterMap::new(Vec::new(), Some(&water)).map(Arc::new);
            if let Some(land) = t.land.clone() {
                t.give_relief(land.0)?;
            }
        }
        self.description.fresh_water = Some(Arc::new(water));
        Ok(())
    }
}
