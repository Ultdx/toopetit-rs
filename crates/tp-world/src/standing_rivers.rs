//! The rivers of a relief whose water the scene does not give (the port's: a multi-kilometre river down to its sea, `test-landscape`'s,
//! was a dry bed of gravel): a surface standing over their beds, drawn by the renderer and felt by bodies, never stepped. A scene that
//! gives its rivers' water (springs, rivers filled, lakes) or whose beds carry lava keeps the world's own. Off unless it is asked for
//! ([`VoxelWorld::stand_rivers`]: `tp-app`, the GPU bench).
//!
//! So too the rivers and the lakes a game gives its land (`LoadedScene::give_fresh_water`), as wide and as deep as it says.

use rustc_hash::FxHashMap;
use tp_scene::{Lake, LoadedScene};

use crate::water_world::surface_at;
use crate::world::VoxelWorld;

/// The water's depth over a bed (m).
const DEPTH: f64 = 0.5;
/// The water's columns a river is held through beside a dig: one in three each way.
const HELD: i32 = 3;

/// The side of the squares the rivers and the lakes are found by (m).
const SQUARE: f64 = 64.0;
/// The strips a lake is drawn in: how many at most, how wide at least, and how much wider than that for none to show between two (m).
const STRIPS: f64 = 512.0;
const STRIP: f64 = 1.0;
const OVER: f64 = 0.02;

/// Standing rivers: a segment each, in world metres.
#[derive(Debug, Clone, Default)]
pub struct StandingRivers {
    /// x, z, level and half width at one end; x, z, level and half width at the other (0: the scene's, as wide all along, drawn and felt over its bed alone);
    /// the directions of the segments before and after it.
    segs: Vec<[f64; 12]>,
    lakes: Vec<Lake>,
    /// The segments, then the lakes, by the squares they meet.
    squares: FxHashMap<(i32, i32), Vec<u32>>,
}

impl StandingRivers {
    /// The scene's, but for one that gives their water, and the game's; `None` without any.
    pub fn of(loaded: &LoadedScene, origin: glam::DVec3) -> Option<Self> {
        let mut segs = Self::of_scene(loaded, origin).unwrap_or_default();
        let fresh = loaded.description.fresh_water.as_deref();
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
            let at = |v: f64| (v / SQUARE).floor() as i32;
            for x in at(lo[0])..=at(hi[0]) {
                for z in at(lo[1])..=at(hi[1]) {
                    squares.entry((x, z)).or_default().push(i as u32);
                }
            }
        }
        Some(Self { segs, lakes, squares })
    }

    /// The segments of the scene's own rivers, `None` when it has none or gives their water.
    fn of_scene(loaded: &LoadedScene, origin: glam::DVec3) -> Option<Vec<[f64; 12]>> {
        let w = loaded.description.water.as_ref()?;
        let given = w.sources.as_ref().is_some_and(|l| !l.is_empty())
            || w.lakes.as_ref().is_some_and(|l| !l.is_empty())
            || w.rivers.is_some()
            || w.lava.is_some();
        if given || w.sea.is_none() {
            return None;
        }
        let params = serde_json::to_value(&loaded.description.terrain.as_ref()?.generator.params).ok()?;
        let rivers: Vec<tp_scene::RiverParams> = serde_json::from_value(params.get("rivers")?.clone()).ok()?;
        let at = |p: &[f64; 3]| [origin.x + p[0] * 0.01, origin.z + p[1] * 0.01, origin.y + p[2] * 0.01 + DEPTH];
        let dir = |a: &[f64; 3], b: &[f64; 3]| {
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let l = tp_math::hypot2(dx, dz);
            if l > 0.0 { [dx / l, dz / l] } else { [0.0, 0.0] }
        };
        let mut segs = Vec::new();
        for r in &rivers {
            let p = &r.points;
            // (its surface reaches up its banks by its depth: the terrain cuts it there)
            let half = r.width.unwrap_or(200.0) * 0.005 + DEPTH / r.bank.unwrap_or(0.6).max(0.1);
            for k in 1..p.len() {
                let (a, b) = (at(&p[k - 1]), at(&p[k]));
                let prev = if k > 1 { dir(&p[k - 2], &p[k - 1]) } else { [0.0; 2] };
                let next = if k + 1 < p.len() { dir(&p[k], &p[k + 1]) } else { [0.0; 2] };
                segs.push([a[0], a[1], a[2], half, b[0], b[1], b[2], 0.0, prev[0], prev[1], next[0], next[1]]);
            }
        }
        Some(segs)
    }

    /// The segments as the renderer takes them (`WaterPassGpu::set_rivers`); a lake's strips too, along x, -1 for their width at their other end.
    pub fn segments(&self) -> Vec<[f32; 12]> {
        let mut all: Vec<[f32; 12]> = self.segs.iter().map(|s| s.map(|v| v as f32)).collect();
        for l in &self.lakes {
            let [lo, hi] = l.bounds();
            let deep = hi[1] - lo[1];
            let n = (deep / STRIP).min(STRIPS).ceil().max(1.0);
            let half = 0.5 * deep / n;
            for k in 0..n as usize {
                let z = lo[1] + (2.0 * k as f64 + 1.0) * half;
                all.extend(l.across(z).into_iter().map(|[a, b]| [a, z, l.level, half + OVER, b, z, l.level, -1.0, 0.0, 0.0, 0.0, 0.0].map(|v| v as f32)));
            }
        }
        all
    }

    /// The surface over world `(x, z)` (m), the lowest where rivers meet (as their beds are dug: `river_place`); `None` off them.
    pub fn level_at(&self, x: f64, z: f64) -> Option<f64> {
        self.over(x, z).map(|o| o.0)
    }

    /// That level, and whether the game gave it.
    fn over(&self, x: f64, z: f64) -> Option<(f64, bool)> {
        let mut low: Option<(f64, bool)> = None;
        let mut lower = |y: f64, given: bool| {
            if low.is_none_or(|l| y < l.0) {
                low = Some((y, given));
            }
        };
        for &i in self.squares.get(&((x / SQUARE).floor() as i32, (z / SQUARE).floor() as i32))? {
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

impl VoxelWorld {
    /// Let the rivers of `loaded` that the scene gives no water stand in their beds (how many segments): bodies float in them
    /// (`water_level_at`), the renderer draws them.
    pub fn stand_rivers(&mut self, loaded: &LoadedScene) -> usize {
        self.water_input.standing = StandingRivers::of(loaded, self.terrain.origin);
        self.water_input.standing.as_ref().map_or(0, |r| r.segs.len() + r.lakes.len())
    }

    /// The level of `rivers` over world `(x, z)`; none where the relief lies 2 m or more under it: a hollow their line crosses, not their
    /// bed (nothing drawn there either, `water.wgsl:fs_river`).
    fn river_level(&self, rivers: &StandingRivers, x: f64, z: f64) -> Option<f64> {
        let (l, given) = rivers.over(x, z)?;
        // (a game's is as deep as it says)
        if given {
            return Some(l);
        }
        self.terrain.job_ro.as_ref()?.height_at_world(x, z).is_some_and(|h| l - h < 2.0).then_some(l)
    }

    /// The level of the river or the lake standing over world `(x, z)`, over the ground as it is now.
    pub fn standing_level(&self, x: f64, z: f64) -> Option<f64> {
        let l = self.river_level(self.water_input.standing.as_ref()?, x, z)?;
        surface_at(&self.terrain, x, z).is_none_or(|s| s < l).then_some(l)
    }

    /// What was dug beside the standing rivers since the last step opened on them: their columns there kept at their level without end (a
    /// river's water comes from upstream), so it fills the pit and runs out through a bank cut open.
    pub(crate) fn open_rivers(&mut self) {
        let Some(rivers) = self.water_input.standing.as_ref().filter(|_| !self.water_input.edits.is_empty()) else { return };
        let (o, cell) = (self.water.origin, self.water.config.cell);
        let mut held = Vec::new();
        for &(p, r) in &self.water_input.edits {
            let (x0, z0) = self.water.world_to_col(p.x - r, p.z - r);
            let (x1, z1) = self.water.world_to_col(p.x + r, p.z + r);
            for z in (z0..=z1).filter(|z| z.rem_euclid(HELD) == 0) {
                for x in (x0..=x1).filter(|x| x.rem_euclid(HELD) == 0) {
                    let (wx, wz) = (o.x + (x as f64 + 0.5) * cell, o.z + (z as f64 + 0.5) * cell);
                    if let Some(l) = self.river_level(rivers, wx, wz).filter(|&l| surface_at(&self.terrain, wx, wz).is_some_and(|s| s < l)) {
                        held.push((x, z, (l - o.y) / cell));
                    }
                }
            }
        }
        if !held.is_empty() {
            self.water_command(tp_physics::WaterCommand::Hold(held));
        }
    }

    /// The rivers that stand ([`Self::stand_rivers`]).
    pub fn standing_rivers(&self) -> Option<&StandingRivers> {
        self.water_input.standing.as_ref()
    }
}
