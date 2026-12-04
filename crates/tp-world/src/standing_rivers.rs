//! The rivers of a relief whose water the scene does not give (the port's: a multi-kilometre river down to its sea, `test-landscape`'s,
//! was a dry bed of gravel): a surface standing over their beds, drawn by the renderer and felt by bodies, never stepped. A scene that
//! gives its rivers' water (springs, rivers filled, lakes) or whose beds carry lava keeps the world's own. Off unless it is asked for
//! ([`VoxelWorld::stand_rivers`]: `tp-app`, the GPU bench).

use tp_scene::LoadedScene;

use crate::water_world::surface_at;
use crate::world::VoxelWorld;

/// The water's depth over a bed (m).
const DEPTH: f64 = 0.5;
/// The water's columns a river is held through beside a dig: one in three each way.
const HELD: i32 = 3;

/// Standing rivers: a segment each, in world metres.
#[derive(Debug, Clone, Default)]
pub struct StandingRivers {
    /// x, z, level and half width at one end; x, z, level and 0 at the other; the directions of the segments before and after it.
    segs: Vec<[f64; 12]>,
}

impl StandingRivers {
    /// The scene's, `None` when it has none or gives their water.
    pub fn of(loaded: &LoadedScene, origin: glam::DVec3) -> Option<Self> {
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
        (!segs.is_empty()).then_some(Self { segs })
    }

    /// The segments as the renderer takes them (`WaterPassGpu::set_rivers`).
    pub fn segments(&self) -> Vec<[f32; 12]> {
        self.segs.iter().map(|s| s.map(|v| v as f32)).collect()
    }

    /// The surface over world `(x, z)` (m), the lowest where rivers meet (as their beds are dug: `river_place`); `None` off them.
    pub fn level_at(&self, x: f64, z: f64) -> Option<f64> {
        let mut low: Option<f64> = None;
        for s in &self.segs {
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
            if tp_math::hypot2(x - s[0] - t * dx, z - s[1] - t * dz) <= s[3] {
                let y = s[2] + t * (s[6] - s[2]);
                low = Some(low.map_or(y, |l| l.min(y)));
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
        self.water_input.standing.as_ref().map_or(0, |r| r.segs.len())
    }

    /// The level of `rivers` over world `(x, z)`; none where the relief lies 2 m or more under it: a hollow their line crosses, not their
    /// bed (nothing drawn there either, `water.wgsl:fs_river`).
    fn river_level(&self, rivers: &StandingRivers, x: f64, z: f64) -> Option<f64> {
        let l = rivers.level_at(x, z)?;
        self.terrain.job_ro.as_ref()?.height_at_world(x, z).is_some_and(|h| l - h < 2.0).then_some(l)
    }

    /// The level of the river standing over world `(x, z)`, over the ground as it is now.
    pub(crate) fn standing_level(&self, x: f64, z: f64) -> Option<f64> {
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
