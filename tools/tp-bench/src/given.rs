//! `given-land`: a land of 24 km made up as it is read, tile by tile (`GivenRelief`), for the benches: no map of it is anywhere. Mountains,
//! a sea, needles of rock in it, a wood, snow on the heights, a path across. `given-land-whole`: 240 m of it about the camera's target as a
//! map held whole, the same heights and the same zones, to tell what the tiles cost. `given-land-rocks`: the land with the displaced rock of
//! `test-cliffs` on its slopes about there, and stones in the ground of its wood. `given-land-cliffs`: that rock wherever the land is steep,
//! slabs on its bare flats, both by zones the land gives; `given-land-cliffs-whole`: 240 m of it held whole; `TP_LAND_AT=x,z` (metres): about there. Any other scene is loaded as it is.
//! `TP_TILE_MS=5`: each tile takes that long at least, as a game's may (the land's own takes 1.2 ms).

use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use serde_json::json;
use tp_math::noise::ValueNoise2;
use tp_scene::{AssetSource, GivenRelief, LoadedScene, MemoryAssetSource, ReliefTile, SceneError, TILE_BORDER, TILE_NODES, TILE_SIDE, TerrainSpec, TileAt, ZONE_SIDE, ZONE_STRIDE};

pub const LAND: &str = "given-land";
const WHOLE: &str = "given-land-whole";
const ROCKS: &str = "given-land-rocks";
const CLIFFS: &str = "given-land-cliffs";
const CLIFFS_WHOLE: &str = "given-land-cliffs-whole";

/// `tp_scene::load_scene`, or the land made up.
pub fn load_scene(id: &str, source: &dyn AssetSource) -> Result<LoadedScene, SceneError> {
    if ![LAND, WHOLE, ROCKS, CLIFFS, CLIFFS_WHOLE].contains(&id) {
        return tp_scene::load_scene(id, source);
    }
    FRAMES.get_or_init(|| std::thread::current().id());
    let mut files = MemoryAssetSource::default();
    files.insert_bytes("prefabs/plants.json", source.read_bytes("prefabs/plants.json")?);
    files.insert_bytes(format!("{LAND}.json"), include_bytes!("given_land.json").to_vec());
    let mut loaded = tp_scene::load_scene(LAND, &files)?;
    if id == CLIFFS || id == CLIFFS_WHOLE {
        // (a steep shore, or where `TP_LAND_AT=x,z` says, in metres)
        let at = std::env::var("TP_LAND_AT").ok().and_then(|v| v.split_once(',').and_then(|(x, z)| Some([x.parse().ok()?, z.parse().ok()?])));
        let [x, z] = at.unwrap_or([10_300.0, -1_500.0]);
        loaded.description.camera.as_mut().expect("its camera").target = [x, 40.0, z];
    }
    let about = loaded.description.camera.as_ref().map_or([0.0; 3], |c| c.target);
    let terrain = loaded.description.terrain.as_mut().expect("its terrain");
    let of_cliffs = || -> Result<serde_json::Value, SceneError> {
        let cliffs: serde_json::Value = serde_json::from_str(&source.read_text("test-cliffs.json")?).map_err(|e| SceneError::validation(e.to_string()))?;
        let mut rock = cliffs["terrain"]["generator"]["params"]["displacement"].clone();
        rock["outside"] = json!("path");
        Ok(rock)
    };
    if id == CLIFFS || id == CLIFFS_WHOLE {
        let mut rock = of_cliffs()?;
        rock["zone"] = json!("rock");
        let slabs = json!({
            "zone": "flats", "turn": 17, "bend": { "size": [260, 420], "by": [30, 22] },
            "rules": [{ "shape": "slabs", "size": [120, 210], "depth": 7, "crack": [7, 34], "wear": 5, "irregular": 1, "lean": 0.2, "tilt": 0.03, "seed": 21 }]
        });
        terrain.generator.params.insert("displacement".into(), json!([slabs, rock]));
    }
    if id == ROCKS {
        let rock = of_cliffs()?;
        let [x, z] = [about[0] * 100.0, about[2] * 100.0];
        let slopes = json!([{ "id": "rocks", "box": [x - 12e3, z - 12e3, x + 12e3, z + 12e3], "cell": 50, "slope": { "above": 0.18, "soft": 0.1, "span": 60, "grow": 100 } }]);
        let stones = json!([{ "matter": "gravel", "in": ["soil", "limestone", "grass", "stone"], "spacing": 90, "share": 0.5, "shape": "blob", "size": [10, 20], "parts": 4, "spread": 16, "zone": "wood", "outcrop": true, "seed": 4 }]);
        for (k, v) in [("displacement", rock), ("zones", slopes), ("inclusions", stones)] {
            terrain.generator.params.insert(k.into(), v);
        }
    }
    let land = Land::new(id == CLIFFS || id == CLIFFS_WHOLE);
    if id != WHOLE && id != CLIFFS_WHOLE {
        terrain.give_relief(Arc::new(land))?;
    } else {
        hold_whole(terrain, land, [about[0], about[2]]);
    }
    Ok(loaded)
}

/// The land about a place (metres) as the scene's own map and zones.
fn hold_whole(terrain: &mut TerrainSpec, land: Land, about: [f64; 2]) {
    const NODES: i32 = 2_001;
    // (a first node of the land's, and of its zones')
    let cell = STEP * ZONE_STRIDE;
    let origin = about.map(|v| ((v * 100.0) as i32 - NODES / 2 * STEP + HALF).div_euclid(cell) * cell - HALF);
    let place = |a: usize, n: i32, step: i32| (origin[a] + n * step) as f64;
    let heights: Vec<f32> = (0..NODES * NODES).map(|k| land.height(place(0, k % NODES, STEP), place(1, k / NODES, STEP), STEP as f64) as f32).collect();
    let params = &mut terrain.generator.params;
    let mut map = params["heightmap"].clone();
    for (k, v) in [("origin", json!(origin)), ("step", json!(STEP)), ("size", json!([NODES, NODES])), ("file", json!("land.bin")), ("mode", json!("replace"))] {
        map[k] = v;
    }
    params.insert("heightmap".into(), map);
    let n = (NODES - 1) / ZONE_STRIDE + 1;
    let zone = |id: &String| json!({ "id": id, "cell": cell, "grid": { "origin": origin, "size": [n, n], "file": format!("{id}.bin") } });
    params.insert("zones".into(), land.names.iter().map(zone).collect::<Vec<_>>().into());
    terrain.resolved_grids.heightmap = Some(heights.into());
    for (k, id) in land.names.iter().enumerate() {
        let w: Vec<u8> = (0..n * n).map(|i| (255.0 * land.zone(k, place(0, i % n, cell), place(1, i / n, cell))).round() as u8).collect();
        terrain.resolved_grids.zone_grids.insert(id.clone(), w.into());
    }
}

const STEP: i32 = 12;
/// From the middle to each side (voxels).
const HALF: i32 = 1_200_000;
/// The sea's level over the terrain's origin.
const SEA: f64 = 12_000.0;
/// Needles: their place, how high over the sea, how wide at the foot.
const NEEDLES: [[f64; 4]; 5] = [
    [1_030_000.0, -150_000.0, 14_000.0, 4_200.0],
    [1_041_000.0, -160_000.0, 7_000.0, 1_500.0],
    [0.0, 0.0, 9_000.0, 3_000.0],
    [1_120_000.0, 1_090_000.0, 16_000.0, 5_000.0],
    [1_126_000.0, 1_080_000.0, 9_000.0, 2_600.0],
];

/// Tiles made so far, per level, and the time they took together (µs).
static MADE: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
static TOOK: AtomicUsize = AtomicUsize::new(0);
/// Those made by the thread the scene was loaded by, the frames': it waits for each.
static ON_FRAMES: AtomicUsize = AtomicUsize::new(0);
static FRAMES: OnceLock<ThreadId> = OnceLock::new();

/// What was asked of the land so far, in words (none: nothing).
pub fn told() -> Option<String> {
    let made: Vec<usize> = MADE.iter().map(|m| m.load(Ordering::Relaxed)).collect();
    let all: usize = made.iter().sum();
    let last = made.iter().rposition(|&m| m > 0)?;
    let here = ON_FRAMES.load(Ordering::Relaxed);
    Some(format!("{all} tiles made in {:.0} ms of a thread ({here} on the frames'), by level: {:?}", TOOK.load(Ordering::Relaxed) as f64 * 0.001, &made[..=last]))
}

/// How high the ground or the sea is at a place of it (metres).
pub fn over(x: f64, z: f64) -> f64 {
    ((Land::new(false).height(x * 100.0, z * 100.0, STEP as f64) - SEA) * 0.01).max(0.0)
}

struct Land {
    /// Each with its wave (voxels) and its height.
    waves: Vec<(ValueNoise2, f64, f64)>,
    least: Duration,
    wide: f64,
    /// The slope from which its rock is cut (`TP_LAND_ROCK=0.1`; 0.45 else).
    steep: f64,
    names: Vec<String>,
}

impl Land {
    /// With its rock's zones or without.
    fn new(rock: bool) -> Self {
        let mut waves = Vec::new();
        let (mut long, mut high) = (800_000.0, 170_000.0);
        while long > 60.0 {
            waves.push((ValueNoise2::new(900 + waves.len() as i32), long, high));
            (long, high) = (long * 0.5, high * 0.47);
        }
        let least = std::env::var("TP_TILE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
        let of = |name: &str, or: f64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
        let (wide, steep) = (of("TP_LAND_SLACK", 1.0), of("TP_LAND_ROCK", 0.45));
        Self { waves, wide, steep, least: Duration::from_secs_f64(least * 0.001), names: ["wood", "snow", "path", "rock", "flats"][..if rock { 5 } else { 3 }].iter().map(|v| v.to_string()).collect() }
    }

    /// The height at a place, without the waves shorter than two of `step`.
    fn height(&self, x: f64, z: f64, step: f64) -> f64 {
        let mut h = SEA - 136_000.0;
        for (n, long, high) in &self.waves {
            h += high * if *long < 2.0 * step { 0.5 } else { n.sample(x / long + 0.37, z / long + 0.11) };
        }
        for [nx, nz, high, wide] in NEEDLES {
            let d = ((x - nx).powi(2) + (z - nz).powi(2)).sqrt() / wide;
            if d < 1.0 {
                h = h.max(SEA + high * (1.0 - d.sqrt() * 1.25));
            }
        }
        h.max(1_500.0)
    }

    /// How far a finer level may stand from one of `step` over `[x0, x1] x [z0, z1]`.
    fn slack(&self, step: f64, [x0, z0]: [f64; 2], [x1, z1]: [f64; 2]) -> f64 {
        let waves: f64 = self.waves.iter().map(|(_, long, high)| high * if *long < 2.0 * step { 0.5 } else { (3.0 * (step / long).powi(2)).min(1.0) }).sum();
        let needles = NEEDLES
            .iter()
            .filter(|[x, z, _, wide]| x + wide >= x0 && x - wide <= x1 && z + wide >= z0 && z - wide <= z1)
            .map(|[_, _, high, wide]| high * 1.25 * (2.0 * step / wide).sqrt().min(1.0))
            .fold(0.0, f64::max);
        // (`TP_LAND_SLACK=20`: as wide as a game's, which tells its slack by what a tile rises and falls)
        (waves + needles) * self.wide
    }

    /// Zone `k`'s weight at a place, 0 to 1.
    fn zone(&self, k: usize, x: f64, z: f64) -> f64 {
        let high = |step| self.height(x, z, step) - SEA;
        let ramp = |v: f64, from: f64, to: f64| ((v - from) / (to - from)).clamp(0.0, 1.0);
        match k {
            0 => {
                let h = high(2_000.0);
                ramp(self.waves[4].0.sample(x / 40_000.0 + 7.0, z / 40_000.0), 0.42, 0.56) * ramp(h, 400.0, 1_200.0) * ramp(h, 46_000.0, 38_000.0)
            }
            1 => ramp(high(1_000.0), 52_000.0, 60_000.0),
            // (as steep as it is over some metres, the same read as coarsely as these)
            3 | 4 => {
                let h = |dx: f64, dz: f64| self.height(x + dx, z + dz, 100.0);
                let steep = ((h(300.0, 0.0) - h(-300.0, 0.0)).powi(2) + (h(0.0, 300.0) - h(0.0, -300.0)).powi(2)).sqrt() / 600.0;
                if k == 3 { ramp(steep, self.steep, self.steep + 0.3) } else { ramp(steep, 0.5, 0.35) * ramp(high(1_000.0), 4_000.0, 6_000.0) }
            }
            _ => 1.0 - ramp(Self::from_path(x, z).abs(), 250.0, 400.0),
        }
    }

    fn from_path(x: f64, z: f64) -> f64 {
        z - 6_000.0 * (x / 30_000.0).sin() - 12_000.0
    }
}

impl GivenRelief for Land {
    fn print(&self) -> u64 {
        0x6c61_6e64
    }
    fn step(&self) -> i32 {
        STEP
    }
    fn extent(&self) -> [[i32; 2]; 2] {
        [[-HALF; 2], [HALF; 2]]
    }
    fn zones(&self) -> &[String] {
        &self.names
    }
    fn tile(&self, at: TileAt, out: &mut ReliefTile) {
        let began = Instant::now();
        let step = (STEP << at.level) as f64;
        let place = |t: i32, n: i32| -HALF as f64 + (t * TILE_NODES + n) as f64 * step;
        let side = TILE_SIDE as i32;
        out.heights = (0..side * side).map(|k| self.height(place(at.x, k % side - TILE_BORDER), place(at.z, k / side - TILE_BORDER), step) as f32).collect();
        let (a, b) = ([place(at.x, 0), place(at.z, 0)], [place(at.x, TILE_NODES), place(at.z, TILE_NODES)]);
        if at.level > 0 {
            out.slack = [self.slack(step, a, b) as f32; 2];
        }
        let n = ZONE_SIDE as i32;
        for k in 0..self.names.len() {
            let w: Vec<u8> = (0..n * n).map(|i| (255.0 * self.zone(k, place(at.x, i % n * ZONE_STRIDE), place(at.z, i / n * ZONE_STRIDE))).round() as u8).collect();
            // (a path narrower than a tile's nodes are apart: told where it may be)
            let crossed = k == 2 && (-6_500.0 + 12_000.0 <= b[1] && a[1] <= 6_500.0 + 12_000.0);
            if crossed || w.iter().any(|&v| v > 0) || (k != 2 && at.level > 3) {
                out.zones.push((k as u8, w));
            }
        }
        while began.elapsed() < self.least {
            std::hint::spin_loop();
        }
        if FRAMES.get() == Some(&std::thread::current().id()) {
            ON_FRAMES.fetch_add(1, Ordering::Relaxed);
        }
        MADE[at.level as usize].fetch_add(1, Ordering::Relaxed);
        TOOK.fetch_add(began.elapsed().as_micros() as usize, Ordering::Relaxed);
    }
}
