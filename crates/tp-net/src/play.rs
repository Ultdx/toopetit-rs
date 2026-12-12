//! A world made for play, as a game's host makes it (`tp-game`'s `Running::new`): a server and its clients make theirs alike, or their
//! mirrors would draw what their servers do not write (the snow laid on edits, the loose matter of blasts).

use std::sync::Arc;

use tp_scene::{AssetSource, LoadedScene};
use tp_world::VoxelWorld;
use tp_world::vehicle_kits::KitSource;

/// The world of `loaded` set for play: snow laid on the edits, a tenth of a blast's crater thrown as loose matter, the granular flow,
/// the water playing; its column threads started (`threads`: 0 for as many as the machine has).
pub fn game_world(loaded: &LoadedScene, threads: usize) -> VoxelWorld {
    let mut world = VoxelWorld::from_loaded_scene(loaded);
    world.terrain.snow_on_edits = true;
    world.blast_loose = 0.1;
    world.granular_flow = true;
    world.play_water(loaded, tp_world::WATER_SPEED);
    world.terrain.start_pool(threads);
    // (a scene's liquid of particles: solved on a thread; a host with a GPU gives its own after, a mirror takes its server's)
    if !world.particle_water.particles.is_empty() {
        world.set_water_gpu(Some(Box::new(tp_physics::water_pbf_cpu::WaterPbfCpu::default())));
    }
    world
}

/// Where a player of scene `loaded` starts (a point near the ground, the heading, degrees): its `player.spawn`, else its walk's eye, else
/// where its camera looks; its back to the camera.
pub fn scene_start(loaded: &LoadedScene) -> (glam::DVec3, f64) {
    let d = &loaded.description;
    let at = d.player.as_ref().map(|p| p.spawn).or(d.walk.as_ref().map(|w| w.eye)).or(d.camera.as_ref().map(|c| c.target));
    let yaw = d.camera.as_ref().map_or(0.0, |c| (-c.yaw.sin()).atan2(-c.yaw.cos()).to_degrees().rem_euclid(360.0));
    (glam::DVec3::from_array(at.unwrap_or_default()), yaw)
}

/// The vehicles of the scenes of `sources`, the first that has one (`VoxelWorld::vehicle_kits`): what `Command::AddVehicle` adds, each
/// read once and kept while the palette it was read on stays.
pub fn vehicle_kits(sources: Vec<Arc<dyn AssetSource>>) -> KitSource {
    type Kept = std::sync::Mutex<rustc_hash::FxHashMap<(String, String), (u64, Arc<tp_scene::vehicles::VehicleKit>)>>;
    let kept: Kept = Default::default();
    KitSource(Arc::new(move |scene, vehicle, palette| {
        // (a name alone, never a path)
        let plain = |s: &str| !s.is_empty() && s.len() <= 64 && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'));
        if !plain(scene) || !plain(vehicle) {
            return Err(format!("{scene}/{vehicle}: no such vehicle"));
        }
        let key = (scene.to_string(), vehicle.to_string());
        let print = crate::protocol::palette_print(palette);
        if let Some((p, k)) = kept.lock().ok().and_then(|m| m.get(&key).cloned()) {
            if p == print {
                return Ok(k);
            }
        }
        for s in &sources {
            if let Some(kit) = tp_scene::vehicles::read_scene_vehicle(scene, vehicle, s.as_ref(), palette.clone()).map_err(|e| e.to_string())? {
                let kit = Arc::new(kit);
                if let Ok(mut m) = kept.lock() {
                    m.insert(key, (print, Arc::clone(&kit)));
                }
                return Ok(kit);
            }
        }
        Err(format!("{scene} has no vehicle {vehicle}"))
    }))
}
