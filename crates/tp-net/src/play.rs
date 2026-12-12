//! A world made for play, as a game's host makes it (`tp-game`'s `Running::new`): a server and its clients make theirs alike, or their
//! mirrors would draw what their servers do not write (the snow laid on edits, the loose matter of blasts).

use tp_scene::LoadedScene;
use tp_world::VoxelWorld;

/// The world of `loaded` set for play: snow laid on the edits, a tenth of a blast's crater thrown as loose matter, the granular flow,
/// the water playing; its column threads started (`threads`: 0 for as many as the machine has).
pub fn game_world(loaded: &LoadedScene, threads: usize) -> VoxelWorld {
    let mut world = VoxelWorld::from_loaded_scene(loaded);
    world.terrain.snow_on_edits = true;
    world.blast_loose = 0.1;
    world.granular_flow = true;
    world.play_water(loaded, tp_world::WATER_SPEED);
    world.terrain.start_pool(threads);
    world
}
