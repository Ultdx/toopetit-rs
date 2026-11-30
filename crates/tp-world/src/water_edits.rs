//! The terrain's edits reaching the water (`water-thread.ts:step`): where the matter of the terrain changed, the water's and the
//! lava's ground is read again (`ShallowWater::forget`), and the water's tiles there are woken, made where there were none (a pit
//! dug at a river's edge fills from it; before, the water kept the ground it had read when its tile was made and the pit stayed
//! dry under flat sheets of water).

use glam::DVec3;
use tp_physics::shallow::ShallowWater;

use crate::terrain_stream::TerrainStream;
use crate::world::water_ground;

/// The edited boxes `(lo, hi)` (world metres, [`TerrainStream::take_water_edits`]) applied to the water and the lava; nothing for a
/// layer without tiles (no water in the world: the oracle's `hasWater`).
pub(crate) fn apply(terrain: &TerrainStream, water: &mut ShallowWater, lava: &mut ShallowWater, edits: &[(DVec3, DVec3)]) {
    if edits.is_empty() {
        return;
    }
    if !lava.tiles.is_empty() {
        let cell = lava.config.cell;
        let mut g = |cx: i32, cz: i32| water_ground(terrain, cell, cx, cz);
        for &(lo, hi) in edits {
            lava.forget_box(lo, hi, &mut g);
        }
    }
    if !water.tiles.is_empty() {
        let cell = water.config.cell;
        let mut g = |cx: i32, cz: i32| water_ground(terrain, cell, cx, cz);
        for &(lo, hi) in edits {
            water.edit(lo, hi, &mut g);
        }
    }
}
