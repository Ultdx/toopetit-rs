//! Figures a game shows that are no actors of the world: a character being made, someone in a menu, a statue that turns its head.

use std::sync::Arc;

use tp_physics::ObjectId;
use tp_scene::models::ModelData;

/// A figure the game poses itself, drawn by its model's skin (and its cloth) as an actor is: no body, no step, nothing saved nor sent. Its parts are objects of the world the game
/// has put there and moves (`VoxelWorld::add_mirror_object`, `set_mirror_pose`), each named `<id>/<part>` for the figure to cast one shadow.
///
/// Given at each image ([`crate::Game::draw_skins`]): a figure no longer given is not drawn by a skin at the next, nor is one that lacks an object of its parts. Until the surface
/// of a new figure is made (an image or two, on a thread), its parts are drawn; one that changes keeps the surface it had until the new one is there. So the same objects are kept
/// from one shape to the next, their cells replaced.
#[derive(Clone)]
pub struct DisplaySkin {
    pub id: String,
    /// Its shape: other data under the same id for another one. Of a model the world knows (`VoxelWorld::knows_model`, else `add_model` and the renderer's `extend_palette`):
    /// one it does not has the colours of its matters' names alone.
    pub data: Arc<ModelData>,
    /// Its parts' objects, in its model's order.
    pub parts: Vec<ObjectId>,
    /// Its surface has the cells of its parts' objects as they are now, repainted or cut, rather than those of its model: made again when the revision of one of them is another.
    pub own_cells: bool,
}
