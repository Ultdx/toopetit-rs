//! `tp-game`: what a native game and `tp-app`'s editor share around a running [`tp_world::VoxelWorld`] and its
//! [`tp_render::VoxelRenderer`]: the world drawn as it is ([`sync`]). A game's own code uses the game SDK ([`tp_sdk::game`]); this crate
//! holds what needs the renderer, the window and the GPU.

pub mod sync;

pub use sync::{WorldSync, shake_camera};
