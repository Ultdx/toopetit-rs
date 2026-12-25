//! `tp-game`: what a native game and `tp-app`'s editor share around a running [`tp_world::VoxelWorld`] and its
//! [`tp_render::VoxelRenderer`]: the world drawn as it is ([`sync`]), and the game host ([`host`]): a window, the world stepped at
//! 60 Hz around a [`Game`]'s hooks. A game's own code uses the game SDK ([`tp_sdk::game`]); this crate holds what needs the renderer,
//! the window and the GPU.

mod appearance;
mod display;
mod frames;
pub mod host;
mod hour;
pub mod partings;
pub mod shader_stamp;
pub mod soft;
pub mod sync;
pub mod video;

pub use appearance::CellAppearance;
pub use display::DisplaySkin;
pub use host::{Game, GameContext, HostOptions, HostSettings, Keys, NetLine, NetMode, Notice, Opening, OpeningStage, Session, Start, SteamFriend, run, steam_language};
pub use sync::{WorldSync, shake_camera};
pub use tp_physics::DustParticle;
pub use tp_render::{AaMode, ClearPlants};
pub use video::{Drawn, FrameSync, VideoSettings};
/// The host's key and button types, for a game's hooks.
pub use winit::event::MouseButton;
pub use winit::keyboard::KeyCode;
