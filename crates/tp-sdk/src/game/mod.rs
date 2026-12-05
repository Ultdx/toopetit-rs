//! The game SDK (`toopetit/runtime`'s game side): what a game, or `tp-app`'s editor, does with a running [`tp_world::VoxelWorld`]
//! without its internals. Each part takes plain inputs and answers plain values; every change it makes to the world is a
//! [`tp_world::Command`] (or a call the commands make), so a game's rules run the same in a local game and on `tp-server`.
//! No window, renderer or OS here: the crate stays `wasm32`-clean.
//!
//! - [`torches`]: torches put down where the aim meets the world (`place/v1`), lit at once.

pub mod torches;
