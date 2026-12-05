//! The game SDK (`toopetit/runtime`'s game side): what a game, or `tp-app`'s editor, does with a running [`tp_world::VoxelWorld`]
//! without its internals. Each part takes plain inputs and answers plain values; every change it makes to the world is a
//! [`tp_world::Command`] (or a call the commands make), so a game's rules run the same in a local game and on `tp-server`.
//! No window, renderer or OS here: the crate stays `wasm32`-clean.
//!
//! - [`input`]: what a player asks for ([`input::Controls`]) and where a camera looks from ([`input::View`]);
//! - [`character`]: a character the player walks (`actor/v1`), its clips by what it does;
//! - [`characters`]: the world's characters spawned, listed, made limp, removed;
//! - [`camera`]: the first and third person and the chase views;
//! - [`vehicle`]: the world's vehicles driven (`vehicle/v1`), got into and out of;
//! - [`torches`]: torches put down where the aim meets the world (`place/v1`), lit at once.

pub mod camera;
pub mod character;
pub mod characters;
pub mod input;
pub mod torches;
pub mod vehicle;
