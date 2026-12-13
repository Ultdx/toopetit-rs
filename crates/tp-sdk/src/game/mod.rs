//! The game SDK (`toopetit/runtime`'s game side): what a game, or `tp-app`'s editor, does with a running [`tp_world::VoxelWorld`]
//! without its internals. Each part takes plain inputs and answers plain values; every change it makes to the world is a
//! [`tp_world::Command`] (or a call the commands make), so a game's rules run the same in a local game and on `tp-server`.
//! No window, renderer or OS here: the crate stays `wasm32`-clean.
//!
//! - [`input`]: what a player asks for ([`input::Controls`]) and where a camera looks from ([`input::View`]);
//! - [`character`]: a character the player walks (`actor/v1`), its clips by what it does;
//! - [`characters`]: the world's characters spawned, listed, made limp, removed;
//! - [`camera`]: the first and third person and the chase views;
//! - [`vehicle`]: the world's vehicles driven (`vehicle/v1`), got into and out of, ridden on a seat;
//! - [`aim`]: what the view is on, and whether the character reaches it; the ray its tools go along;
//! - [`turret`]: a vehicle's gun, fired where the view looks, reloaded;
//! - [`tools`]: dig, build, blast, shoot, slice, fire, water, torches along an aim; undo, redo; a hotbar;
//! - [`construction`]: blocks built into a construction of the player's own (`create-structure/v1`) and taken away;
//! - [`grab`]: a body taken, held before the eye, let go or thrown;
//! - [`held`]: a tool in a character's hand (a torch that lights where it is carried);
//! - [`torches`]: torches put down where the aim meets the world (`place/v1`), lit at once;
//! - [`events`]: what happened (lightning and its thunder's delay, actors hit, the rules' events, blasts);
//! - [`weather`]: named weathers set in, a game's own events, the weather at a point.

pub mod aim;
pub mod camera;
pub mod character;
pub mod characters;
pub mod construction;
pub mod events;
pub mod grab;
pub mod held;
pub mod input;
pub mod inventory;
pub mod tools;
pub mod torches;
pub mod turret;
pub mod vehicle;
pub mod weather;
