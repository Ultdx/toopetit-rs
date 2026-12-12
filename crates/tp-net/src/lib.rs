//! Multiplayer (the oracle's phase 8, `docs/architecture/networking.md`): one authoritative world, replicated to its clients' mirror
//! worlds. The protocol and its coding ([`codec`], [`protocol`], [`wire`], [`poses`]), the server pumped over a borrowed world
//! ([`server::NetServer`]: a dedicated server or a game hosting its own), the client that fills a mirror ([`client::NetClient`]), and
//! the transports ([`transport`]: in memory; `quic` and `steam` behind their features).

pub mod client;
pub mod play;
pub mod codec;
pub mod poses;
pub mod protocol;
pub mod save;
pub mod server;
pub mod store;
pub mod transport;
pub mod vehicles;
pub mod wire;

#[cfg(all(feature = "quic", not(target_arch = "wasm32")))]
pub mod quic;
#[cfg(all(feature = "steam", not(target_arch = "wasm32")))]
pub mod steam;

pub use client::{ClientOptions, ClientStats, NetClient};
pub use play::{game_world, scene_start, vehicle_kits};
pub use protocol::{NetLimits, PROTOCOL_VERSION, Welcome};
pub use save::{Loaded, SaveStats, WorldSaver};
pub use server::{NetServer, ServerOptions, ServerStats};
pub use store::{MemoryStore, WorldStore};
#[cfg(all(feature = "sqlite", not(target_arch = "wasm32")))]
pub use store::open_world;
pub use transport::{Connection, Delayed, Listener, MemoryConnection, MemoryHub, MemoryListener, memory_pair};
