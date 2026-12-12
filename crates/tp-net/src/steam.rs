//! Steam's P2P (`steamworks`, `ISteamNetworkingMessages`): a server reached by its Steam id through Steam's relays (no address, no port
//! opened), its messages reliable and in order on channel 0. One hub a process holds the Steam client and routes what arrives to each
//! peer's connection; a frame over [`PIECE`] bytes goes in pieces (Steam sends 512 KB a message at most). Polled, as every transport:
//! the hub runs Steam's callbacks when a connection or the listener is asked for what arrived.
//!
//! At run time Steam's client must be running and logged in, and the game's app id known (`steam_appid.txt` in the working folder, or
//! 480, Steam's own example's, for development); `steam_api64.dll` (`libsteam_api.so`, `libsteam_api.dylib`) next to the executable.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use rustc_hash::FxHashMap;
use steamworks::networking_types::{NetworkingIdentity, SendFlags};
use steamworks::{AppId, Client, SteamId};

use crate::transport::{Connection, Listener};

/// A message's room for a frame's bytes (a frame larger goes in pieces).
pub const PIECE: usize = 256 << 10;
const WHOLE: u8 = 0;
const MORE: u8 = 1;
const LAST: u8 = 2;
/// The other side left (Steam's messages have no close of their own: the session would time out).
const CLOSE: u8 = 3;
const CHANNEL: u32 = 0;

#[derive(Default)]
struct Peer {
    inbox: VecDeque<Vec<u8>>,
    partial: Vec<u8>,
    closed: bool,
    announced: bool,
}

#[derive(Default)]
struct HubState {
    peers: FxHashMap<u64, Peer>,
    /// Peers whose first message came and that no connection holds yet (a server's arrivals).
    arrived: VecDeque<u64>,
    listening: bool,
}

/// The process's Steam client and what it received, by peer.
struct Hub {
    client: Client,
    state: Mutex<HubState>,
}

fn hub(app: Option<u32>) -> Result<Arc<Hub>, String> {
    static HUB: OnceLock<Result<Arc<Hub>, String>> = OnceLock::new();
    HUB.get_or_init(|| {
        let client = match app {
            Some(id) => Client::init_app(AppId(id)),
            None => Client::init().or_else(|_| Client::init_app(AppId(480))),
        }
        .map_err(|e| format!("Steam: {e:?} (is the Steam client running and logged in?)"))?;
        client.networking_utils().init_relay_network_access();
        let hub = Arc::new(Hub { client, state: Mutex::new(HubState::default()) });
        {
            let weak = Arc::downgrade(&hub);
            hub.client.networking_messages().session_request_callback(move |request| {
                let Some(hub) = weak.upgrade() else { return };
                let listening = hub.state.lock().unwrap().listening;
                let known = request.remote().steam_id().is_some_and(|id| hub.state.lock().unwrap().peers.contains_key(&id.raw()));
                // (a server takes anyone; a client only the server it called)
                if listening || known {
                    request.accept();
                } else {
                    request.reject();
                }
            });
        }
        {
            let weak = Arc::downgrade(&hub);
            hub.client.networking_messages().session_failed_callback(move |info| {
                let Some(hub) = weak.upgrade() else { return };
                if let Some(id) = info.identity_remote().and_then(|i| i.steam_id()) {
                    if let Some(p) = hub.state.lock().unwrap().peers.get_mut(&id.raw()) {
                        p.closed = true;
                    }
                }
            });
        }
        Ok(hub)
    })
    .clone()
}

impl Hub {
    /// Steam's callbacks run, the messages that arrived routed to their peers (their pieces put together).
    fn poll(&self) {
        self.client.run_callbacks();
        loop {
            let messages = self.client.networking_messages().receive_messages_on_channel(CHANNEL, 64);
            if messages.is_empty() {
                break;
            }
            let mut st = self.state.lock().unwrap();
            for m in messages {
                let Some(id) = m.identity_peer().steam_id() else { continue };
                let data = m.data();
                let Some((&kind, body)) = data.split_first() else { continue };
                let raw = id.raw();
                let listening = st.listening;
                if !st.peers.contains_key(&raw) {
                    if !listening {
                        continue;
                    }
                    st.peers.insert(raw, Peer::default());
                }
                let p = st.peers.get_mut(&raw).unwrap();
                let frame = match kind {
                    CLOSE => {
                        p.closed = true;
                        None
                    }
                    WHOLE => Some(body.to_vec()),
                    MORE => {
                        p.partial.extend_from_slice(body);
                        None
                    }
                    LAST => {
                        p.partial.extend_from_slice(body);
                        Some(std::mem::take(&mut p.partial))
                    }
                    _ => None,
                };
                if let Some(f) = frame {
                    p.inbox.push_back(f);
                }
                if listening && !p.announced {
                    p.announced = true;
                    st.arrived.push_back(raw);
                }
            }
        }
    }

    fn send(&self, to: u64, frame: &[u8]) -> bool {
        let who = NetworkingIdentity::new_steam_id(SteamId::from_raw(to));
        let flags = SendFlags::RELIABLE_NO_NAGLE | SendFlags::AUTO_RESTART_BROKEN_SESSION;
        let net = self.client.networking_messages();
        let send = |kind: u8, body: &[u8]| {
            let mut m = Vec::with_capacity(body.len() + 1);
            m.push(kind);
            m.extend_from_slice(body);
            net.send_message_to_user(who.clone(), flags, &m, CHANNEL).is_ok()
        };
        if frame.len() <= PIECE {
            return send(WHOLE, frame);
        }
        let mut pieces = frame.chunks(PIECE).peekable();
        while let Some(piece) = pieces.next() {
            if !send(if pieces.peek().is_some() { MORE } else { LAST }, piece) {
                return false;
            }
        }
        true
    }
}

/// A connection to one Steam peer.
pub struct SteamConnection {
    hub: Arc<Hub>,
    peer: u64,
}

impl SteamConnection {
    /// A connection to the server of Steam id `id` (its session opened by the first frame sent: the hello).
    pub fn connect(id: u64) -> Result<Self, String> {
        let hub = hub(None)?;
        hub.state.lock().unwrap().peers.insert(id, Peer { announced: true, ..Default::default() });
        Ok(Self { hub, peer: id })
    }
}

impl Connection for SteamConnection {
    fn send(&mut self, frame: Vec<u8>) -> bool {
        if !self.is_open() {
            return false;
        }
        self.hub.send(self.peer, &frame)
    }
    fn recv(&mut self) -> Option<Vec<u8>> {
        self.hub.poll();
        self.hub.state.lock().unwrap().peers.get_mut(&self.peer)?.inbox.pop_front()
    }
    fn buffered(&self) -> usize {
        // (what Steam holds and has not put on the wire yet: the server's next state waits past `buffered_most`)
        let who = NetworkingIdentity::new_steam_id(SteamId::from_raw(self.peer));
        let (_, _, now) = self.hub.client.networking_messages().get_session_connection_info(&who);
        now.map_or(0, |i| i.pending_reliable().max(0) as usize)
    }
    fn is_open(&self) -> bool {
        self.hub.state.lock().unwrap().peers.get(&self.peer).is_some_and(|p| !p.closed)
    }
    fn close(&mut self, _reason: &str) {
        let was = self.hub.state.lock().unwrap().peers.get_mut(&self.peer).map(|p| std::mem::replace(&mut p.closed, true));
        if was == Some(false) {
            let who = NetworkingIdentity::new_steam_id(SteamId::from_raw(self.peer));
            let _ = self.hub.client.networking_messages().send_message_to_user(who, SendFlags::RELIABLE_NO_NAGLE, &[CLOSE], CHANNEL);
        }
    }
    fn remote(&self) -> String {
        format!("steam:{}", self.peer)
    }
    fn identity(&self) -> Option<String> {
        Some(format!("steam:{}", self.peer))
    }
}

impl Drop for SteamConnection {
    fn drop(&mut self) {
        self.hub.state.lock().unwrap().peers.remove(&self.peer);
    }
}

/// A server on Steam: anyone who sends it a frame is a connection.
pub struct SteamListener {
    hub: Arc<Hub>,
    id: u64,
}

impl SteamListener {
    /// Listening on Steam (`app`: the game's app id; `None`: `steam_appid.txt`, else 480). Its Steam id is what clients join with.
    pub fn start(app: Option<u32>) -> Result<Self, String> {
        let hub = hub(app)?;
        hub.state.lock().unwrap().listening = true;
        let id = hub.client.user().steam_id().raw();
        println!("tp-net: Steam P2P: join with steam:{id}");
        Ok(Self { hub, id })
    }

    /// Its Steam id.
    pub fn steam_id(&self) -> u64 {
        self.id
    }
}

impl Listener for SteamListener {
    fn accept(&mut self) -> Option<Box<dyn Connection>> {
        self.hub.poll();
        let peer = self.hub.state.lock().unwrap().arrived.pop_front()?;
        Some(Box::new(SteamConnection { hub: Arc::clone(&self.hub), peer }))
    }
    fn local(&self) -> String {
        format!("steam:{}", self.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run by hand (`cargo test -p tp-net --features steam --lib steam -- --ignored --nocapture`, Steam running, `steam_api64.dll`
    /// beside the test's executable): Steam's client reached, the relays asked for, a listener started; then a session with oneself,
    /// which Steam may refuse (two accounts on two machines make a real one).
    #[test]
    #[ignore]
    fn steam_starts_and_listens() {
        let mut l = SteamListener::start(Some(480)).expect("Steam's client");
        let id = l.steam_id();
        println!("listening as steam:{id}");
        assert!(id != 0);
        let mut c = SteamConnection::connect(id).expect("a connection");
        c.send(vec![1, 2, 3]);
        let t = std::time::Instant::now();
        let mut got = None;
        while t.elapsed().as_secs() < 10 && got.is_none() {
            if let Some(mut s) = l.accept() {
                got = s.recv();
                if got.is_none() {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    got = s.recv();
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        println!("a session with oneself: {}", if got.is_some() { "frames came through" } else { "nothing came (expected: Steam has no loopback)" });
    }
}
