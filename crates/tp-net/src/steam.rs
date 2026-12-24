//! Steam's P2P (`steamworks`, `ISteamNetworkingMessages`): a server reached by its Steam id through Steam's relays (no address, no port
//! opened), its messages reliable and in order on channel 0. One hub a process holds the Steam client and routes what arrives to each
//! peer's connection; a frame over [`PIECE`] bytes goes in pieces (Steam sends 512 KB a message at most). Polled, as every transport:
//! the hub runs Steam's callbacks when a connection or the listener is asked for what arrived.
//!
//! A friend is invited ([`friends`], [`invite`]), or joins a host from its friends' list (the host's rich presence says how): no lobby, the
//! host's Steam id is all a client needs; [`invited`] gives it to the game that runs, the command line to the one Steam starts.
//!
//! The language the player chose in Steam for the game ([`game_language`]) is Steam's own code (`"english"`, `"french"`, `"schinese"`…): each
//! game maps it to its own.
//!
//! At run time Steam's client must be running and logged in, and the game's app id known (`steam_appid.txt` in the working folder, or
//! 480, Steam's own example's, for development); `steam_api64.dll` (`libsteam_api.so`, `libsteam_api.dylib`) next to the executable.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use rustc_hash::FxHashMap;
use steamworks::networking_types::{NetworkingIdentity, SendFlags};
use steamworks::{AppId, Client, SteamId};

use crate::protocol::{CLIENT_FRAME_MOST, CLIENT_WAITING_MOST, FRAME_WAITING};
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
    /// What waits in `inbox` (bytes, `FRAME_WAITING` a frame).
    waiting: usize,
    closed: bool,
    announced: bool,
}

impl Peer {
    /// A message of the peer's: a frame, a piece of one, its departure. `client`: a server's; one that sends more than is read of it, or
    /// too large a frame, is closed (Steam holds nothing back at the sender's, as QUIC does).
    fn take(&mut self, kind: u8, body: &[u8], client: bool) {
        if self.closed {
            return;
        }
        if client && matches!(kind, MORE | LAST) && self.partial.len() + body.len() > CLIENT_FRAME_MOST {
            (self.closed, self.partial) = (true, Vec::new());
            return;
        }
        let frame = match kind {
            CLOSE => return self.closed = true,
            WHOLE => body.to_vec(),
            MORE => return self.partial.extend_from_slice(body),
            LAST => {
                self.partial.extend_from_slice(body);
                std::mem::take(&mut self.partial)
            }
            _ => return,
        };
        self.waiting += frame.len() + FRAME_WAITING;
        self.inbox.push_back(frame);
        self.closed |= client && self.waiting > CLIENT_WAITING_MOST + CLIENT_FRAME_MOST;
    }
    fn next(&mut self) -> Option<Vec<u8>> {
        let frame = self.inbox.pop_front()?;
        self.waiting -= frame.len() + FRAME_WAITING;
        Some(frame)
    }
}

#[derive(Default)]
struct HubState {
    peers: FxHashMap<u64, Peer>,
    /// Peers whose first message came and that no connection holds yet (a server's arrivals).
    arrived: VecDeque<u64>,
    listening: bool,
    /// The address a friend's invitation, accepted in Steam, leads to (the last one, until it is taken).
    invited: Option<String>,
}

/// The process's Steam client and what it received, by peer.
struct Hub {
    client: Client,
    state: Mutex<HubState>,
    /// The invitations' callback, kept registered.
    invitations: Mutex<Option<steamworks::CallbackHandle>>,
}

/// What an invitation carries, and what Steam adds to the command line of a game it starts for one: a command-line option of the
/// engine's own games.
const JOIN: &str = "--steam-join=";

/// The address a connection string (an invitation's, a command line's argument) leads to: `--steam-join=<steam id>`, `steam:<steam id>`.
pub fn address_of(connect: &str) -> Option<String> {
    let id = connect.split_whitespace().find_map(|w| w.strip_prefix(JOIN).or_else(|| w.strip_prefix("steam:")))?;
    id.parse::<u64>().ok().filter(|&id| id != 0).map(|id| format!("steam:{id}"))
}

/// A friend of this computer's Steam user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SteamFriend {
    pub id: u64,
    pub name: String,
    pub online: bool,
    /// Playing this very game now.
    pub playing: bool,
}

/// Steam started (`app`: the game's app id; `None`: `steam_appid.txt`, else 480): invitations heard from now on ([`invited`]).
pub fn start(app: Option<u32>) -> Result<(), String> {
    hub(app).map(|_| ())
}

/// This user's friends: those playing this game first, then those online, each by name.
pub fn friends() -> Result<Vec<SteamFriend>, String> {
    let hub = hub(None)?;
    let app = hub.client.utils().app_id();
    let mut out: Vec<SteamFriend> = hub
        .client
        .friends()
        .get_friends(steamworks::FriendFlags::IMMEDIATE)
        .into_iter()
        .map(|f| SteamFriend {
            id: f.id().raw(),
            name: f.name(),
            online: !matches!(f.state(), steamworks::FriendState::Offline | steamworks::FriendState::Invisible),
            playing: f.game_played().is_some_and(|g| g.game.app_id() == app),
        })
        .collect();
    out.sort_by(|a, b| (b.playing, b.online).cmp(&(a.playing, a.online)).then_with(|| a.name.cmp(&b.name)));
    Ok(out)
}

/// Friend `id` invited to the game hosted here (a [`SteamListener`] started): Steam tells it, and starts the game, or calls [`invited`] in
/// the one it runs, once it accepts.
pub fn invite(id: u64) -> Result<(), String> {
    let hub = hub(None)?;
    if !hub.state.lock().unwrap().listening {
        return Err("no game hosted on Steam here".into());
    }
    let me = hub.client.user().steam_id().raw();
    hub.client.friends().get_friend(SteamId::from_raw(id)).invite_user_to_game(&format!("{JOIN}{me}"));
    Ok(())
}

/// The address (`steam:<id>`) of the game a friend invited this user to, once accepted in Steam (or "Join game" chosen on a friend
/// hosting); `None`: none since the last call. Runs Steam's callbacks. Steam started first ([`start`]).
pub fn invited() -> Option<String> {
    let hub = hub(None).ok()?;
    hub.client.run_callbacks();
    hub.state.lock().unwrap().invited.take()
}

/// The language the player chose in Steam for this game, Steam's own code as it gives it (`ISteamApps::GetCurrentGameLanguage`: `"english"`,
/// `"french"`, `"schinese"`…). `None`: Steam not running, its client not opened, or no language told. Opens Steam as [`start`] does if nothing
/// has yet (the one client of the process, which its networking uses after): Steam not running then, it stays closed to this run, as it does
/// for the other Steam functions.
pub fn game_language() -> Option<String> {
    told(hub(None).ok()?.client.apps().current_game_language())
}

/// A language Steam tells: none if empty.
fn told(language: String) -> Option<String> {
    let language = language.trim();
    (!language.is_empty()).then(|| language.to_string())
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
        let hub = Arc::new(Hub { client, state: Mutex::new(HubState::default()), invitations: Mutex::new(None) });
        {
            let weak = Arc::downgrade(&hub);
            let heard = hub.client.register_callback(move |r: steamworks::GameRichPresenceJoinRequested| {
                if let (Some(hub), Some(address)) = (weak.upgrade(), address_of(&r.connect)) {
                    hub.state.lock().unwrap().invited = Some(address);
                }
            });
            *hub.invitations.lock().unwrap() = Some(heard);
        }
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
                p.take(kind, body, listening);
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
        self.hub.state.lock().unwrap().peers.get_mut(&self.peer)?.next()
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
        // ("Join game" on this user in its friends' lists)
        hub.client.friends().set_rich_presence("connect", Some(&format!("{JOIN}{id}")));
        Ok(Self { hub, id })
    }

    /// Its Steam id.
    pub fn steam_id(&self) -> u64 {
        self.id
    }
}

impl Drop for SteamListener {
    fn drop(&mut self) {
        self.hub.state.lock().unwrap().listening = false;
        self.hub.client.friends().set_rich_presence("connect", None);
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

    #[test]
    fn an_invitation_leads_to_its_host() {
        assert_eq!(address_of("--steam-join=76561197960287930").as_deref(), Some("steam:76561197960287930"));
        assert_eq!(address_of("+x steam:42 y").as_deref(), Some("steam:42"));
        assert_eq!((address_of("--steam-join=me"), address_of("steam:0"), address_of("")), (None, None, None));
    }

    #[test]
    fn a_peers_pieces_make_its_frames_within_their_bounds() {
        let mut p = Peer::default();
        p.take(MORE, &[1, 2], true);
        p.take(LAST, &[3], true);
        p.take(WHOLE, &[4], true);
        assert_eq!((p.next(), p.next(), p.next(), p.waiting), (Some(vec![1, 2, 3]), Some(vec![4]), None, 0));
        let piece = vec![0; PIECE];
        (0..8).for_each(|_| p.take(MORE, &piece, true));
        assert!(p.closed && p.partial.is_empty(), "a frame of 2 MB from a client");
        let (mut p, mut server) = (Peer::default(), Peer::default());
        for _ in 0..64 {
            p.take(WHOLE, &piece, true);
            server.take(WHOLE, &piece, false);
        }
        assert!(p.closed && p.waiting <= CLIENT_WAITING_MOST + CLIENT_FRAME_MOST + PIECE + FRAME_WAITING, "{} held", p.waiting);
        assert!(!server.closed && server.inbox.len() == 64, "a server's own frames all wait");
    }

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

#[cfg(test)]
mod language_tests {
    use super::{game_language, told};

    #[test]
    fn a_language_steam_tells_is_given_as_it_is_and_none_when_empty() {
        assert_eq!(told("french".into()).as_deref(), Some("french"));
        assert_eq!(told("schinese".into()).as_deref(), Some("schinese"));
        assert_eq!(told(String::new()), None);
        assert_eq!(told("  ".into()), None);
    }

    #[test]
    #[ignore = "opens the Steam client of this computer, if it runs"]
    fn the_game_language_never_fails() {
        // (Steam not running: none; running: its code, never empty)
        if let Some(l) = game_language() {
            assert!(!l.is_empty());
        }
    }
}
