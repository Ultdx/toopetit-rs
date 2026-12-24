//! What the protocol expects of a transport (`transport.ts`): whole binary frames, reliable and in order, the bytes not yet gone (the
//! back-pressure), a close. Polled: nothing here blocks, a game's frame or a server's loop asks for what arrived. The adapters:
//! [`memory_pair`] (one process: tests, bots), `quic` (feature), `steam` (feature). The protocol never sees which one it is.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use web_time::{Duration, Instant};

/// One connection, either side.
pub trait Connection: Send {
    /// A frame sent whole, after the ones before it. `false`: the connection is closed (the frame is lost).
    fn send(&mut self, frame: Vec<u8>) -> bool;
    /// The next frame arrived, if any (never blocks).
    fn recv(&mut self) -> Option<Vec<u8>>;
    /// Bytes written and not yet gone to the network.
    fn buffered(&self) -> usize;
    /// Whether it is still open (a closed one may still hold frames to read).
    fn is_open(&self) -> bool;
    /// Closed, for a reason the other side may log.
    fn close(&mut self, reason: &str);
    /// The reason the other side closed it for, where the transport carries it.
    fn closed_for(&self) -> Option<String> {
        None
    }
    /// Where it comes from (an address, a Steam id), for the logs.
    fn remote(&self) -> String;
    /// Who the transport itself says is there (Steam's: checked by it), by which a server knows a player again; none for an address.
    /// It starts by one of [`VOUCHED`].
    fn identity(&self) -> Option<String> {
        None
    }
}

/// How what a transport itself says of who is there starts: a player's own secret that starts so is no one's (a guest).
pub const VOUCHED: &[&str] = &["steam:"];

/// Where a server's connections come from.
pub trait Listener: Send {
    /// A connection that just arrived, if any (never blocks).
    fn accept(&mut self) -> Option<Box<dyn Connection>>;
    /// What it listens on (an address, a Steam id), for the logs.
    fn local(&self) -> String;
}

// ── In memory: two queues of frames between the two ends of a pair.

#[derive(Default)]
struct Pipe {
    frames: Mutex<VecDeque<Vec<u8>>>,
    bytes: AtomicUsize,
}

/// One end of an in-memory pair.
pub struct MemoryConnection {
    out: Arc<Pipe>,
    inbox: Arc<Pipe>,
    closed: Arc<AtomicBool>,
    name: String,
}

/// Two connected ends: what one sends the other receives, in order.
pub fn memory_pair(name: &str) -> (MemoryConnection, MemoryConnection) {
    let (a, b) = (Arc::new(Pipe::default()), Arc::new(Pipe::default()));
    let closed = Arc::new(AtomicBool::new(false));
    (
        MemoryConnection { out: Arc::clone(&a), inbox: Arc::clone(&b), closed: Arc::clone(&closed), name: format!("{name}:a") },
        MemoryConnection { out: b, inbox: a, closed, name: format!("{name}:b") },
    )
}

impl Connection for MemoryConnection {
    fn send(&mut self, frame: Vec<u8>) -> bool {
        if self.closed.load(Ordering::Acquire) {
            return false;
        }
        self.out.bytes.fetch_add(frame.len(), Ordering::AcqRel);
        self.out.frames.lock().unwrap().push_back(frame);
        true
    }
    fn recv(&mut self) -> Option<Vec<u8>> {
        let f = self.inbox.frames.lock().unwrap().pop_front()?;
        self.inbox.bytes.fetch_sub(f.len(), Ordering::AcqRel);
        Some(f)
    }
    fn buffered(&self) -> usize {
        self.out.bytes.load(Ordering::Acquire)
    }
    fn is_open(&self) -> bool {
        !self.closed.load(Ordering::Acquire)
    }
    fn close(&mut self, _reason: &str) {
        self.closed.store(true, Ordering::Release);
    }
    fn remote(&self) -> String {
        self.name.clone()
    }
}

/// A listener whose connections are made in the same process ([`MemoryHub::connect`]).
#[derive(Clone, Default)]
pub struct MemoryHub {
    waiting: Arc<Mutex<VecDeque<MemoryConnection>>>,
    count: Arc<AtomicUsize>,
}

impl MemoryHub {
    pub fn new() -> Self {
        Self::default()
    }
    /// A client's end of a new connection; the server's waits for [`Listener::accept`].
    pub fn connect(&self) -> MemoryConnection {
        let n = self.count.fetch_add(1, Ordering::AcqRel);
        let (server, client) = memory_pair(&format!("memory-{n}"));
        self.waiting.lock().unwrap().push_back(server);
        client
    }
    /// The server's side, to give to a server.
    pub fn listener(&self) -> MemoryListener {
        MemoryListener { hub: self.clone() }
    }
}

pub struct MemoryListener {
    hub: MemoryHub,
}

impl Listener for MemoryListener {
    fn accept(&mut self) -> Option<Box<dyn Connection>> {
        let c = self.hub.waiting.lock().unwrap().pop_front()?;
        Some(Box::new(c))
    }
    fn local(&self) -> String {
        "memory".into()
    }
}

/// A connection delayed by `ms` each way (`delayed`): a network felt on one's own machine. Frames keep their order.
pub struct Delayed<C: Connection> {
    inner: C,
    delay: Duration,
    out: VecDeque<(Instant, Vec<u8>)>,
    inbox: VecDeque<(Instant, Vec<u8>)>,
    held: usize,
}

impl<C: Connection> Delayed<C> {
    pub fn new(inner: C, ms: f64) -> Self {
        Self { inner, delay: Duration::from_secs_f64(ms.max(0.0) / 1000.0), out: VecDeque::new(), inbox: VecDeque::new(), held: 0 }
    }
    fn pump(&mut self) {
        let now = Instant::now();
        while self.out.front().is_some_and(|(t, _)| *t <= now) {
            let (_, f) = self.out.pop_front().unwrap();
            self.held -= f.len();
            self.inner.send(f);
        }
        while let Some(f) = self.inner.recv() {
            self.inbox.push_back((now + self.delay, f));
        }
    }
}

impl<C: Connection> Connection for Delayed<C> {
    fn send(&mut self, frame: Vec<u8>) -> bool {
        if !self.inner.is_open() {
            return false;
        }
        self.held += frame.len();
        self.out.push_back((Instant::now() + self.delay, frame));
        self.pump();
        true
    }
    fn recv(&mut self) -> Option<Vec<u8>> {
        self.pump();
        if self.inbox.front().is_some_and(|(t, _)| *t <= Instant::now()) { self.inbox.pop_front().map(|(_, f)| f) } else { None }
    }
    fn buffered(&self) -> usize {
        self.held + self.inner.buffered()
    }
    fn is_open(&self) -> bool {
        self.inner.is_open()
    }
    fn close(&mut self, reason: &str) {
        self.inner.close(reason);
    }
    fn closed_for(&self) -> Option<String> {
        self.inner.closed_for()
    }
    fn remote(&self) -> String {
        self.inner.remote()
    }
}

impl Connection for Box<dyn Connection> {
    fn send(&mut self, frame: Vec<u8>) -> bool {
        (**self).send(frame)
    }
    fn recv(&mut self) -> Option<Vec<u8>> {
        (**self).recv()
    }
    fn buffered(&self) -> usize {
        (**self).buffered()
    }
    fn is_open(&self) -> bool {
        (**self).is_open()
    }
    fn close(&mut self, reason: &str) {
        (**self).close(reason)
    }
    fn closed_for(&self) -> Option<String> {
        (**self).closed_for()
    }
    fn remote(&self) -> String {
        (**self).remote()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_keeps_order_and_counts_its_bytes() {
        let hub = MemoryHub::new();
        let mut client = hub.connect();
        let mut server = hub.listener().accept().unwrap();
        client.send(vec![1, 2, 3]);
        client.send(vec![4]);
        assert_eq!(client.buffered(), 4);
        assert_eq!(server.recv(), Some(vec![1, 2, 3]));
        assert_eq!(server.recv(), Some(vec![4]));
        assert_eq!(server.recv(), None);
        assert_eq!(client.buffered(), 0);
        server.close("bye");
        assert!(!client.is_open());
        assert!(!client.send(vec![5]));
    }
}
