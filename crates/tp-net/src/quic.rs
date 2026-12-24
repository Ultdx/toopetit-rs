//! QUIC (`quinn`), the native transport: a `tokio` runtime on threads of its own, one bidirectional stream a connection carrying
//! length-prefixed frames (reliable, in order); polled from the game's or the server's loop by [`Connection`] and [`Listener`], which
//! never block. The server's certificate is made at start and self-signed; the client checks nothing of it (a game's server, its
//! address given by the player: the link is encrypted, the server not authenticated).

use std::collections::VecDeque;
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use tokio::sync::mpsc;

use crate::protocol::{CLIENT_FRAME_MOST, CLIENT_WAITING_MOST, FRAME_WAITING};
use crate::transport::{Connection, Listener};

/// The largest frame either side reads (bytes): beyond, the connection is closed.
pub const FRAME_MOST: usize = 64 << 20;
/// The protocol's name in the TLS handshake (ALPN).
const ALPN: &[u8] = b"toopetit/1";

fn runtime() -> Arc<tokio::runtime::Runtime> {
    static RT: std::sync::OnceLock<Arc<tokio::runtime::Runtime>> = std::sync::OnceLock::new();
    Arc::clone(RT.get_or_init(|| {
        Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .thread_name("tp-net-quic")
                .enable_all()
                .build()
                .expect("the network's runtime"),
        )
    }))
}

fn transport_config() -> Arc<quinn::TransportConfig> {
    let mut t = quinn::TransportConfig::default();
    t.keep_alive_interval(Some(Duration::from_secs(4)));
    t.max_idle_timeout(Some(Duration::from_secs(20).try_into().expect("idle timeout")));
    // (a state of the world can be large: windows of a few MB, the latency of a link over the internet)
    t.stream_receive_window((8u32 << 20).into());
    t.receive_window((16u32 << 20).into());
    t.send_window(16 << 20);
    Arc::new(t)
}

struct Shared {
    inbox: Mutex<VecDeque<Vec<u8>>>,
    /// What waits in `inbox` (bytes, `FRAME_WAITING` a frame), and the word that some of it was read.
    waiting: AtomicUsize,
    read: tokio::sync::Notify,
    buffered: AtomicUsize,
    closed: AtomicBool,
}

/// One QUIC connection, polled.
pub struct QuicConnection {
    shared: Arc<Shared>,
    out: mpsc::UnboundedSender<Vec<u8>>,
    conn: quinn::Connection,
    remote: SocketAddr,
}

impl QuicConnection {
    /// `most`: the largest frame taken from the other side (nothing is held for a longer one). `waiting`: the frames held before they are
    /// read, at most (bytes): past it the other side's wait where they are, its stream's window closed.
    fn start(conn: quinn::Connection, send: quinn::SendStream, mut recv: quinn::RecvStream, most: usize, waiting: usize) -> Self {
        let shared = Arc::new(Shared {
            inbox: Mutex::new(VecDeque::new()),
            waiting: AtomicUsize::new(0),
            read: tokio::sync::Notify::new(),
            buffered: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
        });
        let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
        let rt = runtime();
        {
            let shared = Arc::clone(&shared);
            rt.spawn(async move {
                let mut send = send;
                while let Some(frame) = rx.recv().await {
                    let n = frame.len();
                    let ok = send.write_all(&(n as u32).to_le_bytes()).await.is_ok() && send.write_all(&frame).await.is_ok();
                    shared.buffered.fetch_sub(n, Ordering::AcqRel);
                    if !ok {
                        break;
                    }
                }
                let _ = send.finish();
                shared.closed.store(true, Ordering::Release);
            });
        }
        {
            let shared = Arc::clone(&shared);
            rt.spawn(async move {
                loop {
                    while shared.waiting.load(Ordering::Acquire) > waiting {
                        if shared.closed.load(Ordering::Acquire) {
                            return;
                        }
                        shared.read.notified().await;
                    }
                    let mut len = [0u8; 4];
                    if recv.read_exact(&mut len).await.is_err() {
                        break;
                    }
                    let n = u32::from_le_bytes(len) as usize;
                    if n > most {
                        break;
                    }
                    let mut frame = vec![0u8; n];
                    if recv.read_exact(&mut frame).await.is_err() {
                        break;
                    }
                    shared.waiting.fetch_add(n + FRAME_WAITING, Ordering::AcqRel);
                    shared.inbox.lock().unwrap().push_back(frame);
                }
                shared.closed.store(true, Ordering::Release);
            });
        }
        let remote = conn.remote_address();
        Self { shared, out: tx, conn, remote }
    }

    /// A connection to the server at `address` (`host:port`), its stream open; waits `timeout` at most.
    pub fn connect(address: &str, timeout: Duration) -> Result<Self, String> {
        let addr = address.to_socket_addrs().map_err(|e| format!("{address}: {e}"))?.next().ok_or_else(|| format!("{address}: no address"))?;
        let rt = runtime();
        rt.block_on(async move {
            let bind: SocketAddr = if addr.is_ipv6() { "[::]:0".parse().unwrap() } else { "0.0.0.0:0".parse().unwrap() };
            let mut endpoint = quinn::Endpoint::client(bind).map_err(|e| format!("endpoint: {e}"))?;
            endpoint.set_default_client_config(client_config()?);
            let connecting = endpoint.connect(addr, "toopetit").map_err(|e| format!("connect: {e}"))?;
            let conn = tokio::time::timeout(timeout, connecting).await.map_err(|_| format!("{address}: no answer"))?.map_err(|e| format!("{address}: {e}"))?;
            let (send, recv) = conn.open_bi().await.map_err(|e| format!("stream: {e}"))?;
            Ok(Self::start(conn, send, recv, FRAME_MOST, usize::MAX))
        })
    }
}

impl Connection for QuicConnection {
    fn send(&mut self, frame: Vec<u8>) -> bool {
        if self.shared.closed.load(Ordering::Acquire) {
            return false;
        }
        self.shared.buffered.fetch_add(frame.len(), Ordering::AcqRel);
        self.out.send(frame).is_ok()
    }
    fn recv(&mut self) -> Option<Vec<u8>> {
        let frame = self.shared.inbox.lock().unwrap().pop_front()?;
        self.shared.waiting.fetch_sub(frame.len() + FRAME_WAITING, Ordering::AcqRel);
        self.shared.read.notify_one();
        Some(frame)
    }
    fn buffered(&self) -> usize {
        self.shared.buffered.load(Ordering::Acquire)
    }
    fn is_open(&self) -> bool {
        !self.shared.closed.load(Ordering::Acquire) && self.conn.close_reason().is_none()
    }
    fn close(&mut self, reason: &str) {
        self.shared.closed.store(true, Ordering::Release);
        self.shared.read.notify_one();
        self.conn.close(0u32.into(), reason.as_bytes());
    }
    fn closed_for(&self) -> Option<String> {
        match self.conn.close_reason()? {
            quinn::ConnectionError::ApplicationClosed(c) if !c.reason.is_empty() => Some(String::from_utf8_lossy(&c.reason).into_owned()),
            _ => None,
        }
    }
    fn remote(&self) -> String {
        self.remote.to_string()
    }
}

impl Drop for QuicConnection {
    fn drop(&mut self) {
        // (its reader may wait for some of its frames to be read)
        self.shared.closed.store(true, Ordering::Release);
        self.shared.read.notify_one();
    }
}

/// A QUIC server's endpoint: the connections that arrived, polled.
pub struct QuicListener {
    arrived: Arc<Mutex<VecDeque<QuicConnection>>>,
    local: SocketAddr,
    _endpoint: quinn::Endpoint,
}

impl QuicListener {
    /// Listening on `address` (`0.0.0.0:7777`: every interface), a certificate made for it.
    pub fn bind(address: &str) -> Result<Self, String> {
        let addr = address.to_socket_addrs().map_err(|e| format!("{address}: {e}"))?.next().ok_or_else(|| format!("{address}: no address"))?;
        let rt = runtime();
        let config = server_config()?;
        let endpoint = rt.block_on(async { quinn::Endpoint::server(config, addr) }).map_err(|e| format!("{address}: {e}"))?;
        let local = endpoint.local_addr().map_err(|e| e.to_string())?;
        let arrived = Arc::new(Mutex::new(VecDeque::new()));
        {
            let (endpoint, arrived) = (endpoint.clone(), Arc::clone(&arrived));
            rt.spawn(async move {
                while let Some(incoming) = endpoint.accept().await {
                    let arrived = Arc::clone(&arrived);
                    tokio::spawn(async move {
                        let Ok(conn) = incoming.await else { return };
                        // (the client's stream: opened by its first frame, its hello)
                        let Ok(Ok((send, recv))) = tokio::time::timeout(Duration::from_secs(10), conn.accept_bi()).await else { return };
                        arrived.lock().unwrap().push_back(QuicConnection::start(conn, send, recv, CLIENT_FRAME_MOST, CLIENT_WAITING_MOST));
                    });
                }
            });
        }
        Ok(Self { arrived, local, _endpoint: endpoint })
    }

    /// The address it listens on (its port, when it was 0).
    pub fn local_addr(&self) -> SocketAddr {
        self.local
    }
}

impl Listener for QuicListener {
    fn accept(&mut self) -> Option<Box<dyn Connection>> {
        let c = self.arrived.lock().unwrap().pop_front()?;
        Some(Box::new(c))
    }
    fn local(&self) -> String {
        format!("quic://{}", self.local)
    }
}

#[allow(deprecated)]
fn provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn server_config() -> Result<quinn::ServerConfig, String> {
    let cert = rcgen::generate_simple_self_signed(vec!["toopetit".into(), "localhost".into()]).map_err(|e| format!("certificate: {e}"))?;
    let der = cert.cert.der().clone();
    let key = rustls::pki_types::PrivateKeyDer::Pkcs8(rustls::pki_types::PrivatePkcs8KeyDer::from(cert.key_pair.serialize_der()));
    let mut tls = rustls::ServerConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| format!("TLS: {e}"))?
        .with_no_client_auth()
        .with_single_cert(vec![der], key)
        .map_err(|e| format!("TLS: {e}"))?;
    tls.alpn_protocols = vec![ALPN.to_vec()];
    let crypto = QuicServerConfig::try_from(tls).map_err(|e| format!("QUIC: {e}"))?;
    let mut c = quinn::ServerConfig::with_crypto(Arc::new(crypto));
    c.transport_config(transport_config());
    Ok(c)
}

fn client_config() -> Result<quinn::ClientConfig, String> {
    let mut tls = rustls::ClientConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| format!("TLS: {e}"))?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AnyServer(provider())))
        .with_no_client_auth();
    tls.alpn_protocols = vec![ALPN.to_vec()];
    let crypto = QuicClientConfig::try_from(tls).map_err(|e| format!("QUIC: {e}"))?;
    let mut c = quinn::ClientConfig::new(Arc::new(crypto));
    c.transport_config(transport_config());
    Ok(c)
}

/// A verifier that takes any server's certificate (its signatures still checked: the handshake stays sound, its identity unknown).
#[derive(Debug)]
struct AnyServer(Arc<rustls::crypto::CryptoProvider>);

impl rustls::client::danger::ServerCertVerifier for AnyServer {
    fn verify_server_cert(
        &self,
        _end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.0.signature_verification_algorithms)
    }
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.0.signature_verification_algorithms)
    }
    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_go_both_ways_over_quic_in_order() {
        let mut server = QuicListener::bind("127.0.0.1:0").expect("bound");
        let addr = server.local_addr().to_string();
        let mut client = QuicConnection::connect(&addr, Duration::from_secs(5)).expect("connected");
        client.send(vec![1, 2, 3]);
        client.send(vec![7; 300_000]);
        let start = std::time::Instant::now();
        let mut conn = loop {
            if let Some(c) = server.accept() {
                break c;
            }
            assert!(start.elapsed().as_secs() < 5, "no connection");
            std::thread::sleep(Duration::from_millis(2));
        };
        let mut got = Vec::new();
        while got.len() < 2 && start.elapsed().as_secs() < 5 {
            if let Some(f) = conn.recv() {
                got.push(f);
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], vec![1, 2, 3]);
        assert_eq!(got[1].len(), 300_000);
        conn.send(vec![9]);
        let back = loop {
            if let Some(f) = client.recv() {
                break f;
            }
            assert!(start.elapsed().as_secs() < 5, "no answer");
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(back, vec![9]);
        client.close("done");
        let t = std::time::Instant::now();
        while conn.is_open() && t.elapsed().as_secs() < 5 {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!conn.is_open(), "the server saw the close");
    }

    #[test]
    fn a_server_takes_no_frame_over_a_clients_most() {
        let mut server = QuicListener::bind("127.0.0.1:0").expect("bound");
        let mut client = QuicConnection::connect(&server.local_addr().to_string(), Duration::from_secs(5)).expect("connected");
        client.send(vec![0; CLIENT_FRAME_MOST + 1]);
        let start = std::time::Instant::now();
        let mut conn = None;
        while start.elapsed().as_secs() < 5 && conn.as_ref().is_none_or(|c: &Box<dyn Connection>| c.is_open()) {
            conn = conn.or_else(|| server.accept());
            std::thread::sleep(Duration::from_millis(2));
        }
        let mut conn = conn.expect("a connection");
        assert!(!conn.is_open(), "closed");
        assert!(conn.recv().is_none(), "nothing of it kept");
    }

    /// Frames that nobody reads wait at the other side past a bound, and come in their order once they are read.
    #[test]
    fn frames_past_the_bound_wait_where_they_come_from() {
        let server = QuicListener::bind("127.0.0.1:0").expect("bound");
        let mut client = QuicConnection::connect(&server.local_addr().to_string(), Duration::from_secs(5)).expect("connected");
        let n = 64u8;
        for k in 0..n {
            client.send(vec![k; 512 << 10]);
        }
        let start = std::time::Instant::now();
        let mut conn = loop {
            if let Some(c) = server.arrived.lock().unwrap().pop_front() {
                break c;
            }
            assert!(start.elapsed().as_secs() < 5, "no connection");
            std::thread::sleep(Duration::from_millis(2));
        };
        std::thread::sleep(Duration::from_millis(1500));
        let held: usize = conn.shared.inbox.lock().unwrap().iter().map(Vec::len).sum();
        println!("{} KB held of {} KB sent", held >> 10, usize::from(n) * 512);
        let mut next = 0;
        while next < n {
            match conn.recv() {
                Some(f) => {
                    assert!(f.len() == 512 << 10 && f[0] == next, "frame {next} in its turn");
                    next += 1;
                }
                None => {
                    assert!(start.elapsed().as_secs() < 30 && conn.is_open(), "{next} frames came");
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
        // (one let go while frames wait: nothing of it goes on)
        for k in 0..n {
            client.send(vec![k; 512 << 10]);
        }
        std::thread::sleep(Duration::from_millis(500));
        let shared = Arc::clone(&conn.shared);
        conn.close("done");
        drop(conn);
        let t = std::time::Instant::now();
        while Arc::strong_count(&shared) > 1 {
            assert!(t.elapsed().as_secs() < 5, "{} still hold it", Arc::strong_count(&shared) - 1);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(held <= CLIENT_WAITING_MOST + CLIENT_FRAME_MOST, "{} KB held", held >> 10);
    }
}
