//! Where a world's save is kept ([`WorldStore`]: records by key, the oracle's `ServerStore`): in memory (tests), or in a file of its own
//! (`SqliteStore`, the `sqlite` feature: one database a world, in WAL mode, its records deflated). The simulation's thread never writes:
//! [`Threaded`] hands the records to a thread that writes them, each save in one transaction.

use std::collections::BTreeMap;

/// Records by key, read whole when a world is loaded, written by difference when it is saved.
pub trait WorldStore: Send {
    /// Every record (none: a world never saved).
    fn load(&mut self) -> Result<Vec<(String, Vec<u8>)>, String>;
    /// Records written and records gone, all or none of them.
    fn commit(&mut self, put: Vec<(String, Vec<u8>)>, gone: Vec<String>) -> Result<(), String>;
    /// What went wrong since the last call (or [`Self::flush`]) with a commit already taken, without waiting: what was committed after it is
    /// not written either, until this is asked.
    fn failed(&mut self) -> Option<String> {
        None
    }
    /// Wait for what was committed to be written; what went wrong since the last call, if anything.
    fn flush(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// Records kept in memory, shared by its clones.
#[derive(Debug, Clone, Default)]
pub struct MemoryStore(pub std::sync::Arc<std::sync::Mutex<BTreeMap<String, Vec<u8>>>>);

impl WorldStore for MemoryStore {
    fn load(&mut self) -> Result<Vec<(String, Vec<u8>)>, String> {
        Ok(self.0.lock().map_err(|e| e.to_string())?.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
    }
    fn commit(&mut self, put: Vec<(String, Vec<u8>)>, gone: Vec<String>) -> Result<(), String> {
        let mut m = self.0.lock().map_err(|e| e.to_string())?;
        for k in gone {
            m.remove(&k);
        }
        m.extend(put);
        Ok(())
    }
}

/// A store written by a thread of its own: a commit returns at once.
#[cfg(not(target_arch = "wasm32"))]
pub struct Threaded {
    jobs: Option<std::sync::mpsc::Sender<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
    failed: std::sync::Arc<std::sync::Mutex<Option<String>>>,
}

#[cfg(not(target_arch = "wasm32"))]
type Answer<T> = std::sync::mpsc::Sender<Result<T, String>>;

#[cfg(not(target_arch = "wasm32"))]
enum Job {
    Load(Answer<Vec<(String, Vec<u8>)>>),
    Commit(Vec<(String, Vec<u8>)>, Vec<String>),
    Flush(Answer<()>),
}

#[cfg(not(target_arch = "wasm32"))]
impl Threaded {
    pub fn new(mut store: Box<dyn WorldStore>) -> Self {
        let (jobs, inbox) = std::sync::mpsc::channel::<Job>();
        let failed: std::sync::Arc<std::sync::Mutex<Option<String>>> = Default::default();
        let told = std::sync::Arc::clone(&failed);
        let thread = std::thread::Builder::new()
            .name("tp-save".into())
            .spawn(move || {
                while let Ok(job) = inbox.recv() {
                    match job {
                        Job::Load(to) => drop(to.send(store.load())),
                        // (after one that failed, a difference from it would leave a save of two times)
                        Job::Commit(..) if told.lock().unwrap().is_some() => {}
                        Job::Commit(put, gone) => {
                            if let Err(e) = store.commit(put, gone) {
                                eprintln!("the save was not written: {e}");
                                *told.lock().unwrap() = Some(e);
                            }
                        }
                        Job::Flush(to) => {
                            let failed = told.lock().unwrap().take();
                            drop(to.send(failed.map_or_else(|| store.flush(), Err)));
                        }
                    }
                }
            })
            .expect("the save's thread");
        Self { jobs: Some(jobs), thread: Some(thread), failed }
    }

    fn ask<T>(&self, job: impl FnOnce(Answer<T>) -> Job) -> Result<T, String> {
        let (to, from) = std::sync::mpsc::channel();
        let gone = || "the save's thread stopped".to_string();
        self.jobs.as_ref().ok_or_else(gone)?.send(job(to)).map_err(|_| gone())?;
        from.recv().map_err(|_| gone())?
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl WorldStore for Threaded {
    fn load(&mut self) -> Result<Vec<(String, Vec<u8>)>, String> {
        self.ask(Job::Load)
    }
    fn commit(&mut self, put: Vec<(String, Vec<u8>)>, gone: Vec<String>) -> Result<(), String> {
        let jobs = self.jobs.as_ref().ok_or("the save's thread stopped")?;
        jobs.send(Job::Commit(put, gone)).map_err(|_| "the save's thread stopped".to_string())
    }
    fn failed(&mut self) -> Option<String> {
        self.failed.lock().unwrap().take()
    }
    fn flush(&mut self) -> Result<(), String> {
        self.ask(Job::Flush)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for Threaded {
    fn drop(&mut self) {
        // (what was committed written before the process goes)
        self.jobs.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// A world's database: one file, `records(key, value)`, deflated values, WAL.
#[cfg(all(feature = "sqlite", not(target_arch = "wasm32")))]
pub struct SqliteStore {
    db: rusqlite::Connection,
}

#[cfg(all(feature = "sqlite", not(target_arch = "wasm32")))]
impl SqliteStore {
    /// The database at `path`, made with its folder when it is not there.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let why = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| why(&e))?;
        }
        let db = rusqlite::Connection::open(path).map_err(|e| why(&e))?;
        db.busy_timeout(std::time::Duration::from_secs(5)).map_err(|e| why(&e))?;
        db.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS records(key TEXT PRIMARY KEY, value BLOB NOT NULL) WITHOUT ROWID;",
        )
        .map_err(|e| why(&e))?;
        Ok(Self { db })
    }
}

#[cfg(all(feature = "sqlite", not(target_arch = "wasm32")))]
impl WorldStore for SqliteStore {
    fn load(&mut self) -> Result<Vec<(String, Vec<u8>)>, String> {
        use std::io::Read as _;
        let mut q = self.db.prepare("SELECT key, value FROM records").map_err(|e| e.to_string())?;
        let rows = q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))).map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for row in rows {
            let (key, packed) = row.map_err(|e| e.to_string())?;
            let mut value = Vec::new();
            flate2::read::DeflateDecoder::new(&packed[..]).read_to_end(&mut value).map_err(|e| format!("{key}: {e}"))?;
            out.push((key, value));
        }
        Ok(out)
    }

    fn commit(&mut self, put: Vec<(String, Vec<u8>)>, gone: Vec<String>) -> Result<(), String> {
        use std::io::Write as _;
        let tx = self.db.transaction().map_err(|e| e.to_string())?;
        {
            let mut del = tx.prepare_cached("DELETE FROM records WHERE key = ?1").map_err(|e| e.to_string())?;
            for k in &gone {
                del.execute([k]).map_err(|e| e.to_string())?;
            }
            let mut ins = tx.prepare_cached("INSERT OR REPLACE INTO records(key, value) VALUES(?1, ?2)").map_err(|e| e.to_string())?;
            for (k, v) in &put {
                let mut z = flate2::write::DeflateEncoder::new(Vec::with_capacity(v.len() / 3 + 16), flate2::Compression::new(4));
                z.write_all(v).map_err(|e| e.to_string())?;
                let z = z.finish().map_err(|e| e.to_string())?;
                ins.execute(rusqlite::params![k, z]).map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())
    }
}

/// The store of the world saved at `path`, written by a thread of its own.
#[cfg(all(feature = "sqlite", not(target_arch = "wasm32")))]
pub fn open_world(path: impl AsRef<std::path::Path>) -> Result<Box<dyn WorldStore>, String> {
    Ok(Box::new(Threaded::new(Box::new(SqliteStore::open(path)?))))
}

#[cfg(all(test, feature = "sqlite", not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn a_worlds_records_are_read_back_from_its_file() {
        let path = std::env::temp_dir().join(format!("tp-store-{}.tpw", std::process::id()));
        let clean = || {
            for ext in ["", "-wal", "-shm"] {
                let _ = std::fs::remove_file(format!("{}{ext}", path.display()));
            }
        };
        clean();
        {
            let mut s = open_world(&path).unwrap();
            assert!(s.load().unwrap().is_empty());
            s.commit(vec![("a".into(), vec![1; 5000]), ("b".into(), vec![2])], Vec::new()).unwrap();
            s.commit(vec![("a".into(), vec![3; 10])], vec!["b".into()]).unwrap();
            s.flush().unwrap();
        }
        let mut s = open_world(&path).unwrap();
        assert_eq!(s.load().unwrap(), vec![("a".to_string(), vec![3; 10])]);
        drop(s);
        clean();
    }
}
