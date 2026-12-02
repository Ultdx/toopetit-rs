//! Columns generated out of the step (the oracle's generation workers, `ChunkPool`, and their `feed`/`arrive`): long-lived
//! threads, each its own terrain job made once with the reliefs' shared parts (`ReliefParts`: its first relief costs what the
//! next ones do), fed column requests by the stream nearest first and a few per thread at a time (`ChunkPool`'s 4 columns
//! waiting per worker), the columns taken as they arrive (`TerrainStream::take_arrivals`). A request carries the craters
//! made so far; those made after it are carved at its arrival (`carveColumn`). Native only: wasm32 has no threads here, its
//! columns are made in the step as before.

use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use glam::DVec3;
use rustc_hash::FxHashSet;
use tp_scene::{ReliefParts, TerrainChunkJob};
use tp_voxel::{BRICK_CELLS, BrickKey, Palette};

use crate::column_copy::ColumnCopy;
use crate::terrain_stream::{CraterRecord, TerrainColumn, TerrainGenConfig, TerrainStream};

/// Columns waiting per thread (`ChunkPool`: 4 per worker for the simulation): asked a few at a time, the nearest stay first
/// when the focus moves.
pub const WAITING_PER_THREAD: usize = 4;

enum Ask {
    Column {
        cx: i32,
        cz: i32,
        craters: Arc<[CraterRecord]>,
        /// Its copy when it left (decoded here instead of generated).
        copy: Option<Arc<ColumnCopy>>,
        snow_depth: f64,
        snow_floor: f64,
        snow_was: f64,
    },
    SnowBricks {
        cx: i32,
        cz: i32,
        y_base: i32,
        height: i32,
        snow_depth: f64,
        snow_floor: f64,
        snow_was: f64,
    },
}

/// A column made by the pool (`None`: its making panicked; asked again by the next stream), with the number of craters it was
/// carved by.
pub(crate) struct Made {
    pub cx: i32,
    pub cz: i32,
    pub column: Option<TerrainColumn>,
    pub craters: usize,
}

/// A `snow_bricks` reply from the pool (`ChunkPool.snowBricks`, phase 32.4).
pub(crate) struct SnowMade {
    pub cx: i32,
    pub cz: i32,
    pub y_base: i32,
    pub height: i32,
    pub bricks: Option<Vec<(BrickKey, Box<[u8; BRICK_CELLS]>)>>,
}

/// The threads that make the terrain's columns.
pub struct ColumnPool {
    asks: Option<Sender<Ask>>,
    made: Receiver<Made>,
    snow_made: Receiver<SnowMade>,
    threads: Vec<JoinHandle<()>>,
    /// The columns asked and not taken yet.
    pub(crate) waiting: FxHashSet<(i32, i32)>,
    /// The craters as last sent, kept while the list does not change (a copy per request otherwise).
    craters: Arc<[CraterRecord]>,
    /// The columns its threads made, the nanoseconds they took, and those whose making panicked.
    work: Arc<[AtomicU64; 3]>,
    /// Set as it is dropped: its threads leave the requests still queued.
    stop: Arc<AtomicBool>,
}

impl ColumnPool {
    /// `threads` threads (0: half the machine's, 2 to 6), each its own job of the terrain of `cfg`.
    pub fn start(
        threads: usize,
        cfg: &TerrainGenConfig,
        palette: &Arc<Palette>,
        parts: Option<ReliefParts>,
        origin: DVec3,
    ) -> Self {
        let n = if threads > 0 {
            threads
        } else {
            std::thread::available_parallelism().map_or(4, |n| n.get() / 2).clamp(2, 6)
        };
        let (ask_tx, ask_rx) = mpsc::channel::<Ask>();
        let (made_tx, made_rx) = mpsc::channel::<Made>();
        let (snow_tx, snow_rx) = mpsc::channel::<SnowMade>();
        let ask_rx = Arc::new(Mutex::new(ask_rx));
        let work: Arc<[AtomicU64; 3]> = Arc::new([AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)]);
        let stop = Arc::new(AtomicBool::new(false));
        let threads = (0..n)
            .map(|i| {
                let asks = Arc::clone(&ask_rx);
                let made = made_tx.clone();
                let snow_made = snow_tx.clone();
                let cfg = cfg.clone();
                let palette = Arc::clone(palette);
                let parts = parts.clone();
                let work = Arc::clone(&work);
                let stop = Arc::clone(&stop);
                std::thread::Builder::new()
                    .name(format!("columns-{i}"))
                    .spawn(move || {
                        let new_job = || {
                            let mut job =
                                TerrainChunkJob::new(cfg.spec.clone(), cfg.seed, cfg.prefabs.clone(), (*palette).clone());
                            job.set_relief_parts(parts.clone());
                            job.exclusions = cfg.exclusions.clone();
                            job.carves = cfg.carves.clone();
                            job
                        };
                        let mut job = new_job();
                        loop {
                            // (the lock held only to take one request: the others wait for theirs meanwhile)
                            let ask = match asks.lock() {
                                Ok(rx) => rx.recv(),
                                Err(_) => return,
                            };
                            let Ok(ask) = ask else { return };
                            if stop.load(Ordering::Relaxed) {
                                return;
                            }
                            match ask {
                                Ask::Column { cx, cz, craters, copy, snow_depth, snow_floor, snow_was } => {
                                    job.snow_was = job.snow_was.max(snow_was);
                                    job.set_snow(snow_depth, snow_floor);
                                    let t = std::time::Instant::now();
                                    // (a panic in the generator: the column comes back empty-handed and is asked again later, its
                                    // job made anew; never a column waited for forever)
                                    let column = catch_unwind(AssertUnwindSafe(|| match &copy {
                                        Some(c) => TerrainStream::column_from_copy(c, origin, cx, cz, &craters, 0),
                                        None => TerrainStream::build_column_with_job(
                                            Some(&mut job),
                                            origin,
                                            &palette,
                                            cx,
                                            cz,
                                            &craters,
                                            0,
                                        ),
                                    }))
                                    .ok();
                                    if column.is_some() {
                                        work[0].fetch_add(1, Ordering::Relaxed);
                                        work[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                    } else {
                                        work[2].fetch_add(1, Ordering::Relaxed);
                                        job = new_job();
                                    }
                                    let m = Made { cx, cz, column, craters: craters.len() };
                                    if made.send(m).is_err() {
                                        return;
                                    }
                                }
                                Ask::SnowBricks { cx, cz, y_base, height, snow_depth, snow_floor, snow_was } => {
                                    job.snow_was = job.snow_was.max(snow_was);
                                    job.set_snow(snow_depth, snow_floor);
                                    let bricks = catch_unwind(AssertUnwindSafe(|| {
                                        job.snow_bricks(cx, cz, y_base, height).ok()
                                    }))
                                    .ok()
                                    .flatten();
                                    if bricks.is_none() {
                                        job = new_job();
                                    }
                                    if snow_made.send(SnowMade { cx, cz, y_base, height, bricks }).is_err() {
                                        return;
                                    }
                                }
                            }
                        }
                    })
                    .expect("column thread")
            })
            .collect();
        Self {
            asks: Some(ask_tx),
            made: made_rx,
            snow_made: snow_rx,
            threads,
            waiting: FxHashSet::default(),
            craters: Arc::from([]),
            work,
            stop,
        }
    }

    /// The columns its threads made, and the mean milliseconds of one.
    pub fn made(&self) -> (u64, f64) {
        let n = self.work[0].load(Ordering::Relaxed);
        (n, self.work[1].load(Ordering::Relaxed) as f64 / 1e6 / n.max(1) as f64)
    }

    /// The columns whose making panicked (asked again).
    pub fn failed(&self) -> u64 {
        self.work[2].load(Ordering::Relaxed)
    }

    /// How many threads it has.
    pub fn size(&self) -> usize {
        self.threads.len()
    }

    /// How many more columns it can be asked now.
    pub(crate) fn room(&self) -> usize {
        (self.size() * WAITING_PER_THREAD).saturating_sub(self.waiting.len())
    }

    /// Ask for a column, with the craters made so far (and its copy, if it left) and current snow state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ask(
        &mut self,
        cx: i32,
        cz: i32,
        craters: &[CraterRecord],
        copy: Option<Arc<ColumnCopy>>,
        snow_depth: f64,
        snow_floor: f64,
        snow_was: f64,
    ) {
        if !self.waiting.insert((cx, cz)) {
            return;
        }
        if self.craters.len() != craters.len() {
            self.craters = Arc::from(craters);
        }
        if let Some(tx) = &self.asks {
            let _ = tx.send(Ask::Column {
                cx,
                cz,
                craters: Arc::clone(&self.craters),
                copy,
                snow_depth,
                snow_floor,
                snow_was,
            });
        }
    }

    /// Ask a worker thread for `snow_bricks(cx, cz, y_base, height)` at the current snow state (`chunk-pool.ts:160`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ask_snow_bricks(
        &mut self,
        cx: i32,
        cz: i32,
        y_base: i32,
        height: i32,
        snow_depth: f64,
        snow_floor: f64,
        snow_was: f64,
    ) -> bool {
        if let Some(tx) = &self.asks {
            tx.send(Ask::SnowBricks { cx, cz, y_base, height, snow_depth, snow_floor, snow_was }).is_ok()
        } else {
            false
        }
    }

    /// Harvest one completed `snow_bricks` reply if available.
    pub(crate) fn take_snow(&mut self) -> Option<SnowMade> {
        self.snow_made.try_recv().ok()
    }

    /// A column made, if one is there.
    pub(crate) fn take(&mut self) -> Option<Made> {
        match self.made.try_recv() {
            Ok(m) => {
                self.waiting.remove(&(m.cx, m.cz));
                Some(m)
            }
            Err(TryRecvError::Empty) => None,
            // (its threads gone: nothing it was asked will come, the stream asks again)
            Err(TryRecvError::Disconnected) => {
                self.waiting.clear();
                None
            }
        }
    }

    /// The next column made, waiting for it (`None` when nothing is waiting).
    pub(crate) fn wait(&mut self) -> Option<Made> {
        if self.waiting.is_empty() {
            return None;
        }
        let Ok(m) = self.made.recv() else {
            self.waiting.clear();
            return None;
        };
        self.waiting.remove(&(m.cx, m.cz));
        Some(m)
    }
}

impl Drop for ColumnPool {
    fn drop(&mut self) {
        // (its threads end after the column each makes, the requests still queued left)
        self.stop.store(true, Ordering::Relaxed);
        self.asks = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
