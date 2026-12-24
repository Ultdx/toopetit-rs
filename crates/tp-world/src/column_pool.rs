//! Columns generated out of the step (the oracle's generation workers, `ChunkPool`, and their `feed`/`arrive`): long-lived
//! threads, each its own terrain job made once with the reliefs' shared parts (`ReliefParts`: its first relief costs what the
//! next ones do), fed column requests by the stream nearest first and a few per thread at a time (`ChunkPool`'s 4 columns
//! waiting per worker), the columns taken as they arrive (`TerrainStream::take_arrivals`). Also serves shallow-column
//! deepening (`Ask::Deepen`, `ChunkJob.deeper`), wall-brick crater carving (`Ask::Carve`, `carveBricks`), and lying-snow
//! surface updates (`Ask::SnowBricks`). Native only: wasm32 runs synchronously in the step.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use glam::DVec3;
use rustc_hash::FxHashSet;
use tp_scene::{CarveResult, CarveTask, Crater, DeeperColumn, ReliefParts, ScatterInstance, TerrainChunkJob, carve_bricks};
use tp_voxel::{BRICK_CELLS, BrickKey, Palette};

use crate::column_copy::ColumnCopy;
use crate::terrain_stream::{CraterRecord, MadeWith, StoredColumn, TerrainColumn, TerrainGenConfig, TerrainStream};

/// Columns waiting per thread (`ChunkPool`: 4 per worker for the simulation): asked a few at a time, the nearest stay first
/// when the focus moves.
pub const WAITING_PER_THREAD: usize = 4;

enum Ask {
    Column {
        cx: i32,
        cz: i32,
        shallow: bool,
        craters: Arc<[CraterRecord]>,
        oracle_craters: Arc<[Crater]>,
        /// Its copy when it left (decoded here instead of generated).
        copy: Option<Arc<ColumnCopy>>,
        copy_back: bool,
        snow_depth: f64,
        snow_floor: f64,
        snow_was: f64,
        /// What it left with, put in it with the palette of now (its matters' densities).
        edits: Option<(Arc<StoredColumn>, Arc<Palette>)>,
        /// Whether its craters' bricks are to be drawn again (`TerrainStream::mirror_draws_craters`).
        draws_craters: bool,
    },
    Deepen {
        cx: i32,
        cz: i32,
        y_base: i32,
        height: i32,
        oracle_craters: Arc<[Crater]>,
        snow_depth: f64,
        snow_floor: f64,
        snow_was: f64,
    },
    Carve {
        job_id: u64,
        batch_id: u64,
        task: CarveTask,
    },
    SnowBricks {
        cx: i32,
        cz: i32,
        y_base: i32,
        height: i32,
        oracle_craters: Arc<[Crater]>,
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
    /// What is scattered on it, placed by the same thread (`None`: nothing is, or its placing panicked: the world places it).
    pub scattered: Option<Vec<ScatterInstance>>,
    pub with: MadeWith,
}

/// A `deepen` reply from the pool (`ChunkPool.deepen`, session 47).
/// `result`: `Ok(Some(d))` = gained lower layers, `Ok(None)` = already deep enough, `Err(())` = worker panicked.
pub(crate) struct Deepened {
    pub cx: i32,
    pub cz: i32,
    pub y_base: i32,
    pub height: i32,
    pub result: Result<Option<DeeperColumn>, ()>,
}

/// A `carve` reply from the pool (`ChunkPool.carve`, phase 14).
pub(crate) struct Carved {
    pub job_id: u64,
    pub batch_id: u64,
    pub result: Option<CarveResult>,
}

/// A `snow_bricks` reply from the pool (`ChunkPool.snowBricks`, phase 32.4).
pub(crate) struct SnowMade {
    pub cx: i32,
    pub cz: i32,
    pub y_base: i32,
    pub height: i32,
    pub bricks: Option<Vec<(BrickKey, Box<[u8; BRICK_CELLS]>)>>,
}

fn sync_worker_craters(job: &mut TerrainChunkJob, list: &[Crater], palette: &Palette) {
    if job.craters.len() > list.len() {
        let floor_y = job.craters.floor_y;
        job.craters = tp_scene::Craters::new(floor_y);
    }
    if job.craters.len() < list.len() {
        for c in &list[job.craters.len()..] {
            job.craters.add(c.clone(), palette);
        }
    }
}

/// The threads that make, deepen, and carve the terrain's columns.
pub struct ColumnPool {
    asks: Option<Sender<Ask>>,
    made: Receiver<Made>,
    deepened: Receiver<Deepened>,
    carved: Receiver<Carved>,
    snow_made: Receiver<SnowMade>,
    threads: Vec<JoinHandle<()>>,
    /// The columns asked and not taken yet, those in hand too.
    pub(crate) waiting: FxHashSet<(i32, i32)>,
    /// The columns made, here, and not taken yet: the world has them no more than those being made.
    pub(crate) in_hand: Vec<Made>,
    /// The shallow columns currently being deepened by workers.
    pub(crate) deepening: FxHashSet<(i32, i32)>,
    /// The legacy craters as last sent, kept while the list does not change.
    craters: Arc<[CraterRecord]>,
    /// The oracle terrain craters as last sent, kept while the list does not change.
    oracle_craters: Arc<[Crater]>,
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
        let (deepen_tx, deepen_rx) = mpsc::channel::<Deepened>();
        let (carve_tx, carve_rx) = mpsc::channel::<Carved>();
        let (snow_tx, snow_rx) = mpsc::channel::<SnowMade>();
        let ask_rx = Arc::new(Mutex::new(ask_rx));
        let work: Arc<[AtomicU64; 3]> = Arc::new([AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)]);
        let stop = Arc::new(AtomicBool::new(false));
        let threads = (0..n)
            .map(|i| {
                let asks = Arc::clone(&ask_rx);
                let made = made_tx.clone();
                let deepened = deepen_tx.clone();
                let carved = carve_tx.clone();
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
                                Ask::Column {
                                    cx,
                                    cz,
                                    shallow,
                                    craters,
                                    oracle_craters,
                                    copy,
                                    copy_back,
                                    snow_depth,
                                    snow_floor,
                                    snow_was,
                                    edits,
                                    draws_craters,
                                } => {
                                    job.snow_was = job.snow_was.max(snow_was);
                                    job.set_snow(snow_depth, snow_floor);
                                    sync_worker_craters(&mut job, &oracle_craters, &palette);
                                    let t = std::time::Instant::now();
                                    // (a panic in the generator: the column comes back empty-handed and is asked again later, its
                                    // job made anew; never a column waited for forever)
                                    let column = catch_unwind(AssertUnwindSafe(|| {
                                        let mut col = match &copy {
                                            Some(c) => TerrainStream::column_from_copy(
                                                c,
                                                origin,
                                                &palette,
                                                cx,
                                                cz,
                                                &craters,
                                                &job.craters,
                                                copy_back,
                                                0,
                                            ),
                                            None => TerrainStream::build_column_with_job(
                                                Some(&mut job),
                                                origin,
                                                &palette,
                                                cx,
                                                cz,
                                                shallow,
                                                &craters,
                                                0,
                                            ),
                                        };
                                        // (as deep as it was dug, and its edits: in the step, 24 columns of a gallery took 140 ms of it)
                                        if let Some((e, now)) = &edits {
                                            col.put_edits(e, Some(&mut job), &craters, now);
                                        }
                                        if draws_craters {
                                            col.draw_craters(&job.craters, 0);
                                        }
                                        col
                                    }))
                                    .ok();
                                    // (its plants with it: placed in the world's step, those of a thicket took 10 to 60 ms of it)
                                    let grows = cfg.spec.scatter.as_deref().is_some_and(|s| !s.is_empty());
                                    let scattered = (grows && column.is_some())
                                        .then(|| catch_unwind(AssertUnwindSafe(|| job.instances(cx, cz, None))).ok())
                                        .flatten();
                                    if column.is_some() {
                                        work[0].fetch_add(1, Ordering::Relaxed);
                                        work[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                    } else {
                                        work[2].fetch_add(1, Ordering::Relaxed);
                                        job = new_job();
                                    }
                                    let m = Made {
                                        cx,
                                        cz,
                                        column,
                                        scattered,
                                        with: MadeWith {
                                            craters: craters.len(),
                                            oracle_craters: oracle_craters.len(),
                                            edits: edits.as_ref().map(|e| e.0.revision),
                                            craters_drawn: draws_craters,
                                        },
                                    };
                                    if made.send(m).is_err() {
                                        return;
                                    }
                                }
                                Ask::Deepen {
                                    cx,
                                    cz,
                                    y_base,
                                    height,
                                    oracle_craters,
                                    snow_depth,
                                    snow_floor,
                                    snow_was,
                                } => {
                                    job.snow_was = job.snow_was.max(snow_was);
                                    job.set_snow(snow_depth, snow_floor);
                                    sync_worker_craters(&mut job, &oracle_craters, &palette);
                                    let res = catch_unwind(AssertUnwindSafe(|| {
                                        job.deeper(cx, cz, y_base, height).map_err(|_| ())
                                    }));
                                    let result = match res {
                                        Ok(Ok(v)) => Ok(v),
                                        _ => {
                                            job = new_job();
                                            Err(())
                                        }
                                    };
                                    if deepened
                                        .send(Deepened { cx, cz, y_base, height, result })
                                        .is_err()
                                    {
                                        return;
                                    }
                                }
                                Ask::Carve { job_id, batch_id, task } => {
                                    let result = catch_unwind(AssertUnwindSafe(|| {
                                        carve_bricks(task, &palette)
                                    }))
                                    .ok();
                                    if carved.send(Carved { job_id, batch_id, result }).is_err() {
                                        return;
                                    }
                                }
                                Ask::SnowBricks {
                                    cx,
                                    cz,
                                    y_base,
                                    height,
                                    oracle_craters,
                                    snow_depth,
                                    snow_floor,
                                    snow_was,
                                } => {
                                    job.snow_was = job.snow_was.max(snow_was);
                                    job.set_snow(snow_depth, snow_floor);
                                    sync_worker_craters(&mut job, &oracle_craters, &palette);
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
            deepened: deepen_rx,
            carved: carve_rx,
            snow_made: snow_rx,
            threads,
            waiting: FxHashSet::default(),
            in_hand: Vec::new(),
            deepening: FxHashSet::default(),
            craters: Arc::from([]),
            oracle_craters: Arc::from([]),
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

    fn sync_shared_craters(&mut self, craters: &[CraterRecord], oracle_craters: &[Crater]) {
        if self.craters.len() != craters.len() {
            self.craters = Arc::from(craters);
        }
        if self.oracle_craters.len() != oracle_craters.len() {
            self.oracle_craters = Arc::from(oracle_craters);
        }
    }

    /// Ask for a column, with the craters made so far (its copy and its edits, if it left with some) and current snow state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ask(
        &mut self,
        cx: i32,
        cz: i32,
        shallow: bool,
        craters: &[CraterRecord],
        oracle_craters: &[Crater],
        copy: Option<Arc<ColumnCopy>>,
        copy_back: bool,
        snow_depth: f64,
        snow_floor: f64,
        snow_was: f64,
        edits: Option<(Arc<StoredColumn>, Arc<Palette>)>,
        draws_craters: bool,
    ) {
        if !self.waiting.insert((cx, cz)) {
            return;
        }
        self.sync_shared_craters(craters, oracle_craters);
        if let Some(tx) = &self.asks {
            let _ = tx.send(Ask::Column {
                cx,
                cz,
                shallow,
                craters: Arc::clone(&self.craters),
                oracle_craters: Arc::clone(&self.oracle_craters),
                copy,
                copy_back,
                snow_depth,
                snow_floor,
                snow_was,
                edits,
                draws_craters,
            });
        }
    }

    /// Ask a worker thread to deepen a shallow column (`ChunkPool.deepen`, session 47).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ask_deepen(
        &mut self,
        cx: i32,
        cz: i32,
        y_base: i32,
        height: i32,
        oracle_craters: &[Crater],
        snow_depth: f64,
        snow_floor: f64,
        snow_was: f64,
    ) -> bool {
        if !self.deepening.insert((cx, cz)) {
            return false;
        }
        if self.oracle_craters.len() != oracle_craters.len() {
            self.oracle_craters = Arc::from(oracle_craters);
        }
        if let Some(tx) = &self.asks {
            if tx
                .send(Ask::Deepen {
                    cx,
                    cz,
                    y_base,
                    height,
                    oracle_craters: Arc::clone(&self.oracle_craters),
                    snow_depth,
                    snow_floor,
                    snow_was,
                })
                .is_ok()
            {
                return true;
            }
        }
        self.deepening.remove(&(cx, cz));
        false
    }

    /// Harvest one completed `deepen` reply if available.
    pub(crate) fn take_deepened(&mut self) -> Option<Deepened> {
        match self.deepened.try_recv() {
            Ok(d) => {
                self.deepening.remove(&(d.cx, d.cz));
                Some(d)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                self.deepening.clear();
                None
            }
        }
    }

    /// Wait for the next completed `deepen` reply (`None` when none in flight).
    pub(crate) fn wait_deepened(&mut self) -> Option<Deepened> {
        if self.deepening.is_empty() {
            return None;
        }
        let Ok(d) = self.deepened.recv() else {
            self.deepening.clear();
            return None;
        };
        self.deepening.remove(&(d.cx, d.cz));
        Some(d)
    }

    /// Dispatch a wall-brick crater carve batch (`CARVE_BATCH`) to a worker thread (`ChunkPool.carve`).
    pub(crate) fn ask_carve(&mut self, job_id: u64, batch_id: u64, task: CarveTask) -> bool {
        self.asks
            .as_ref()
            .is_some_and(|tx| tx.send(Ask::Carve { job_id, batch_id, task }).is_ok())
    }

    /// Harvest one completed wall-brick crater carve batch without blocking.
    pub(crate) fn take_carved(&mut self) -> Option<Carved> {
        self.carved.try_recv().ok()
    }

    /// Ask a worker thread for `snow_bricks(cx, cz, y_base, height)` at the current snow state (`chunk-pool.ts:160`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ask_snow_bricks(
        &mut self,
        cx: i32,
        cz: i32,
        y_base: i32,
        height: i32,
        oracle_craters: &[Crater],
        snow_depth: f64,
        snow_floor: f64,
        snow_was: f64,
    ) -> bool {
        if self.oracle_craters.len() != oracle_craters.len() {
            self.oracle_craters = Arc::from(oracle_craters);
        }
        if let Some(tx) = &self.asks {
            tx.send(Ask::SnowBricks {
                cx,
                cz,
                y_base,
                height,
                oracle_craters: Arc::clone(&self.oracle_craters),
                snow_depth,
                snow_floor,
                snow_was,
            })
            .is_ok()
        } else {
            false
        }
    }

    /// Harvest one completed `snow_bricks` reply if available.
    pub(crate) fn take_snow(&mut self) -> Option<SnowMade> {
        self.snow_made.try_recv().ok()
    }

    /// The columns made since the last call, in hand with the others.
    pub(crate) fn gather(&mut self) -> &mut Vec<Made> {
        loop {
            match self.made.try_recv() {
                Ok(m) => self.in_hand.push(m),
                Err(TryRecvError::Empty) => break,
                // (its threads gone: nothing it was asked will come, the stream asks again)
                Err(TryRecvError::Disconnected) => {
                    self.waiting = self.in_hand.iter().map(|m| (m.cx, m.cz)).collect();
                    break;
                }
            }
        }
        &mut self.in_hand
    }

    /// Column `key` taken, if it is made, and whole when `whole`.
    pub(crate) fn take(&mut self, key: (i32, i32), whole: bool) -> Option<Made> {
        let i = self.gather().iter().position(|m| (m.cx, m.cz) == key && m.column.as_ref().is_some_and(|c| !(whole && c.shallow)))?;
        self.waiting.remove(&key);
        Some(self.in_hand.swap_remove(i))
    }

    /// The next column made, waiting for it (`None` when nothing is waiting).
    pub(crate) fn wait(&mut self) -> Option<Made> {
        if let Some(m) = self.in_hand.pop() {
            self.waiting.remove(&(m.cx, m.cz));
            return Some(m);
        }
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
