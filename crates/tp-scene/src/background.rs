//! Threads for what no frame waits for: the scatter's variants and regions, their normals.
//!
//! On rayon's global pool, where the physics' step and the frame's own parallel loops run, a few trees being built (100 to 400 ms each, a
//! task a thread) held every thread: the next step waited behind them, and the frame with it.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

/// The pool: a quarter of the machine's threads, two to four. Reached by [`spawn`] and [`install`] only.
fn background() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(4, |n| n.get());
        rayon::ThreadPoolBuilder::new()
            .num_threads((n / 4).clamp(2, 4))
            .thread_name(|i| format!("tp-background-{i}"))
            .build()
            .expect("the background threads")
    })
}

type Job = Box<dyn FnOnce() + Send>;

/// The jobs not begun yet, the oldest first.
static WAITING: Mutex<VecDeque<Job>> = Mutex::new(VecDeque::new());

/// `job` made on the background threads, after those asked before it. It may run parallel loops.
///
/// A thread that waits for its job's parallel loop takes whatever the pool holds meanwhile: given the pool's own `spawn`, it began another
/// job over the first, then another over that one, as many as were waiting (11 deep and 1.4 MB of stack in a forest blasted, of the 2 MB a
/// thread has: one run in some fifteen overflowed it, and the game closed). Here such a thread leaves the job where it waits, for the
/// first thread done with its own.
pub fn spawn(job: impl FnOnce() + Send + 'static) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).push_back(Box::new(job));
    background().spawn(run_waiting);
}

/// `op` and its parallel loops run on the background threads, waited for here.
pub fn install<R: Send>(op: impl FnOnce() -> R + Send) -> R {
    let out = background().install(|| {
        let _within = Within::enter();
        op()
    });
    // (the jobs its thread left where they wait)
    background().spawn(run_waiting);
    out
}

thread_local!(static BUSY: Cell<bool> = const { Cell::new(false) });

/// A thread within a job, until dropped: as it was before.
struct Within(bool);

impl Within {
    fn enter() -> Self {
        Self(BUSY.replace(true))
    }
}

impl Drop for Within {
    fn drop(&mut self) {
        BUSY.set(self.0);
    }
}

/// The jobs that wait, one after the other: none by a thread that is within one already.
fn run_waiting() {
    if BUSY.get() {
        return;
    }
    let _within = Within::enter();
    loop {
        // (its lock let go before the job runs)
        let next = WAITING.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        let Some(job) = next else { break };
        job();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    /// Jobs that wait for parallel loops never begin one over another, and each is made.
    #[test]
    fn a_job_never_begins_over_another() {
        use rayon::prelude::*;
        thread_local!(static WITHIN: Cell<usize> = const { Cell::new(0) });
        let (deepest, made) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let n = 400;
        let (tx, rx) = std::sync::mpsc::channel();
        for _ in 0..n {
            let (deepest, made, tx) = (Arc::clone(&deepest), Arc::clone(&made), tx.clone());
            spawn(move || {
                WITHIN.set(WITHIN.get() + 1);
                deepest.fetch_max(WITHIN.get(), SeqCst);
                let sum: f64 = (0..64u32).into_par_iter().map(|i| (0..2000u32).map(|k| f64::from(i ^ k).sqrt()).sum::<f64>()).sum();
                assert!(sum > 0.0);
                WITHIN.set(WITHIN.get() - 1);
                made.fetch_add(1, SeqCst);
                let _ = tx.send(());
            });
        }
        // (what is waited for among them too)
        for _ in 0..20 {
            assert_eq!(install(|| (0..100u32).into_par_iter().sum::<u32>()), 4950);
        }
        for _ in 0..n {
            rx.recv_timeout(std::time::Duration::from_secs(60)).expect("every job made");
        }
        assert_eq!((made.load(SeqCst), deepest.load(SeqCst)), (n, 1));
    }
}
