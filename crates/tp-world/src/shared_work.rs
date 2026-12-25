//! Work a step shares with the threads that are free, and with those alone.
//!
//! A parallel loop of rayon called from the step's thread is made by rayon's threads while it waits: on a machine that does something else as well, the one the system leaves aside
//! holds the step back, whatever little it had to do. Here the step's thread takes the pieces itself, one after the other, and the others help it with those not taken yet: one that
//! comes when all of them are takes none, and is not waited for.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicUsize, Ordering},
};

/// `work` of each of `0..n`, in that order: made by this thread and by those of rayon that are free to help.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn share<R: Send>(n: usize, work: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let out: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let each = |k: usize| {
        let made = work(k);
        *lock(&out[k]) = Some(made);
    };
    share_each(n, &each);
    out.into_iter().map(|r| r.into_inner().unwrap_or_else(|e| e.into_inner()).expect("every piece was made")).collect()
}

/// The same, one after the other where there are no threads.
#[cfg(target_arch = "wasm32")]
pub(crate) fn share<R>(n: usize, work: impl Fn(usize) -> R) -> Vec<R> {
    (0..n).map(work).collect()
}

#[cfg(not(target_arch = "wasm32"))]
fn lock<T>(of: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    of.lock().unwrap_or_else(|e| e.into_inner())
}

/// The work, its type left out: `call(work, k)` makes piece `k`.
#[cfg(not(target_arch = "wasm32"))]
struct Work {
    work: *const (),
    call: unsafe fn(*const (), usize),
}

// SAFETY: made in `share_each` alone, from a reference to what is `Sync`; read by a helper only between its entry and its exit (`Desk::help`), which `share_each` waits for before that
// reference ends.
#[cfg(not(target_arch = "wasm32"))]
unsafe impl Send for Work {}
#[cfg(not(target_arch = "wasm32"))]
unsafe impl Sync for Work {}

#[cfg(not(target_arch = "wasm32"))]
struct Desk {
    work: Work,
    n: usize,
    /// The next piece nobody has taken.
    next: AtomicUsize,
    /// Whether nobody enters any more (the work is gone), and how many helpers are within.
    door: Mutex<(bool, usize)>,
    left: Condvar,
    /// What a helper panicked with.
    failed: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Desk {
    fn help(&self) {
        {
            let mut door = lock(&self.door);
            if door.0 {
                return;
            }
            door.1 += 1;
        }
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            while let Some(k) = self.take() {
                // SAFETY: within the door, which `share_each` does not leave behind it while someone is: the work is there.
                unsafe { (self.work.call)(self.work.work, k) };
            }
        }));
        if let Err(e) = made {
            self.next.store(self.n, Ordering::Relaxed);
            *lock(&self.failed) = Some(e);
        }
        lock(&self.door).1 -= 1;
        self.left.notify_all();
    }

    fn take(&self) -> Option<usize> {
        // (looked at first: it would come round after as many helpers as there are numbers)
        (self.next.load(Ordering::Relaxed) < self.n).then(|| self.next.fetch_add(1, Ordering::Relaxed)).filter(|&k| k < self.n)
    }
}

/// Nobody enters any more, those within waited for: at the end of the work, or as it panics.
#[cfg(not(target_arch = "wasm32"))]
struct Closing<'a>(&'a Desk);

#[cfg(not(target_arch = "wasm32"))]
impl Drop for Closing<'_> {
    fn drop(&mut self) {
        self.0.next.store(self.0.n, Ordering::Relaxed);
        let mut door = lock(&self.0.door);
        door.0 = true;
        while door.1 > 0 {
            door = self.0.left.wait(door).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn share_each<F: Fn(usize) + Sync>(n: usize, work: &F) {
    /// # Safety
    /// `work` points to an `F` that is there.
    unsafe fn call<F: Fn(usize)>(work: *const (), k: usize) {
        // SAFETY: as said above.
        unsafe { (*work.cast::<F>())(k) }
    }
    let desk = Arc::new(Desk {
        work: Work { work: std::ptr::from_ref(work).cast(), call: call::<F> },
        n,
        next: AtomicUsize::new(0),
        door: Mutex::new((false, 0)),
        left: Condvar::new(),
        failed: Mutex::new(None),
    });
    for _ in 1..n.min(rayon::current_num_threads() + 1) {
        let desk = Arc::clone(&desk);
        rayon::spawn(move || desk.help());
    }
    let closing = Closing(&desk);
    while let Some(k) = desk.take() {
        work(k);
    }
    drop(closing);
    if let Some(e) = lock(&desk.failed).take() {
        std::panic::resume_unwind(e);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// Rayon's threads all asleep, the work is made without them; what they were asked for finds nothing to do once they wake, its work gone.
    #[test]
    fn threads_that_are_busy_are_not_waited_for() {
        // (its own threads: the others' tests are not made to wait)
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        pool.install(|| {
            // (this is one of the four: the three others asleep)
            let asleep = Arc::new(AtomicUsize::new(0));
            for _ in 0..3 {
                let asleep = Arc::clone(&asleep);
                rayon::spawn(move || {
                    asleep.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(1500));
                    asleep.fetch_sub(1, Ordering::SeqCst);
                });
            }
            while asleep.load(Ordering::SeqCst) < 3 {
                std::thread::yield_now();
            }
            for round in 0..20 {
                let numbers: Vec<usize> = (0..12).map(|k| k * round).collect();
                assert_eq!(share(12, |k| numbers[k]), numbers);
            }
            assert_eq!(asleep.load(Ordering::SeqCst), 3, "made before any of them woke");
        });
    }

    /// Threads that are free take their part, each piece is made once, and the answers are in order.
    #[test]
    fn threads_that_are_free_help() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let begun = Instant::now();
        let mut most = 0;
        // (until some did: a machine at work may leave them aside for a while)
        while most < 2 && begun.elapsed() < Duration::from_secs(60) {
            let times: Vec<AtomicUsize> = (0..16).map(|_| AtomicUsize::new(0)).collect();
            let made = pool.install(|| {
                share(16, |k| {
                    times[k].fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(2));
                    (k, std::thread::current().id())
                })
            });
            assert!(made.iter().enumerate().all(|(k, m)| m.0 == k) && times.iter().all(|t| t.load(Ordering::SeqCst) == 1));
            most = most.max(made.iter().map(|m| m.1).collect::<std::collections::HashSet<_>>().len());
        }
        assert!(most >= 2, "nobody helped");
        assert!(share(0, |k| k).is_empty());
    }

    /// A piece that panics, here or on a helper's thread, panics here, once nobody has the work any more.
    #[test]
    fn a_piece_that_panics_panics_here() {
        for bad in 0..8 {
            let kept = Mutex::new(0);
            let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                share(8, |k| {
                    std::thread::sleep(Duration::from_millis(1));
                    assert!(k != bad, "piece {k}");
                    *lock(&kept) += 1;
                })
            }));
            assert!(made.is_err() && *lock(&kept) < 8);
        }
    }
}
