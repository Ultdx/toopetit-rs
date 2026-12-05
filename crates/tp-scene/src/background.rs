//! Threads for what no frame waits for: the scatter's variants and regions, their normals.
//!
//! On rayon's global pool, where the physics' step and the frame's own parallel loops run, a few trees being built (100 to 400 ms each, a
//! task a thread) held every thread: the next step waited behind them, and the frame with it.

use std::sync::OnceLock;

/// The pool: a quarter of the machine's threads, two to four.
pub fn background() -> &'static rayon::ThreadPool {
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
