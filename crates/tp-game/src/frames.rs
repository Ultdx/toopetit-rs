//! `TP_FRAMES=<file>`: what each frame of a game took, a line each, its parts told apart (ms): where a frame went is read there, not guessed. Off, a
//! frame pays one test a part.

use std::fmt::Write as _;
use std::io::Write as _;
use std::time::Instant;

/// The program's heap, counted (the `heap-count` feature): in use now, and the most it was.
#[cfg(feature = "heap-count")]
mod heap {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub static NOW: AtomicUsize = AtomicUsize::new(0);
    pub static MOST: AtomicUsize = AtomicUsize::new(0);
    /// `TP_HEAP_BIG=<MB>`: each block asked of that size or more told on the error output, with where it was asked from (0: none).
    static BIG: AtomicUsize = AtomicUsize::new(usize::MAX);

    std::thread_local! {
        static TELLING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    fn big(size: usize) {
        let mut at = BIG.load(Ordering::Relaxed);
        if at == usize::MAX {
            // (none while it is read: reading it asks the heap, which would read it again)
            BIG.store(0, Ordering::Relaxed);
            at = std::env::var("TP_HEAP_BIG").ok().and_then(|v| v.parse::<usize>().ok()).map_or(0, |mb| mb << 20);
            BIG.store(at, Ordering::Relaxed);
        }
        if at == 0 || size < at || TELLING.with(|t| t.replace(true)) {
            return;
        }
        // (its frames named later, out of here: named here, they overflowed the main thread's stack)
        let trace = std::backtrace::Backtrace::force_capture();
        if let Ok(mut p) = PENDING.lock() {
            p.push((size, trace));
        }
        TELLING.with(|t| t.set(false));
    }

    static PENDING: std::sync::Mutex<Vec<(usize, std::backtrace::Backtrace)>> = std::sync::Mutex::new(Vec::new());

    /// The big blocks asked since the last time, told.
    pub fn tell_big() {
        let asked = PENDING.lock().map(|mut p| std::mem::take(&mut *p)).unwrap_or_default();
        for (size, trace) in asked {
            let trace = trace.to_string();
            let ours: Vec<&str> = trace.lines().filter(|l| { let l = l.trim(); !l.starts_with("at ") && ![": std::", ": core::", ": alloc::", "frames::heap", "raw_vec"].iter().any(|s| l.contains(s)) }).take(6).map(str::trim).collect();
            eprintln!("heap: {} MB asked\n  {}", size >> 20, ours.join("\n  "));
        }
    }

    struct Counted;

    unsafe impl GlobalAlloc for Counted {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            big(l.size());
            let p = unsafe { System.alloc(l) };
            if !p.is_null() {
                MOST.fetch_max(NOW.fetch_add(l.size(), Ordering::Relaxed) + l.size(), Ordering::Relaxed);
            }
            p
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            big(l.size());
            let p = unsafe { System.alloc_zeroed(l) };
            if !p.is_null() {
                MOST.fetch_max(NOW.fetch_add(l.size(), Ordering::Relaxed) + l.size(), Ordering::Relaxed);
            }
            p
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            unsafe { System.dealloc(p, l) };
            NOW.fetch_sub(l.size(), Ordering::Relaxed);
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
            big(size);
            let q = unsafe { System.realloc(p, l, size) };
            if !q.is_null() {
                if size >= l.size() {
                    MOST.fetch_max(NOW.fetch_add(size - l.size(), Ordering::Relaxed) + size - l.size(), Ordering::Relaxed);
                } else {
                    NOW.fetch_sub(l.size() - size, Ordering::Relaxed);
                }
            }
            q
        }
    }

    #[global_allocator]
    static COUNTED: Counted = Counted;
}

pub(crate) struct Frames {
    out: Option<std::io::BufWriter<std::fs::File>>,
    began: Instant,
    at: Instant,
    line: String,
}

impl Frames {
    pub fn new() -> Self {
        let out = std::env::var_os("TP_FRAMES").and_then(|p| std::fs::File::create(p).ok()).map(std::io::BufWriter::new);
        Self { out, began: Instant::now(), at: Instant::now(), line: String::new() }
    }

    /// A frame begins, `whole` ms after the one before: that one's line written.
    pub fn begin(&mut self, whole: f64) {
        #[cfg(feature = "heap-count")]
        heap::tell_big();
        let Some(out) = &mut self.out else { return };
        if !self.line.is_empty() {
            let _ = writeln!(out, "{}", self.line);
        }
        self.line.clear();
        let _ = write!(self.line, "t={:.3} before={whole:.2}", self.began.elapsed().as_secs_f64());
        self.at = Instant::now();
    }

    /// Whether it writes.
    pub fn on(&self) -> bool {
        self.out.is_some()
    }

    /// Part `name` ends here.
    pub fn mark(&mut self, name: &str) {
        if self.out.is_some() {
            let ms = self.at.elapsed().as_secs_f64() * 1e3;
            self.tell(name, ms);
            self.at = Instant::now();
        }
    }

    pub fn tell(&mut self, name: &str, v: f64) {
        if self.out.is_some() {
            let _ = write!(self.line, " {name}={v:.3}");
        }
    }

    /// What the renderer tells of the frame it drew.
    pub fn drawn(&mut self, s: &tp_render::RenderStats, parts: &tp_render::StepParts) {
        if self.out.is_none() {
            return;
        }
        #[cfg(feature = "heap-count")]
        for (name, v) in [("heap", &heap::NOW), ("heap.most", &heap::MOST)] {
            self.tell(name, v.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1 << 20) as f64);
        }
        for (name, v) in [("r.step", s.cpu_step_ms), ("r.sync", s.cpu_sync_ms), ("r.encode", s.cpu_encode_ms), ("r.submit", s.cpu_submit_ms), ("gpu", s.timings.total_gpu_ms)] {
            self.tell(name, v);
        }
        for (name, v) in [
            ("s.harvest", parts.harvest), ("s.roots", parts.roots), ("s.walk", parts.walk), ("s.sort", parts.sort), ("s.prelude", parts.prelude),
            ("s.instances", parts.instances), ("s.submit", parts.submit), ("u.objects", parts.objects), ("u.nodes", parts.nodes), ("u.flush", parts.flush), ("u.splat", parts.splat),
            ("nodes", s.generated_nodes as f64), ("width", s.trace_width as f64), ("detail", s.detail_scale), ("reach", s.detail_reach_m),
        ] {
            self.tell(name, v);
        }
        for p in &s.timings.passes {
            self.tell(&format!("g.{}", p.name), p.last_ms);
        }
    }
}
