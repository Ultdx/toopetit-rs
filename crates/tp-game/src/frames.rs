//! `TP_FRAMES=<file>`: what each frame of a game took, a line each, its parts told apart (ms): where a frame went is read there, not guessed. Off, a
//! frame pays one test a part.

use std::fmt::Write as _;
use std::io::Write as _;
use std::time::Instant;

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
        let Some(out) = &mut self.out else { return };
        if !self.line.is_empty() {
            let _ = writeln!(out, "{}", self.line);
        }
        self.line.clear();
        let _ = write!(self.line, "t={:.3} before={whole:.2}", self.began.elapsed().as_secs_f64());
        self.at = Instant::now();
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
