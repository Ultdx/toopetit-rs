//! `--measure=<s>`: the window's own frames timed for that long after the load, a line a second, then what the last third took, then the
//! app closes; `--window=1920x1080` (no frame around it), `--eye=x,y,z --yaw=r --pitch=r` and `--view-km=km` set what is measured. What a player
//! gets: the world stepped, the interface drawn, the frames presented (`tp-bench gpu` waits for the GPU at every frame).

use std::time::Instant;

use tp_render::{Camera, RenderStats};

#[derive(Default, Clone)]
pub struct MeasureArgs {
    pub seconds: Option<f64>,
    pub window: Option<(u32, u32)>,
    pub eye: Option<[f64; 3]>,
    pub yaw: Option<f64>,
    pub pitch: Option<f64>,
    pub view_km: Option<f64>,
}

impl MeasureArgs {
    pub fn parse(flag: &dyn Fn(&str) -> Option<String>) -> Self {
        let num = |k: &str| flag(k).and_then(|s| s.parse::<f64>().ok());
        Self {
            seconds: num("measure"),
            window: flag("window").and_then(|s| {
                let (w, h) = s.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?))
            }),
            eye: flag("eye").and_then(|s| s.split(',').map(|v| v.parse().ok()).collect::<Option<Vec<f64>>>()?.try_into().ok()),
            yaw: num("yaw"),
            pitch: num("pitch"),
            view_km: num("view-km"),
        }
    }

    /// The scene's camera, where it was asked to be.
    pub fn place(&self, mut c: Camera) -> Camera {
        c.eye = self.eye.unwrap_or(c.eye);
        c.yaw = self.yaw.unwrap_or(c.yaw);
        c.pitch = self.pitch.unwrap_or(c.pitch);
        c
    }
}

/// The frames timed.
pub struct Measure {
    start: Instant,
    last: Instant,
    seconds: f64,
    /// When each frame ended (s), what it took and its GPU time (ms).
    frames: Vec<(f64, f64, f64)>,
    told: usize,
}

impl Measure {
    pub fn new(seconds: f64) -> Self {
        let now = Instant::now();
        println!("measure: s | frames/s | frame ms: median, p99, worst | GPU ms | nodes | atlas MB, pressure | drawn");
        Self { start: now, last: now, seconds, frames: Vec::new(), told: 0 }
    }

    /// A frame ended; true once the time is over (its summary printed).
    pub fn frame(&mut self, stats: &RenderStats) -> bool {
        let now = Instant::now();
        let at = (now - self.start).as_secs_f64();
        self.frames.push((at, (now - self.last).as_secs_f64() * 1e3, stats.timings.total_gpu_ms));
        self.last = now;
        if at >= (self.told + 1) as f64 {
            self.told = at as usize;
            self.line(&format!("{:>3}", self.told), at - 1.0, stats);
        }
        if at < self.seconds {
            return false;
        }
        self.line("last third", self.seconds * 2.0 / 3.0, stats);
        let mut passes = stats.timings.passes.clone();
        passes.sort_by(|a, b| b.avg_ms.total_cmp(&a.avg_ms));
        let of: Vec<String> = passes.iter().take(12).map(|p| format!("{} {:.2}", p.name, p.avg_ms)).collect();
        println!("measure: passes (ms) {}", of.join(", "));
        println!("measure: {}x{} traced of {}x{} | {} atlas bricks | {} objects", stats.trace_width, stats.trace_height, stats.width, stats.height, stats.atlas_bricks, stats.objects);
        true
    }

    fn line(&self, name: &str, from: f64, s: &RenderStats) {
        let part: Vec<_> = self.frames.iter().filter(|f| f.0 > from).collect();
        let n = part.len().max(1);
        let mut ms: Vec<f64> = part.iter().map(|f| f.1).collect();
        ms.sort_by(f64::total_cmp);
        let total: f64 = ms.iter().sum();
        let at = |q: f64| ms.get(((ms.len() as f64 * q) as usize).min(ms.len().saturating_sub(1))).copied().unwrap_or(0.0);
        println!(
            "measure: {name} | {:5.1} | {:5.2}, {:5.2}, {:6.2} | {:5.2} | {:>7} | {:.0}, {:.2} | {}",
            1000.0 * ms.len() as f64 / total.max(1e-9),
            at(0.5),
            at(0.99),
            ms.last().copied().unwrap_or(0.0),
            part.iter().map(|f| f.2).sum::<f64>() / n as f64,
            s.tree_nodes,
            s.atlas_data_mb,
            s.atlas_pressure,
            s.quality_line()
        );
    }
}
