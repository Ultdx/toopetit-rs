//! The frame budget (the oracle's `VoxelRenderer.budget`, `options.frameBudget`, `minScale`, `degraded`): about twice a second the
//! GPU time of a frame is measured; over the budget the image is lightened a step, under 70 % of it a step comes back.
//!
//! The oracle lowers the rays' share of the canvas (`resolutionScale`, by 5 % down to `minScale`), then its presentation
//! (`degraded`, two levels). Here the steps past the least resolution are the terrain tree's detail: its LOD scale toward the
//! coarsest allowed and its fine reach toward the least allowed (what the player sets as the best, in `RenderOptions`, is never
//! changed: the frame uses `effective_*`). The frame's time is its GPU time, or the time between frames where frames come slower
//! than the least frame rate (the CPU's work holding them: the tree's detail is its work too). The budget is set as frame rates:
//! the frames aimed at (`comfort_fps`, the oracle's game: 14 ms, ~70 a second) and the least wanted (`target_fps`): under it the
//! steps come three times as often.

/// The frame budget's settings (`RenderOptions::budget`).
#[derive(Debug, Clone, PartialEq)]
pub struct FrameBudget {
    /// Off: the resolution and the tree's detail as set (the oracle's `frameBudget: 0`).
    pub enabled: bool,
    /// The least frame rate wanted: under it, a step every 10 frames instead of 30.
    pub target_fps: f32,
    /// The frame rate aimed at: the budget is its frame time (`frameBudget`, ms = 1000 / comfort).
    pub comfort_fps: f32,
    /// The least share of the resolution, on a side (`minScale`).
    pub min_resolution: f32,
    /// The coarsest LOD scale the steps may reach (the player's `detail_scale` is the finest).
    pub coarsest_detail_scale: f64,
    /// The least fine reach (m) the steps may reach (the player's `detail_reach_m` is the farthest).
    pub least_reach_m: f64,
}

impl Default for FrameBudget {
    /// Off, as the oracle's renderer (its game turns it on).
    fn default() -> Self {
        Self { enabled: false, ..Self::app() }
    }
}

impl FrameBudget {
    /// The application's: 60 frames a second at least, about 70 aimed at, the resolution down to two thirds (the oracle's game,
    /// `app.ts`: `minScale` 0.667, `frameBudget` 14 ms), then the detail down to LOD scale 1 and 3 m of fine reach (the oracle's
    /// defaults, `treeDetail` 1, `detailReach` 3).
    pub fn app() -> Self {
        Self {
            enabled: true,
            target_fps: 60.0,
            comfort_fps: 70.0,
            min_resolution: 0.667,
            coarsest_detail_scale: 1.0,
            least_reach_m: 3.0,
        }
    }

    /// The budget, ms of GPU a frame.
    pub fn budget_ms(&self) -> f64 {
        1000.0 / self.comfort_fps.max(1.0) as f64
    }
}

/// Steps of the tree's detail between the player's and the coarsest allowed.
pub const DETAIL_STEPS: u32 = 8;

/// The budget's state (the oracle's `resolutionScale`, `degraded`, `budgetAt`).
#[derive(Debug, Clone)]
pub struct BudgetState {
    /// The share of the resolution on a side (1: as set).
    pub resolution: f32,
    /// The tree's detail lightened by that many steps (0..=`DETAIL_STEPS`).
    pub detail_steps: u32,
    /// The frame of the last measure.
    at: Option<u32>,
    /// The GPU time measured lately (ms, an average over the frames since the last step).
    sum_ms: f64,
    count: u32,
}

impl Default for BudgetState {
    fn default() -> Self {
        Self { resolution: 1.0, detail_steps: 0, at: None, sum_ms: 0.0, count: 0 }
    }
}

impl BudgetState {
    /// A frame's GPU time (ms; NaN or 0 when unknown: nothing learnt) at frame `frame`; the steps taken as the oracle's
    /// `budget()`: over the budget, the resolution 5 % lower down to its least, then the detail a step coarser; under 70 % of it,
    /// the detail a step back, then the resolution 5 % higher.
    pub fn frame(&mut self, b: &FrameBudget, frame: u32, gpu_ms: f64, resolution_adapts: bool) {
        if !b.enabled {
            *self = Self::default();
            return;
        }
        if gpu_ms.is_finite() && gpu_ms > 0.0 {
            self.sum_ms += gpu_ms;
            self.count += 1;
        }
        let at = *self.at.get_or_insert(frame);
        let ms = if self.count > 0 { self.sum_ms / self.count as f64 } else { f64::NAN };
        // (under the least frame rate wanted: three times as often)
        let every = if ms > 1000.0 / b.target_fps.max(1.0) as f64 { 10 } else { 30 };
        if frame.wrapping_sub(at) < every || !ms.is_finite() {
            return;
        }
        self.at = Some(frame);
        self.sum_ms = 0.0;
        self.count = 0;
        let budget = b.budget_ms();
        let least = b.min_resolution.clamp(0.25, 1.0);
        if ms > budget {
            if resolution_adapts && self.resolution > least + 1e-4 {
                self.resolution = ((self.resolution - 0.05) * 100.0).round().max(least * 100.0) / 100.0;
            } else if self.detail_steps < DETAIL_STEPS {
                self.detail_steps += 1;
            }
        } else if ms < budget * 0.7 {
            if self.detail_steps > 0 {
                self.detail_steps -= 1;
            } else if self.resolution < 1.0 {
                self.resolution = ((self.resolution + 0.05) * 100.0).round().min(100.0) / 100.0;
            }
        }
        if !resolution_adapts {
            self.resolution = 1.0;
        }
    }

    /// The share of the tree's detail lightened (0: the player's, 1: the coarsest allowed).
    fn share(&self) -> f64 {
        self.detail_steps.min(DETAIL_STEPS) as f64 / DETAIL_STEPS as f64
    }

    /// The LOD scale drawn: the player's, toward the coarsest allowed (never finer than the player's).
    pub fn effective_detail_scale(&self, b: &FrameBudget, best: f64) -> f64 {
        if !b.enabled {
            return best;
        }
        let worst = b.coarsest_detail_scale.max(best);
        best + (worst - best) * self.share()
    }

    /// The fine reach drawn (m): the player's, toward the least allowed (never farther than the player's).
    pub fn effective_reach_m(&self, b: &FrameBudget, best: f64) -> f64 {
        if !b.enabled {
            return best;
        }
        let worst = b.least_reach_m.min(best).max(0.0);
        best + (worst - best) * self.share()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_lowers_the_resolution_then_the_detail_and_raises_them_back() {
        let b = FrameBudget::app();
        let mut s = BudgetState::default();
        let mut f = 0u32;
        // (slow frames: 20 ms, under 60 a second, a step every 10 frames)
        for _ in 0..400 {
            s.frame(&b, f, 20.0, true);
            f += 1;
        }
        assert!((s.resolution - 0.667).abs() < 1e-4, "{}", s.resolution);
        assert_eq!(s.detail_steps, DETAIL_STEPS);
        assert!((s.effective_detail_scale(&b, 0.5) - 1.0).abs() < 1e-9);
        assert!((s.effective_reach_m(&b, 12.0) - 3.0).abs() < 1e-9);
        // (fast frames: 8 ms, under 70 % of 14.3; the detail first, then the resolution)
        for _ in 0..30 * (DETAIL_STEPS + 2) {
            s.frame(&b, f, 8.0, true);
            f += 1;
        }
        assert_eq!(s.detail_steps, 0);
        assert!(s.resolution > 0.667 && s.resolution < 1.0, "{}", s.resolution);
        for _ in 0..30 * 10 {
            s.frame(&b, f, 8.0, true);
            f += 1;
        }
        assert_eq!(s.resolution, 1.0);
        assert_eq!(s.effective_detail_scale(&b, 0.5), 0.5);
        // (within the band: nothing moves)
        let before = s.clone();
        for _ in 0..300 {
            s.frame(&b, f, 12.0, true);
            f += 1;
        }
        assert_eq!((s.resolution, s.detail_steps), (before.resolution, before.detail_steps));
        // (off: as set)
        s.frame(&FrameBudget::default(), f, 30.0, true);
        assert_eq!((s.resolution, s.detail_steps), (1.0, 0));
    }
}
