//! The frame budget (the oracle's `VoxelRenderer.budget`, `options.frameBudget`, `minScale`, `degraded`): about twice a second the
//! GPU time of a frame is measured; over the budget the image is lightened a step, and a step comes back by what it costs: the resolution when its pixels fit, the detail
//! tried, and taken again if the budget does not hold it. The steps of the detail that save the GPU nothing are given back: eight of them had saved 0.2 ms, for good.
//!
//! The oracle lowers the rays' share of the canvas (`resolutionScale`, by 5 % down to `minScale`), then its presentation
//! (`degraded`, two levels). Here the steps past the least resolution are the terrain tree's detail: its LOD scale toward the
//! coarsest allowed and its fine reach toward the least allowed (what the player sets as the best, in `RenderOptions`, is never
//! changed: the frame uses `resolution` and `effective_*`). The budget is set as frame rates: the frames aimed at (`comfort_fps`, the
//! oracle's game: 14 ms, ~70 a second) and the least wanted (`target_fps`): under it the steps come three times as often.
//!
//! A frame the CPU holds is followed too (not the oracle's): where the GPU is within its budget and the frames still come under the
//! least rate, the tree's detail is lightened a step, and the step taken back when the tree's own CPU time did not fall with it
//! (the world's step or another program: a coarser tree would not help). While what the eye sees too coarse waits to be made ([`BudgetState::coarse_left`]), the making of nodes may
//! take what the least frame rate leaves. A step taken for the CPU comes back slowly, after those taken
//! for the GPU, which come back as soon as it has room; the resolution does not wait for them. The time between frames alone, tried in Session 14, drove
//! the detail to its coarsest for nothing. The resolution follows the GPU alone: the CPU's time does not depend on it.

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
/// A step of the resolution, on a side (the oracle's 5 %).
const RESOLUTION_STEP: f32 = 0.05;
/// The tree's share of the least frame rate's time under which lightening it is not tried.
const TREE_SHARE: f64 = 0.2;
/// What the tree's time must fall to for a step taken for the CPU to be kept.
const CPU_GAIN: f64 = 0.95;
/// Measures without a step for the CPU after one that did not help, and before the detail comes back after one that did.
const CPU_HOLD: u32 = 20;
/// What each step of the detail taken for the GPU must save of the passes (ms), those of a try judged together; what the passes' mean moves by itself, from a measure to the next.
const DETAIL_PAYS: f64 = 0.1;
const PASSES_MOVE: f64 = 0.3;
/// The longest wait between two tries of the detail (measures), and how much the passes change for a view to be another one, that waits for nothing.
const LONGEST_WAIT: u32 = 320;
const ANOTHER_VIEW: f64 = 0.15;
/// The share of the budget what comes back has to fit in, and the one under which it does without a doubt.
const FITS: f64 = 0.95;
const ROOMY: f64 = 0.7;
/// Measures a step of the detail that came back is judged for.
const JUDGED: u32 = 4;
/// The parents a frame refines at most whose cells are hardly seen, and at least; how many frames they are judged over.
pub const FINE_MOST: f64 = 96.0;
const FINE_LEAST: f64 = 4.0;
const FINE_EVERY: u32 = 6;
/// The parents a frame may always refine, however late it is: what comes into view has to be made.
const PARENTS_LEAST: f64 = 24.0;
/// The wants seen too coarse over which the world is late: some always come and go as one walks.
const COARSE_FEW: usize = 20;
/// The making of nodes the resolution and the detail leave room for (ms): what there is over it is for [`BudgetState::fine`] to let go.
const MAKING_KEPT: f64 = 2.0;

/// What a frame took (ms; NaN or 0: unknown).
#[derive(Debug, Clone, Copy)]
pub struct FrameLoad {
    /// Its GPU time (without timestamp queries, the time between frames), its making of nodes counted.
    pub gpu_ms: f64,
    /// Of it, the making of nodes, and how many they were.
    pub making_ms: f64,
    pub made: usize,
    /// The time since the frame before.
    pub frame_ms: f64,
    /// The CPU time of the terrain's and the objects' trees: what their detail changes.
    pub tree_ms: f64,
}

impl FrameLoad {
    /// Only the GPU's time known.
    pub fn gpu(gpu_ms: f64) -> Self {
        Self { gpu_ms, making_ms: 0.0, made: 0, frame_ms: f64::NAN, tree_ms: f64::NAN }
    }
}

/// An average over the frames since the last step.
#[derive(Debug, Clone, Copy, Default)]
struct Mean(f64, u32);

impl Mean {
    fn add(&mut self, ms: f64) {
        if ms.is_finite() && ms > 0.0 {
            self.0 += ms;
            self.1 += 1;
        }
    }

    fn get(&self) -> f64 {
        if self.1 > 0 { self.0 / self.1 as f64 } else { f64::NAN }
    }
}

/// The budget's state (the oracle's `resolutionScale`, `degraded`, `budgetAt`).
#[derive(Debug, Clone, Default)]
pub struct BudgetState {
    /// The resolution lowered by that many steps of 5 % under the player's.
    pub resolution_steps: u32,
    /// The tree's detail lightened by that many steps (0..=`DETAIL_STEPS`).
    pub detail_steps: u32,
    /// Those of them taken for the CPU: the last to come back.
    for_cpu: u32,
    /// What the eye sees too coarse and is not made yet, told before each frame (`TreeLod::coarse_left`).
    pub coarse_left: usize,
    /// The frame of the last measure.
    at: Option<u32>,
    gpu: Mean,
    /// The same with all of its making of nodes, and the passes alone.
    card: Mean,
    passes: Mean,
    frame: Mean,
    tree: Mean,
    /// The tree's time before a step taken for the CPU, until the next measure judges it.
    cpu_try: Option<f64>,
    /// The steps of the detail being tried for the GPU: taken (true) or given back, how many so far, and the passes' time before them.
    card_try: Option<(bool, u32, f64)>,
    /// The passes' time at the last try's end (0: none).
    tried_at: f64,
    /// Measures left before another such try, and before the detail comes back; how long the next wait is.
    card_hold: u32,
    back_hold: u32,
    wait: u32,
    /// Measures since the detail last came back a step.
    back: Option<u32>,
    /// Measures left before another such step, or before the detail comes back.
    hold: u32,
    /// The refining of what is hardly seen given up ([`FINE_MOST`] less these), and its own quick measures: the first thing a frame over its budget
    /// lets go, before the resolution, the last to come back being the same.
    fine_less: f64,
    quick: [Mean; 3],
    /// The passes' time alone, as the frames go, and what a node's making takes (ms): the room left for the others.
    passes_ms: f64,
    node_ms: f64,
}

impl BudgetState {
    /// A frame's times at frame `frame`; the steps taken as the oracle's `budget()`: over the budget, the resolution 5 % lower down to
    /// its least, then the detail a step coarser where that saves something; where there is room, the detail a step back, then the resolution 5 % higher, never over
    /// `best`, the player's. `resolution_adapts`: the image is rebuilt at the window's size (the TAA), else only the detail follows.
    pub fn frame(&mut self, b: &FrameBudget, frame: u32, load: FrameLoad, best: f32, resolution_adapts: bool) {
        if !b.enabled {
            *self = Self::default();
            return;
        }
        self.fine(b, load);
        self.gpu.add(load.gpu_ms - (load.making_ms - MAKING_KEPT).max(0.0));
        self.card.add(load.gpu_ms);
        self.passes.add(load.gpu_ms - load.making_ms);
        self.frame.add(load.frame_ms);
        self.tree.add(load.tree_ms);
        let at = *self.at.get_or_insert(frame);
        let (gpu, card, passes, between, tree) = (self.gpu.get(), self.card.get(), self.passes.get(), self.frame.get(), self.tree.get());
        let least_ms = 1000.0 / b.target_fps.max(1.0) as f64;
        // (under the least frame rate wanted: three times as often)
        let every = if gpu > least_ms { 10 } else { 30 };
        if frame.wrapping_sub(at) < every || !gpu.is_finite() {
            return;
        }
        self.at = Some(frame);
        (self.gpu, self.card, self.passes, self.frame, self.tree) = Default::default();
        for hold in [&mut self.hold, &mut self.card_hold, &mut self.back_hold] {
            *hold = hold.saturating_sub(1);
        }
        self.back = self.back.map(|n| n + 1).filter(|&n| n <= JUDGED);
        if !resolution_adapts {
            self.resolution_steps = 0;
        }
        let budget = b.budget_ms();
        // (the GPU within its budget, its making of nodes counted, and the frames under the least rate: the CPU holds them)
        let cpu_over = between > least_ms * 1.05 && card <= budget;
        if let Some(before) = self.cpu_try.take() {
            if cpu_over && tree.is_finite() && tree > before * CPU_GAIN {
                self.detail_steps = self.detail_steps.saturating_sub(1);
                self.for_cpu = self.for_cpu.saturating_sub(1);
                self.hold = CPU_HOLD;
                return;
            }
        }
        if let Some((taking, n, before)) = self.card_try.take() {
            // (a step at a time, judged together: one alone saves less than the passes move by themselves)
            let (all, worth) = (if taking { before - passes } else { passes - before }, DETAIL_PAYS * f64::from(n));
            let goes_on = if taking { gpu > budget && self.detail_steps < DETAIL_STEPS } else { self.detail_steps > self.for_cpu };
            let back = if taking { all < worth - PASSES_MOVE || !goes_on && all < worth } else { all > worth + PASSES_MOVE };
            if goes_on && !back {
                self.card_try = Some((taking, n + 1, before));
                self.detail_steps = if taking { self.detail_steps + 1 } else { self.detail_steps - 1 };
                return;
            }
            self.card_hold = self.waits();
            self.tried_at = passes;
            if back {
                self.detail_steps = if taking { self.detail_steps.saturating_sub(n).max(self.for_cpu) } else { (self.detail_steps + n).min(DETAIL_STEPS) };
                return;
            }
        }
        if self.tried_at > 0.0 && (passes / self.tried_at - 1.0).abs() > ANOTHER_VIEW {
            (self.tried_at, self.card_hold, self.back_hold, self.wait) = (0.0, 0, 0, 0);
        }
        // (what the tree's detail costs the processor is little: nothing to spare it)
        let light = !(tree >= least_ms * TREE_SHARE);
        if gpu > budget {
            if resolution_adapts && self.resolution(b, best) > Self::least(b, best) + 1e-4 {
                self.resolution_steps += 1;
            } else if self.card_hold == 0 {
                if self.detail_steps < DETAIL_STEPS {
                    if self.back.take().is_some() {
                        (self.back_hold, self.tried_at) = (self.waits(), passes);
                    }
                    self.card_try = Some((true, 1, passes));
                    self.detail_steps += 1;
                } else if self.detail_steps > self.for_cpu {
                    self.card_try = Some((false, 1, passes));
                    self.detail_steps -= 1;
                }
            }
        } else if cpu_over {
            if self.hold == 0 && tree >= least_ms * TREE_SHARE && self.detail_steps < DETAIL_STEPS {
                self.cpu_try = Some(tree);
                (self.detail_steps, self.for_cpu) = (self.detail_steps + 1, self.for_cpu + 1);
            }
        } else if self.detail_steps > 0 && self.hold == 0 && self.back_hold == 0 && (gpu < budget * ROOMY || gpu < budget * FITS && (self.detail_steps > self.for_cpu || light)) {
            self.detail_steps -= 1;
            self.back = Some(0);
            // (a step taken for the CPU comes back slowly: the frames may need it again at once. One taken for the GPU does not, though the tree works
            // more for a moment as it comes back, its finer nodes asked for)
            if self.detail_steps < self.for_cpu {
                self.for_cpu = self.detail_steps;
                if !light {
                    self.hold = CPU_HOLD;
                }
            }
        } else if self.resolution_steps > 0 {
            // (a step of the resolution costs no more than its pixels: back as soon as they fit, where 70 % of the budget held a card at rest under it for good)
            let now = self.resolution(b, best);
            let next = BudgetState { resolution_steps: self.resolution_steps - 1, ..Self::default() }.resolution(b, best);
            if gpu < budget * ROOMY || gpu * f64::from(next / now).powi(2) < budget * FITS {
                self.resolution_steps -= 1;
            }
        }
    }

    /// How long the next try waits: twice as long each time one came to nothing.
    fn waits(&mut self) -> u32 {
        let now = self.wait.max(CPU_HOLD);
        self.wait = (2 * now).min(LONGEST_WAIT);
        now
    }

    /// How much of what is hardly seen the tree refines, followed every few frames: a third less over the budget (the card's time, its making of nodes
    /// counted; or the frames under the least rate with the tree's own work a good part of them), a little more under four fifths of it.
    fn fine(&mut self, b: &FrameBudget, load: FrameLoad) {
        for (m, v) in self.quick.iter_mut().zip([load.gpu_ms, load.frame_ms, load.tree_ms]) {
            m.add(v);
        }
        let follow = |was: &mut f64, v: f64| *was = if *was > 0.0 { *was + 0.15 * (v - *was) } else { v };
        if load.gpu_ms.is_finite() {
            follow(&mut self.passes_ms, load.gpu_ms - load.making_ms);
        }
        if load.made >= 64 && load.making_ms > 0.0 {
            follow(&mut self.node_ms, load.making_ms / load.made as f64);
        }
        if self.quick[0].1.max(self.quick[1].1) < FINE_EVERY {
            return;
        }
        let [gpu, between, tree] = self.quick.map(|m| m.get());
        self.quick = Default::default();
        let (budget, least_ms) = (b.budget_ms(), 1000.0 / b.target_fps.max(1.0) as f64);
        let now = FINE_MOST - self.fine_less;
        let held = between > least_ms * 1.05 && tree > least_ms * TREE_SHARE;
        let next = if gpu > budget * 0.95 || held { now * 0.67 } else if !(gpu > budget * 0.8) { now + 6.0 } else { now };
        self.fine_less = FINE_MOST - next.clamp(FINE_LEAST, FINE_MOST);
    }

    /// The parents a frame refines at most: those whose cells are hardly seen, and all of them, as many as its budget leaves room for (a walk into new
    /// ground asked for batches that alone took a frame past the screen's next image). Up to the least frame rate's time while what is seen too coarse waits.
    pub fn parents(&self, b: &FrameBudget) -> (usize, usize) {
        if !b.enabled {
            return (usize::MAX, usize::MAX);
        }
        let most_ms = if self.coarse_left > COARSE_FEW { b.budget_ms().max(1000.0 / f64::from(b.target_fps.max(1.0))) } else { b.budget_ms() };
        let room = if self.node_ms > 0.0 { (most_ms - self.passes_ms) / (8.0 * self.node_ms) } else { FINE_MOST };
        ((FINE_MOST - self.fine_less).round() as usize, room.max(PARENTS_LEAST) as usize)
    }

    /// The least share of the resolution, never over the player's.
    fn least(b: &FrameBudget, best: f32) -> f32 {
        b.min_resolution.clamp(0.25, 1.0).min(best)
    }

    /// The share of the window's resolution traced, on a side: the player's (`best`), lowered by the steps down to the least.
    pub fn resolution(&self, b: &FrameBudget, best: f32) -> f32 {
        if !b.enabled {
            return best;
        }
        let r = ((best - self.resolution_steps as f32 * RESOLUTION_STEP) * 100.0).round() / 100.0;
        r.max(Self::least(b, best))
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

    /// `n` frames of the same load.
    fn run(s: &mut BudgetState, b: &FrameBudget, f: &mut u32, n: u32, load: FrameLoad, best: f32) {
        for _ in 0..n {
            s.frame(b, *f, load, best, true);
            *f += 1;
        }
    }

    /// A card whose passes take `full` ms at the player's best: they follow the pixels, each step of the detail saves `step`, and they move by up to `noise` from a measure to the
    /// next.
    struct Card {
        full: f64,
        step: f64,
        noise: f64,
        seed: u32,
    }

    impl Card {
        fn new(full: f64, step: f64) -> Self {
            Self { full, step, noise: 0.0, seed: 0 }
        }

        fn run(&self, s: &mut BudgetState, b: &FrameBudget, f: &mut u32, n: u32, mut each: impl FnMut(&BudgetState)) {
            for _ in 0..n {
                let random = ((*f / 30).wrapping_add(self.seed * 7_919).wrapping_mul(2_654_435_761) >> 12) % 2_001;
                let gpu = self.full * f64::from(s.resolution(b, 1.0)).powi(2) - self.step * f64::from(s.detail_steps) + self.noise * (f64::from(random) / 1_000.0 - 1.0);
                s.frame(b, *f, FrameLoad { gpu_ms: gpu, making_ms: 0.0, made: 0, frame_ms: f64::NAN, tree_ms: 2.5 }, 1.0, true);
                *f += 1;
                each(s);
            }
        }
    }

    /// At rest, a card at 71 % of its budget, or over it with all the detail given up for nothing: the image is the best it can hold, and does not go to and fro, though the
    /// passes' time moves by itself.
    #[test]
    fn at_rest_the_image_is_the_best_the_card_can_hold() {
        let b = FrameBudget::app();
        for noise in [0.0, 0.35] {
            let (mut coarser, mut held) = (Vec::new(), Vec::new());
            for seed in 0..15 {
                // (10.2 ms at 85 %, four steps of the detail taken while the land was made)
                let (mut s, mut f) = (BudgetState { resolution_steps: 3, detail_steps: 4, for_cpu: 4, ..Default::default() }, 0u32);
                let card = Card { noise, seed, ..Card::new(14.2, 0.025) };
                card.run(&mut s, &b, &mut f, 1_800, |_| ());
                card.run(&mut s, &b, &mut f, 3_600, |s| assert_eq!((s.resolution_steps, s.detail_steps), (1, 0), "after 30 s, by {noise}"));
                // (14.75 ms at the least resolution, 0.2 saved by the eight steps)
                let mut s = BudgetState { resolution_steps: 7, detail_steps: DETAIL_STEPS, ..Default::default() };
                let (card, mut n) = (Card { noise, seed, ..Card::new(14.95 / 0.4449, 0.025) }, 0);
                card.run(&mut s, &b, &mut f, 1_800, |_| ());
                card.run(&mut s, &b, &mut f, 7_200, |s| n += u32::from(s.detail_steps > 0));
                coarser.push(n);
                // (the same with 2 ms to save, 0.25 a step: they stay)
                let (mut s, card, mut n) = (BudgetState { resolution_steps: 7, ..Default::default() }, Card { noise, seed, ..Card::new(17.0 / 0.4449, 0.25) }, 0);
                card.run(&mut s, &b, &mut f, 900, |_| ());
                card.run(&mut s, &b, &mut f, 7_200, |s| n += s.detail_steps);
                held.push(n / 7_200);
            }
            coarser.sort_unstable();
            held.sort_unstable();
            println!("passes that move by {noise}: coarser for {coarser:?} frames of 7 200; steps held {held:?}");
            assert!(coarser[7] <= 7_200 / 12 && held[7] + 1 >= DETAIL_STEPS);
        }
        // (a step worth 0.9 ms between fitting and not: tried less and less often)
        let (mut s, mut f, mut was, mut turns) = (BudgetState { resolution_steps: 7, ..Default::default() }, 0, 0, 0);
        Card::new(15.3 / 0.4449, 0.9).run(&mut s, &b, &mut f, 7_200, |s| {
            turns += u32::from(s.detail_steps != was);
            was = s.detail_steps;
        });
        assert!((1..=2).contains(&was) && turns <= 12, "{was} steps, changed {turns} times in two minutes");
    }

    #[test]
    fn the_budget_lowers_the_resolution_then_the_detail_and_raises_them_back() {
        let b = FrameBudget::app();
        let mut s = BudgetState::default();
        let mut f = 0u32;
        // (slow frames: 18.7 ms at the least, under 60 a second, a step every 10 frames)
        Card::new(60.0, 1.0).run(&mut s, &b, &mut f, 400, |_| ());
        assert!((s.resolution(&b, 1.0) - 0.667).abs() < 1e-4, "{}", s.resolution(&b, 1.0));
        assert_eq!(s.detail_steps, DETAIL_STEPS);
        assert!((s.effective_detail_scale(&b, 0.5) - 1.0).abs() < 1e-9);
        assert!((s.effective_reach_m(&b, 12.0) - 3.0).abs() < 1e-9);
        // (fast frames: 8 ms; the detail first, then the resolution)
        run(&mut s, &b, &mut f, 30 * (DETAIL_STEPS + 2), FrameLoad::gpu(8.0), 1.0);
        assert_eq!(s.detail_steps, 0);
        let r = s.resolution(&b, 1.0);
        assert!(r > 0.667 && r < 1.0, "{r}");
        run(&mut s, &b, &mut f, 30 * 10, FrameLoad::gpu(8.0), 1.0);
        assert_eq!(s.resolution(&b, 1.0), 1.0);
        assert_eq!(s.effective_detail_scale(&b, 0.5), 0.5);
        // (within the band: nothing moves)
        let before = s.clone();
        run(&mut s, &b, &mut f, 300, FrameLoad::gpu(12.0), 1.0);
        assert_eq!((s.resolution_steps, s.detail_steps), (before.resolution_steps, before.detail_steps));
        // (off: as set)
        s.frame(&FrameBudget::default(), f, FrameLoad::gpu(30.0), 0.8, true);
        assert_eq!((s.resolution(&FrameBudget::default(), 0.8), s.detail_steps), (0.8, 0));
    }

    /// The making of nodes given more than the budget: frames late by it are not the processor's.
    #[test]
    fn frames_the_making_of_nodes_holds_do_not_lighten_the_tree() {
        let b = FrameBudget::app();
        let (mut s, mut f) = (BudgetState::default(), 0u32);
        run(&mut s, &b, &mut f, 900, FrameLoad { gpu_ms: 16.2, making_ms: 4.0, made: 400, frame_ms: 18.8, tree_ms: 5.0 }, 1.0);
        assert_eq!(s.detail_steps, 0);
    }

    #[test]
    fn a_world_seen_coarse_is_made_faster() {
        let b = FrameBudget::app();
        let load = FrameLoad { gpu_ms: 14.2, making_ms: 2.1, made: 230, frame_ms: 15.4, tree_ms: 2.0 };
        let (mut at_rest, mut late, mut f) = (BudgetState::default(), BudgetState { coarse_left: 5_000, ..Default::default() }, 0u32);
        run(&mut at_rest, &b, &mut f, 200, load, 1.0);
        run(&mut late, &b, &mut f, 200, load, 1.0);
        let (rest, more) = (at_rest.parents(&b).1, late.parents(&b).1);
        assert!(rest >= 24 && more > rest * 3 / 2, "{rest} parents an image, {more} while the world is late");
        // (no room left even so: the least there is)
        run(&mut late, &b, &mut f, 200, FrameLoad { gpu_ms: 21.0, ..load }, 1.0);
        assert_eq!(late.parents(&b).1, 24);
    }

    #[test]
    fn the_resolution_stays_between_the_least_and_the_best_set() {
        let b = FrameBudget::app();
        let mut s = BudgetState::default();
        let mut f = 0u32;
        // (80 % at best: the first step is under it, the last is the least, 66.7 %: it was 80 % x 66.7 % = 53 %)
        assert_eq!(s.resolution(&b, 0.8), 0.8);
        run(&mut s, &b, &mut f, 11, FrameLoad::gpu(20.0), 0.8);
        assert_eq!(s.resolution(&b, 0.8), 0.75);
        run(&mut s, &b, &mut f, 400, FrameLoad::gpu(20.0), 0.8);
        assert!((s.resolution(&b, 0.8) - 0.667).abs() < 1e-4);
        run(&mut s, &b, &mut f, 3000, FrameLoad::gpu(6.0), 0.8);
        assert_eq!(s.resolution(&b, 0.8), 0.8);
        // (a best under the least: the best)
        assert_eq!(s.resolution(&b, 0.5), 0.5);
        run(&mut s, &b, &mut f, 400, FrameLoad::gpu(20.0), 0.5);
        assert_eq!(s.resolution(&b, 0.5), 0.5);
    }

    /// Frames held to 30 a second by the player, made coarser by a heavy passage: the image is the player's again soon after it. A step of the detail
    /// back makes the trees work for a moment (their finer nodes asked for), which is not a processor that holds the frames.
    #[test]
    fn what_a_heavy_passage_took_comes_back_soon() {
        let b = FrameBudget { target_fps: 27.0, comfort_fps: 33.0, ..FrameBudget::app() };
        let (mut s, mut f) = (BudgetState::default(), 0u32);
        Card::new(150.0, 2.0).run(&mut s, &b, &mut f, 600, |_| ());
        assert_eq!((s.resolution_steps, s.detail_steps), (7, DETAIL_STEPS));
        let (start, mut stepped, mut was) = (f, f, s.detail_steps);
        while (s.resolution_steps, s.detail_steps) != (0, 0) && f - start < 30 * 300 {
            let tree_ms = if f - stepped < 30 { 9.0 } else { 3.1 };
            s.frame(&b, f, FrameLoad { gpu_ms: 13.0, making_ms: 0.0, made: 0, frame_ms: 33.3, tree_ms }, 1.0, true);
            f += 1;
            if s.detail_steps != was {
                (stepped, was) = (f, s.detail_steps);
            }
        }
        let seconds = (f - start) / 30;
        assert!(seconds <= 30, "{seconds} s");
    }

    /// A step the CPU asked for comes back slowly, those the GPU asked for besides at once; the resolution waits for neither.
    #[test]
    fn what_the_cpu_asked_for_comes_back_last_and_slowly() {
        let b = FrameBudget::app();
        let (mut s, mut f) = (BudgetState::default(), 0u32);
        // (the trees hold the frames until three steps lighter)
        for _ in 0..900 {
            let tree = 12.0 - 2.0 * s.detail_steps as f64;
            s.frame(&b, f, FrameLoad { gpu_ms: 11.0, making_ms: 0.0, made: 0, frame_ms: 11.0 + tree, tree_ms: tree }, 1.0, true);
            f += 1;
        }
        let kept = s.detail_steps;
        assert!(kept >= 2, "{kept}");
        // (then the GPU, over its budget, takes all there is)
        Card::new(60.0, 1.0).run(&mut s, &b, &mut f, 600, |_| ());
        assert_eq!((s.resolution_steps, s.detail_steps), (7, DETAIL_STEPS));
        // (room again: what it took comes back a step a measure, then one for the CPU; the resolution while the next waits)
        let fast = FrameLoad { gpu_ms: 6.0, making_ms: 0.0, made: 0, frame_ms: 14.0, tree_ms: 6.0 };
        run(&mut s, &b, &mut f, 30 * (DETAIL_STEPS - kept + 2), fast, 1.0);
        assert_eq!(s.detail_steps, kept - 1);
        run(&mut s, &b, &mut f, 30 * 8, fast, 1.0);
        assert_eq!((s.detail_steps, s.resolution(&b, 1.0)), (kept - 1, 1.0));
        run(&mut s, &b, &mut f, 30 * CPU_HOLD, fast, 1.0);
        assert_eq!(s.detail_steps, kept - 2);
    }

    #[test]
    fn frames_the_cpu_holds_lighten_the_tree_only_where_it_helps() {
        let b = FrameBudget::app();
        let mut f = 0u32;
        // (the tree takes 4 to 12 ms by its detail: 30 ms between frames until it is light enough)
        let mut s = BudgetState::default();
        for _ in 0..2000 {
            let tree = 12.0 - s.detail_steps as f64;
            s.frame(&b, f, FrameLoad { gpu_ms: 10.0, making_ms: 0.0, made: 0, frame_ms: 9.0 + tree, tree_ms: tree }, 1.0, true);
            f += 1;
        }
        assert!(s.detail_steps >= 3, "{}", s.detail_steps);
        assert_eq!(s.resolution(&b, 1.0), 1.0, "the CPU's time does not depend on the resolution");
        // (the tree's time the same whatever its detail, the world's step the cause: the steps tried are taken back)
        let mut s = BudgetState::default();
        let mut most = 0;
        for _ in 0..2000 {
            s.frame(&b, f, FrameLoad { gpu_ms: 10.0, making_ms: 0.0, made: 0, frame_ms: 35.0, tree_ms: 6.0 }, 1.0, true);
            f += 1;
            most = most.max(s.detail_steps);
        }
        assert!(most <= 1, "{most}");
        // (a tree that takes nothing: not even tried)
        let mut s = BudgetState::default();
        for _ in 0..600 {
            s.frame(&b, f, FrameLoad { gpu_ms: 10.0, making_ms: 0.0, made: 0, frame_ms: 35.0, tree_ms: 1.0 }, 1.0, true);
            f += 1;
            assert_eq!(s.detail_steps, 0);
        }
    }
}
