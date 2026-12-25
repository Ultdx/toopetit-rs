//! What a game lets its player choose of the image ([`VideoSettings`], in `HostSettings::video`): read at each frame, as drawn without a word of it by default. And what
//! was drawn ([`Drawn`], in `GameContext::drawn`), for a menu to show what a choice costs.

use tp_render::{AaMode, FrameBudget, RenderOptions, RenderStats};

/// When a frame is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameSync {
    /// As soon as it is drawn and the screen takes one, the last drawn: no tearing, the card always at work. (With the screen where the driver has no such way.)
    #[default]
    Fastest,
    /// One for each of the screen's.
    Screen,
}

/// The player's choices of the image. All in force from the next frame on, but for those said to wait for the next scene loaded.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoSettings {
    /// How edges are smoothed. `Taa` gathers it over the frames, and alone rebuilds the whole image from fewer pixels: with any other, the whole of it is traced, whatever
    /// `resolution` says, which costs more, and only the detail adapts.
    pub antialiasing: AaMode,
    /// The share of the window's pixels traced, on a side: the best, and the least it may come down to by itself (0.5 to 1).
    pub resolution: f32,
    pub least_resolution: f32,
    /// Whether the resolution, then the detail, come down by themselves when the card is late, and back: to hold `aimed_fps`, faster under `least_fps`.
    pub adapts: bool,
    pub aimed_fps: f32,
    pub least_fps: f32,
    /// How fine the land and the objects are drawn far away: 1 a cell a pixel or so, 0.5 twice as fine and some twice the memory of the card, 2 half as much (0.5 to 2.5). The
    /// finest, and the coarsest it may come to by itself.
    pub detail: f64,
    pub coarsest_detail: f64,
    /// How far around the eye all is drawn at its finest, cells of 1 cm, whatever `detail` says (m, 0 to 16): the farthest, and the least it may come to by itself.
    pub fine_reach: f64,
    pub least_fine_reach: f64,
    /// How far the land is drawn, and from where the haze hides it little by little (m). At the next scene loaded. In place of the scene's own; `None`: the scene's.
    pub view: Option<[f32; 2]>,
    /// The tufts and the blades of grass on the ground near the eye.
    pub grass: bool,
    /// How far generated trees show each of their fronds (m, 10 to 120); their crowns in cells beyond.
    pub fine_crowns: f32,
    /// The forests beyond what plants are drawn one by one (2 km or so), as their canopy. At the next scene loaded.
    pub far_forests: bool,
    /// How far from the eye the sun's shadows are sharp, then how far there are any (m).
    pub shadows: [f32; 2],
    /// The small shadows where things touch, traced in the image.
    pub contact_shadows: bool,
    /// The sun's shafts through the haze, in scenes that have some.
    pub light_shafts: bool,
    /// The glow around what is bright.
    pub bloom: bool,
    /// The clouds of a scene with weather, drawn: its light and its rain stay.
    pub clouds: bool,
    pub sync: FrameSync,
    /// The most frames a second (`None`: as many as there are). The card is then aimed at no more than that, whatever `aimed_fps` and `least_fps` say.
    pub most_fps: Option<f32>,
    /// The most the terrain's bricks may hold on the card: layers of 2048 bricks (32 to 192, 5.5 MB of textures each) and MB of their cells
    /// (`RenderOptions::atlas_most`; `None`: 192 and all a buffer may be, 3 GB on a card of 8 GB). Past it, the land is drawn coarser.
    /// Told before the scene is loaded: the processor's tables are made then for as much, 74 MB for 96 layers (88 with crowns in fronds) and twice that for 192.
    /// Use [Self::automatic_terrain_memory] for live per-adapter budgeting.
    pub terrain_memory: Option<[u32; 2]>,
}

impl Default for VideoSettings {
    /// What a game is drawn with when it asks for nothing: `tp-app`'s quality.
    fn default() -> Self {
        let b = FrameBudget::app();
        let o = RenderOptions::default();
        Self {
            antialiasing: AaMode::Taa,
            resolution: 1.0,
            least_resolution: b.min_resolution,
            adapts: b.enabled,
            aimed_fps: b.comfort_fps,
            least_fps: b.target_fps,
            detail: 0.5,
            coarsest_detail: b.coarsest_detail_scale,
            fine_reach: 3.0,
            least_fine_reach: b.least_reach_m,
            view: Some([14_000.0, 10_000.0]),
            grass: o.tufts,
            fine_crowns: 50.0,
            far_forests: true,
            shadows: [o.sun_range, o.sun_far_range],
            contact_shadows: o.contact_shadows,
            light_shafts: o.volumetric,
            bloom: o.post.bloom,
            clouds: o.clouds,
            sync: FrameSync::Fastest,
            most_fps: None,
            terrain_memory: None,
        }
    }
}

impl VideoSettings {
    /// Opt in to automatic terrain memory. The fallback is a manual pair of
    /// layers and cell MiB, capped conservatively if no live budget is available.
    pub fn automatic_terrain_memory(fallback: [u32; 2]) -> Option<[u32; 2]> {
        Some(tp_render::automatic_terrain_memory(fallback))
    }

    /// Told to the renderer, each held within what it can do.
    pub fn apply(&self, o: &mut RenderOptions) {
        o.post.aa_mode = self.antialiasing;
        o.post.reconstruct_scale = self.resolution.clamp(0.5, 1.0);
        // (frames held back are not late ones: taken so, the image was made coarser, and never finer again. The card a tenth faster than them, to be in time)
        let most = self.most_fps.filter(|f| *f >= 10.0).unwrap_or(f32::INFINITY);
        let least = self.least_fps.min(0.9 * most).clamp(5.0, 480.0);
        o.budget = FrameBudget {
            enabled: self.adapts,
            target_fps: least,
            comfort_fps: self.aimed_fps.min(1.1 * most).clamp(5.0, 480.0).max(least),
            min_resolution: self.least_resolution.clamp(0.5, 1.0).min(self.resolution.clamp(0.5, 1.0)),
            coarsest_detail_scale: self.coarsest_detail.clamp(0.5, 2.5).max(self.detail.clamp(0.5, 2.5)),
            least_reach_m: self.least_fine_reach.clamp(0.0, 16.0).min(self.fine_reach.clamp(0.0, 16.0)),
        };
        o.detail_scale = self.detail.clamp(0.5, 2.5);
        o.detail_reach_m = self.fine_reach.clamp(0.0, 16.0);
        let view = self.view.map(|[far, haze]| (far.clamp(100.0, 20_000.0), haze));
        o.outdoor_view_m = view.map(|v| v.0);
        o.outdoor_fog_start_frac = view.map(|(far, haze)| (haze / far).clamp(0.0, 0.99));
        o.tufts = self.grass;
        o.fine_crown_distance_m = Some(self.fine_crowns.clamp(10.0, 120.0));
        o.far_canopy = self.far_forests;
        o.sun_range = self.shadows[0].clamp(8.0, 200.0);
        o.sun_far_range = self.shadows[1].clamp(o.sun_range, 2_000.0);
        o.contact_shadows = self.contact_shadows;
        o.volumetric = self.light_shafts;
        o.post.bloom = self.bloom;
        o.clouds = self.clouds;
        o.atlas_most = self.terrain_memory;
    }
}

/// What was drawn, at the last frame.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Drawn {
    /// The time since the frame before (ms), averaged over half a second or so, and what the card took of it.
    pub frame_ms: f64,
    pub gpu_ms: f64,
    /// The share of the window's pixels traced, on a side; how fine the far is and how far all is at its finest, as `VideoSettings::detail` and `fine_reach`: where the
    /// image adapts, under what the player chose.
    pub resolution: f32,
    pub detail: f64,
    pub fine_reach: f64,
}

impl Drawn {
    pub(crate) fn note(&mut self, frame_ms: f64, s: &RenderStats) {
        let toward = |was: &mut f64, now: f64| *was = if *was == 0.0 { now } else { *was + (now - *was) * (frame_ms / 500.0).clamp(0.01, 1.0) };
        toward(&mut self.frame_ms, frame_ms);
        if s.timings.total_gpu_ms > 0.0 {
            toward(&mut self.gpu_ms, s.timings.total_gpu_ms);
        }
        (self.resolution, self.detail, self.fine_reach) = (s.resolution_share(), s.detail_scale, s.detail_reach_m);
    }

    pub fn fps(&self) -> f64 {
        if self.frame_ms > 0.0 { 1000.0 / self.frame_ms } else { 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_memory_and_manual_limits_reach_the_renderer() {
        let mut options = RenderOptions::default();
        let auto = VideoSettings::automatic_terrain_memory([96, 512]);
        assert_eq!(auto.unwrap()[0], 0);
        for terrain_memory in [auto, Some([64, 256]), None] {
            VideoSettings { terrain_memory, ..Default::default() }.apply(&mut options);
            assert_eq!(options.atlas_most, terrain_memory);
        }
    }

    /// Asked nothing, a game is drawn as it was when all of this was written in the host.
    #[test]
    fn nothing_asked_changes_nothing() {
        let mut o = RenderOptions::default();
        VideoSettings::default().apply(&mut o);
        let d = RenderOptions::default();
        assert_eq!(o.budget, FrameBudget::app());
        assert_eq!((o.post.reconstruct_scale, o.detail_scale, o.detail_reach_m), (1.0, 0.5, 3.0));
        assert_eq!((o.outdoor_view_m, o.outdoor_fog_start_frac), (Some(14_000.0), Some(10.0 / 14.0)));
        assert_eq!((o.fine_crown_distance_m, o.far_canopy), (Some(50.0), true));
        assert_eq!((o.post.aa_mode, o.post.bloom, o.tufts, o.clouds), (d.post.aa_mode, d.post.bloom, d.tufts, d.clouds));
        assert_eq!((o.sun_range, o.sun_far_range, o.contact_shadows, o.volumetric), (d.sun_range, d.sun_far_range, d.contact_shadows, d.volumetric));
    }

    /// What makes no sense together is held to what the renderer can do.
    /// A player who wants 30 frames a second has an image made for 30, not one that is always late for 60.
    #[test]
    fn frames_held_back_are_not_late() {
        let mut o = RenderOptions::default();
        VideoSettings { most_fps: Some(30.0), ..Default::default() }.apply(&mut o);
        assert!(o.budget.target_fps < 29.0 && o.budget.comfort_fps > 30.0 && o.budget.comfort_fps < 34.0, "{:?}", o.budget);
        VideoSettings { most_fps: Some(144.0), ..Default::default() }.apply(&mut o);
        assert_eq!((o.budget.target_fps, o.budget.comfort_fps), (FrameBudget::app().target_fps, FrameBudget::app().comfort_fps));
    }

    #[test]
    fn a_choice_out_of_bounds_is_held() {
        let mut o = RenderOptions::default();
        let wild = VideoSettings { resolution: 0.5, least_resolution: 0.9, detail: 2.0, coarsest_detail: 0.1, fine_reach: 1.0, least_fine_reach: 40.0, aimed_fps: 5.0, shadows: [900.0, 10.0], view: Some([5_000.0, 9_000.0]), ..Default::default() };
        wild.apply(&mut o);
        assert_eq!((o.budget.min_resolution, o.budget.coarsest_detail_scale, o.budget.least_reach_m), (0.5, 2.0, 1.0));
        assert!(o.budget.comfort_fps >= o.budget.target_fps && o.sun_far_range >= o.sun_range && o.outdoor_fog_start_frac == Some(0.99));
    }
}
