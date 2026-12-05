//! Cinema Mode (session 45, Yohan's): the image with no HUD at all (`F1`, `--cinema`), the window fullscreen (`F11`), the quality held
//! at its finest while it lasts (the frame budget paused); the tools still work, silently. A camera rail (`[` its start, `]` its end,
//! "Add Keyframe" for a curve) played by `F2` in Cinema Mode, saved and read as JSON; the free camera damped ("Smooth Camera").

use std::f64::consts::{PI, TAU};

use serde::{Deserialize, Serialize};
use tp_render::{Camera, FrameBudget};

/// The pitch's bounds (rad), as the fly camera's.
const PITCH_MOST: f64 = 1.54;
/// What a radian of turn counts for along a rail of three keyframes or more (m): a turn in place takes its share of the rail's time.
const TURN_M: f64 = 4.0;

/// The frame budget paused while Cinema Mode lasts, then given back as it was: a second lock keeps the first one's flag.
#[derive(Debug, Default)]
pub struct QualityLock {
    saved: Option<bool>,
}

impl QualityLock {
    /// The budget off, its flag kept (once).
    pub fn lock(&mut self, budget: &mut FrameBudget) {
        if self.saved.is_none() {
            self.saved = Some(budget.enabled);
        }
        budget.enabled = false;
    }

    /// The budget's flag as it was before the lock (nothing if not locked).
    pub fn release(&mut self, budget: &mut FrameBudget) {
        if let Some(was) = self.saved.take() {
            budget.enabled = was;
        }
    }

    #[cfg(test)]
    pub fn locked(&self) -> bool {
        self.saved.is_some()
    }
}

/// A camera's pose on a rail.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Keyframe {
    pub eye: [f64; 3],
    pub yaw: f64,
    pub pitch: f64,
}

impl Keyframe {
    pub fn of(c: &Camera) -> Self {
        Self { eye: c.eye, yaw: c.yaw, pitch: c.pitch }
    }

    pub fn put(self, c: &mut Camera) {
        (c.eye, c.yaw, c.pitch) = (self.eye, self.yaw, self.pitch);
    }

    /// As `tp-app --eye=` takes it.
    pub fn eye_arg(self) -> String {
        format!("--eye={:.2},{:.2},{:.2},{:.4},{:.4}", self.eye[0], self.eye[1], self.eye[2], self.yaw, self.pitch)
    }
}

/// How a rail's time is spent along it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Easing {
    Linear,
    #[default]
    Smoothstep,
    CubicInOut,
}

impl Easing {
    pub const ALL: [Self; 3] = [Self::Linear, Self::Smoothstep, Self::CubicInOut];

    pub fn label(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Smoothstep => "Smoothstep",
            Self::CubicInOut => "Cubic In-Out",
        }
    }

    /// The share of the way at the share `t` of the time: 0 at 0, 1 at 1, never back.
    pub fn apply(self, t: f64) -> f64 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => t,
            Self::Smoothstep => t * t * (3.0 - 2.0 * t),
            Self::CubicInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (2.0 - 2.0 * t).powi(3) / 2.0
                }
            }
        }
    }
}

/// The shortest turn from `a` to `b` (rad, in `[-π, π)`): never the long way round.
pub fn shortest_turn(a: f64, b: f64) -> f64 {
    (b - a + PI).rem_euclid(TAU) - PI
}

/// A camera rail: its start, the keyframes between (a curve through them), its end; its time and how it is spent.
#[derive(Debug, Clone, PartialEq)]
pub struct Rail {
    pub start: Option<Keyframe>,
    pub between: Vec<Keyframe>,
    pub end: Option<Keyframe>,
    pub duration_s: f64,
    /// Held at its start before, at its end after (editing handles).
    pub lead_in_s: f64,
    pub lead_out_s: f64,
    pub easing: Easing,
    pub looped: bool,
}

impl Default for Rail {
    fn default() -> Self {
        Self {
            start: None,
            between: Vec::new(),
            end: None,
            duration_s: 3.0,
            lead_in_s: 0.0,
            lead_out_s: 0.0,
            easing: Easing::default(),
            looped: false,
        }
    }
}

impl Rail {
    /// Its keyframes in order.
    pub fn keys(&self) -> Vec<Keyframe> {
        self.start.iter().chain(&self.between).chain(&self.end).copied().collect()
    }

    /// A start and an end: playable.
    pub fn ready(&self) -> bool {
        self.start.is_some() && self.end.is_some()
    }

    pub fn clear(&mut self) {
        (self.start, self.end) = (None, None);
        self.between.clear();
    }

    /// Its whole time, the leads with it (s).
    pub fn total_s(&self) -> f64 {
        self.lead_in_s.max(0.0) + self.duration_s.max(0.05) + self.lead_out_s.max(0.0)
    }

    /// Its pose `time` s after it began (looped: again and again; else held at the end).
    pub fn pose_at(&self, time: f64) -> Option<Keyframe> {
        if !self.ready() {
            return None;
        }
        let total = self.total_s();
        let t = if self.looped { time.rem_euclid(total) } else { time.clamp(0.0, total) };
        let u = ((t - self.lead_in_s.max(0.0)) / self.duration_s.max(0.05)).clamp(0.0, 1.0);
        Some(path_at(&self.keys(), self.easing.apply(u)))
    }

    /// Played to its end (never, looped).
    pub fn over(&self, time: f64) -> bool {
        !self.looped && time >= self.total_s()
    }
}

/// The pose at the share `u` of the way along `keys` (one at least): the ends exactly at 0 and 1. Two keyframes: the eye straight
/// from one to the other, the yaw by the shortest arc. Three or more: the eye along a centripetal Catmull-Rom curve through them, the
/// yaw (unwrapped from key to key, each turn the shortest) and the pitch along Catmull-Rom curves; the way shared out by each
/// stretch's length and turn (`TURN_M` a radian), so that the speed holds along the rail.
pub fn path_at(keys: &[Keyframe], u: f64) -> Keyframe {
    let n = keys.len();
    if n == 1 || u <= 0.0 {
        return keys[0];
    }
    if u >= 1.0 {
        return keys[n - 1];
    }
    let mut yaw = vec![keys[0].yaw];
    for i in 1..n {
        yaw.push(yaw[i - 1] + shortest_turn(keys[i - 1].yaw, keys[i].yaw));
    }
    let pitch: Vec<f64> = keys.iter().map(|k| k.pitch).collect();
    let eye: Vec<[f64; 3]> = keys.iter().map(|k| k.eye).collect();
    if n == 2 {
        let lerp = |a: f64, b: f64| a + (b - a) * u;
        return Keyframe {
            eye: [0, 1, 2].map(|a| lerp(eye[0][a], eye[1][a])),
            yaw: lerp(yaw[0], yaw[1]),
            pitch: lerp(pitch[0], pitch[1]).clamp(-PITCH_MOST, PITCH_MOST),
        };
    }
    // (the stretch at u, and how far along it)
    let mut spans: Vec<f64> =
        (0..n - 1).map(|i| distance(eye[i], eye[i + 1]) + TURN_M * ((yaw[i + 1] - yaw[i]).abs() + (pitch[i + 1] - pitch[i]).abs())).collect();
    if spans.iter().sum::<f64>() <= 1e-9 {
        spans = vec![1.0; n - 1];
    }
    let mut s = u * spans.iter().sum::<f64>();
    let mut i = 0;
    while i < n - 2 && s > spans[i] {
        s -= spans[i];
        i += 1;
    }
    let t = if spans[i] > 0.0 { (s / spans[i]).clamp(0.0, 1.0) } else { 0.0 };
    // (the ends extended past themselves: a curve that starts and ends on its keyframes)
    let at = |v: &[f64], j: isize| -> f64 {
        let last = n as isize - 1;
        if j < 0 {
            2.0 * v[0] - v[1]
        } else if j > last {
            2.0 * v[n - 1] - v[n - 2]
        } else {
            v[j as usize]
        }
    };
    let i = i as isize;
    let point = |j: isize| [0, 1, 2].map(|a| at(&eye.iter().map(|e| e[a]).collect::<Vec<_>>(), j));
    Keyframe {
        eye: centripetal(point(i - 1), point(i), point(i + 1), point(i + 2), t),
        yaw: catmull_rom(at(&yaw, i - 1), at(&yaw, i), at(&yaw, i + 1), at(&yaw, i + 2), t),
        pitch: catmull_rom(at(&pitch, i - 1), at(&pitch, i), at(&pitch, i + 1), at(&pitch, i + 2), t).clamp(-PITCH_MOST, PITCH_MOST),
    }
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// The centripetal Catmull-Rom curve from `p1` to `p2` at `t` (Barry and Goldman's form; knots by the square root of the distances, a
/// stretch of none kept apart from the next): no loop nor cusp within a stretch.
fn centripetal(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3], t: f64) -> [f64; 3] {
    let knot = |a: [f64; 3], b: [f64; 3]| distance(a, b).sqrt().max(1e-4);
    let t0 = 0.0;
    let t1 = t0 + knot(p0, p1);
    let t2 = t1 + knot(p1, p2);
    let t3 = t2 + knot(p2, p3);
    let x = t1 + (t2 - t1) * t;
    let mix = |a: [f64; 3], b: [f64; 3], ta: f64, tb: f64| [0, 1, 2].map(|k| (a[k] * (tb - x) + b[k] * (x - ta)) / (tb - ta));
    let a1 = mix(p0, p1, t0, t1);
    let a2 = mix(p1, p2, t1, t2);
    let a3 = mix(p2, p3, t2, t3);
    let b1 = mix(a1, a2, t0, t2);
    let b2 = mix(a2, a3, t1, t3);
    mix(b1, b2, t1, t2)
}

/// The uniform Catmull-Rom curve from `v1` to `v2` at `t`.
fn catmull_rom(v0: f64, v1: f64, v2: f64, v3: f64, t: f64) -> f64 {
    let (t2, t3) = (t * t, t * t * t);
    0.5 * (2.0 * v1 + (v2 - v0) * t + (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3) * t2 + (3.0 * v1 - v0 - 3.0 * v2 + v3) * t3)
}

/// A rail as a file (`tp-app-rail/1`): its keyframes in order, its time and how it is spent, the scene it was made in.
#[derive(Debug, Serialize, Deserialize)]
struct RailFile {
    format: String,
    #[serde(default)]
    scene: String,
    keyframes: Vec<Keyframe>,
    duration_s: f64,
    #[serde(default)]
    lead_in_s: f64,
    #[serde(default)]
    lead_out_s: f64,
    #[serde(default)]
    easing: Easing,
    #[serde(default, rename = "loop")]
    looped: bool,
}

const RAIL_FORMAT: &str = "tp-app-rail/1";

/// The rail as JSON.
pub fn rail_json(rail: &Rail, scene: &str) -> String {
    let f = RailFile {
        format: RAIL_FORMAT.into(),
        scene: scene.into(),
        keyframes: rail.keys(),
        duration_s: rail.duration_s,
        lead_in_s: rail.lead_in_s,
        lead_out_s: rail.lead_out_s,
        easing: rail.easing,
        looped: rail.looped,
    };
    serde_json::to_string_pretty(&f).unwrap_or_default()
}

/// A rail read from JSON: its first keyframe its start, its last its end.
pub fn rail_of_json(text: &str) -> Result<Rail, String> {
    let f: RailFile = serde_json::from_str(text).map_err(|e| format!("not a rail: {e}"))?;
    if f.format != RAIL_FORMAT {
        return Err(format!("not a rail: format {:?}", f.format));
    }
    let mut keys = f.keyframes.into_iter();
    let start = keys.next();
    let mut between: Vec<Keyframe> = keys.collect();
    let end = between.pop();
    Ok(Rail {
        start,
        between,
        end,
        duration_s: f.duration_s.clamp(0.5, 30.0),
        lead_in_s: f.lead_in_s.clamp(0.0, 5.0),
        lead_out_s: f.lead_out_s.clamp(0.0, 5.0),
        easing: f.easing,
        looped: f.looped,
    })
}

/// A rail playing: its time, and whether the HUD was hidden before.
#[derive(Debug, Clone, Copy)]
pub struct Playback {
    pub time: f64,
    hidden_before: bool,
}

/// Cinema Mode's state, kept by the app.
#[derive(Debug)]
pub struct Cinema {
    /// No HUD at all: no panel, toast, hint bar, slice line or weather window, and no egui pass.
    pub on: bool,
    /// The frame budget paused while it is on (the resolution and the tree's detail at the player's finest).
    pub lock_quality: bool,
    quality: QualityLock,
    /// An empty egui frame was run since the HUD went away: what egui knew of the panels (the pointer over one, a field holding the
    /// keys) forgotten.
    egui_cleared: bool,
    pub rail: Rail,
    pub playing: Option<Playback>,
    /// Where the rail is saved and read (`rails/<scene>.json` by default).
    pub rail_path: String,
    /// The free camera damped always, or in Cinema Mode only (`FlyController::set_smoothing`).
    pub smooth: bool,
    pub auto_smooth: bool,
    /// The damping (1/s): how fast the speed follows the keys, the view the mouse.
    pub move_smooth: f64,
    pub look_smooth: f64,
    /// Asked from the panel, done by the app after the frame.
    pub asked: Vec<Ask>,
}

impl Default for Cinema {
    fn default() -> Self {
        Self {
            on: false,
            lock_quality: true,
            quality: QualityLock::default(),
            egui_cleared: false,
            rail: Rail::default(),
            playing: None,
            rail_path: String::new(),
            smooth: false,
            auto_smooth: true,
            move_smooth: 8.0,
            look_smooth: 10.0,
            asked: Vec::new(),
        }
    }
}

/// What the panel asks of the app.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ask {
    Toggle,
    Fullscreen,
    SetStart,
    SetEnd,
    AddKeyframe,
    ClearRail,
    PlayRail,
    SaveRail,
    LoadRail,
}

impl Cinema {
    /// On or not (`--cinema`), the rail saved for `scene`.
    pub fn new(on: bool, scene: &str) -> Self {
        Self { on, rail_path: rail_path(scene), ..Default::default() }
    }

    /// No HUD drawn this frame.
    pub fn hud_hidden(&self) -> bool {
        self.on
    }

    /// Whether egui runs this frame: with the HUD, or once more after it went away (an empty frame).
    pub fn egui_runs(&self) -> bool {
        !self.hud_hidden() || !self.egui_cleared
    }

    /// After egui ran (or not) this frame.
    pub fn egui_ran(&mut self) {
        self.egui_cleared = self.hud_hidden();
    }

    /// The frame budget paused while Cinema Mode lasts with "Lock Quality in Cinema", given back after.
    pub fn hold_quality(&mut self, budget: &mut FrameBudget) {
        if self.on && self.lock_quality {
            self.quality.lock(budget);
        } else {
            self.quality.release(budget);
        }
    }

    /// The free camera's damping (move, look; 1/s, 0 none): "Smooth Camera", or Cinema Mode with "Auto-smooth"; none while a rail
    /// moves the camera.
    pub fn smoothing(&self) -> (f64, f64) {
        if self.playing.is_none() && (self.smooth || (self.auto_smooth && self.on)) {
            (self.move_smooth, self.look_smooth)
        } else {
            (0.0, 0.0)
        }
    }

    /// `F2`: the rail played from its start in Cinema Mode.
    pub fn play(&mut self) -> Result<(), &'static str> {
        if !self.rail.ready() {
            return Err("Set the rail's start ([) and end (]) first");
        }
        self.playing = Some(Playback { time: 0.0, hidden_before: self.on });
        self.on = true;
        Ok(())
    }

    /// The rail stopped, the HUD as it was before.
    pub fn stop(&mut self) {
        if let Some(p) = self.playing.take() {
            self.on = p.hidden_before;
        }
    }

    /// The rail's pose this frame, its time then moved on by `dt`; stopped once its last pose was given.
    pub fn advance(&mut self, dt: f64) -> Option<Keyframe> {
        let p = self.playing.as_mut()?;
        let shown = p.time;
        p.time += dt;
        let pose = self.rail.pose_at(shown);
        if pose.is_none() || self.rail.over(shown) {
            self.stop();
        }
        pose
    }

    /// The rail saved where `rail_path` says.
    pub fn save_rail(&self, scene: &str) -> Result<String, String> {
        if self.rail.keys().is_empty() {
            return Err("No keyframe to save".into());
        }
        let path = std::path::Path::new(&self.rail_path);
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        std::fs::write(path, rail_json(&self.rail, scene)).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(format!("Rail saved to {}", path.display()))
    }

    /// The rail read from `rail_path`.
    pub fn load_rail(&mut self) -> Result<String, String> {
        let text = std::fs::read_to_string(&self.rail_path).map_err(|e| format!("{}: {e}", self.rail_path))?;
        self.rail = rail_of_json(&text)?;
        Ok(format!("Rail read: {} keyframes", self.rail.keys().len()))
    }
}

/// Where a scene's rail is saved by default.
pub fn rail_path(scene: &str) -> String {
    format!("rails/{scene}.json")
}

/// `F11`: the window borderless fullscreen, or back.
pub fn toggle_fullscreen(window: &winit::window::Window) {
    let to = match window.fullscreen() {
        Some(_) => None,
        None => Some(winit::window::Fullscreen::Borderless(None)),
    };
    window.set_fullscreen(to);
}

/// The F3 panel's "Cinema Mode (F1)" section.
pub fn section(ui: &mut egui::Ui, c: &mut Cinema, camera: &Camera) {
    ui.separator();
    egui::CollapsingHeader::new("Cinema Mode (F1)").default_open(false).show(ui, |ui| {
        ui.horizontal(|ui| {
            if ui.button("Enter Cinema Mode (F1)").clicked() {
                c.asked.push(Ask::Toggle);
            }
            if ui.button("Fullscreen (F11)").clicked() {
                c.asked.push(Ask::Fullscreen);
            }
        });
        ui.checkbox(&mut c.lock_quality, "Lock Quality in Cinema");
        ui.label(egui::RichText::new("No HUD at all; the tools still work. F1 or Esc brings the HUD back.").small());

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            for (label, ask) in [
                ("Set Start ([)", Ask::SetStart),
                ("Set End (])", Ask::SetEnd),
                ("Add Keyframe", Ask::AddKeyframe),
                ("Clear Rail", Ask::ClearRail),
                ("Play Rail (F2)", Ask::PlayRail),
            ] {
                if ui.button(label).clicked() {
                    c.asked.push(ask);
                }
            }
        });
        let r = &mut c.rail;
        ui.add(egui::Slider::new(&mut r.duration_s, 0.5..=30.0).text("Duration (s)"));
        ui.add(egui::Slider::new(&mut r.lead_in_s, 0.0..=5.0).text("Lead-in (s)"));
        ui.add(egui::Slider::new(&mut r.lead_out_s, 0.0..=5.0).text("Lead-out (s)"));
        ui.horizontal(|ui| {
            egui::ComboBox::from_label("Easing").selected_text(r.easing.label()).show_ui(ui, |ui| {
                for e in Easing::ALL {
                    ui.selectable_value(&mut r.easing, e, e.label());
                }
            });
            ui.checkbox(&mut r.looped, "Loop");
        });
        ui.label(format!(
            "Keyframes: {} (start {}, {} between, end {}) | {:.1} s in all",
            r.keys().len(),
            if r.start.is_some() { "set" } else { "unset" },
            r.between.len(),
            if r.end.is_some() { "set" } else { "unset" },
            r.total_s()
        ));
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut c.rail_path).desired_width(180.0));
            if ui.button("Save Rail").clicked() {
                c.asked.push(Ask::SaveRail);
            }
            if ui.button("Load Rail").clicked() {
                c.asked.push(Ask::LoadRail);
            }
        });

        ui.separator();
        ui.horizontal(|ui| {
            ui.checkbox(&mut c.smooth, "Smooth Camera");
            ui.checkbox(&mut c.auto_smooth, "Auto-smooth in Cinema Mode");
        });
        ui.add_enabled_ui(c.smooth || c.auto_smooth, |ui| {
            ui.add(egui::Slider::new(&mut c.move_smooth, 1.0..=30.0).text("Move damping (1/s)"));
            ui.add(egui::Slider::new(&mut c.look_smooth, 1.0..=30.0).text("Look damping (1/s)"));
        });
        ui.horizontal(|ui| {
            let arg = Keyframe::of(camera).eye_arg();
            ui.monospace(&arg);
            if ui.small_button("Copy").clicked() {
                ui.ctx().copy_text(arg);
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The budget paused and given back as it was, on or off; a second lock does not keep the paused flag.
    #[test]
    fn the_quality_lock_gives_the_budget_back() {
        for was in [true, false] {
            let mut b = FrameBudget { enabled: was, ..FrameBudget::app() };
            let mut q = QualityLock::default();
            q.lock(&mut b);
            assert!(!b.enabled && q.locked());
            q.lock(&mut b);
            assert!(!b.enabled);
            q.release(&mut b);
            assert_eq!(b.enabled, was);
            assert!(!q.locked());
            q.release(&mut b);
            assert_eq!(b.enabled, was, "a release without a lock changes nothing");
        }
        // (through the mode: on, the budget paused; off, back; "Lock Quality" off, never paused)
        let mut b = FrameBudget::app();
        let mut c = Cinema::new(true, "test");
        c.hold_quality(&mut b);
        assert!(!b.enabled);
        c.hold_quality(&mut b);
        c.on = false;
        c.hold_quality(&mut b);
        assert!(b.enabled);
        c.lock_quality = false;
        c.on = true;
        c.hold_quality(&mut b);
        assert!(b.enabled);
    }

    /// egui runs once more after the HUD goes, then not until it comes back.
    #[test]
    fn egui_runs_once_more_after_the_hud_goes() {
        let mut c = Cinema::default();
        assert!(c.egui_runs());
        c.egui_ran();
        c.on = true;
        assert!(c.egui_runs(), "the empty frame");
        c.egui_ran();
        assert!(!c.egui_runs());
        c.on = false;
        assert!(c.egui_runs());
    }

    fn key(x: f64, z: f64, yaw: f64, pitch: f64) -> Keyframe {
        Keyframe { eye: [x, 10.0, z], yaw, pitch }
    }

    /// Across ±π the yaw takes the short way: from 170° to -170° through 180°, never back through 0.
    #[test]
    fn the_yaw_turns_the_short_way_across_pi() {
        let (a, b) = (170f64.to_radians(), (-170f64).to_radians());
        assert!((shortest_turn(a, b) - 20f64.to_radians()).abs() < 1e-12);
        assert!((shortest_turn(b, a) + 20f64.to_radians()).abs() < 1e-12);
        for keys in [vec![key(0.0, 0.0, a, 0.0), key(10.0, 0.0, b, 0.0)], vec![key(0.0, 0.0, a, 0.0), key(5.0, 3.0, PI, 0.0), key(10.0, 0.0, b, 0.0)]] {
            for i in 0..=100 {
                let y = path_at(&keys, f64::from(i) / 100.0).yaw;
                let off = shortest_turn(PI, y).abs();
                assert!(off <= 10f64.to_radians() + 1e-9, "{} keys, u {}: {}°", keys.len(), i, y.to_degrees());
            }
        }
        // (and a quarter turn from -170° goes on through 180° to 100°: halfway, 145°)
        let y = path_at(&[key(0.0, 0.0, b, 0.0), key(1.0, 0.0, 100f64.to_radians(), 0.0)], 0.5).yaw;
        assert!((shortest_turn(0.0, y) - 145f64.to_radians()).abs() < 1e-9, "{}", y.to_degrees());
    }

    /// Each easing: 0 at 0, 1 at 1, and never back.
    #[test]
    fn easings_are_monotone_and_exact_at_their_ends() {
        for e in Easing::ALL {
            assert_eq!(e.apply(0.0), 0.0, "{e:?}");
            assert_eq!(e.apply(1.0), 1.0, "{e:?}");
            let mut last = 0.0;
            for i in 1..=1000 {
                let v = e.apply(f64::from(i) / 1000.0);
                assert!(v >= last, "{e:?} at {i}");
                last = v;
            }
            assert!((e.apply(0.5) - 0.5).abs() < 1e-12, "{e:?} symmetric");
        }
    }

    /// A curve through five keyframes: on its ends exactly, through each keyframe, and without a jump anywhere.
    #[test]
    fn the_curve_goes_through_its_keyframes_without_a_jump() {
        let keys = [key(0.0, 0.0, 0.0, 0.0), key(20.0, 5.0, 0.8, 0.2), key(25.0, 30.0, 2.0, -0.3), key(10.0, 40.0, 3.0, 0.0), key(0.0, 60.0, -2.9, 0.4)];
        assert_eq!(path_at(&keys, 0.0), keys[0]);
        assert_eq!(path_at(&keys, 1.0), keys[4]);
        assert_eq!(path_at(&keys, -0.5), keys[0]);
        assert_eq!(path_at(&keys, 1.5), keys[4]);
        // (each keyframe met along the way: the pose nearest to it on a fine sampling is it)
        let samples: Vec<Keyframe> = (0..=20000).map(|i| path_at(&keys, f64::from(i) / 20000.0)).collect();
        for k in &keys {
            let near = samples.iter().map(|s| distance(s.eye, k.eye)).fold(f64::MAX, f64::min);
            assert!(near < 0.01, "{k:?}: {near}");
        }
        // (no jump: neighbouring samples close, the yaw included across the turn from 3 to -2.9; the end the keyframe's own angle)
        let mut turned = 0.0;
        for w in samples.windows(2) {
            assert!(distance(w[0].eye, w[1].eye) < 0.05, "{w:?}");
            let turn = shortest_turn(w[0].yaw, w[1].yaw);
            assert!(turn.abs() < 0.01, "{w:?}");
            turned += turn;
            assert!((w[1].pitch - w[0].pitch).abs() < 0.01, "{w:?}");
        }
        // (and no wrong way: 0 to 3 rad, then on to -2.9 by the short arc, 0.38 rad more)
        assert!((turned - (3.0 + shortest_turn(3.0, -2.9))).abs() < 1e-6, "{turned}");
    }

    /// The rail's time: held at its start through the lead-in, eased between, held at the end, looped or over.
    #[test]
    fn the_rail_holds_its_ends_through_its_leads() {
        let mut c = Cinema::default();
        assert!(c.play().is_err(), "no start nor end");
        c.rail.start = Some(key(0.0, 0.0, 3.0, 0.0));
        c.rail.end = Some(key(10.0, 0.0, -3.0, 0.2));
        (c.rail.duration_s, c.rail.lead_in_s, c.rail.lead_out_s) = (2.0, 0.5, 0.5);
        let r = &c.rail;
        assert_eq!(r.pose_at(0.25), r.start);
        assert_eq!(r.pose_at(0.5), r.start);
        assert_eq!(r.pose_at(2.5), r.end);
        assert_eq!(r.pose_at(2.9), r.end);
        let mid = r.pose_at(1.5).unwrap();
        assert!((mid.eye[0] - 5.0).abs() < 1e-9 && (shortest_turn(PI, mid.yaw)).abs() < 1e-9, "{mid:?}");
        // (played: the HUD hidden while it plays, back as it was after its last pose)
        c.on = false;
        c.play().unwrap();
        assert!(c.hud_hidden());
        let mut frames = 0;
        while c.advance(0.125).is_some() {
            frames += 1;
            assert!(frames < 100);
        }
        assert!(c.playing.is_none() && !c.on);
        assert_eq!(frames, 25, "0 to 3 s every 0.125 s");
        // (looped: on and on)
        c.rail.looped = true;
        c.play().unwrap();
        for _ in 0..200 {
            assert!(c.advance(0.125).is_some());
        }
        c.stop();
        assert!(!c.on);
    }

    /// A rail saved and read back is the same rail.
    #[test]
    fn a_rail_reads_back_as_saved() {
        let mut r = Rail { duration_s: 4.5, lead_in_s: 1.0, easing: Easing::CubicInOut, looped: true, ..Default::default() };
        r.start = Some(key(1.0, 2.0, 0.1, 0.0));
        r.between = vec![key(3.0, 4.0, 0.5, 0.1), key(5.0, 6.0, 1.0, -0.1)];
        r.end = Some(key(7.0, 8.0, 1.5, 0.2));
        let back = rail_of_json(&rail_json(&r, "test-forest")).unwrap();
        assert_eq!(back, r);
        assert!(rail_of_json("{}").is_err());
    }
}
