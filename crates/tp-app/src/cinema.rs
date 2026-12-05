//! Cinema Mode (session 45, Yohan's): the image with no HUD at all (`F1`, `--cinema`), the window fullscreen (`F11`), the quality held
//! at its finest while it lasts (the frame budget paused). The tools still work, silently.

use tp_render::FrameBudget;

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
    /// Asked from the panel, done by the app after the frame.
    pub asked: Vec<Ask>,
}

impl Default for Cinema {
    fn default() -> Self {
        Self { on: false, lock_quality: true, quality: QualityLock::default(), egui_cleared: false, asked: Vec::new() }
    }
}

/// What the panel asks of the app.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ask {
    Toggle,
    Fullscreen,
}

impl Cinema {
    pub fn new(on: bool) -> Self {
        Self { on, ..Default::default() }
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
pub fn section(ui: &mut egui::Ui, c: &mut Cinema) {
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
        let mut c = Cinema::new(true);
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
}
