//! The F3 panel's "Actors & Vehicles" section, and the tools it goes with: the Torch tool (key `0`, the game SDK's torches,
//! [`tp_sdk::game::torches`]) and its settings.

use glam::DVec3;
use tp_physics::ObjectId;
use tp_sdk::game::torches::{TorchLook, clear_torches, place_torch};

use crate::ActiveApp;

/// The section's state, kept from frame to frame: the torches' look, those put down, what was asked this frame.
#[derive(Debug, Default)]
pub struct ActorsPanel {
    pub torch: TorchLook,
    /// The torches the Torch tool put down in this scene (cleared with it).
    pub torches: Vec<ObjectId>,
    /// "Clear Torches" pressed this frame.
    pub clear_torches: bool,
}

/// The section in the F3 panel.
pub fn section(ui: &mut egui::Ui, p: &mut ActorsPanel) {
    ui.separator();
    egui::CollapsingHeader::new("Actors & Vehicles").default_open(true).show(ui, |ui| {
        ui.label(egui::RichText::new("Torch (0): click a floor or a wall").small());
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut p.torch.radius_m, 1.0..=12.0).step_by(0.5).text("Light").suffix(" m"));
        });
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut p.torch.warmth, 0.0..=1.0).text("Warmth"));
            let n = p.torches.len();
            p.clear_torches |= ui.add_enabled(n > 0, egui::Button::new(format!("Clear Torches ({n})"))).clicked();
        });
    });
}

impl ActiveApp {
    /// The Torch tool: a torch where the aim meets a floor or a wall, drawn and lit at once (paused too).
    pub(crate) fn use_torch_tool(&mut self) {
        let (eye, fwd) = (DVec3::from_array(self.camera.eye), DVec3::from_array(self.camera.forward()));
        let Some(hit) = self.world.reach(eye, fwd, 80.0) else { return self.set_toast("Nothing to put a torch on") };
        match place_torch(&mut self.world, &hit, &self.actors_ui.torch) {
            Ok(oid) => {
                self.actors_ui.torches.push(oid);
                self.sync_world_to_renderer();
                self.set_toast(format!("Torch {} ({:.1} m of light)", self.actors_ui.torches.len(), self.actors_ui.torch.radius_m));
            }
            Err(why) => self.set_toast(why),
        }
    }

    /// What the section asked for this frame.
    pub(crate) fn apply_actors_panel(&mut self) {
        if std::mem::take(&mut self.actors_ui.clear_torches) {
            let n = clear_torches(&mut self.world, &mut self.actors_ui.torches);
            self.sync_world_to_renderer();
            self.set_toast(format!("{n} torches cleared"));
        }
    }
}
