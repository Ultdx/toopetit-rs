//! The granular matter's panel (a section of the telemetry, F3): the flow on or off, and per matter whether it moves and, for sand, gravel and
//! snow, its angle of repose. Read from the world before the frame's interface, its changes written back after it
//! ([`GranularPanel::apply`]): the interface never holds the world.

use tp_world::{GranularMatter, VoxelWorld};

/// What the panel shows and what was changed in it this frame.
pub struct GranularPanel {
    pub flow: bool,
    pub matters: Vec<GranularMatter>,
    changed_flow: bool,
    changed: Vec<usize>,
}

impl GranularPanel {
    /// The world's flow and matters as they are now.
    pub fn of(world: &VoxelWorld) -> Self {
        Self { flow: world.granular_flow, matters: world.granular_matters(), changed_flow: false, changed: Vec::new() }
    }

    /// The changes made in the panel written to the world.
    pub fn apply(self, world: &mut VoxelWorld) {
        if self.changed_flow {
            world.granular_flow = self.flow;
        }
        for i in self.changed {
            let m = &self.matters[i];
            world.set_granular_enabled(m.entry, m.enabled);
            if let Some(deg) = m.repose_deg {
                world.set_repose_deg(m.entry, deg);
            }
        }
    }
}

/// The panel, a section of the telemetry (F3): `draw_overlay`'s `sections`.
pub fn section(ui: &mut egui::Ui, panel: &mut GranularPanel) {
    ui.separator();
    egui::CollapsingHeader::new("Granular Matter").default_open(false).show(ui, |ui| {
        if ui.checkbox(&mut panel.flow, "Flow: sand slides to its angle of repose, soil and grass crumble").changed() {
            panel.changed_flow = true;
        }
        ui.add_enabled_ui(panel.flow, |ui| {
            egui::Grid::new("granular-matters").num_columns(3).striped(true).show(ui, |ui| {
                for (i, m) in panel.matters.iter_mut().enumerate() {
                    let mut changed = ui.checkbox(&mut m.enabled, m.name.as_str()).changed();
                    match (&mut m.repose_deg, m.base_repose_deg) {
                        (Some(deg), Some(base)) => {
                            changed |= ui.add_enabled(m.enabled, egui::Slider::new(deg, tp_physics::granular::REPOSE_LEAST..=tp_physics::granular::REPOSE_MOST).suffix("°").text("repose")).changed();
                            if ui.add_enabled(m.enabled && (*deg - base).abs() > 0.05, egui::Button::new("Reset")).clicked() {
                                *deg = base;
                                changed = true;
                            }
                        }
                        _ => {
                            ui.label(if m.cohesive { "crumbles" } else { "" });
                            ui.label("");
                        }
                    }
                    ui.end_row();
                    if changed {
                        panel.changed.push(i);
                    }
                }
            });
        });
    });
}
