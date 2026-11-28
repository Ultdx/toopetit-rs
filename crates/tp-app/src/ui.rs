//! `egui 0.35` F3 telemetry overlay and interactive Phase 42 visual control panel (English only).

use tp_render::{AaMode, Camera, GpuCapabilities, RenderOptions, RenderStats, TonemapMode};

/// Actions requested from the F3 overlay back to the main application loop.
#[derive(Debug, Default)]
pub struct UiActions {
    pub load_scene: Option<String>,
    pub reload_scene: bool,
    pub reset_camera: bool,
}

/// Draw the compact F3 telemetry HUD and visual feature panel.
#[allow(clippy::too_many_arguments)]
pub fn draw_overlay(
    ctx: &egui::Context,
    visible: bool,
    caps: &GpuCapabilities,
    stats: &RenderStats,
    fps: f64,
    cpu_ms: f64,
    camera: &Camera,
    fly_speed: f64,
    current_scene: &str,
    available_scenes: &[String],
    options: &mut RenderOptions,
    toast: Option<&str>,
) -> UiActions {
    let mut actions = UiActions::default();

    // Always show a subtle hot-reload toast at top-center when active.
    if let Some(msg) = toast {
        egui::Area::new(egui::Id::new("tp-toast"))
            .anchor(egui::Align2::CENTER_TOP, [0.0, 12.0])
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.label(egui::RichText::new(msg).strong());
                });
            });
    }

    if !visible {
        egui::Area::new(egui::Id::new("tp-hint"))
            .anchor(egui::Align2::LEFT_TOP, [10.0, 10.0])
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(egui::Color32::from_black_alpha(130))
                    .inner_margin(egui::Margin::symmetric(8, 4))
                    .corner_radius(4.0)
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "{current_scene} | {:.0} FPS ({:.2} ms GPU) | F3: Telemetry | RMB: Look | WASD: Fly",
                                fps, stats.timings.total_gpu_ms
                            ))
                            .small()
                            .color(egui::Color32::from_gray(230)),
                        );
                    });
            });
        return actions;
    }

    egui::Window::new("Voxel Lab Telemetry (F3)")
        .default_pos([12.0, 12.0])
        .default_width(340.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.label(
                egui::RichText::new(format!("{} ({:?})", caps.adapter_name, caps.backend))
                    .small()
                    .strong(),
            );
            ui.label(format!(
                "FPS: {:5.1} | CPU: {:5.2} ms | GPU: {:5.2} ms | {}x{}",
                fps, cpu_ms, stats.timings.total_gpu_ms, stats.width, stats.height
            ));
            ui.label(format!(
                "Eye: ({:.2}, {:.2}, {:.2}) m | Speed: {:.1} m/s",
                camera.eye[0], camera.eye[1], camera.eye[2], fly_speed
            ));
            ui.label(format!(
                "Objects: {} | Tree Nodes: {} | Atlas: {} bricks ({} layers, {:.1} MB)",
                stats.objects,
                stats.tree_nodes,
                stats.atlas_bricks,
                stats.atlas_layers,
                stats.atlas_data_mb
            ));

            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Scene:");
                egui::ComboBox::from_id_salt("scene-selector")
                    .selected_text(current_scene)
                    .show_ui(ui, |ui| {
                        for id in available_scenes {
                            if ui.selectable_label(id == current_scene, id).clicked() && id != current_scene {
                                actions.load_scene = Some(id.clone());
                            }
                        }
                    });
                if ui.button("Reload (F5)").clicked() {
                    actions.reload_scene = true;
                }
                if ui.button("Reset Cam (R)").clicked() {
                    actions.reset_camera = true;
                }
            });

            ui.separator();
            egui::CollapsingHeader::new("GPU Pass Timings (ms)")
                .default_open(true)
                .show(ui, |ui| {
                    if stats.timings.passes.is_empty() {
                        ui.label("GPU timestamp queries unavailable on this adapter.");
                    } else {
                        egui::Grid::new("pass-timings-grid")
                            .striped(true)
                            .num_columns(3)
                            .show(ui, |ui| {
                                ui.strong("Pass");
                                ui.strong("Last");
                                ui.strong("EMA");
                                ui.end_row();
                                for p in &stats.timings.passes {
                                    ui.label(&p.name);
                                    ui.monospace(format!("{:6.3}", p.last_ms));
                                    ui.monospace(format!("{:6.3}", p.avg_ms));
                                    ui.end_row();
                                }
                            });
                    }
                });

            ui.separator();
            egui::CollapsingHeader::new("Phase 42 Visual Layers & Lighting")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut options.surfaces, "PBR Tiles");
                        ui.checkbox(&mut options.tiles_triplanar, "Triplanar");
                        ui.checkbox(&mut options.tiles_hex, "Hex");
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut options.splat, "Splat Blend");
                        ui.checkbox(&mut options.tufts, "Grass Tufts");
                        ui.checkbox(&mut options.foliage, "Crown Fronds");
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut options.contact_shadows, "SSCS");
                        ui.checkbox(&mut options.sun_map, "Sun Maps");
                        ui.checkbox(&mut options.light_grid, "Light Grids");
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut options.smooth_surface, "Smooth Surface");
                        ui.checkbox(&mut options.beams, "Beams");
                        ui.checkbox(&mut options.volumetric, "Volumetric");
                    });

                    let mut tod_on = options.time_of_day.is_some();
                    let mut tod = options.time_of_day.unwrap_or(10.5);
                    ui.horizontal(|ui| {
                        if ui.checkbox(&mut tod_on, "Sun Hour").changed() {
                            options.time_of_day = if tod_on { Some(tod) } else { None };
                        }
                        if tod_on
                            && ui
                                .add(egui::Slider::new(&mut tod, 0.0..=24.0).suffix(" h"))
                                .changed()
                        {
                            options.time_of_day = Some(tod);
                        }
                    });
                    ui.add(
                        egui::Slider::new(&mut options.detail_scale, 0.5..=2.5)
                            .text("LOD Scale"),
                    );
                });

            ui.separator();
            egui::CollapsingHeader::new("Post-Processing & Debug Views")
                .default_open(false)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("AA:");
                        for mode in [AaMode::Taa, AaMode::Smaa, AaMode::Fxaa, AaMode::None] {
                            ui.selectable_value(&mut options.post.aa_mode, mode, mode.as_str());
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Tonemap:");
                        for tm in [TonemapMode::Neutral, TonemapMode::AgX, TonemapMode::Shoulder] {
                            ui.selectable_value(&mut options.post.tonemap, tm, tm.as_str());
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut options.post.bloom, "Bloom");
                        ui.checkbox(&mut options.post.auto_exposure, "Auto Exposure");
                    });
                    ui.horizontal(|ui| {
                        ui.label("View:");
                        for (val, name) in [(0, "Lit"), (1, "Bricks"), (3, "LOD"), (4, "Normals"), (5, "Steps")] {
                            ui.selectable_value(&mut options.view_mode, val, name);
                        }
                    });
                });
        });

    actions
}
