//! `egui 0.35` F3 telemetry overlay, visual controls and the live simulation HUD
//! (100% English).

use tp_render::{AaMode, Camera, GpuCapabilities, RenderOptions, RenderStats, TonemapMode};
use tp_sdk::game::tools::{BLAST_RADIUS, DIG_RADIUS};
use tp_world::{WeatherPreset, WorldStats};

/// Interactive sandbox tool triggered with Left Mouse Button in `tp-app`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SandboxTool {
    #[default]
    Inspect,
    Dig,
    Explode,
    Shoot,
    Ignite,
    Water,
    SpawnActor,
    Spring,
    Slice,
    /// A torch put down where the aim meets a floor or a wall (`ui_actors.rs`).
    Torch,
}

impl SandboxTool {
    pub const ALL: [SandboxTool; 10] = [
        SandboxTool::Inspect,
        SandboxTool::Dig,
        SandboxTool::Explode,
        SandboxTool::Shoot,
        SandboxTool::Ignite,
        SandboxTool::Water,
        SandboxTool::SpawnActor,
        SandboxTool::Spring,
        SandboxTool::Slice,
        SandboxTool::Torch,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SandboxTool::Inspect => "Inspect (1)",
            SandboxTool::Dig => "Dig (2)",
            SandboxTool::Explode => "Explode (3)",
            SandboxTool::Shoot => "Shoot (4)",
            SandboxTool::Ignite => "Fire (5)",
            SandboxTool::Water => "Water (6)",
            SandboxTool::SpawnActor => "Actor (7)",
            SandboxTool::Spring => "Spring (8)",
            SandboxTool::Slice => "Slice (9, T turns)",
            SandboxTool::Torch => "Torch (0)",
        }
    }
}

/// The water's settings: what a spring of the Spring tool gives (L/s), how many run, the water's steps a world step.
#[derive(Debug, Clone, Copy)]
pub struct SpringPanel {
    pub rate: f64,
    pub count: usize,
    pub speed: usize,
}

/// The Dig and Explode tools' sizes (their radius, m), within the game SDK's limits (`DIG_RADIUS`, `BLAST_RADIUS`).
#[derive(Debug, Clone, Copy)]
pub struct ToolSizes {
    pub dig_m: f64,
    pub blast_m: f64,
}

impl Default for ToolSizes {
    fn default() -> Self {
        Self { dig_m: DIG_RADIUS.default, blast_m: BLAST_RADIUS.default }
    }
}

/// Actions requested from the F3 overlay back to the main application loop.
#[derive(Debug, Default)]
pub struct UiActions {
    pub load_scene: Option<String>,
    pub reload_scene: bool,
    /// The scene loaded again, seen from where the eye is (an option its trees are made with changed).
    pub reload_in_place: bool,
    pub reset_camera: bool,
    pub undo: bool,
    pub redo: bool,
    pub weather_preset: Option<WeatherPreset>,
    pub stop_springs: bool,
}

/// The Slice tool's cut over the image: a line through the middle of the screen, `angle` radians from upright.
pub fn draw_slice_line(ctx: &egui::Context, angle: f64) {
    let c = ctx.content_rect().center();
    let half = egui::vec2(angle.sin() as f32, angle.cos() as f32) * 70.0;
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("tp-slice")));
    painter.line_segment([c - half, c + half], egui::Stroke::new(3.0, egui::Color32::from_black_alpha(150)));
    painter.line_segment([c - half, c + half], egui::Stroke::new(1.5, egui::Color32::from_rgb(255, 196, 64)));
}

/// Draw the compact F3 telemetry HUD, visual feature controls, and live physics simulation panel.
#[allow(clippy::too_many_arguments)]
pub fn draw_overlay(
    ctx: &egui::Context,
    visible: bool,
    caps: &GpuCapabilities,
    stats: &RenderStats,
    world_stats: &WorldStats,
    sim_running: &mut bool,
    time_scale: &mut f64,
    active_tool: &mut SandboxTool,
    // (the weather in play, `WeatherPreset::in_play`: none lit when it is no preset's)
    current_weather: Option<WeatherPreset>,
    fps: f64,
    cpu_ms: f64,
    camera: &Camera,
    fly_speed: f64,
    current_scene: &str,
    available_scenes: &[String],
    options: &mut RenderOptions,
    toast: Option<&str>,
    springs: &mut SpringPanel,
    sizes: &mut ToolSizes,
    // (the panels of their own modules, drawn after Physics & Sandbox: `ui_actors.rs`, `ui_granular.rs`)
    sections: &mut dyn FnMut(&mut egui::Ui),
) -> UiActions {
    let mut actions = UiActions::default();

    // Always show a subtle status toast at top-center when active.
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
                                "{current_scene} | {:.0} FPS ({:.2} ms GPU | {:.2} ms Sim) | Tool: {} | F3: HUD | RMB: Look | LMB: Use",
                                fps, stats.timings.total_gpu_ms, world_stats.step_ms, active_tool.label()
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
        .default_width(360.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.label(
                egui::RichText::new(format!("{} ({:?})", caps.adapter_name, caps.backend))
                    .small()
                    .strong(),
            );
            let res_str = if stats.trace_width != 0
                && (stats.trace_width != stats.width || stats.trace_height != stats.height)
            {
                format!(
                    "{}x{} -> {}x{}",
                    stats.trace_width, stats.trace_height, stats.width, stats.height
                )
            } else {
                format!("{}x{}", stats.width, stats.height)
            };
            ui.label(format!(
                "FPS: {:5.1} | CPU: {:5.2} ms | GPU: {:5.2} ms | {res_str}",
                fps, cpu_ms, stats.timings.total_gpu_ms
            ));
            ui.label(format!("Drawn: {}", stats.quality_line()));
            ui.label(format!(
                "Eye: ({:.2}, {:.2}, {:.2}) m | Speed: {:.1} m/s",
                camera.eye[0], camera.eye[1], camera.eye[2], fly_speed
            ));
            ui.label(format!(
                "Objects: {} | Tree Nodes: {} | Atlas: {} bricks ({} layers, {:.1} MB, P={:.2})",
                stats.objects,
                stats.tree_nodes,
                stats.atlas_bricks,
                stats.atlas_layers,
                stats.atlas_data_mb,
                stats.atlas_pressure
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
            egui::CollapsingHeader::new("Physics & Sandbox")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let play_label = if *sim_running { "Pause (P)" } else { "Resume (P)" };
                        if ui.button(play_label).clicked() {
                            *sim_running = !*sim_running;
                        }
                        if ui.button("Undo (Z)").clicked() {
                            actions.undo = true;
                        }
                        if ui.button("Redo (Y)").clicked() {
                            actions.redo = true;
                        }
                    });
                    ui.add(
                        egui::Slider::new(time_scale, 0.05..=1.0)
                            .text("Time Scale")
                            .suffix("x"),
                    );
                    ui.add(egui::Slider::new(&mut springs.speed, 1..=4).text("Water Speed").suffix("x"));
                    ui.horizontal_wrapped(|ui| {
                        ui.label("LMB:");
                        for tool in SandboxTool::ALL {
                            ui.selectable_value(active_tool, tool, tool.label());
                        }
                    });
                    match *active_tool {
                        SandboxTool::Dig => {
                            ui.add(egui::Slider::new(&mut sizes.dig_m, DIG_RADIUS.range()).logarithmic(true).fixed_decimals(2).text("Dig Radius").suffix(" m"));
                        }
                        SandboxTool::Explode => {
                            ui.add(egui::Slider::new(&mut sizes.blast_m, BLAST_RADIUS.range()).logarithmic(true).fixed_decimals(2).text("Blast Radius").suffix(" m"));
                        }
                        _ => {}
                    }
                    if *active_tool == SandboxTool::Spring || springs.count > 0 {
                        ui.horizontal(|ui| {
                            ui.add(egui::Slider::new(&mut springs.rate, 5.0..=1000.0).logarithmic(true).text("Spring").suffix(" L/s"));
                            if ui.add_enabled(springs.count > 0, egui::Button::new(format!("Stop springs ({})", springs.count))).clicked() {
                                actions.stop_springs = true;
                            }
                        });
                    }
                    ui.horizontal(|ui| {
                        ui.label("Weather:");
                        for (preset, name) in [
                            (WeatherPreset::Clear, "Clear"),
                            (WeatherPreset::Rain, "Rain"),
                            (WeatherPreset::Storm, "Storm"),
                            (WeatherPreset::Snow, "Snow"),
                            (WeatherPreset::Blizzard, "Blizzard"),
                        ] {
                            if ui.selectable_label(current_weather == Some(preset), name).clicked() {
                                actions.weather_preset = Some(preset);
                            }
                        }
                    });
                    ui.label(format!(
                        "Tick: {} | Step: {:.2} ms (Contacts: {:.2} | Rapier: {:.2})",
                        world_stats.tick,
                        world_stats.step_ms,
                        world_stats.physics.contacts_ms,
                        world_stats.physics.rapier_ms,
                    ));
                    ui.label(format!(
                        "Bodies: {} awake / {} dyn | Cols: {} | Actors: {} | Vehicles: {}",
                        world_stats.physics.awake_bodies,
                        world_stats.physics.dynamic_bodies,
                        world_stats.column_count,
                        world_stats.actor_count,
                        world_stats.vehicle_count,
                    ));
                    ui.label(format!(
                        "Chunks: {} | Grains: {} | Fire: {} bricks | Water: {}/{} tiles",
                        world_stats.flying_chunks,
                        world_stats.grain_count,
                        world_stats.burning_bricks,
                        world_stats.water_active_tiles,
                        world_stats.water_total_tiles,
                    ));
                });

            sections(ui);

            ui.separator();
            egui::CollapsingHeader::new("GPU Pass Timings (ms)")
                .default_open(false)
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
            // (the frame budget, the oracle's `frameBudget`/`minScale`: the resolution, then the tree's detail, follow the frame rate)
            egui::CollapsingHeader::new("Quality & Frame Budget")
                .default_open(false)
                .show(ui, |ui| {
                    let b = &mut options.budget;
                    ui.checkbox(&mut b.enabled, "Adapt to the frame rate");
                    ui.add(egui::Slider::new(&mut b.target_fps, 20.0..=240.0).step_by(1.0).text("Least FPS"));
                    let least = b.target_fps;
                    ui.add(egui::Slider::new(&mut b.comfort_fps, least..=(least * 2.0).max(least + 1.0)).step_by(1.0).text("Aimed FPS"));
                    if options.post.aa_mode == AaMode::Taa {
                        ui.add(
                            egui::Slider::new(&mut options.post.reconstruct_scale, 0.50..=1.00)
                                .step_by(0.05)
                                .text("Resolution (best)"),
                        );
                        ui.add(egui::Slider::new(&mut b.min_resolution, 0.50..=1.00).step_by(0.01).text("Resolution (least)"));
                    }
                    ui.add(egui::Slider::new(&mut options.detail_scale, 0.5..=2.5).text("LOD Scale (finest)"));
                    ui.add(egui::Slider::new(&mut b.coarsest_detail_scale, 0.5..=2.5).text("LOD Scale (coarsest)"));
                    ui.add(egui::Slider::new(&mut options.detail_reach_m, 0.0..=16.0).text("Fine Reach (m, farthest)"));
                    ui.add(egui::Slider::new(&mut b.least_reach_m, 0.0..=16.0).text("Fine Reach (m, least)"));
                    // (the terrain's window of roots is made at the load: the distance asked applies when the scene is loaded again)
                    // (shown: what the next load draws, 14 km outdoors by default; 0 the scene's own)
                    let mut km = options.view_distance_m.or(options.outdoor_view_m).map_or(0.0, |m| m as f64 / 1000.0);
                    if ui.add(egui::Slider::new(&mut km, 0.0..=14.0).step_by(0.5).text("View (km, 0: the scene's), at Reload")).changed() {
                        options.view_distance_m = (km > 0.0).then_some((km * 1000.0) as f32);
                        options.outdoor_view_m = None;
                    }
                    ui.label(egui::RichText::new(format!("Drawn: {}", stats.quality_line())).small());
                });

            ui.separator();
            egui::CollapsingHeader::new("Visual Layers & Lighting")
                .default_open(false)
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
                        actions.reload_in_place |= ui
                            .checkbox(&mut options.near_crowns, "Fine Crowns")
                            .on_hover_text("Up close, trees in branches and fronds alone, without their voxel crowns (the scene is loaded again)")
                            .changed();
                        actions.reload_in_place |= ui
                            .checkbox(&mut options.far_canopy, "Far Forests")
                            .on_hover_text("Past 2 km, the trees drawn as their forest's canopy (the scene is loaded again)")
                            .changed();
                    });
                    if options.near_crowns && options.foliage {
                        let mut dist = options.fine_crown_distance_m.unwrap_or(50.0);
                        if ui
                            .add(
                                egui::Slider::new(&mut dist, 10.0..=120.0)
                                    .step_by(1.0)
                                    .suffix(" m")
                                    .text("Fine Crown Dist"),
                            )
                            .on_hover_text("Distance where trees switch from fine frond crowns alone to voxel crowns alone")
                            .changed()
                        {
                            options.fine_crown_distance_m = Some(dist);
                        }
                    }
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
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut options.skins.on, "Skins").on_hover_text("Characters whose model has a skin drawn as one surface that bends, not in their rigid parts");
                        ui.checkbox(&mut options.skins.cloth, "Cloth").on_hover_text("Their skirts and capes hung and blown; off, rigid, carried by their part");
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
                        egui::Slider::new(&mut options.sun_soft, 0.01..=0.15)
                            .text("Sun Softness"),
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
                    if options.post.aa_mode == AaMode::Taa {
                        // (the resolution itself: Quality & Frame Budget)
                        ui.checkbox(&mut options.post.reconstruct, "TAAU (the image rebuilt at the window's size)");
                    }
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
                    // (the image styles, phase 36: `STYLE_PRESET_NAMES`)
                    ui.horizontal(|ui| {
                        ui.label("Style:");
                        for (preset, label) in [
                            ("none", "None"),
                            ("comic", "Comic"),
                            ("pixel", "Pixel 16-bit"),
                            ("pixel8", "Pixel 8-bit"),
                            ("engraving", "Engraving"),
                            ("painting", "Painting"),
                        ] {
                            let style = tp_scene::style::resolve_style(Some(&tp_scene::style::StyleChoice::Preset(preset.into())));
                            if ui.selectable_label(options.style == style, label).clicked() {
                                options.style = style;
                            }
                        }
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
