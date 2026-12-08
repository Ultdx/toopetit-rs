//! Definitions and scripted live actions for all 16 Director's Cut v4 showcase shots.

use glam::{DQuat, DVec3};
use rapier3d::prelude::{Pose, RigidBodyType, Rotation, Vector};
use serde_json::json;
use tp_game::WorldSync;
use tp_physics::ObjectId;
use tp_render::{Camera, GpuContext, VoxelRenderer};
use tp_scene::models::read_scene_model;
use tp_scene::vehicles::read_scene_vehicle;
use tp_scene::weather::{Strike, WeatherEvent, WeatherFields, WeatherLightning};
use tp_scene::{AssetSource, LoadedScene};
use tp_sdk::game::character::{CharacterController, character_state};
use tp_sdk::game::characters::spawn_character;
use tp_sdk::game::held::{HeldKind, HeldTool, hold_tool};
use tp_sdk::game::input::Controls;
use tp_sdk::game::torches::{TorchLook, place_torch};
use tp_sdk::game::vehicle::{Pilot, pilot_view, vehicles};
use tp_world::{
    ACTOR_TOOL_MODELS, Command, FIXED_DT, ModifyOp, ModifyShape, UndoMode, VoxelWorld,
    WeatherCommand,
};

/// Static metadata for each of the 15 Director's Cut v3 shots.
pub struct ShotSpec {
    pub title: &'static str,
    pub scene_id: &'static str,
    pub duration_s: f64,
    pub sun_hour: f32,
    pub warm_rounds: usize,
    pub settle_frames: u32,
    pub auto_exposure: Option<bool>,
    pub max_exposure: Option<f32>,
    pub force_view_km: Option<f32>,
}

pub fn shot_spec(id: u32) -> Option<ShotSpec> {
    Some(match id {
        1 => ShotSpec {
            title: "5-Blast Beach Orbit -> Crater Voxel Close-Up",
            scene_id: "showcase-coast",
            duration_s: 4.8,
            sun_hour: 16.5,
            warm_rounds: 48,
            settle_frames: 12,
            auto_exposure: None,
            max_exposure: None,
            force_view_km: None,
        },
        2 => ShotSpec {
            title: "Macro Zoom Horizontal Tree Cut & Wood Rings",
            scene_id: "forest-slice",
            duration_s: 3.6,
            sun_hour: 8.2,
            warm_rounds: 48,
            settle_frames: 12,
            auto_exposure: None,
            max_exposure: None,
            force_view_km: None,
        },
        3 => ShotSpec {
            title: "Great Pyramid Distance -> Zoom, Dig & Macro Voxel Orbit",
            scene_id: "dunes",
            duration_s: 4.8,
            sun_hour: 15.8,
            warm_rounds: 56,
            settle_frames: 12,
            auto_exposure: None,
            max_exposure: None,
            force_view_km: None,
        },
        4 => ShotSpec {
            title: "Real-Time Carved River Branch & Live Water Flow",
            scene_id: "test-river",
            duration_s: 4.6,
            sun_hour: 9.5,
            warm_rounds: 48,
            settle_frames: 12,
            auto_exposure: None,
            max_exposure: None,
            force_view_km: None,
        },
        5 => ShotSpec {
            title: "Forest Tree & Grass Fire -> Water Extinguish & Vapor",
            scene_id: "forest-fire",
            duration_s: 4.6,
            sun_hour: 16.8,
            warm_rounds: 48,
            settle_frames: 12,
            auto_exposure: None,
            max_exposure: Some(1.6),
            force_view_km: None,
        },
        6 => ShotSpec {
            title: "Surface Entry Into Dark Ore Cavern -> Torch & Mining",
            scene_id: "ore-cave",
            duration_s: 4.8,
            sun_hour: 10.2,
            warm_rounds: 48,
            settle_frames: 20,
            auto_exposure: Some(true),
            max_exposure: Some(1.45),
            force_view_km: None,
        },
        7 => ShotSpec {
            title: "Alpine Granite Crag Voronoi Shatter",
            scene_id: "alpine-boulder",
            duration_s: 3.4,
            sun_hour: 7.8,
            warm_rounds: 48,
            settle_frames: 12,
            auto_exposure: None,
            max_exposure: None,
            force_view_km: None,
        },
        8 => ShotSpec {
            title: "Hollow Alveolar Bricks -> White Paint -> Breach -> Macro Broken Brick",
            scene_id: "brick-house",
            duration_s: 6.2,
            sun_hour: 16.0,
            warm_rounds: 48,
            settle_frames: 12,
            auto_exposure: None,
            max_exposure: None,
            force_view_km: None,
        },
        9 => ShotSpec {
            title: "Beach Driving & Tire Prints Close-Up",
            scene_id: "showcase-coast",
            duration_s: 4.5,
            sun_hour: 16.2,
            warm_rounds: 48,
            settle_frames: 12,
            auto_exposure: None,
            max_exposure: None,
            force_view_km: None,
        },
        10 => ShotSpec {
            title: "Erika Sprinting Through Alpine Blizzard & HD Conifers",
            scene_id: "snow-mountains",
            duration_s: 3.5,
            sun_hour: 15.6,
            warm_rounds: 64,
            settle_frames: 24,
            auto_exposure: None,
            max_exposure: None,
            force_view_km: None,
        },
        11 => ShotSpec {
            title: "Fortress Rampart Breach (1.0s Mid-Explosion Cut)",
            scene_id: "fortress",
            duration_s: 1.0,
            sun_hour: 9.0,
            warm_rounds: 64,
            settle_frames: 12,
            auto_exposure: None,
            max_exposure: None,
            force_view_km: None,
        },
        12 => ShotSpec {
            title: "Airplane Soaring Over Demo Bay & Alpine Mountains",
            scene_id: "demo",
            duration_s: 2.0,
            sun_hour: 15.8,
            warm_rounds: 64,
            settle_frames: 12,
            auto_exposure: None,
            max_exposure: None,
            force_view_km: None,
        },
        13 => ShotSpec {
            title: "14 km Cloudy HD Forest -> Erika Pickaxe-Mining Cliff With Sparks",
            scene_id: "grand-landscape",
            duration_s: 5.2,
            sun_hour: 15.6,
            warm_rounds: 64,
            settle_frames: 24,
            auto_exposure: None,
            max_exposure: None,
            force_view_km: Some(14.0),
        },
        14 => ShotSpec {
            title: "Ridge Camp & 14 km Day-to-Night Timelapse With Glowing Sparks",
            scene_id: "grand-landscape",
            duration_s: 4.5,
            sun_hour: 15.6,
            warm_rounds: 64,
            settle_frames: 24,
            auto_exposure: None,
            max_exposure: Some(1.65),
            force_view_km: Some(14.0),
        },
        15 => ShotSpec {
            title: "Sailboat on Open Sea — Fast Overhead Traveling Pass",
            scene_id: "demo",
            duration_s: 3.2,
            sun_hour: 16.0,
            warm_rounds: 56,
            settle_frames: 16,
            auto_exposure: None,
            max_exposure: None,
            force_view_km: None,
        },
        16 => ShotSpec {
            title: "Ocean Storm Lightning Finale & Extended Title Card",
            scene_id: "showcase-coast",
            duration_s: 4.6,
            sun_hour: 18.35,
            warm_rounds: 48,
            settle_frames: 64,
            auto_exposure: None,
            max_exposure: Some(1.25),
            force_view_km: None,
        },
        _ => return None,
    })
}

/// Camera motion program for a Director's Cut v3 clip.
enum CamMotion {
    Fixed {
        eye: DVec3,
        target: DVec3,
        fov: f32,
    },
    Rail {
        eye0: DVec3,
        eye1: DVec3,
        target0: DVec3,
        target1: DVec3,
        fov: f32,
        start_s: f64,
        cubic: bool,
    },
    /// Shot 1: Medium oak trunk framing -> smooth tight macro zoom onto freshly sawed wood rings!
    TreeCutZoom {
        start_eye: DVec3,
        start_target: DVec3,
        zoom_eye: DVec3,
        zoom_target: DVec3,
        end_eye: DVec3,
        end_target: DVec3,
        fov: f32,
    },
    /// Shot 3: Great Pyramid ONLY — distance establishing -> fast swoop zoom -> limestone dig -> macro voxel orbit!
    PyramidZoomDigOrbit {
        far_eye: DVec3,
        far_target: DVec3,
        dig_eye: DVec3,
        dig_target: DVec3,
        orbit_center: DVec3,
        pyr_out: DVec3,
        pyr_right: DVec3,
        fov: f32,
    },
    /// Shot 3: Elevated beach blast orbit -> swoop & zoom tight onto carved 1 cm crater voxels!
    BeachBlastThenZoom {
        center: DVec3,
        radius0: f64,
        radius1: f64,
        angle0: f64,
        angle1: f64,
        height0: f64,
        height1: f64,
        zoom_start_s: f64,
        zoom_eye: DVec3,
        zoom_target: DVec3,
        fov: f32,
    },
    /// Shot 6: Start outside in daylight facing rock cave portal -> glide smoothly into dark ore cavern!
    CaveEntranceGlide {
        out_eye: DVec3,
        out_target: DVec3,
        portal_eye: DVec3,
        portal_target: DVec3,
        in_eye: DVec3,
        in_target: DVec3,
        fov: f32,
    },
    /// Shot 8: Macro hollow alveolar bricks -> pullback for live white painting -> wall breach -> inspect!
    BrickPaintBreach {
        close_eye: DVec3,
        close_target: DVec3,
        paint_eye: DVec3,
        paint_target: DVec3,
        post_eye: DVec3,
        post_target: DVec3,
        fov: f32,
    },
    /// Shot 9: Low seaward chase alongside speeding red car -> brake & swoop low onto 1 cm chevron tire prints!
    BeachDriveThenPrints {
        vehicle_oid: ObjectId,
        zoom_start_s: f64,
        fov: f32,
    },
    /// Shot 10: Front-3/4 tracking shot of Erika sprinting through blizzard & HD needle conifers!
    ErikaSnowTrack {
        actor_id: String,
        run_dir: DVec3,
        fov: f32,
    },
    /// Shot 12: Dynamic wingman-chase camera tracking the voxel airplane soaring over `demo`'s bay & alpine peaks!
    AirplaneFlyby {
        vehicle_oid: ObjectId,
        fov: f32,
    },
    /// Shot 13: High 14 km cloudy panorama scroll -> cubic dive straight into Erika pickaxe-mining the cliff ridge!
    LandscapeToCamp {
        pan_eye0: DVec3,
        pan_eye1: DVec3,
        pan_target0: DVec3,
        pan_target1: DVec3,
        camp_eye: DVec3,
        camp_target: DVec3,
        fov: f32,
    },
    /// Shot 15: Fast overhead traveling pass sweeping swiftly right over the sailboat slicing across open turquoise sea!
    SailboatFastOverhead {
        vehicle_oid: ObjectId,
        fov: f32,
    },
}

/// Horizontal or angled slice event with optional rooted-stump lock & natural felling push.
struct SliceEvent {
    oid: ObjectId,
    point: DVec3,
    normal: DVec3,
    apart: f64,
    trigger_f: u32,
    lock_lower_stump: bool,
    fall_dir: DVec3,
    tip_angvel: f64,
}

/// A single live hollow alveolar brick placement for Shot 8 (`brick-house`).
struct HollowBrickStep {
    frame: u32,
    origin_cm: [i32; 3],
}

/// A single live white-paint stroke over the terracotta exterior face for Shot 8 (`brick-house`).
struct PaintStripStep {
    frame: u32,
    min_cm: [i32; 3],
    max_cm: [i32; 3],
}

/// A live water-pour + fire-douse + water-spray event for Shot 5 (`forest-fire`).
struct WaterDouseStep {
    frame: u32,
    center: DVec3,
    radius_m: f64,
    pour_m3: f64,
    spray_from: DVec3,
}

/// Per-shot runtime state and action script.
pub struct ShotRuntime {
    shot_id: u32,
    duration_s: f64,
    cam: CamMotion,
    extra_warms: Vec<Camera>,
    clock_offset_s: f64,
    shakes: Vec<(f64, f64)>,
    extra_granular_steps: u32,
    sun_hour_sweep: Option<(f32, f32)>,

    slice_event: Option<SliceEvent>,
    dig_events: Vec<(u32, DVec3, f64)>,
    blast_events: Vec<(u32, DVec3, f64, f64, bool, u32)>,
    spring_events: Vec<(u32, DVec3, DVec3, f64)>,
    ignite_events: Vec<(u32, DVec3, f64)>,
    douse_events: Vec<WaterDouseStep>,
    torch_events: Vec<(u32, DVec3, DVec3, TorchLook)>,

    brick_house_oid: Option<ObjectId>,
    brick_house_origin: DVec3,
    brick_mat: u8,
    mortar_mat: u8,
    white_paint_mat: u8,
    hollow_bricks: Vec<HollowBrickStep>,
    paint_strips: Vec<PaintStripStep>,
    macro_brick_probe_f: Option<u32>,
    macro_brick_target: Option<DVec3>,
    macro_brick_side_x: f64,

    character: Option<CharacterController>,
    held_tool: Option<HeldTool>,
    erika_attack_actor: Option<String>,
    pickaxe_dig_center: Option<DVec3>,
    pickaxe_target_oid: Option<ObjectId>,
    pickaxe_ejecta_dir: DVec3,
    pickaxe_ejecta_mats: [u8; 2],
    pickaxe_spark_mats: [u8; 2],
    pickaxe_dig_step: u32,
    pickaxe_period_frames: u32,
    pickaxe_strike_phase: u32,
    pilot: Option<Pilot>,
    airplane_autopilot: bool,
    sailboat_cruise: bool,
    erika_run_dir: [f64; 2],
    erika_stationary: bool,
    drive_steer: f64,
    prints_anchor: Option<(DVec3, DVec3)>,
    last_cam: Option<Camera>,
}

fn ease_smooth(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

fn ease_cubic_in_out(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    if u < 0.5 {
        4.0 * u * u * u
    } else {
        1.0 - (-2.0 * u + 2.0).powi(3) * 0.5
    }
}

fn surface_y(world: &VoxelWorld, x: f64, z: f64) -> f64 {
    tp_world::water_world::surface_at(&world.terrain, x, z).unwrap_or(0.0)
}

impl ShotRuntime {
    fn base(shot_id: u32, duration_s: f64, cam: CamMotion) -> Self {
        Self {
            shot_id,
            duration_s,
            cam,
            extra_warms: Vec::new(),
            clock_offset_s: 0.0,
            shakes: Vec::new(),
            extra_granular_steps: 0,
            sun_hour_sweep: None,
            slice_event: None,
            dig_events: Vec::new(),
            blast_events: Vec::new(),
            spring_events: Vec::new(),
            ignite_events: Vec::new(),
            douse_events: Vec::new(),
            torch_events: Vec::new(),
            brick_house_oid: None,
            brick_house_origin: DVec3::ZERO,
            brick_mat: 0,
            mortar_mat: 0,
            white_paint_mat: 0,
            hollow_bricks: Vec::new(),
            paint_strips: Vec::new(),
            macro_brick_probe_f: None,
            macro_brick_target: None,
            macro_brick_side_x: 1.0,
            character: None,
            held_tool: None,
            erika_attack_actor: None,
            pickaxe_dig_center: None,
            pickaxe_target_oid: None,
            pickaxe_ejecta_dir: DVec3::Y,
            pickaxe_ejecta_mats: [1, 1],
            pickaxe_spark_mats: [1, 1],
            pickaxe_dig_step: 0,
            pickaxe_period_frames: 0,
            pickaxe_strike_phase: 22,
            pilot: None,
            airplane_autopilot: false,
            sailboat_cruise: false,
            erika_run_dir: [0.0, 1.0],
            erika_stationary: false,
            drive_steer: 0.0,
            prints_anchor: None,
            last_cam: None,
        }
    }

    pub fn extra_warm_cameras(&self, _world: &VoxelWorld) -> Vec<Camera> {
        self.extra_warms.clone()
    }

    pub fn frame_time(&self, world: &VoxelWorld) -> f32 {
        (self.clock_offset_s + world.time_s) as f32
    }

    pub fn preview_frames(&self, total_frames: u32) -> Option<[u32; 4]> {
        let at_s = |s: f64| {
            ((s / self.duration_s).clamp(0.0, 0.99) * (total_frames.saturating_sub(1)) as f64).round() as u32
        };
        match self.shot_id {
            1 => Some([at_s(0.45), at_s(1.65), at_s(2.75), at_s(4.55)]),
            2 => Some([at_s(0.15), at_s(0.85), at_s(1.90), at_s(3.25)]),
            3 => Some([at_s(0.15), at_s(1.85), at_s(3.15), at_s(4.55)]),
            4 => Some([at_s(0.25), at_s(1.50), at_s(2.85), at_s(4.35)]),
            5 => Some([at_s(0.25), at_s(1.65), at_s(2.75), at_s(4.25)]),
            6 => Some([at_s(0.20), at_s(1.55), at_s(3.05), at_s(4.50)]),
            7 => Some([at_s(0.10), at_s(0.65), at_s(1.55), at_s(3.05)]),
            8 => Some([at_s(0.45), at_s(2.35), at_s(3.45), at_s(5.85)]),
            9 => Some([at_s(0.45), at_s(1.85), at_s(3.20), at_s(4.30)]),
            10 => Some([at_s(0.15), at_s(1.15), at_s(2.25), at_s(3.25)]),
            11 => Some([at_s(0.05), at_s(0.35), at_s(0.65), at_s(0.95)]),
            12 => Some([at_s(0.10), at_s(0.70), at_s(1.30), at_s(1.90)]),
            13 => Some([at_s(0.25), at_s(2.05), at_s(3.85), at_s(4.95)]),
            14 => Some([at_s(0.15), at_s(1.65), at_s(2.85), at_s(4.30)]),
            15 => Some([at_s(0.15), at_s(1.15), at_s(2.05), at_s(3.05)]),
            16 => Some([at_s(0.30), at_s(1.50), at_s(2.14), at_s(3.60)]),
            _ => None,
        }
    }

    pub fn camera_at(&mut self, t_clip: f64, world: &VoxelWorld) -> Camera {
        let dur = self.duration_s.max(0.1);
        let cam = match &self.cam {
            CamMotion::Fixed { eye, target, fov } => {
                Camera::look_at(eye.to_array(), target.to_array(), *fov)
            }
            CamMotion::Rail { eye0, eye1, target0, target1, fov, start_s, cubic } => {
                let raw = ((t_clip - *start_s) / (dur - *start_s).max(0.1)).clamp(0.0, 1.0);
                let u = if *cubic { ease_cubic_in_out(raw) } else { ease_smooth(raw) };
                let eye = eye0.lerp(*eye1, u);
                let target = target0.lerp(*target1, u);
                Camera::look_at(eye.to_array(), target.to_array(), *fov)
            }
            CamMotion::TreeCutZoom {
                start_eye,
                start_target,
                zoom_eye,
                zoom_target,
                end_eye,
                end_target,
                fov,
            } => {
                let (eye, target) = if t_clip < 1.55 {
                    let u = ease_cubic_in_out((t_clip - 0.15).max(0.0) / 1.40);
                    (start_eye.lerp(*zoom_eye, u), start_target.lerp(*zoom_target, u))
                } else {
                    let u = ease_smooth((t_clip - 1.55) / (dur - 1.55).max(0.1));
                    (zoom_eye.lerp(*end_eye, u), zoom_target.lerp(*end_target, u))
                };
                Camera::look_at(eye.to_array(), target.to_array(), *fov)
            }
            CamMotion::PyramidZoomDigOrbit {
                far_eye,
                far_target,
                dig_eye,
                dig_target,
                orbit_center,
                pyr_out,
                pyr_right,
                fov,
            } => {
                // Phase 1 (0.00–1.55 s): Monumental Great Pyramid from afar -> rapid cubic swoop onto stepped limestone blocks!
                // Phase 2 (1.55–2.55 s): Crisp close hold as 3 deep limestone bites are excavated with flying rock ejecta!
                // Phase 3 (2.55–4.80 s): Tight macro zoom (`1.55 m -> 1.28 m`) + sweeping 64° orbital parallax inspecting 1 cm voxels!
                let (eye, target) = if t_clip < 1.55 {
                    let u = ease_cubic_in_out((t_clip / 1.55).clamp(0.0, 1.0));
                    (far_eye.lerp(*dig_eye, u), far_target.lerp(*dig_target, u))
                } else if t_clip < 2.55 {
                    let u = ease_smooth(((t_clip - 1.55) / 1.00).clamp(0.0, 1.0));
                    let start_orbit_dir = (*pyr_out * 0.96 + *pyr_right * 0.28).normalize();
                    let mid_eye = *orbit_center + start_orbit_dir * 4.4 + DVec3::Y * 1.65;
                    (dig_eye.lerp(mid_eye, u), dig_target.lerp(*orbit_center + DVec3::Y * 0.12, u))
                } else {
                    let u = ease_cubic_in_out(((t_clip - 2.55) / (dur - 2.55).max(0.1)).clamp(0.0, 1.0));
                    let zoom_u = ease_cubic_in_out(((t_clip - 2.55) / 1.15).clamp(0.0, 1.0));
                    let angle = 0.28 + (-0.95) * u; // sweeps smoothly across the carved 1 cm limestone cavity
                    let radius = 4.4 * (1.0 - zoom_u) + (1.92 - 0.30 * u) * zoom_u;
                    let height = 1.65 * (1.0 - zoom_u) + (0.82 - 0.16 * u) * zoom_u;
                    let dir = (*pyr_out * angle.cos() + *pyr_right * angle.sin()).normalize();
                    (*orbit_center + dir * radius + DVec3::Y * height, *orbit_center + DVec3::Y * 0.08)
                };
                Camera::look_at(eye.to_array(), target.to_array(), *fov)
            }
            CamMotion::BeachBlastThenZoom {
                center,
                radius0,
                radius1,
                angle0,
                angle1,
                height0,
                height1,
                zoom_start_s,
                zoom_eye,
                zoom_target,
                fov,
            } => {
                let orbit_u = ease_smooth((t_clip / (*zoom_start_s).max(0.1)).clamp(0.0, 1.0));
                let a = angle0 + (angle1 - angle0) * orbit_u;
                let r = radius0 + (radius1 - radius0) * orbit_u;
                let h = height0 + (height1 - height0) * orbit_u;
                let orbit_eye = *center + DVec3::new(a.cos() * r, h - center.y, a.sin() * r);
                if t_clip < *zoom_start_s {
                    Camera::look_at(orbit_eye.to_array(), center.to_array(), *fov)
                } else {
                    let zu = ease_cubic_in_out(((t_clip - *zoom_start_s) / (dur - *zoom_start_s).max(0.1)).clamp(0.0, 1.0));
                    let eye = orbit_eye.lerp(*zoom_eye, zu);
                    let target = center.lerp(*zoom_target, zu);
                    Camera::look_at(eye.to_array(), target.to_array(), *fov)
                }
            }
            CamMotion::CaveEntranceGlide {
                out_eye,
                out_target,
                portal_eye,
                portal_target,
                in_eye,
                in_target,
                fov,
            } => {
                let mid_s = dur * 0.42;
                let (eye, target) = if t_clip < mid_s {
                    let u = ease_smooth(t_clip / mid_s);
                    (out_eye.lerp(*portal_eye, u), out_target.lerp(*portal_target, u))
                } else {
                    let u = ease_smooth((t_clip - mid_s) / (dur - mid_s).max(0.1));
                    (portal_eye.lerp(*in_eye, u), portal_target.lerp(*in_target, u))
                };
                Camera::look_at(eye.to_array(), target.to_array(), *fov)
            }
            CamMotion::BrickPaintBreach {
                close_eye,
                close_target,
                paint_eye,
                paint_target,
                post_eye,
                post_target,
                fov,
            } => {
                // Phase 1 (0.00–1.25 s): Macro close-up laying 2x3 hollow alveolar terracotta bricks
                // Phase 2 (1.25–2.80 s): Pullback + live white stucco painting sweeping across facade
                // Phase 3 (2.80–3.95 s): Wall breach explosion & flying realistic hollow-brick rubble
                // Phase 4 (3.95–6.20 s): Ultra-close macro zoom peering straight into a broken hollow brick still seated in the wall!
                let (eye, target) = if t_clip < 1.25 {
                    let u = ease_smooth(t_clip / 1.25);
                    let e = close_eye.lerp(*close_eye + DVec3::new(-0.30, 0.08, -0.20), u);
                    let t = close_target.lerp(*close_target + DVec3::new(-0.16, 0.04, 0.0), u);
                    (e, t)
                } else if t_clip < 1.90 {
                    let u = ease_cubic_in_out((t_clip - 1.25) / 0.65);
                    let e0 = *close_eye + DVec3::new(-0.30, 0.08, -0.20);
                    let t0 = *close_target + DVec3::new(-0.16, 0.04, 0.0);
                    (e0.lerp(*paint_eye, u), t0.lerp(*paint_target, u))
                } else if t_clip < 2.95 {
                    let u = ease_smooth((t_clip - 1.90) / 1.05);
                    (
                        paint_eye.lerp(*paint_eye + DVec3::new(0.45, -0.05, -0.35), u),
                        paint_target.lerp(*paint_target + DVec3::new(0.25, -0.08, 0.0), u),
                    )
                } else if t_clip < 3.95 {
                    let u = ease_smooth((t_clip - 2.95) / 1.00);
                    let e0 = *paint_eye + DVec3::new(0.45, -0.05, -0.35);
                    let t0 = *paint_target + DVec3::new(0.25, -0.08, 0.0);
                    (e0.lerp(*post_eye, u), t0.lerp(*post_target, u))
                } else {
                    let mt = self.macro_brick_target.unwrap_or(*post_target);
                    let sx = self.macro_brick_side_x;
                    // Peer obliquely from inside the blast opening straight down into the sheared-open 2x3 hollow chambers!
                    let macro_eye0 = mt + DVec3::new(sx * 0.56, 0.16, -0.58);
                    let macro_eye1 = mt + DVec3::new(sx * 0.36, 0.05, -0.40);
                    let u_in = ease_cubic_in_out(((t_clip - 3.95) / 1.15).clamp(0.0, 1.0));
                    let u_orb = ease_smooth(((t_clip - 5.10) / (dur - 5.10).max(0.1)).clamp(0.0, 1.0));
                    let e = post_eye.lerp(macro_eye0, u_in).lerp(macro_eye1, u_orb);
                    let t = post_target.lerp(mt, u_in);
                    (e, t)
                };
                Camera::look_at(eye.to_array(), target.to_array(), *fov)
            }
            CamMotion::BeachDriveThenPrints { vehicle_oid, zoom_start_s, fov } => {
                if let Some(pv) = pilot_view(world, *vehicle_oid) {
                    let obj = &world.objects[*vehicle_oid];
                    let fwd = (obj.rotation * DVec3::Z).normalize_or_zero();
                    let flat_fwd = DVec3::new(fwd.x, 0.0, fwd.z).normalize_or_zero();
                    let chase_eye = pv.target - flat_fwd * 4.8 + DVec3::new(-3.2, 1.55, 0.0);
                    let chase_target = pv.target + flat_fwd * 0.9 + DVec3::new(0.4, -0.15, 0.0);
                    if t_clip < *zoom_start_s {
                        Camera::look_at(chase_eye.to_array(), chase_target.to_array(), *fov)
                    } else {
                        let (anchor_pos, anchor_fwd) = *self.prints_anchor.get_or_insert_with(|| {
                            (pv.target - flat_fwd * 4.6, flat_fwd)
                        });
                        let gy = surface_y(world, anchor_pos.x, anchor_pos.z);
                        let print_eye = DVec3::new(anchor_pos.x, gy + 0.78, anchor_pos.z) - anchor_fwd * 1.4;
                        let print_target = DVec3::new(anchor_pos.x, gy + 0.05, anchor_pos.z) + anchor_fwd * 3.8;
                        let u = ease_cubic_in_out((t_clip - *zoom_start_s) / 1.05);
                        let drift = ((t_clip - *zoom_start_s - 1.05) / 1.4).clamp(0.0, 1.0);
                        let final_eye = print_eye + anchor_fwd * (drift * 1.10) + DVec3::Y * (-drift * 0.12);
                        let final_target = print_target + anchor_fwd * (drift * 1.35);
                        let eye = chase_eye.lerp(final_eye, u);
                        let target = chase_target.lerp(final_target, u);
                        Camera::look_at(eye.to_array(), target.to_array(), *fov)
                    }
                } else {
                    self.last_cam.unwrap_or_default()
                }
            }
            CamMotion::ErikaSnowTrack { actor_id, run_dir, fov } => {
                if let Some(cs) = character_state(world, actor_id) {
                    let fwd = run_dir.normalize_or_zero();
                    let right = DVec3::new(-fwd.z, 0.0, fwd.x);
                    let u = ease_smooth(t_clip / dur);
                    let uphill_shift = 2.20 - 0.35 * u;
                    let mut eye = cs.feet + fwd * 2.90 - right * uphill_shift + DVec3::Y * 1.65;
                    let eye_gy = surface_y(world, eye.x, eye.z);
                    eye.y = eye.y.max(eye_gy + 1.25);
                    let target = cs.feet - fwd * 0.30 + right * 0.85 + DVec3::Y * 0.92;
                    Camera::look_at(eye.to_array(), target.to_array(), *fov)
                } else {
                    self.last_cam.unwrap_or_default()
                }
            }
            CamMotion::AirplaneFlyby { vehicle_oid, fov } => {
                if let Some(pv) = pilot_view(world, *vehicle_oid) {
                    let obj = &world.objects[*vehicle_oid];
                    let fwd = (obj.rotation * DVec3::Z).normalize_or_zero();
                    let flat_fwd = DVec3::new(fwd.x, 0.0, fwd.z).try_normalize().unwrap_or(DVec3::X);
                    let right = DVec3::new(-flat_fwd.z, 0.0, flat_fwd.x);
                    let u = ease_smooth((t_clip / dur).clamp(0.0, 1.0));
                    // Sleek wingman-chase sweep from rear-port quarter alongside the banking wing over demo's bay & mountains!
                    let back = 13.5 - 7.5 * u;
                    let side = -5.5 - 5.2 * u;
                    let up = 3.8 - 1.8 * u;
                    let eye = pv.target - flat_fwd * back + right * side + DVec3::Y * up;
                    let target = pv.target + flat_fwd * (2.5 + 3.0 * u) - DVec3::Y * 0.4;
                    Camera::look_at(eye.to_array(), target.to_array(), *fov)
                } else {
                    self.last_cam.unwrap_or_default()
                }
            }
            CamMotion::LandscapeToCamp {
                pan_eye0,
                pan_eye1,
                pan_target0,
                pan_target1,
                camp_eye,
                camp_target,
                fov,
            } => {
                let (eye, target) = if t_clip < 1.30 {
                    let u = ease_smooth(t_clip / 1.30);
                    (pan_eye0.lerp(*pan_eye1, u), pan_target0.lerp(*pan_target1, u))
                } else if t_clip < 3.65 {
                    let raw = (t_clip - 1.30) / 2.35;
                    let u = ease_cubic_in_out(raw);
                    let ut = ease_smooth((raw * 1.18).clamp(0.0, 1.0));
                    (pan_eye1.lerp(*camp_eye, u), pan_target1.lerp(*camp_target, ut))
                } else {
                    // Hold 1.55 s tightly on Erika mining the rocky cliff face with glowing sparks & rock ejecta!
                    let u = ease_smooth((t_clip - 3.65) / (dur - 3.65).max(0.1));
                    (
                        camp_eye.lerp(*camp_eye + DVec3::new(-0.30, -0.06, 0.25), u),
                        *camp_target,
                    )
                };
                Camera::look_at(eye.to_array(), target.to_array(), *fov)
            }
            CamMotion::SailboatFastOverhead { vehicle_oid, fov } => {
                if let Some(pv) = pilot_view(world, *vehicle_oid) {
                    let obj = &world.objects[*vehicle_oid];
                    let fwd = (obj.rotation * DVec3::Z).normalize_or_zero();
                    let flat_fwd = DVec3::new(fwd.x, 0.0, fwd.z).try_normalize().unwrap_or(DVec3::Z);
                    let right = DVec3::new(-flat_fwd.z, 0.0, flat_fwd.x);
                    // Exhilarating fast traveling camera racing straight over the sailboat's white sail & masthead over sunlit sea!
                    let u = (t_clip / dur).clamp(0.0, 1.0);
                    let s = ease_smooth(u);
                    // Rapid sweep from 19 m astern -> right over the masthead (u=0.48) -> 22 m ahead of the bow!
                    let along = -19.0 + 41.0 * s;
                    // Smooth lateral swoop from port side, passing cleanly over the sail, out to starboard bow
                    let lat = -7.5 + 14.5 * s;
                    // Keep altitude safely above the 7.2 m masthead at crest (~11.4 m) and swoop lower (6.2 m) ahead of bow
                    let crest = (std::f64::consts::PI * s).sin();
                    let y = 9.8 * (1.0 - s) + 6.4 * s + 3.2 * crest;
                    let boat_deck = DVec3::new(pv.target.x, 2.2, pv.target.z);
                    let eye = DVec3::new(pv.target.x, 0.0, pv.target.z) + flat_fwd * along + right * lat + DVec3::Y * y;
                    let target = boat_deck + flat_fwd * (1.5 - 2.0 * s);
                    Camera::look_at(eye.to_array(), target.to_array(), *fov)
                } else {
                    self.last_cam.unwrap_or_default()
                }
            }
        };
        self.last_cam = Some(cam);
        cam
    }

    pub fn apply_shake(&self, cam: &Camera, t_clip: f64) -> Camera {
        if self.shakes.is_empty() {
            return *cam;
        }
        let mut c = *cam;
        let mut out = [0.0f64; 5];
        for (k, &(t0, amp)) in self.shakes.iter().enumerate() {
            let s = t_clip - t0;
            if !(0.0..0.45).contains(&s) {
                continue;
            }
            let a = amp * (1.0 - s / 0.45).powi(2);
            let phase = k as f64 * 997.0;
            out[0] += a * (s * 61.0 + phase).sin();
            out[1] += a * (s * 47.0 + phase * 1.3).sin();
            out[2] += a * (s * 53.0 + phase * 0.7).sin();
            out[3] += a * 0.35 * (s * 43.0 + phase * 0.4).sin();
            out[4] += a * 0.35 * (s * 57.0 + phase * 0.9).sin();
        }
        c.eye = [c.eye[0] + out[0], c.eye[1] + out[1], c.eye[2] + out[2]];
        c.yaw += out[3];
        c.pitch += out[4];
        c
    }

    pub fn before_step(
        &mut self,
        f: u32,
        t_clip: f64,
        world: &mut VoxelWorld,
        renderer: &mut VoxelRenderer,
        sync: &mut WorldSync,
        _cam: &Camera,
    ) {
        // Dynamic time-of-day sweep (Shot 13 day -> sunset -> night timelapse).
        if let Some((h0, h1)) = self.sun_hour_sweep {
            let u = (t_clip / self.duration_s.max(0.1)).clamp(0.0, 1.0) as f32;
            renderer.options.time_of_day = Some(h0 + (h1 - h0) * u);
        }

        // Clean horizontal tree slice with rooted stump lock & natural felling hinge push (Shot 1).
        if let Some(ref sl) = self.slice_event {
            if f == sl.trigger_f {
                let existing: Vec<ObjectId> = world.objects.keys().collect();
                let res = world.apply_command(Command::Slice {
                    object: sl.oid,
                    point: sl.point,
                    normal: sl.normal,
                    apart_mps: sl.apart,
                });
                println!("  [f={f:03} t={t_clip:.2}s] Slice -> {res:?}");
                if sl.lock_lower_stump {
                    let mut halves: Vec<(ObjectId, f64)> = world
                        .objects
                        .iter()
                        .filter(|(id, _)| *id == sl.oid || !existing.contains(id))
                        .map(|(id, o)| {
                            let (lo, hi) = o.world_aabb();
                            (id, (lo.y + hi.y) * 0.5)
                        })
                        .collect();
                    halves.sort_by(|a, b| a.1.total_cmp(&b.1));
                    if halves.len() >= 2 {
                        let stump_id = halves[0].0;
                        let upper_id = halves[halves.len() - 1].0;
                        if let Some(body) = world.objects.get(stump_id).and_then(|o| o.body) {
                            if let Some(rb) = world.physics.bodies.get_mut(body) {
                                rb.set_body_type(RigidBodyType::Fixed, true);
                                rb.set_linvel(Vector::new(0.0, 0.0, 0.0), true);
                                rb.set_angvel(Vector::new(0.0, 0.0, 0.0), true);
                            }
                        }
                        let fall = sl.fall_dir.normalize_or_zero();
                        let hinge_axis = DVec3::Y.cross(fall).normalize_or_zero();
                        if let Some(body) = world.objects.get(upper_id).and_then(|o| o.body) {
                            if let Some(rb) = world.physics.bodies.get_mut(body) {
                                let w = hinge_axis * sl.tip_angvel;
                                let v = fall * 0.50 + DVec3::Y * 0.06;
                                rb.set_linvel(Vector::new(v.x as f32, v.y as f32, v.z as f32), true);
                                rb.set_angvel(Vector::new(w.x as f32, w.y as f32, w.z as f32), true);
                            }
                        }
                    }
                }
            }
        }

        for &(trigger_f, center, radius_m) in &self.dig_events {
            if f == trigger_f {
                let res = world.apply_command(Command::Dig { center, radius_m, material: None });
                println!("  [f={f:03} t={t_clip:.2}s] Dig r={radius_m:.2} -> {res:?}");
            }
        }

        for &(trigger_f, center, radius_m, force, ignite, seed) in &self.blast_events {
            if f == trigger_f {
                let res = world.apply_command(Command::Explode {
                    center,
                    radius_m,
                    force,
                    ignite,
                    seed,
                });
                renderer.shockwave(center.to_array(), 3.0 + radius_m * 4.5, 0.055, world.time_s);
                self.shakes.push((t_clip, 0.065));
                println!("  [f={f:03} t={t_clip:.2}s] Explode r={radius_m:.2} -> {res:?}");
            }
        }

        for &(trigger_f, eye, dir, rate) in &self.spring_events {
            if f == trigger_f {
                let res = world.spring_tool(eye, dir, rate);
                println!("  [f={f:03} t={t_clip:.2}s] Spring {rate:.0} L/s -> {res:?}");
            }
        }

        for &(trigger_f, center, radius_m) in &self.ignite_events {
            if f == trigger_f {
                let res = world.apply_command(Command::Ignite { center, radius_m });
                println!("  [f={f:03} t={t_clip:.2}s] Ignite -> {res:?}");
            }
        }

        // Shot 5: Continuous poured water spray + shallow water pour + fire extinguishing with vapor!
        for d in &self.douse_events {
            if f == d.frame {
                let _ = world.apply_command(Command::Douse { center: d.center, radius_m: d.radius_m });
                if d.pour_m3 > 0.0 {
                    let _ = world.apply_command(Command::WaterPour {
                        wx: d.center.x,
                        wz: d.center.z,
                        volume_m3: d.pour_m3,
                    });
                }
                // Visible glistening water splash & cascade hitting the burning oak and grass!
                let floor = surface_y(world, d.center.x, d.center.z);
                let ticks = world.tick as f64;
                sync.splashes.splash([d.spray_from.x, d.spray_from.y, d.spray_from.z], floor, 64, 0.5, 2.2, ticks, 2.2);
                sync.splashes.splash([d.center.x, d.center.y, d.center.z], floor, 96, 1.8, 2.6, ticks, 2.4);
                println!("  [f={f:03} t={t_clip:.2}s] Water douse r={:.2}m pour={:.3}m3", d.radius_m, d.pour_m3);
            }
        }

        for &(trigger_f, from, dir, look) in &self.torch_events {
            if f == trigger_f {
                let mut placed = false;
                for dy in [0.0, -0.15, -0.30, 0.12] {
                    let try_dir = (dir + DVec3::Y * dy).normalize_or_zero();
                    if let Some(hit) = world.raycast(from, try_dir, 18.0) {
                        match place_torch(world, &hit, &look) {
                            Ok(id) => {
                                println!("  [f={f:03} t={t_clip:.2}s] Torch placed {id:?} at {:.2?}", hit.point);
                                placed = true;
                                break;
                            }
                            Err(why) => {
                                println!("  [f={f:03} t={t_clip:.2}s] Torch retry (dy={dy:+.2}): {why}");
                            }
                        }
                    }
                }
                if !placed {
                    println!("  [f={f:03} t={t_clip:.2}s] Torch failed on all aim retries!");
                }
            }
        }

        // Shot 8: Lay 2x3 hollow alveolar terracotta bricks + live white stucco painting!
        if let Some(oid) = self.brick_house_oid {
            let origin = self.brick_house_origin;
            let pt = |x: i32, y: i32, z: i32| {
                [origin.x + x as f64 * 0.01, origin.y + y as f64 * 0.01, origin.z + z as f64 * 0.01]
            };
            for b in &self.hollow_bricks {
                if b.frame == f {
                    let [x0, y0, z0] = b.origin_cm;
                    let _ = world.apply_command(Command::ModifyVolume {
                        shape: ModifyShape::Box { min: pt(x0, y0, z0), max: pt(x0 + 44, y0 + 1, z0 + 22) },
                        op: ModifyOp::Add,
                        material: self.mortar_mat,
                        only_materials: None,
                        undo: UndoMode::None,
                        targets: Some(vec![oid]),
                    });
                    let _ = world.apply_command(Command::ModifyVolume {
                        shape: ModifyShape::Box { min: pt(x0 + 43, y0, z0), max: pt(x0 + 44, y0 + 20, z0 + 22) },
                        op: ModifyOp::Add,
                        material: self.mortar_mat,
                        only_materials: None,
                        undo: UndoMode::None,
                        targets: Some(vec![oid]),
                    });
                    let _ = world.apply_command(Command::ModifyVolume {
                        shape: ModifyShape::Box { min: pt(x0, y0 + 1, z0), max: pt(x0 + 43, y0 + 20, z0 + 22) },
                        op: ModifyOp::Add,
                        material: self.brick_mat,
                        only_materials: None,
                        undo: UndoMode::None,
                        targets: Some(vec![oid]),
                    });
                    for (za, zb) in [(2, 10), (12, 20)] {
                        for (ya, yb) in [(3, 7), (9, 13), (15, 19)] {
                            let _ = world.apply_command(Command::ModifyVolume {
                                shape: ModifyShape::Box {
                                    min: pt(x0, y0 + ya, z0 + za),
                                    max: pt(x0 + 43, y0 + yb, z0 + zb),
                                },
                                op: ModifyOp::Remove,
                                material: 0,
                                only_materials: None,
                                undo: UndoMode::None,
                                targets: Some(vec![oid]),
                            });
                        }
                    }
                    println!("  [f={f:03} t={t_clip:.2}s] Laid hollow alveolar brick at cm={:?}", b.origin_cm);
                }
            }
            for ps in &self.paint_strips {
                if ps.frame == f {
                    let _ = world.apply_command(Command::ModifyVolume {
                        shape: ModifyShape::Box {
                            min: pt(ps.min_cm[0], ps.min_cm[1], ps.min_cm[2]),
                            max: pt(ps.max_cm[0], ps.max_cm[1], ps.max_cm[2]),
                        },
                        op: ModifyOp::Replace,
                        material: self.white_paint_mat,
                        only_materials: Some(vec![self.brick_mat]),
                        undo: UndoMode::None,
                        targets: Some(vec![oid]),
                    });
                }
            }
            // Post-blast macro brick target probe: locate an actual shattered white-painted hollow alveolar brick
            // STILL SEATED IN THE STANDING WALL on the jagged `+X` blast rim (`x = 465..620`, safely clear of the
            // wooden doorway on the `-X` side!) so Phase 4 zooms ultra-close straight into its broken 2x3 chambers!
            if self.macro_brick_probe_f == Some(f) {
                if let Some(house) = world.objects.get(oid) {
                    let vol = &house.volume;
                    let is_masonry = |m: u8| m == self.brick_mat || m == self.white_paint_mat;
                    let mut found: Option<(i32, i32, f64)> = None;
                    // Scan the white-painted front wall breach edge (`x = 465 -> 615`, left side of blast hole on screen).
                    'search: for &y_mid in &[158i32, 138, 178, 118, 198, 98] {
                        for x in 470..=615 {
                            let air_open = vol.get(x - 4, y_mid, 25) == 0 && vol.get(x - 7, y_mid, 30) == 0;
                            let rim_brick = (20..=25).any(|z| is_masonry(vol.get(x, y_mid, z)))
                                || (20..=25).any(|z| is_masonry(vol.get(x, y_mid + 4, z)));
                            if air_open && rim_brick {
                                // Confirm exposed 2x3 hollow alveolar internal chambers right behind the jagged rim!
                                let mut inner_air = 0u32;
                                let mut inner_brick = 0u32;
                                for dx in 0..=16 {
                                    let xx = x + dx;
                                    for dy in -8..=8 {
                                        for z in 23..=39 {
                                            let m = vol.get(xx, y_mid + dy, z);
                                            if m == 0 {
                                                inner_air += 1;
                                            } else if is_masonry(m) {
                                                inner_brick += 1;
                                            }
                                        }
                                    }
                                }
                                if inner_air > 80 && inner_brick > 80 {
                                    found = Some((x, y_mid, -1.0));
                                    break 'search;
                                }
                            }
                        }
                    }
                    if let Some((ex, ey, sx)) = found {
                        let target = DVec3::new(
                            origin.x + (ex as f64 + 6.0) * 0.01,
                            origin.y + ey as f64 * 0.01,
                            origin.z + 0.30,
                        );
                        self.macro_brick_target = Some(target);
                        self.macro_brick_side_x = sx;
                        println!(
                            "  [f={f:03} t={t_clip:.2}s] Locked macro zoom onto shattered in-place hollow brick at cm=({ex},{ey},30) side_x={sx:+.0}"
                        );
                    }
                }
            }
        }

        // Shots 13 & 14: Real Mixamo "attack" downward pickaxe strikes synchronized with targeted cliff digs,
        // rock/copper ejecta, AND bright HDR incandescent steel-on-granite pickaxe sparks!
        if let Some(held) = self.held_tool.as_mut() {
            held.tick_gesture(FIXED_DT);
            if self.pickaxe_period_frames > 0 {
                let phase = f % self.pickaxe_period_frames;
                let impact_delta = (phase + self.pickaxe_period_frames - self.pickaxe_strike_phase) % self.pickaxe_period_frames;
                if impact_delta == 0 {
                    held.trigger_swing();
                    if let Some(base) = self.pickaxe_dig_center {
                        let s = self.pickaxe_dig_step as f64;
                        let ang = s * 1.15;
                        let dig_pt = base + DVec3::new(ang.cos() * 0.14, (s * 0.9).sin() * 0.14, ang.sin() * 0.14);
                        if let Some(target_oid) = self.pickaxe_target_oid {
                            // Target strictly the granite ridge object so digging NEVER clips Erika's arms or pickaxe!
                            let _ = world.apply_command(Command::ModifyVolume {
                                shape: ModifyShape::Sphere {
                                    center: dig_pt.to_array(),
                                    radius_m: 0.36,
                                },
                                op: ModifyOp::Remove,
                                material: 0,
                                only_materials: None,
                                undo: UndoMode::None,
                                targets: Some(vec![target_oid]),
                            });
                            // Spray 24 dramatic 3D granite & glittering copper voxel chips outward off the carved cliff face!
                            let out = self.pickaxe_ejecta_dir.normalize_or_zero();
                            let side = DVec3::new(-out.z, 0.0, out.x);
                            let mut rng = tp_math::Mulberry32::from_u32(
                                (world.tick as u32).wrapping_mul(1664525).wrapping_add(self.pickaxe_dig_step * 9973 + 71),
                            );
                            for k in 0..24u32 {
                                let m = if k % 4 == 0 {
                                    self.pickaxe_ejecta_mats[1]
                                } else {
                                    self.pickaxe_ejecta_mats[0]
                                };
                                let pt = dig_pt
                                    + out * (0.08 + rng.next_f64() * 0.20)
                                    + side * ((rng.next_f64() - 0.5) * 0.38)
                                    + DVec3::Y * ((rng.next_f64() - 0.45) * 0.36);
                                let spray = out * (0.85 + rng.next_f64() * 0.75)
                                    + side * ((rng.next_f64() - 0.5) * 1.15)
                                    + DVec3::Y * (0.55 + rng.next_f64() * 0.95);
                                let sz = 2.0 + rng.next_f64() as f32 * 2.6;
                                world.debris.spawn(
                                    &[(pt, m)],
                                    Some(dig_pt - out * 0.25),
                                    28.0 + rng.next_f64() * 24.0,
                                    spray,
                                    Some(out + DVec3::Y * 0.6),
                                    sz,
                                    1.5,
                                    world.tick as u32,
                                    DVec3::ZERO,
                                    false,
                                );
                            }
                        } else {
                            let _ = world.apply_command(Command::Dig {
                                center: dig_pt,
                                radius_m: 0.32,
                                material: None,
                            });
                        }
                        self.pickaxe_dig_step += 1;
                    }
                }
                // Burst bright HDR incandescent pickaxe sparks across the 3 impact frames (steel striking granite!)
                if impact_delta <= 2 {
                    if let Some(base) = self.pickaxe_dig_center {
                        let s = self.pickaxe_dig_step.saturating_sub(1) as f64;
                        let ang = s * 1.15;
                        let out = self.pickaxe_ejecta_dir.normalize_or_zero();
                        let side = DVec3::new(-out.z, 0.0, out.x);
                        let spark_pt = base
                            + DVec3::new(ang.cos() * 0.12, (s * 0.9).sin() * 0.12, ang.sin() * 0.12)
                            + out * 0.20;
                        let mut rng = tp_math::Mulberry32::from_u32(
                            (world.tick as u32).wrapping_mul(2654435761).wrapping_add(impact_delta * 4099 + 13),
                        );
                        for k in 0..18u32 {
                            let sm = if k % 3 == 0 {
                                self.pickaxe_spark_mats[0]
                            } else {
                                self.pickaxe_spark_mats[1]
                            };
                            let pt = spark_pt
                                + out * (rng.next_f64() * 0.08)
                                + side * ((rng.next_f64() - 0.5) * 0.14)
                                + DVec3::Y * ((rng.next_f64() - 0.4) * 0.14);
                            let burst = out * (1.2 + rng.next_f64() * 1.8)
                                + side * ((rng.next_f64() - 0.5) * 2.8)
                                + DVec3::Y * (0.45 + rng.next_f64() * 1.9);
                            let sz = 1.25 + rng.next_f64() as f32 * 0.95;
                            let life = 0.36 + rng.next_f64() * 0.36;
                            world.debris.spawn(
                                &[(pt, sm)],
                                Some(spark_pt - out * 0.18),
                                72.0 + rng.next_f64() * 68.0,
                                burst,
                                Some(out + DVec3::Y * 0.5),
                                sz,
                                life,
                                world.tick as u32,
                                DVec3::ZERO,
                                false,
                            );
                        }
                    }
                }
            }
        }

        // Only drive locomotion via CharacterController when NOT locked in Mixamo "attack" clip!
        if self.erika_attack_actor.is_none() {
            if let Some(ch) = self.character.as_mut() {
                let dir = self.erika_run_dir;
                let ctrl = if self.erika_stationary {
                    Controls {
                        forward: 0.0,
                        right: 0.0,
                        sprint: false,
                        yaw: dir[0].atan2(-dir[1]),
                        ..Default::default()
                    }
                } else {
                    Controls {
                        forward: 1.0,
                        right: 0.0,
                        sprint: true,
                        yaw: dir[0].atan2(-dir[1]),
                        ..Default::default()
                    }
                };
                let _ = ch.before_step(world, &ctrl);
            }
        }

        if let Some(pilot) = self.pilot.as_mut() {
            let ctrl = if self.airplane_autopilot {
                // Closed-loop pitch/bank autopilot holding a smooth, cinematic 10° banking cruise over demo's bay!
                if let Some(obj) = world.objects.get(pilot.vehicle.object) {
                    let fwd = (obj.rotation * DVec3::Z).normalize_or_zero();
                    let right = (obj.rotation * DVec3::X).normalize_or_zero();
                    let pitch_cmd = ((fwd.y - 0.03) * 3.2).clamp(-0.65, 0.65);
                    let bank_cmd = ((-0.16 - right.y) * 2.4).clamp(-0.65, 0.65);
                    Controls {
                        forward: pitch_cmd,
                        right: bank_cmd,
                        sprint: false,
                        ..Default::default()
                    }
                } else {
                    Controls::default()
                }
            } else if self.sailboat_cruise {
                Controls {
                    forward: 1.0,
                    right: 0.04,
                    ..Default::default()
                }
            } else {
                let steer = if self.shot_id == 9 {
                    if let CamMotion::BeachDriveThenPrints { vehicle_oid, .. } = self.cam {
                        if let Some(obj) = world.objects.get(vehicle_oid) {
                            let fwd = (obj.rotation * DVec3::Z).normalize_or_zero();
                            let flat_fwd = DVec3::new(fwd.x, 0.0, fwd.z).normalize_or_zero();
                            let left = DVec3::new(flat_fwd.z, 0.0, -flat_fwd.x);
                            let ahead = obj.position + flat_fwd * 4.2;
                            let target_y = 0.42;
                            let y_c = surface_y(world, ahead.x, ahead.z);
                            let y_l = surface_y(world, ahead.x + left.x * 1.6, ahead.z + left.z * 1.6);
                            let y_r = surface_y(world, ahead.x - left.x * 1.6, ahead.z - left.z * 1.6);
                            let grad = y_r - y_l;
                            let err = target_y - y_c;
                            let raw = if grad.abs() > 0.02 { (err / grad) * 0.45 } else { self.drive_steer };
                            raw.clamp(-0.35, 0.35)
                        } else {
                            self.drive_steer
                        }
                    } else {
                        self.drive_steer
                    }
                } else {
                    self.drive_steer
                };
                Controls {
                    forward: 1.0,
                    right: steer,
                    ..Default::default()
                }
            };
            let _ = pilot.before_step(world, &ctrl, FIXED_DT);
        }
    }

    pub fn after_step(
        &mut self,
        f: u32,
        _t_clip: f64,
        world: &mut VoxelWorld,
        _renderer: &mut VoxelRenderer,
    ) {
        if f > 0 {
            for _ in 0..self.extra_granular_steps {
                world.step_granular(true);
            }
        }
        if let Some(ch) = self.character.as_mut() {
            ch.after_step(world);
        }
        if let Some(held) = self.held_tool.as_ref() {
            let _ = held.after_step(world);
        }
        if let Some(pilot) = self.pilot.as_mut() {
            pilot.after_step(world);
        }
    }
}

pub fn setup_shot(
    shot_id: u32,
    ctx: &GpuContext,
    source: &dyn AssetSource,
    loaded: &LoadedScene,
    renderer: &mut VoxelRenderer,
    world: &mut VoxelWorld,
    default_cam: Camera,
) -> Result<ShotRuntime, String> {
    let dur = shot_spec(shot_id).map_or(3.0, |s| s.duration_s);
    match shot_id {
        1 => setup_shot_01_beach_blast(dur, loaded, world),
        2 => setup_shot_02_forest_slice(dur, world),
        3 => setup_shot_03_pyramid_zoom_dig_orbit(dur, world),
        4 => setup_shot_04_river_branch(dur, loaded, world),
        5 => setup_shot_05_forest_fire_douse(dur, loaded, world),
        6 => setup_shot_06_surface_to_ore_cave(dur, world),
        7 => setup_shot_07_alpine_boulder(dur, world),
        8 => setup_shot_08_brick_house_paint_breach(dur, world),
        9 => setup_shot_09_beach_driving(dur, ctx, source, loaded, renderer, world),
        10 => setup_shot_10_erika_snow_mountains(dur, ctx, source, renderer, world),
        11 => setup_shot_11_fortress_breach(dur, world),
        12 => setup_shot_12_demo_airplane_flight(dur, loaded, world),
        13 => setup_shot_13_landscape_to_camp(dur, ctx, source, renderer, world),
        14 => setup_shot_14_camp_day_to_night(dur, ctx, source, renderer, world),
        15 => setup_shot_15_demo_sailboat_pass(dur, loaded, world, default_cam),
        16 => setup_shot_16_storm_lightning(dur, loaded, world),
        _ => Err(format!("unknown shot {shot_id}")),
    }
}

/// Shot 2: `forest-slice` — Horizontal Tree Cut Zoom Showing 1 cm Bark, Sapwood & Inner Growth Rings (`3.6 s`).
fn setup_shot_02_forest_slice(dur: f64, world: &mut VoxelWorld) -> Result<ShotRuntime, String> {
    let clearing_pt = DVec3::new(137.96, 31.61, 162.45);
    world.focus = clearing_pt;
    for _ in 0..10 {
        world.step(FIXED_DT);
    }

    let Some((oid, tree)) = world.objects.iter().find(|(_, o)| o.name == "hero-tree") else {
        return Err("Shot 2: hero-tree not found in forest-slice scene".into());
    };
    let (lo, hi) = tree.world_aabb();
    let base = DVec3::new((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5);
    let cut_pt = base + DVec3::Y * 1.04;

    // Frame straight onto the thick oak trunk (`2.6 m`), slice horizontally at 0.25 s, then ZOOM TIGHT
    // (`1.22 m` oblique from above the cut!) right onto the freshly exposed 1 cm bark, pale sapwood,
    // concentric annual growth rings & heartwood pith as the heavy upper trunk pivots gracefully away!
    let to_clearing = DVec3::new(0.92, 0.0, -0.38).normalize();
    let right = DVec3::Y.cross(to_clearing).normalize_or_zero();
    let start_eye = cut_pt + to_clearing * 2.55 + right * 0.35 + DVec3::Y * 0.35;
    let start_target = cut_pt + DVec3::Y * 0.10;
    let zoom_eye = cut_pt + to_clearing * 1.18 + right * 0.24 + DVec3::Y * 0.78;
    let zoom_target = cut_pt - DVec3::Y * 0.03;
    let end_eye = cut_pt + to_clearing * 1.05 + right * 0.10 + DVec3::Y * 0.88;
    let end_target = cut_pt - DVec3::Y * 0.04;

    let fall_dir = (-to_clearing * 0.65 - right * 0.76).normalize();
    println!(
        "  Shot 2 macro tree cut + inner wood rings on hero-tree cut=({:.2},{:.2},{:.2})",
        cut_pt.x, cut_pt.y, cut_pt.z
    );

    let mut rt = ShotRuntime::base(
        2,
        dur,
        CamMotion::TreeCutZoom {
            start_eye,
            start_target,
            zoom_eye,
            zoom_target,
            end_eye,
            end_target,
            fov: 44.0,
        },
    );
    rt.slice_event = Some(SliceEvent {
        oid,
        point: cut_pt,
        normal: DVec3::Y,
        apart: 0.05,
        trigger_f: 14,
        lock_lower_stump: true,
        fall_dir,
        tip_angvel: 0.58,
    });
    Ok(rt)
}

/// Shot 3: `dunes` — Great Pyramid ONLY: Distance View -> Fast Swoop Zoom -> Limestone Excavation -> Macro Voxel Orbit (`4.8 s`).
fn setup_shot_03_pyramid_zoom_dig_orbit(dur: f64, world: &mut VoxelWorld) -> Result<ShotRuntime, String> {
    world.granular_flow = false;

    // Probe the sunlit south face of the Great Pyramid from well outside its base (`z = 95, y = 34`)
    // so raycast cleanly strikes its stepped limestone blocks!
    let mut pyr_hit = DVec3::new(-28.4, 24.0, 180.0);
    let mut pyr_normal = DVec3::new(0.0, 0.5, -0.866).normalize();
    let pyr_probe_eye = DVec3::new(-28.4, 34.0, 95.0);
    world.focus = DVec3::new(-28.4, 20.0, 185.0);
    for _ in 0..10 {
        world.step(FIXED_DT);
    }
    let pyr_ray_dir = (DVec3::new(-28.4, 18.0, 261.6) - pyr_probe_eye).normalize();
    if let Some(hit) = world.raycast(pyr_probe_eye, pyr_ray_dir, 220.0) {
        if hit.distance_m > 5.0 {
            pyr_hit = hit.point;
            if hit.normal.length() > 0.5 {
                pyr_normal = hit.normal.normalize();
            }
        }
    } else {
        for zi in (120..255).step_by(2) {
            let z = zi as f64;
            let y = surface_y(world, -28.4, z);
            if y > 14.0 {
                pyr_hit = DVec3::new(-28.4, y, z);
                break;
            }
        }
    }
    let pyr_out = DVec3::new(pyr_normal.x, 0.0, pyr_normal.z).try_normalize().unwrap_or(DVec3::NEG_Z);
    let pyr_right = DVec3::Y.cross(pyr_out).normalize_or_zero();

    // Phase 1: Full monumental distance establishing shot of the Great Pyramid from golden dunes to sky-touching apex!
    let far_eye = pyr_hit + pyr_out * 165.0 + pyr_right * 32.0 + DVec3::Y * 18.0;
    let far_target = pyr_hit + DVec3::Y * 26.0;
    // Phase 2: Close excavation framing on the stepped limestone masonry blocks
    let dig_eye = pyr_hit + pyr_out * 5.2 + pyr_right * 1.45 + DVec3::Y * 2.10;
    let dig_target = pyr_hit + DVec3::Y * 0.25;
    let orbit_center = pyr_hit + DVec3::Y * 0.05;
    let macro_warm_eye = orbit_center + (pyr_out * 0.85 - pyr_right * 0.52).normalize() * 1.45 + DVec3::Y * 0.58;

    println!(
        "  Shot 3 Great Pyramid distance -> swoop zoom -> limestone dig & macro orbit at ({:.1},{:.1},{:.1})",
        pyr_hit.x, pyr_hit.y, pyr_hit.z
    );

    let mut rt = ShotRuntime::base(
        3,
        dur,
        CamMotion::PyramidZoomDigOrbit {
            far_eye,
            far_target,
            dig_eye,
            dig_target,
            orbit_center,
            pyr_out,
            pyr_right,
            fov: 46.0,
        },
    );
    // Pre-warm BOTH close excavation & macro orbit views so zooming 110 m -> 1.3 m stays 100% razor-sharp!
    rt.extra_warms.push(Camera::look_at(dig_eye.to_array(), dig_target.to_array(), 46.0));
    rt.extra_warms.push(Camera::look_at(macro_warm_eye.to_array(), orbit_center.to_array(), 46.0));

    // Carve 3 overlapping deep bites right into the Great Pyramid's stepped limestone blocks (t = 1.55..2.22 s)!
    rt.dig_events.push((93, pyr_hit + DVec3::Y * 0.12, 0.72));
    rt.dig_events.push((113, pyr_hit + pyr_right * 0.36 - DVec3::Y * 0.10, 0.68));
    rt.dig_events.push((133, pyr_hit - pyr_right * 0.28 + DVec3::Y * 0.28, 0.65));
    Ok(rt)
}

/// Shot 1: `showcase-coast` — Opening Hook: 5 Beach Waterline Explosions Orbit -> Tight Crater Voxel Close-Up (`4.8 s`).
fn setup_shot_01_beach_blast(dur: f64, loaded: &LoadedScene, world: &mut VoxelWorld) -> Result<ShotRuntime, String> {
    world.granular_flow = true;
    world.blast_loose = 0.14;
    world.play_water(loaded, 2);

    let mut shore_x = -2.0;
    for xi in -24..=20 {
        let x = xi as f64 * 0.5;
        if surface_y(world, x, 0.0) >= 0.06 {
            shore_x = x;
            break;
        }
    }

    world.focus = DVec3::new(shore_x, 1.5, 0.0);
    for _ in 0..60 {
        world.step(FIXED_DT);
        world.settle_water_thread();
    }

    let center = DVec3::new(shore_x + 0.15, 0.30, -0.1);
    let main_crater = DVec3::new(shore_x + 0.35, 0.05, 0.15);
    let zoom_eye = main_crater + DVec3::new(-2.15, 1.42, 1.85);
    let zoom_target = main_crater + DVec3::new(0.25, -0.25, -0.10);

    let mut rt = ShotRuntime::base(
        1,
        dur,
        CamMotion::BeachBlastThenZoom {
            center,
            radius0: 8.6,
            radius1: 7.4,
            angle0: 0.76,
            angle1: 1.55,
            height0: 4.35,
            height1: 3.65,
            zoom_start_s: 2.85,
            zoom_eye,
            zoom_target,
            fov: 48.0,
        },
    );

    // 5 dramatic staggered explosions carving deep overlapping 1 cm beach craters flooded by surf!
    let blasts = [
        (10, DVec3::new(shore_x + 0.65, 0.24, -2.5), 1.28, 2200.0, false, 11),
        (36, DVec3::new(shore_x + 0.15, 0.20, -1.0), 1.32, 2300.0, false, 23),
        (64, DVec3::new(shore_x + 0.45, 0.22, 0.35), 1.38, 2400.0, false, 37),
        (92, DVec3::new(shore_x + 0.10, 0.20, 1.75), 1.32, 2250.0, false, 53),
        (120, DVec3::new(shore_x + 0.95, 0.28, 0.65), 1.25, 2200.0, false, 71),
    ];
    for b in blasts {
        rt.blast_events.push(b);
    }
    println!("  Shot 1 opening hook: 5-blast beach orbit -> tight crater voxel zoom at shore_x={shore_x:.2}");
    Ok(rt)
}

/// Shot 4: `test-river` — Real-Time Carved New River Branch Splitting Directly Off the Flowing River (`4.6 s`).
fn setup_shot_04_river_branch(dur: f64, loaded: &LoadedScene, world: &mut VoxelWorld) -> Result<ShotRuntime, String> {
    world.play_water(loaded, 2);
    world.focus = DVec3::new(0.0, 8.5, 0.0);
    for _ in 0..380 {
        world.step(FIXED_DT);
        world.settle_water_thread();
    }

    // Dynamically probe where the flowing upper river sits along z = -4.2 so our carved branch starts
    // directly inside the live river bank and diverts real river water across the terrace in real time!
    let mut river_x = 0.0f64;
    let mut river_lvl = surface_y(world, 0.0, -4.2) + 0.25;
    for xi in -20..=20 {
        let x = xi as f64 * 0.4;
        if let Some(lvl) = world.water_level_at(x, -4.2, None) {
            if lvl > surface_y(world, x, -4.2) + 0.05 {
                river_x = x;
                river_lvl = lvl;
            }
        }
    }

    // Elevated 3/4 view framing BOTH the flowing main river on the left AND the grassy right bank
    // where a brand-new curving river branch is carved live from the waterline straight to the cliff lip!
    let eye0 = DVec3::new(river_x + 6.4, river_lvl + 5.0, 5.0);
    let eye1 = DVec3::new(river_x + 4.8, river_lvl + 3.6, 5.6);
    let target0 = DVec3::new(river_x + 1.1, river_lvl - 0.5, -1.8);
    let target1 = DVec3::new(river_x + 1.5, river_lvl - 1.3, -0.4);

    let mut rt = ShotRuntime::base(
        4,
        dur,
        CamMotion::Rail {
            eye0,
            eye1,
            target0,
            target1,
            fov: 48.0,
            start_s: 0.0,
            cubic: false,
        },
    );

    // Carve an OPEN-TOP curved river branch in real time starting right inside the flowing main river bank!
    // Each station digs BOTH the upper grass/soil bank AND the submerged river bed so zero tunnel roof remains
    // and bright blue river water visibly splits out of the main channel and pours down the carved trench!
    let branch_pts: [(u32, f64, f64, f64, f64); 10] = [
        (6, river_x + 0.10, -4.1, -0.58, 0.92),
        (16, river_x + 0.72, -3.7, -0.62, 0.90),
        (26, river_x + 1.35, -3.2, -0.65, 0.88),
        (36, river_x + 1.92, -2.5, -0.68, 0.88),
        (46, river_x + 2.28, -1.7, -0.72, 0.88),
        (56, river_x + 2.42, -0.9, -0.76, 0.88),
        (66, river_x + 2.38, -0.15, -0.82, 0.90),
        (76, river_x + 2.24, 0.48, -0.95, 0.92),
        (86, river_x + 2.12, 0.95, -1.35, 0.95),
        (96, river_x + 2.06, 1.30, -1.85, 0.95),
    ];
    for (f, x, z, dy, r) in branch_pts {
        let top_y = surface_y(world, x, z);
        let bed_y = river_lvl.min(top_y) + dy;
        // Open the grass & soil bank cleanly from the top down, plus carve the deep wet channel floor!
        if top_y > bed_y + 0.45 {
            rt.dig_events.push((f, DVec3::new(x, top_y - 0.15, z), r + 0.12));
        }
        rt.dig_events.push((f + 1, DVec3::new(x, bed_y, z), r));
    }

    // Gentle upstream flow boost right inside the MAIN river (upstream of the split) so the river surges strongly
    // into our newly dug branch without putting an artificial spring inside the dry bank itself!
    let from = DVec3::new(river_x + 2.0, river_lvl + 5.0, -7.0);
    let upstream_river = DVec3::new(river_x - 0.3, river_lvl, -5.2);
    rt.spring_events.push((10, from, (upstream_river - from).normalize(), 650.0));

    println!("  Shot 4 live river branch off main river bank x={river_x:.2} lvl={river_lvl:.2}");
    Ok(rt)
}

/// Shot 5: `forest-fire` — Burning Forest Oak, Brush & Grass -> Water Pour Extinguishing Flames Into Vapor (`4.6 s`).
fn setup_shot_05_forest_fire_douse(dur: f64, loaded: &LoadedScene, world: &mut VoxelWorld) -> Result<ShotRuntime, String> {
    world.play_water(loaded, 2);
    let clearing_pt = DVec3::new(134.8, 31.6, 164.0);
    world.focus = clearing_pt;
    for _ in 0..10 {
        world.step(FIXED_DT);
        world.settle_water_thread();
    }

    let Some((_, tree)) = world.objects.iter().find(|(_, o)| o.name == "burn-tree") else {
        return Err("Shot 5: burn-tree not found in forest-fire scene".into());
    };
    let (lo, hi) = tree.world_aabb();
    let tree_base = DVec3::new((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5);

    // Pre-ignite the lower trunk, fallen logs, bushes & surrounding meadow grass so Frame 0 opens on
    // fast, vivid, roaring flames and rich dark rising smoke!
    let fire_pts = [
        tree_base + DVec3::new(0.0, 0.45, 0.0),
        tree_base + DVec3::new(0.0, 1.25, 0.0),
        tree_base + DVec3::new(-0.7, 0.25, -1.1),
        tree_base + DVec3::new(-1.5, 0.35, -0.6),
        tree_base + DVec3::new(1.2, 0.35, -0.8),
        tree_base + DVec3::new(0.4, 0.15, -1.6),
    ];
    for &p in &fire_pts {
        let _ = world.apply_command(Command::Ignite { center: p, radius_m: 1.5 });
    }
    for _ in 0..55 {
        world.step(FIXED_DT);
        world.settle_water_thread();
    }

    let to_cam = DVec3::new(0.28, 0.0, -0.96).normalize();
    let right = DVec3::Y.cross(to_cam).normalize();
    let eye0_xz = tree_base + to_cam * 5.8 + right * 0.65;
    let eye1_xz = tree_base + to_cam * 5.0 - right * 0.55;
    let gy0 = surface_y(world, eye0_xz.x, eye0_xz.z);
    let gy1 = surface_y(world, eye1_xz.x, eye1_xz.z);
    let eye0 = DVec3::new(eye0_xz.x, gy0 + 1.85, eye0_xz.z);
    let eye1 = DVec3::new(eye1_xz.x, gy1 + 1.70, eye1_xz.z);
    let target0 = tree_base + DVec3::Y * 1.45;
    let target1 = tree_base + DVec3::Y * 1.25;

    let mut rt = ShotRuntime::base(
        5,
        dur,
        CamMotion::Rail {
            eye0,
            eye1,
            target0,
            target1,
            fov: 48.0,
            start_s: 0.0,
            cubic: false,
        },
    );

    // Keep the blaze roaring fiercely up the trunk and grass through t = 2.1 s
    rt.ignite_events.push((18, tree_base + DVec3::new(0.0, 1.85, 0.0), 1.4));
    rt.ignite_events.push((55, tree_base + DVec3::new(-0.9, 0.40, -1.0), 1.5));

    // At t = 2.15 s (f = 130..215): Pour water directly onto the burning oak, logs & right thicket!
    // 5 well-spaced pours so crisp, translucent billowing white vapor rises clearly around the wet oak trunk & bush!
    let spray_src = tree_base + DVec3::new(0.9, 3.2, -1.2);
    let douse_steps: [(u32, DVec3, f64, f64); 5] = [
        (130, tree_base + DVec3::new(0.0, 1.65, 0.0), 1.45, 0.14),
        (146, tree_base + DVec3::new(0.0, 0.90, 0.0), 1.75, 0.18),
        (162, tree_base + DVec3::new(-0.8, 0.45, -0.8), 1.95, 0.18),
        (178, tree_base + DVec3::new(1.35, 0.55, -0.85), 2.35, 0.18),
        (198, tree_base + DVec3::new(0.35, 0.95, -0.45), 3.60, 0.16),
    ];
    for (frame, center, radius_m, pour_m3) in douse_steps {
        rt.douse_events.push(WaterDouseStep {
            frame,
            center,
            radius_m,
            pour_m3,
            spray_from: spray_src,
        });
    }

    println!(
        "  Shot 5 forest oak & grass fire -> water extinguish + vapor at ({:.1},{:.1},{:.1})",
        tree_base.x, tree_base.y, tree_base.z
    );
    Ok(rt)
}

/// Shot 6: `ore-cave` — Start on Sunlit Surface -> Glide Through Rock Portal Into Dark Ore Cave -> Torch + Dig (`4.8 s`).
fn setup_shot_06_surface_to_ore_cave(dur: f64, world: &mut VoxelWorld) -> Result<ShotRuntime, String> {
    world.focus = DVec3::new(0.0, 5.0, 0.0);
    for _ in 0..8 {
        world.step(FIXED_DT);
    }

    // Search strictly inside terrain bounds (`x, z in -21..+21` inside `[-40.96..+40.96]`) for a natural steep hillside
    // where terrain rises sharply in +in_dir (giving a solid 3.5+ m rock roof for a real dark underground cavern)
    // while opening cleanly onto sunlit grassy meadow!
    let mut best_score = f64::NEG_INFINITY;
    let mut portal = DVec3::new(0.0, surface_y(world, 0.0, 0.0), 0.0);
    let mut in_dir = DVec3::Z;
    let dirs = [
        DVec3::new(1.0, 0.0, 0.0),
        DVec3::new(-1.0, 0.0, 0.0),
        DVec3::new(0.0, 0.0, 1.0),
        DVec3::new(0.0, 0.0, -1.0),
        DVec3::new(0.707, 0.0, 0.707),
        DVec3::new(-0.707, 0.0, 0.707),
        DVec3::new(0.707, 0.0, -0.707),
        DVec3::new(-0.707, 0.0, -0.707),
    ];
    for gx in -7..=7 {
        for gz in -7..=7 {
            let x = gx as f64 * 3.0;
            let z = gz as f64 * 3.0;
            let y0 = surface_y(world, x, z);
            for &d in &dirs {
                let y_out = surface_y(world, x - d.x * 6.0, z - d.z * 6.0);
                let y_mid = surface_y(world, x + d.x * 5.0, z + d.z * 5.0);
                let y_deep = surface_y(world, x + d.x * 11.0, z + d.z * 11.0);
                let rise_in = y_deep - y0;
                let rise_mid = y_mid - y0;
                let flat_out = (y0 - y_out).abs();
                let score = rise_in.min(7.0) * 1.4 + rise_mid.min(4.5) * 1.2 - flat_out * 0.6;
                if rise_in > 3.2 && rise_mid > 1.8 && score > best_score {
                    best_score = score;
                    portal = DVec3::new(x, y0, z);
                    in_dir = d;
                }
            }
        }
    }
    let right = DVec3::new(-in_dir.z, 0.0, in_dir.x);
    world.focus = portal + in_dir * 4.0;
    for _ in 0..10 {
        world.step(FIXED_DT);
    }

    // Clear any stray tree right in front of the outdoor approach path.
    let clear_objs: Vec<ObjectId> = world
        .objects
        .iter()
        .filter(|(_, o)| {
            let (lo, hi) = o.world_aabb();
            let c = (lo + hi) * 0.5;
            c.distance(portal - in_dir * 3.5) < 4.5
        })
        .map(|(id, _)| id)
        .collect();
    for id in clear_objs {
        world.remove_object(id);
    }

    // Carve a sculpted natural arched cave entrance opening cleanly onto the sunlit hillside,
    // descending into deep dark ore-bearing basalt rock (`10 m` inside the hillside under a solid rock roof)!
    let floor_y = portal.y - 0.15;
    let slope_drop = 0.16;
    let tunnel_steps = [
        (0.4, 0.0, 1.35, 1.50),
        (1.6, -0.22, 1.32, 1.55),
        (2.8, 0.22, 1.28, 1.55),
        (4.1, -0.18, 1.30, 1.60),
        (5.4, 0.25, 1.25, 1.58),
        (6.7, -0.20, 1.30, 1.65),
        (8.0, 0.18, 1.25, 1.60),
        (9.2, -0.12, 1.28, 1.55),
    ];
    for (along, lat, dy, r) in tunnel_steps {
        let p = portal + in_dir * along + right * lat + DVec3::Y * (dy - along * slope_drop);
        let _ = world.apply_command(Command::Dig {
            center: p,
            radius_m: r,
            material: None,
        });
    }
    for _ in 0..8 {
        world.step(FIXED_DT);
    }

    // Place ONE subtle warm torch deep inside (`along = 7.4 m`) so from the sunlit surface you see a mysterious
    // dark rock entrance with a warm glow deep inside, then place a second torch right ahead after entering!
    let warm = TorchLook { radius_m: 6.8, warmth: 0.94 };
    let deep_from = portal + in_dir * 5.2 + DVec3::Y * (0.85 - 5.2 * slope_drop);
    let deep_aim = (portal + in_dir * 7.6 + right * 1.15 + DVec3::Y * (0.05 - 7.6 * slope_drop) - deep_from).normalize();
    if let Some(hit) = world.raycast(deep_from, deep_aim, 10.0) {
        let _ = place_torch(world, &hit, &warm);
    }
    for _ in 0..4 {
        world.step(FIXED_DT);
    }

    // Camera starts OUTSIDE in bright sunlight facing the hillside rock portal, glides smoothly deep inside!
    let out_eye_xz = portal - in_dir * 5.8 + right * 0.6;
    let out_gy = surface_y(world, out_eye_xz.x, out_eye_xz.z);
    let out_eye = DVec3::new(out_eye_xz.x, out_gy.max(floor_y) + 1.55, out_eye_xz.z);
    let out_target = portal + in_dir * 2.5 + DVec3::Y * 0.90;
    let portal_eye = portal + in_dir * 1.1 + DVec3::Y * (1.10 - 1.1 * slope_drop);
    let portal_target = portal + in_dir * 8.2 + DVec3::Y * (0.55 - 8.2 * slope_drop);
    let in_eye = portal + in_dir * 6.0 + DVec3::Y * (0.78 - 6.0 * slope_drop);
    let in_target = portal + in_dir * 11.4 + DVec3::Y * (0.35 - 11.4 * slope_drop);

    let mut rt = ShotRuntime::base(
        6,
        dur,
        CamMotion::CaveEntranceGlide {
            out_eye,
            out_target,
            portal_eye,
            portal_target,
            in_eye,
            in_target,
            fov: 52.0,
        },
    );
    rt.extra_warms.push(Camera::look_at(in_eye.to_array(), in_target.to_array(), 52.0));

    // Place a fresh glowing torch once inside (`t = 2.3 s`) and excavate deeper into the basalt ore wall!
    let torch_from = portal + in_dir * 4.8 + DVec3::Y * (0.90 - 4.8 * slope_drop);
    let torch_dir = (portal + in_dir * 8.4 - right * 1.15 + DVec3::Y * (0.05 - 8.4 * slope_drop) - torch_from).normalize();
    rt.torch_events.push((138, torch_from, torch_dir, warm));

    let cave_digs = [
        (166, 9.6, -0.32, 0.35, 0.95),
        (192, 10.3, 0.34, 0.25, 0.95),
        (218, 11.0, -0.18, 0.30, 0.95),
        (244, 11.7, 0.22, 0.22, 0.95),
    ];
    for (f, along, lat, dy, r) in cave_digs {
        let p = portal + in_dir * along + right * lat + DVec3::Y * (dy + 0.78 - along * slope_drop);
        rt.dig_events.push((f, p, r));
    }

    println!(
        "  Shot 6 surface-to-cave portal ({:.1},{:.1},{:.1}) dir=({:.2},{:.2}) score={best_score:.1}",
        portal.x, portal.y, portal.z, in_dir.x, in_dir.z
    );
    Ok(rt)
}

/// Shot 7: `alpine-boulder` — Realistic Rigid-Body Granite Crag Voronoi Shatter (`3.4 s`).
fn setup_shot_07_alpine_boulder(dur: f64, world: &mut VoxelWorld) -> Result<ShotRuntime, String> {
    world.blast_loose = 0.14;
    // Give ALL large Voronoi granite shards real Rapier rigid bodies (mass-scaled velocity/spin + 24-box fit)
    // so every single big rock chunk tumbles, bounces, and rests naturally on the alpine slope!
    world.fractures.settings.blast_bodies = 14;
    world.fractures.settings.budget = 24;

    world.focus = DVec3::new(-2.2, 2.0, 3.8);
    for _ in 0..8 {
        world.step(FIXED_DT);
    }

    let Some((_, boulder)) = world.objects.iter().find(|(_, o)| o.name == "hero-boulder") else {
        return Err("Shot 7: hero-boulder object not found in alpine-boulder scene".into());
    };
    let (lo, hi) = boulder.world_aabb();
    let center = (lo + hi) * 0.5;

    let to_peak = DVec3::new(-270.0 - center.x, 0.0, 1114.0 - center.z).normalize();
    let right = DVec3::new(-to_peak.z, 0.0, to_peak.x);
    let eye0_xz = center - to_peak * 6.8 + right * 1.15;
    let eye1_xz = center - to_peak * 7.6 + right * 1.55;
    let gy0 = surface_y(world, eye0_xz.x, eye0_xz.z);
    let gy1 = surface_y(world, eye1_xz.x, eye1_xz.z);
    let eye0 = DVec3::new(eye0_xz.x, (gy0 + 1.65).max(center.y + 0.35), eye0_xz.z);
    let eye1 = DVec3::new(eye1_xz.x, (gy1 + 2.00).max(center.y + 0.65), eye1_xz.z);
    let target0 = center + to_peak * 1.8 + DVec3::Y * 0.40;
    let target1 = center + to_peak * 2.2 + DVec3::Y * 0.30;

    println!("  Shot 7 realistic rigid-body granite shatter center=({:.2},{:.2},{:.2})", center.x, center.y, center.z);

    let mut rt = ShotRuntime::base(
        7,
        dur,
        CamMotion::Rail {
            eye0,
            eye1,
            target0,
            target1,
            fov: 46.0,
            start_s: 0.0,
            cubic: false,
        },
    );
    // Clean centered fracture blast (`force = 1950` with mass-scaled velocity/spin -> heavy believable rock shatter!)
    rt.blast_events.push((14, center - DVec3::Y * 0.12, 1.42, 1950.0, false, 73));
    Ok(rt)
}

/// Shot 8: `brick-house` — Hollow Alveolar Bricks -> Live White Painting -> Realistic Wall Breach (`5.5 s`).
fn setup_shot_08_brick_house_paint_breach(dur: f64, world: &mut VoxelWorld) -> Result<ShotRuntime, String> {
    world.blast_loose = 0.12;
    // True Rapier rigid bodies + 24-box tight colliders + mass-scaled velocity so wall chunks tumble realistically!
    world.fractures.settings.blast_bodies = 14;
    world.fractures.settings.budget = 24;

    world.focus = DVec3::new(4.0, 2.0, -3.0);
    for _ in 0..8 {
        world.step(FIXED_DT);
    }

    let Some((oid, house)) = world.objects.iter().find(|(_, o)| o.name == "brick-house") else {
        return Err("Shot 8: brick-house object not found".into());
    };
    let origin = house.position;
    let brick_mat = world.palette.material_index("red-brick").map_err(|e| e.to_string())?;
    let mortar_mat = world.palette.material_index("mortar").map_err(|e| e.to_string())?;
    let white_paint_mat = world.palette.material_index("white-paint").map_err(|e| e.to_string())?;

    let courtyard = origin + DVec3::new(3.5, 0.0, -4.0);
    let obstructing: Vec<ObjectId> = world
        .objects
        .iter()
        .filter(|(_, o)| o.scatter.is_some() && o.volume.dims.y > 200)
        .filter(|(_, o)| {
            let (lo, hi) = o.world_aabb();
            let c = DVec3::new((lo.x + hi.x) * 0.5, origin.y, (lo.z + hi.z) * 0.5);
            (c - courtyard).length() < 9.5
        })
        .map(|(id, _)| id)
        .collect();
    for tid in obstructing {
        world.remove_object(tid);
    }

    // Macro close-up peering straight into the 2x3 hollow terracotta alveoli!
    let close_target = origin + DVec3::new(4.42, 2.38, 0.31);
    let close_eye = origin + DVec3::new(3.15, 2.58, -1.05);
    // Mid-close view framing the front facade while crisp white stucco paint sweeps smoothly across the red bricks!
    let paint_eye = origin + DVec3::new(2.35, 2.25, -4.45);
    let paint_target = origin + DVec3::new(4.40, 1.62, 0.30);
    // Post-breach drift inspecting white exterior stucco + red terracotta inner hollow chambers!
    let post_eye = origin + DVec3::new(3.25, 1.98, -2.65);
    let post_target = origin + DVec3::new(4.55, 1.50, 0.35);

    let mut rt = ShotRuntime::base(
        8,
        dur,
        CamMotion::BrickPaintBreach {
            close_eye,
            close_target,
            paint_eye,
            paint_target,
            post_eye,
            post_target,
            fov: 46.0,
        },
    );
    rt.brick_house_oid = Some(oid);
    rt.brick_house_origin = origin;
    rt.brick_mat = brick_mat;
    rt.mortar_mat = mortar_mat;
    rt.white_paint_mat = white_paint_mat;

    // Phase 1 (0.0–1.25 s): Lay 3 crisp 2x3 hollow alveolar terracotta bricks with open left alveoli!
    rt.hollow_bricks = vec![
        HollowBrickStep { frame: 12, origin_cm: [422, 228, 20] },
        HollowBrickStep { frame: 34, origin_cm: [378, 228, 20] },
        HollowBrickStep { frame: 56, origin_cm: [422, 248, 20] },
    ];

    // Phase 2 (1.40–2.65 s): Live whitewash voxel painting sweeping right-to-left across the front terracotta facade
    // (`z = 20..23 cm` exterior face only, leaving mortar lines & inner red terracotta hollow chambers intact!).
    for step in 0..16i32 {
        let frame = 84 + step as u32 * 5;
        let x_hi = 620 - step * 18;
        let x_lo = (x_hi - 20).max(320);
        rt.paint_strips.push(PaintStripStep {
            frame,
            min_cm: [x_lo, 28, 20],
            max_cm: [x_hi, 228, 23],
        });
    }

    // Phase 3 (2.95 s, f=177): Realistic breach explosion right through the newly white-painted hollow-brick wall!
    // Phase 4 (3.60 s, f=216 probe -> 3.95..6.20 s zoom): Ultra-close macro zoom peering straight into a shattered
    // hollow brick STILL SEATED IN PLACE on the jagged breach edge of the standing wall!
    let breach_pt = origin + DVec3::new(4.65, 1.48, 0.25);
    rt.blast_events.push((177, breach_pt, 0.96, 1550.0, false, 88));
    rt.macro_brick_probe_f = Some(216);
    rt.macro_brick_target = Some(origin + DVec3::new(5.62, 1.55, 0.30));
    rt.macro_brick_side_x = -1.0;
    println!("  Shot 8 hollow bricks -> live white stucco painting -> breach -> macro broken brick at ({:.2},{:.2},{:.2})", breach_pt.x, breach_pt.y, breach_pt.z);
    Ok(rt)
}

/// Ensure the Erika (or fallback) articulated character model is loaded into `world` & its palette uploaded.
fn ensure_erika_model(
    ctx: &GpuContext,
    source: &dyn AssetSource,
    renderer: &mut VoxelRenderer,
    world: &mut VoxelWorld,
) -> Result<(&'static str, &'static str), String> {
    for &(m, clip, scene) in ACTOR_TOOL_MODELS {
        if world.knows_model(m) {
            return Ok((m, clip));
        }
        if let Ok(Some(added)) = read_scene_model(scene, m, source) {
            if matches!(world.add_model(&added), Ok(true)) {
                renderer.extend_palette(ctx, &world.palette);
            }
            return Ok((m, clip));
        }
    }
    Err("no character model (erika) found in asset sources".into())
}

/// Shot 9: `showcase-coast` — Extended Beach Car Run -> Close-Up Zoom on 1 cm Tire Prints (Zero Beach Smoke!) (`4.5 s`).
fn setup_shot_09_beach_driving(
    dur: f64,
    ctx: &GpuContext,
    source: &dyn AssetSource,
    loaded: &LoadedScene,
    renderer: &mut VoxelRenderer,
    world: &mut VoxelWorld,
) -> Result<ShotRuntime, String> {
    world.play_water(loaded, 2);

    let sand_x_at = |w: &VoxelWorld, z: f64| -> f64 {
        for xi in -24..=32 {
            let x = xi as f64 * 0.5;
            if surface_y(w, x, z) >= 0.42 {
                return x;
            }
        }
        2.0
    };
    let z0 = -11.5;
    let x0 = sand_x_at(world, z0);
    let x1 = sand_x_at(world, z0 + 9.0);
    let yaw_deg = (x1 - x0).atan2(9.0).to_degrees();

    let car_x = x0;
    let car_z = z0;
    let car_y = surface_y(world, car_x, car_z) + 0.30;
    world.focus = DVec3::new(car_x, car_y, car_z);
    for _ in 0..10 {
        world.step(FIXED_DT);
        world.settle_water_thread();
    }

    let kit = read_scene_vehicle("test-vehicles", "car", source, (*world.palette).clone())
        .map_err(|e| format!("Shot 9 read car: {e}"))?
        .ok_or("Shot 9: car kit not found")?;
    let added = world
        .add_vehicle(&kit, "beach-car", DVec3::new(car_x, car_y, car_z), yaw_deg)
        .map_err(|e| format!("Shot 9 add_vehicle: {e}"))?;
    if added.palette_grew {
        renderer.extend_palette(ctx, &world.palette);
    }
    let car_oid = added.id;

    for _ in 0..45 {
        world.step(FIXED_DT);
        world.settle_water_thread();
    }

    let vinfo = vehicles(world)
        .into_iter()
        .find(|v| v.id == car_oid)
        .ok_or("Shot 9: beach-car not found in vehicles()")?;
    let car_obj = vinfo.object;
    let mut pilot = Pilot::enter(world, vinfo, None).map_err(|e| format!("Shot 9 Pilot::enter: {e}"))?;

    let gas = Controls { forward: 1.0, right: 0.0, ..Default::default() };
    for _ in 0..32 {
        let _ = pilot.before_step(world, &gas, FIXED_DT);
        world.step(FIXED_DT);
        world.settle_water_thread();
        pilot.after_step(world);
    }

    println!("  Shot 9 beach-car cruising dry golden sand ({car_x:.1},{car_y:.1},{car_z:.1}) yaw={yaw_deg:.1}° (zero smoke!)");
    let mut rt = ShotRuntime::base(
        9,
        dur,
        CamMotion::BeachDriveThenPrints {
            vehicle_oid: car_obj,
            zoom_start_s: 2.10,
            fov: 48.0,
        },
    );
    rt.pilot = Some(pilot);
    rt.drive_steer = 0.0;
    Ok(rt)
}

/// Shot 10: `snow-mountains` — Erika Sprinting Through Driving Alpine Blizzard & HD Fine-Crown Needle Conifers (`3.5 s`).
fn setup_shot_10_erika_snow_mountains(
    dur: f64,
    ctx: &GpuContext,
    source: &dyn AssetSource,
    renderer: &mut VoxelRenderer,
    world: &mut VoxelWorld,
) -> Result<ShotRuntime, String> {
    let run_dir = DVec3::new(-0.18, 0.0, 0.984).normalize();
    let (start_x, start_z) = (216.5, 15.5);

    // Pre-focus right on the running corridor BEFORE settling lying snow so every column along the
    // entire sprint corridor loads and matches `snow-mountains.json`'s baked-in 14 cm blizzard snow
    // (zero progressive snow_queue lag, zero raised square snow tiles!).
    world.focus = DVec3::new(start_x, 38.0, start_z + 10.0);
    for _ in 0..20 {
        world.step(FIXED_DT);
    }
    for _ in 0..1400 {
        if world.terrain.snow_depth() == 14
            && world.terrain.columns.values().all(|c| c.snow == Some(14))
        {
            break;
        }
        world.step_snow();
    }
    world.refresh_statics();

    // Clear only trees directly blocking Erika's narrow 3 m running lane while keeping lush HD needle
    // spruces & firs closely framing her path overlooking the turquoise mountain lake!
    let lane_blockers: Vec<ObjectId> = world
        .objects
        .iter()
        .filter(|(_, o)| o.scatter.is_some() && o.volume.dims.y > 160)
        .filter(|(_, o)| {
            let (lo, hi) = o.world_aabb();
            let c = DVec3::new((lo.x + hi.x) * 0.5, 0.0, (lo.z + hi.z) * 0.5);
            let s0 = DVec3::new(start_x, 0.0, start_z);
            let along = (c - s0).dot(run_dir);
            if !(-2.0..=24.0).contains(&along) {
                return false;
            }
            let perp = ((c - s0) - run_dir * along).length();
            perp < 2.6
        })
        .map(|(id, _)| id)
        .collect();
    for id in lane_blockers {
        world.remove_object(id);
    }

    let gy = surface_y(world, start_x, start_z);
    let (model, clip) = ensure_erika_model(ctx, source, renderer, world)?;
    let actor_id = "erika-snow".to_string();
    spawn_character(
        world,
        &actor_id,
        model,
        Some(clip),
        DVec3::new(start_x, gy + 0.05, start_z),
        run_dir.x.atan2(run_dir.z).to_degrees(),
    )
    .map_err(|e| format!("Shot 10 spawn erika: {e}"))?;
    let mut character = CharacterController::new(actor_id.clone());

    let run_ctrl = Controls {
        forward: 1.0,
        right: 0.0,
        sprint: true,
        yaw: run_dir.x.atan2(-run_dir.z),
        ..Default::default()
    };
    for _ in 0..18 {
        let _ = character.before_step(world, &run_ctrl);
        world.step(FIXED_DT);
        character.after_step(world);
    }

    // Pre-sync weather into renderer so `main.rs` drains the full progressive lying-snow tree queue before Frame 0!
    renderer.sync_weather(&world.scene_weather);

    println!(
        "  Shot 10 Erika sprinting through blizzard & HD conifers ({start_x:.1},{gy:.1},{start_z:.1}) snow={}cm",
        world.terrain.snow_depth()
    );
    let mut rt = ShotRuntime::base(
        10,
        dur,
        CamMotion::ErikaSnowTrack {
            actor_id,
            run_dir,
            fov: 48.0,
        },
    );
    rt.character = Some(character);
    rt.erika_run_dir = [run_dir.x, run_dir.z];
    Ok(rt)
}

/// Shot 11: `fortress` — Punchy 1.0 s Fortress Rampart Breach Cutting Right in the Middle of the Explosion!
fn setup_shot_11_fortress_breach(dur: f64, world: &mut VoxelWorld) -> Result<ShotRuntime, String> {
    world.blast_loose = 0.14;
    world.fractures.settings.blast_bodies = 12;
    world.fractures.settings.budget = 24;

    let eye = DVec3::new(29.5, 6.6, 52.8);
    let target = DVec3::new(20.5, 5.2, 40.5);
    world.focus = target;
    for _ in 0..10 {
        world.step(FIXED_DT);
    }

    let aim_pt = DVec3::new(23.8, 5.0, 40.5);
    let dir = (aim_pt - eye).normalize();
    let hit_pt = world.raycast(eye, dir, 40.0).map(|h| h.point).unwrap_or(aim_pt);

    println!("  Shot 11 fortress rampart breach (1.0s mid-explosion smash cut) hit=({:.2},{:.2},{:.2})", hit_pt.x, hit_pt.y, hit_pt.z);
    let mut rt = ShotRuntime::base(11, dur, CamMotion::Fixed { eye, target, fov: 48.0 });
    // Trigger immediately at f=6 (0.10 s) so the 1.0 s shot cuts hard right at peak flying-debris chaos!
    rt.blast_events.push((6, hit_pt, 1.95, 2200.0, true, 42));
    Ok(rt)
}

/// Shot 12: `demo` — Dynamic 2.0 s Aerial Flight of the Voxel Airplane Over Demo Bay, Lighthouse & Alpine Peaks!
fn setup_shot_12_demo_airplane_flight(
    dur: f64,
    loaded: &LoadedScene,
    world: &mut VoxelWorld,
) -> Result<ShotRuntime, String> {
    world.play_water(loaded, 2);

    let vinfo = vehicles(world)
        .into_iter()
        .find(|v| v.name == "airplane")
        .ok_or("Shot 12: airplane vehicle not found in demo scene")?;
    let plane_oid = vinfo.object;

    // Position the airplane already soaring cleanly at 40 m altitude over demo's sparkling turquoise bay & coastline,
    // banking gently east-northeast (`yaw = 64°`) straight toward the lighthouse, waterfalls & towering alpine mountains!
    let start_pos = DVec3::new(-48.0, 40.0, 54.0);
    let yaw_rad = 64.0_f64.to_radians();
    let q = DQuat::from_rotation_y(yaw_rad) * DQuat::from_rotation_z(-0.14) * DQuat::from_rotation_x(-0.03);
    let fwd = (q * DVec3::Z).normalize();
    let airspeed = 29.0;

    if let Some(obj) = world.objects.get_mut(plane_oid) {
        obj.position = start_pos;
        obj.rotation = q;
        obj.velocity = fwd * airspeed;
        if let Some(h) = obj.body {
            if let Some(rb) = world.physics.bodies.get_mut(h) {
                let rp = world.physics.origin.world_to_rapier(start_pos);
                let pose = Pose::from_parts(
                    rp,
                    Rotation::from_xyzw(q.x as f32, q.y as f32, q.z as f32, q.w as f32),
                );
                rb.set_position(pose, true);
                let v = fwd * airspeed;
                rb.set_linvel(Vector::new(v.x as f32, v.y as f32, v.z as f32), true);
                rb.set_angvel(Vector::new(0.0, 0.0, 0.0), true);
            }
        }
    }

    let mut pilot = Pilot::enter(world, vinfo, None).map_err(|e| format!("Shot 12 Pilot::enter: {e}"))?;
    pilot.throttle = 0.88;

    world.focus = start_pos;
    // Settle aerodynamic wing lift, spinning propeller & mounted kinematic parts for 24 ticks (0.4 s)
    for _ in 0..24 {
        let ctrl = if let Some(obj) = world.objects.get(plane_oid) {
            let f = (obj.rotation * DVec3::Z).normalize_or_zero();
            let r = (obj.rotation * DVec3::X).normalize_or_zero();
            Controls {
                forward: ((f.y - 0.03) * 3.2).clamp(-0.65, 0.65),
                right: ((-0.16 - r.y) * 2.4).clamp(-0.65, 0.65),
                ..Default::default()
            }
        } else {
            Controls::default()
        };
        let _ = pilot.before_step(world, &ctrl, FIXED_DT);
        world.step(FIXED_DT);
        world.settle_water_thread();
        pilot.after_step(world);
    }

    let pos_now = world.objects.get(plane_oid).map(|o| o.position).unwrap_or(start_pos);
    println!(
        "  Shot 12 demo airplane soaring at ({:.1},{:.1},{:.1}) over turquoise bay & alpine peaks",
        pos_now.x, pos_now.y, pos_now.z
    );

    let mut rt = ShotRuntime::base(12, dur, CamMotion::AirplaneFlyby { vehicle_oid: plane_oid, fov: 50.0 });
    rt.pilot = Some(pilot);
    rt.airplane_autopilot = true;
    Ok(rt)
}

/// Shared helper for Shots 13 & 14: populate Explorer's Ridge Camp Base with sculpted rocky cliff face,
/// glowing torches, bright HDR pickaxe sparks, and Erika actively performing her Mixamo "attack" pickaxe strike!
fn setup_ridge_camp_common(
    ctx: &GpuContext,
    source: &dyn AssetSource,
    renderer: &mut VoxelRenderer,
    world: &mut VoxelWorld,
) -> Result<(DVec3, CharacterController, HeldTool, DVec3, Option<ObjectId>, DVec3, [u8; 2], [u8; 2], u32, u32), String> {
    let camp_x = 2867.0;
    let camp_z = -2800.4;
    world.focus = DVec3::new(camp_x, 786.0, camp_z);
    for _ in 0..10 {
        world.step(FIXED_DT);
    }

    let cloudy_cmd: WeatherCommand = serde_json::from_value(json!({
        "clear": true,
        "event": {
            "at": 0.0,
            "fade": 0.0,
            "clouds": 0.56,
            "rain": 0.0,
            "snow": 0.0,
            "wind": 5.2,
            "gust": 0.25
        }
    }))
    .map_err(|e| format!("Camp weather cmd: {e}"))?;
    world.apply_command(Command::Weather(cloudy_cmd));
    for _ in 0..12 {
        world.step(FIXED_DT);
    }

    let camp_center = DVec3::new(camp_x + 1.2, surface_y(world, camp_x, camp_z), camp_z - 1.2);
    let clear_ids: Vec<ObjectId> = world
        .objects
        .iter()
        .filter(|(_, o)| o.scatter.is_some() && o.volume.dims.y > 160)
        .filter(|(_, o)| {
            let (lo, hi) = o.world_aabb();
            let c = DVec3::new((lo.x + hi.x) * 0.5, camp_center.y, (lo.z + hi.z) * 0.5);
            (c - camp_center).length() < 6.5
        })
        .map(|(id, _)| id)
        .collect();
    for id in clear_ids {
        world.remove_object(id);
    }

    // Locate the sculpted rocky granite cliff outcrop (`camp-ridge`) and position Erika cleanly in front
    // of its vertical granite/copper face (`0.98 m` stand distance so her full swinging arms & pickaxe never clip!).
    let stand_dir = DVec3::new(0.42, 0.0, 0.91).normalize();
    let (ridge_oid, ridge_center, dig_center, erika_pos) = if let Some((roid, ridge)) = world.objects.iter().find(|(_, o)| o.name == "camp-ridge") {
        let (lo, hi) = ridge.world_aabb();
        let rc = DVec3::new((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, (lo.z + hi.z) * 0.5);
        // Probe cleanly in open air (1.05 m above local slope ground!) straight into `camp-ridge`'s rock face!
        let probe_xz = DVec3::new(rc.x, 0.0, rc.z) + stand_dir * 3.6;
        let probe_gy = surface_y(world, probe_xz.x, probe_xz.z);
        let probe_y = (probe_gy + 1.05).clamp(lo.y + 0.65, hi.y - 0.55);
        let probe_from = DVec3::new(probe_xz.x, probe_y, probe_xz.z);
        let probe_to = DVec3::new(rc.x, probe_y, rc.z);
        let probe_dir = (probe_to - probe_from).normalize();
        let mut hit_pt = DVec3::new(rc.x, probe_y, rc.z) + stand_dir * 1.15;
        if let Some(hit) = world.raycast(probe_from, probe_dir, 6.0) {
            if hit.point.x >= lo.x - 0.15
                && hit.point.x <= hi.x + 0.15
                && hit.point.z >= lo.z - 0.15
                && hit.point.z <= hi.z + 0.15
            {
                hit_pt = hit.point;
            }
        }
        let stand_xz = DVec3::new(hit_pt.x, 0.0, hit_pt.z) + stand_dir * 0.98;
        let gy = surface_y(world, stand_xz.x, stand_xz.z);
        (
            Some(roid),
            rc,
            DVec3::new(hit_pt.x, (gy + 1.02).clamp(lo.y + 0.6, hi.y - 0.4), hit_pt.z) - stand_dir * 0.10,
            DVec3::new(stand_xz.x, gy, stand_xz.z),
        )
    } else {
        let dig = DVec3::new(2865.6, surface_y(world, 2865.6, -2799.8) + 0.9, -2799.8);
        let ep = DVec3::new(2866.5, surface_y(world, 2866.5, -2800.1), -2800.1);
        (None, dig, dig, ep)
    };
    let granite_mat = world.palette.material_index("ridge-granite").unwrap_or(1);
    let ore_mat = world.palette.material_index("ridge-ore").unwrap_or(granite_mat);
    let spark_hot_mat = world.palette.material_index("pickaxe-spark-hot").unwrap_or(ore_mat);
    let spark_amber_mat = world.palette.material_index("pickaxe-spark-amber").unwrap_or(spark_hot_mat);

    // Place 4 warm glowing camp torches illuminating the rocky ridge face, shelter, firepit & Erika!
    let camp_torch = TorchLook { radius_m: 11.5, warmth: 0.92 };
    let torch_xzs = [
        (2869.6, -2803.2),
        (2872.4, -2801.8),
        (erika_pos.x + 1.35, erika_pos.z - 1.35),
        (erika_pos.x + 1.10, erika_pos.z + 1.45),
    ];
    for (tx, tz) in torch_xzs {
        let ty = surface_y(world, tx, tz);
        let from = DVec3::new(tx, ty + 2.5, tz);
        if let Some(hit) = world.raycast(from, DVec3::NEG_Y, 6.0) {
            let _ = place_torch(world, &hit, &camp_torch);
        }
    }

    let to_ridge = DVec3::new(dig_center.x - erika_pos.x, 0.0, dig_center.z - erika_pos.z).normalize_or_zero();
    let erika_yaw_deg = to_ridge.x.atan2(to_ridge.z).to_degrees();

    let (model, _) = ensure_erika_model(ctx, source, renderer, world)?;
    let actor_id = "camp-erika";
    spawn_character(world, actor_id, model, Some("attack"), erika_pos + DVec3::Y * 0.05, erika_yaw_deg)
        .map_err(|e| format!("Camp spawn erika: {e}"))?;
    let mut character = CharacterController::new(actor_id);
    let held = hold_tool(world, actor_id, HeldKind::Pickaxe, None, &camp_torch)
        .map_err(|e| format!("Camp hold pickaxe: {e}"))?;

    // Explicitly lock Erika onto her real Mixamo downward strike ("attack") clip facing the rock face!
    // Speed 2.05x (~1.1 s/strike) lands crisp repeated pickaxe impacts + HDR sparks right inside the close-up!
    let attack_speed = 2.05f64;
    let _ = world.apply_command(Command::ModelActor(json!({
        "type": "actor/v1",
        "id": actor_id,
        "clip": "attack",
        "speed": attack_speed,
        "yaw": erika_yaw_deg
    })));

    // Query exact attack clip duration so every 1 cm rock dig & HDR spark shower aligns with her downward strike!
    let clip_dur_s = world
        .model_actors
        .list
        .iter()
        .find(|a| a.id == actor_id)
        .and_then(|a| a.skeleton.as_ref().and_then(|s| s.clips.get(a.clip)).map(|c| c.duration))
        .unwrap_or(1.1);
    let period_frames = ((clip_dur_s / attack_speed) * 60.0).round().clamp(24.0, 120.0) as u32;
    let strike_phase = ((period_frames as f64) * 0.44).round() as u32;

    for _ in 0..8 {
        world.step(FIXED_DT);
        character.after_step(world);
        let _ = held.after_step(world);
    }

    println!(
        "  Camp ridge=({:.1},{:.1},{:.1}) dig=({:.1},{:.1},{:.1}) erika=({:.1},{:.1},{:.1}) attack_period={period_frames}f",
        ridge_center.x, ridge_center.y, ridge_center.z, dig_center.x, dig_center.y, dig_center.z, erika_pos.x, erika_pos.y, erika_pos.z
    );
    Ok((
        erika_pos,
        character,
        held,
        dig_center,
        ridge_oid,
        stand_dir,
        [granite_mat, ore_mat],
        [spark_hot_mat, spark_amber_mat],
        period_frames,
        strike_phase,
    ))
}

/// Shot 13: `grand-landscape` — Cloudy 14 km HD Diverse Forest Panorama -> Smooth Dive to Erika Mining Cliff With Sparks (`5.2 s`).
fn setup_shot_13_landscape_to_camp(
    dur: f64,
    ctx: &GpuContext,
    source: &dyn AssetSource,
    renderer: &mut VoxelRenderer,
    world: &mut VoxelWorld,
) -> Result<ShotRuntime, String> {
    let (erika_pos, character, held, dig_center, ridge_oid, ejecta_dir, ejecta_mats, spark_mats, period_f, strike_phase) =
        setup_ridge_camp_common(ctx, source, renderer, world)?;

    let pan_eye0 = erika_pos + DVec3::new(105.0, 92.0, -58.0);
    let pan_eye1 = erika_pos + DVec3::new(80.0, 72.0, 14.0);
    let pan_target0 = erika_pos + DVec3::new(-1600.0, -240.0, -180.0);
    let pan_target1 = erika_pos + DVec3::new(-420.0, -68.0, -12.0);

    // Intimate hero 3/4 side-front close-up framing Erika's FULL body (head to boots), her swinging pickaxe,
    // the dark granite/copper cliff face, bright HDR pickaxe sparks, flying rock ejecta & camp torches!
    let to_ridge = DVec3::new(dig_center.x - erika_pos.x, 0.0, dig_center.z - erika_pos.z).normalize_or_zero();
    let side = DVec3::new(-to_ridge.z, 0.0, to_ridge.x);
    let camp_eye = erika_pos - to_ridge * 2.25 + side * 2.65 + DVec3::Y * 1.55;
    let camp_target = dig_center.lerp(erika_pos + DVec3::Y * 1.05, 0.48);

    let mut rt = ShotRuntime::base(
        13,
        dur,
        CamMotion::LandscapeToCamp {
            pan_eye0,
            pan_eye1,
            pan_target0,
            pan_target1,
            camp_eye,
            camp_target,
            fov: 48.0,
        },
    );
    rt.extra_warms.push(Camera::look_at(camp_eye.to_array(), camp_target.to_array(), 48.0));
    rt.extra_warms.push(Camera::look_at(pan_eye1.to_array(), pan_target1.to_array(), 48.0));

    rt.character = Some(character);
    rt.held_tool = Some(held);
    rt.erika_attack_actor = Some("camp-erika".into());
    rt.pickaxe_dig_center = Some(dig_center);
    rt.pickaxe_target_oid = ridge_oid;
    rt.pickaxe_ejecta_dir = ejecta_dir;
    rt.pickaxe_ejecta_mats = ejecta_mats;
    rt.pickaxe_spark_mats = spark_mats;
    rt.pickaxe_period_frames = period_f;
    rt.pickaxe_strike_phase = strike_phase;
    Ok(rt)
}

/// Shot 14: `grand-landscape` — Wide Camp + 14 km Afternoon -> Sunset -> Starry Night Timelapse With Glowing Sparks (`4.5 s`).
fn setup_shot_14_camp_day_to_night(
    dur: f64,
    ctx: &GpuContext,
    source: &dyn AssetSource,
    renderer: &mut VoxelRenderer,
    world: &mut VoxelWorld,
) -> Result<ShotRuntime, String> {
    let (erika_pos, character, held, dig_center, ridge_oid, ejecta_dir, ejecta_mats, spark_mats, period_f, strike_phase) =
        setup_ridge_camp_common(ctx, source, renderer, world)?;

    // Wide unobstructed ridge angle overlooking the torchlit camp, rocky outcrop, HD needle conifers,
    // glowing pickaxe sparks, and 14 km twilight-to-starry-night panorama (zero cloud lag / zero night sea ghosting!).
    let eye0 = erika_pos + DVec3::new(7.4, 2.75, 4.2);
    let eye1 = erika_pos + DVec3::new(6.8, 2.95, 5.4);
    let target0 = erika_pos + DVec3::new(-24.0, -0.5, -4.5);
    let target1 = erika_pos + DVec3::new(-24.0, -0.2, -5.2);

    let mut rt = ShotRuntime::base(
        14,
        dur,
        CamMotion::Rail {
            eye0,
            eye1,
            target0,
            target1,
            fov: 52.0,
            start_s: 0.0,
            cubic: false,
        },
    );
    rt.sun_hour_sweep = Some((15.6, 22.6));
    rt.character = Some(character);
    rt.held_tool = Some(held);
    rt.erika_attack_actor = Some("camp-erika".into());
    rt.pickaxe_dig_center = Some(dig_center);
    rt.pickaxe_target_oid = ridge_oid;
    rt.pickaxe_ejecta_dir = ejecta_dir;
    rt.pickaxe_ejecta_mats = ejecta_mats;
    rt.pickaxe_spark_mats = spark_mats;
    rt.pickaxe_period_frames = period_f;
    rt.pickaxe_strike_phase = strike_phase;
    Ok(rt)
}

/// Shot 15: `demo` — Sailboat Slicing Across Open Turquoise Sea with Fast Overhead Traveling Camera (`3.2 s`).
fn setup_shot_15_demo_sailboat_pass(
    dur: f64,
    loaded: &LoadedScene,
    world: &mut VoxelWorld,
    _default_cam: Camera,
) -> Result<ShotRuntime, String> {
    world.play_water(loaded, 2);

    // Breezy golden afternoon ocean weather so waves sparkle dynamically under the white mainsail!
    let breeze_event = WeatherEvent {
        at: Some(0.0),
        fade: Some(0.0),
        fields: WeatherFields {
            clouds: Some(0.36),
            storm: Some(0.0),
            rain: Some(0.0),
            snow: Some(0.0),
            wind: Some(8.5),
            gust: Some(0.35),
            sea: Some(1.35),
            ..Default::default()
        },
        ..Default::default()
    };
    world.apply_command(Command::Weather(WeatherCommand {
        event: Some(breeze_event),
        drop_fronts: false,
        clear: true,
    }));

    let vinfo = vehicles(world)
        .into_iter()
        .find(|v| v.name == "sailboat")
        .ok_or("Shot 15: sailboat vehicle not found in demo scene")?;
    let boat_oid = vinfo.object;

    // Position the sailboat well clear of the jetty in wide-open sparkling turquoise ocean water (`z = 112`),
    // sailing crisply diagonally across the open sea with the galleon, palm island & snowy peaks glowing behind!
    let boat_start = DVec3::new(-18.0, -1.35, 114.0);
    let boat_q = DQuat::from_rotation_y(20.0_f64.to_radians());
    let boat_fwd = (boat_q * DVec3::Z).normalize();
    if let Some(obj) = world.objects.get_mut(boat_oid) {
        obj.position = boat_start;
        obj.rotation = boat_q;
        obj.velocity = boat_fwd * 5.0;
        if let Some(h) = obj.body {
            if let Some(rb) = world.physics.bodies.get_mut(h) {
                let rp = world.physics.origin.world_to_rapier(boat_start);
                let pose = Pose::from_parts(
                    rp,
                    Rotation::from_xyzw(boat_q.x as f32, boat_q.y as f32, boat_q.z as f32, boat_q.w as f32),
                );
                rb.set_position(pose, true);
                let v = boat_fwd * 5.0;
                rb.set_linvel(Vector::new(v.x as f32, v.y as f32, v.z as f32), true);
                rb.set_angvel(Vector::new(0.0, 0.0, 0.0), true);
            }
        }
    }

    let mut pilot = Pilot::enter(world, vinfo, None).map_err(|e| format!("Shot 15 Pilot::enter: {e}"))?;

    // Settle buoyant hull & steady open-sea cruising speed (`120` ticks = `2.0 s`)!
    let cruise = Controls { forward: 1.0, right: 0.04, ..Default::default() };
    for _ in 0..120 {
        let _ = pilot.before_step(world, &cruise, FIXED_DT);
        world.step(FIXED_DT);
        world.settle_water_thread();
        pilot.after_step(world);
    }

    let pos_now = world.objects.get(boat_oid).map(|o| o.position).unwrap_or(DVec3::new(-45.7, 0.0, 95.0));
    world.focus = pos_now;
    println!(
        "  Shot 15 sailboat cruising open sea at ({:.1},{:.1},{:.1}) — fast overhead traveling pass",
        pos_now.x, pos_now.y, pos_now.z
    );

    let mut rt = ShotRuntime::base(15, dur, CamMotion::SailboatFastOverhead { vehicle_oid: boat_oid, fov: 54.0 });
    rt.pilot = Some(pilot);
    rt.sailboat_cruise = true;
    Ok(rt)
}

/// Shot 16: `showcase-coast` — Ocean Storm, Calm-Riding Waves & Twin Lightning -> Extended 2.15 s Title Card (`4.6 s`).
fn setup_shot_16_storm_lightning(
    dur: f64,
    loaded: &LoadedScene,
    world: &mut VoxelWorld,
) -> Result<ShotRuntime, String> {
    world.play_water(loaded, 2);

    let eye = DVec3::new(3.5, 2.5, 3.0);
    let target = DVec3::new(-600.0, 52.0, 0.0);
    let cam = Camera::look_at(eye.to_array(), target.to_array(), 52.0);
    let cam_fwd = DVec3::from_array(cam.forward());

    let storm_event = WeatherEvent {
        at: Some(0.0),
        fade: Some(0.0),
        fields: WeatherFields {
            clouds: Some(0.94),
            storm: Some(0.95),
            rain: Some(0.60),
            snow: Some(0.0),
            wind: Some(15.0),
            gust: Some(0.80),
            sea: Some(3.4),
            ..Default::default()
        },
        lightning: Some(WeatherLightning {
            rate: Some(1.6),
            ground: Some(0.85),
            radius: Some(0.0),
            reach: Some(1600.0),
            centre: Some(json!([-700.0, 0.0])),
            ..Default::default()
        }),
        ..Default::default()
    };
    world.apply_command(Command::Weather(WeatherCommand {
        event: Some(storm_event),
        drop_fronts: false,
        clear: true,
    }));

    let mut candidates: Vec<Strike> = Vec::new();
    world.scene_weather.strikes(30.0, 300.0, &mut candidates);
    let best_strike = candidates
        .iter()
        .filter(|s| s.ground)
        .filter_map(|s| {
            let dx = s.x - eye.x;
            let dz = s.z - eye.z;
            let dist = dx.hypot(dz);
            if !(250.0..=1800.0).contains(&dist) {
                return None;
            }
            let dir_to = DVec3::new(dx, 20.0, dz).normalize();
            let align = dir_to.dot(cam_fwd);
            (align > 0.88).then_some((align, dist, *s))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0));

    let settle_steps = 90u32;
    let settle_s = settle_steps as f64 * FIXED_DT;
    let target_start_s = if let Some((align, dist, s)) = best_strike {
        println!(
            "  Shot 16 locked deterministic lightning strike at t={:.2}s pos=({:.0},{:.0}) dist={dist:.0}m align={align:.3} (+2.15s title hold)",
            s.t, s.x, s.z
        );
        (s.t - 2.10).max(settle_s)
    } else {
        println!("  Shot 16 WARNING: no centered ground strike found in 30..300s");
        40.0
    };

    world.time_s = (target_start_s - settle_s).max(0.0);
    world.focus = eye;
    for _ in 0..settle_steps {
        world.step(FIXED_DT);
        world.settle_water_thread();
    }

    Ok(ShotRuntime::base(16, dur, CamMotion::Fixed { eye, target, fov: 52.0 }))
}
