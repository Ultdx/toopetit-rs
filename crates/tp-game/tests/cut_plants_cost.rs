//! What plants cut cost to see: drawn with the terrain while they are whole, each an object of its own from then on.
//!
//! `cargo test --release -p tp-game --test cut_plants_cost -- --ignored --nocapture` on a calm machine. `TP_PICTURES=<folder>`: the images measured.

use std::path::Path;

use glam::DVec3;
use tp_game::WorldSync;
use tp_physics::ObjectId;
use tp_render::{Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

/// How far from the tree the plants are cut (m).
const AROUND: f64 = 7.0;

#[test]
#[ignore = "a measure: a calm machine"]
fn what_cut_plants_cost_to_see() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let Some(ctx) = GpuContext::for_tests() else { return };
    let scene = load_scene("test-plants", &FsAssetSource::new(dir)).expect("load scene");
    let target = OffscreenTarget::new(&ctx.device, 1280, 720);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    r.options.sync_timings = true;
    let cam = r.load_scene(&ctx, &scene).expect("renderer load_scene");
    let mut w = tp_net::game_world(&scene, 0);
    let rt = r.tree_lod.terrain.as_mut().unwrap();
    let o = rt.origin;
    let mid = [0, 1, 2].map(|a| (cam.eye[a] - o[a]) * 100.0);
    let off = |s: &tp_scene::RegionInstance| [0, 2].map(|a| 0.5 * (s.lo[a] + s.hi[a]) - mid[a]);
    let tree = rt
        .job
        .instances_in_lod(mid.map(|v| v - 6000.0), mid.map(|v| v + 6000.0), 200, false)
        .into_iter()
        .filter(|s| (300.0..900.0).contains(&(s.hi[1] - s.lo[1])))
        .min_by(|a, b| off(a)[0].hypot(off(a)[1]).total_cmp(&off(b)[0].hypot(off(b)[1])))
        .expect("a tree near the eye");
    let foot = DVec3::new(o[0] + 0.005 * (tree.lo[0] + tree.hi[0]), o[1] + 0.01 * tree.lo[1], o[2] + 0.005 * (tree.lo[2] + tree.hi[2]));
    w.focus = foot;
    for _ in 0..3000 {
        w.step(FIXED_DT);
        if w.objects.values().any(|o| o.name == tree.id) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let ground = w.terrain.ground_height_m(foot.x, foot.z);
    // (under its crown, and out of it: looking past its trunk)
    let under = DVec3::new(foot.x + 1.3, ground + 1.8, foot.z + 1.7);
    let away = DVec3::new(foot.x + 3.4, ground + 1.8, foot.z + 4.6);
    let views = [("under the crown", under), ("6 m away", away)].map(|(name, eye)| (name, Camera::look_at(eye.to_array(), [foot.x - 2.0, ground + 1.5, foot.z - 3.0], 60.0)));
    w.focus = under;
    let aspect = f64::from(target.width) / f64::from(target.height);
    let mut sync = WorldSync::new(&ctx, &mut r, &mut w, &views[0].1, aspect);
    let pictures = std::env::var_os("TP_PICTURES");
    let mut measure = |w: &mut VoxelWorld, r: &mut VoxelRenderer, what: &str, first: usize, still: bool| {
        for (k, (name, cam)) in views.iter().enumerate() {
            let (mut view, mut rays, mut all) = (Vec::new(), Vec::new(), Vec::new());
            for f in 0..first + 60 {
                if !still {
                    sync.before_step(w);
                    w.step(FIXED_DT);
                    sync.objects(w, r);
                    sync.terrain(w, r);
                }
                r.render_frame(&ctx, cam, &target.view, target.width, target.height, w.time_s as f32).expect("render_frame");
                let t = r.drain_timings(&ctx);
                if f >= first {
                    let of = |n: &str| t.passes.iter().filter(|p| p.name == n).map(|p| p.last_ms).sum::<f64>();
                    view.push(of("view"));
                    rays.push(of("rays"));
                    all.push(t.total_gpu_ms);
                }
            }
            let median = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
            let (ms, pairs, alone, nodes) = r.tile_objects_told();
            println!("{what:<22} {name:<16} view {:6.2}  rays {:6.2}  gpu {:6.2} ms, {} objects drawn, {alone:.2} of the tiles without; {pairs:.1} objects a tile, {nodes} nodes, {ms:.2} ms", median(&mut view), median(&mut rays), median(&mut all), r.objects.entries.iter().filter(|e| e.drawn()).count());
            if let Some(dir) = &pictures {
                target.save_png(&ctx, &Path::new(dir).join(format!("cost-{}-{k}.png", what.split(' ').next().unwrap()))).unwrap();
            }
        }
    };
    r.warm_up(&ctx, &views[0].1, target.width, target.height, 12).expect("warm_up");
    measure(&mut w, &mut r, "whole", 240, false);

    let plants: Vec<(ObjectId, DVec3, f64)> = w
        .objects
        .iter()
        .filter(|(_, o)| o.scatter.is_some() && !o.name.contains('#'))
        .map(|(i, o)| (i, o.position + o.rotation * (o.volume.dims.as_dvec3() * 0.005), f64::from(o.volume.dims.y) * 0.01))
        .filter(|(_, at, _)| (*at - foot).with_y(0.0).length() < AROUND)
        .collect();
    let mut cut = 0;
    for (i, at, tall) in &plants {
        let y = if *tall > 3.0 { ground + 1.2 } else { at.y };
        let shape = ModifyShape::Blade { center: [at.x, y, at.z], normal: [0.05, 1.0, 0.0], half_width_m: 0.6, half_thickness_m: 0.04 };
        let c = Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets: Some(vec![*i]) };
        match w.apply_command(c) {
            CommandOutcome::Modify(done) => cut += usize::from(done.cells_changed > 0),
            other => println!("not cut: {other:?}"),
        }
    }
    println!("{cut} plants cut of {}", plants.len());
    measure(&mut w, &mut r, "cut", 900, false);
    let moving = w.objects.values().filter(|o| o.mode == Mode::Rigid).count();
    println!("{moving} bodies still move");
    let mut sizes: Vec<[i32; 3]> = r.objects.entries.iter().map(|e| e.dims).collect();
    sizes.sort_by_key(|d| -d[0] * d[1] * d[2]);
    println!("the largest {:?}, the middle one {:?}", &sizes[..4], sizes[sizes.len() / 2]);
    for what in ["lists", "walk", "lists", "walk"] {
        r.options.tile_objects = what == "lists";
        measure(&mut w, &mut r, what, 20, true);
    }
}
