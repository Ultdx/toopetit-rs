//! Ground blown open near the eye is drawn as fine as what stood there: the images until then are counted, and how coarse its walls are meanwhile.

use std::path::Path;

use glam::DVec3;
use serde_json::json;
use tp_game::WorldSync;
use tp_render::{Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{AssetSource, FsAssetSource, SceneError, load_scene};
use tp_world::{Command, FIXED_DT, ModifyOp, ModifyShape, UndoMode};

/// The scenes of the repository, and `meadow`: the thicket's slope under grass alone, in patches that overlap.
struct Scenes(FsAssetSource);

impl AssetSource for Scenes {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        if path != "meadow.json" {
            return self.0.read_text(path);
        }
        let mut s: serde_json::Value = serde_json::from_str(&self.0.read_text("test-plants.json")?).expect("a scene");
        let rules = s["terrain"]["scatter"].as_array_mut().expect("its rules");
        rules.retain(|r| r["id"] == "fescue");
        let r = rules[0].as_object_mut().expect("its grass");
        for k in ["outside", "densityZone", "cluster"] {
            r.remove(k);
        }
        (r["density"], r["scale"]) = (json!(7.0), json!([1.7, 2.0]));
        Ok(s.to_string())
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        self.0.read_bytes(path)
    }
}

/// What is told of a row of craters, in images: until the ground is drawn open where it is, until its walls are as fine as they end up, and between both, those drawn open and coarser.
#[derive(Debug, Default, Clone, Copy)]
struct Told {
    open_at: usize,
    fine_at: usize,
    rough: usize,
    /// Until none of the plants the blasts emptied is drawn any more, and how many they were.
    bare_at: usize,
    emptied: usize,
    /// Until none of them is in the cells the light is worked out from, over the crater.
    lit_at: usize,
}

/// `craters` blasts of `radius` m in a row from 5 m ahead of the eye, one step after the other, in scene `name`; the first at the foot of a bush among others: `name/bushes`.
fn blown(place: &str, craters: usize, radius: f64) -> Option<Told> {
    let name = place.split('/').next().unwrap();
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let ctx = GpuContext::for_tests()?;
    let scene = load_scene(name, &Scenes(FsAssetSource::new(dir))).expect("load scene");
    let target = OffscreenTarget::new(&ctx.device, 640, 360);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    let _ = r.load_scene(&ctx, &scene).expect("renderer load_scene");
    let mut w = tp_net::game_world(&scene, 0);
    let (x, z) = {
        let t = scene.description.camera.as_ref().expect("its camera").target;
        (t[0], t[2])
    };
    w.focus = DVec3::new(x, w.terrain.ground_height_m(x, z), z);
    let (mut last, mut still) = (0, 0);
    for _ in 0..3000 {
        w.step(FIXED_DT);
        still = if w.terrain.columns.len() == last { still + 1 } else { 0 };
        last = w.terrain.columns.len();
        if still > 90 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let way = DVec3::new(0.6, 0.0, 0.8);
    let (x, z) = if name == place {
        (x, z)
    } else {
        let mid = |o: &tp_world::VoxelObject| (0.5 * (o.world_aabb().0 + o.world_aabb().1)).with_y(0.0);
        let bushes: Vec<DVec3> = w.objects.values().filter(|o| o.scatter.is_some() && (60..250).contains(&o.volume.dims.y)).map(mid).collect();
        let near = |p: &DVec3| bushes.iter().filter(|q| q.distance(*p) < radius).count();
        let first = *bushes.iter().filter(|p| p.distance(w.focus.with_y(0.0)) < 25.0).max_by_key(|p| near(p)).expect("bushes near its camera's target") - way * 5.0;
        (first.x, first.z)
    };
    let eye = DVec3::new(x, w.terrain.ground_height_m(x, z) + 1.7, z);
    let at = |k: usize, w: &tp_world::VoxelWorld| {
        let p = eye + way * (5.0 + 1.6 * radius * k as f64);
        DVec3::new(p.x, w.terrain.ground_height_m(p.x, p.z), p.z)
    };
    let first = at(0, &w);
    let cam = Camera::look_at(eye.to_array(), first.to_array(), 70.0);
    w.focus = eye;
    let aspect = f64::from(target.width) / f64::from(target.height);
    let mut sync = WorldSync::new(&ctx, &mut r, &mut w, &cam, aspect);
    let mut frame = |w: &mut tp_world::VoxelWorld, r: &mut VoxelRenderer| {
        sync.before_step(w);
        w.step(FIXED_DT);
        sync.objects(w, r);
        sync.terrain(w, r);
        r.render_frame(&ctx, &cam, &target.view, target.width, target.height, w.time_s as f32).expect("render_frame");
        let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    };
    r.warm_up(&ctx, &cam, target.width, target.height, 12).expect("warm_up");
    for _ in 0..120 {
        frame(&mut w, &mut r);
    }
    // (the ground before, over each place looked at)
    let half = radius * 0.7;
    let centres: Vec<DVec3> = (0..craters).map(|k| at(k, &w)).collect();
    let grid: Vec<DVec3> = centres
        .iter()
        .flat_map(|c| (0..81).map(move |i| *c + DVec3::new(f64::from(i % 9 - 4), 0.0, f64::from(i / 9 - 4)) * (half / 4.0)))
        .map(|p| DVec3::new(p.x, w.terrain.ground_height_m(p.x, p.z), p.z))
        .collect();
    // (what the card makes is what is counted here, not how long the edits take on this machine; `TP_TELL`: each image told, in a game's own time)
    let tells = std::env::var_os("TP_TELL").is_some();
    if !tells {
        r.options.edit_ms = 200.0;
    }
    // (some places of the matter of each plant about them, over the ground: where its blades are)
    let grass: Vec<u8> = {
        let mut has = [false; 256];
        w.objects.values().filter(|o| name == "meadow" && o.scatter.is_some()).for_each(|o| o.volume.each(|_, _, _, c| has[usize::from(c)] = true));
        (1..=255).filter(|&m| has[usize::from(m)]).collect()
    };
    let blades: Vec<Vec<DVec3>> = {
        let near = |o: &&tp_world::VoxelObject| o.scatter.is_some() && centres.iter().any(|c| (*c - 0.5 * (o.world_aabb().0 + o.world_aabb().1)).with_y(0.0).length() < radius);
        let of = |o: &tp_world::VoxelObject| {
            let mut out = Vec::new();
            o.volume.each(|x, y, z, c| {
                let p = o.position + o.rotation * ((DVec3::new(f64::from(x), f64::from(y), f64::from(z)) + 0.5) * 0.01);
                if c != 0 && (x + 3 * y + 7 * z) % 61 == 0 && p.y > w.terrain.ground_height_m(p.x, p.z) + 0.12 {
                    out.push(p);
                }
            });
            out
        };
        w.objects.values().filter(near).map(of).filter(|b| !b.is_empty()).collect()
    };
    let (mut bare_at, mut lit_at) = (0, 0);
    let mut seen: Vec<(bool, f64)> = Vec::new();
    let begun = std::time::Instant::now();
    for f in 0..400 {
        if f < craters {
            w.apply_command(Command::Explode { center: centres[f] + DVec3::new(0.0, 0.2, 0.0), radius_m: radius, force: 900.0, ignite: false, seed: 7 + f as u32 });
            if !grass.is_empty() {
                let shape = ModifyShape::Sphere { center: centres[f].to_array(), radius_m: radius + 1.0 };
                w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: Some(grass.clone()), undo: UndoMode::None, targets: None });
            }
        }
        frame(&mut w, &mut r);
        let (mut closed, mut levels, mut looked) = (0, [0usize; 12], 0);
        for p in &grid {
            let y = w.terrain.ground_height_m(p.x, p.z);
            if p.y - y < 0.3 {
                continue;
            }
            looked += 1;
            closed += usize::from(r.tree_lod.shown_at([p.x, 0.5 * (p.y + y), p.z]).is_some_and(|(_, m)| m != 0));
            let (k, _) = r.tree_lod.shown_at([p.x, y - 0.01, p.z]).unwrap_or((11, 0));
            levels[usize::from(k).min(11)] += 1;
        }
        // (a plant is drawn while a blade of it is)
        let drawn = |b: &&Vec<DVec3>| b.iter().any(|p| r.tree_lod.shown_at(p.to_array()).is_some_and(|(_, m)| grass.contains(&m)));
        let left = blades.iter().filter(drawn).count();
        if left > 0 {
            bare_at = f + 1;
        }
        // (the fine light grid's cells: those of 16 cm, level 4)
        let dims = |p: &DVec3| {
            let mut heights = (1..20).map(|i| w.terrain.ground_height_m(p.x, p.z) + 0.08 + 0.16 * f64::from(i)).take_while(|y| *y < p.y + 1.2);
            heights.any(|y| r.tree_lod.shown_down_to([p.x, y, p.z], 4).is_some_and(|(_, m)| grass.contains(&m)))
        };
        if grid.iter().any(dims) {
            lit_at = f + 1;
        }
        if tells && !grass.is_empty() && (f < 60 || f % 5 == 0) {
            println!("      {left} of {} plants still drawn, {}", blades.len(), r.tree_lod.leaving());
        }
        // (its level, the mean of the places')
        seen.push((closed <= looked / 50, levels.iter().enumerate().map(|(k, n)| (k * n) as f64).sum::<f64>() / looked.max(1) as f64));
        if tells && (f < 60 || f % 20 == 0) {
            println!("{f:>4} {:>7.0} ms: {closed:>3} of {looked} still closed, by level {:?}, {} edits wait", begun.elapsed().as_secs_f64() * 1e3, &levels[..9], r.tree_lod.edit_queue.len());
        }
        if let Some(dir) = std::env::var_os("TP_PICTURES").filter(|_| matches!(f, 2 | 5 | 10 | 20 | 40 | 80 | 200)) {
            target.save_png(&ctx, &Path::new(&dir).join(format!("{name}-{craters}-{f:03}.png"))).unwrap();
        }
    }
    let end = seen[seen.len() - 1].1;
    let last = |bad: &dyn Fn(&(bool, f64)) -> bool| seen.iter().rposition(bad).map_or(0, |f| f + 1);
    let told = Told { open_at: last(&|s| !s.0), fine_at: last(&|s| s.1 > end + 0.1), rough: seen.iter().filter(|s| s.0 && s.1 > end + 0.1).count(), bare_at, emptied: blades.len(), lit_at };
    println!("{place}, {craters} craters of {radius} m: {told:?}");
    Some(told)
}

/// The levels between the root and a crater's walls are asked of the card together: asked one at a time, each when the one over it was seen, the ground stayed in cells of 4 to 32 cm for seconds.
#[test]
fn a_crater_is_drawn_fine_at_once() {
    let mut all = Vec::new();
    for (name, craters, radius) in [("mountains", 1, 2.5), ("mountains", 6, 2.0), ("test-plants", 6, 2.0), ("test-plants/bushes", 2, 2.0), ("meadow", 1, 2.0)] {
        let Some(told) = blown(name, craters, radius) else { return };
        all.push((name, craters, told));
    }
    // (the nodes the torn plants leave are made again on the processor, as many an image as it has time for: 23 to 31 images, 31 to 47 with the assertions, the most on a loaded machine)
    let bare = if cfg!(debug_assertions) { 60 } else { 40 };
    assert!(all.iter().all(|(_, _, t)| t.rough <= 10 && t.fine_at <= 40 && t.bare_at <= bare), "{all:?}");
    assert!(all.iter().any(|(_, _, t)| t.emptied > 20), "plants there: {all:?}");
    // (then the light, 5 images later; 13 while the levels it is worked out from were made again one after the other, the crater's shaded ground black meanwhile)
    assert!(all.iter().all(|(_, _, t)| t.lit_at <= t.bare_at + 9), "{all:?}");
}
