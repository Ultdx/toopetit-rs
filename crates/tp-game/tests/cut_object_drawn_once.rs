//! A scattered object cut in two is drawn once: as the terrain's tree stamps it, or as its pieces, never both, even where the ground under it is dug in the same
//! step and its many bricks still wait to be drawn.

use std::path::Path;

use glam::{DVec3, IVec3};
use tp_game::WorldSync;
use tp_physics::ObjectId;
use tp_render::{Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

fn cut(shape: ModifyShape, targets: Option<Vec<ObjectId>>) -> Command {
    Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets }
}

/// A tree of the forest cut 1.2 m over its foot, `boxes` holes dug in its box at the same step: the images where a share of its top is still drawn as the terrain's
/// while pieces of it are drawn as objects, those where neither is, and those until the ground's edits are all drawn.
fn cut_tree(boxes: usize) -> Option<[usize; 3]> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let ctx = GpuContext::for_tests()?;
    let scene = load_scene("test-forest", &FsAssetSource::new(dir)).expect("load scene");
    let target = OffscreenTarget::new(&ctx.device, 640, 360);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    let cam = r.load_scene(&ctx, &scene).expect("renderer load_scene");
    let mut w = tp_net::game_world(&scene, 0);
    // (the tree of 4 to 9 m the nearest to the eye, the world loaded about it)
    let rt = r.tree_lod.terrain.as_mut().unwrap();
    let o = rt.origin;
    let mid = [0, 1, 2].map(|a| (cam.eye[a] - o[a]) * 100.0);
    let off = |s: &tp_scene::RegionInstance| [0, 2].map(|a| 0.5 * (s.lo[a] + s.hi[a]) - mid[a]);
    let tree = rt
        .job
        .instances_in_lod(mid.map(|v| v - 6000.0), mid.map(|v| v + 6000.0), 400, false)
        .into_iter()
        .filter(|s| (400.0..900.0).contains(&(s.hi[1] - s.lo[1])))
        .min_by(|a, b| off(a)[0].hypot(off(a)[1]).total_cmp(&off(b)[0].hypot(off(b)[1])))
        .expect("a tree near the eye");
    let foot = DVec3::new(o[0] + 0.005 * (tree.lo[0] + tree.hi[0]), o[1] + 0.01 * tree.lo[1], o[2] + 0.005 * (tree.lo[2] + tree.hi[2]));
    w.focus = foot;
    let stood = |w: &VoxelWorld| w.objects.iter().find(|(_, o)| o.name == tree.id).map(|(id, _)| id);
    for _ in 0..3000 {
        w.step(FIXED_DT);
        if stood(&w).is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let id = stood(&w).unwrap_or_else(|| {
        let near: Vec<_> = w.objects.values().filter(|o| o.scatter.is_some()).map(|o| (&o.name, o.position)).take(8).collect();
        panic!("tree {} at {foot} in the world, {} columns there: {near:?}", tree.id, w.terrain.columns.len())
    });
    let ground = w.terrain.ground_height_m(foot.x, foot.z);
    let eye = DVec3::new(foot.x + 4.5, ground + 1.7, foot.z + 4.5);
    let cam = Camera::look_at(eye.to_array(), [foot.x, ground + 2.2, foot.z], 60.0);
    w.focus = eye;
    let aspect = f64::from(target.width) / f64::from(target.height);
    let mut sync = WorldSync::new(&ctx, &mut r, &mut w, &cam, aspect);
    let mut frame = |w: &mut VoxelWorld, r: &mut VoxelRenderer| {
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
    // (cells of its wood over the cut, as it stands)
    let o = &w.objects[id];
    let mut top = Vec::new();
    let wood = w.palette.material_index("wood").expect("wood") as usize;
    let mut every = 0;
    o.volume.each(|x, y, z, m| {
        let p = o.position + o.rotation * ((IVec3::new(x, y, z).as_dvec3() + 0.5) * 0.01);
        if p.y > ground + 1.6 && p.y < ground + 3.5 && w.palette.materials()[usize::from(m)].matter as usize == wood {
            every += 1;
            if every % 37 == 0 {
                top.push(p.to_array());
            }
        }
    });
    let stands = |r: &VoxelRenderer| top.iter().filter(|p| r.tree_lod.shown_at(**p).is_some_and(|(_, m)| m != 0)).count() as f64 / top.len() as f64;
    // (itself, what is left of it, and what was cut off it, named after it; and how many of them the image shows before all their bricks are there: in large cells)
    let of = |r: &VoxelRenderer| r.objects.entries.iter().filter(|e| e.drawn() && e.id.starts_with(&tree.id)).map(|e| e.whole(&r.tree_lod.store)).collect::<Vec<_>>();
    assert!(top.len() > 100 && stands(&r) > 0.9, "{} cells of its trunk, {:.2} of them drawn", top.len(), stands(&r));

    let done = match w.apply_command(cut(ModifyShape::Blade { center: [foot.x, ground + 1.2, foot.z], normal: [0.05, 1.0, 0.0], half_width_m: 0.6, half_thickness_m: 0.04 }, Some(vec![id]))) {
        CommandOutcome::Modify(done) => done,
        other => panic!("{other:?}"),
    };
    assert!(done.cells_changed > 100, "{} cells of the tree cut", done.cells_changed);
    for i in 0..boxes {
        let (x, z) = (foot.x - 2.0 + 0.4 * (i % 10) as f64, foot.z - 2.0 + 0.4 * (i / 10) as f64);
        let y = w.terrain.ground_height_m(x, z);
        w.apply_command(cut(ModifyShape::Box { min: [x, y - 0.8, z], max: [x + 0.36, y + 0.1, z + 0.36] }, None));
    }
    let (mut both, mut neither, mut rough, mut waits, mut told) = (0, 0, 0, 0, String::new());
    let (mut gone, mut slowest) = (0, 0.0f64);
    for f in 0..400 {
        let t = std::time::Instant::now();
        frame(&mut w, &mut r);
        if gone == 0 {
            slowest = slowest.max(t.elapsed().as_secs_f64() * 1e3);
        }
        let (s, drawn) = (stands(&r), of(&r));
        let (p, coarse) = (drawn.len(), drawn.iter().filter(|whole| !**whole).count());
        rough += usize::from(coarse > 0);
        if gone == 0 && s < 0.05 {
            gone = f;
        }
        both += usize::from(s > 0.05 && p > 0);
        neither += usize::from(s < 0.5 && p == 0);
        let left = r.tree_lod.edit_queue.len();
        if left > 0 || r.tree_lod.unstamps_waiting() > 0 {
            waits = f + 1;
        }
        if f < 12 || (f % 10 == 0 && f < 200) {
            told += &format!(" {f}:{:.0}%/{p}/{coarse}/{left}", 100.0 * s);
        }
        if std::env::var_os("TP_PICTURES").is_some() && matches!(f, 1 | 4 | 10 | 30 | 60 | 120) {
            target.save_png(&ctx, &Path::new(&std::env::var_os("TP_PICTURES").unwrap()).join(format!("cut-{boxes}-{f:03}.png"))).unwrap();
        }
    }
    println!("{boxes} boxes dug: {both} images with the whole tree and its pieces, {neither} with neither, {rough} with a piece in large cells; the tree gone at image {gone}, the slowest till then {slowest:.0} ms with the world's step; all drawn after {waits}\n  (image: its top still there / pieces drawn / of them in large cells / bricks of the ground waiting){told}");
    assert!(of(&r).len() >= 2, "the tree's foot and its top drawn in the end (and the roots the boxes cut off)");
    Some([both, neither, rough])
}

#[test]
fn a_tree_cut_over_a_dug_ground_is_drawn_once() {
    // (both told before either is judged)
    let Some(told) = [0, 100].into_iter().map(|boxes| cut_tree(boxes).map(|[both, neither, rough]| (boxes, both, neither, rough))).collect::<Option<Vec<_>>>() else { return };
    assert!(told.iter().all(|t| (t.1, t.2, t.3) == (0, 0, 0)), "(boxes dug, images with the whole tree beside its pieces, images with neither, images with a piece in large cells): {told:?}");
}
