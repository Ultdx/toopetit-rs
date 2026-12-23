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

/// What is told of a tree cut: the images where a share of its top is still drawn as the terrain's while pieces of it are drawn as objects, those where neither is,
/// those with a piece in cells over twice those the eye wants (and a tenth: chosen from a tenth farther at the most), and the one from which the terrain's tree shows it no more.
#[derive(Debug, Default, Clone, Copy)]
struct Told {
    both: usize,
    neither: usize,
    rough: usize,
    gone: usize,
}

/// A tree of the forest cut 1.2 m over its foot, `boxes` holes dug about it at the same step; `among`: every plant within 5 m of it cut in that step too, then half a
/// second later a second blow alike on the tree next to it, the ground and the plants of the first still being drawn. What is told of each.
fn cut_tree(boxes: usize, among: bool) -> Option<Vec<Told>> {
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
    // (a machine slow or busy: told by the images, never by the clock)
    r.objects.waits = tp_render::objects::SwapWaits { most_s: 60.0, place_s: 60.0 };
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
    let mut list = vec![id];
    if among {
        let near = |o: &tp_world::VoxelObject| (o.position + o.rotation * (o.volume.dims.as_dvec3() * DVec3::new(0.5, 0.0, 0.5) * 0.01) - foot).with_y(0.0).length();
        let next = w.objects.iter().filter(|(i, o)| *i != id && o.scatter.is_some() && o.volume.dims.y > 350 && near(o) > 5.5).min_by(|a, b| near(a.1).total_cmp(&near(b.1)));
        list.push(next.expect("another tree by it, not cut with it").0);
    }
    let blows = list.len();
    let mut out = Vec::new();
    for (n, id) in list.into_iter().enumerate() {
        out.push(blow(&mut w, &mut r, &mut frame, id, boxes, among, if n + 1 < blows { 30 } else { 400 }, &|f| {
            if let Some(dir) = std::env::var_os("TP_PICTURES").filter(|_| matches!(f, 1 | 4 | 10 | 30 | 60 | 120)) {
                target.save_png(&ctx, &Path::new(&dir).join(format!("cut-{boxes}-{n}-{f:03}.png"))).unwrap();
            }
        }));
    }
    Some(out)
}

/// Tree `id` cut with what is about it, and the `images` after.
#[allow(clippy::too_many_arguments)]
fn blow(
    w: &mut VoxelWorld,
    r: &mut VoxelRenderer,
    frame: &mut dyn FnMut(&mut VoxelWorld, &mut VoxelRenderer),
    id: ObjectId,
    boxes: usize,
    among: bool,
    images: usize,
    picture: &dyn Fn(usize),
) -> Told {
    // (cells of its wood over the cut, as it stands)
    let o = &w.objects[id];
    let name = o.name.clone();
    let foot = o.position + o.rotation * (o.volume.dims.as_dvec3() * DVec3::new(0.5, 0.0, 0.5) * 0.01);
    let ground = w.terrain.ground_height_m(foot.x, foot.z);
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
    let of = |r: &VoxelRenderer| r.objects.entries.iter().filter(|e| e.imaged && e.id.starts_with(&name)).map(|e| e.whole(&r.tree_lod.store)).collect::<Vec<_>>();
    assert!(top.len() > 30 && stands(r) > 0.9, "{} cells of its trunk, {:.2} of them drawn", top.len(), stands(r));

    let mut plants = vec![(id, foot, ground + 1.2)];
    if among {
        for (i, o) in w.objects.iter().filter(|(i, o)| *i != id && o.scatter.is_some() && !o.name.contains('#')) {
            let at = o.position + o.rotation * (o.volume.dims.as_dvec3() * 0.005);
            if (at - foot).with_y(0.0).length() < 5.0 {
                plants.push((i, at, at.y.min(ground + 1.2)));
            }
        }
    }
    for (i, at, y) in &plants {
        let done = match w.apply_command(cut(ModifyShape::Blade { center: [at.x, *y, at.z], normal: [0.05, 1.0, 0.0], half_width_m: 0.6, half_thickness_m: 0.04 }, Some(vec![*i]))) {
            CommandOutcome::Modify(done) => done,
            other => panic!("{other:?}"),
        };
        assert!(*i != id || done.cells_changed > 100, "{} cells of the tree cut", done.cells_changed);
    }
    let side = (boxes as f64).sqrt().ceil() as usize;
    for i in 0..boxes {
        let (x, z) = (foot.x + 0.4 * ((i % side) as f64 - 0.5 * side as f64), foot.z + 0.4 * ((i / side) as f64 - 0.5 * side as f64));
        let y = w.terrain.ground_height_m(x, z);
        w.apply_command(cut(ModifyShape::Box { min: [x, y - 0.8, z], max: [x + 0.36, y + 0.1, z + 0.36] }, None));
    }
    let (mut told, mut waits, mut said) = (Told { gone: usize::MAX, ..Default::default() }, 0, String::new());
    let blow = std::time::Instant::now();
    for f in 0..images {
        let begun = std::time::Instant::now();
        frame(w, r);
        let (s, drawn) = (stands(r), of(r));
        let (p, coarse) = (drawn.len(), drawn.iter().filter(|whole| !**whole).count());
        told.rough += usize::from(r.objects.coarsest_shown(&name, &r.tree_lod.store) > 2.25);
        if told.gone == usize::MAX && s < 0.05 {
            told.gone = f;
            println!("opened {:.2} s after the blow, {boxes} boxes dug, among plants: {among}", blow.elapsed().as_secs_f64());
        }
        told.both += usize::from(s > 0.05 && p > 0);
        told.neither += usize::from(s < 0.5 && p == 0);
        let left = r.tree_lod.edit_queue.len();
        if left > 0 || r.tree_lod.unstamps_waiting() > 0 {
            waits = f + 1;
        }
        if f < 12 || (f % 10 == 0 && f < 200) {
            said += &format!(" {f}:{:.0}%/{p}/{coarse}/{left}", 100.0 * s);
        }
        // (sixty images a second at the most, as a window has them)
        std::thread::sleep(std::time::Duration::from_millis(16).saturating_sub(begun.elapsed()));
        picture(f);
    }
    println!("{name} cut among {} plants, {boxes} boxes dug: {told:?}, all drawn after {waits}\n  (image: its top still there / pieces drawn / of them not whole / bricks of the ground waiting){said}", plants.len() - 1);
    assert!(images < 100 || of(r).len() >= 2, "the tree's foot and its top drawn in the end (and the roots the boxes cut off)");
    told
}

/// (images: 60 a second)
const SOON: usize = 30;

#[test]
fn a_tree_cut_over_a_dug_ground_is_drawn_once() {
    // (all told before any is judged)
    let mut told = Vec::new();
    for (boxes, among) in [(0, false), (100, false), (400, true)] {
        let Some(t) = cut_tree(boxes, among) else { return };
        told.extend(t.into_iter().map(|t| (boxes, t)));
    }
    assert!(told.iter().all(|(_, t)| (t.both, t.neither, t.rough) == (0, 0, 0)), "drawn once: {told:?}");
    // (the first of the two blows is watched for that long only)
    assert!(told.iter().all(|(_, t)| t.gone < SOON), "its pieces within half a second: {told:?}");
}
