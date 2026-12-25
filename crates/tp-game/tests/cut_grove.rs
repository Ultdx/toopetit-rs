//! A grove cut in one blow, as it is drawn: 73 plants and the pines among them, their pieces twice as many.

use std::path::Path;
use std::time::{Duration, Instant};

use glam::DVec3;
use tp_game::WorldSync;
use tp_physics::ObjectId;
use tp_render::{Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

/// How far from the pine in the middle the plants are cut (m).
const AROUND: f64 = 7.0;

struct Grove {
    ctx: GpuContext,
    r: VoxelRenderer,
    w: VoxelWorld,
    target: OffscreenTarget,
    sync: WorldSync,
    /// Under the crown of the pine in the middle, looking past its trunk.
    cam: Camera,
    foot: DVec3,
    ground: f64,
}

impl Grove {
    fn new(width: u32, height: u32) -> Option<Self> {
        let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        let ctx = GpuContext::for_tests()?;
        let scene = load_scene("test-plants", &FsAssetSource::new(dir)).expect("load scene");
        let target = OffscreenTarget::new(&ctx.device, width, height);
        let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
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
            .expect("a pine near the eye");
        let foot = DVec3::new(o[0] + 0.005 * (tree.lo[0] + tree.hi[0]), o[1] + 0.01 * tree.lo[1], o[2] + 0.005 * (tree.lo[2] + tree.hi[2]));
        w.focus = foot;
        for _ in 0..3000 {
            w.step(FIXED_DT);
            if w.objects.values().any(|o| o.name == tree.id) {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let ground = w.terrain.ground_height_m(foot.x, foot.z);
        let eye = DVec3::new(foot.x + 1.3, ground + 1.8, foot.z + 1.7);
        let cam = Camera::look_at(eye.to_array(), [foot.x - 2.0, ground + 1.5, foot.z - 3.0], 60.0);
        w.focus = eye;
        let sync = WorldSync::new(&ctx, &mut r, &mut w, &cam, f64::from(width) / f64::from(height));
        r.warm_up(&ctx, &cam, width, height, 12).expect("warm_up");
        Some(Self { ctx, r, w, target, sync, cam, foot, ground })
    }

    /// A step of the world and its image.
    fn image(&mut self) {
        let Self { ctx, r, w, target, sync, cam, .. } = self;
        sync.before_step(w);
        w.step(FIXED_DT);
        sync.objects(w, r);
        sync.terrain(w, r);
        r.render_frame(ctx, cam, &target.view, target.width, target.height, w.time_s as f32).expect("render_frame");
        let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    }

    /// The plants about the pine as they stand, by name: the middle of what is cut, one after the other.
    fn plants(&self) -> Vec<(ObjectId, DVec3, String)> {
        let of = |(i, o): (ObjectId, &tp_world::VoxelObject)| {
            let at = o.position + o.rotation * (o.volume.dims.as_dvec3() * 0.005);
            (i, if f64::from(o.volume.dims.y) > 300.0 { at.with_y(self.ground + 1.2) } else { at }, o.name.clone())
        };
        self.w.objects.iter().filter(|(_, o)| o.scatter.is_some() && !o.name.contains('#')).map(of).filter(|(_, at, _)| (*at - self.foot).with_y(0.0).length() < AROUND).collect()
    }

    /// Each of `list` cut by a blade 1.2 m wide: the names of those it met.
    fn cut(&mut self, list: Vec<(ObjectId, DVec3, String)>) -> Vec<String> {
        let mut out = Vec::new();
        for (i, at, name) in list {
            let shape = ModifyShape::Blade { center: at.to_array(), normal: [0.05, 1.0, 0.0], half_width_m: 0.6, half_thickness_m: 0.04 };
            let cut = Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets: Some(vec![i]) };
            match self.w.apply_command(cut) {
                CommandOutcome::Modify(done) if done.cells_changed > 0 => out.push(name),
                CommandOutcome::Modify(_) => {}
                other => panic!("{other:?}"),
            }
        }
        out
    }

    /// The cells the image shows as objects of plant `name`, of itself and of its pieces.
    fn shown(&self, name: &str) -> f64 {
        self.r.objects.entries.iter().filter(|e| e.imaged && e.id.split('#').next() == Some(name)).map(|e| e.volume.solid_count as f64).sum()
    }

    /// The cells of it in the world: what no longer is in it is grains and dust.
    fn there(&self, name: &str) -> f64 {
        self.w.objects.values().filter(|o| o.name.split('#').next() == Some(name)).map(|o| o.volume.solid_count as f64).sum()
    }

    /// Some cells of plant `name` as it stands, that the terrain's tree shows: the points of the world where they are.
    fn cells(&self, name: &str) -> Vec<[f64; 3]> {
        let Some(o) = self.w.objects.values().find(|o| o.name == name) else { return Vec::new() };
        let (v, mut out) = (&o.volume, Vec::new());
        for k in v.bricks.keys() {
            let c = k.coords();
            for i in (0..4096).step_by(97) {
                let p = [c[0] as i32 * 16 + (i & 15), c[1] as i32 * 16 + (i >> 4 & 15), c[2] as i32 * 16 + (i >> 8)];
                if v.get(p[0], p[1], p[2]) != 0 {
                    let at = o.position + o.rotation * (DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])) + 0.5) * 0.01;
                    out.push(at.to_array());
                }
            }
        }
        out.retain(|p| self.stands(std::slice::from_ref(p)) > 0.0);
        out.iter().step_by((out.len() / 200).max(1)).copied().collect()
    }

    /// The share of `cells` the terrain's tree shows.
    fn stands(&self, cells: &[[f64; 3]]) -> f64 {
        cells.iter().filter(|p| self.r.tree_lod.shown_at(**p).is_some_and(|(_, m)| m != 0)).count() as f64 / cells.len().max(1) as f64
    }

    /// The images of a blow that cut `plants`, each of [`IMAGE`] at the least.
    fn watch(&mut self, plants: &[String], cells: &[Vec<[f64; 3]>], images: usize, what: &str) -> Told {
        let blow = Instant::now();
        let mut told = Told { opened: vec![f64::INFINITY; plants.len()], most: vec![0.0; plants.len()], shown: Vec::new(), missing: vec![0; plants.len()] };
        let mut said = String::new();
        for f in 0..images {
            let begun = Instant::now();
            self.slow_image();
            let at = blow.elapsed().as_secs_f64();
            let now: Vec<f64> = plants.iter().map(|n| self.r.objects.coarsest_shown(n, &self.r.tree_lod.store)).collect();
            for (i, c) in now.iter().enumerate().filter(|(_, c)| **c > 0.0) {
                (told.opened[i], told.most[i]) = (told.opened[i].min(at), told.most[i].max(*c));
            }
            // (in neither: no more in the terrain's tree, and less than all of it among the objects)
            for (i, n) in plants.iter().enumerate() {
                let gone = cells.get(i).is_none_or(|c| self.stands(c) < 0.5);
                if gone && self.shown(n) < 0.98 * self.there(n) {
                    told.missing[i] += 1;
                    println!("image {f}: {:.0} of the {:.0} cells of {n} shown", self.shown(n), self.there(n));
                }
            }
            told.shown.push(plants.iter().map(|n| (self.shown(n), self.there(n))).collect());
            said += &format!(" {:.0}ms:{}/{:.1}", begun.elapsed().as_secs_f64() * 1e3, now.iter().filter(|c| **c > 0.0).count(), now.iter().fold(0.0, |a: f64, b| a.max(*b)));
            if let Some(dir) = std::env::var_os("TP_PICTURES").filter(|_| f < 16) {
                self.target.save_png(&self.ctx, &Path::new(&dir).join(format!("{what}-{f:02}.png"))).unwrap();
            }
        }
        println!("{what}, each image: how long, plants drawn as objects, the largest cells\n {said}");
        told
    }

    /// The image in view `mode` as the hierarchy of the objects' boxes gives it, then told by tile; and how many objects a tile has, the share of the tiles without. Taken once
    /// nothing comes any more from one image to the next.
    fn by_tile_and_not(&mut self, mode: i32) -> ([Vec<u8>; 2], (f64, f64)) {
        self.r.options.view_mode = mode;
        for _ in 0..40 {
            let mut told = (0.0, 0.0);
            let [a, b, again] = [false, true, false].map(|on| {
                self.r.options.tile_objects = on;
                self.still();
                if on {
                    let (_, pairs, alone, _) = self.r.tile_objects_told();
                    told = (pairs, alone);
                }
                self.target.read_rgba8(&self.ctx).unwrap()
            });
            if a == again {
                return ([a, b], told);
            }
        }
        panic!("never the same image twice");
    }

    /// An image of the world as it stands.
    fn still(&mut self) {
        self.r.render_frame(&self.ctx, &self.cam, &self.target.view, self.target.width, self.target.height, self.w.time_s as f32).expect("render_frame");
        let _ = self.ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    }

    fn slow_image(&mut self) {
        let begun = Instant::now();
        self.image();
        std::thread::sleep(IMAGE.saturating_sub(begun.elapsed()));
    }
}

/// How long an image takes at the least, as a blow makes them.
const IMAGE: Duration = Duration::from_millis(100);
/// Twice the cells the eye wants, chosen from a tenth farther at the most.
const FINE: f64 = 2.25;

/// Of each plant: seconds from the blow to its first image as an object, the largest cells any image showed it in (as many times those the eye wanted), and by image
/// the cells shown of it and those there are; and the images that had it nowhere, or in part.
struct Told {
    opened: Vec<f64>,
    most: Vec<f64>,
    shown: Vec<Vec<(f64, f64)>>,
    missing: Vec<usize>,
}

/// Three images were all the time a cut tree was waited for: its pieces were shown then in their coarsest cells, half a metre and more by the eye.
#[test]
fn a_cut_grove_is_never_shown_in_large_cells() {
    let Some(mut g) = Grove::new(640, 360) else { return };
    // (as long as it takes: how fine they open and whether one is missing is told by the images, how soon is printed alone, by a machine that may be busy)
    g.r.objects.waits = tp_render::objects::SwapWaits { most_s: 60.0, place_s: 60.0 };
    g.r.tree_lod.together_s = 60.0;
    for _ in 0..40 {
        g.slow_image();
    }
    let whole: Vec<(String, Vec<[f64; 3]>)> = g.plants().into_iter().map(|(_, _, n)| (n.clone(), g.cells(&n))).collect();
    let plants = g.cut(g.plants());
    let cells: Vec<Vec<[f64; 3]>> = plants.iter().map(|n| whole.iter().find(|w| w.0 == *n).unwrap().1.clone()).collect();
    let mut told = g.watch(&plants, &cells, 40, "first");
    let missing = told.missing.iter().filter(|m| **m > 0).count();
    println!("{missing} plants the image had nowhere, or in part, for {} images at the most", told.missing.iter().max().unwrap());
    let coarse = told.most.iter().filter(|c| **c > FINE).count();
    let coarsest = told.most.iter().fold(0.0, |a: f64, c| a.max(*c));
    told.opened.sort_by(f64::total_cmp);
    let [first, half, last] = [0, plants.len() / 2, plants.len() - 1].map(|i| told.opened[i]);
    println!("{} plants cut, seen cut {first:.2} s after the blow the first, {half:.2} half of them, {last:.2} the last; {coarse} in large cells, {coarsest:.1} times those wanted at the most", plants.len());

    // (what is left of them, and their pieces where they lie, cut again: drawn as objects already)
    for _ in 0..60 {
        g.image();
    }
    let before: Vec<f64> = plants.iter().map(|n| g.shown(n)).collect();
    let of = |o: &tp_world::VoxelObject| plants.iter().any(|n| o.name.split('#').next() == Some(n)) && o.volume.solid_count > 2000;
    let list = g.w.objects.iter().filter(|(_, o)| of(o)).map(|(i, o)| (i, o.position + o.rotation * (o.volume.dims.as_dvec3() * 0.005), o.name.clone())).collect();
    let again = g.cut(list);
    let second = g.watch(&plants, &[], 40, "second");
    let coarser = second.most.iter().fold(0.0, |a: f64, c| a.max(*c));
    // (the least any image showed of what there was of a plant, and the most of what there was before the blow)
    let (mut least, mut most) = (1.0f64, 0.0f64);
    for (n, b) in before.iter().enumerate().filter(|(_, b)| **b > 5000.0) {
        for s in &second.shown {
            (least, most) = (least.min(s[n].0 / s[n].1), most.max(s[n].0 / b));
        }
    }
    println!("{} objects cut again: {coarser:.1} times the cells wanted at the most, {:.0} % of a plant's cells shown at the least, {:.0} at the most", again.len(), 100.0 * least, 100.0 * most);
    assert!(plants.len() > 60 && again.len() > 20, "{} plants cut, {} objects", plants.len(), again.len());
    assert!(coarsest <= FINE && coarser <= FINE, "{coarse} plants in large cells, {coarsest} times those the eye wants, {coarser} cut again");
    assert!(missing == 0, "{missing} plants missing from an image");
    assert!(last.is_finite(), "one never opens");
    assert!(least > 0.98 && most < 1.02, "a plant cut again is shown once: {least} to {most} of its cells");
}

/// How many pixels of a view may show the farther of two pieces that touch, and how much farther at the most (tenths of a millimetre): a cell.
const TOUCHING: (usize, i64) = (4, 100);

/// The objects a tile's rays look at are told by the nodes of their trees: the image is the one the hierarchy of their boxes gives, nothing of it further than there.
///
/// But for a few pixels where two pieces touch (`TOUCHING`): a smooth surface is met up to a cell before the cell that holds it, the walk of an object
/// stops where the one looked at before was met, and of the two the first looked at is drawn, by the boxes one, by tile the other. Walked a cell further it is right, for 1.6 to 3.3 % of the
/// view's pass under a tree cut in pieces: not taken. An object that a tile missed would be told by what is behind it, unless that is less than a cell away.
#[test]
fn the_objects_told_by_tile_make_the_same_image() {
    let Some(mut g) = Grove::new(640, 360) else { return };
    g.r.options.post.aa_mode = tp_render::post::AaMode::None;
    for _ in 0..20 {
        g.image();
    }
    g.cut(g.plants());
    for _ in 0..600 {
        g.image();
    }
    let up = |v: DVec3, h: f64| v.with_y(g.ground + h);
    let foot = g.foot;
    let views = [
        ("under the pine", up(foot + DVec3::new(1.3, 0.0, 1.7), 1.8), up(foot + DVec3::new(-2.0, 0.0, -3.0), 1.5)),
        ("in its crown", up(foot + DVec3::new(0.4, 0.0, 0.3), 3.0), up(foot + DVec3::new(3.0, 0.0, 1.0), 4.0)),
        ("straight up", up(foot + DVec3::new(0.6, 0.0, 0.2), 0.4), up(foot + DVec3::new(0.7, 0.0, 0.3), 6.0)),
        ("8 m away", up(foot + DVec3::new(6.0, 0.0, 5.5), 1.8), up(foot, 1.5)),
        ("30 m away", up(foot + DVec3::new(-20.0, 0.0, 22.0), 9.0), up(foot, 1.0)),
    ];
    let mut worst = 0;
    for (name, eye, at) in views {
        // How far each pixel's matter is: those where it is further told by tile, then those of them that still are from the same eye a fifth of a millimetre aside, then from the next.
        // (a ray looks into an object from where the tile says it begins, not from the eye: where it grazes a cell's edge, the last bit tells which side it falls. An eye aside, and
        // another ray does; an object the tile had missed would be missed from all of them)
        let mut further: Vec<usize> = Vec::new();
        let (mut lost, mut by) = (String::new(), 0);
        for nudge in 0..6 {
            let aside = DVec3::new(2e-4, -1.3e-4, 0.7e-4) * f64::from(nudge);
            g.cam = Camera::look_at((eye + aside).to_array(), (at + aside).to_array(), 60.0);
            g.r.options.view_mode = 0;
            for _ in 0..if nudge == 0 { 80 } else { 4 } {
                g.image();
            }
            let far = |p: &[u8]| i64::from(p[0]) | i64::from(p[1]) << 8 | i64::from(p[2]) << 16;
            let (seen, told) = g.by_tile_and_not(9);
            // (3 mm: one cell to the next, seen along its face, is as much as the ray's own steps)
            let here: Vec<usize> = (0..640 * 360).filter(|k| far(&seen[1][4 * k..]) > far(&seen[0][4 * k..]) + 30).collect();
            println!("{name}, eye {nudge}: {} pixels further; {:.1} objects a tile, {:.2} of the tiles without", here.len(), told.0, told.1);
            lost = here.iter().take(6).map(|k| format!("({}, {}) {:.4} m, told by tile {:.4}; ", k % 640, k / 640, far(&seen[0][4 * k..]) as f64 / 1e4, far(&seen[1][4 * k..]) as f64 / 1e4)).collect();
            further = if nudge == 0 { here } else { further.into_iter().filter(|k| here.contains(k)).collect() };
            by = further.iter().map(|k| far(&seen[1][4 * k..]) - far(&seen[0][4 * k..])).max().unwrap_or(0);
            if further.is_empty() {
                break;
            }
        }
        if further.len() > TOUCHING.0 || by >= TOUCHING.1 {
            // (what each shows there: the object and how fine, then its normal)
            let shows = [3, 4].map(|mode| g.by_tile_and_not(mode).0.map(|p| further.iter().take(6).map(|k| [p[4 * k], p[4 * k + 1], p[4 * k + 2]]).collect::<Vec<_>>()));
            panic!("{name}: always further at {} pixels, by {:.1} mm at the most, {lost}by the boxes and by tile {shows:?}", further.len(), by as f64 / 10.0);
        }
        println!("{name}: always further at {} pixels, by {:.1} mm at the most", further.len(), by as f64 / 10.0);
        // Which object each pixel shows and how fine, then its normal: a few pixels may be another's, a cell two pieces of a plant share where it was cut, as far for both.
        for mode in [3, 4] {
            let (seen, _) = g.by_tile_and_not(mode);
            let other = seen[0].chunks(4).zip(seen[1].chunks(4)).filter(|(a, b)| a != b).count();
            println!("{name}, view {mode}: {other} pixels differ");
            worst = worst.max(other);
        }
        g.r.options.view_mode = 0;
    }
    assert!(worst <= 23, "{worst} pixels that differ, over one in ten thousand");
}
