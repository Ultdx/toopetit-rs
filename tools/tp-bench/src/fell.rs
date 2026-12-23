//! `tp-bench fell`: what a forest cut again and again leaves awake. Long upright blows through the trees of `test-plants`, each made of boxes as a game makes them
//! (10 cm along, 36 cm thick, 13 m high, a tree at a time, then the ground), then the world left to itself.
//!
//! Told each second: the bodies awake, the bodies there, the pieces at rest, the step's mean and longest. At the end: who is still awake and why, and the pieces
//! at rest that nothing holds.
//!
//! `tp-bench fell [--blows=4] [--every=240] [--seconds=40] [--scene=test-plants] [--at=x,z] [--radius=12] [--list=12] [--beside]` (`cuts_beside`; its steps then a 60th of a second apart, as in a game)

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use glam::DVec3;
use rustc_hash::{FxHashMap, FxHashSet};
use tp_physics::ObjectId;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::supports::RestsOn;
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

use crate::flag_value;

/// A blow: from `a` along `way` over `long` m, its boxes 10 cm along, through each plant it meets, then the soil a metre down.
fn blow(w: &mut VoxelWorld, a: DVec3, way: DVec3, long: f64) -> (usize, u64, f64) {
    const KERF: f64 = 0.36;
    let side = way.cross(DVec3::Y).normalize();
    let half = (side * KERF * 0.5).abs() + (way * 0.05).abs();
    let ground = |w: &VoxelWorld, p: DVec3| w.terrain.ground_height_m(p.x, p.z);
    let steps = (long / 0.1) as usize;
    let boxes: Vec<(DVec3, DVec3)> = (0..steps)
        .map(|i| {
            let p = a + way * (i as f64 * 0.1);
            let y = ground(w, p);
            (DVec3::new(p.x - half.x, y - 0.3, p.z - half.z), DVec3::new(p.x + half.x, y + 13.0, p.z + half.z))
        })
        .collect();
    let t = Instant::now();
    let near: Vec<ObjectId> = w
        .objects
        .iter()
        .filter(|(_, o)| {
            let (lo, hi) = o.world_aabb();
            boxes.iter().any(|(a, b)| lo.cmple(*b).all() && hi.cmpge(*a).all())
        })
        .map(|(id, _)| id)
        .collect();
    let cut = |lo: DVec3, hi: DVec3, targets: Option<Vec<ObjectId>>| Command::ModifyVolume {
        shape: ModifyShape::Box { min: lo.to_array(), max: hi.to_array() },
        op: ModifyOp::Remove,
        material: 0,
        only_materials: None,
        undo: UndoMode::None,
        targets,
    };
    let mut cells = 0;
    let mut met = 0;
    for id in near {
        let mut any = false;
        for (lo, hi) in &boxes {
            let Some(o) = w.objects.get(id) else { break };
            let (a, b) = o.world_aabb();
            if a.cmple(*hi).all() && b.cmpge(*lo).all() {
                if let CommandOutcome::Modify(r) = w.apply_command(cut(*lo, *hi, Some(vec![id]))) {
                    cells += r.cells_changed;
                    any |= r.cells_changed > 0;
                }
            }
        }
        met += usize::from(any);
    }
    for (lo, hi) in &boxes {
        let top = lo.y + 0.3;
        if let CommandOutcome::Modify(r) = w.apply_command(cut(DVec3::new(lo.x, top - 1.0, lo.z), DVec3::new(hi.x, top + 0.2, hi.z), Some(Vec::new()))) {
            cells += r.cells_changed;
        }
    }
    (met, cells, t.elapsed().as_secs_f64() * 1e3)
}

/// What stands of the plants cut, part by part: an object's matter is what its faces join, a part is held by the ground under it, or by a held part of any of those
/// objects at most `NEAR` cells from it (leaves drawn apart from their twig go with it). What is left hangs: `(object, cells, metres over the ground)`.
fn hanging(w: &VoxelWorld) -> (usize, Vec<(ObjectId, u64, f64)>) {
    const NEAR: i32 = 3;
    struct Part {
        of: ObjectId,
        cells: u64,
        low: f64,
        held: bool,
        at: Vec<[i32; 3]>,
    }
    let mut parts: Vec<Part> = Vec::new();
    for (id, o) in w.objects.iter() {
        if o.mode != Mode::Static || !(o.name.contains('#') || o.scatter.is_some_and(|_| o.volume.solid_count > 2000)) {
            continue;
        }
        let v: &tp_voxel::SparseVolume = &o.volume;
        let mut memo = Default::default();
        for nodes in tp_physics::parts::all_parts(v, &mut memo) {
            let cells = tp_physics::parts::part_cells(v, &nodes, &mut memo);
            let (mut low, mut held) = (f64::INFINITY, false);
            // (its places in blocks of `NEAR` + 1 cells of the world)
            let mut at: Vec<[i32; 3]> = Vec::with_capacity(cells.len() / 8);
            for c in &cells {
                let p = o.position + o.rotation * (DVec3::new(f64::from(c[0]) + 0.5, f64::from(c[1]) + 0.5, f64::from(c[2]) + 0.5) * 0.01);
                let over = p.y - w.terrain.ground_height_m(p.x, p.z);
                low = low.min(over);
                held |= over < 0.06;
                at.push((p * 100.0 / f64::from(NEAR + 1)).floor().as_ivec3().to_array());
            }
            at.sort_unstable();
            at.dedup();
            parts.push(Part { of: id, cells: cells.len() as u64, low, held, at });
        }
    }
    let mut blocks: FxHashMap<[i32; 3], Vec<usize>> = FxHashMap::default();
    for (i, p) in parts.iter().enumerate() {
        for b in &p.at {
            blocks.entry(*b).or_default().push(i);
        }
    }
    let mut queue: Vec<usize> = (0..parts.len()).filter(|&i| parts[i].held).collect();
    let mut seen: FxHashSet<usize> = queue.iter().copied().collect();
    while let Some(i) = queue.pop() {
        for b in std::mem::take(&mut parts[i].at) {
            for d in 0..27 {
                let n = [b[0] + d % 3 - 1, b[1] + d / 3 % 3 - 1, b[2] + d / 9 - 1];
                for &j in blocks.get(&n).into_iter().flatten() {
                    if seen.insert(j) {
                        parts[j].held = true;
                        queue.push(j);
                    }
                }
            }
        }
    }
    let n = parts.len();
    let mut out: Vec<_> = parts.into_iter().filter(|p| !p.held).map(|p| (p.of, p.cells, p.low)).collect();
    out.sort_by_key(|p| std::cmp::Reverse(p.1));
    (n, out)
}

fn why(w: &VoxelWorld, id: ObjectId) -> String {
    let o = &w.objects[id];
    let Some(h) = o.body else { return "no body".into() };
    let on = w.physics.contacts.enabled_count.get(&h).copied().unwrap_or(0);
    let v = w.physics.body_pose(h).map_or(0.0, |p| p.2.length());
    let on = w.physics.contacts.last.get(&h).map_or(String::new(), |l| {
        let of = |c: &tp_physics::voxel_contacts::ContactSample| format!("{:.2}{}", c.normal.y, c.object.map_or("t".into(), |x| w.objects.get(x).map_or("gone".into(), |x| format!("{:?}", x.mode))));
        format!("{on}, normals up at step {} of {}: {}", l.tick, w.tick, l.samples.iter().take(6).map(of).collect::<Vec<_>>().join(" "))
    });
    format!(
        "{:<44} {:>9} cells, {:?} freed {:?} felled {} broken {} fragment {}, {:.3} m/s, {} static contacts, touches a body {}, damped {}, tried {:?}, {:.1} m over the ground",
        o.name,
        o.volume.solid_count,
        o.mode,
        o.freed,
        o.felled,
        o.broken_of.is_some(),
        o.fragment,
        v,
        on,
        w.physics.has_body_contact(h),
        o.damped.is_some(),
        o.rest_tried,
        o.world_aabb().0.y - w.terrain.ground_height_m(o.position.x, o.position.z),
    )
}

pub fn run(args: &[String]) -> ExitCode {
    let dir = flag_value(args, "scenes-dir").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
    let number = |name: &str, d: usize| flag_value(args, name).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (blows, every, seconds, list) = (number("blows", 4), number("every", 240), number("seconds", 40), number("list", 12));
    let scene = match load_scene(flag_value(args, "scene").unwrap_or("test-plants"), &FsAssetSource::new(&dir)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("fell: {e}");
            return ExitCode::FAILURE;
        }
    };
    let c = scene.description.camera.as_ref().expect("a scene with a camera");
    let mut w = VoxelWorld::from_loaded_scene(&scene);
    w.cuts_beside = args.iter().any(|a| a == "--beside");
    (w.blast_loose, w.granular_flow, w.terrain.snow_on_edits) = (0.1, true, true);
    let at = flag_value(args, "at").map_or(DVec3::from_array(c.target), |s| {
        let v: Vec<f64> = s.split(',').filter_map(|v| v.parse().ok()).collect();
        if v.len() == 2 { DVec3::new(v[0], 0.0, v[1]) } else { DVec3::from_array(c.target) }
    });
    w.terrain.stream_radius = flag_value(args, "radius").and_then(|s| s.parse().ok()).unwrap_or(12.0);
    crate::dig::warm(&mut w, at);
    tell(&w, 3);
    println!("{} objects, {} columns there", w.objects.len(), w.terrain.columns.len());
    // (the trees that stand there, the nearest first: a blow through each, on toward the next)
    let mut trees: Vec<(f64, DVec3, u64)> = w
        .objects
        .values()
        .filter(|o| o.scatter.is_some() && o.volume.solid_count > 60_000)
        .map(|o| {
            let (lo, hi) = o.world_aabb();
            let p = DVec3::new((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5);
            ((p.x - at.x).hypot(p.z - at.z), p, o.volume.solid_count)
        })
        .collect();
    trees.sort_by(|a, b| a.0.total_cmp(&b.0));
    println!("{} trees: {:?}", trees.len(), trees.iter().take(8).map(|t| (t.0.round(), t.2)).collect::<Vec<_>>());
    let mut sum = (0.0, 0.0f64);
    let mut parts = String::new();
    println!("   s  awake  bodies   boxes  at rest  objects  grains  step mean / longest ms, and what made it");
    for f in 0..blows * every + seconds * 60 {
        if f % every == 0 && f / every < blows {
            let k = f / every;
            let (Some(&(_, p, _)), next) = (trees.get(k % trees.len().max(1)), trees.get((k + 1) % trees.len().max(1))) else { break };
            let way = next.map_or(DVec3::X, |n| DVec3::new(n.1.x - p.x, 0.0, n.1.z - p.z)).try_normalize().unwrap_or(DVec3::X);
            let (met, cells, ms) = blow(&mut w, p - way * 7.0, way, 18.0);
            println!("blow {k}: {met} plants cut, {cells} cells, {ms:.0} ms of commands");
        }
        let begun = Instant::now();
        w.step(FIXED_DT);
        if w.cuts_beside {
            std::thread::sleep(std::time::Duration::from_secs_f64((FIXED_DT - begun.elapsed().as_secs_f64()).max(0.0)));
        }
        let _ = (w.take_terrain_edits(), w.take_effects());
        if w.stats.step_ms > sum.1 {
            let (s, p) = (&w.stats, &w.stats.physics);
            parts = format!("stream {:.1} (statics {:.1}) contacts {:.1} rapier {:.1} grains {:.1} cuts {:.1}", s.stream_ms, s.statics_ms, p.contacts_ms, p.rapier_ms, s.granular_ms, s.cuts_ms);
        }
        (sum.0, sum.1) = (sum.0 + w.stats.step_ms, sum.1.max(w.stats.step_ms));
        if f % 60 == 59 {
            let bodies = w.objects.values().filter(|o| o.mode == Mode::Rigid).count();
            let rest = w.objects.values().filter(|o| o.mode == Mode::Static && o.name.contains('#')).count();
            let grains = w.granular.grains.len();
            if f % every == 179 {
                tell(&w, 3);
            }
            let boxes: usize = w.objects.values().filter(|o| o.mode == Mode::Rigid).filter_map(|o| w.physics.bodies.get(o.body?)).map(|b| b.colliders().len()).sum();
            println!("{:>4} {:>6} {:>7} {boxes:>7} {:>8} {:>8} {:>7} {:>9.2} / {:<6.1} {parts}", f / 60 + 1, w.stats.physics.awake_bodies, bodies, rest, w.objects.len(), grains, sum.0 / 60.0, sum.1);
            sum = (0.0, 0.0);
        }
    }
    let mut awake: Vec<ObjectId> = w
        .objects
        .iter()
        .filter(|(_, o)| o.body.and_then(|h| w.physics.body_pose(h)).is_some_and(|p| !p.4) && o.mode == Mode::Rigid)
        .map(|(id, _)| id)
        .collect();
    awake.sort_by_key(|&id| std::cmp::Reverse(w.objects[id].volume.solid_count));
    println!("still awake: {}", awake.len());
    for &id in awake.iter().take(list) {
        println!("  {}", why(&w, id));
    }
    tell(&w, list);
    ExitCode::SUCCESS
}

fn tell(w: &VoxelWorld, list: usize) {
    let (n, up) = hanging(w);
    println!("  {n} parts stand, {} hang: {} cells", up.len(), up.iter().map(|p| p.1).sum::<u64>());
    for (id, cells, d) in up.iter().take(list) {
        let o = &w.objects[*id];
        println!("    {cells:>8} cells {d:.2} m over the ground, of {:<40} {:?}, rests on {:?}", o.name, o.mode, o.rests_on.map(|r| matches!(r, RestsOn::Terrain)));
    }
}
