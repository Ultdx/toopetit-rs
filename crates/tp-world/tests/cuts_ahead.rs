//! A blow prepared before it lands (`VoxelWorld::prepare_cuts`) leaves the world a blow that was not leaves: to the bit, at the same step, whatever happens between.

use std::path::Path;

use glam::DVec3;
use tp_physics::ObjectId;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::commands::{ModifyOp, ModifyShape};
use tp_world::{Command, FIXED_DT, Mode, UndoMode, VoxelObject, VoxelWorld};

fn grove() -> Option<VoxelWorld> {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("scenes not found: skipped");
        return None;
    }
    let loaded = load_scene("test-plants", &FsAssetSource::new(scenes_dir)).unwrap();
    let at = DVec3::from_array(loaded.description.camera.as_ref().unwrap().target);
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    (w.focus, w.least_piece) = (at, 500);
    // (as many falling pieces as there are: past a world's budget of them, one more is grains, or takes the place of one at rest, which depends on the step it is cut in)
    w.fractures.settings.budget = 1000;
    for _ in 0..40 {
        w.step(FIXED_DT);
    }
    Some(w)
}

/// A slab 36 cm thick and 4 m long through the grove's largest tree near the middle and all it meets on its way, 20 cm at a time, each plant's in a row; or that tree
/// alone.
fn blow(w: &VoxelWorld, alone: bool) -> Vec<Command> {
    let trees = w.objects.iter().filter(|(_, o)| o.scatter.is_some() && o.mode == Mode::Static);
    let (largest, tree) = trees.max_by_key(|(id, o)| (o.volume.solid_count, std::cmp::Reverse(*id))).expect("a tree");
    let (lo, hi) = tree.world_aabb();
    let at = DVec3::new((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5);
    let boxes: Vec<(DVec3, DVec3)> = (0..20)
        .map(|i| at + DVec3::new(-2.0 + 0.2 * f64::from(i), 0.0, 0.0))
        .map(|p| (p - DVec3::new(0.0, 0.3, 0.18), p + DVec3::new(0.2, 13.0, 0.18)))
        .collect();
    let mut out = Vec::new();
    for (id, o) in w.objects.iter().filter(|o| !alone || o.0 == largest) {
        let (lo, hi) = o.world_aabb();
        for (a, b) in boxes.iter().filter(|(a, b)| lo.cmple(*b).all() && hi.cmpge(*a).all()) {
            let shape = ModifyShape::Box { min: a.to_array(), max: b.to_array() };
            out.push(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets: Some(vec![id]) });
        }
    }
    out
}

/// The cells of an object, whatever the order its bricks are kept in.
fn cells_of(o: &VoxelObject) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let hash = |k: [u32; 3], cells: &[u8]| {
        let mut h = DefaultHasher::new();
        (k, cells).hash(&mut h);
        h.finish()
    };
    let bricks = o.volume.bricks.iter().map(|(k, b)| hash(k.coords(), &b.cells[..]));
    bricks.chain(o.volume.uniform.iter().filter(|u| *u.1 != 0).map(|(k, m)| hash(k.coords(), &[*m]))).fold(0, u64::wrapping_add)
}

/// Every object as it is: its name, its mode, its cells, how many times it changed (what the network and a save go by), where it is and how it moves, its mass.
fn told(w: &VoxelWorld) -> Vec<String> {
    let of = |o: &VoxelObject| {
        let (v, cells) = (&o.volume, cells_of(o));
        let changed = (o.revision, v.revision, v.dirty.len());
        format!("{} {:?} {} {cells:x} {changed:?} {:?} {:?} {:?} {:?} {}", o.name, o.mode, v.solid_count, o.position, o.rotation, o.velocity, o.angular_velocity, o.mass)
    };
    let mut all: Vec<String> = w.objects.values().map(of).collect();
    all.sort();
    all
}

/// The cells left of each plant and of its pieces.
fn matter(w: &VoxelWorld) -> std::collections::BTreeMap<String, Vec<u64>> {
    let mut all = std::collections::BTreeMap::<String, Vec<u64>>::new();
    for o in w.objects.values() {
        all.entry(o.name.split('#').next().unwrap().to_string()).or_default().push(o.volume.solid_count);
    }
    all.values_mut().for_each(|v| v.sort());
    all
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Before {
    Nothing,
    Prepared,
    /// Prepared, then a cell of the tree cut before the blow.
    Changed,
    /// The same without its preparation.
    ChangedAlone,
    /// Prepared, and only half of the blow's commands come.
    Half,
    HalfAlone,
}

/// (One tree alone: it is shared out in the step of the blow, prepared or not.)
#[test]
fn a_blow_prepared_leaves_what_it_leaves_unprepared() {
    let run = |before: Before| -> Option<(Vec<String>, Vec<String>, [u64; 2])> {
        let mut w = grove()?;
        let mut asked = blow(&w, true);
        assert!(asked.len() > 8, "{} commands", asked.len());
        // (what it stands on read before it is cut in each of them, as preparing does)
        for c in &asked {
            let Command::ModifyVolume { targets: Some(t), .. } = c else { unreachable!() };
            w.anchors_of(t[0]);
        }
        if matches!(before, Before::Prepared | Before::Changed | Before::Half) {
            w.prepare_cuts(&asked, 5.0);
        }
        for _ in 0..70 {
            if before == Before::Prepared || before == Before::Changed || before == Before::Half {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            w.step(FIXED_DT);
        }
        if matches!(before, Before::Changed | Before::ChangedAlone) {
            let Command::ModifyVolume { targets: Some(t), .. } = &asked[0] else { unreachable!() };
            let id: ObjectId = t[0];
            let o = &w.objects[id];
            let cell = o.volume.bricks.keys().map(|k| k.coords()).min().expect("matter");
            let v = &o.volume;
            let c = (0..4096).map(|i| glam::IVec3::new(i & 15, i >> 4 & 15, i >> 8) + glam::IVec3::from_array(cell.map(|c| c as i32 * 16)));
            let c = c.into_iter().find(|c| v.get(c.x, c.y, c.z) != 0).expect("a cell");
            assert_eq!(w.cut_cells(id, &[c]), 1);
        }
        if matches!(before, Before::Half | Before::HalfAlone) {
            asked.truncate(asked.len() / 2);
        }
        for c in asked {
            w.apply_command(c);
        }
        w.step(FIXED_DT);
        let at_once = told(&w);
        for _ in 0..90 {
            w.step(FIXED_DT);
        }
        println!("{before:?}: {} objects a step later, {} bodies; {:?} commands ready and missed; the step's sharing {:.1} ms, {:.1?}", at_once.len(), w.objects.values().filter(|o| o.mode == Mode::Rigid).count(), w.stats.cuts_ahead, w.stats.cuts_ms, w.stats.cuts_parts);
        Some((at_once, told(&w), w.stats.cuts_ahead))
    };
    let Some(plain) = run(Before::Nothing) else { return };
    assert!(plain.0.iter().any(|o| o.contains(" Rigid ")), "something fell");
    let ready = run(Before::Prepared).unwrap();
    assert!(ready.2[0] > 8 && ready.2[1] == 0, "every command was ready: {:?}", ready.2);
    assert_eq!((&ready.0, &ready.1), (&plain.0, &plain.1));
    let (changed, alone) = (run(Before::Changed).unwrap(), run(Before::ChangedAlone).unwrap());
    assert_eq!(changed.2, [0, 1], "changed since, it is worked out again, its first command told so");
    assert_eq!((&changed.0, &changed.1), (&alone.0, &alone.1));
    let (half, alone) = (run(Before::Half).unwrap(), run(Before::HalfAlone).unwrap());
    assert_eq!((&half.0, &half.1), (&alone.0, &alone.1));
}

/// A blow through more than a step shares out: prepared, all of it falls in its step; not prepared, a few steps later. The pieces are the same.
#[test]
fn a_large_blow_prepared_falls_in_its_step_in_the_same_pieces() {
    let run = |ahead: bool| {
        let mut w = grove()?;
        let asked = blow(&w, false);
        if ahead {
            w.prepare_cuts(&asked, 5.0);
            std::thread::sleep(std::time::Duration::from_millis(1500));
        }
        for c in asked {
            w.apply_command(c);
        }
        w.step(FIXED_DT);
        let at_once = matter(&w);
        let ms = w.stats.cuts_ms;
        for _ in 0..12 {
            w.step(FIXED_DT);
        }
        println!("prepared {ahead}: {} pieces in the step ({ms:.1} ms), {} twelve steps later", at_once.values().map(Vec::len).sum::<usize>(), w.objects.len());
        Some((at_once, matter(&w)))
    };
    let (Some(ready), Some(plain)) = (run(true), run(false)) else { return };
    assert_eq!(ready.0, plain.1, "in the step of the blow, what it is without");
    assert_eq!(ready.1, plain.1);
}
