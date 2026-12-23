//! What a player sees go wrong and must not: an edit taken back far from where it was made, a block made again, a tree taken out that grows again, a pane gone through
//! whole, a great fall of matter one goes through, a thing held twice as hard as it is told.

use std::path::Path;

use glam::{DQuat, DVec3};
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::{Palette, SparseVolume};
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

fn scene(id: &str, at: DVec3) -> Option<VoxelWorld> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("scenes not found: skipped");
        return None;
    }
    let mut w = VoxelWorld::from_loaded_scene(&load_scene(id, &FsAssetSource::new(dir)).unwrap());
    go(&mut w, at);
    Some(w)
}

/// The player at `at`, its columns loaded and what stands on them, those it left gone.
fn go(w: &mut VoxelWorld, at: DVec3) {
    let far: Vec<(i32, i32)> = {
        let here = w.terrain.col_coords(at.x, at.z);
        w.terrain.columns.keys().copied().filter(|k| (k.0 - here.0).abs().max((k.1 - here.1).abs()) > 20).collect()
    };
    for k in far {
        w.terrain.unload_column(k);
    }
    w.focus = at;
    w.terrain.preload_around(at, 0, 200);
    for _ in 0..90 {
        w.step(FIXED_DT);
    }
}

const FOREST: DVec3 = DVec3::new(137.96, 31.61, 162.45);

fn ball(center: DVec3, radius_m: f64, op: ModifyOp, material: u8) -> Command {
    Command::ModifyVolume { shape: ModifyShape::Sphere { center: center.to_array(), radius_m }, op, material, only_materials: None, undo: UndoMode::Strict, targets: None }
}

/// The matter of the terrain in a ball of 60 cm about `at`, its columns loaded.
fn matter(w: &mut VoxelWorld, at: DVec3) -> Vec<u8> {
    let (a, b) = (w.terrain.col_coords(at.x - 0.6, at.z - 0.6), w.terrain.col_coords(at.x + 0.6, at.z + 0.6));
    let keys: Vec<_> = (a.0..=b.0).flat_map(|x| (a.1..=b.1).map(move |z| (x, z))).collect();
    w.terrain.ensure_columns(&keys, w.tick);
    let cell = |i: i32| f64::from(i) * 0.03 - 0.6;
    let read = |p: DVec3| {
        let c = &w.terrain.columns[&w.terrain.col_coords(p.x, p.z)];
        let l = ((p - c.world_origin()) * 100.0).floor().as_ivec3();
        c.volume.get(l.x, l.y, l.z)
    };
    (0..41 * 41 * 41).map(|i| read(at + DVec3::new(cell(i % 41), cell(i / 41 % 41), cell(i / 1681)))).collect()
}

#[test]
fn an_edit_is_taken_back_and_made_again_far_from_it() {
    let Some(mut w) = scene("test-forest", FOREST) else { return };
    let ground = |w: &VoxelWorld, d: f64| DVec3::new(FOREST.x + d, w.terrain.ground_height_m(FOREST.x + d, FOREST.z), FOREST.z);
    let (dug, built) = (ground(&w, 0.0), ground(&w, 3.0) + DVec3::Y * 0.2);
    let stone = w.palette.material_index("stone").unwrap();
    for (at, op) in [(dug, ModifyOp::Remove), (built, ModifyOp::Add)] {
        let before = matter(&mut w, at);
        w.apply_command(ball(at, 0.5, op, stone));
        let after = matter(&mut w, at);
        assert_ne!(before, after);
        go(&mut w, at + DVec3::new(90.0, 0.0, 0.0));
        let key = w.terrain.col_coords(at.x, at.z);
        assert!(!w.terrain.columns.contains_key(&key), "its column left");
        assert!(matches!(w.apply_command(Command::Undo { mode: UndoMode::Live }), CommandOutcome::Undone(_)));
        assert!(matter(&mut w, at) == before, "{op:?} taken back");
        w.terrain.unload_column(key);
        assert!(matches!(w.apply_command(Command::Redo), CommandOutcome::Redone(_)));
        assert!(matter(&mut w, at) == after, "{op:?} made again");
        go(&mut w, at);
        assert!(matter(&mut w, at) == after, "{op:?}, come back to it");
        assert_eq!(w.static_view_problem(), None);
    }
}

#[test]
fn a_block_taken_back_is_made_again() {
    for mode in [Mode::Static, Mode::Rigid] {
        let mut w = VoxelWorld::new_empty(Palette::new());
        let wood = w.palette.material_index("wood").unwrap();
        w.apply_command(Command::AddBlock { name: "crate".into(), origin: DVec3::Y * 2.0, rotation: DQuat::IDENTITY, dims_cm: [30, 20, 30], material: wood, mode, undo: UndoMode::Strict });
        let there = |w: &VoxelWorld| w.objects.values().filter(|o| o.name == "crate").map(|o| (o.volume.solid_count, o.mode, o.body.is_some())).collect::<Vec<_>>();
        let made = there(&w);
        assert_eq!(made, [(18_000, mode, mode == Mode::Rigid)]);
        for _ in 0..2 {
            assert!(matches!(w.apply_command(Command::Undo { mode: UndoMode::Strict }), CommandOutcome::Undone(_)));
            assert!(there(&w).is_empty());
            assert!(matches!(w.apply_command(Command::Redo), CommandOutcome::Redone(_)));
            assert_eq!(there(&w), made);
        }
    }
}

#[test]
fn a_tree_taken_out_does_not_grow_again() {
    let Some(mut w) = scene("test-forest", FOREST) else { return };
    let mut trees: Vec<String> = w.objects.values().filter(|o| o.scatter.is_some_and(|s| s.intact(o))).map(|o| o.name.clone()).collect();
    trees.sort();
    let named = |w: &VoxelWorld, name: &str| w.objects.values().filter(|o| o.name == name).count();
    for (k, name) in trees.into_iter().take(2).enumerate() {
        // (as it came back with its column, the second time)
        let id = w.objects.iter().find(|(_, o)| o.name == name).unwrap().0;
        w.apply_command(Command::RemoveObject { object: id, undo: UndoMode::Strict });
        assert_eq!(w.take_gone_scatter().iter().map(|g| g.0.clone()).collect::<Vec<_>>(), [name.clone()], "told to the picture");
        go(&mut w, FOREST + DVec3::X * 90.0);
        go(&mut w, FOREST);
        assert_eq!(named(&w, &name), 0, "{name} grew again");
        if k == 1 {
            assert!(matches!(w.apply_command(Command::Undo { mode: UndoMode::Strict }), CommandOutcome::Undone(_)));
            assert_eq!(named(&w, &name), 1);
            let back = w.objects.values().find(|o| o.name == name).unwrap();
            assert!(!back.scatter.is_some_and(|s| s.intact(back)), "drawn as an object of its own: the terrain has it no more");
            go(&mut w, FOREST + DVec3::X * 90.0);
            go(&mut w, FOREST);
            assert_eq!(named(&w, &name), 1, "{name} there once");
        }
    }
}

/// A ball of `material`, 10 cm in radius, thrown at `speed` along x at a wall of `of`, `thick` cm, 1.5 m a side: where it ends (m past the wall), the wall's cells gone.
fn throw(of: &str, thick: i32, speed: f64, density: f64) -> (f64, u64) {
    let mut w = VoxelWorld::new_empty(Palette::new());
    let [wall, iron] = [of, "steel"].map(|m| w.palette.material_index(m).expect(m));
    let mut v = SparseVolume::new([thick, 150, 150].into());
    (0..thick * 150 * 150).for_each(|i| v.set(i % thick, i / thick % 150, i / thick / 150, wall));
    let whole = v.solid_count;
    let pane = w.add_object("wall", Mode::Static, v, DVec3::new(0.0, 1.0, -0.75), DQuat::IDENTITY);
    let mut v = SparseVolume::new([20, 20, 20].into());
    for i in 0..8000 {
        let c = [i % 20, i / 20 % 20, i / 400];
        if c.iter().map(|c| (2 * c - 19i32).pow(2)).sum::<i32>() <= 400 {
            v.set(c[0], c[1], c[2], iron);
        }
    }
    let stone = w.add_object("stone", Mode::Rigid, v, DVec3::new(-0.5, 1.7, -0.1), DQuat::IDENTITY);
    w.objects[stone].density_scale = density;
    w.rebuild_body(stone);
    w.refresh_statics();
    w.apply_command(Command::SetVelocity { object: stone, linear: DVec3::X * speed, angular: None });
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    (w.objects[stone].position.x, whole - w.objects.get(pane).map_or(0, |o| o.volume.solid_count))
}

#[test]
fn what_goes_through_a_pane_breaks_it() {
    let (past, gone) = throw("glass", 1, 8.0, 0.1);
    println!("glass: the stone {past:.2} m past it, {gone} cells gone");
    assert!(past > 0.3 && gone > 200, "through it, and it broke");
    let (past, gone) = throw("glass", 1, 1.0, 0.1);
    println!("glass, slowly: {past:.2} m, {gone} cells gone");
    assert!(past < 0.0 && gone == 0, "held by it");
    let (past, gone) = throw("wood", 2, 20.0, 1.0);
    println!("a board: the stone {past:.2} m past it, {gone} cells gone");
    assert!(past > 0.3 && gone > 200);
    let (past, gone) = throw("wood", 60, 20.0, 1.0);
    println!("a beam of 60 cm: {past:.2} m, {gone} cells gone");
    assert!(past < 0.0 && gone == 0);
}

#[test]
fn a_hand_pulls_no_harder_than_it_is_told() {
    let mut w = VoxelWorld::new_empty(Palette::new());
    let wood = w.palette.material_index("wood").unwrap();
    let mut v = SparseVolume::new([40, 40, 40].into());
    (0..64_000).for_each(|i| v.set(i % 40, i / 40 % 40, i / 1600, wood));
    let id = w.add_object("crate", Mode::Rigid, v, DVec3::Y * 50.0, DQuat::IDENTITY);
    let mass = w.physics.bodies[w.objects[id].body.unwrap()].mass() as f64;
    // (three quarters of its weight: it falls, at a quarter of its pace)
    w.apply_command(Command::GrabStart { object: id, local_point: DVec3::splat(0.2), target: DVec3::Y * 60.0, max_force: 0.75 * 9.81 * mass });
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    let v = w.objects[id].velocity.y;
    assert!((v + 0.25 * 9.81 * 0.5).abs() < 0.2, "{v} m/s after half a second");
}
