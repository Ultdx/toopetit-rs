//! Player constructions (`create-structure/v1`, the oracle's `structures.test.mjs`): an empty regional object made and refused as the
//! oracle's transaction makes and refuses it, built by `modify-volume/v1` with its id in `targets` (never the terrain), its far corner
//! past 2³¹ cells, undone and redone; cut in two halves of millions of cells, its island search stops at its limit and nothing detaches.

use std::time::Instant;

use glam::{DQuat, DVec3};
use tp_physics::ObjectId;
use tp_voxel::Palette;
use tp_world::{Command, CommandOutcome, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

fn world() -> VoxelWorld {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.preload_around(DVec3::ZERO, 0, 64);
    w
}

fn create(w: &mut VoxelWorld, id: Option<&str>, dims: [i32; 3], rotation: DQuat) -> CommandOutcome {
    let stone = w.palette.material_index("stone").unwrap();
    w.apply_command(Command::CreateStructure {
        id: id.map(String::from),
        name: None,
        position: DVec3::ZERO,
        rotation,
        dims,
        material: stone,
    })
}

/// A box of `center` ± `half` (m) added to (`m` Some) or removed from object `id` only.
fn build(w: &mut VoxelWorld, id: ObjectId, center: [f64; 3], half: [f64; 3], m: Option<u8>) -> CommandOutcome {
    let c = DVec3::from_array(center);
    let h = DVec3::from_array(half);
    w.apply_command(Command::ModifyVolume {
        shape: ModifyShape::Box { min: (c - h).to_array(), max: (c + h).to_array() },
        op: if m.is_some() { ModifyOp::Add } else { ModifyOp::Remove },
        material: m.unwrap_or(0),
        only_materials: None,
        undo: UndoMode::Strict,
        targets: Some(vec![id]),
    })
}

fn get(w: &VoxelWorld, id: ObjectId, x: i32, y: i32, z: i32) -> u8 {
    w.objects[id].regional.as_deref().unwrap().regional.peek(&w.objects[id].volume, x, y, z)
}

#[test]
fn a_structure_is_made_built_and_undone_by_transactions() {
    let mut w = world();
    let tower = match create(&mut w, Some("tower"), [16384, 4096, 16384], DQuat::IDENTITY) {
        CommandOutcome::Spawned(id) => id,
        o => panic!("{o:?}"),
    };
    let o = &w.objects[tower];
    let part = o.regional.as_deref().unwrap();
    assert!(part.construction && part.regional.edited.is_empty() && o.label.as_deref() == Some("Construction"));
    assert!(matches!(create(&mut w, Some("tower"), [64, 64, 64], DQuat::IDENTITY), CommandOutcome::Refused(e) if e.contains("taken")));
    assert!(matches!(create(&mut w, None, [20000, 64, 64], DQuat::IDENTITY), CommandOutcome::Refused(e) if e.contains("16384")));
    assert!(matches!(create(&mut w, None, [64, 64, 64], DQuat::from_xyzw(0.0, 0.0, 0.0, 2.0)), CommandOutcome::Refused(e) if e.contains("rotation")));
    let unnamed = match create(&mut w, None, [64, 64, 64], DQuat::IDENTITY) {
        CommandOutcome::Spawned(id) => id,
        o => panic!("{o:?}"),
    };
    assert_eq!(w.objects[unnamed].name, "structure-1");
    assert!(matches!(w.apply_command(Command::ModifyVolume {
        shape: ModifyShape::Box { min: [0.0; 3], max: [1.0; 3] },
        op: ModifyOp::Add,
        material: 1,
        only_materials: None,
        undo: UndoMode::None,
        targets: Some(vec![tower, ObjectId::default()]),
    }), CommandOutcome::Refused(_)));

    // A wall near the origin and a block at the far corner (its cells past 2³¹), the terrain under them never written.
    let wood = w.palette.material_index("wood").unwrap();
    let wall = build(&mut w, tower, [1.0, 0.5, 0.1], [1.0, 0.5, 0.1], Some(wood));
    let CommandOutcome::Modify(wall) = wall else { panic!("{wall:?}") };
    eprintln!("the wall: {} cells", wall.cells_changed);
    assert!(wall.cells_changed >= 200 * 100 * 20 && wall.columns_touched == 0, "{wall:?}");
    let far = build(&mut w, tower, [163.8, 40.9, 163.8], [0.04, 0.04, 0.04], Some(wood));
    let CommandOutcome::Modify(far) = far else { panic!("{far:?}") };
    assert!(far.cells_changed >= 8 * 8 * 8, "{far:?}");
    assert_eq!(get(&w, tower, 16380, 4090, 16380), wood);
    w.step(1.0 / 60.0);
    assert!(w.objects[tower].regional.as_deref().unwrap().regional.edited.len() > 100, "its bricks edited, the truth");
    w.apply_command(Command::Undo { mode: UndoMode::Strict });
    assert_eq!(get(&w, tower, 16380, 4090, 16380), 0, "undone");
    w.apply_command(Command::Redo);
    assert_eq!(get(&w, tower, 16380, 4090, 16380), wood, "redone");
}

#[test]
fn a_structure_cut_in_two_large_halves_detaches_nothing() {
    let mut w = world();
    let slab = match create(&mut w, Some("slab"), [1024, 256, 1024], DQuat::IDENTITY) {
        CommandOutcome::Spawned(id) => id,
        o => panic!("{o:?}"),
    };
    let stone = w.palette.material_index("stone").unwrap();
    build(&mut w, slab, [3.0, 0.5, 3.0], [3.0, 0.5, 0.5], Some(stone));
    w.step(1.0 / 60.0);
    let before = w.objects.len();
    let t = Instant::now();
    let cut = build(&mut w, slab, [3.0, 0.5, 3.0], [0.02, 0.6, 0.6], None);
    let CommandOutcome::Modify(cut) = cut else { panic!("{cut:?}") };
    assert!(cut.cells_changed > 0);
    w.step(1.0 / 60.0);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let part = w.objects[slab].regional.as_deref().unwrap();
    eprintln!("the cut: {} cells, islands {:?}, {ms:.0} ms", cut.cells_changed, part.islands);
    assert_eq!(part.islands, [1, 1, 0, 0], "one search, stopped at its limit, nothing cut off");
    assert_eq!(w.objects.len(), before, "nothing detaches");
    assert!(ms < 5000.0, "{ms:.0} ms");
}

/// A construction saved per 64³ block in a store and read back into another world (the oracle's "saved … per 64³ block in a
/// store"): only its records, the blocks written once until edited again, the same cells read back, drawn as edits.
#[test]
fn a_structure_is_saved_per_block_and_read_back() {
    use tp_world::{ChunkStore, MemoryStore};
    let mut w = world();
    let house = match create(&mut w, Some("house"), [2048, 1024, 2048], DQuat::IDENTITY) {
        CommandOutcome::Spawned(id) => id,
        o => panic!("{o:?}"),
    };
    let wood = w.palette.material_index("wood").unwrap();
    build(&mut w, house, [3.0, 1.0, 3.0], [1.2, 0.8, 0.05], Some(wood));
    build(&mut w, house, [3.0, 1.0, 3.0], [0.3, 0.5, 0.2], None);
    let probe = |w: &VoxelWorld, id: ObjectId| -> Vec<u8> {
        (0..5).map(|k| get(w, id, 200 + k * 30, 30 + k * 20, 300)).collect()
    };
    let mut store = MemoryStore::default();
    let n = w.save_regional(&mut store, "scene");
    let keys = store.chunk_keys("scene");
    assert!(n > 1 && keys.len() == n && keys.iter().all(|k| k.starts_with("obj:house:")), "{keys:?}");
    assert!(w.objects[house].regional.as_deref().unwrap().regional.dirty_blocks.is_empty());
    assert_eq!(w.save_regional(&mut store, "scene"), 0, "nothing written again");

    let mut again = world();
    let back = match create(&mut again, Some("house"), [2048, 1024, 2048], DQuat::IDENTITY) {
        CommandOutcome::Spawned(id) => id,
        o => panic!("{o:?}"),
    };
    assert_eq!(again.load_regional(&store, "scene"), n);
    assert_eq!(probe(&again, back), probe(&w, house));
    assert!(probe(&again, back).iter().any(|&m| m == wood) && probe(&again, back).contains(&0));
    let drawn: usize = again.take_regional_edits().iter().map(|(_, k)| k.len()).sum();
    assert!(drawn > 0, "drawn as edits");
    assert_eq!(again.save_regional(&mut store, "scene"), 0, "read back, not written again");
}

/// What hangs in a regional object by matter that burns away falls (the fire's cuts go to its bounded island pass, `fire_islands` then
/// `split_regional`): a stone block under a stone frame by a cloth link; the frame stays, no stone lost.
#[test]
fn what_hangs_in_a_construction_by_what_burns_away_falls() {
    let mut w = world();
    w.terrain.flat_ground = false;
    let frame = match create(&mut w, Some("frame"), [128, 128, 64], DQuat::IDENTITY) {
        CommandOutcome::Spawned(id) => id,
        o => panic!("{o:?}"),
    };
    let (stone, cloth) = (w.palette.material_index("stone").unwrap(), w.palette.material_index("cloth").unwrap());
    // (by bricks of 16 cm: a post, a beam over it, a cloth link under the beam's end, the block under the link)
    let mut brick = |x: f64, y: f64, n: [f64; 2], m: u8| {
        let (lo, hi) = (DVec3::new(x, y, 0.0) * 0.16, DVec3::new(x + n[0], y + n[1], 1.0) * 0.16);
        let c = (lo + hi) * 0.5;
        build(&mut w, frame, c.to_array(), ((hi - lo) * 0.5).to_array(), Some(m));
    };
    brick(0.0, 0.0, [1.0, 5.0], stone);
    brick(1.0, 4.0, [4.0, 1.0], stone);
    brick(4.0, 3.0, [1.0, 1.0], cloth);
    brick(4.0, 2.0, [1.0, 1.0], stone);
    let block = (4 * 16 + 8, 2 * 16 + 8, 8);
    assert_eq!(get(&w, frame, block.0, block.1, block.2), stone);
    let solid = w.objects[frame].volume.solid_count;
    w.apply_command(Command::Ignite { center: DVec3::new(4.5, 3.5, 0.5) * 0.16, radius_m: 0.06 });
    assert!(!w.fire.is_empty(), "the link burns");
    for _ in 0..900 {
        w.step(1.0 / 60.0);
    }
    let o = &w.objects[frame];
    eprintln!("the frame: {} cells of {solid}, islands {:?}, {} objects", o.volume.solid_count, o.regional.as_deref().unwrap().islands, w.objects.len());
    assert!(w.fire.is_empty(), "burnt out");
    assert_eq!(get(&w, frame, 4 * 16 + 8, 3 * 16 + 8, 8), 0, "the link gone");
    assert_eq!(get(&w, frame, block.0, block.1, block.2), 0, "the block left in the air");
    assert_eq!(get(&w, frame, 8, 8, 8), stone, "the frame stays");
}

/// A blast in a construction of a matter that does not break into blocks carves its crater there (the oracle's `damageJob`), no pieces; in
/// one of stone it breaks it into blocks (`matterNear`: the matter struck).
#[test]
fn a_blast_breaks_a_construction_by_the_matter_it_strikes() {
    for (matter, breaks) in [("cloth", false), ("stone", true)] {
        let mut w = world();
        w.terrain.flat_ground = false;
        let id = match create(&mut w, Some("block"), [256, 256, 256], DQuat::IDENTITY) {
            CommandOutcome::Spawned(id) => id,
            o => panic!("{o:?}"),
        };
        let m = w.palette.material_index(matter).unwrap();
        build(&mut w, id, [1.28, 1.28, 1.28], [1.0, 1.0, 1.0], Some(m));
        assert_eq!(get(&w, id, 128, 128, 128), m);
        // (given back by the focus, its matter in its runs only: what the blast reads is brought back first)
        for focus in [DVec3::splat(1.28), DVec3::new(500.0, 1.0, 500.0)] {
            w.focus = focus;
            w.step(1.0 / 60.0);
        }
        let part = w.objects[id].regional.as_deref().unwrap();
        assert!(part.regional.known.is_empty() && !part.regional.stored.is_empty());
        let out = w.apply_command(Command::Explode { center: DVec3::splat(1.28), radius_m: 0.3, force: 400.0, ignite: false, seed: 3 });
        let CommandOutcome::Explode(r) = out else { panic!("{out:?}") };
        while w.fractures.busy() {
            w.step(1.0 / 60.0);
        }
        let made = w.fractures.stats;
        eprintln!("{matter}: {} cells carved, {} broken, {made:?}", r.object_cells_removed, r.fractured_objects);
        assert_eq!(r.fractured_objects, usize::from(breaks), "{matter}");
        assert_eq!(made.chunks > 0, breaks, "{matter}");
        assert!(r.object_cells_removed + made.cells > 1000 && made.bodies == 0);
        assert_eq!(get(&w, id, 128, 128, 128), 0, "{matter}: its middle gone");
        assert_eq!(get(&w, id, 40, 40, 40), m, "{matter}: its corner stays");
    }
}

/// A construction's bricks kept around each focus point (the oracle's `regionalFocus(points)`): what stands by one player is not given back
/// because another is elsewhere.
#[test]
fn bricks_are_kept_around_each_focus_point() {
    let mut w = world();
    let id = match create(&mut w, Some("wall"), [16384, 1024, 1024], DQuat::IDENTITY) {
        CommandOutcome::Spawned(id) => id,
        o => panic!("{o:?}"),
    };
    let stone = w.palette.material_index("stone").unwrap();
    let points = [DVec3::new(3.0, 1.0, 3.0), DVec3::new(150.0, 1.0, 3.0)];
    for p in points {
        build(&mut w, id, p.to_array(), [0.5; 3], Some(stone));
    }
    let known = |w: &VoxelWorld| {
        let r = &w.objects[id].regional.as_deref().unwrap().regional;
        points.map(|p| r.is_known(tp_voxel::BrickKey::new((p.x * 100.0) as u32 >> 4, (p.y * 100.0) as u32 >> 4, (p.z * 100.0) as u32 >> 4)))
    };
    w.focus = points[0];
    w.focus_points = points.to_vec();
    w.step(1.0 / 60.0);
    assert_eq!(known(&w), [true, true], "both players' bricks kept");
    // (one player left: the other's bricks given back, their matter kept)
    w.focus_points = vec![points[0]];
    w.step(1.0 / 60.0);
    assert_eq!(known(&w), [true, false]);
    assert_eq!(get(&w, id, 15000, 100, 300), stone);
    // (none given: the focus alone)
    w.focus_points.clear();
    w.focus = DVec3::new(500.0, 1.0, 500.0);
    w.step(1.0 / 60.0);
    assert_eq!(known(&w), [false, false]);
}
