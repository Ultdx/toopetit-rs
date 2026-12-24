//! What holds a roof of rock (`Granular::held`): walls near enough around it, whichever way they lie. Over the crossing of two galleries there is none along x nor along z, but
//! its four corners; over a room too wide there is none near enough, and its middle comes down. A ceiling lower than the one beside it hangs from the rock over both.

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, FIXED_DT, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

/// A flat ground of stone whose columns grow as matter is added (those of a world without a scene do not), nothing on it.
fn flat() -> VoxelWorld {
    let scenes = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-materials", &FsAssetSource::new(scenes)).unwrap());
    let all: Vec<_> = w.objects.keys().collect();
    all.into_iter().for_each(|id| w.remove_object(id));
    w.terrain.active_radius_cols = 14;
    w.focus = DVec3::ZERO;
    w.terrain.preload_around(DVec3::ZERO, 0, 1000);
    w.granular_flow = true;
    w
}

const HIGH: f64 = 1.2;
const ROOF: f64 = 0.6;

/// A block of limestone, `side` m wide, on a flat ground, `rooms` (x and z, m) cut out of it at its foot, its roof left to settle: the cells that fell, those of the roof missing
/// at `asked`, the most cells a step has looked at to find what holds it, and written; the flow's whole time and its longest step (ms, told alone).
fn settled(across: bool, side: f64, rooms: &[[f64; 4]], asked: &[[f64; 2]]) -> (u64, Vec<usize>, [u64; 2]) {
    let rooms: Vec<_> = rooms.iter().map(|r| (*r, HIGH)).collect();
    dug([across, false], side, HIGH + ROOF, &rooms, asked)
}

/// Whether there is matter at (`x`, `x`), `high` m over the ground.
fn solid(w: &VoxelWorld, ground: f64, x: f64, high: f64) -> bool {
    let (o, y) = (w.terrain.origin, ground + high);
    let cell = |v: f64, o: f64| ((v - o) * 100.0).floor() as i32;
    w.terrain.terrain_cell(cell(x, o.x), cell(y, o.y), cell(x, o.z)).is_some_and(|m| m != 0)
}

/// The same, each room with its height, in a block `high` m high; `[across, hangs]`: the two rules that are the game's. What is missing is counted over the first room's ceiling.
fn dug([across, hangs]: [bool; 2], side: f64, block: f64, rooms: &[([f64; 4], f64)], asked: &[[f64; 2]]) -> (u64, Vec<usize>, [u64; 2]) {
    let mut w = flat();
    w.granular.relaxation.across = across;
    w.granular.relaxation.hangs = hangs;
    let rock = w.palette.material_index("limestone").unwrap();
    let g = w.terrain.ground_height_m(0.0, 0.0);
    let modify = |w: &mut VoxelWorld, [x0, z0, x1, z1]: [f64; 4], high: f64, op, material| {
        let shape = ModifyShape::Box { min: [x0, g, z0], max: [x1, g + high, z1] };
        w.apply_command(Command::ModifyVolume { shape, op, material, targets: None, only_materials: None, undo: UndoMode::None });
    };
    let half = side / 2.0;
    modify(&mut w, [-half, -half, half, half], block, ModifyOp::Add, rock);
    for (r, high) in rooms {
        modify(&mut w, *r, *high, ModifyOp::Remove, 0);
    }
    assert!(solid(&w, g, half - 0.05, block - 0.05), "the block stands as high as asked");
    let (mut whole, mut longest) = (0.0, 0.0f64);
    let (mut most, mut before) = ([0; 2], [0; 2]);
    for _ in 0..600 {
        w.step(FIXED_DT);
        let ms = w.stats.granular_parts.iter().sum::<f64>();
        (whole, longest) = (whole + ms, longest.max(ms));
        let s = &w.granular.relaxation.stats;
        let now = [s.looked, s.collapsed];
        most = [0, 1].map(|k| most[k].max(now[k] - before[k]));
        before = now;
    }
    println!("the flow's 600 steps {whole:.0} ms, the longest {longest:.1}; at most {} cells looked at in one, {} come down", most[0], most[1]);
    let o = w.terrain.origin;
    let cell = |v: f64, o: f64| ((v - o) * 100.0).floor() as i32;
    let missing = |&[x, z]: &[f64; 2]| {
        let from = cell(g + rooms[0].1 + 0.005, o.y);
        (0..((block - rooms[0].1) * 100.0).round() as i32).filter(|k| w.terrain.terrain_cell(cell(x, o.x), from + k, cell(z, o.z)) != Some(rock)).count()
    };
    let missing = asked.iter().map(missing).collect();
    let s = &w.granular.relaxation.stats;
    (s.crumbled + s.collapsed, missing, most)
}

/// Two galleries 2 m wide, each 12 m long, crossing in their middles.
#[test]
fn a_roof_holds_over_the_crossing_of_two_galleries() {
    let galleries = [[-6.0, -1.0, 6.0, 1.0], [-1.0, -6.0, 1.0, 6.0]];
    let asked = [[0.0, 0.0], [0.4, -0.3], [0.9, 0.9], [3.0, 0.0]];
    let (fell, missing, _) = settled(false, 13.0, &galleries, &asked);
    println!("along x and z alone: {fell} cells fell, {missing:?} of the roof's 60 missing");
    assert!(fell > 0 && missing[0] > 0, "as the oracle's: it comes down");
    let (fell, missing, _) = settled(true, 13.0, &galleries, &asked);
    println!("across too: {fell} cells fell, {missing:?} missing");
    assert_eq!((fell, missing), (0, vec![0; 4]), "held by its corners");
}

/// A room 12 m wide each way.
#[test]
fn the_middle_of_too_wide_a_room_comes_down() {
    let asked = [[0.0, 0.0], [1.5, 1.0], [5.6, 5.6], [-5.7, 0.0]];
    for across in [false, true] {
        let (fell, missing, _) = settled(across, 13.4, &[[-6.0, -6.0, 6.0, 6.0]], &asked);
        println!("across {across}: {fell} cells fell, {missing:?} of the roof's 60 missing");
        assert!(missing[0] == 60 && missing[1] == 60, "its middle is down");
        assert!(missing[2] == 0 && missing[3] == 0, "it stays by its walls");
    }
}

/// A room 3 m wide whose ceiling has two grooves crossing: what is left of it between them has the air of a groove at its side, whichever way it looks, or a wall too far to be a ledge.
#[test]
fn a_ceiling_lower_than_the_one_beside_it_hangs_from_the_rock_over_both() {
    let rooms = [([-1.5, -1.5, 1.5, 1.5], 1.0), ([-1.5, -0.2, 1.5, 0.2], 1.2), ([-0.2, -1.5, 0.2, 1.5], 1.2)];
    let asked = [[0.3, 0.3], [0.45, -0.3], [1.2, 1.2]];
    let (fell, missing, _) = dug([true, false], 5.0, 2.0, &rooms, &asked);
    println!("by its own layer alone: {fell} cells fell, {missing:?} missing");
    assert!(fell > 0 && missing[0] >= 20 && missing[2] == 0, "it comes down but by the walls");
    let (fell, missing, _) = dug([true, true], 5.0, 2.0, &rooms, &asked);
    println!("by the rock over it: {fell} cells fell, {missing:?} missing");
    assert_eq!((fell, missing), (0, vec![0; 3]), "it hangs");
    // (too thick for a ledge: 1 m of rock under the only layer that goes on)
    let rooms = [([-1.5, -1.5, 1.5, 1.5], 1.0), ([-1.5, -0.2, 1.5, 0.2], 2.1), ([-0.2, -1.5, 0.2, 1.5], 2.1)];
    let (fell, missing, _) = dug([true, true], 5.0, 2.9, &rooms, &asked[..1]);
    println!("1.1 m of it: {fell} cells fell, {missing:?} missing");
    assert!(missing[0] > 60, "too heavy to hang");
}

/// Two vaulted galleries 2 m wide and 2.5 m high cross in their middles, whichever way they go, each let in from a lower room.
#[test]
fn vaulted_galleries_cross_whichever_way_they_go() {
    // (the vault: from which height to which, how wide each side of the middle)
    const VAULT: [(f64, f64, f64); 6] = [(0.0, 1.9, 1.0), (1.9, 2.1, 0.94), (2.1, 2.25, 0.83), (2.25, 2.37, 0.69), (2.37, 2.45, 0.5), (2.45, 2.5, 0.3)];
    for degrees in [0.0f64, 10.0, 25.0, 45.0] {
        for hangs in [false, true] {
            let mut w = flat();
            (w.granular.relaxation.across, w.granular.relaxation.hangs) = (true, hangs);
            let rock = w.palette.material_index("limestone").unwrap();
            let g = w.terrain.ground_height_m(0.0, 0.0);
            let modify = |w: &mut VoxelWorld, min: [f64; 3], max: [f64; 3], op, material| {
                let shape = ModifyShape::Box { min: [min[0], g + min[1], min[2]], max: [max[0], g + max[1], max[2]] };
                w.apply_command(Command::ModifyVolume { shape, op, material, targets: None, only_materials: None, undo: UndoMode::None });
            };
            modify(&mut w, [-6.5, 0.0, -6.5], [6.5, 4.5, 6.5], ModifyOp::Add, rock);
            let (s, c) = degrees.to_radians().sin_cos();
            // (a low room at the end of the first, square to the axes)
            let end = [-4.6 * c, -4.6 * s];
            modify(&mut w, [end[0] - 0.9, 0.0, end[1] - 0.9], [end[0] + 0.9, 2.2, end[1] + 0.9], ModifyOp::Remove, 0);
            // (each gallery by rows of cells along z, those whose middles it holds)
            for (ax, az) in [(c, s), (-s, c)] {
                for (from, to, half) in VAULT {
                    for row in -500..500 {
                        let x = (f64::from(row) + 0.5) * 0.01;
                        // |x ax + z az| < 4.6 along it, |-x az + z ax| < half across it
                        let span = |at: f64, by: f64, half: f64| if by.abs() < 1e-9 { if at.abs() < half { (-9.0, 9.0) } else { (9.0, -9.0) } } else { let (p, q) = ((-half - at) / by, (half - at) / by); (p.min(q), p.max(q)) };
                        let (a, b) = (span(x * ax, az, 4.6), span(-x * az, ax, half));
                        let (lo, hi) = (((a.0.max(b.0)) * 100.0).round() * 0.01, ((a.1.min(b.1)) * 100.0).round() * 0.01);
                        if hi > lo + 0.005 {
                            modify(&mut w, [x - 0.005, from, lo], [x + 0.005, to, hi], ModifyOp::Remove, 0);
                        }
                    }
                }
            }
            assert!(solid(&w, g, 6.4, 4.4) && !solid(&w, g, 0.0, 2.4) && solid(&w, g, 0.0, 2.6), "the block stands, the vaults are cut out of it");
            let (mut whole, mut longest) = (0.0, 0.0f64);
            for _ in 0..900 {
                w.step(FIXED_DT);
                let ms = w.stats.granular_parts.iter().sum::<f64>();
                (whole, longest) = (whole + ms, longest.max(ms));
            }
            let s = &w.granular.relaxation.stats;
            let fell = s.crumbled + s.collapsed;
            println!("{degrees} degrees, hangs {hangs}: {fell} cells fell, {} of them at once; {} looked at, the flow's 900 steps {whole:.0} ms, the longest {longest:.1}", s.collapsed, s.looked);
            assert!(!hangs || fell == 0, "{fell} cells of the vaults fell");
        }
    }
}
