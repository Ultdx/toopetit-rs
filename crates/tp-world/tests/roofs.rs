//! What holds a roof of rock (`Granular::held`): walls near enough around it, whichever way they lie. Over the crossing of two galleries there is none along x nor along z, but
//! its four corners; over a room too wide there is none near enough, and its middle comes down.

use glam::DVec3;
use tp_voxel::Palette;
use tp_world::{Command, FIXED_DT, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

const HIGH: f64 = 1.2;
const ROOF: f64 = 0.6;

/// A block of limestone, `side` m wide, on a flat ground, `rooms` (x and z, m) cut out of it at its foot, its roof left to settle: the cells that fell, those of the roof missing
/// at `asked`, the most cells a step has looked at to find what holds it, and written; the flow's whole time and its longest step (ms, told alone).
fn settled(across: bool, side: f64, rooms: &[[f64; 4]], asked: &[[f64; 2]]) -> (u64, Vec<usize>, [u64; 2]) {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 14;
    w.terrain.preload_around(DVec3::ZERO, 0, 1000);
    w.granular_flow = true;
    w.granular.relaxation.across = across;
    let rock = w.palette.material_index("limestone").unwrap();
    let g = w.terrain.ground_height_m(0.0, 0.0);
    let modify = |w: &mut VoxelWorld, [x0, z0, x1, z1]: [f64; 4], high: f64, op, material| {
        let shape = ModifyShape::Box { min: [x0, g, z0], max: [x1, g + high, z1] };
        w.apply_command(Command::ModifyVolume { shape, op, material, targets: None, only_materials: None, undo: UndoMode::None });
    };
    let half = side / 2.0;
    modify(&mut w, [-half, -half, half, half], HIGH + ROOF, ModifyOp::Add, rock);
    for r in rooms {
        modify(&mut w, *r, HIGH, ModifyOp::Remove, 0);
    }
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
        let from = cell(g + HIGH + 0.005, o.y);
        (0..(ROOF * 100.0) as i32).filter(|k| w.terrain.terrain_cell(cell(x, o.x), from + k, cell(z, o.z)) != Some(rock)).count()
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
