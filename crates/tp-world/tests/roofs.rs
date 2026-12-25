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
/// Cells a step may look at to find what holds the roofs, however wide the room: what a step's checks may (8,000), one roof's search more in each queue (6,000), the roof that comes
/// down (6,000) and what the last cell of each asks.
const LOOKED_A_STEP: u64 = 30_000;
/// Cells of a roof that come down in one step: a pass's, and its last block of 8 × 8 columns.
const DOWN_A_STEP: u64 = 4_096 + 64 * 256;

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
    let mut steps = 0;
    while steps < 60 || w.granular.relaxation.busy() {
        steps += 1;
        assert!(steps < 12_000, "the flow has not come to an end: {:?} cells wait, {:?}", w.granular.relaxation.queued_count(), w.granular.relaxation.stats);
        w.step(FIXED_DT);
        let ms = w.stats.granular_parts.iter().sum::<f64>();
        (whole, longest) = (whole + ms, longest.max(ms));
        let s = &w.granular.relaxation.stats;
        let now = [s.looks(), s.collapsed];
        most = [0, 1].map(|k| most[k].max(now[k] - before[k]));
        before = now;
    }
    let left = w.granular.relaxation.stats.left;
    println!("the flow's {steps} steps {whole:.0} ms, the longest {longest:.1}; at most {} cells looked at in one, {} come down; {left} searches left to the next", most[0], most[1]);
    assert!(most[0] < LOOKED_A_STEP, "{} cells looked at in one step", most[0]);
    assert!(most[1] <= DOWN_A_STEP, "{} cells come down in one step", most[1]);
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

/// A room 9.2 m wide each way: more than a ledge from its middle to a wall, more than a beam from wall to wall. It comes down over a minute or two, a step's work of it bounded.
#[test]
fn the_middle_of_too_wide_a_room_comes_down() {
    let asked = [[0.0, 0.0], [1.5, 1.0], [4.4, 4.4], [-4.4, 0.0]];
    for rules in [[false, false], [true, false], [true, true]] {
        let (fell, missing, _) = dug(rules, 10.6, HIGH + ROOF, &[([-4.6, -4.6, 4.6, 4.6], HIGH)], &asked);
        println!("across and hanging {rules:?}: {fell} cells fell, {missing:?} of the roof's 60 missing");
        assert!(missing[2] == 0 && missing[3] == 0, "it stays by its walls");
        // (a few hollows come down out of it, 24 cm high at the most; what has one at its side hangs from the rock over it)
        if rules[1] {
            assert!((50_000..1_000_000).contains(&fell), "{fell} cells");
        } else {
            assert!(missing[0] >= 20 && missing[1] >= 20, "its middle comes down");
        }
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
    assert!(fell > 0 && missing[0] >= 10, "too heavy to hang");
}

/// A vault 2 m wide and 2.5 m high: from which height to which, how wide each side of the middle.
const VAULT: [(f64, f64, f64); 6] = [(0.0, 1.9, 1.0), (1.9, 2.1, 0.94), (2.1, 2.25, 0.83), (2.25, 2.37, 0.69), (2.37, 2.45, 0.5), (2.45, 2.5, 0.3)];

fn boxed(w: &mut VoxelWorld, min: [f64; 3], max: [f64; 3], op: ModifyOp, material: u8) {
    w.apply_command(Command::ModifyVolume { shape: ModifyShape::Box { min, max }, op, material, targets: None, only_materials: None, undo: UndoMode::None });
}

/// A vaulted gallery cut from `from` (x, z) over `long` m along (`ax`, `az`), its floor at `floor`.
fn gallery(w: &mut VoxelWorld, from: [f64; 2], axis: [f64; 2], long: f64, floor: f64) {
    rows(w, from, axis, long, floor, &VAULT);
}

/// The same of any section, as [`VAULT`] tells one: by rows of cells along z, those whose middles it holds.
fn rows(w: &mut VoxelWorld, from: [f64; 2], [ax, az]: [f64; 2], long: f64, floor: f64, section: &[(f64, f64, f64)]) {
    // (what of a line `at` + `by` t lies between `lo` and `hi`)
    let span = |at: f64, by: f64, lo: f64, hi: f64| {
        if by.abs() < 1e-9 {
            return if (lo..hi).contains(&at) { (f64::NEG_INFINITY, f64::INFINITY) } else { (1.0, -1.0) };
        }
        let (p, q) = ((lo - at) / by, (hi - at) / by);
        (p.min(q), p.max(q))
    };
    let reach = long + 1.0;
    for &(low, high, half) in section {
        for row in ((from[0] - reach) * 100.0) as i32..((from[0] + reach) * 100.0) as i32 {
            let x = (f64::from(row) + 0.5) * 0.01;
            let dx = x - from[0];
            let (a, b) = (span(dx * ax, az, 0.0, long), span(-dx * az, ax, -half, half));
            let (lo, hi) = (((from[1] + a.0.max(b.0)) * 100.0).round() * 0.01, ((from[1] + a.1.min(b.1)) * 100.0).round() * 0.01);
            if hi > lo + 0.005 {
                boxed(w, [x - 0.005, floor + low, lo], [x + 0.005, floor + high, hi], ModifyOp::Remove, 0);
            }
        }
    }
}

/// Ten centimetres of a gallery 2 m wide dug as a player digs it, `along` m from its start: its walls up to 1.5 m, then a vault 2.5 m high.
fn layer(w: &mut VoxelWorld, from: [f64; 2], axis: [f64; 2], along: f64, floor: f64) {
    let at = [from[0] + axis[0] * along, from[1] + axis[1] * along];
    rows(w, at, axis, 0.1, floor, &[(0.0, 1.5, 1.0)]);
    let middle = [at[0] + axis[0] * 0.05, floor + 1.5, at[1] + axis[1] * 0.05];
    let shape = ModifyShape::Blade { center: middle, normal: [axis[0], 0.0, axis[1]], half_width_m: 1.0, half_thickness_m: 0.05 };
    w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, targets: None, only_materials: None, undo: UndoMode::None });
}

/// Galleries cut by `cut` in a block of limestone 13 m wide and `high` m high, left to settle: the cells that fell, one by one and at once.
fn cut_out(name: &str, hangs: bool, high: f64, cut: impl Fn(&mut VoxelWorld, f64)) -> [u64; 2] {
    let mut w = flat();
    (w.granular.relaxation.across, w.granular.relaxation.hangs) = (true, hangs);
    let rock = w.palette.material_index("limestone").unwrap();
    let g = w.terrain.ground_height_m(0.0, 0.0);
    boxed(&mut w, [-6.5, g, -6.5], [6.5, g + high, 6.5], ModifyOp::Add, rock);
    cut(&mut w, g);
    assert!(solid(&w, g, 6.4, high - 0.1) && solid(&w, g, 0.0, high - 0.1), "the block stands");
    let (mut whole, mut longest, mut parts) = (0.0, 0.0f64, [0.0; 4]);
    let (mut most, mut before) = (0, w.granular.relaxation.stats.looks());
    let mut steps = 0;
    while steps < 60 || w.granular.relaxation.busy() {
        steps += 1;
        assert!(steps < 9000, "the flow has not come to an end: {:?} cells wait", w.granular.relaxation.queued_count());
        w.step(FIXED_DT);
        let ms = w.stats.granular_parts.iter().sum::<f64>();
        if ms > longest {
            (longest, parts) = (ms, w.stats.granular_parts);
        }
        whole += ms;
        let looked = w.granular.relaxation.stats.looks();
        (most, before) = (most.max(looked - before), looked);
    }
    let s = &w.granular.relaxation.stats;
    println!("{name}, hangs {hangs}: {} cells fell, {} of them at once; {} looked at, {most} in a step at the most, the flow's {steps} steps {whole:.0} ms, the longest {longest:.1} {parts:.1?}", s.crumbled + s.collapsed, s.collapsed, s.looked);
    [s.crumbled, s.collapsed]
}

/// Two vaulted galleries cross in their middles, whichever way they go, the first let in from a lower room square to the axes.
#[test]
fn vaulted_galleries_cross_whichever_way_they_go() {
    for degrees in [0.0f64, 10.0, 25.0, 45.0] {
        let (s, c) = degrees.to_radians().sin_cos();
        for hangs in [false, true] {
            let fell = cut_out(&format!("crossing at {degrees} degrees"), hangs, 4.5, |w, g| {
                let end = [-4.6 * c, -4.6 * s];
                boxed(w, [end[0] - 0.9, g, end[1] - 0.9], [end[0] + 0.9, g + 2.2, end[1] + 0.9], ModifyOp::Remove, 0);
                gallery(w, end, [c, s], 9.2, g);
                gallery(w, [4.6 * s, -4.6 * c], [-s, c], 9.2, g);
            });
            assert!(!hangs || fell == [0; 2], "{fell:?} cells of the vaults fell");
        }
    }
}

/// A stair of galleries, each half a metre under the last, every 1.87 m: the lower one's ceiling begins in the air of the upper one's.
#[test]
fn a_stair_of_galleries_keeps_its_ceilings() {
    for hangs in [false, true] {
        let fell = cut_out("stair", hangs, 6.0, |w, g| (0..5).for_each(|k| gallery(w, [-4.7 + 1.87 * f64::from(k), 0.0], [1.0, 0.0], 1.87, g + 2.0 - 0.5 * f64::from(k))));
        assert!(!hangs || fell == [0; 2], "{fell:?} cells of the stair's ceilings fell");
    }
}

/// A gallery that turns by 22.5 degrees, its floor level: the roof over the bend has a wall on each side, as in the straight.
#[test]
fn a_bend_keeps_its_ceiling() {
    for degrees in [0.0f64, 25.0] {
        let turn = |d: f64| [d.to_radians().cos(), d.to_radians().sin()];
        for hangs in [false, true] {
            let fell = cut_out(&format!("bend from {degrees} degrees"), hangs, 4.5, |w, g| {
                let [x, z] = turn(degrees);
                gallery(w, [-4.5 * x, -4.5 * z], [x, z], 4.5, g);
                gallery(w, [-0.1 * x, -0.1 * z], turn(degrees + 22.5), 4.5, g);
            });
            assert!(!hangs || fell == [0; 2], "{fell:?} cells of the bend's ceiling fell");
        }
    }
}

/// Two galleries that cross and one with a branch, dug 10 cm at a time in rock 2 m thick over their vaults, whichever way they go: no ceiling comes down at once.
#[test]
fn galleries_dug_as_one_goes_keep_their_ceilings() {
    for degrees in [0.0f64, 10.0, 45.0] {
        let (s, c) = degrees.to_radians().sin_cos();
        for (name, start, long) in [("a crossing", -4.0, 80), ("a branch", 0.0, 40)] {
            let [crumbled, collapsed] = cut_out(&format!("{name} dug as one goes, at {degrees} degrees"), true, 4.5, |w, g| {
                for (from, axis, long) in [([-4.0 * c, -4.0 * s], [c, s], 80), ([-s * start, c * start], [-s, c], long)] {
                    for i in 0..long {
                        layer(w, from, axis, f64::from(i) * 0.1, g);
                        (0..2).for_each(|_| drop(w.step(FIXED_DT)));
                    }
                }
            });
            assert!(collapsed == 0 && crumbled < 4_000, "{collapsed} cells of the ceilings came down at once, {crumbled} one by one");
        }
    }
}

/// A gallery and one that turns off it by 45 degrees, dug as a player digs them, 10 cm at a time, in rock 1.5 m thick over their vaults: what the longest steps are made of.
/// Measured, not judged: `cargo test --release -p tp-world --test roofs -- --ignored --nocapture a_turn`.
#[test]
#[ignore = "measures"]
fn a_turn_dug_ten_centimetres_at_a_time() {
    for beside in [false, true] {
        let mut w = flat();
        (w.granular.relaxation.across, w.granular.relaxation.hangs, w.ground_beside) = (true, true, beside);
        let rock = w.palette.material_index("limestone").unwrap();
        let floor = w.terrain.ground_height_m(0.0, 0.0) + 9.0;
        boxed(&mut w, [-5.5, floor - 0.7, -6.5], [3.0, floor + 4.0, 0.0], ModifyOp::Add, rock);
        let mut steps: Vec<(f64, String)> = Vec::new();
        let mut step = |w: &mut VoxelWorld, name: &str, cut: &dyn Fn(&mut VoxelWorld)| {
            let before = w.granular.relaxation.stats;
            let t = std::time::Instant::now();
            cut(w);
            let asked = t.elapsed().as_secs_f64() * 1000.0;
            w.step(FIXED_DT);
            let (all, s, r) = (t.elapsed().as_secs_f64() * 1000.0, &w.stats, &w.granular.relaxation.stats);
            let told = format!(
                "{name}: {all:.1} ms; commands {asked:.1}, columns {:.1} (their view {:.1}), flow {:.1?}, islands {:.1}, objects cut {:.1}; {} looked at, {} checks, {} crumbled, {} at once, {} left, {} pieces",
                s.stream_ms, s.statics_ms, s.granular_parts, s.islands_ms, s.cuts_ms, r.looked - before.looked, r.checks - before.checks, r.crumbled - before.crumbled,
                r.collapsed - before.collapsed, r.left - before.left, s.flying_chunks
            );
            steps.push((all, told));
        };
        (0..120).for_each(|_| step(&mut w, "the block laid", &|_| ()));
        let half = std::f64::consts::FRAC_1_SQRT_2;
        for (name, from, axis, slices) in [("the first", [0.0, 1.5], [-half, -half], 7), ("the turn", [-1.29, 0.21], [0.0, -1.0], 3)] {
            for i in 0..slices * 5 {
                let along = f64::from(i) * 0.1;
                step(&mut w, &format!("{name}, layer {i}"), &|w| layer(w, from, axis, along, floor));
                (0..if i % 5 == 4 { 10 } else { 7 }).for_each(|k| step(&mut w, &format!("{name}, {} steps after layer {i}", k + 1), &|_| ()));
            }
            (0..150).for_each(|k| step(&mut w, &format!("{name} dug, {} steps after", k + 1), &|_| ()));
        }
        steps.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("the ground cut free beside {beside}: {} steps, {} over 16 ms; the longest:", steps.len(), steps.iter().filter(|s| s.0 > 16.0).count());
        steps.iter().take(12).for_each(|s| println!("  {}", s.1));
    }
}
