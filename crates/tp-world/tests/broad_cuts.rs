//! Long blades and wide balls through the ground: cut by spans, by whole bricks and column beside column, they take the cells their
//! shape holds and those alone, and leave the columns they never touch.

use std::path::Path;

use glam::{DVec3, IVec3};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::transactions::{shape_contains, shape_world_aabb};
use tp_world::{COL_SIZE_M, Command, CommandOutcome, FIXED_DT, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

fn world() -> VoxelWorld {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    VoxelWorld::from_loaded_scene(&load_scene("mountains", &FsAssetSource::new(scenes)).unwrap())
}

fn cut(shape: ModifyShape, undo: UndoMode) -> Command {
    Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo, targets: None }
}

/// The matter of the box `lo..hi` (cells of the terrain's frame), a row after the other; 0 where no column is loaded.
fn matter(w: &VoxelWorld, lo: IVec3, hi: IVec3) -> Vec<u8> {
    known(w, lo, hi).into_iter().map(|m| m.unwrap_or(0)).collect()
}

/// [`matter`], `None` where no column is loaded or beyond its layers.
fn known(w: &VoxelWorld, lo: IVec3, hi: IVec3) -> Vec<Option<u8>> {
    let mut out = Vec::with_capacity((hi - lo).element_product() as usize);
    for z in lo.z..hi.z {
        for y in lo.y..hi.y {
            out.extend((lo.x..hi.x).map(|x| w.terrain.terrain_cell(x, y, z)));
        }
    }
    out
}

fn cells_around(w: &VoxelWorld, lo: DVec3, hi: DVec3) -> (IVec3, IVec3) {
    let cell = |p: DVec3| ((p - w.terrain.origin) * 100.0).floor().as_ivec3();
    (cell(lo) - 20, cell(hi) + 20)
}

#[test]
fn a_cut_takes_the_cells_of_its_shape_and_no_other() {
    let (x, z) = (0.31, 0.47);
    let mut w = world();
    let y = w.terrain.ground_height_m(x, z);
    let at = [x, y - 0.3, z];
    for shape in [
        ModifyShape::Blade { center: at, normal: [0.6, 0.1, 0.79], half_width_m: 1.3, half_thickness_m: 0.06 },
        ModifyShape::Sphere { center: at, radius_m: 0.7 },
        ModifyShape::Box { min: [x - 0.9, y - 0.8, z - 0.4], max: [x + 0.7, y + 0.2, z + 0.5] },
    ] {
        // (as deep and as wide as the cut will make it, nothing taken: the same shape through a matter there is none of)
        let none = Some(vec![255]);
        w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: none, undo: UndoMode::None, targets: None });
        let (a, b) = shape_world_aabb(&shape);
        let (lo, hi) = cells_around(&w, a, b);
        let before = matter(&w, lo, hi);
        let (d, origin) = (hi - lo, w.terrain.origin);
        let held = |i: usize| {
            let i = i as i32;
            let c = lo + IVec3::new(i % d.x, i / d.x % d.y, i / d.x / d.y);
            shape_contains(&shape, origin + (c.as_dvec3() + 0.5) * 0.01)
        };
        let want: Vec<u8> = before.iter().enumerate().map(|(i, &m)| if m != 0 && held(i) { 0 } else { m }).collect();
        let taken = before.iter().zip(&want).filter(|(a, b)| a != b).count();
        let CommandOutcome::Modify(r) = w.apply_command(cut(shape, UndoMode::Strict)) else { panic!("refused") };
        assert_eq!(r.cells_changed as usize, taken, "{shape:?}");
        assert!(r.cells_changed > 100_000, "{shape:?} took {}", r.cells_changed);
        assert!(matter(&w, lo, hi) == want, "{shape:?}");
        w.refresh_statics();
        assert_eq!(w.static_view_problem(), None);
        // (undone, all of it is back)
        w.apply_command(Command::Undo { mode: UndoMode::Strict });
        assert!(matter(&w, lo, hi) == before, "{shape:?} undone");
    }
}

#[test]
fn a_blade_leaves_the_columns_it_never_touches() {
    let mut w = world();
    let far = 60.0 * COL_SIZE_M;
    let y = w.terrain.ground_height_m(far, far);
    let shape = ModifyShape::Blade { center: [far, y, far], normal: [0.7, 0.0, 0.7], half_width_m: 4.0, half_thickness_m: 0.05 };
    let there = w.terrain.columns.len();
    let CommandOutcome::Modify(r) = w.apply_command(cut(shape, UndoMode::None)) else { panic!("refused") };
    let made = w.terrain.columns.len() - there;
    let (lo, hi) = shape_world_aabb(&shape);
    let wide = ((hi.x - lo.x) / COL_SIZE_M).floor() as usize;
    assert!(r.columns_touched >= wide / 2 && made <= 3 * wide, "{made} columns made for {} cut, {wide} on a side of its box", r.columns_touched);
}

/// A blast in ground not loaded makes its columns side by side, and carves them so: the ground of the same blast where they were there
/// already, made one by one.
#[test]
fn a_blast_carves_the_same_ground_whether_its_columns_were_there() {
    let far = 60.0 * COL_SIZE_M;
    let run = |loaded: bool| {
        let mut w = world();
        let at = DVec3::new(far, w.terrain.ground_height_m(far, far), far);
        if loaded {
            let (cx, cz) = w.terrain.col_coords(far, far);
            for x in cx - 6..=cx + 6 {
                for z in cz - 6..=cz + 6 {
                    w.terrain.ensure_column(x, z, 0);
                }
            }
        }
        let before = w.terrain.columns.len();
        let CommandOutcome::Explode(r) = w.apply_command(Command::Explode { center: at, radius_m: 1.2, force: 900.0, ignite: false, seed: 5 }) else { panic!("refused") };
        assert!(loaded || w.terrain.columns.len() > before + 8, "columns made by the blast");
        let mut keys: Vec<_> = w.terrain.columns.iter().filter(|(_, c)| c.edited).map(|(k, _)| *k).collect();
        keys.sort_unstable();
        let (lo, hi) = cells_around(&w, at - 2.5, at + 2.5);
        let ground = known(&w, lo, hi);
        for _ in 0..3 {
            w.step(FIXED_DT);
        }
        assert_eq!(w.static_view_problem(), None);
        (r.terrain_cells_removed, keys, ground)
    };
    let (a, b) = (run(true), run(false));
    assert!(a.0 > 100_000);
    assert_eq!((a.0, &a.1), (b.0, &b.1));
    // (what both have loaded: one has the columns around the blast too)
    let both: Vec<(usize, u8, u8)> = a.2.iter().zip(&b.2).enumerate().filter_map(|(i, (a, b))| Some((i, (*a)?, (*b)?))).collect();
    let apart: Vec<_> = both.iter().filter(|(_, a, b)| a != b).collect();
    assert!(both.len() > 1_000_000, "{} cells to compare", both.len());
    assert!(apart.is_empty(), "{} cells of {} differ, the first {:?}", apart.len(), both.len(), apart[0]);
}
