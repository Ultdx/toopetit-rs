//! Blasts repeated on a slope leave nothing in the air (Yohan, 04/12: flat-sided blocks stayed over the craters of `test-river`): what the
//! renderer was sent is what the physics columns hold, and no matter of the terrain hangs on nothing.

use std::path::Path;

use glam::{DVec3, IVec3};
use rustc_hash::{FxHashMap, FxHashSet};
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::{BrickKey, NodeContent, SparseVolume};
use tp_world::{Command, FIXED_DT, VoxelWorld};

fn river() -> Option<VoxelWorld> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return None;
    }
    Some(VoxelWorld::from_loaded_scene(&load_scene("test-river", &FsAssetSource::new(dir)).unwrap()))
}

/// A brick's cells (one matter for all of them, or each).
#[derive(Clone, PartialEq)]
enum Brick {
    All(u8),
    Cells(Box<[u8; 4096]>),
}

fn brick_of(c: &NodeContent) -> Brick {
    match c {
        NodeContent::Empty => Brick::All(0),
        NodeContent::Uniform(m) => Brick::All(*m),
        NodeContent::Detailed(c) if c.iter().all(|&m| m == c[0]) => Brick::All(c[0]),
        NodeContent::Detailed(c) => Brick::Cells(c.clone()),
    }
}

fn brick_in(v: &SparseVolume, key: BrickKey) -> Brick {
    match v.bricks.get(&key) {
        Some(b) if b.cells.iter().all(|&m| m == b.cells[0]) => Brick::All(b.cells[0]),
        Some(b) => Brick::Cells(b.cells.to_box()),
        None => Brick::All(v.uniform_at(key)),
    }
}

/// The columns of a world over `keys` as bricks of the terrain's frame, and each column's base (bricks).
struct Ground {
    bricks: FxHashMap<IVec3, Brick>,
    base: FxHashMap<(i32, i32), i32>,
    top: i32,
}

fn ground(w: &mut VoxelWorld, keys: &[(i32, i32)]) -> Ground {
    let mut g = Ground { bricks: FxHashMap::default(), base: FxHashMap::default(), top: i32::MIN };
    for &(cx, cz) in keys {
        let tick = w.tick;
        let col = w.terrain.ensure_column(cx, cz, tick);
        let by0 = col.y_min_cm.div_euclid(16);
        let n = (col.volume.dims.y + 15) / 16;
        g.base.insert((cx, cz), by0);
        g.top = g.top.max(by0 + n);
        for y in 0..n {
            for z in 0..4 {
                for x in 0..4 {
                    let b = brick_in(&col.volume, BrickKey::new(x as u32, y as u32, z as u32));
                    g.bricks.insert(IVec3::new(cx * 4 + x, by0 + y, cz * 4 + z), b);
                }
            }
        }
    }
    g
}

/// The pieces of `g` that hang on nothing over `keys`: `(cells, lo, hi)` each (voxels). What is under a column's base and what reaches the
/// border of `keys` is held.
fn floating(g: &Ground, keys: &[(i32, i32)]) -> Vec<(u64, IVec3, IVec3)> {
    let inside: FxHashSet<(i32, i32)> = keys.iter().copied().collect();
    // (the solid runs of each voxel column, its first held when it starts at its base)
    let mut runs: Vec<(i32, i32, i32, i32)> = Vec::new();
    let mut of: FxHashMap<(i32, i32), (usize, usize)> = FxHashMap::default();
    let mut held: Vec<bool> = Vec::new();
    for &(cx, cz) in keys {
        let by0 = g.base[&(cx, cz)];
        for z in cz * 64..cz * 64 + 64 {
            for x in cx * 64..cx * 64 + 64 {
                let from = runs.len();
                let mut start = Some(by0 * 16);
                for by in by0..g.top {
                    let b = g.bricks.get(&IVec3::new(x >> 4, by, z >> 4)).unwrap_or(&Brick::All(0));
                    for c in 0..16 {
                        let m = match b {
                            Brick::All(m) => *m,
                            Brick::Cells(s) => s[((x & 15) + 16 * c + 256 * (z & 15)) as usize],
                        };
                        let y = by * 16 + c;
                        match (m != 0, start) {
                            (true, None) => start = Some(y),
                            (false, Some(s)) => {
                                runs.push((x, z, s, y));
                                held.push(s == by0 * 16);
                                start = None;
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(s) = start {
                    runs.push((x, z, s, g.top * 16));
                    held.push(s == by0 * 16);
                }
                let border = [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().any(|d| !inside.contains(&((x + d.0) >> 6, (z + d.1) >> 6)));
                if border {
                    held[from..].fill(true);
                }
                of.insert((x, z), (from, runs.len()));
            }
        }
    }
    let mut parent: Vec<u32> = (0..runs.len() as u32).collect();
    fn find(p: &mut [u32], mut i: u32) -> u32 {
        while p[i as usize] != i {
            p[i as usize] = p[p[i as usize] as usize];
            i = p[i as usize];
        }
        i
    }
    for i in 0..runs.len() {
        let (x, z, s, e) = runs[i];
        for d in [(1, 0), (0, 1)] {
            let Some(&(a, b)) = of.get(&(x + d.0, z + d.1)) else { continue };
            for j in a..b {
                if runs[j].2 < e && runs[j].3 > s {
                    let (p, q) = (find(&mut parent, i as u32), find(&mut parent, j as u32));
                    parent[p as usize] = q;
                }
            }
        }
    }
    let mut ok: FxHashSet<u32> = FxHashSet::default();
    for i in 0..runs.len() {
        if held[i] {
            ok.insert(find(&mut parent, i as u32));
        }
    }
    let mut out: FxHashMap<u32, (u64, IVec3, IVec3)> = FxHashMap::default();
    for i in 0..runs.len() {
        let r = find(&mut parent, i as u32);
        if ok.contains(&r) {
            continue;
        }
        let (x, z, s, e) = runs[i];
        let p = out.entry(r).or_insert((0, IVec3::MAX, IVec3::MIN));
        p.0 += (e - s) as u64;
        p.1 = p.1.min(IVec3::new(x, s, z));
        p.2 = p.2.max(IVec3::new(x + 1, e, z + 1));
    }
    let mut out: Vec<_> = out.into_values().collect();
    out.sort_by(|a, b| b.0.cmp(&a.0));
    out
}

/// `n` blasts of the game's tool shot from `eye` around `aim`, the world stepped between them; then what is drawn and what is there.
fn blasted(name: &str, eye: DVec3, aim: DVec3, spread: DVec3, n: usize) {
    let Some(mut w) = river() else { return };
    w.blast_loose = 0.1;
    w.focus = eye;
    for _ in 0..120 {
        w.step(FIXED_DT);
    }
    let mut sent: FxHashMap<IVec3, Brick> = FxHashMap::default();
    let mut cols: FxHashSet<(i32, i32)> = FxHashSet::default();
    let take = |w: &mut VoxelWorld, sent: &mut FxHashMap<IVec3, Brick>| {
        for (b, c) in w.take_terrain_edits() {
            sent.insert(IVec3::from_array(b), brick_of(&c));
        }
    };
    take(&mut w, &mut sent);
    let mut seed = 5u64;
    let mut rand = || {
        seed = seed * 16807 % 2147483647;
        seed as f64 / 2147483647.0 - 0.5
    };
    let (mut removed, mut islands, mut ms) = (0, 0, Vec::new());
    for i in 0..n {
        let dir = (aim + DVec3::new(rand(), rand(), rand()) * spread - eye).normalize();
        let Some(hit) = w.raycast(eye, dir, 120.0) else { continue };
        let r = w.apply_command(Command::Explode { center: hit.point, radius_m: 0.65, force: 1600.0, ignite: false, seed: 1 + i as u32 });
        if let tp_world::CommandOutcome::Explode(r) = r {
            removed += r.terrain_cells_removed;
        }
        cols.insert(w.terrain.col_coords(hit.point.x, hit.point.z));
        w.stats.islands_ms = 0.0;
        for k in 0..20 {
            w.step(FIXED_DT);
            take(&mut w, &mut sent);
            // (the search after the blast: later ones are the grains')
            if k == 0 {
                ms.push(w.stats.islands_ms);
            }
        }
        islands = w.stats.islands;
    }
    for _ in 0..120 {
        w.step(FIXED_DT);
        take(&mut w, &mut sent);
    }
    let (mut lo, mut hi) = ((i32::MAX, i32::MAX), (i32::MIN, i32::MIN));
    for &(x, z) in &cols {
        lo = (lo.0.min(x - 4), lo.1.min(z - 4));
        hi = (hi.0.max(x + 4), hi.1.max(z + 4));
    }
    let keys: Vec<(i32, i32)> = (lo.1..=hi.1).flat_map(|z| (lo.0..=hi.0).map(move |x| (x, z))).collect();
    let loaded: FxHashSet<(i32, i32)> = keys.iter().copied().filter(|k| w.terrain.columns.contains_key(k)).collect();
    let here = ground(&mut w, &keys);
    // (what a column made again holds since: sent with it)
    take(&mut w, &mut sent);
    // What is drawn: the terrain as generated, with the bricks sent over it.
    let mut fresh = river().unwrap();
    let mut drawn = ground(&mut fresh, &keys);
    let (mut more, mut less, mut other, mut unloaded) = (0u64, 0u64, 0u64, 0u64);
    for (&b, c) in &sent {
        let key = (b.x >> 2, b.z >> 2);
        if drawn.base.get(&key).is_some_and(|&y| b.y >= y) {
            drawn.bricks.insert(b, c.clone());
        }
    }
    let all: FxHashSet<IVec3> = here.bricks.keys().chain(drawn.bricks.keys()).copied().collect();
    let mut worst: Vec<(IVec3, u64)> = Vec::new();
    for b in all {
        let key = (b.x >> 2, b.z >> 2);
        if b.y < here.base[&key] || b.y < drawn.base[&key] {
            continue;
        }
        let air = Brick::All(0);
        let (p, d) = (here.bricks.get(&b).unwrap_or(&air), drawn.bricks.get(&b).unwrap_or(&air));
        if p == d {
            continue;
        }
        let at = |b: &Brick, i: usize| match b {
            Brick::All(m) => *m,
            Brick::Cells(c) => c[i],
        };
        let mut n = 0;
        for i in 0..4096 {
            match (at(d, i), at(p, i)) {
                (a, b) if a == b => {}
                (_, 0) => (more, n) = (more + 1, n + 1),
                (0, _) => (less, n) = (less + 1, n + 1),
                _ => other += 1,
            }
        }
        if !loaded.contains(&key) {
            unloaded += n;
        }
        worst.push((b, n));
    }
    worst.sort_by_key(|w| std::cmp::Reverse(w.1));
    // (what is drawn open under a column's base: the physics has a floor there)
    let mut under = 0u64;
    for (b, c) in &sent {
        if here.base.get(&(b.x >> 2, b.z >> 2)).is_some_and(|&y| b.y < y) {
            under += match c {
                Brick::All(m) => if *m == 0 { 4096 } else { 0 },
                Brick::Cells(c) => c.iter().filter(|&&m| m == 0).count() as u64,
            };
        }
    }
    let (a, b, f) = (floating(&here, &keys), floating(&drawn, &keys), floating(&ground(&mut river().unwrap(), &keys), &keys));
    let sum = |v: &[(u64, IVec3, IVec3)]| v.iter().map(|p| p.0).sum::<u64>();
    ms.sort_by(f64::total_cmp);
    eprintln!("== searches: p50 {:.2} ms, p90 {:.2}, max {:.2}", ms[ms.len() / 2], ms[ms.len() * 9 / 10], ms[ms.len() - 1]);
    eprintln!("== {name}: {n} blasts, {removed} cells removed, {islands} islands fell, {} columns ({} loaded at the end)", keys.len(), loaded.len());
    eprintln!("   drawn but not there {more}, there but not drawn {less}, open under a base {under}, of another matter {other} ({unloaded} in columns unloaded), bricks {:?}", &worst[..worst.len().min(4)]);
    eprintln!("   in the air: physics {} pieces of {} cells {:?}", a.len(), sum(&a), &a[..a.len().min(6)]);
    eprintln!("   in the air: drawn {} pieces of {} cells {:?}", b.len(), sum(&b), &b[..b.len().min(6)]);
    // (those that lie on an object: a bush, a tree, those of the columns made again for this count included)
    w.integrate_scatter();
    let (mut on, mut off, mut names) = (0, Vec::new(), FxHashMap::<String, usize>::default());
    for p in &a {
        let mut found = None;
        'cells: for x in p.1.x..p.2.x {
            for z in p.1.z..p.2.z {
                for y in p.1.y..p.2.y {
                    let q = IVec3::new(x, y, z);
                    let solid = match here.bricks.get(&(q >> 4)) {
                        Some(Brick::All(m)) => *m != 0,
                        Some(Brick::Cells(c)) => c[((q.x & 15) + 16 * (q.y & 15) + 256 * (q.z & 15)) as usize] != 0,
                        None => false,
                    };
                    if !solid {
                        continue;
                    }
                    for o in w.objects.values().filter(|o| o.volume.solid_count > 0) {
                        let at = w.terrain.origin + (q.as_dvec3() + DVec3::new(0.5, -0.5, 0.5)) * 0.01;
                        let (lo, hi) = o.world_aabb();
                        if at.cmplt(lo - 0.02).any() || at.cmpgt(hi + 0.02).any() {
                            continue;
                        }
                        for d in [DVec3::ZERO, DVec3::X, DVec3::NEG_X, DVec3::Z, DVec3::NEG_Z, DVec3::Y, DVec3::NEG_Y] {
                            let l = (o.rotation.conjugate() * (at + d * 0.012 - o.position) * 100.0).floor().as_ivec3();
                            if o.volume.get(l.x, l.y, l.z) != 0 {
                                found = Some(o.name.split(':').take(2).collect::<Vec<_>>().join(":"));
                                break 'cells;
                            }
                        }
                    }
                }
            }
        }
        match found {
            Some(n) => (on += 1, *names.entry(n).or_insert(0) += 1).0,
            None => off.push(*p),
        }
    }
    eprintln!("   on an object {on} {names:?}; on nothing {} {:?}", off.len(), &off[..off.len().min(5)]);
    eprintln!("   in the air as generated: {} pieces of {} cells", f.len(), sum(&f));
    assert_eq!([more, less, under, other], [0; 4], "{name}: the renderer was sent what the columns hold");
    // (a few thrown grains aside, on what fell since)
    assert!(off.iter().all(|p| p.0 < 200), "{name}: left in the air: {:?}", &off[..off.len().min(5)]);
}

/// Blasts from 3 m away: the columns stay loaded.
#[test]
fn near() {
    blasted("3 m away", DVec3::new(4.0, 9.0, 3.0), DVec3::new(4.0, 6.0, 0.5), DVec3::splat(1.6), 20);
}

/// From farther away: the columns leave and come again between the blasts.
#[test]
fn far() {
    blasted("12 m away", DVec3::new(4.0, 13.0, 12.0), DVec3::new(4.0, 6.0, 0.5), DVec3::splat(1.6), 20);
}

#[test]
fn wide() {
    blasted("8 m away, a wide field", DVec3::new(4.0, 11.0, 8.0), DVec3::new(2.0, 6.0, 0.0), DVec3::new(8.0, 2.0, 5.0), 40);
}

/// A column written and shared before its written bricks are noted: they are drawn all the same, once.
#[test]
fn a_brick_written_in_a_shared_column_is_drawn() {
    let Some(mut w) = river() else { return };
    let hit = w.raycast(DVec3::new(4.0, 30.0, 3.0), DVec3::NEG_Y, 50.0).unwrap().point;
    let key = w.terrain.col_coords(hit.x, hit.z);
    let tick = w.tick;
    w.terrain.ensure_column(key.0, key.1, tick);
    let _ = w.take_terrain_edits();
    let col = w.terrain.columns.get_mut(&key).unwrap();
    col.volume_mut().set(8, 8, 8, 0);
    let shared = std::sync::Arc::clone(&col.volume);
    assert_eq!(w.take_terrain_edits().len(), 1);
    assert!(w.take_terrain_edits().is_empty(), "once");
    assert_eq!(shared.get(8, 8, 8), 0);
}

/// A column dug and blasted leaves and comes again as it was (`TerrainField.stored`): its edited bricks, dug deeper than it is generated
/// included, and nothing to draw again.
#[test]
fn a_columns_edits_come_back_with_it() {
    let Some(mut w) = river() else { return };
    let eye = DVec3::new(4.0, 9.0, 3.0);
    let hit = w.raycast(eye, DVec3::new(0.0, -1.0, 0.1).normalize(), 50.0).unwrap().point;
    for i in 0..12 {
        w.apply_command(Command::Dig { center: hit - DVec3::Y * 0.2 * f64::from(i), radius_m: 0.3, material: None });
    }
    for i in 0..8 {
        let center = hit - DVec3::Y * 0.45 * f64::from(i);
        w.apply_command(Command::Explode { center, radius_m: 0.65, force: 1600.0, ignite: false, seed: 3 + i as u32 });
    }
    let key = w.terrain.col_coords(hit.x, hit.z);
    let keys = [key];
    let _ = w.take_terrain_edits();
    let was = ground(&mut w, &keys);
    let edited = w.terrain.columns[&key].edited_bricks.len();
    assert!(edited > 8, "{edited} bricks edited");
    let revision = w.terrain.columns[&key].revision;
    assert!(w.terrain.unload_column(key) && !w.terrain.columns.contains_key(&key));
    let now = ground(&mut w, &keys);
    assert!(w.take_terrain_edits().is_empty(), "nothing to draw again");
    for (b, c) in &was.bricks {
        // (under its base it is whole matter, not loaded: never where it was dug or blasted)
        if b.y < now.base[&key] {
            assert!(matches!(c, Brick::All(m) if *m != 0), "brick {b}, under the base it came back with, was not whole");
        } else {
            assert!(now.bricks.get(b).unwrap_or(&Brick::All(0)) == c, "brick {b} as it was");
        }
    }
    let c = &w.terrain.columns[&key];
    assert_eq!(c.edited_bricks.len(), edited);
    let mass = tp_world::crater_carve::column_mass(&c.volume, &w.palette);
    assert!((c.mass - mass).abs() < 1e-6 * mass, "{} kg, its cells {mass}", c.mass);
    assert!(c.revision > revision, "never a revision it had");
    w.refresh_statics();
    assert_eq!(w.static_view_problem(), None);
}

/// A slab of more than 262 144 cells held by a pillar falls when the pillar goes: searched cell by cell, it was given up and stayed up.
#[test]
fn a_large_slab_cut_off_falls() {
    let Some(mut w) = river() else { return };
    let hit = w.raycast(DVec3::new(4.0, 30.0, 3.0), DVec3::NEG_Y, 50.0).unwrap().point;
    let stone = w.palette.material_index("stone").unwrap();
    w.focus = hit;
    for _ in 0..10 {
        w.step(FIXED_DT);
    }
    let boxed = |w: &mut VoxelWorld, c: DVec3, h: DVec3, m: Option<u8>| {
        w.apply_command(Command::ModifyVolume {
            shape: tp_world::ModifyShape::Box { min: (c - h).to_array(), max: (c + h).to_array() },
            op: if m.is_some() { tp_world::ModifyOp::Add } else { tp_world::ModifyOp::Remove },
            material: m.unwrap_or(0),
            only_materials: None,
            undo: tp_world::UndoMode::None,
            targets: None,
        })
    };
    boxed(&mut w, hit + DVec3::Y * 0.8, DVec3::new(0.1, 1.0, 0.1), Some(stone));
    boxed(&mut w, hit + DVec3::Y * 1.95, DVec3::new(0.7, 0.15, 0.7), Some(stone));
    w.step(FIXED_DT);
    let cell = |w: &VoxelWorld, p: DVec3| {
        let q = ((p - w.terrain.origin) * 100.0).floor().as_ivec3();
        w.terrain.terrain_cell(q.x, q.y, q.z)
    };
    let corner = hit + DVec3::new(0.6, 1.95, 0.6);
    assert_eq!(cell(&w, corner), Some(stone), "the slab stands on its pillar");
    let before = w.objects.len();
    boxed(&mut w, hit + DVec3::Y * 1.4, DVec3::new(0.2, 0.1, 0.2), None);
    w.step(FIXED_DT);
    assert_eq!(cell(&w, corner), Some(0), "the slab left the ground's columns");
    let piece = w.objects.values().filter(|o| o.fragment).map(|o| o.volume.solid_count).max().unwrap_or(0);
    eprintln!("the slab: {piece} cells, {:.1} ms searched and dropped, {} objects more", w.stats.islands_ms, w.objects.len() - before);
    assert!(piece > 500_000, "a body of {piece} cells");
}
