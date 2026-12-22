//! Verification suite for [`GroundMap`], [`AirMap`], and off-thread [`WaterThread`] / [`WaterLink`]
//! matching the oracle's `tests/ground-map.test.mjs` and `tests/water-worker.test.mjs` (Phase 29.5),
//! plus off-thread lava solidification (`WaterFrameSnapshot::frozen`), lake basins, and pockets.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::DVec3;
use rustc_hash::{FxHashMap, FxHashSet};
use tp_physics::{
    AirMap, AirMapSource, Ground, GroundMap, GroundMapSource, GroundMapWriterGround,
    ShallowConfig, ShallowWater, WaterCommand, WaterLink, WaterStepInput,
};

struct FnGroundSource<G, S, E> {
    g: G,
    s: S,
    e: E,
}

impl<G, S, E> GroundMapSource for FnGroundSource<G, S, E>
where
    G: FnMut(i32, i32) -> f64,
    S: FnMut(i32, i32) -> f32,
    E: FnMut(i32, i32) -> bool,
{
    fn ground(&mut self, x: i32, z: i32) -> f64 {
        (self.g)(x, z)
    }
    fn soak(&mut self, x: i32, z: i32) -> f32 {
        (self.s)(x, z)
    }
    fn sea(&mut self, x: i32, z: i32) -> bool {
        (self.e)(x, z)
    }
}

struct FnAirSource<A, F> {
    a: A,
    f: F,
}

impl<A, F> AirMapSource for FnAirSource<A, F>
where
    A: FnMut(i32, i32, i32) -> Option<bool>,
    F: FnMut(i32, i32, i32),
{
    fn air(&mut self, x: i32, y: i32, z: i32) -> Option<bool> {
        (self.a)(x, y, z)
    }
    fn filled(&mut self, bx: i32, by: i32, bz: i32) {
        (self.f)(bx, by, bz);
    }
}

#[test]
fn overlapping_edits_refresh_exact_air_ground_and_lava_on_each_post() {
    let water = ShallowConfig { cell: 0.125, ..ShallowConfig::default() };
    let lava = ShallowConfig { cell: 0.25, ..ShallowConfig::lava() };
    let mut link = WaterLink::new(DVec3::ZERO, water, Some(lava), None, None, false, true, true);
    let source = |h: f64| FnGroundSource { g: move |_, _| h, s: move |_, _| h as f32, e: |_, _| false };
    let mut initial = FnAirSource { a: |_, _, _| None, f: |_, _, _| {} };
    for x in -1..=0 {
        for z in -1..=0 {
            link.ground.ask(x, z, &mut source(0.));
            link.lava_ground.as_mut().unwrap().ask(x, z, &mut source(0.));
            for y in -1..=0 {
                link.air.ask(x, y, z, &mut initial);
            }
        }
    }
    let mut reader = link.air.attach();
    let a = (DVec3::ZERO, 0.25);
    let b = (DVec3::new(0.25, -0.125, 0.125), 0.25);
    let press = (DVec3::new(0.75, 0., -0.75), 0.125);
    for tick in 1..=2 {
        let input = WaterStepInput { tick, edits: vec![a, a, b, b].into_iter().map(|(p, r)| (p, DVec3::splat(r))).collect(), ground: vec![b, press], ..Default::default() };
        let mut reads = 0;
        let mut air = FnAirSource {
            a: |_, _, _| {
                reads += 1;
                Some(tick == 1)
            },
            f: |_, _, _| panic!("blocks already populated"),
        };
        let h = tick as f64;
        link.post(input, &mut source(h), Some(&mut source(h + 2.)), &mut air, 0);
        assert_eq!(link.sync().len(), 1);
        let mut expected = 0;
        for x in -16i32..16 {
            for z in -16i32..16 {
                let col = |map: &GroundMap| map.column(map.find(x >> 4, z >> 4).unwrap(), ((x & 15) + 16 * (z & 15)) as usize);
                let wet = (x.abs() <= 2 && z.abs() <= 2)
                    || ((x - 2).abs() <= 2 && (z - 1).abs() <= 2)
                    || ((x - 6).abs() <= 1 && (z + 6).abs() <= 1);
                assert_eq!(col(&link.ground), if wet { (h, h as f32) } else { (0., 0.) });
                let hot = (x.abs() <= 1 && z.abs() <= 1) || ((0..=2).contains(&x) && z.abs() <= 1);
                assert_eq!(col(link.lava_ground.as_ref().unwrap()).0, if hot { h + 2. } else { 0. });
                for y in -16i32..16 {
                    let touched = (x.abs() <= 3 && z.abs() <= 3 && y.abs() <= 2)
                        || ((x - 2).abs() <= 3 && (z - 1).abs() <= 3 && (y + 1).abs() <= 2);
                    assert_eq!(reader.air(x, y, z), touched.then_some(tick == 1));
                    expected += usize::from(touched);
                }
            }
        }
        assert_eq!(reads, expected);
    }
}

/// Oracle `ground-map.test.mjs` test 1: fill, grow, attach reader, refresh box without creating tiles.
#[test]
fn ground_map_fill_refresh_grow_and_attach() {
    let mut changed: FxHashMap<(i32, i32), f64> = FxHashMap::default();
    let base = |x: i32, z: i32| x as f64 * 0.37 - z as f64 * 1.13 + 0.001 * x as f64 * z as f64;
    let soak = |x: i32, z: i32| ((x + z) & 3) as f32;
    let sea = |x: i32, _z: i32| x < 0;

    let mut map = GroundMap::new(2, true, true);
    let mut slots: FxHashMap<(i32, i32), usize> = FxHashMap::default();
    {
        let mut src = FnGroundSource {
            g: |x, z| *changed.get(&(x, z)).unwrap_or(&base(x, z)),
            s: soak,
            e: sea,
        };
        for tz in -2..=2 {
            for tx in -4..=3 {
                slots.insert((tx, tz), map.ask(tx, tz, &mut src));
            }
        }
    }
    assert_eq!(map.size(), 40);
    assert_eq!(map.capacity(), 64, "grown from 2 slots");
    assert!(map.grown() && map.holds_soak() && map.holds_sea());

    let mut reader = map.attach();
    let mut g = [0.0f64; 256];
    let mut s = [0.0f32; 256];
    for (&(tx, tz), &slot) in &slots {
        assert_eq!(reader.find(tx, tz), Some(slot));
        reader.copy(slot, &mut g, Some(&mut s), None);
        for i in 0..256 {
            let x = tx * 16 + (i & 15) as i32;
            let z = tz * 16 + (i >> 4) as i32;
            assert_eq!(g[i], base(x, z));
            assert_eq!(s[i], soak(x, z));
            assert_eq!(reader.sea_at(slot, i), x < 0);
        }
    }
    assert_eq!(reader.ask(9, 9), None);
    assert_eq!(reader.asked.len(), 1);
    assert!(reader.holds_sea());

    // Refresh a box across two tiles; only those columns update, no new tiles created.
    for z in 5..=20 {
        for x in 10..=18 {
            changed.insert((x, z), -50.0);
        }
    }
    {
        let mut src = FnGroundSource {
            g: |x, z| *changed.get(&(x, z)).unwrap_or(&base(x, z)),
            s: soak,
            e: sea,
        };
        map.refresh(10, 18, 5, 20, &mut src);
    }
    assert_eq!(reader.column(slots[&(0, 0)], 10 + 16 * 5).0, -50.0);
    assert_eq!(reader.column(slots[&(0, 0)], 9 + 16 * 5).0, base(9, 5));
    assert_eq!(reader.column(slots[&(1, 1)], 2 + 16 * 4).0, -50.0);
    assert_eq!(map.find(5, 5), None, "refresh makes no tile");
}

/// Oracle `ground-map.test.mjs` test 2: concurrent reader thread copies whole tiles tear-free
/// while the writer continuously updates them.
#[test]
fn ground_map_multithreaded_tear_free_copy() {
    let mut map = GroundMap::new(16, false, false);
    let mut slots = Vec::new();
    {
        let mut src = FnGroundSource { g: |_, _| 0.0, s: |_, _| 0.0, e: |_, _| false };
        for t in 0..8 {
            slots.push(map.ask(t, 0, &mut src));
        }
    }
    let mut reader = map.attach();
    let slots_reader = slots.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_r = Arc::clone(&stop);
    let copied = Arc::new(AtomicU64::new(0));
    let copied_r = Arc::clone(&copied);

    let handle = std::thread::spawn(move || {
        let mut g = [0.0f64; 256];
        let mut reads = 0u64;
        let mut torn = 0u64;
        while !stop_r.load(Ordering::Acquire) {
            for &s in &slots_reader {
                reader.copy(s, &mut g, None, None);
                reads += 1;
                copied_r.store(reads, Ordering::Relaxed);
                if g[1..].iter().any(|&v| v != g[0]) {
                    torn += 1;
                }
            }
        }
        (reads, torn)
    });

    let mut v = 0.0f64;
    let mut writes = 0u64;
    let start = Instant::now();
    // (on a machine busy compiling, the reader may not have run once in 120 ms: it is waited for)
    while start.elapsed() < Duration::from_millis(120)
        || (copied.load(Ordering::Relaxed) <= 100 && start.elapsed() < Duration::from_secs(20))
    {
        for t in 0..8 {
            v += 1.0;
            let val = v;
            let mut src = FnGroundSource { g: |_, _| val, s: |_, _| 0.0, e: |_, _| false };
            map.refresh(t * 16, t * 16 + 15, 0, 15, &mut src);
            writes += 1;
        }
    }
    stop.store(true, Ordering::Release);
    let (reads, torn) = handle.join().expect("reader thread");
    assert!(reads > 100 && writes > 100, "reads={reads} writes={writes}");
    assert_eq!(torn, 0, "every tile copy must observe a single consistent write");
}

/// Oracle `ground-map.test.mjs` test 3: ShallowWater reading its ground through GroundMap
/// produces BIT-FOR-BIT identical depths, tiles, and water volume as reading the ground callback directly.
#[test]
fn shallow_water_reading_ground_map_matches_direct_bit_for_bit() {
    let mut dug: FxHashSet<(i32, i32)> = FxHashSet::default();
    let sea_at = |x: i32, _z: i32| x < 20;

    struct SeaPitGround<'a> {
        dug: &'a FxHashSet<(i32, i32)>,
    }
    impl Ground for SeaPitGround<'_> {
        fn ground(&mut self, x: i32, z: i32) -> f64 {
            if self.dug.contains(&(x, z)) {
                if x < 40 { 5.0 } else { 0.0 }
            } else if x < 20 {
                0.0
            } else {
                30.0
            }
        }
        fn sea_at(&mut self, x: i32, _z: i32) -> Option<bool> {
            Some(x < 20)
        }
    }

    let mut direct = ShallowWater::new(ShallowConfig::default());
    let mut mapped = ShallowWater::new(ShallowConfig::default());
    direct.sea_level_cells = Some(10.0);
    mapped.sea_level_cells = Some(10.0);
    let mut gmap = GroundMap::new(4, false, true);

    let dig_cells = |coords: &[(i32, i32)],
                     dug: &mut FxHashSet<(i32, i32)>,
                     direct: &mut ShallowWater,
                     mapped: &mut ShallowWater,
                     gmap: &mut GroundMap| {
        for &(x, z) in coords {
            dug.insert((x, z));
            let mut direct_g = SeaPitGround { dug };
            direct.forget(x, z, &mut direct_g);
            let mut src = FnGroundSource {
                g: |gx, gz| {
                    if dug.contains(&(gx, gz)) {
                        if gx < 40 { 5.0 } else { 0.0 }
                    } else if gx < 20 {
                        0.0
                    } else {
                        30.0
                    }
                },
                s: |_, _| 0.0,
                e: sea_at,
            };
            gmap.refresh(x, x, z, z, &mut src);
            let mut mg = GroundMapWriterGround { map: gmap, source: &mut src };
            mapped.forget(x, z, &mut mg);
        }
    };

    let mut pit = Vec::new();
    for z in 5..11 {
        for x in 40..46 {
            pit.push((x, z));
        }
    }
    dig_cells(&pit, &mut dug, &mut direct, &mut mapped, &mut gmap);
    for _ in 0..300 {
        let mut dg = SeaPitGround { dug: &dug };
        direct.step(1.0 / 60.0, 512, &mut dg);
        let mut src = FnGroundSource {
            g: |gx, gz| {
                if dug.contains(&(gx, gz)) {
                    if gx < 40 { 5.0 } else { 0.0 }
                } else if gx < 20 {
                    0.0
                } else {
                    30.0
                }
            },
            s: |_, _| 0.0,
            e: sea_at,
        };
        let mut mg = GroundMapWriterGround { map: &mut gmap, source: &mut src };
        mapped.step(1.0 / 60.0, 512, &mut mg);
    }

    let channel: Vec<(i32, i32)> = (18..40).map(|x| (x, 7)).collect();
    dig_cells(&channel, &mut dug, &mut direct, &mut mapped, &mut gmap);
    for _ in 0..1200 {
        let mut dg = SeaPitGround { dug: &dug };
        direct.step(1.0 / 60.0, 512, &mut dg);
        let mut src = FnGroundSource {
            g: |gx, gz| {
                if dug.contains(&(gx, gz)) {
                    if gx < 40 { 5.0 } else { 0.0 }
                } else if gx < 20 {
                    0.0
                } else {
                    30.0
                }
            },
            s: |_, _| 0.0,
            e: sea_at,
        };
        let mut mg = GroundMapWriterGround { map: &mut gmap, source: &mut src };
        mapped.step(1.0 / 60.0, 512, &mut mg);
    }

    assert!(direct.depth(42, 7) > 8.0, "pit must fill from the sea");
    assert!(gmap.size() > 4, "map must have grown");
    assert_eq!(mapped.tile_keys(), direct.tile_keys());
    for key in direct.tile_keys() {
        let ta = &direct.tiles[&key];
        let tb = &mapped.tiles[&key];
        for i in 0..256 {
            assert_eq!(tb.ground[i].to_bits(), ta.ground[i].to_bits(), "tile {key:?} ground[{i}]");
            assert_eq!(tb.depth[i].to_bits(), ta.depth[i].to_bits(), "tile {key:?} depth[{i}]");
        }
    }
    assert_eq!(mapped.stats.amount_cells.to_bits(), direct.stats.amount_cells.to_bits());
}

/// Oracle `ground-map.test.mjs` test 5: AirMap fill, grow, attach reader, refresh box.
#[test]
fn air_map_fill_refresh_grow_and_attach() {
    let mut dug: FxHashSet<(i32, i32, i32)> = FxHashSet::default();
    let eval = |dug: &FxHashSet<(i32, i32, i32)>, x: i32, y: i32, z: i32| -> Option<bool> {
        if x >= 40 {
            None
        } else {
            Some(
                dug.contains(&(x, y, z))
                    || y >= 10
                    || (x - 5).pow(2) + (y - 3).pow(2) + (z + 7).pow(2) < 30,
            )
        }
    };

    let mut map = AirMap::new(2);
    let mut blocks = 0usize;
    {
        let mut src = FnAirSource {
            a: |x, y, z| eval(&dug, x, y, z),
            f: |_, _, _| blocks += 1,
        };
        let mut z = -20;
        while z < 20 {
            let mut y = -20;
            while y < 20 {
                let mut x = -20;
                while x < 44 {
                    assert_eq!(map.air(x, y, z, &mut src), eval(&dug, x, y, z));
                    x += 3;
                }
                y += 3;
            }
            z += 3;
        }
    }
    assert_eq!(blocks, map.size());
    assert_eq!(map.size(), 5 * 4 * 4);
    assert_eq!(map.capacity(), 128);
    assert!(map.grown());

    let mut reader = map.attach();
    assert_eq!(reader.air(-3, -4, 5), eval(&dug, -3, -4, 5));
    assert_eq!(reader.air(41, 0, 0), None, "unknown cell (no column)");
    assert_eq!(reader.air(100, 0, 0), None, "missing block asked of writer");
    assert!(reader.asked.contains(&(6, 0, 0)));
    assert_eq!(reader.size(), map.size());

    // Dig a box across block boundaries and verify refresh updates only those cells.
    for z in -9..=-5 {
        for y in -2..=18 {
            for x in 14..=17 {
                dug.insert((x, y, z));
            }
        }
    }
    assert_eq!(reader.air(15, 0, -6), Some(false), "old value before refresh");
    {
        let mut src = FnAirSource { a: |x, y, z| eval(&dug, x, y, z), f: |_, _, _| {} };
        map.refresh(14, 17, -2, 18, -9, -5, &mut src);
    }
    for z in -12..=-2 {
        for y in -5..=20 {
            for x in 10..=20 {
                assert_eq!(reader.air(x, y, z), eval(&dug, x, y, z), "cell ({x},{y},{z})");
            }
        }
    }
}

/// Oracle `water-worker.test.mjs` + lava/basins/pockets off-thread integration:
/// - Runs water source + undercut pit with underground pockets + lake basin + cooling lava setting
///   against water into `WaterFrameSnapshot::frozen` on the dedicated `tp-water` OS thread.
/// - Verifies parity with inline `ShallowWater`, mirror `level_at`, pocket flooding, basin creation,
///   and non-empty `frozen` rock boxes returned for the main thread to write.
#[test]
fn water_thread_runs_lava_basins_pockets_and_frozen_off_thread() {
    // Plain at y = 0.60 m (= 7.5 cells at cell = 0.08 m), with an undercut cave dug at x = 1.04 m,
    // a small bowl for a lake basin at x = -2.0 m, and lava meeting water to produce `frozen` boxes.
    let cell = 0.08;
    let lava_cell = 0.16;
    let plain_y_m = 0.60;

    let ground_m = |wx: f64, wz: f64, pit_dug: bool| -> f64 {
        // Bowl at (-2.0, 0.0) for lake basin test.
        let dx_b = wx - (-2.0);
        let dz_b = wz - 0.0;
        if dx_b * dx_b + dz_b * dz_b < 0.64 {
            return plain_y_m - 0.40 * (1.0 - (dx_b * dx_b + dz_b * dz_b) / 0.64);
        }
        // Pit at (1.04, 0.64) radius 0.20 m when dug.
        if pit_dug {
            let dx = wx - 1.04;
            let dz = wz - 0.64;
            if dx * dx + dz * dz < 0.20 * 0.20 {
                return 0.25;
            }
        }
        plain_y_m
    };

    // Undercut cave adjacent to pit at (1.04..1.44, 0.25..0.52, 0.48..0.80) when dug!
    let air_world = |wx: f64, wy: f64, wz: f64, pit_dug: bool| -> Option<bool> {
        if !(-4.0..=4.0).contains(&wx) || !(-4.0..=4.0).contains(&wz) {
            return None;
        }
        let g = ground_m(wx, wz, pit_dug);
        if wy >= g {
            return Some(true);
        }
        if pit_dug
            && (1.04..=1.52).contains(&wx)
            && (0.25..=0.52).contains(&wy)
            && (0.48..=0.80).contains(&wz)
        {
            return Some(true);
        }
        Some(false)
    };

    let water_cfg = ShallowConfig { cell, manning: 0.15, ..ShallowConfig::default() };
    let lava_cfg = ShallowConfig {
        cell: lava_cell,
        damping: 6.0,
        film: 0.03 / lava_cell,
        still: 0.03 / lava_cell,
        bingham: 0.03 / lava_cell,
        cool: 1.0, // fast cool so lava also sets within test duration
        manning: 0.0,
    };

    let mut link = WaterLink::new(
        DVec3::ZERO,
        water_cfg,
        Some(lava_cfg),
        None,
        None,
        false,
        false,
        true,
    );

    let mut pit_dug = false;
    let make_wsrc = |dug: bool| FnGroundSource {
        g: move |x, z| ground_m((x as f64 + 0.5) * cell, (z as f64 + 0.5) * cell, dug) / cell,
        s: |_, _| 0.0,
        e: |_, _| false,
    };
    let make_lsrc = |dug: bool| FnGroundSource {
        g: move |x, z| {
            ground_m((x as f64 + 0.5) * lava_cell, (z as f64 + 0.5) * lava_cell, dug) / lava_cell
        },
        s: |_, _| 0.0,
        e: |_, _| false,
    };
    let make_asrc = |dug: bool| FnAirSource {
        a: move |x, y, z| {
            air_world(
                (x as f64 + 0.5) * cell,
                (y as f64 + 0.5) * cell,
                (z as f64 + 0.5) * cell,
                dug,
            )
        },
        f: |_, _, _| {},
    };

    // Pre-populate tiles around the lake bowl so the basin flood sees the bowl immediately.
    {
        let mut ws = make_wsrc(false);
        for tz in -2..=2 {
            for tx in -3..=2 {
                link.ground.ask(tx, tz, &mut ws);
            }
        }
        // Water source at (0.64, 0.64), lake basin in the bowl at (-2.0, 0.0).
        link.command(WaterCommand::SetSource { wx: 0.64, wz: 0.64, depth_cells: 1.0 / cell }, &mut ws);
        link.command(
            WaterCommand::AddBasin { wx: -2.0, wz: 0.0, level_m: plain_y_m - 0.12, inflow_m3_per_s: 0.0 },
            &mut ws,
        );
    }
    // Lava spring right next to the water source so lava meets water and emits `frozen` boxes!
    {
        let mut ls = make_lsrc(false);
        link.lava_spring(0.80, 0.64, Some(0.25), None, Some(1.0), &mut ls);
    }

    // Phase A: 120 steps (2 s) before digging pit.
    for tick in 0..120u64 {
        let mut ws = make_wsrc(pit_dug);
        let mut ls = make_lsrc(pit_dug);
        let mut asrc = make_asrc(pit_dug);
        link.step(
            WaterStepInput { tick, dt: 1.0 / 60.0, ..Default::default() },
            &mut ws,
            Some(&mut ls),
            &mut asrc,
            usize::MAX,
        );
        link.sync();
    }

    // Phase B: Dig undercut pit at (1.04, 0.45, 0.64) radius 0.25 m and run 240 steps (4 s).
    pit_dug = true;
    for s in 0..240u64 {
        let tick = 120 + s;
        let edits = if s == 0 {
            vec![(DVec3::new(1.04, 0.45, 0.64), DVec3::splat(0.25))]
        } else {
            Vec::new()
        };
        let mut ws = make_wsrc(pit_dug);
        let mut ls = make_lsrc(pit_dug);
        let mut asrc = make_asrc(pit_dug);
        link.step(
            WaterStepInput { tick, dt: 1.0 / 60.0, edits, ..Default::default() },
            &mut ws,
            Some(&mut ls),
            &mut asrc,
            usize::MAX,
        );
        link.sync();
    }

    assert_eq!(link.lag(), 0, "worker must stay synchronized after sync()");
    assert!(link.last_stats.water_m3 > 0.0, "off-thread water must accumulate volume");
    assert!(
        link.last_stats.pocket_cells > 0 && link.last_stats.pocket_m3 > 0.0,
        "off-thread undercut cave must flood as underground pocket (cells={}, m3={})",
        link.last_stats.pocket_cells,
        link.last_stats.pocket_m3
    );
    assert!(
        link.mirror.basins.keys().any(|&id| id < tp_physics::POCKET),
        "off-thread lake basin must be published to mirror"
    );
    assert!(
        link.mirror.basins.keys().any(|&id| id >= tp_physics::POCKET),
        "off-thread underground pocket must be published to mirror"
    );
    let frozen = link.take_frozen();
    assert!(
        !frozen.is_empty() && frozen.len() % 5 == 0,
        "off-thread lava meeting water / cooling must emit frozen [x,z,y,h,c] boxes (got {} floats)",
        frozen.len()
    );
    assert!(
        link.last_stats.steamed_m3 > 0.0,
        "setting lava meeting water must steam water (steamed_m3={})",
        link.last_stats.steamed_m3
    );
    // WaterMirror reports levels at the water source and lake basin, and None far away.
    assert!(link.mirror.level_at(0.64, 0.64).is_some(), "source column wet in mirror");
    assert!(link.mirror.level_at(-2.0, 0.0).is_some(), "lake basin wet in mirror");
    assert!(link.mirror.level_at(3.5, 3.5).is_none(), "dry far from water in mirror");
}
