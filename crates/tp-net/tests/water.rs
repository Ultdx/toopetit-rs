//! The water with others: poured, dammed, dug and sprung by a client, the same on every screen, for one who comes after too; the lava's
//! rock the server's alone; the snow that lies.

mod common;

use common::{Game, differing_columns, scene};
use glam::DVec3;
use tp_physics::ShallowWater;
use tp_world::{Command, VoxelWorld};

/// The tiles within `near` m of `at` whose water differs (mean depth by 2.5 cm and a tenth, or 1 cm with a fifth of the columns wet here and dry there), of all
/// those wet in either; the largest difference of the mean (m).
fn strayed(a: &VoxelWorld, b: &VoxelWorld, at: DVec3, near: f64, lava: bool) -> (usize, usize, f64) {
    let (la, lb) = if lava { (&a.lava, &b.lava) } else { (&a.water, &b.water) };
    let cell = la.config.cell;
    let keys: std::collections::BTreeSet<(i32, i32)> = la.tiles.keys().chain(lb.tiles.keys()).copied().collect();
    let (mut off, mut wet, mut worst) = (0, 0, 0.0f64);
    for k in keys {
        let side = cell * 16.0;
        let (x, z) = (la.origin.x + (f64::from(k.0) + 0.5) * side, la.origin.z + (f64::from(k.1) + 0.5) * side);
        if (x - at.x).hypot(z - at.z) > near {
            continue;
        }
        let sum = |l: &ShallowWater| l.tiles.get(&k).map_or([0, 0], |t| ShallowWater::tile_sum(t, cell));
        let (sa, sb) = (sum(la), sum(lb));
        if sa[0] == 0 && sb[0] == 0 {
            continue;
        }
        wet += 1;
        let d = f64::from(sa[0].abs_diff(sb[0])) / 1000.0;
        worst = worst.max(d);
        if d > 0.025 + f64::from(sa[0]) / 10_000.0 || sa[1].abs_diff(sb[1]) > 51 && d > 0.01 {
            off += 1;
        }
    }
    (off, wet, worst)
}

/// A place of the scene's river: a wet column near `near`.
fn river(w: &VoxelWorld, near: DVec3) -> DVec3 {
    let cell = w.water.config.cell;
    let mut best: Option<(f64, DVec3)> = None;
    for t in w.water.tiles.values() {
        for i in 0..256 {
            if t.depth[i] * cell < 0.08 {
                continue;
            }
            let x = w.water.origin.x + (f64::from(t.tx * 16 + (i % 16) as i32) + 0.5) * cell;
            let z = w.water.origin.z + (f64::from(t.tz * 16 + (i / 16) as i32) + 0.5) * cell;
            let d = (x - near.x).hypot(z - near.z);
            if best.is_none_or(|(b, _)| d < b) {
                best = Some((d, DVec3::new(x, w.water.origin.y + (t.ground[i] + t.depth[i]) * cell, z)));
            }
        }
    }
    best.expect("a river").1
}

fn play(loose: bool) -> Option<[(usize, usize, f64); 2]> {
    let id = "test-river";
    let loaded = scene(id)?;
    let mut g = Game::playing(&loaded, id);
    g.step(120);
    let at = river(&g.server_world, g.server_world.focus);
    g.server_world.focus = at;
    g.join(&loaded, id, at + DVec3::Y * 2.0);
    g.clients[0].0.loose_water = loose;
    g.step(240);
    // (a trench from the river inland, a pool poured beside it, a spring)
    let away = DVec3::new(1.0, 0.0, 0.35).normalize();
    for k in 0..9 {
        let p = at + away * (f64::from(k) * 0.5);
        let y = g.server_world.terrain.column_surface(p.x, p.z).map_or(at.y, |s| s.0).min(at.y + 0.3);
        g.clients[0].1.apply_command(Command::Dig { center: DVec3::new(p.x, y - 0.15, p.z), radius_m: 0.45, material: None });
        g.step(4);
    }
    let side = at - away * 7.0;
    g.clients[0].1.apply_command(Command::WaterPour { wx: side.x, wz: side.z, volume_m3: 3.0 });
    let spring = at + DVec3::new(-5.0, 0.0, 6.0);
    g.clients[0].1.apply_command(Command::WaterFlow { wx: spring.x, wz: spring.z, rate_l_per_s: 40.0, drain: false });
    g.step(600);
    // (one who comes now)
    g.join(&loaded, id, at + DVec3::Y * 2.0);
    g.clients[1].0.loose_water = loose;
    g.step(600);
    let bytes = g.server.stats.bytes_by_section.clone();
    println!("tiles sent to each: {:?}; water's bytes {:?} {:?}", g.clients.iter().map(|c| c.0.stats.water_tiles).collect::<Vec<_>>(), bytes.get(&30), bytes.get(&31));
    Some([0, 1].map(|i| strayed(&g.server_world, &g.clients[i].1, at, 30.0, false)))
}

#[test]
fn a_rivers_trench_a_pool_and_a_spring_are_the_servers_on_every_screen() {
    let Some(loose) = play(true) else { return };
    println!("left to themselves (tiles off, wet, worst m): {loose:?}");
    let kept = play(false).unwrap();
    println!("kept as the server's: {kept:?}");
    for (off, wet, _) in kept {
        assert!(wet > 40, "water there: {wet}");
        assert!(off * 25 <= wet, "{off} of {wet} tiles off");
    }
}

#[test]
fn the_snow_that_falls_lies_alike_on_every_screen_and_for_one_who_comes_after() {
    let id = "test-landscape";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::playing(&loaded, id);
    let at = g.server_world.focus;
    g.join(&loaded, id, at);
    g.step(60);
    let e = g.clients[0].1.focus;
    let mut c = tp_world::WeatherPreset::Blizzard.command_at([e.x, e.z], true);
    if let Some(ev) = c.event.as_mut() {
        ev.fade = Some(0.5);
    }
    g.clients[0].1.apply_command(Command::Weather(c));
    g.step(600);
    g.clients[0].1.apply_command(Command::Dig { center: at - DVec3::Y * 0.2, radius_m: 0.5, material: None });
    g.step(300);
    g.join(&loaded, id, at);
    g.step(600);
    // (its columns come from threads, at the clock's pace and not the steps': the 400 around it there, then
    // the second of steps in which the snow of the last ones, made at the depth of when they were asked for, is brought to today's)
    let start = std::time::Instant::now();
    while g.clients[1].1.terrain.columns.len() < 400 {
        assert!(start.elapsed().as_secs() < 60, "{} columns only", g.clients[1].1.terrain.columns.len());
        g.step(1);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    g.step(60);
    let t = g.server_world.weather_time();
    println!("{:.1} cm of snow lie", g.server_world.scene_weather.snow_depth(t));
    assert!(g.server_world.scene_weather.snow_depth(t) > 0.0, "it snowed");
    g.server.publish_now(&mut g.server_world);
    for i in 0..2 {
        let (c, w) = &mut g.clients[i];
        c.pump(w);
        assert!((w.scene_weather.snow_depth(w.weather_time()) - g.server_world.scene_weather.snow_depth(t)).abs() < 0.1);
        let (bad, shared) = differing_columns(&g.server_world, w);
        println!("client {i}: {shared} columns shared, {} differ {:?}", bad.len(), &bad[..bad.len().min(8)]);
        assert!(shared > 300, "{shared}");
        assert!(bad.is_empty(), "client {i}: {} of {shared} columns differ", bad.len());
    }
}

#[test]
fn the_lavas_rock_is_the_servers_alone() {
    let id = "test-lava";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::playing(&loaded, id);
    let at = g.server_world.focus;
    g.join(&loaded, id, at);
    g.step(900);
    g.join(&loaded, id, at);
    g.step(420);
    g.server.publish_now(&mut g.server_world);
    for i in 0..2 {
        let (c, w) = &mut g.clients[i];
        c.pump(w);
        let (bad, shared) = differing_columns(&g.server_world, w);
        let lava = strayed(&g.server_world, w, at, 40.0, true);
        println!("client {i}: {shared} columns shared, {} differ; lava tiles off, all, worst {lava:?}", bad.len());
        assert!(bad.len() * 50 <= shared, "client {i}: {:?}", &bad[..bad.len().min(8)]);
        assert!(lava.0 * 8 <= lava.1.max(8), "client {i}: {lava:?}");
    }
}

#[test]
fn a_broken_vases_water_runs_out_alike_on_every_screen() {
    let id = "lab";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::playing(&loaded, id);
    g.server_world.particle_water.blocking = true;
    g.join(&loaded, id, DVec3::new(1.0, 1.5, 1.5));
    g.step(120);
    let vase = g.clients[0].1.objects.iter().find(|(_, o)| o.name == "vase").map(|(_, o)| o.position + DVec3::splat(0.15)).unwrap();
    let before = g.server_world.particle_water.mean_y().unwrap();
    g.clients[0].1.apply_command(Command::Explode { center: vase, radius_m: 0.25, force: 300.0, ignite: false, seed: 5 });
    g.step(60);
    g.join(&loaded, id, DVec3::new(1.0, 1.5, 1.5));
    g.step(300);
    let mean = g.server_world.particle_water.mean_y().unwrap();
    assert!(mean < before - 0.2, "run out: {before} to {mean}");
    // (told ten times a second and drawn a moment in the past: a drop still falling is late by what it goes through meanwhile, until it lies)
    let off = |g: &Game, i: usize| {
        let (mine, server) = (&g.clients[i].1.particle_water.particles, &g.server_world.particle_water.particles);
        assert_eq!(mine.len(), server.len(), "client {i}");
        let one = |(a, b): (&tp_physics::WaterParticle, &tp_physics::WaterParticle)| (DVec3::from_array(a.p).distance(DVec3::from_array(b.p)), a.p, b.p, b.v);
        mine.iter().zip(server).map(one).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap()
    };
    let mut steps = 0;
    while (0..2).any(|i| off(&g, i).0 > 0.01) && steps < 600 {
        println!("after {steps} steps more: {:.3?} {:.3?}", off(&g, 0), off(&g, 1));
        g.step(10);
        steps += 10;
    }
    for i in 0..2 {
        let worst = off(&g, i);
        println!("client {i}: {:.1} mm off at most after {steps} steps more; {} KB in", worst.0 * 1000.0, g.clients[i].0.stats.bytes_in / 1024);
        assert!(worst.0 < 0.01, "client {i}: {worst:?}");
    }
    println!("the fluid's bytes: {:?} for two", g.server.stats.bytes_by_section.get(&tp_net::protocol::server_tag::FLUID));
}

/// The server's caves `w` has not the water of, by 5 cm of level or more: the level there of each (m above the server's, none: no cave).
fn caves_off(server: &VoxelWorld, w: &VoxelWorld) -> Vec<([i32; 3], Option<f64>)> {
    let cell = server.water.config.cell;
    let off = |c: &tp_physics::CaveWater| {
        let own = |w: &VoxelWorld| w.water.pockets.owner(c.cell[0], c.cell[1], c.cell[2]).map(|p| (p.level.max(f64::from(c.cell[1])), p.flooded, p.capacity()));
        // (full to its roof, or one with the full body: all water either way)
        let full = own(server).is_some_and(|o| c.volume >= o.2 - 0.5);
        let d = own(w).map(|(level, flooded, _)| if flooded && full { 0.0 } else { (level - c.level) * cell });
        d.is_none_or(|d| d.abs() > 0.05).then_some((c.cell, d))
    };
    server.cave_waters().iter().filter_map(off).collect()
}

#[test]
fn a_caves_water_is_the_servers_for_one_who_comes_after_and_after_a_load() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let mut after = Vec::new();
    for loose in [true, false] {
        let store = tp_net::MemoryStore::default();
        let (mut g, mut saver, _) = Game::open(&loaded, id, &store);
        g.step(120);
        let at = river(&g.server_world, g.server_world.focus);
        g.server_world.focus = at;
        g.join(&loaded, id, at + DVec3::Y * 2.0);
        g.clients[0].0.loose_water = loose;
        g.step(240);
        // (two narrow galleries in a block of stone under the banks, each from a shaft open in the river's bed, one towards -x, the other
        // towards -z; the second's shaft filled with stone once it is full: nothing feeds it any more)
        let stone = g.server_world.palette.material_index("stone").unwrap();
        let edit = |g: &mut Game, op: tp_world::ModifyOp, second: bool, far: [f64; 2], y: [f64; 2], half: f64| {
            let (along, across) = ([-far[1], -far[0]], [-half, half]);
            let (x, z) = if second { (across.map(|v| v + 1.0), along) } else { (along, across) };
            let shape = tp_world::ModifyShape::Box { min: [at.x + x[0], at.y + y[0], at.z + z[0]], max: [at.x + x[1], at.y + y[1], at.z + z[1]] };
            let undo = tp_world::UndoMode::Live;
            g.clients[0].1.apply_command(Command::ModifyVolume { shape, op, material: stone, only_materials: None, undo, targets: None });
            g.step(10);
        };
        use tp_world::ModifyOp::{Add, Remove};
        for second in [false, true] {
            edit(&mut g, Add, second, [0.9, 4.8], [-1.7, 0.3], 0.9);
            edit(&mut g, Add, second, [-0.1, 0.9], [-1.7, -0.12], 0.9);
            edit(&mut g, Remove, second, [0.7, 4.0], [-1.1, -0.5], 0.27);
            edit(&mut g, Remove, second, [0.2, 0.7], [-1.1, 0.1], 0.27);
        }
        g.step(1200);
        edit(&mut g, Add, true, [0.1, 0.9], [-1.2, -0.12], 0.4);
        g.step(300);
        let cell = g.server_world.water.config.cell;
        let full: Vec<_> = g.server_world.cave_waters().iter().map(|c| (c.cell, c.volume.round(), ((c.level - f64::from(c.cell[1])) * cell * 100.0).round())).collect();
        println!("the server's caves (lowest cell, water in cells, cm of it): {full:?}");
        g.join(&loaded, id, at + DVec3::Y * 2.0);
        g.clients[1].0.loose_water = loose;
        let start = std::time::Instant::now();
        while g.clients[1].1.terrain.columns.len() < 400 && start.elapsed().as_secs() < 60 {
            g.step(1);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        for k in 0..8 {
            g.step(60);
            println!("loose {loose}, {} s: {:?}; there from the start {:?}", k + 1, caves_off(&g.server_world, &g.clients[1].1), caves_off(&g.server_world, &g.clients[0].1));
        }
        after.push([0, 1].map(|i| caves_off(&g.server_world, &g.clients[i].1)));
        if !loose {
            assert!(full.len() >= 2, "two caves: {full:?}");
            g.save(&mut saver);
            let was = g.server_world.cave_waters();
            let (mut h, _, problems) = Game::open(&loaded, id, &store);
            assert!(problems.is_empty(), "{problems:?}");
            h.server_world.focus = at;
            h.join(&loaded, id, at + DVec3::Y * 2.0);
            for k in 0..8 {
                h.step(60);
                println!("loaded {} s: server {:?}, its client {:?}", k + 1, caves_off(&g.server_world, &h.server_world), caves_off(&h.server_world, &h.clients[0].1));
            }
            assert!(!was.is_empty() && caves_off(&g.server_world, &h.server_world).is_empty(), "the caves loaded");
            assert!(caves_off(&h.server_world, &h.clients[0].1).is_empty(), "the loaded server's client's");
        }
    }
    println!("off, left to themselves: {:?}; held to the server's: {:?}", after[0], after[1]);
    assert!(after[1].iter().all(Vec::is_empty), "{:?}", after[1]);
}
