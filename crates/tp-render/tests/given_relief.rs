//! A relief a game gives by tiles is made by the card as by the processor, near and far from its middle, at every level; and the places its
//! tiles have on the card are given to others when it needs them, then back.

use std::path::Path;
use std::sync::Arc;

use serde_json::json;
use tp_render::{GpuContext, GpuTerrainGen, ShaderLibrary};
use tp_scene::{FsAssetSource, GivenRelief, LoadedScene, ReliefTile, TILE_BORDER, TILE_NODES, TILE_SIDE, TerrainChunkJob, TileAt, ZONE_SIDE, ZONE_STRIDE, load_scene};
use tp_voxel::{BRICK_CELLS, NodeContent};

const STEP: i32 = 12;
const HALF: i32 = 1_200_000;

/// Hills of four waves over 24 km, a wood on some of them.
struct Hills(Vec<String>);

impl Hills {
    /// Their waves: how long (voxels), how high.
    const WAVES: [[f64; 2]; 4] = [[300_000.0, 9_000.0], [41_000.0, 2_400.0], [3_100.0, 260.0], [230.0, 24.0]];

    fn height(x: f64, z: f64) -> f64 {
        14_000.0 + Self::WAVES.iter().map(|[long, high]| high * (x / long + 0.3).sin() * (z / long * 1.3).cos()).sum::<f64>()
    }
}

impl GivenRelief for Hills {
    fn print(&self) -> u64 {
        7
    }
    fn step(&self) -> i32 {
        STEP
    }
    fn extent(&self) -> [[i32; 2]; 2] {
        [[-HALF; 2], [HALF; 2]]
    }
    fn zones(&self) -> &[String] {
        &self.0
    }
    fn tile(&self, at: TileAt, out: &mut ReliefTile) {
        let step = (STEP << at.level) as f64;
        let place = |t: i32, n: i32| -HALF as f64 + (t * TILE_NODES + n) as f64 * step;
        let (n, m) = (TILE_SIDE as i32, ZONE_SIDE as i32);
        out.heights = (0..n * n).map(|k| Self::height(place(at.x, k % n - TILE_BORDER), place(at.z, k / n - TILE_BORDER)) as f32).collect();
        if at.level > 0 {
            // (a wave read every `step`: off by its height at most, by its curve where it is longer)
            let off: f64 = Self::WAVES.iter().map(|[long, high]| high * (1.5 * (step / long).powi(2)).min(2.0)).sum();
            out.slack = [off as f32; 2];
        }
        let wood = |x: f64, z: f64| ((x / 5_000.0).sin() + (z / 4_300.0).cos()) * 300.0 + 100.0;
        let w: Vec<u8> = (0..m * m).map(|k| wood(place(at.x, k % m * ZONE_STRIDE), place(at.z, k / m * ZONE_STRIDE)).clamp(0.0, 255.0) as u8).collect();
        if at.level > 2 || w.iter().any(|&v| v > 0) {
            out.zones.push((0, w));
        }
    }
}

/// `test-sea` (its caves, its layers) over the hills.
fn scene() -> Option<LoadedScene> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("scenes not found: skipped");
        return None;
    }
    let mut s = load_scene("test-sea", &FsAssetSource::new(dir)).unwrap();
    let t = s.description.terrain.as_mut().unwrap();
    t.generator.params.insert("heightmap".into(), json!({ "outside": { "height": 9_000.0, "fade": 4_000.0 }, "roughness": 3.0 }));
    t.generator.params.insert("rules".into(), json!([{ "zone": "wood", "slopeBelow": 0.9, "surface": "soil", "soil": "soil", "soilDepth": 50, "under": "limestone" }]));
    t.give_relief(Arc::new(Hills(vec!["wood".into()]))).unwrap();
    Some(s)
}

/// The cells of the nodes of one call, and which the card told sure.
fn made(gpu: &mut GpuTerrainGen, ctx: &GpuContext, nodes: &[[i32; 4]]) -> Vec<([u8; BRICK_CELLS], bool)> {
    let r = gpu.generate_nodes(ctx, nodes, None, None, true, None).expect("generate");
    (0..nodes.len())
        .map(|k| {
            let (st, slot) = (r.structure[k], r.slot[k]);
            let mut cells = [0u8; BRICK_CELLS];
            if st > 0 {
                cells.fill(st as u8);
            } else if st < 0 && slot >= 0 {
                cells.copy_from_slice(&r.cells[slot as usize * BRICK_CELLS..][..BRICK_CELLS]);
            } else if st < 0 {
                cells.fill((r.summary[k * 3 + 2] & 255) as u8);
            }
            (cells, st >= 0)
        })
        .collect()
}

#[test]
fn the_card_makes_the_given_ground_as_the_processor() {
    let Some(scene) = scene() else { return };
    let Some(ctx) = GpuContext::for_tests() else { return };
    let d = &scene.description;
    let spec = d.terrain.clone().unwrap();
    let mut gpu = GpuTerrainGen::from_terrain_spec(&ctx, &mut ShaderLibrary::new(ShaderLibrary::default_dir()), &spec, d.seed, &scene.palette).unwrap();
    let mut cpu = TerrainChunkJob::new(spec, d.seed, d.prefabs.clone(), scene.palette.clone());
    cpu.inside = false;
    // (its middle, 16.9 km away in its corner, over its edge)
    let mut nodes = Vec::new();
    for (x, z) in [(0i32, 0i32), (1_197_000, 1_194_500), (-1_200_100, 310_000)] {
        for k in 0..=9 {
            let size = 16i32 << k;
            for (dx, dz) in [(0, 0), (3, 1), (-2, 5)] {
                let y = Hills::height((x + dx * size) as f64, (z + dz * size) as f64) as i32;
                nodes.extend([-1, 0, 1].map(|up| [k, (x + dx * size).div_euclid(size), y.div_euclid(size) + up, (z + dz * size).div_euclid(size)]));
            }
        }
    }
    let (mut differ, mut matters) = (0, std::collections::BTreeSet::new());
    for (at, (cells, sure)) in nodes.iter().zip(made(&mut gpu, &ctx, &nodes)) {
        let mut want = [0u8; BRICK_CELLS];
        match cpu.generate_node(at[0] as u32, at[1], at[2], at[3], false).unwrap().content {
            NodeContent::Empty => {}
            NodeContent::Uniform(m) => want.fill(m),
            NodeContent::Detailed(b) => want.copy_from_slice(&*b),
        }
        let off = cells.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert!(!sure || off == 0, "node {at:?} told sure, {off} cells are not");
        assert!(off < 64, "node {at:?}: {off} cells differ");
        differ += off;
        matters.extend(want);
    }
    println!("{differ} cells of {} differ, matters {matters:?}", nodes.len() * BRICK_CELLS);
    assert!(differ * 2_000 < nodes.len() * BRICK_CELLS, "{differ} cells differ");
    assert!(matters.len() >= 5, "matters met: {matters:?}");
}

#[test]
fn a_tile_s_place_is_given_to_another_and_back() {
    let Some(scene) = scene() else { return };
    let Some(ctx) = GpuContext::for_tests() else { return };
    let d = &scene.description;
    let mut gpu = GpuTerrainGen::from_terrain_spec(&ctx, &mut ShaderLibrary::new(ShaderLibrary::default_dir()), &d.terrain.clone().unwrap(), d.seed, &scene.palette).unwrap();
    // (each node in tiles of its own: 10 m apart)
    let batch = |n: i32, count: i32| -> Vec<[i32; 4]> {
        (0..count)
            .map(|k| {
                let (x, z) = (-500_000 + 1_000 * (k % 40), 1_000 * (k / 40) + 60_000 * n);
                [1, x.div_euclid(32), (Hills::height(x as f64, z as f64) as i32).div_euclid(32), z.div_euclid(32)]
            })
            .collect()
    };
    let first = made(&mut gpu, &ctx, &batch(0, 300));
    let sent = gpu.tiles_sent();
    assert!((300..700).contains(&sent), "{sent} tiles for 300 nodes");
    assert!(made(&mut gpu, &ctx, &batch(0, 300)) == first && gpu.tiles_sent() == sent, "the same again: nothing sent");
    for n in 1..5 {
        made(&mut gpu, &ctx, &batch(n, 300));
    }
    let sent = gpu.tiles_sent();
    assert!(made(&mut gpu, &ctx, &batch(0, 300)) == first, "the first ones made again");
    assert!(gpu.tiles_sent() > sent, "their places were given to others");
    // (more than all its places in one batch: room is made)
    let many = made(&mut gpu, &ctx, &batch(0, 1_600));
    assert!(many[..300] == first[..], "the first ones among many");
}

/// The far plants keep out of the fresh water a game gives its land: a river 30 m wide goes bare through a wood whose every cell is crowned, but for the
/// rule that grows in it.
#[test]
fn far_plants_keep_out_of_the_fresh_water() {
    let Some(mut scene) = scene() else { return };
    let Some(ctx) = GpuContext::for_tests() else { return };
    let o = scene.description.terrain.as_ref().unwrap().origin;
    // (along x, at z = 400 m from the terrain's origin; its relief given before)
    let river = tp_scene::River { points: vec![[o[0] - 900.0, o[2] + 400.0, o[1] + 300.0, 15.0], [o[0] + 900.0, o[2] + 400.0, o[1] + 300.0, 15.0]] };
    scene.give_fresh_water(tp_scene::FreshWater { rivers: vec![river], lakes: Vec::new() }).unwrap();
    let d = &scene.description;
    let spec = d.terrain.clone().unwrap();
    let mut job = TerrainChunkJob::new(spec.clone(), d.seed, d.prefabs.clone(), scene.palette.clone());
    job.warm_probe().unwrap();
    let water = job.water_zone();
    assert!(water.is_some(), "its zone");
    let entry = scene.palette.material_index("foliage").or_else(|_| scene.palette.material_index("grass")).expect("a matter of plants");
    let mut crowned = |in_water: bool| {
        let mut gpu = GpuTerrainGen::from_terrain_spec(&ctx, &mut ShaderLibrary::new(ShaderLibrary::default_dir()), &spec, d.seed, &scene.palette).unwrap();
        let rule = tp_scene::scatter::CanopyRule {
            rule_index: 0,
            cover: 20.0,
            base: [-1e7, 1e7],
            sink: 0.0,
            crown: [0.0, 600.0],
            width: 500.0,
            zone: None,
            outside: None,
            density: None,
            entry,
            carpet: entry,
            on: Vec::new(),
            slope: [0.0, 90.0],
            max_dim: 600,
            in_water,
        };
        gpu.set_canopy(&[rule], water, 8);
        let (k, size) = (8, 16i32 << 8);
        let (mut nodes, mut places) = (Vec::new(), Vec::new());
        for bx in -2..=2 {
            for bz in 6..=13 {
                let y = Hills::height(((bx * 2 + 1) * size / 2) as f64, ((bz * 2 + 1) * size / 2) as f64) as i32;
                for up in [-1, 0, 1, 2] {
                    nodes.push([k, bx, y.div_euclid(size) + up, bz]);
                    places.push((bx, bz));
                }
            }
        }
        // (by how far a column is from the river's middle: how many, how many crowned)
        let mut seen = std::collections::BTreeMap::new();
        for (&(bx, bz), (cells, _)) in places.iter().zip(made(&mut gpu, &ctx, &nodes)) {
            for (c, _) in cells.iter().enumerate().filter(|(_, m)| **m == entry) {
                seen.insert((bx, bz, c & 15, c >> 8), ());
            }
        }
        let far = |bz: i32, z: i32| ((f64::from(bz * 16 + z) + 0.5) * 2.56 - 400.0).abs();
        let share = |lo: f64, hi: f64| {
            let all: Vec<_> = (-2..=2).flat_map(|bx| (6..=13).flat_map(move |bz| (0..256).map(move |c| (bx, bz, c & 15, c >> 4)))).filter(|c| (lo..hi).contains(&far(c.1, c.3 as i32))).collect();
            all.iter().filter(|c| seen.contains_key(*c)).count() as f64 / all.len() as f64
        };
        [share(0.0, 12.0), share(12.0, 30.0), share(35.0, 1e9)]
    };
    let (dry, wet) = (crowned(false), crowned(true));
    println!("crowned, from the river's middle to 12 m, to 30 m, past 35 m: {dry:.2?}; a rule that grows in it {wet:.2?}");
    assert!(dry[0] < 0.02 && dry[2] > 0.9, "{dry:?}");
    assert!(wet[0] > 0.9 && wet[2] > 0.9, "{wet:?}");
}
