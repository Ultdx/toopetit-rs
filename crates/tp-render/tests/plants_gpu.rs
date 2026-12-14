//! Scattered plants stamped by the GPU generator are those the CPU stamps, cell for cell but for a hair at their cells' edges: upright as
//! ever, of every size and tint, leaning with the ground, at each level that holds them (`gen-parity` compares the relief alone).
//!
//! `SCENE=<id> AT=<x,z>` for another scene's.

use std::path::Path;

use rustc_hash::FxHashMap;
use tp_render::terrain_gen::{GpuNodeInstance, GpuVariant};
use tp_render::{GpuContext, GpuTerrainGen, ShaderLibrary};
use tp_scene::{FsAssetSource, TerrainChunkJob, VariantCells, VariantGrid, load_scene};
use tp_voxel::{BRICK_CELLS, NodeContent, SparseVolume, brick_normals, decode_normal};

fn env(name: &str, otherwise: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| otherwise.into())
}

/// What the generator reads of a variant: its cells, its occupied bricks, its reduced levels, its normals.
struct Variant {
    volume: std::sync::Arc<SparseVolume>,
    grid: VariantGrid,
    levels: FxHashMap<u32, VariantCells>,
    normals: FxHashMap<u32, [u8; 1024]>,
}

#[test]
fn the_gpu_stamps_the_plants_the_cpu_does() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("scenes not found: skipped");
    }
    let ctx = GpuContext::new_headless().expect("headless wgpu context");
    let mut shaders = ShaderLibrary::new(ShaderLibrary::default_dir());
    for (id, at) in [(env("SCENE", "test-plants"), env("AT", "30,-20")), ("test-river".into(), "150,-180".into())] {
        let at: Vec<f64> = at.split(',').map(|v| v.parse().unwrap()).collect();
        let s = load_scene(&id, &FsAssetSource::new(dir)).unwrap();
        let d = &s.description;
        let spec = d.terrain.clone().unwrap();
        let mut gpu = GpuTerrainGen::from_terrain_spec(&ctx, &mut shaders, &spec, d.seed, &s.palette).unwrap();
        let mut job = TerrainChunkJob::new(spec.clone(), d.seed, d.prefabs.clone(), s.palette.clone());
        job.warm_probe().unwrap();
        let (x, z) = ((at[0] - spec.origin[0]) * 100.0, (at[1] - spec.origin[2]) * 100.0);
        let found = job.instances_in([x - 900.0, -1e6, z - 900.0], [x + 900.0, 1e6, z + 900.0]);
        assert!(found.len() > 40, "{id}: {} plants", found.len());
        println!("{id}: {} plants, {} leaning", found.len(), found.iter().filter(|i| i.lean != [0, 0]).count());

        // (each level's nodes about the middle of some plants of each rule, the leaning ones first)
        let mut nodes: Vec<[i32; 4]> = Vec::new();
        let mut picked: FxHashMap<usize, usize> = FxHashMap::default();
        let mut order: Vec<_> = found.iter().collect();
        order.sort_by_key(|i| std::cmp::Reverse(i.lean.map(|v| v.unsigned_abs()).into_iter().max()));
        for i in order {
            let n = picked.entry(i.rule_index).or_default();
            *n += 1;
            if *n > 10 {
                continue;
            }
            for k in 0..6 {
                let size = (16 << k) as f64;
                for up in [0.05, 0.5, 0.9] {
                    let p = [0.5 * (i.lo[0] + i.hi[0]), i.lo[1] + up * (i.hi[1] - i.lo[1]), 0.5 * (i.lo[2] + i.hi[2])];
                    let b = p.map(|v| (v / size).floor() as i32);
                    let node = [k, b[0], b[1], b[2]];
                    if !nodes.contains(&node) {
                        nodes.push(node);
                    }
                }
            }
        }
        let mut slots: FxHashMap<(usize, i32), u32> = FxHashMap::default();
        let mut variants: Vec<Variant> = Vec::new();
        let mut lists: Vec<Vec<GpuNodeInstance>> = Vec::new();
        for &[k, bx, by, bz] in &nodes {
            let size = (16 << k) as f64;
            let lo = [bx as f64 * size, by as f64 * size, bz as f64 * size];
            let list = job.instances_in(lo, lo.map(|v| v + size));
            lists.push(
                list.iter()
                    .map(|i| {
                        let key = job.same_variant((i.rule_index, i.seed));
                        let slot = *slots.entry(key).or_insert_with(|| {
                            let volume = job.variant_volume(key.0, key.1, false).unwrap();
                            let normals = volume
                                .bricks
                                .iter()
                                .map(|(bk, b)| {
                                    let o = bk.coords().map(|c| c as i32 * 16);
                                    (bk.0, brick_normals(&b.cells, |x, y, z| volume.get(o[0] + x, o[1] + y, o[2] + z) != 0, 0xff, None, None, None))
                                })
                                .collect();
                            let levels = (2..=10).map(|l| (l, job.variant_cells(key.0, key.1, 1 << l).unwrap())).collect();
                            variants.push(Variant { grid: job.variant_grid(key.0, key.1).unwrap(), volume, levels, normals });
                            variants.len() as u32 - 1
                        });
                        GpuNodeInstance {
                            slot,
                            position: i.p,
                            cos: i.cos,
                            sin: i.sin,
                            lo: i.lo,
                            hi: i.hi,
                            rule_index: i.rule_index as i32,
                            col_x: i.col_x,
                            col_z: i.col_z,
                            inst_index: i.index,
                            lean: i.lean,
                        }
                    })
                    .collect(),
            );
        }
        let given: Vec<Option<GpuVariant<'_>>> = variants
            .iter()
            .map(|v| {
                Some(GpuVariant {
                    volume: Some(&v.volume),
                    occupied: Some(&v.grid),
                    full_dims: None,
                    reduced: v.levels.iter().map(|(&k, c)| (k, c)).collect(),
                    covers: FxHashMap::default(),
                    normals: Some(&v.normals),
                })
            })
            .collect();
        gpu.set_variants(&ctx, &given, false);
        let refs: Vec<&[GpuNodeInstance]> = lists.iter().map(Vec::as_slice).collect();
        let made = gpu.generate_nodes(&ctx, &nodes, Some(&refs), None, !job.inside, None).unwrap();

        let (mut plants, mut differ) = ([0usize; 6], [0usize; 6]);
        let (mut normals, mut turned) = (0usize, 0usize);
        for (n, &[k, bx, by, bz]) in nodes.iter().enumerate() {
            let cells = |c: NodeContent| match c {
                NodeContent::Empty => [0u8; BRICK_CELLS],
                NodeContent::Uniform(m) => [m; BRICK_CELLS],
                NodeContent::Detailed(b) => *b,
            };
            let (bare, cpu) = (cells(job.generate_node(k as u32, bx, by, bz, false).unwrap().content), cells(job.generate_node(k as u32, bx, by, bz, true).unwrap().content));
            let st = made.structure[n];
            let at = made.slot[n] as usize;
            let gpu: [u8; BRICK_CELLS] = match (st, made.slot[n]) {
                (0.., _) => [st as u8; BRICK_CELLS],
                (_, 0..) => made.cells[at * BRICK_CELLS..(at + 1) * BRICK_CELLS].try_into().unwrap(),
                _ => [(made.summary[n * 3 + 2] & 255) as u8; BRICK_CELLS],
            };
            for c in 0..BRICK_CELLS {
                plants[k as usize] += (cpu[c] != bare[c]) as usize;
                differ[k as usize] += (cpu[c] != gpu[c]) as usize;
            }
            // (the normals of a lone plant's cells at 1 cm, those open to the air of the blocks whose neighbours are in the node: its
            // variant's, turned as its object turns them)
            if k == 0 && st < 0 && made.slot[n] >= 0 && refs[n].len() == 1 && bare == [0; BRICK_CELLS] {
                let lo = [bx, by, bz].map(|b| b as f64 * 16.0);
                let i = job.instances_in(lo, lo.map(|v| v + 16.0)).remove(0);
                let v = &variants[refs[n][0].slot as usize];
                for j in (0..512usize).filter(|j| [j & 7, j >> 3 & 7, j >> 6].iter().all(|b| (1..7).contains(b))) {
                    let [a, b] = [0, 1].map(|o| made.normals[at * 1536 + 2 * j + o]);
                    if a == 0 {
                        continue;
                    }
                    let got = decode_normal(a, b);
                    let mut want = tp_math::DVec3::ZERO;
                    for c in 0..8 {
                        let cell = [2 * (j & 7) + (c & 1), 2 * (j >> 3 & 7) + (c >> 1 & 1), 2 * (j >> 6) + (c >> 2)];
                        let k = cell[0] + 16 * cell[1] + 256 * cell[2];
                        if cpu[k] == 0 || [k - 1, k + 1, k - 16, k + 16, k - 256, k + 256].iter().all(|&n| cpu[n] != 0) {
                            continue;
                        }
                        let q = i.turn.to_plant([0, 1, 2].map(|a| lo[a] + cell[a] as f64 + 0.5 - i.p[a])).map(|c| c.floor() as i32);
                        let Some(b) = v.normals.get(&tp_voxel::BrickKey::new(q[0] as u32 >> 4, q[1] as u32 >> 4, q[2] as u32 >> 4).0) else { continue };
                        let o = 2 * (((q[0] & 15) >> 1) + 8 * ((q[1] & 15) >> 1) + 64 * ((q[2] & 15) >> 1)) as usize;
                        if b[o] != 0 {
                            let n = decode_normal(b[o], b[o + 1]);
                            want += tp_math::DVec3::from_array(i.turn.to_terrain([n[0] as f64, n[1] as f64, n[2] as f64]));
                        }
                    }
                    if want.length() > 0.5 {
                        normals += 1;
                        // (two bytes a normal)
                        turned += (want.normalize().dot(tp_math::DVec3::new(got[0] as f64, got[1] as f64, got[2] as f64)) < 0.95) as usize;
                    }
                }
            }
        }
        println!("{id}: cells of plants by level {plants:?}, different on the GPU {differ:?}; {normals} normals, {turned} otherwise turned");
        for k in 0..6 {
            assert!(plants[k] > 100, "{id}, level {k}: {} cells of plants", plants[k]);
            // (an f32 is a hair off where a cell's middle falls on a plant's cell's edge)
            assert!(differ[k] * 250 <= plants[k] + 250, "{id}, level {k}: {} of {} cells differ", differ[k], plants[k]);
        }
        assert!(normals > 300 && turned * 50 < normals, "{id}: {turned} of {normals} normals");
    }
}
