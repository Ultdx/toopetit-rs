//! Displaced rock is lit by the way its cells face, on the card as on the processor: where the rules move a wall by several voxels from one bed or block to the
//! next, the plane of the surface is read across the step and faces neither side of it. Squares of 2 cm, light in the shade and dark in the sun, stood there.

use std::path::Path;

use tp_render::{GpuContext, GpuTerrainGen, ShaderLibrary};
use tp_scene::{FsAssetSource, TerrainChunkJob, load_scene};
use tp_voxel::{BRICK_CELLS, NodeContent, decode_normal};

/// The way out of the cells about the block of 2³ cells at `b`, those of its open cells together; none for one at the brick's border, whose cells are not here.
fn way_out(cells: &[u8], b: [usize; 3]) -> Option<[f32; 3]> {
    if b.iter().any(|&v| v == 0 || v == 7) {
        return None;
    }
    let full = |p: [i32; 3]| cells[(p[0] + 16 * p[1] + 256 * p[2]) as usize] != 0;
    let mut sum = [0.0f32; 3];
    for c in 0..8 {
        let p = [0, 1, 2].map(|a| (2 * b[a] + (c >> a & 1)) as i32);
        let beside = |a: usize, d: i32| full(std::array::from_fn(|k| p[k] + if k == a { d } else { 0 }));
        if !full(p) || (0..3).all(|a| beside(a, 1) && beside(a, -1)) {
            continue;
        }
        let mut g = [0.0f32; 3];
        for d in (0..27).map(|k| [k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1]).filter(|d| *d != [0; 3]) {
            if full(std::array::from_fn(|a| p[a] + d[a])) {
                let far = d.iter().map(|v| v * v).sum::<i32>() as f32;
                (0..3).for_each(|a| g[a] -= d[a] as f32 / far);
            }
        }
        let l = g.iter().map(|v| v * v).sum::<f32>().sqrt();
        if l > 1e-4 {
            (0..3).for_each(|a| sum[a] += g[a] / l);
        }
    }
    let l = sum.iter().map(|v| v * v).sum::<f32>().sqrt();
    (l > 1e-4).then(|| sum.map(|v| v / l))
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|k| a[k] * b[k]).sum()
}

#[test]
fn a_rock_is_lit_as_its_cells_face() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let Some(ctx) = GpuContext::for_tests() else { return };
    // (columns of 64 voxels a side: cliffs, the borders of several rocks)
    for (scene, places) in [("test-cliffs", &[[3, -60], [-8, 4], [12, 12], [2, 0]][..]), ("test-rocks", &[[3, -60], [3, -20], [4, -19], [3, 23], [4, 24], [3, 40]])] {
        let scene_ = load_scene(scene, &FsAssetSource::new(dir)).unwrap();
        let d = &scene_.description;
        let mut spec = d.terrain.clone().unwrap();
        spec.scatter = None;
        let mut gpu = GpuTerrainGen::from_terrain_spec(&ctx, &mut ShaderLibrary::new(ShaderLibrary::default_dir()), &spec, d.seed, &scene_.palette).unwrap();
        let mut cpu = TerrainChunkJob::new(spec, d.seed, d.prefabs.clone(), scene_.palette.clone());
        cpu.inside = false;
        let mut nodes = Vec::new();
        for &[cx, cz] in places {
            let (base, column) = cpu.generate_column_whole(cx, cz).unwrap();
            for k in 0..3 {
                let size = 16i32 << k;
                for y in base.div_euclid(size)..=(base + column.dims.y).div_euclid(size) {
                    nodes.extend((0..(4 >> k) * (4 >> k)).map(|n| [k, (cx * 64).div_euclid(size) + n % (4 >> k), y, (cz * 64).div_euclid(size) + n / (4 >> k)]));
                }
            }
        }
        let made = gpu.generate_nodes(&ctx, &nodes, None, None, true, None).expect("generate");
        let probe = cpu.tree_relief(0, 0, 0).unwrap();
        // (blocks of the walls the rules move, the relief's own being lit by its heights; those the card gives another normal, those lit away from the way their
        // cells face: the processor's, the card's)
        let (mut seen, mut other, mut away) = (0usize, 0usize, [0usize; 2]);
        for (n, at) in nodes.iter().enumerate() {
            let node = cpu.generate_node(at[0] as u32, at[1], at[2], at[3], false).unwrap();
            let (NodeContent::Detailed(cells), Some(told), slot) = (&node.content, &node.normals, made.slot[n]) else { continue };
            if made.structure[n] >= 0 || slot < 0 {
                continue;
            }
            if made.cells[slot as usize * BRICK_CELLS..][..BRICK_CELLS] != cells[..] {
                continue;
            }
            let card = &made.normals[slot as usize * 1536..][..1024];
            for j in 0..512 {
                let Some(way) = way_out(&cells[..], [j & 7, j >> 3 & 7, j >> 6]) else { continue };
                let [x, z] = [(1, j & 7), (3, j >> 6)].map(|(a, b)| f64::from((16 * at[a] + 2 * b as i32 + 1) << at[0]));
                if way[1].abs() > 0.8 || !probe.displaced_at(x, z) {
                    continue;
                }
                let [a, b] = [&told[..], card].map(|n| decode_normal(n[2 * j], n[2 * j + 1]));
                seen += 1;
                other += usize::from(dot(a, b) < 0.98);
                away[0] += usize::from(dot(a, way) < 0.88);
                away[1] += usize::from(dot(b, way) < 0.88);
            }
        }
        println!("{scene}: {seen} blocks of rock, {other} lit otherwise by the card, {away:?} away from the way their cells face");
        assert!(seen > 1_500, "{seen} blocks of rock");
        assert!(other * 200 < seen, "{other} of {seen} lit otherwise by the card than by the processor");
        assert!(away.iter().all(|a| a * 50 < seen), "{away:?} of {seen} lit away from the way their cells face");
    }
}
