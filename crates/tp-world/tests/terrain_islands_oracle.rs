//! The terrain's island search against the oracle's (`volume.ts:terrainIslands`, `tools/oracle/dump_terrain_islands.mjs`): the same islands
//! in the same order, each the same cells in the same order.

use std::path::Path;

use glam::IVec3;
use rustc_hash::FxHashSet;
use serde_json::Value;
use tp_voxel::NodeContent;
use tp_world::terrain_islands::{Cells, HELD, IslandView, terrain_islands};

const N: i32 = 128;

/// The dump's ground.
struct Ground {
    bricks: Vec<Box<[u8; 4096]>>,
    edited: FxHashSet<IVec3>,
    run: Vec<i32>,
}

fn brick_index(b: IVec3) -> usize {
    (b.x + 8 * (b.y + 8 * b.z)) as usize
}

fn cell_index(p: IVec3) -> usize {
    ((p.x & 15) + 16 * (p.y & 15) + 256 * (p.z & 15)) as usize
}

impl Ground {
    fn get(&self, p: IVec3) -> u8 {
        self.bricks[brick_index(p >> 4)][cell_index(p)]
    }
}

struct View<'a>(&'a Ground);

fn outside(b: IVec3) -> bool {
    b.x < 0 || b.z < 0 || b.x > 7 || b.z > 7 || b.y < 0
}

impl<'a> IslandView<'a> for View<'a> {
    fn cells(&mut self, b: IVec3) -> Cells<'a> {
        if outside(b) {
            return Cells::All(HELD);
        }
        if b.y > 7 {
            return Cells::All(0);
        }
        let c = &self.0.bricks[brick_index(b)];
        if c.iter().all(|&m| m == c[0]) { Cells::All(c[0]) } else { Cells::Each(c) }
    }
    fn edited(&mut self, b: IVec3) -> bool {
        self.0.edited.contains(&b)
    }
    fn anchored(&mut self, p: IVec3) -> bool {
        p.y < self.0.run[(p.x + N * p.z) as usize]
    }
    fn brick_anchored(&mut self, b: IVec3) -> bool {
        outside(b) || (0..256).any(|i| b.y * 16 < self.0.run[(b.x * 16 + (i & 15) + N * (b.z * 16 + (i >> 4))) as usize])
    }
}

#[test]
fn the_terrains_islands_are_the_oracles() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/terrain/islands-golden.json");
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut large = 0;
    for (n, case) in cases.as_array().unwrap().iter().enumerate() {
        let mut g = Ground { bricks: vec![Box::new([0; 4096]); 512], edited: FxHashSet::default(), run: vec![0; (N * N) as usize] };
        for z in 0..N {
            for x in 0..N {
                for y in 0..60 + ((x * 5 + z * 3) & 31) {
                    let p = IVec3::new(x, y, z);
                    g.bricks[brick_index(p >> 4)][cell_index(p)] = 1 + (((x >> 4) + (y >> 4) + (z >> 4)) % 5) as u8;
                }
            }
        }
        let mut removed = Vec::new();
        for b in case["boxes"].as_array().unwrap() {
            let b: Vec<i32> = b.as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
            let (t, keep) = (b[6], b[7]);
            for z in b[2] - t..b[5] + t {
                for y in b[1] - t..b[4] + t {
                    for x in b[0] - t..b[3] + t {
                        let p = [x, y, z];
                        let out: Vec<i32> = (0..3)
                            .filter_map(|a| if p[a] < b[a] { Some(2 * a as i32) } else { (p[a] >= b[a + 3]).then_some(2 * a as i32 + 1) })
                            .collect();
                        if out.is_empty() || out == [keep] {
                            continue;
                        }
                        let p = IVec3::from_array(p);
                        if g.get(p) != 0 {
                            g.bricks[brick_index(p >> 4)][cell_index(p)] = 0;
                            g.edited.insert(p >> 4);
                            removed.push(p);
                        }
                    }
                }
            }
        }
        for z in 0..N {
            for x in 0..N {
                g.run[(x + N * z) as usize] = (0..N).find(|&y| g.get(IVec3::new(x, y, z)) == 0).unwrap_or(N);
            }
        }
        assert_eq!(removed.len() as u64, case["removed"].as_u64().unwrap(), "case {n}: the same ground");
        let islands: Vec<(u64, u32)> = terrain_islands(&mut View(&g), &tp_world::taken::Taken { cells: removed.clone(), ..Default::default() })
            .iter()
            .map(|i| {
                let (mut h, mut count) = (0x811c_9dc5u32, 0u64);
                for (at, content) in &i.bricks {
                    for c in 0..4096 {
                        let m = match content {
                            NodeContent::Detailed(d) => d[c as usize],
                            NodeContent::Uniform(m) => *m,
                            NodeContent::Empty => 0,
                        };
                        if m != 0 {
                            count += 1;
                            for v in [at.x * 16 + (c & 15), at.y * 16 + ((c >> 4) & 15), at.z * 16 + (c >> 8), i32::from(m)] {
                                h = (h ^ v as u32).wrapping_mul(16_777_619);
                            }
                        }
                    }
                }
                assert_eq!(count, i.count);
                (count, h)
            })
            .collect();
        let want: Vec<(u64, u32)> =
            case["islands"].as_array().unwrap().iter().map(|i| (i[0].as_u64().unwrap(), i[1].as_u64().unwrap() as u32)).collect();
        assert_eq!(islands, want, "case {n}");
        large += want.iter().filter(|i| i.0 > 40_000).count();
    }
    assert!(large > 1, "{large} large islands");
}
