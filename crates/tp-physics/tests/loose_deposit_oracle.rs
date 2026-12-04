//! Landed grains laid as the oracle's (`granular.ts:deposit`, `tools/oracle/dump_loose_deposit.mjs`: its own code on a stub ground of
//! voxels over a heightfield with a raised block, a pit, a ramp and a thin wall): 150 grains one after the other, every cell laid
//! (its voxel and matter, in order) and every grain falling on from a heap the oracle's.

use std::collections::HashMap;

use glam::{DVec3, IVec3};
use serde_json::Value;
use tp_physics::granular::{Grain, Granular};
use tp_physics::{GrainWorld, Space};
use tp_voxel::Palette;

fn floor_at(x: i64, z: i64) -> i64 {
    if (20..40).contains(&x) && (0..30).contains(&z) {
        return 12;
    }
    if (-30..-10).contains(&x) && (-20..0).contains(&z) {
        return -25;
    }
    if (50..52).contains(&x) && (-40..40).contains(&z) {
        return 40;
    }
    if (-60..-40).contains(&x) {
        return (x + 60).div_euclid(2);
    }
    0
}

fn vox(v: f64) -> i64 {
    (v / 0.01).floor() as i64
}

#[derive(Default)]
struct Grid {
    laid: HashMap<(i64, i64, i64), u8>,
    placed: Vec<[i64; 4]>,
    spawned: Vec<(DVec3, Vec<u8>, u8)>,
}

impl GrainWorld for Grid {
    fn get(&mut self, _: Space, _: i32, _: i32, _: i32) -> u8 {
        0
    }
    fn matter(&mut self, _: Space, _: i32, _: i32, _: i32) -> u8 {
        0
    }
    fn set(&mut self, _: Space, _: i32, _: i32, _: i32, _: u8) -> bool {
        false
    }
    fn world(&self, _: Space, x: f64, y: f64, z: f64) -> DVec3 {
        DVec3::new(x, y, z)
    }

    fn solid(&mut self, p: DVec3) -> bool {
        let (i, j, k) = (vox(p.x), vox(p.y), vox(p.z));
        j < floor_at(i, k) || self.laid.contains_key(&(i, j, k))
    }

    fn place(&mut self, p: DVec3, m: u8) -> Option<(Space, IVec3)> {
        if self.solid(p) {
            return None;
        }
        let (i, j, k) = (vox(p.x), vox(p.y), vox(p.z));
        self.laid.insert((i, j, k), m);
        self.placed.push([i, j, k, m as i64]);
        Some((None, IVec3::new(i as i32, j as i32, k as i32)))
    }

    fn spawned(&mut self, g: &Grain) -> bool {
        self.spawned.push((g.p0, g.cells(), g.fell));
        false
    }
}

#[test]
fn landed_grains_are_laid_as_the_oracles() {
    let golden: Value = serde_json::from_str(include_str!("data/loose-deposit.json")).unwrap();
    let mut grid = Grid::default();
    let mut granular = Granular::new(&Palette::new());
    let (mut cells, mut falls) = (0, 0);
    for (k, g) in golden["grains"].as_array().unwrap().iter().enumerate() {
        let p = DVec3::new(g["p"][0].as_f64().unwrap(), g["p"][1].as_f64().unwrap(), g["p"][2].as_f64().unwrap());
        let ms: Vec<u8> = g["ms"].as_array().unwrap().iter().map(|m| m.as_u64().unwrap() as u8).collect();
        grid.placed.clear();
        grid.spawned.clear();
        let grain = Grain { pos: p, material: ms[0], count: ms.len() as u32, matters: ms, fell: g["fell"].as_u64().unwrap() as u8, ..Grain::default() };
        granular.deposit(&mut grid, &grain, usize::MAX, 0, &[]);
        let want: Vec<[i64; 4]> = g["placed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| [c[0].as_i64().unwrap(), c[1].as_i64().unwrap(), c[2].as_i64().unwrap(), c[3].as_i64().unwrap()])
            .collect();
        assert_eq!(grid.placed, want, "cells laid by grain {k}");
        let spawned = g["spawned"].as_array().unwrap();
        assert_eq!(grid.spawned.len(), spawned.len(), "grains falling on from grain {k}");
        for ((q, ms, fell), s) in grid.spawned.iter().zip(spawned) {
            assert_eq!(q.to_array(), [s["p"][0].as_f64().unwrap(), s["p"][1].as_f64().unwrap(), s["p"][2].as_f64().unwrap()], "from grain {k}");
            let want_ms: Vec<u8> = s["ms"].as_array().unwrap().iter().map(|m| m.as_u64().unwrap() as u8).collect();
            assert_eq!((ms, *fell as u64), (&want_ms, s["fell"].as_u64().unwrap()), "falling on from grain {k}");
        }
        cells += want.len();
        falls += spawned.len();
    }
    println!("{cells} cells laid and {falls} grains falling on, as the oracle's");
}
