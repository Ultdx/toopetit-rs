//! The plants of `scenes/test-plants.json`, drawn cell by cell at 1 cm: a mastic bush, a young pine, a mat of fescue, a handful of gravel
//! (`scenes/models/{mastic,young-pine,fescue,pebbles}.vox.json.gz`). Leaves, needles and blades are a cell thick, twigs too: what a size
//! drawn for each plant (`scale`) must keep whole. What a game that makes its plants in cells writes.
//!
//! cargo run --release -p tp-scene --example plant_models

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::io::Write;
use std::path::Path;

use serde_json::json;
use tp_math::{DVec3, Mulberry32};
use tp_scene::models::ModelPartData;
use tp_scene::models::cells::pack_part;

/// A model being drawn: its colours, and each cell's.
struct Plant {
    colours: Vec<(&'static str, [f64; 3])>,
    cells: BTreeMap<[i32; 3], u8>,
    rng: Mulberry32,
}

impl Plant {
    fn new(seed: i32, colours: &[(&'static str, [f64; 3])]) -> Self {
        Self { colours: colours.to_vec(), cells: BTreeMap::new(), rng: Mulberry32::new(seed) }
    }

    fn draw(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.rng.next_f64()
    }

    fn way(&mut self) -> DVec3 {
        let (a, y) = (self.draw(0.0, TAU), self.draw(-1.0, 1.0));
        let r = (1.0 - y * y).sqrt();
        DVec3::new(r * a.cos(), y, r * a.sin())
    }

    /// The cell at `p` (none under the ground line); the wood keeps its place.
    fn put(&mut self, p: DVec3, m: u8) {
        if p.y >= 0.0 {
            let c = self.cells.entry(p.floor().as_ivec3().to_array()).or_insert(m);
            *c = (*c).min(m);
        }
    }

    fn ball(&mut self, c: DVec3, r: DVec3, m: u8) {
        let n = (r + 1.0).ceil().as_ivec3();
        for z in -n.z..=n.z {
            for y in -n.y..=n.y {
                for x in -n.x..=n.x {
                    let p = (c + DVec3::new(x as f64, y as f64, z as f64)).floor() + 0.5;
                    if ((p - c) / r).length_squared() <= 1.0 {
                        self.put(p, m);
                    }
                }
            }
        }
    }

    /// A branch from `a` to `b` by way of `by`, its radius from `r0` to `r1`.
    fn branch(&mut self, a: DVec3, by: DVec3, b: DVec3, r0: f64, r1: f64, m: u8) {
        let n = ((a.distance(by) + by.distance(b)) * 1.6).ceil() as i32;
        for k in 0..=n {
            let t = k as f64 / n as f64;
            let p = a.lerp(by, t).lerp(by.lerp(b, t), t);
            let r = r0 + (r1 - r0) * t;
            if r < 0.8 { self.put(p, m) } else { self.ball(p, DVec3::splat(r), m) }
        }
    }

    /// A leaf a cell thick from `p` along `d`, `long` by `wide`.
    fn leaf(&mut self, p: DVec3, d: DVec3, long: f64, wide: f64, m: u8) {
        let d = d.normalize_or(DVec3::Y);
        let side = d.cross(DVec3::Y).normalize_or(DVec3::X);
        let n = (long * 1.8).ceil() as i32;
        for i in 0..=n {
            let t = i as f64 / n as f64;
            let half = 0.5 * wide * (1.0 - (2.0 * t - 0.9).powi(2)).max(0.0).sqrt();
            let k = (half * 1.8).ceil() as i32;
            for j in -k..=k {
                self.put(p + d * (long * t) + side * (half * j as f64 / k.max(1) as f64) - DVec3::Y * (1.5 * t * t), m);
            }
        }
    }

    fn write(&self, dir: &Path, name: &str) {
        let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
        for c in self.cells.keys() {
            for a in 0..3 {
                (lo[a], hi[a]) = (lo[a].min(c[a]), hi[a].max(c[a] + 1));
            }
        }
        // (its box about its stem: it is turned about its middle)
        for a in [0, 2] {
            let reach = (-lo[a]).max(hi[a]);
            (lo[a], hi[a]) = (-reach, reach);
        }
        let cells: Vec<([i32; 3], u8)> = self.cells.iter().map(|(c, &m)| ([c[0] - lo[0], c[1] - lo[1], c[2] - lo[2]], m)).collect();
        let dims = [0, 1, 2].map(|a| hi[a] - lo[a]);
        let whole = ModelPartData { name: name.into(), bone: -1, parent: -1, lo: [0; 3], dims, count: 0, bricks: Vec::new() };
        let part = pack_part(&whole, &cells);
        let (palette, colors): (Vec<_>, Vec<_>) = self.colours.iter().copied().unzip();
        let file = json!({ "format": "voxel-model/1", "matter": "foliage", "model": {
            "cell": 0.01, "scale": 1.0, "origin": [0.0, 0.0, 0.0], "dims": dims, "palette": palette, "colors": colors,
            "parts": [part], "skeleton": null, "stats": { "cells": cells.len() }
        } });
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
        gz.write_all(serde_json::to_string(&file).unwrap().as_bytes()).unwrap();
        let bytes = gz.finish().unwrap();
        std::fs::write(dir.join(format!("{name}.vox.json.gz")), &bytes).unwrap();
        println!("{name}: {} cells in {dims:?}, {} KB", cells.len(), bytes.len() / 1024);
    }
}

/// A dome of small leathery leaves on many stems from one foot.
fn mastic() -> Plant {
    let mut p = Plant::new(11, &[("plant-bark", [0.16, 0.1, 0.06]), ("mastic-dark", [0.05, 0.085, 0.018]), ("mastic", [0.11, 0.17, 0.03]), ("mastic-light", [0.27, 0.33, 0.06])]);
    let foot = DVec3::new(0.5, 0.0, 0.5);
    for _ in 0..34 {
        let (a, out) = (p.draw(0.0, TAU), p.draw(0.15, 1.0));
        let (far, high) = (58.0 * out.sqrt(), 74.0 * (1.0 - 0.62 * out * out) + p.draw(-8.0, 6.0));
        let tip = foot + DVec3::new(far * a.cos(), high, far * a.sin());
        let by = foot + DVec3::new(0.3 * far * a.cos(), 0.62 * high, 0.3 * far * a.sin());
        p.branch(foot, by, tip, 1.5, 0.5, 1);
        for _ in 0..15 {
            let t = p.draw(0.35, 1.0);
            let at = foot.lerp(by, t).lerp(by.lerp(tip, t), t);
            let way = (p.way() + (at - foot).normalize() * 0.9 + DVec3::Y * 0.2).normalize();
            let twig = at + way * p.draw(5.0, 13.0);
            p.branch(at, at.lerp(twig, 0.5) + DVec3::Y, twig, 0.5, 0.5, 1);
            for k in 0..9 {
                let side = p.way() + way * 0.7 + DVec3::Y * 0.25;
                let light = (at.y / 80.0 + p.draw(-0.35, 0.35)).clamp(0.0, 0.99);
                let m = [2, 3, 3, 4][(light * 4.0) as usize];
                let from = at.lerp(twig, 0.3 + 0.7 * k as f64 / 8.0);
                let long = p.draw(4.0, 7.0);
                p.leaf(from, side, long, 0.45 * long, m);
            }
        }
    }
    p
}

/// A pine of three metres: a trunk, whorls of boughs that rise at their ends, tufts of needles.
fn pine() -> Plant {
    let mut p = Plant::new(23, &[("pine-bark", [0.25, 0.15, 0.09]), ("pine-dark", [0.05, 0.09, 0.02]), ("pine", [0.13, 0.19, 0.03]), ("pine-light", [0.3, 0.36, 0.06])]);
    let at = |y: f64| DVec3::new(0.5 + 7.0 * (y / 300.0 * 2.6).sin(), y, 0.5 + 4.0 * (y / 300.0 * 4.0).sin());
    for k in 0..=300 {
        let y = k as f64;
        p.ball(at(y), DVec3::splat(6.2 - 4.6 * y / 300.0), 1);
    }
    let tuft = |p: &mut Plant, c: DVec3, way: DVec3, r: f64| {
        for _ in 0..46 {
            let d = (p.way() + way * 0.8 + DVec3::Y * 0.35).normalize();
            let light = (0.45 + 0.4 * d.y + p.draw(-0.3, 0.3)).clamp(0.0, 0.99);
            let m = [2, 3, 3, 4][(light * 4.0) as usize];
            let long = r * p.draw(0.7, 1.1);
            let n = (long * 1.5) as i32;
            for k in 0..=n {
                p.put(c + d * (long * k as f64 / n as f64), m);
            }
        }
    };
    let mut y = 85.0f64;
    while y < 296.0 {
        let boughs = p.draw(4.0, 6.5) as i32;
        let turn = p.draw(0.0, TAU);
        for b in 0..boughs {
            let a = turn + TAU * b as f64 / boughs as f64 + p.draw(-0.3, 0.3);
            let far = (1.0 - ((y - 60.0) / 250.0).powi(2)).max(0.06).sqrt() * p.draw(70.0, 112.0);
            let out = DVec3::new(a.cos(), 0.0, a.sin());
            let (from, tip) = (at(y), at(y) + out * far + DVec3::Y * (0.3 * far));
            let by = at(y) + out * (0.55 * far) + DVec3::Y * (0.02 * far);
            p.branch(from, by, tip, 2.1, 0.6, 1);
            for _ in 0..(far / 7.0) as i32 {
                let t = p.draw(0.35, 1.0);
                let on = from.lerp(by, t).lerp(by.lerp(tip, t), t);
                let way = (p.way() * 0.8 + out + DVec3::Y * 0.5).normalize();
                let end = on + way * p.draw(6.0, 22.0) * (1.1 - 0.5 * t);
                p.branch(on, on.lerp(end, 0.5), end, 0.6, 0.5, 1);
                tuft(&mut p, end, way, 9.0);
            }
        }
        y += p.draw(17.0, 27.0);
    }
    tuft(&mut p, at(300.0), DVec3::Y, 12.0);
    p
}

/// A mat of fine grass, its blades a cell wide, over what dried of the year before: tufts that ran into one another, none of them round.
fn fescue() -> Plant {
    let mut p = Plant::new(37, &[("grass-dark", [0.1, 0.13, 0.03]), ("grass-fine", [0.23, 0.29, 0.07]), ("grass-straw", [0.56, 0.47, 0.21])]);
    let mut tufts = vec![(DVec3::ZERO, 10.0)];
    for _ in 0..13 {
        // (each beside one that is there)
        let from = tufts[(p.draw(0.0, 1.0) * tufts.len() as f64) as usize].0;
        let (a, far) = (p.draw(0.0, TAU), p.draw(7.0, 13.0));
        let at = from + DVec3::new(far * a.cos(), 0.0, far * a.sin());
        if at.length() < 34.0 {
            tufts.push((at, p.draw(3.5, 9.0)));
        }
    }
    for (at, wide) in tufts {
        for _ in 0..(wide * wide * 1.15) as i32 {
            let (a, r) = (p.draw(0.0, TAU), wide * p.draw(0.0, 1.0).sqrt());
            let out = DVec3::new(a.cos(), 0.0, a.sin());
            let from = at + out * r + DVec3::new(0.5, 0.0, 0.5);
            let bend = out * (6.0 * r / wide) + p.way() * DVec3::new(3.0, 0.0, 3.0);
            let high = (6.0 + 0.9 * wide) * (1.1 - 0.5 * r / wide) * p.draw(0.55, 1.15);
            let m = if p.draw(0.0, 1.0) < 0.22 { 3 } else if p.draw(0.0, 1.0) < 0.5 { 2 } else { 1 };
            p.branch(from, from + DVec3::Y * (0.6 * high), from + bend + DVec3::Y * high, 0.5, 0.5, m);
        }
    }
    p
}

/// A handful of gravel, a quarter in the ground.
fn pebbles() -> Plant {
    let mut p = Plant::new(41, &[("pebble-grey", [0.36, 0.35, 0.33]), ("pebble", [0.55, 0.53, 0.48]), ("pebble-pale", [0.72, 0.7, 0.64])]);
    for _ in 0..70 {
        let (a, r) = (p.draw(0.0, TAU), 42.0 * p.draw(0.0, 1.0).powf(0.7));
        let size = DVec3::new(p.draw(1.6, 4.4), p.draw(1.2, 2.6), p.draw(1.6, 4.4)) * (1.15 - r / 80.0);
        let m = 1 + (p.draw(0.0, 2.99) as u8);
        p.ball(DVec3::new(0.5 + r * a.cos(), 0.5 * size.y, 0.5 + r * a.sin()), size, m);
    }
    p
}

fn main() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/models");
    mastic().write(&dir, "mastic");
    pine().write(&dir, "young-pine");
    fescue().write(&dir, "fescue");
    pebbles().write(&dir, "pebbles");
}
