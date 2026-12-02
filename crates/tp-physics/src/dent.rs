//! A dent pressed into a body (`dent.ts`, phase 31) line for line: the cells around a point pushed in along a direction, as an
//! inverse map. Each cell reads its source along the push from the bricks as they were before the job: in front of the point the
//! cells move in by `d`, behind it the zone `[0, L]` is pressed into `[d, L]`, `d` falling off across the push as `(1 − ρ²/R²)²`; one
//! shift per block of 4³ cells. Pure: the job reads the volume (its earlier writes made by the caller between calls, as the
//! oracle's `stepBlasts` does) and gives the bricks it rewrote.

use glam::DVec3;
use rustc_hash::FxHashMap;
use tp_math::{js_hypot, js_round};
use tp_voxel::{BRICK_CELLS, BrickKey, SparseVolume};

use crate::crash::DentSize;

/// A brick as the job read it before writing it: its cells, or its one matter (0 empty).
#[derive(Debug, Clone)]
enum Was {
    Matter(u8),
    Cells(Box<[u8; BRICK_CELLS]>),
}

#[derive(Clone, Copy)]
enum Seen<'a> {
    Matter(u8),
    Cells(&'a [u8; BRICK_CELLS]),
}

/// A dent under way (`DentJob`).
#[derive(Debug, Clone)]
pub struct DentJob {
    dims: [i32; 3],
    /// (in cells of the object, its frame: the point, the unit push, depth, radius, zone)
    p: [f64; 3],
    n: [f64; 3],
    d: f64,
    r: f64,
    l: f64,
    keys: Vec<u32>,
    next: usize,
    /// (the bricks this job wrote, as they were: what the next ones read)
    orig: FxHashMap<u32, Was>,
    /// The cells it changed.
    pub changed: usize,
}

impl DentJob {
    /// A dent of a body of `dims` voxels: `point` and `push` in its frame (m, a direction), its size in m ([`crate::dent_size`]).
    /// Its bricks listed nearest the point first.
    pub fn new(dims: [i32; 3], point: DVec3, push: DVec3, size: DentSize) -> Self {
        let l = js_hypot(&[push.x, push.y, push.z]);
        let l = if l == 0.0 || l.is_nan() { 1.0 } else { l };
        let p = [point.x * 100.0, point.y * 100.0, point.z * 100.0];
        let n = [push.x / l, push.y / l, push.z / l];
        let d = size.depth * 100.0;
        let r = size.radius * 100.0;
        let zone = (size.zone * 100.0).max(d + 1.0);
        // (the bricks the region may touch: its box, from half a radius in front of the point to the zone behind it, a radius around)
        let (mut lo, mut hi) = ([0i32; 3], [0i32; 3]);
        for a in 0..3 {
            let e0 = p[a] - n[a] * r * 0.5;
            let e1 = p[a] + n[a] * zone;
            lo[a] = (((e0.min(e1) - r) / 16.0).floor()).max(0.0) as i32;
            hi[a] = ((f64::from(dims[a]) / 16.0).ceil() - 1.0).min(((e0.max(e1) + r) / 16.0).floor()) as i32;
        }
        let mut list: Vec<(u32, f64)> = Vec::new();
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    let c = [f64::from(x * 16) + 8.0 - p[0], f64::from(y * 16) + 8.0 - p[1], f64::from(z * 16) + 8.0 - p[2]];
                    let s = c[0] * n[0] + c[1] * n[1] + c[2] * n[2];
                    let rho = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2] - s * s).max(0.0).sqrt();
                    // (a brick's half diagonal: 13.9 cells)
                    if rho - 14.0 >= r || s - 14.0 >= zone || s + 14.0 < -r * 0.5 {
                        continue;
                    }
                    list.push((BrickKey::new(x as u32, y as u32, z as u32).0, c[0] * c[0] + c[1] * c[1] + c[2] * c[2]));
                }
            }
        }
        list.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        Self { dims, p, n, d, r, l: zone, keys: list.into_iter().map(|e| e.0).collect(), next: 0, orig: FxHashMap::default(), changed: 0 }
    }

    pub fn done(&self) -> bool {
        self.next >= self.keys.len()
    }

    /// A brick as it was before this job (`before`).
    fn before<'a>(orig: &'a FxHashMap<u32, Was>, v: &'a SparseVolume, k: u32) -> Seen<'a> {
        match orig.get(&k) {
            Some(Was::Matter(m)) => Seen::Matter(*m),
            Some(Was::Cells(c)) => Seen::Cells(c),
            None => match v.bricks.get(&BrickKey(k)) {
                Some(b) => Seen::Cells(&b.cells),
                None => Seen::Matter(v.uniform_at(BrickKey(k))),
            },
        }
    }

    /// The next bricks, `budget` cells visited at most (`step`): their writes (none when none changed). The caller writes them in the
    /// volume before the next call.
    pub fn step(&mut self, v: &SparseVolume, budget: usize) -> Vec<(BrickKey, Box<[u8; BRICK_CELLS]>)> {
        let mut out = Vec::new();
        let [px, py, pz] = self.p;
        let [nx, ny, nz] = self.n;
        let (big_d, big_r, big_l) = (self.d, self.r, self.l);
        let dims = self.dims;
        let r2 = big_r * big_r;
        let orig = &self.orig;
        let mut written: Vec<(u32, Was)> = Vec::new();
        let mut visited = 0usize;
        let (mut last_key, mut last) = (u32::MAX, Seen::Matter(0));
        let mut read = |x: i32, y: i32, z: i32| -> u8 {
            if x < 0 || y < 0 || z < 0 || x >= dims[0] || y >= dims[1] || z >= dims[2] {
                return 0;
            }
            let k = BrickKey::new((x >> 4) as u32, (y >> 4) as u32, (z >> 4) as u32).0;
            if k != last_key {
                last_key = k;
                last = Self::before(orig, v, k);
            }
            match last {
                Seen::Matter(m) => m,
                Seen::Cells(c) => c[((x & 15) + 16 * ((y & 15) + 16 * (z & 15))) as usize],
            }
        };
        let mut next = self.next;
        let mut changed_all = 0usize;
        while next < self.keys.len() && visited < budget {
            let k = self.keys[next];
            next += 1;
            let (bx, by, bz) = (((k & 1023) * 16) as i32, (((k >> 10) & 1023) * 16) as i32, ((k >> 20) * 16) as i32);
            let was = Self::before(orig, v, k);
            // (one matter whose sources, up to the deepest shift in front of it, are that matter too: unchanged)
            if let Seen::Matter(m) = was {
                let (cx, cy, cz) = (f64::from(bx) + 8.0 - px, f64::from(by) + 8.0 - py, f64::from(bz) + 8.0 - pz);
                let s = cx * nx + cy * ny + cz * nz;
                let rho = (cx * cx + cy * cy + cz * cz - s * s).max(0.0).sqrt();
                let q = (rho - 14.0).max(0.0) / big_r;
                let most = if q >= 1.0 { 0.0 } else { big_d * (1.0 - q * q) * (1.0 - q * q) };
                let mut same = most < 0.5;
                if !same {
                    let shift = [js_round(nx * most) as i32, js_round(ny * most) as i32, js_round(nz * most) as i32];
                    let corner = |c: i32| {
                        (
                            bx + if c & 1 != 0 { 15 } else { 0 } - shift[0],
                            by + if c & 2 != 0 { 15 } else { 0 } - shift[1],
                            bz + if c & 4 != 0 { 15 } else { 0 } - shift[2],
                        )
                    };
                    same = true;
                    for c in 0..8 {
                        let (x, y, z) = corner(c);
                        same = read(x, y, z) == m && read(x + shift[0], y + shift[1], z + shift[2]) == m;
                        if !same {
                            break;
                        }
                    }
                    // (the sources' bricks themselves, not only their corners)
                    if same {
                        for c in 0..8 {
                            let (x, y, z) = corner(c);
                            same = !(x < 0 || y < 0 || z < 0 || x >= dims[0] || y >= dims[1] || z >= dims[2])
                                && matches!(
                                    Self::before(orig, v, BrickKey::new((x >> 4) as u32, (y >> 4) as u32, (z >> 4) as u32).0),
                                    Seen::Matter(s) if s == m
                                );
                            if !same {
                                break;
                            }
                        }
                    }
                }
                if same {
                    continue;
                }
            }
            visited += 4096;
            let mut cells: Box<[u8; BRICK_CELLS]> = match was {
                Seen::Matter(m) => Box::new([m; BRICK_CELLS]),
                Seen::Cells(c) => Box::new(*c),
            };
            let mut changed = 0usize;
            // (by blocks of 4³ cells: the shift at the block's centre, its 64 cells read with it)
            for b in 0..64i32 {
                let (ox, oy, oz) = ((b & 3) * 4, ((b >> 2) & 3) * 4, (b >> 4) * 4);
                let rx = f64::from(bx + ox) + 2.0 - px;
                let ry = f64::from(by + oy) + 2.0 - py;
                let rz = f64::from(bz + oz) + 2.0 - pz;
                let s1 = rx * nx + ry * ny + rz * nz;
                if s1 >= big_l {
                    continue;
                }
                let rho2 = rx * rx + ry * ry + rz * rz - s1 * s1;
                if rho2 >= r2 {
                    continue;
                }
                let w = 1.0 - rho2 / r2;
                let d = big_d * w * w;
                if d < 0.5 {
                    continue;
                }
                // (where it comes from along the push: in front, moved in by d; behind, the zone pressed from [0, L] into [d, L])
                let back = (if s1 <= d { s1 - d } else { ((s1 - d) * big_l) / (big_l - d) }) - s1;
                let (sx, sy, sz) = (js_round(nx * back) as i32, js_round(ny * back) as i32, js_round(nz * back) as i32);
                if sx == 0 && sy == 0 && sz == 0 {
                    continue;
                }
                for z in oz..oz + 4 {
                    for y in oy..oy + 4 {
                        for x in ox..ox + 4 {
                            let i = (x + 16 * (y + 16 * z)) as usize;
                            let m = read(bx + x + sx, by + y + sy, bz + z + sz);
                            if m != cells[i] {
                                cells[i] = m;
                                changed += 1;
                            }
                        }
                    }
                }
            }
            if changed == 0 {
                continue;
            }
            written.push((
                k,
                match was {
                    Seen::Matter(m) => Was::Matter(m),
                    Seen::Cells(c) => Was::Cells(Box::new(*c)),
                },
            ));
            changed_all += changed;
            out.push((BrickKey(k), cells));
        }
        // (within a call the volume is as it was: the bricks it wrote are kept as they were for the calls after it)
        self.next = next;
        self.changed += changed_all;
        self.orig.extend(written);
        out
    }
}
