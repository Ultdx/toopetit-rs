//! Which objects the view's rays may meet, tile by tile of 8 × 8 pixels: each with how near and how far its matter lies there.
//!
//! A plant cut is some boughs, each an object whose box is mostly air: a bough of 74,000 cells in a box of 200 million. A ray through a wood entered ten such boxes and walked
//! each from end to end, and an eye in one of them had every tile of the image in the objects' pass. Told by the nodes of their trees, a tile knows those with matter in it.

use rayon::prelude::*;

use super::*;
use crate::tree_lod::OCT;

/// Where an image is seen from: `fov`, the tangent of half its height; `jitter`, in pixels.
pub struct SeenFrom {
    pub eye: [f64; 3],
    pub forward: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub fov: f64,
    pub jitter: [f64; 2],
    pub width: u32,
    pub height: u32,
}

/// An object in a tile: its number, and how near and how far its matter is (m).
#[derive(Clone, Copy)]
struct Item {
    tile: u32,
    id: u32,
    near: f32,
    far: f32,
}

/// What one worker finds, over its share of the objects.
#[derive(Default)]
struct Share {
    items: Vec<Item>,
    /// By tile, of the object looked at.
    near: Vec<f32>,
    far: Vec<f32>,
    touched: Vec<u32>,
    stack: Vec<(u32, u8, [i32; 3])>,
    /// The nodes it may still look into.
    left: usize,
}

/// The objects of each tile, kept from an image to the next for their room.
#[derive(Default)]
pub struct TileLists {
    shares: Vec<Share>,
    items: Vec<Item>,
    /// Looked into, in the last image.
    pub nodes: usize,
    /// By tile, where its objects are among `words`, in pairs, and how many (`at | count << 24`); [`WALK`]: it asks the hierarchy.
    pub heads: Vec<u32>,
    /// Two words an object, the nearest first: how near (its bits), and `number | decimetres to its far end << 11`.
    pub words: Vec<u32>,
}

/// The objects of a tile there is room for, over all of them.
pub const TILE_ITEMS: usize = 12;
/// A tile with more objects than its list holds: its rays go through the hierarchy.
pub const WALK: u32 = u32::MAX;
/// The nodes looked at in an image at the most, all objects together: past it, by the larger ones.
const NODES: usize = 60_000;
/// The workers a crowd of objects is shared between, and how many objects make one.
const SHARES: usize = 8;
const CROWD: usize = 32;
/// A node is looked into while its radius is over that (pixels).
const SMALL: f32 = 6.0;
/// The rays near the edge of a tile (pixels), and what rounding may lose (m).
const MARGIN: f32 = 2.0;
const SLACK: f32 = 0.02;

impl SceneObjectsGpu {
    /// The objects of each tile, by the nodes of their trees. `most`: the pairs there is room for; more, and every tile asks the hierarchy. The nearest matter of each tile
    /// is written over that of its boxes in `near`.
    pub fn list_tiles(&self, store: &BrickTree, from: &SeenFrom, on: bool, most: usize, near: &mut [f32], lists: &mut TileLists) {
        let (across, down) = (from.width.div_ceil(8) as i32, from.height.div_ceil(8) as i32);
        let tiles = near.len();
        let (w, h) = (from.width as f32, from.height as f32);
        let ky = 0.5 * h / from.fov as f32;
        // (as wide as it is high by the pixel)
        let kx = ky;
        let [jx, jy] = from.jitter.map(|j| j as f32);
        let basis = [from.right, from.up, from.forward].map(DVec3::from_array);
        let eye = DVec3::from_array(from.eye);
        // (the planes of the view's sides, a few pixels out)
        let (sx, sy) = ((0.5 * w + 8.0) / kx, (0.5 * h + 8.0) / ky);
        let (lx, ly) = ((1.0 + sx * sx).sqrt(), (1.0 + sy * sy).sqrt());
        let detail = self.seen.1 as f32;
        lists.items.clear();
        if !on {
            lists.words.clear();
            lists.heads.clear();
            lists.heads.resize(tiles, WALK);
            return;
        }
        // (what is looked at of each drawn one: its number, its root and level, where it is, the least of its nodes' levels to look into: a crown drawn in fronds has its leaves in no
        // node under 4 cm)
        let drawn: Vec<(u32, u32, u8, DVec3, DQuat, u8)> = (self.entries.iter().enumerate())
            .filter(|(_, e)| e.drawn() && !self.unseen.contains(&e.id))
            .map(|(i, e)| {
                let least = if e.crown.is_some() || e.crown_alias.is_some() { 2 } else { 0 };
                (i as u32, e.root as u32, e.r_level, DVec3::from_array(e.position) - eye, DQuat::from_array(e.rotation).normalize(), least)
            })
            .collect();
        let shares = if drawn.len() > CROWD { SHARES } else { 1 };
        lists.shares.resize_with(shares, Share::default);
        let look = |first: usize, share: &mut Share| {
            let Share { items, near: nears, far: fars, touched, stack, left } = share;
            items.clear();
            nears.resize(tiles, f32::INFINITY);
            fars.resize(tiles, 0.0);
            *left = NODES / shares;
            for &(i, root, level, place, q, least) in drawn.iter().skip(first).step_by(shares) {
                let of = |v: DVec3| glam::Vec3::new(basis[0].dot(v) as f32, basis[1].dot(v) as f32, basis[2].dot(v) as f32);
                let origin = of(place);
                let axes = glam::Mat3::from_cols(of(q * DVec3::X * 0.01), of(q * DVec3::Y * 0.01), of(q * DVec3::Z * 0.01));
                stack.clear();
                stack.push((root, level, [0; 3]));
                while let Some((id, k, at)) = stack.pop() {
                    let side = (16i32 << k) as f32;
                    let c = origin + axes * (glam::Vec3::new(at[0] as f32, at[1] as f32, at[2] as f32) + 0.5) * side;
                    let r = side * 0.008_660_3 + SLACK;
                    if c.z < -r || c.x.abs() - sx * c.z > r * lx || c.y.abs() - sy * c.z > r * ly {
                        continue;
                    }
                    let away = c.length();
                    let front = c.z - r;
                    let large = front < SLACK || ky * r > SMALL * front;
                    let id = id as usize;
                    let child = store.child[id];
                    // (its cells as the image shows them are within the box of a child: four of them at least)
                    if large && k > least && child > 0 && *left > 0 && side * 0.125 >= detail * away * 100.0 && !store.hidden.contains(&id) {
                        *left -= 1;
                        for (o, d) in OCT.iter().enumerate() {
                            let c = child as usize + o;
                            if store.kind[c] != 0 || store.child[c] != 0 {
                                stack.push((c as u32, k - 1, [2 * at[0] + d[0], 2 * at[1] + d[1], 2 * at[2] + d[2]]));
                            }
                        }
                        continue;
                    }
                    let (x0, x1, y0, y1) = if front < SLACK {
                        (0, across - 1, 0, down - 1)
                    } else {
                        let (a, b) = (1.0 / front, 1.0 / (c.z + r));
                        let lo = |v: f32| ((v - r) * a).min((v - r) * b);
                        let hi = |v: f32| ((v + r) * a).max((v + r) * b);
                        let tile = |v: f32| (v * 0.125).floor() as i32;
                        (
                            tile(0.5 * w + kx * lo(c.x) - jx - MARGIN).max(0),
                            tile(0.5 * w + kx * hi(c.x) - jx + MARGIN).min(across - 1),
                            tile(0.5 * h - ky * hi(c.y) - jy - MARGIN).max(0),
                            tile(0.5 * h - ky * lo(c.y) - jy + MARGIN).min(down - 1),
                        )
                    };
                    let (n, f) = ((away - r).max(0.0), away + r);
                    if x1 < x0 {
                        continue;
                    }
                    for y in y0..=y1 {
                        for t in (x0 + y * across) as usize..=(x1 + y * across) as usize {
                            if fars[t] == 0.0 {
                                touched.push(t as u32);
                            }
                            nears[t] = nears[t].min(n);
                            fars[t] = fars[t].max(f);
                        }
                    }
                }
                for t in touched.drain(..) {
                    let at = t as usize;
                    items.push(Item { tile: t, id: i, near: nears[at], far: fars[at] });
                    (nears[at], fars[at]) = (f32::INFINITY, 0.0);
                }
            }
        };
        if shares > 1 {
            lists.shares.par_iter_mut().enumerate().for_each(|(k, s)| look(k, s));
        } else {
            look(0, &mut lists.shares[0]);
        }
        let TileLists { shares: found, items, nodes, heads, words } = lists;
        for s in found.iter() {
            items.extend_from_slice(&s.items);
        }
        *nodes = NODES / shares * shares - found.iter().map(|s| s.left).sum::<usize>();
        // By tile, the nearest first.
        heads.clear();
        heads.resize(tiles, 0);
        words.clear();
        for i in items.iter() {
            near[i.tile as usize] = near[i.tile as usize].min(i.near);
        }
        if items.len() > most {
            heads.fill(WALK);
            return;
        }
        items.sort_unstable_by(|a, b| a.tile.cmp(&b.tile).then(a.near.total_cmp(&b.near)));
        for of in items.chunk_by(|a, b| a.tile == b.tile) {
            heads[of[0].tile as usize] = if of.len() < 256 { (words.len() / 2) as u32 | (of.len() as u32) << 24 } else { WALK };
            words.extend(of.iter().flat_map(|i| [i.near.to_bits(), i.id | ((i.far * 10.0).ceil() as u32).min((1 << 21) - 1) << 11]));
        }
    }
}
