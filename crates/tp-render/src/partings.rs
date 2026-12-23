//! The plants of the terrain pushed aside by who walks through them, in the image alone (`docs/architecture/plants.md`): no voxel of theirs is moved, the view's rays
//! read the leaves about a body where they stood before it pushed them (`viewParted`, `view_tile_compute.wgsl`). What the world, its queries, the network and a save
//! know of them does not change.

/// The bodies an image counts at most: the nearest to the eye.
pub const PARTINGS_MOST: usize = 8;
/// How far from the eye they still do (m).
const SEEN_TO: f64 = 30.0;

/// A body that pushes the plants about it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parting {
    /// Its feet (world, m).
    pub feet: [f64; 3],
    pub height: f64,
    /// How far it pushes the leaves nearest to it, and how far from its middle leaves are still moved (m).
    pub aside: f64,
    pub reach: f64,
    /// How much it pushes: 1 all of `aside`, 0 not at all.
    pub push: f64,
    /// Its way (radians: 0 along +z, a quarter turn along +x): its leaves go to the left or to the right of it, none forward nor back. None: out from its middle.
    pub way: Option<f64>,
}

impl Parting {
    /// The box of what it moves (world).
    pub(crate) fn bounds(&self) -> [f64; 6] {
        let ([x, y, z], r) = (self.feet, self.reach);
        [x - r, y - 0.2, z - r, x + r, y + self.height + 0.4, z + r]
    }
}

/// Those an image counts, seen from `eye`: the nearest first.
pub(crate) fn seen(all: &[Parting], eye: [f64; 3]) -> Vec<Parting> {
    let far = |p: &Parting| (0..3).map(|k| (p.feet[k] - eye[k]).powi(2)).sum::<f64>();
    let mut near: Vec<Parting> = all.iter().copied().filter(|p| p.push > 0.02 && p.reach > 2.0 * p.aside && far(p) < SEEN_TO * SEEN_TO).collect();
    near.sort_by(|a, b| far(a).total_cmp(&far(b)));
    near.truncate(PARTINGS_MOST);
    near
}

/// The tiles of 8 by 8 pixels of an image of `size` that what they move may be seen in: the first (x, y), and how many each way. `axes`: forward, right and up;
/// `fov`: half the image's height a metre ahead.
pub(crate) fn tiles(seen: &[Parting], eye: [f64; 3], axes: [[f64; 3]; 3], fov: f64, size: [u32; 2]) -> [[u32; 2]; 2] {
    let all = size.map(|s| s.div_ceil(8));
    let half = size.map(|s| s as f64 * 0.5);
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for b in seen.iter().map(Parting::bounds) {
        for k in 0..8 {
            let d = [0, 1, 2].map(|a| b[a + 3 * (k >> a & 1)] - eye[a]);
            let [ahead, right, up] = axes.map(|v| (0..3).map(|a| v[a] * d[a]).sum::<f64>());
            // (a corner beside the eye or behind it: anywhere)
            if ahead < 0.05 {
                return [[0; 2], all];
            }
            let at = [half[0] + right / ahead * half[1] / fov, half[1] - up / ahead * half[1] / fov];
            (0..2).for_each(|a| (lo[a], hi[a]) = (lo[a].min(at[a]), hi[a].max(at[a])));
        }
    }
    // (a pixel or two more: the image is jittered)
    let from = [0, 1].map(|a| (((lo[a] - 2.0) / 8.0).floor().max(0.0) as u32).min(all[a]));
    let to = [0, 1].map(|a| (((hi[a] + 2.0) / 8.0).floor().max(-1.0) + 1.0).min(all[a] as f64) as u32);
    [from, [0, 1].map(|a| to[a].saturating_sub(from[a]))]
}

/// Their rows in the shaders' parameters, in centimetres from the eye, after how many they are and the first tile they reach.
pub(crate) fn rows(seen: &[Parting], eye: [f64; 3], first: [u32; 2]) -> [[f32; 4]; 1 + 2 * PARTINGS_MOST] {
    let mut out = [[0.0; 4]; 1 + 2 * PARTINGS_MOST];
    out[0] = [seen.len() as f32, first[0] as f32, first[1] as f32, 0.0];
    for (p, rows) in seen.iter().zip(out[1..].chunks_exact_mut(2)) {
        let [x, y, z] = [0, 1, 2].map(|k| ((p.feet[k] - eye[k]) * 100.0) as f32);
        rows[0] = [x, y, z, (p.reach * 100.0) as f32];
        // (the direction across its way; none is told by 0, a way across +x by a whole turn)
        let across = p.way.map_or(0.0, |w| (-w).rem_euclid(std::f64::consts::PI) + std::f64::consts::TAU);
        rows[1] = [(p.aside * 100.0) as f32, (p.height * 100.0) as f32, p.push.min(1.0) as f32, across as f32];
    }
    out
}
