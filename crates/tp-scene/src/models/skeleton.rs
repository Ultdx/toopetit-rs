//! A model's skeleton and its parts (`models/skeleton.ts`), ported verbatim: the bones of its first skin (their rest pose, inverse
//! binds, the matrix of their roots' parents), its clips' tracks on them, and the parts of its voxels: one per bone with cells (a bone
//! of fewer than `minCells` cells, or that no clip moves, merged into the nearest ancestor bone that keeps a part), parents first.

use rustc_hash::FxHashMap;

use super::gltf::{GltfModel, IDENTITY, Mat4, TrackPath, mul4, trs};
use super::voxelize::VoxelModel;

#[derive(Debug, Clone, PartialEq)]
pub struct Bone {
    pub name: String,
    /// Its parent bone, -1 for a root.
    pub parent: i32,
    pub t: [f64; 3],
    pub r: [f64; 4],
    pub s: [f64; 3],
    pub inverse_bind: Mat4,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    pub bone: usize,
    pub path: TrackPath,
    pub step: bool,
    pub times: Vec<f32>,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Clip {
    pub name: String,
    pub duration: f64,
    pub tracks: Vec<Track>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SkeletonData {
    pub bones: Vec<Bone>,
    /// The matrix of the skeleton's roots' parents (an armature node), column-major.
    pub base: Mat4,
    pub clips: Vec<Clip>,
}

/// The skeleton of a model's first skin (`None` without skin).
pub fn skeleton_of(model: &GltfModel) -> Option<SkeletonData> {
    let skin = model.skins.first()?;
    let index: FxHashMap<usize, usize> = skin.joints.iter().enumerate().map(|(i, &n)| (n, i)).collect();
    let skin_parent = |n: usize| -> i32 {
        let mut p = model.nodes[n].parent;
        while p >= 0 && !index.contains_key(&(p as usize)) {
            p = model.nodes[p as usize].parent;
        }
        p
    };
    let bones = skin
        .joints
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let node = &model.nodes[n];
            let p = skin_parent(n);
            Bone {
                name: node.name.clone(),
                parent: if p >= 0 { index[&(p as usize)] as i32 } else { -1 },
                t: node.t,
                r: node.r,
                s: node.s,
                inverse_bind: skin.inverse_bind[i],
            }
        })
        .collect();
    // (the roots' ancestors outside the skin, the same for all in the models met: the first root's)
    let root = skin.joints.iter().copied().find(|&n| skin_parent(n) < 0);
    let mut base = IDENTITY;
    let mut p = root.map_or(-1, |r| model.nodes[r].parent);
    while p >= 0 {
        let n = &model.nodes[p as usize];
        base = mul4(&trs(&n.t, &n.r, &n.s), &base);
        p = n.parent;
    }
    let clips = model
        .clips
        .iter()
        .map(|c| Clip {
            name: c.name.clone(),
            duration: c.duration,
            tracks: c
                .channels
                .iter()
                .filter_map(|ch| {
                    index.get(&ch.node).map(|&bone| Track {
                        bone,
                        path: ch.path,
                        step: ch.step,
                        times: ch.times.clone(),
                        values: ch.values.clone(),
                    })
                })
                .collect(),
        })
        .collect();
    Some(SkeletonData { bones, base, clips })
}

/// Whether a track takes its bone away from its rest (by more than 0.1 mm, 0.1 degree, or a scale of 1e-4).
fn moves(b: &Bone, t: &Track) -> bool {
    let v = &t.values;
    if t.path == TrackPath::Rotation {
        return v.chunks_exact(4).any(|q| {
            (q[0] as f64 * b.r[0] + q[1] as f64 * b.r[1] + q[2] as f64 * b.r[2] + q[3] as f64 * b.r[3]).abs() < 1.0 - 4e-7
        });
    }
    let rest = if t.path == TrackPath::Translation { b.t } else { b.s };
    v.chunks_exact(3).any(|x| {
        (x[0] as f64 - rest[0]).abs() > 1e-4 || (x[1] as f64 - rest[1]).abs() > 1e-4 || (x[2] as f64 - rest[2]).abs() > 1e-4
    })
}

/// A part of a model: its bone (-1: the whole model), its parent part, its box of cells [lo, lo + dims) of the model's grid, its cells.
pub struct Part {
    pub name: String,
    pub bone: i32,
    pub parent: i32,
    pub lo: [i32; 3],
    pub dims: [i32; 3],
    pub cells: Vec<u8>,
    pub count: u64,
}

/// The parts of a voxelised model, parents first; a model without skeleton is one part.
pub fn parts_of(v: &VoxelModel, s: Option<&SkeletonData>, min_cells: u32) -> Vec<Part> {
    let n = (v.dims[0] * v.dims[1] * v.dims[2]) as usize;
    let (Some(s), Some(bones)) = (s, v.bones.as_ref()) else {
        return vec![cut(v, "tout", -1, -1, |_| true)];
    };
    let nb = s.bones.len();
    let mut counts = vec![0u32; nb + 1];
    for k in 0..n {
        if v.cells[k] != 0 {
            counts[bones[k] as usize] += 1;
        }
    }
    // (cells without a joint go to the first root)
    let first_root = s.bones.iter().position(|b| b.parent < 0).map_or(-1, |i| i as i32);
    // (with clips, a bone none of them moves never moves against its parent: one part with it)
    let mut moved = vec![false; nb];
    for c in &s.clips {
        for t in &c.tracks {
            if moves(&s.bones[t.bone], t) {
                moved[t.bone] = true;
            }
        }
    }
    let keep = |i: usize| s.bones[i].parent < 0 || (counts[i + 1] >= min_cells && (s.clips.is_empty() || moved[i]));
    let mut owner: Vec<usize> = (0..nb).collect();
    for i in 0..nb {
        let mut o = i;
        while !keep(o) && s.bones[o].parent >= 0 {
            o = s.bones[o].parent as usize;
        }
        owner[i] = o;
    }
    // Merged counts, then the bones keeping a part, parents first.
    let mut merged = vec![0u32; nb];
    for i in 0..nb {
        merged[owner[i]] += counts[i + 1];
    }
    if first_root >= 0 {
        merged[first_root as usize] += counts[0];
    }
    let depth = |mut i: usize| {
        let mut d = 0;
        while s.bones[i].parent >= 0 {
            i = s.bones[i].parent as usize;
            d += 1;
        }
        d
    };
    let mut kept: Vec<usize> = (0..nb).filter(|&i| owner[i] == i && merged[i] > 0).collect();
    kept.sort_by(|&a, &b| depth(a).cmp(&depth(b)).then(a.cmp(&b)));
    let part_of: FxHashMap<usize, usize> = kept.iter().enumerate().map(|(k, &b)| (b, k)).collect();
    let parent_part = |b: usize| -> i32 {
        let mut p = s.bones[b].parent;
        while p >= 0 {
            if let Some(&k) = part_of.get(&owner[p as usize]) {
                return k as i32;
            }
            p = s.bones[p as usize].parent;
        }
        -1
    };
    kept.iter()
        .map(|&b| {
            cut(v, &s.bones[b].name, b as i32, parent_part(b), |k| {
                let mine = if bones[k] != 0 { owner[bones[k] as usize - 1] as i32 } else { first_root };
                mine == b as i32
            })
        })
        .collect()
}

/// The cells of a part (those `mine` keeps), in their box.
fn cut(v: &VoxelModel, name: &str, bone: i32, parent: i32, mine: impl Fn(usize) -> bool) -> Part {
    let [nx, ny, nz] = v.dims;
    let (mut lo, mut hi) = ([i32::MAX; 3], [-1i32; 3]);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let k = (x + nx * (y + ny * z)) as usize;
                if v.cells[k] == 0 || !mine(k) {
                    continue;
                }
                lo = [lo[0].min(x), lo[1].min(y), lo[2].min(z)];
                hi = [hi[0].max(x), hi[1].max(y), hi[2].max(z)];
            }
        }
    }
    let dims = [0, 1, 2].map(|a| hi[a] - lo[a] + 1);
    let mut cells = vec![0u8; (dims[0].max(0) * dims[1].max(0) * dims[2].max(0)) as usize];
    let mut count = 0u64;
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let k = (x + lo[0] + nx * (y + lo[1] + ny * (z + lo[2]))) as usize;
                if v.cells[k] != 0 && mine(k) {
                    cells[(x + dims[0] * (y + dims[1] * z)) as usize] = v.cells[k];
                    count += 1;
                }
            }
        }
    }
    Part { name: name.to_string(), bone, parent, lo, dims, cells, count }
}
