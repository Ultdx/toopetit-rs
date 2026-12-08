//! What the fire reads of the world (`VoxelWorld.fireWorld` of the oracle): the objects near a point (the terrain's columns first, then
//! the world's own objects by their bounds, in its order), their volumes and frames, their bricks written as an edit; the rain and the
//! wind of the scene's weather (`weather.ts`), the water over a point.

use std::sync::Arc;

use glam::{DVec3, IVec3};
use slotmap::{Key, KeyData};
use tp_physics::{FireRef, FireWorld, ObjectId};
use tp_voxel::{BRICK_CELLS, BrickKey, SparseVolume};

use crate::object::Mode;
use crate::terrain_stream::{COL_SIDE, COL_SIZE_M};
use crate::world::VoxelWorld;

const COLUMN: u64 = 1 << 63;
const BIAS: i64 = 1 << 30;

/// The fire's number of a world object.
pub(crate) fn object_ref(id: ObjectId) -> FireRef {
    id.data().as_ffi()
}

fn column_ref(cx: i32, cz: i32) -> FireRef {
    COLUMN | (((cx as i64 + BIAS) as u64) << 31) | ((cz as i64 + BIAS) as u64)
}

fn column_of(r: FireRef) -> Option<(i32, i32)> {
    (r & COLUMN != 0).then(|| ((((r & !COLUMN) >> 31) as i64 - BIAS) as i32, ((r & 0x7fff_ffff) as i64 - BIAS) as i32))
}

fn object_of(r: FireRef) -> ObjectId {
    KeyData::from_ffi(r).into()
}

/// The world as the fire reads it; `written_static` notes that a step wrote a static world object's
/// bricks (terrain columns mark themselves written directly without rebuilding the object BVH),
/// `removed` the cells of the world's objects it burnt to air (their islands looked for after it,
/// as the oracle's `writeBricks` does: a leg burnt through drops what it held).
pub(crate) struct WorldFire<'a> {
    pub w: &'a mut VoxelWorld,
    pub written_static: bool,
    pub removed: Vec<(ObjectId, Vec<IVec3>)>,
    /// The terrain's bricks it wrote (world boxes): what rests there is checked after it (`checkSupports`).
    pub ground: Vec<(DVec3, DVec3)>,
}

impl<'a> WorldFire<'a> {
    pub fn new(w: &'a mut VoxelWorld) -> Self {
        Self { w, written_static: false, removed: Vec::new(), ground: Vec::new() }
    }
}

impl FireWorld for WorldFire<'_> {
    fn near(&mut self, p: DVec3, r: f64, out: &mut Vec<FireRef>) {
        out.clear();
        // (the terrain's columns around it, in their order on the grid)
        let o = self.w.terrain.origin;
        let side = COL_SIZE_M;
        // (a column's scattered objects after it, as `objectsNear` lists them: a column further for those reaching past their own)
        let (c0x, c1x) = (((p.x - r - o.x) / side).floor() as i32 - 1, ((p.x + r - o.x) / side).floor() as i32 + 1);
        let (c0z, c1z) = (((p.z - r - o.z) / side).floor() as i32 - 1, ((p.z + r - o.z) / side).floor() as i32 + 1);
        let near = |lo: DVec3, hi: DVec3| (0..3).all(|a| p[a] >= lo[a] - r && p[a] <= hi[a] + r);
        for cz in c0z..=c1z {
            for cx in c0x..=c1x {
                let Some(col) = self.w.terrain.columns.get(&(cx, cz)) else { continue };
                let lo = col.world_origin();
                let hi = lo + DVec3::new(side, col.volume.dims.y as f64 * 0.01, side);
                if near(lo, hi) {
                    out.push(column_ref(cx, cz));
                }
                for &id in self.w.scatter_of.get(&(cx, cz)).map(|v| v.as_slice()).unwrap_or(&[]) {
                    if let Some(obj) = self.w.objects.get(id) {
                        let (lo, hi) = obj.world_aabb();
                        if near(lo, hi) {
                            out.push(object_ref(id));
                        }
                    }
                }
            }
        }
        // (the world's own, by their bounds)
        for (id, obj) in &self.w.objects {
            if obj.streamed || matches!(obj.mode, Mode::Fluid | Mode::Debris) {
                continue;
            }
            let (lo, hi) = obj.world_aabb();
            if p.x + r >= lo.x && p.x - r <= hi.x && p.y + r >= lo.y && p.y - r <= hi.y && p.z + r >= lo.z && p.z - r <= hi.z {
                out.push(object_ref(id));
            }
        }
    }

    fn alive(&self, o: FireRef) -> bool {
        match column_of(o) {
            Some(k) => self.w.terrain.columns.contains_key(&k),
            None => self.w.objects.contains_key(object_of(o)),
        }
    }

    fn unloaded(&self, o: FireRef) -> bool {
        column_of(o).is_some_and(|k| !self.w.terrain.columns.contains_key(&k))
    }

    fn dims(&self, o: FireRef) -> IVec3 {
        self.volume(o).map_or(IVec3::ZERO, |v| v.dims)
    }

    fn to_local(&self, o: FireRef, p: DVec3) -> DVec3 {
        match column_of(o) {
            Some(k) => self.w.terrain.columns.get(&k).map_or(p, |c| p - c.world_origin()),
            None => self.w.objects.get(object_of(o)).map_or(p, |b| b.rotation.conjugate() * (p - b.position)),
        }
    }

    fn to_world(&self, o: FireRef, p: DVec3) -> DVec3 {
        match column_of(o) {
            Some(k) => self.w.terrain.columns.get(&k).map_or(p, |c| p + c.world_origin()),
            None => self.w.objects.get(object_of(o)).map_or(p, |b| b.position + b.rotation * p),
        }
    }

    fn volume(&self, o: FireRef) -> Option<&SparseVolume> {
        match column_of(o) {
            Some(k) => self.w.terrain.columns.get(&k).map(|c| &*c.volume),
            None => self.w.objects.get(object_of(o)).map(|b| &*b.volume),
        }
    }

    fn write_bricks(&mut self, o: FireRef, list: Vec<(BrickKey, Box<[u8; BRICK_CELLS]>)>) {
        if list.is_empty() {
            return;
        }
        match column_of(o) {
            Some(k) => {
                if let Some(col) = self.w.terrain.columns.get_mut(&k) {
                    let o = col.world_origin();
                    let v = Arc::make_mut(&mut col.volume);
                    for (key, cells) in list {
                        let [bx, by, bz] = key.coords();
                        let lo = o + DVec3::new(bx as f64, by as f64, bz as f64) * 0.16;
                        self.ground.push((lo, lo + DVec3::splat(0.16)));
                        v.replace_brick_cells(key, cells, None);
                    }
                    col.revision += 1;
                    col.edited = true;
                }
                self.w.terrain.mark_written(k);
            }
            None => {
                let id = object_of(o);
                if let Some(b) = self.w.objects.get_mut(id) {
                    if b.mode == Mode::Static {
                        self.written_static = true;
                    }
                    let v = b.volume_mut();
                    let mut gone = Vec::new();
                    for (key, cells) in list {
                        let was = v.brick_data(key);
                        let [bx, by, bz] = key.coords();
                        for (i, (&a, &n)) in was.iter().zip(cells.iter()).enumerate() {
                            if a != 0 && n == 0 {
                                let (x, y, z) = (i & 15, (i >> 4) & 15, i >> 8);
                                gone.push(IVec3::new((bx * 16) as i32 + x as i32, (by * 16) as i32 + y as i32, (bz * 16) as i32 + z as i32));
                            }
                        }
                        v.replace_brick_cells(key, cells, None);
                    }
                    if !gone.is_empty() {
                        self.removed.push((id, gone));
                    }
                }
            }
        }
    }

    fn rain_at(&mut self, x: f64, z: f64, t: f64) -> f64 {
        self.w.scene_weather.state_at(x, z, t).rain
    }

    fn wind_at(&mut self, x: f64, z: f64, t: f64) -> [f64; 2] {
        self.w.scene_weather.wind(x, z, t)
    }

    fn water_above(&mut self, x: f64, y: f64, z: f64) -> bool {
        if !self.w.has_water && self.w.sea_level.is_none() {
            return false;
        }
        // A burning brick's `y` is its center (8 cm above its bottom face), so shallow water
        // flowing across the bottom of the brick extinguishes it rather than steaming underneath.
        self.w.water_level_at(x, z, Some(y)).is_some_and(|l| l > y - 0.12)
    }
}

const _: () = assert!(COL_SIDE == 64);
