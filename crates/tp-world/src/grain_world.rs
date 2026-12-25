//! The matter the grains fly through, land on and are laid in (`granular.ts`: `TerrainSpace`, `ObjectSpace`, `solidXYZ`, `holderXYZ`,
//! `place`, `pathTop`, `onBody`): the loaded columns and the static objects as they are now, cells laid this step included.
//!
//! Where no column is loaded the oracle reads solid matter; the port flies over its relief, and makes the column a grain lands on,
//! `DEPOSIT_COLUMNS` a step at most, the other grains waiting where they landed.

use glam::{DVec3, IVec3};
use rustc_hash::{FxHashMap, FxHashSet};
use tp_physics::static_matter::to_local;
use tp_physics::{GrainWorld, ObjectId, Space};
use tp_voxel::BrickKey;

use crate::object::{Mode, VoxelObject};
use crate::supports::{RestsOn, SupportRegion};
use crate::terrain_stream::{COL_SIDE, FitShape, GrownColumn};
use crate::world::{DEPOSIT_COLUMNS, VoxelWorld};

/// The side of a column (m), and of a cell of the static objects' index.
const COLUMN_M: f64 = 0.64;
const INDEX_M: f64 = 0.5;
/// The cosine of the most an object may lean for its loose matter to settle in it: a grain slides one cell down in four of the way at least, 14 degrees.
const UPRIGHT: f64 = 0.97;
/// What an object grows past the cell laid on it (`place`: margin for what comes next), and the most it may be (a brick's key: 10 bits).
const GROWTH: i32 = 32;
const MOST: i32 = 16_384;

/// A static object over a cell of the index: its box and frame.
#[derive(Clone, Copy)]
struct Near {
    id: ObjectId,
    lo: DVec3,
    hi: DVec3,
}

/// The world as the grains of one step see it.
pub(crate) struct WorldGrains<'a> {
    w: &'a mut VoxelWorld,
    /// The static objects over each 50 cm cell, and whether one stands over each column: asked once a step.
    near: FxHashMap<(i32, i32), Vec<Near>>,
    over: FxHashMap<(i32, i32), bool>,
    /// The top of the matter of each column (m).
    tops: FxHashMap<(i32, i32), f64>,
    columns_made: usize,
    /// The dynamic bodies, their boxes, and whether each is a transient fragment: asked once a step.
    bodies: Option<Vec<(ObjectId, DVec3, DVec3, bool)>>,
    /// The columns grown upwards for a cell laid over their top (for the transactions).
    pub grown: Vec<GrownColumn>,
    /// The air of the terrain under a static object as `object_at` read it (a cell and whether an object holds it), `AIR_CACHE` cells by
    /// their hash: a slide's reads come back to the same cells, and each searched the objects over the column (`dunes`' pyramid: more
    /// than half the flow's 240 million reads). The static objects stand still in the step: cleared only when a grain writes in one.
    air: Vec<(IVec3, bool)>,
    /// The terrain's columns the dynamic bodies' boxes reach over: the air there is read through them too (a body's matter is not
    /// air the flow may slide or lay sand in; it slid sand into the place of trees lying in `dunes`).
    body_columns: Option<FxHashSet<(i32, i32)>>,
    /// The column asked last whether a static object or a body stands over it, and the answers: a check's reads stay in a column or two.
    over_last: Option<((i32, i32), bool, bool)>,
    /// Columns modified by grain writes during this step, flushed to `mark_written` once at step end (Invariant #12).
    pub(crate) written_cols: FxHashSet<(i32, i32)>,
    /// Where matter left its place this step, by column of the terrain under some static object (its lowest and highest cell) and by object (the box of its cells):
    /// what rests there is looked at again.
    taken_cols: FxHashMap<(i32, i32), (i32, i32)>,
    taken_objects: FxHashMap<ObjectId, (IVec3, IVec3)>,
}

/// Cells of the air under static objects kept as read ([`WorldGrains`]).
const AIR_CACHE: usize = 1 << 14;

#[inline]
fn air_slot(c: IVec3) -> usize {
    ((c.x as u32).wrapping_mul(73_856_093) ^ (c.y as u32).wrapping_mul(19_349_663) ^ (c.z as u32).wrapping_mul(83_492_791)) as usize & (AIR_CACHE - 1)
}

impl VoxelWorld {
    /// The grains' step (`Granular.step`): those in flight, those landed laid; with `relax`, what the edits woke then settles, one step in
    /// two.
    pub fn step_granular(&mut self, relax: bool) {
        if self.granular.grains.is_empty() && !relax {
            return;
        }
        let mut g = std::mem::take(&mut self.granular);
        let was = g.flown;
        let (tick, kill_y) = (self.tick, self.kill_y);
        let mut host = WorldGrains::new(self);
        let mut lap = {
            let mut t = web_time::Instant::now();
            move || {
                let n = web_time::Instant::now();
                let ms = (n - t).as_secs_f64() * 1000.0;
                t = n;
                ms
            }
        };
        let mut parts = [0.0; 4];
        if relax {
            g.outside(&mut host);
        }
        parts[0] = lap();
        g.fly(&mut host, tick, kill_y);
        parts[1] = lap();
        if !relax {
            g.relaxation.forget();
        } else if g.gather(&mut host, tick) {
            parts[2] = lap();
            g.settle(&mut host, tick);
            parts[3] = lap();
        }
        g.end_step();
        let written_cols = std::mem::take(&mut host.written_cols);
        let grown = std::mem::take(&mut host.grown);
        let (cols, objects) = (std::mem::take(&mut host.taken_cols), std::mem::take(&mut host.taken_objects));
        drop(host);
        let origin = self.terrain.origin;
        for ((cx, cz), (y0, y1)) in cols {
            let corner = |x: i32, y: i32, z: i32| origin + IVec3::new(x * COL_SIDE, y, z * COL_SIDE).as_dvec3() * 0.01;
            self.support_regions.push(SupportRegion { support: RestsOn::Terrain, lo: corner(cx, y0, cz), hi: corner(cx + 1, y1 + 1, cz + 1) });
        }
        for (id, (a, b)) in objects {
            let Some(o) = self.objects.get(id) else { continue };
            let corner = |i: usize| {
                let c = [a.x, b.x + 1][i & 1] as f64;
                o.position + to_local(o.rotation, DVec3::new(c, [a.y, b.y + 1][i >> 1 & 1] as f64, [a.z, b.z + 1][i >> 2] as f64) * 0.01)
            };
            let (lo, hi) = (0..8).map(corner).fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |e, p| (e.0.min(p), e.1.max(p)));
            self.support_regions.push(SupportRegion { support: RestsOn::Object(id), lo, hi });
        }
        for key in written_cols {
            self.terrain.mark_written_by_grains(key);
        }
        for c in grown {
            self.transactions.shift_column(c.key.0, c.key.1, c.layers_below, c.revision_before, c.revision_after);
        }
        self.stats.granular_parts = parts;
        self.loose_laid += g.flown.deposited - was.deposited;
        self.loose_lost += g.flown.lost - was.lost;
        self.granular = g;
    }
}

/// An object's cell at a world point.
fn object_cell(o: &VoxelObject, p: DVec3) -> IVec3 {
    (to_local(o.rotation.conjugate(), p - o.position) * 100.0).floor().as_ivec3()
}

/// An object's matter at a cell, its design's where a regional one is not generated yet.
fn object_matter(o: &VoxelObject, c: IVec3) -> u8 {
    match o.regional.as_deref() {
        Some(part) => part.regional.peek(&o.volume, c.x, c.y, c.z),
        None => o.volume.get(c.x, c.y, c.z),
    }
}

/// A cell of an object written, its brick generated first in a regional one.
fn write_object(o: &mut VoxelObject, c: IVec3, m: u8) {
    let mut regional = o.regional.take();
    let v = o.volume_mut();
    match regional.as_deref_mut() {
        Some(part) => part.regional.set(v, c.x, c.y, c.z, m),
        None => v.set(c.x, c.y, c.z, m),
    }
    o.regional = regional;
}

impl<'a> WorldGrains<'a> {
    pub fn new(w: &'a mut VoxelWorld) -> Self {
        Self {
            w,
            near: FxHashMap::default(),
            over: FxHashMap::default(),
            tops: FxHashMap::default(),
            columns_made: 0,
            bodies: None,
            grown: Vec::new(),
            air: Vec::new(),
            body_columns: None,
            over_last: None,
            written_cols: FxHashSet::default(),
            taken_cols: FxHashMap::default(),
            taken_objects: FxHashMap::default(),
        }
    }

    fn has_terrain(&self) -> bool {
        self.w.terrain.job_ro.is_some() || self.w.terrain.flat_ground
    }

    pub(crate) fn terrain_voxel(&self, p: DVec3) -> IVec3 {
        ((p - self.w.terrain.origin) * 100.0).floor().as_ivec3()
    }

    /// The static objects over the 50 cm cell holding (x, z).
    fn near(&mut self, x: f64, z: f64) -> &[Near] {
        let key = ((x / INDEX_M).floor() as i32, (z / INDEX_M).floor() as i32);
        let statics = &self.w.static_matter;
        self.near.entry(key).or_insert_with(|| {
            let lo = [f64::from(key.0) * INDEX_M, f64::from(key.1) * INDEX_M];
            let wide = DVec3::splat(1e-6);
            let over = statics.objects_over(lo, [lo[0] + INDEX_M, lo[1] + INDEX_M]);
            over.into_iter().map(|o| Near { id: o.id, lo: o.lo - wide, hi: o.hi + wide }).collect()
        })
    }

    /// The static object whose matter is at a point, `except` aside.
    fn object_at(&mut self, p: DVec3, except: Option<ObjectId>) -> Option<ObjectId> {
        for i in 0..self.near(p.x, p.z).len() {
            let n = self.near(p.x, p.z)[i];
            if Some(n.id) == except || !(p.cmpge(n.lo).all() && p.cmple(n.hi).all()) {
                continue;
            }
            let Some(o) = self.w.objects.get(n.id).filter(|o| o.mode == Mode::Static) else { continue };
            if object_matter(o, object_cell(o, p)) != 0 {
                return Some(n.id);
            }
        }
        None
    }

    /// The dynamic bodies grains may meet.
    fn dynamic(&mut self) -> &[(ObjectId, DVec3, DVec3, bool)] {
        let objects = &self.w.objects;
        self.bodies.get_or_insert_with(|| {
            let moving = objects.iter().filter(|(_, o)| o.mode == Mode::Rigid && o.body.is_some() && o.soft.is_none());
            moving.map(|(id, o)| { let (lo, hi) = o.world_aabb(); (id, lo, hi, o.fragment) }).collect()
        })
    }

    /// Whether the terrain itself holds a point: its column's matter, or its relief where none is loaded.
    fn terrain_solid(&self, p: DVec3) -> bool {
        let t = &self.w.terrain;
        let v = self.terrain_voxel(p);
        match t.columns.get(&(v.x >> 6, v.z >> 6)) {
            Some(c) => v.y < c.y_min_cm || c.volume.get(v.x & 63, v.y - c.y_min_cm, v.z & 63) != 0,
            None => match &t.job_ro {
                Some(j) => j.holds_at_world(p),
                None => t.flat_ground && p.y < t.origin.y,
            },
        }
    }

    /// Matter of the space itself at a cell of the terrain: its column's, 0 over it and where none is loaded.
    fn column_matter(&self, x: i32, y: i32, z: i32) -> u8 {
        let c = self.w.terrain.columns.get(&(x >> 6, z >> 6));
        c.map_or(0, |c| c.volume.get(x & 63, y - c.y_min_cm, z & 63))
    }

    /// Whether a static object and a dynamic body stand over a column of the terrain, the last column's answers kept.
    fn over(&mut self, cx: i32, cz: i32) -> (bool, bool) {
        if let Some((k, a, b)) = self.over_last {
            if k == (cx, cz) {
                return (a, b);
            }
        }
        let answer = (self.built_over(cx, cz), self.body_over(cx, cz));
        self.over_last = Some(((cx, cz), answer.0, answer.1));
        answer
    }

    /// Whether a dynamic body's box reaches over a column of the terrain.
    fn body_over(&mut self, cx: i32, cz: i32) -> bool {
        if self.body_columns.is_none() {
            let o = self.w.terrain.origin;
            let col = |v: f64, o: f64| ((v - o) / COLUMN_M).floor() as i32;
            let mut set = FxHashSet::default();
            for &(_, lo, hi, _) in self.dynamic() {
                for x in col(lo.x, o.x)..=col(hi.x, o.x) {
                    for z in col(lo.z, o.z)..=col(hi.z, o.z) {
                        set.insert((x, z));
                    }
                }
            }
            self.body_columns = Some(set);
        }
        self.body_columns.as_ref().is_some_and(|s| s.contains(&(cx, cz)))
    }

    /// Whether a static object stands over a column.
    fn built_over(&mut self, cx: i32, cz: i32) -> bool {
        let o = self.w.terrain.origin;
        let statics = &self.w.static_matter;
        *self.over.entry((cx, cz)).or_insert_with(|| {
            let lo = [o.x + f64::from(cx) * COLUMN_M, o.z + f64::from(cz) * COLUMN_M];
            !statics.objects_over(lo, [lo[0] + COLUMN_M, lo[1] + COLUMN_M]).is_empty()
        })
    }

    /// The highest top of column (cx, cz): its highest layer of bricks with matter; NaN where none is loaded.
    fn column_top(&mut self, cx: i32, cz: i32) -> f64 {
        let t = &self.w.terrain;
        *self.tops.entry((cx, cz)).or_insert_with(|| {
            let Some(c) = t.columns.get(&(cx, cz)) else { return f64::NAN };
            let v = &c.volume;
            let top = v.bricks.keys().chain(v.uniform.iter().filter(|e| *e.1 != 0).map(|e| e.0)).map(|k| k.coords()[1] as i32 + 1).max();
            top.map_or(f64::NEG_INFINITY, |y| t.origin.y + f64::from(c.y_min_cm + y * 16) * 0.01)
        })
    }

    /// One cell laid in a static object, grown on its positive sides to hold it.
    fn lay_in(&mut self, id: ObjectId, p: DVec3, m: u8) -> Option<IVec3> {
        // (a regional object's bricks its heap can reach, generated first)
        self.w.regional_ensure_heap(id, p);
        let o = self.w.objects.get_mut(id)?;
        let c = object_cell(o, p);
        let mut dims = o.volume.dims;
        if c.min_element() < 0 {
            return None;
        }
        if c.cmpge(dims).any() {
            if o.streamed || c.max_element() + GROWTH >= MOST {
                return None;
            }
            let grown = |n: i32, c: i32| if c >= n { (c + GROWTH + 15) / 16 * 16 } else { n };
            dims = IVec3::new(grown(dims.x, c.x), grown(dims.y, c.y), grown(dims.z, c.z));
        }
        let taller = o.volume.dims != dims;
        o.volume_mut().dims = dims;
        write_object(o, c, m);
        self.air.clear();
        if taller {
            // (its box as it is now, for what is laid on it next)
            let (lo, hi) = o.world_aabb();
            for n in self.near.values_mut().flatten().filter(|n| n.id == id) {
                (n.lo, n.hi) = (n.lo.min(lo), n.hi.max(hi));
            }
        }
        self.w.static_objects_dirty = true;
        Some(c)
    }

    /// One cell laid in the terrain, its column made or grown upwards for it.
    pub(crate) fn lay_in_terrain(&mut self, v: IVec3, p: DVec3, m: u8) -> bool {
        let key = (v.x >> 6, v.z >> 6);
        let tick = self.w.tick;
        let t = &mut self.w.terrain;
        let c = t.ensure_column(key.0, key.1, tick);
        if v.y - c.y_min_cm >= c.volume.dims.y {
            self.grown.extend(t.fit(FitShape::Box { lo: p, hi: p }, true, tick));
        }
        self.write_terrain(v, m)
    }

    fn write_terrain(&mut self, v: IVec3, m: u8) -> bool {
        let key = (v.x >> 6, v.z >> 6);
        let Some(c) = self.w.terrain.columns.get_mut(&key) else { return false };
        let (x, y, z) = (v.x & (COL_SIDE - 1), v.y - c.y_min_cm, v.z & (COL_SIDE - 1));
        if y < 0 || y >= c.volume.dims.y || c.volume.get(x, y, z) == m {
            return false;
        }
        c.volume_mut().set(x, y, z, m);
        self.written_cols.insert(key);
        if m == 0 && self.built_over(key.0, key.1) {
            let e = self.taken_cols.entry(key).or_insert((v.y, v.y));
            *e = (e.0.min(v.y), e.1.max(v.y));
        }
        true
    }
}

impl GrainWorld for WorldGrains<'_> {
    fn get(&mut self, s: Space, x: i32, y: i32, z: i32) -> u8 {
        let Some(id) = s else {
            let Some(c) = self.w.terrain.columns.get(&(x >> 6, z >> 6)) else { return 255 };
            if y < c.y_min_cm {
                return 255;
            }
            let m = c.volume.get(x & 63, y - c.y_min_cm, z & 63);
            if m != 0 {
                return m;
            }
            let (statics, bodies) = self.over(x >> 6, z >> 6);
            if !statics && !bodies {
                return 0;
            }
            let (c, i) = (IVec3::new(x, y, z), air_slot(IVec3::new(x, y, z)));
            if self.air.is_empty() {
                self.air.resize(AIR_CACHE, (IVec3::MIN, false));
            }
            if self.air[i].0 != c {
                let p = self.world(s, f64::from(x), f64::from(y), f64::from(z));
                let held = (statics && self.object_at(p, None).is_some()) || (bodies && self.body(p).is_some());
                self.air[i] = (c, held);
            }
            return if self.air[i].1 { 255 } else { 0 };
        };
        let Some(o) = self.w.objects.get(id) else { return 255 };
        let d = o.volume.dims;
        if x >= 0 && y >= 0 && z >= 0 && x < d.x && y < d.y && z < d.z {
            return object_matter(o, IVec3::new(x, y, z));
        }
        let p = self.world(s, f64::from(x), f64::from(y), f64::from(z));
        if self.terrain_solid(p) || self.object_at(p, s).is_some() { 255 } else { 0 }
    }

    fn drop_run(&mut self, s: Space, x: i32, y: i32, z: i32, most: i32) -> i32 {
        // (a column of the terrain with nothing over it: read brick by brick, an empty brick passed at once; else cell by cell)
        let (cx, cz) = (x >> 6, z >> 6);
        if s.is_some() || self.over(cx, cz) != (false, false) {
            let mut d = 1;
            while d < most && self.get(s, x, y - d, z) == 0 {
                d += 1;
            }
            return d;
        }
        let Some(c) = self.w.terrain.columns.get(&(cx, cz)) else { return 1 };
        let (v, lx, lz) = (&c.volume, x & 63, z & 63);
        let mut d = 1;
        loop {
            if d >= most {
                return most;
            }
            let ly = y - c.y_min_cm - d;
            // (under the column's base: unknown, held)
            if ly < 0 {
                return d;
            }
            if ly >= v.dims.y {
                d += 1;
                continue;
            }
            let key = tp_voxel::BrickKey::from_voxel(lx, ly, lz);
            if let Some(b) = v.bricks.get(&key) {
                let mut yy = ly;
                loop {
                    if b.get((lx & 15) as usize, (yy & 15) as usize, (lz & 15) as usize) != 0 {
                        return d;
                    }
                    d += 1;
                    if d >= most {
                        return most;
                    }
                    if yy & 15 == 0 {
                        break;
                    }
                    yy -= 1;
                }
            } else if v.uniform_at(key) != 0 {
                return d;
            } else {
                d += (ly & 15) + 1;
            }
        }
    }

    fn solid_run(&mut self, s: Space, x: i32, y: i32, z: i32, most: i32) -> i32 {
        // (a column of the terrain: read brick by brick, a brick of one matter passed at once; a cell empty there asks what stands over it)
        let (cx, cz) = (x >> 6, z >> 6);
        let mut d = 1;
        while d <= most {
            let empty = 'terrain: {
                if s.is_some() {
                    break 'terrain true;
                }
                // (unknown, and all under it: held)
                let Some(c) = self.w.terrain.columns.get(&(cx, cz)) else { return most };
                let (v, lx, lz) = (&c.volume, x & 63, z & 63);
                let mut ly = y - c.y_min_cm - d;
                if ly < 0 {
                    return most;
                }
                if ly >= v.dims.y {
                    break 'terrain true;
                }
                let key = tp_voxel::BrickKey::from_voxel(lx, ly, lz);
                match v.bricks.get(&key) {
                    Some(b) => loop {
                        if b.get((lx & 15) as usize, (ly & 15) as usize, (lz & 15) as usize) == 0 {
                            break true;
                        }
                        d += 1;
                        if d > most || ly & 15 == 0 {
                            break false;
                        }
                        ly -= 1;
                    },
                    None if v.uniform_at(key) == 0 => true,
                    None => {
                        d += (ly & 15) + 1;
                        false
                    }
                }
            };
            if empty {
                if self.get(s, x, y - d, z) == 0 {
                    return d - 1;
                }
                d += 1;
            }
        }
        most
    }

    fn matter(&mut self, s: Space, x: i32, y: i32, z: i32) -> u8 {
        match s {
            None => self.column_matter(x, y, z),
            Some(id) => self.w.objects.get(id).map_or(0, |o| object_matter(o, IVec3::new(x, y, z))),
        }
    }

    fn set(&mut self, s: Space, x: i32, y: i32, z: i32, m: u8) -> bool {
        let Some(id) = s else { return self.write_terrain(IVec3::new(x, y, z), m) };
        let Some(o) = self.w.objects.get_mut(id) else { return false };
        let d = o.volume.dims;
        if x < 0 || y < 0 || z < 0 || x >= d.x || y >= d.y || z >= d.z || object_matter(o, IVec3::new(x, y, z)) == m {
            return false;
        }
        write_object(o, IVec3::new(x, y, z), m);
        if m == 0 {
            let c = IVec3::new(x, y, z);
            let e = self.taken_objects.entry(id).or_insert((c, c));
            *e = (e.0.min(c), e.1.max(c));
        }
        self.w.static_objects_dirty = true;
        self.air.clear();
        true
    }

    fn world(&self, s: Space, x: f64, y: f64, z: f64) -> DVec3 {
        let l = DVec3::new((x + 0.5) * 0.01, (y + 0.5) * 0.01, (z + 0.5) * 0.01);
        match s.and_then(|id| self.w.objects.get(id)) {
            Some(o) => o.position + to_local(o.rotation, l),
            None => self.w.terrain.origin + l,
        }
    }

    fn upright(&self, s: Space) -> bool {
        s.and_then(|id| self.w.objects.get(id)).is_none_or(|o| (o.rotation * DVec3::Y).y > UPRIGHT)
    }

    fn rests(&self, s: Space) -> bool {
        s.and_then(|id| self.w.objects.get(id)).is_some_and(|o| o.rests_on.is_some())
    }

    fn written(&mut self) -> Vec<(i32, i32)> {
        self.w.terrain.take_flow_changes()
    }

    fn alone(&mut self, s: Space, x: i32, z: i32) -> bool {
        s.is_none() && self.over(x >> 6, z >> 6) == (false, false)
    }

    fn column_base(&mut self, s: Space, x: i32, z: i32) -> Option<IVec3> {
        let c = self.w.terrain.columns.get(&(x >> 6, z >> 6)).filter(|_| s.is_none())?;
        Some(IVec3::new(c.cx * COL_SIDE, c.y_min_cm, c.cz * COL_SIDE))
    }

    fn solid(&mut self, p: DVec3) -> bool {
        self.terrain_solid(p) || self.object_at(p, None).is_some()
    }

    fn waits(&mut self, p: DVec3) -> bool {
        let v = self.terrain_voxel(p);
        let (cx, cz) = (v.x >> 6, v.z >> 6);
        if !self.has_terrain() || self.w.terrain.columns.contains_key(&(cx, cz)) {
            return false;
        }
        if self.columns_made >= DEPOSIT_COLUMNS {
            return true;
        }
        self.columns_made += 1;
        let tick = self.w.tick;
        self.w.terrain.ensure_column(cx, cz, tick);
        false
    }

    fn place(&mut self, p: DVec3, m: u8) -> Option<(Space, IVec3)> {
        // (two columns of a heap may meet in one cell, on its boundary: the second finds it taken, its heap rises)
        if self.solid(p) {
            return None;
        }
        let under = DVec3::new(p.x, p.y - 0.01, p.z);
        // (what holds it from below: the terrain's own matter first; a scattered rock or tree, the terrain's cell)
        if !self.terrain_solid(under) {
            if let Some(id) = self.object_at(under, None).filter(|id| !self.has_terrain() || !self.w.objects[*id].streamed) {
                if let Some(cell) = self.lay_in(id, p, m) {
                    return Some((Some(id), cell));
                }
            }
        }
        let cell = self.terrain_voxel(p);
        (self.has_terrain() && self.lay_in_terrain(cell, p, m)).then_some((None, cell))
    }

    fn laid_at(&mut self, p: DVec3) {
        let v = self.terrain_voxel(p);
        for dz in -1..=1 {
            for dx in -1..=1 {
                self.tops.remove(&((v.x >> 6) + dx, (v.z >> 6) + dz));
            }
        }
    }

    fn empty_brick(&mut self, p: DVec3) -> Option<Option<[DVec3; 2]>> {
        if !self.has_terrain() {
            return None;
        }
        let v = self.terrain_voxel(p);
        let t = &self.w.terrain;
        let empty = t.columns.get(&(v.x >> 6, v.z >> 6)).is_some_and(|c| {
            let y = v.y - c.y_min_cm;
            y >= c.volume.dims.y || (y >= 0 && !c.volume.has_brick(BrickKey::from_voxel(v.x & 63, y, v.z & 63)))
        });
        if !empty || self.built_over(v.x >> 6, v.z >> 6) {
            return Some(None);
        }
        let o = self.w.terrain.origin;
        let corner = |d: i32| {
            let b = IVec3::new((v.x >> 4) + d, (v.y >> 4) + d, (v.z >> 4) + d).as_dvec3();
            DVec3::new(o.x + b.x * 0.16, o.y + b.y * 0.16, o.z + b.z * 0.16)
        };
        Some(Some([corner(0), corner(1)]))
    }

    fn top(&mut self, lo: [f64; 2], hi: [f64; 2]) -> f64 {
        if !self.has_terrain() {
            return f64::NAN;
        }
        let o = self.w.terrain.origin;
        let cells = |lo: f64, hi: f64, o: f64, side: f64| ((lo - 0.01 - o) / side).floor() as i32..=((hi + 0.01 - o) / side).floor() as i32;
        let mut top = f64::NEG_INFINITY;
        for cx in cells(lo[0], hi[0], o.x, COLUMN_M) {
            for cz in cells(lo[1], hi[1], o.z, COLUMN_M) {
                let h = self.column_top(cx, cz);
                if h.is_nan() {
                    return h;
                }
                top = top.max(h);
            }
        }
        for x in cells(lo[0], hi[0], 0.0, INDEX_M) {
            for z in cells(lo[1], hi[1], 0.0, INDEX_M) {
                let (x, z) = ((f64::from(x) + 0.5) * INDEX_M, (f64::from(z) + 0.5) * INDEX_M);
                top = self.near(x, z).iter().fold(top, |t, n| t.max(n.hi.y));
            }
        }
        top
    }

    fn movable(&mut self) -> Vec<[DVec3; 2]> {
        self.dynamic().iter().filter(|b| !b.3).map(|b| [b.1, b.2]).collect()
    }

    fn body(&mut self, p: DVec3) -> Option<(ObjectId, bool)> {
        self.dynamic();
        for &(id, lo, hi, fragment) in self.bodies.iter().flatten() {
            if p.cmpge(lo).all() && p.cmplt(hi).all() && self.w.objects.get(id).is_some_and(|o| object_matter(o, object_cell(o, p)) != 0) {
                return Some((id, fragment));
            }
        }
        None
    }

    fn on_body(&mut self, body: ObjectId, p: DVec3, ms: &[u8]) -> usize {
        let Some(o) = self.w.objects.get_mut(body) else { return 0 };
        let laid = lay_on_body(o, p, ms);
        // (its box as it is now; its matter changed, the air read through it is read again)
        let (lo, hi) = o.world_aabb();
        for b in self.bodies.iter_mut().flatten().filter(|b| b.0 == body) {
            (b.1, b.2) = (lo, hi);
        }
        self.body_columns = None;
        self.over_last = None;
        self.air.clear();
        laid
    }
}

/// How far into a body a grain may be read at the end of a step (cells): 20 m/s.
const DEEPEST: usize = 33;

/// The cells `ms` heaped on a movable body around a point, in its frame (`onBody`): the same compact heap as on the ground, the body's
/// block grown on its positive sides to hold it. How many were laid. (The grain is read inside the body's matter: it rises out of it first.
/// The oracle skips each column that is solid at the grain's level, all of a flat top's: every grain landing there is lost.)
fn lay_on_body(o: &mut VoxelObject, mut p: DVec3, ms: &[u8]) -> usize {
    for _ in 0..DEEPEST {
        if object_matter(o, object_cell(o, p)) == 0 {
            break;
        }
        p.y += 0.01;
    }
    let mut heap: Vec<(i32, i32, i32)> = (0..6).flat_map(|y| (-2..=2).flat_map(move |z| (-2..=2).map(move |x| (x, y, z)))).collect();
    heap.sort_by_key(|&(x, y, z)| (y, x * x + z * z));
    // (each column's top, in the body's cells)
    let mut tops: FxHashMap<(i32, i32), IVec3> = FxHashMap::default();
    let mut laid = 0;
    for (x, y, z) in heap {
        if laid == ms.len() {
            break;
        }
        let mut c = object_cell(o, p + DVec3::new(f64::from(x) * 0.01, 0.0, f64::from(z) * 0.01));
        let solid = |c: IVec3| o.volume.get(c.x, c.y, c.z) != 0;
        if y == 0 {
            if solid(c) {
                continue;
            }
            for _ in 0..8 {
                if solid(c - IVec3::Y) {
                    break;
                }
                c.y -= 1;
            }
            if !solid(c - IVec3::Y) {
                continue;
            }
        } else {
            let Some(&t) = tops.get(&(x, z)) else { continue };
            c = t + IVec3::Y;
            if solid(c) {
                continue;
            }
        }
        if c.min_element() < 0 || c.max_element() >= MOST {
            continue;
        }
        let grown = |n: i32, c: i32| if c >= n { (c / 16 + 1) * 16 } else { n };
        let d = o.volume.dims;
        let v = o.volume_mut();
        v.dims = IVec3::new(grown(d.x, c.x), grown(d.y, c.y), grown(d.z, c.z));
        v.set(c.x, c.y, c.z, ms[laid]);
        laid += 1;
        tops.insert((x, z), c);
    }
    laid
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Command, FIXED_DT, ModifyOp, ModifyShape, UndoMode};

    /// The matter under a cell, read brick by brick, is what reading it cell by cell gives: in the ground dug, at its bricks' edges, under its columns, out of those
    /// loaded, and where an object stands in the hole.
    #[test]
    fn matter_under_a_cell_is_counted_as_cell_by_cell() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");
        let loaded = tp_scene::load_scene("mountains", &tp_scene::FsAssetSource::new(dir)).unwrap();
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        let at = DVec3::from_array(loaded.description.camera.as_ref().unwrap().target);
        w.focus = at;
        (0..200).for_each(|_| drop(w.step(FIXED_DT)));
        let g = DVec3::new(at.x, w.terrain.ground_height_m(at.x, at.z), at.z);
        for k in 0..12 {
            let a = g + DVec3::new(-1.3 + 0.21 * f64::from(k), -2.5 + 0.17 * f64::from(k % 5), -0.4 + 0.13 * f64::from(k % 3));
            let shape = ModifyShape::Box { min: a.to_array(), max: (a + DVec3::new(0.11, 0.3, 1.1)).to_array() };
            w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets: None });
        }
        let stone = w.palette.material_index("stone").unwrap();
        w.apply_command(Command::AddBlock {
            name: "post".into(),
            origin: g + DVec3::new(-0.6, -2.4, -0.3),
            rotation: glam::DQuat::IDENTITY,
            dims_cm: [20, 60, 20],
            material: stone,
            mode: Mode::Static,
            undo: UndoMode::None,
        });
        w.step(FIXED_DT);
        let c = ((g - w.terrain.origin) * 100.0).floor().as_ivec3();
        let mut host = WorldGrains::new(&mut w);
        let (mut rng, mut seen) = (tp_math::Mulberry32::new(3), [0usize; 4]);
        for i in 0..60_000 {
            let mut r = |n: i32| (rng.next_f64() * f64::from(n)) as i32;
            // (one in ten far off: unloaded columns)
            let wide = if i % 10 == 0 { 40_000 } else { 320 };
            let (x, y, z, most) = (c.x + r(wide) - wide / 2, c.y + 20 - r(400), c.z + r(wide) - wide / 2, 1 + r(96));
            let want = (1..=most).take_while(|j| host.get(None, x, y - j, z) != 0).count() as i32;
            assert_eq!(host.solid_run(None, x, y, z, most), want, "under {x}, {y}, {z}, {most} at most");
            seen[if want == 0 { 0 } else if want < 16 { 1 } else if want < most { 2 } else { 3 }] += 1;
        }
        assert!(seen.iter().all(|n| *n > 100), "nothing under, a little, much, all asked: {seen:?}");
    }
}
