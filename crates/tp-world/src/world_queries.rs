//! The public queries of a world, for a game (`queries.ts`, phases 37.5 and 38): rays filtered (terrain, static objects, bodies, by
//! matter, objects ignored), a box free, a prefab's shape put down free, an upright capsule free or swept, the ground under a point, a place
//! to appear (`find_spawn`: a safe ground and the room of a body). The authority's queries (the oracle's `{ mirror: false }`: the port's
//! renderer shares the world, it has no page mirror). Built on the static matter read in its voxels (`StaticMatter`, the walker's), never
//! Rapier's: the bodies (rigid and kinematic objects, an actor's limp parts) are read in their voxels where they are now.
//!
//! A query that crosses a column on its way (asked of the column threads and not arrived, [`TerrainStream::is_pending`]) answers
//! [`Pending`], never "empty"; a filter's `relief` reads such a column as its relief as generated instead.
//!
//! The animated actors' parts are read apart, only when a filter asks for them (`actors`: they move at every step), in their own static
//! matter made at the first such query; a filter's `ignoreActors` leaves every part of those actors out of every query (a caster's own
//! body without listing its parts).
//!
//! [`TerrainStream::is_pending`]: crate::terrain_stream::TerrainStream::is_pending

use std::cell::OnceCell;

use glam::{DVec3, IVec3};
use rustc_hash::FxHashSet;
use tp_math::{js_cos, js_sin};
use tp_physics::{ObjectId, StaticCursor, StaticMatter, StaticRayHit};
use tp_scene::PartsPrefab;
use tp_scene::models::gltf::{js_hypot, js_round};
use tp_voxel::BRICK_CELLS;

use crate::object::{Mode, VoxelObject};
use crate::world::VoxelWorld;

/// What a query does not know yet: a column it crosses is on its way (`PENDING`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pending;

/// A query's answer, or [`Pending`].
pub type Query<T> = Result<T, Pending>;

/// What a ray or a box meets (`QueryFilter`): the terrain (its columns, the relief where none is loaded), static objects, bodies; only
/// some matters (ids of matters or entries: their painted entries stand for them); objects ignored by id (the caster's own parts); a column
/// on its way read as its relief as generated (`relief`); the plants one goes through as well (`whole`: a bush whose scatter rule says it is
/// not `solid` stops no ray and takes no room otherwise).
#[derive(Debug, Clone, Default)]
pub struct QueryFilter {
    pub terrain: Option<bool>,
    pub statics: Option<bool>,
    pub bodies: Option<bool>,
    pub matters: Vec<String>,
    pub ignore: Vec<String>,
    pub relief: bool,
    pub whole: bool,
    /// The animated actors' parts too (where their clip puts them; a limp part is a body): every actor's, or these actors' (`actors`).
    pub actors: ActorsFilter,
    /// Every part of some actors left out, limp or not (`ignoreActors`).
    pub ignore_actors: ActorsFilter,
}

/// A filter's actors (`actorsOf`): none, every actor, or these actors (by id; an empty list: none).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ActorsFilter {
    #[default]
    None,
    All,
    Only(Vec<String>),
}

impl ActorsFilter {
    /// None, all, or the actors' indices among the world's model actors.
    fn resolve(&self, world: &VoxelWorld) -> Option<Option<FxHashSet<usize>>> {
        match self {
            ActorsFilter::None => None,
            ActorsFilter::All => Some(None),
            ActorsFilter::Only(ids) if ids.is_empty() => None,
            ActorsFilter::Only(ids) => Some(Some(ids.iter().filter_map(|id| world.model_actors.index_of(id)).collect())),
        }
    }
}

/// Whether part `id`'s actor is among `set` (`None`: every actor).
fn among(world: &VoxelWorld, set: &Option<FxHashSet<usize>>, id: ObjectId) -> bool {
    world.model_actors.part_of.get(&id).is_some_and(|&(ai, _)| set.as_ref().is_none_or(|s| s.contains(&ai)))
}

/// What a ray met (`QueryHit`): its distance, point, normal, the object (`None`: the terrain) and its matter (an entry of the palette),
/// the terrain's column met (its id, loaded or not), whether met in a column not loaded, read as its relief (`relief`).
#[derive(Debug, Clone, PartialEq)]
pub struct QueryHit {
    pub t: f64,
    pub point: DVec3,
    pub normal: DVec3,
    pub object: Option<String>,
    pub matter: u8,
    pub column: Option<String>,
    pub relief: bool,
    /// An actor's part met: its actor, its part (its bone's name), the point in the part's frame (m from its corner).
    pub actor: Option<String>,
    pub part: Option<String>,
    pub local: Option<DVec3>,
}

/// A body's room and the ground it wants (`SpawnOptions`): its radius and height (m), the ground searched within `reach` m around the
/// point by steps of `step` m, from `above` m above it down to `below` m under it, no steeper than `slope` degrees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpawnOptions {
    pub radius: f64,
    pub height: f64,
    pub reach: f64,
    pub step: f64,
    pub above: f64,
    pub below: f64,
    pub slope: f64,
}

/// A person's (`SPAWN_DEFAULTS`: the walker's).
pub const SPAWN_DEFAULTS: SpawnOptions = SpawnOptions { radius: 0.25, height: 1.7, reach: 4.0, step: 0.5, above: 3.0, below: 20.0, slope: 40.0 };

impl Default for SpawnOptions {
    fn default() -> Self {
        SPAWN_DEFAULTS
    }
}

const RAY_MOST: usize = 200;
const COLUMN_METRES: f64 = 0.64;

/// A body for the queries (`isBody`): a rigid or kinematic object where it is now; an animated actor's part (driven, no body) is not
/// (a decor's scattered object is static: never a body).
fn is_body(o: &VoxelObject) -> bool {
    matches!(o.mode, Mode::Rigid | Mode::Kinematic) && !is_animated_part(o)
}

/// An animated actor's part (`isAnimatedPart`: met by a query only when its filter asks for actors).
fn is_animated_part(o: &VoxelObject) -> bool {
    o.mode == Mode::Kinematic && o.actor_id.is_some()
}

/// A world's queries (`WorldQueries`): the static matter as the world keeps it, the bodies read where they are when made; the animated
/// actors' parts where they are, made at the first query that asks for them.
pub struct WorldQueries<'w> {
    world: &'w VoxelWorld,
    bodies: StaticMatter,
    body_ids: FxHashSet<ObjectId>,
    parts: OnceCell<StaticMatter>,
}

/// The two cursors of a query: the static matter (terrain and static objects) and the bodies.
struct Cursors<'a> {
    statics: StaticCursor<'a>,
    bodies: StaticCursor<'a>,
}

impl Cursors<'_> {
    fn select(&mut self, lo: DVec3, hi: DVec3) -> bool {
        let a = self.statics.select(lo, hi);
        let b = self.bodies.select(lo, hi);
        a || b
    }
    fn wide(&mut self) {
        self.statics.wide();
        self.bodies.wide();
    }
    fn clear(&mut self, lo: DVec3, hi: DVec3) -> bool {
        self.statics.clear(lo, hi) && self.bodies.clear(lo, hi)
    }
    fn at(&mut self, x: f64, y: f64, z: f64) -> u8 {
        let m = self.statics.at(x, y, z);
        if m != 0 { m } else { self.bodies.at(x, y, z) }
    }
    /// The nearer of the two hits (the static matter's on a tie: its candidates come first in a list of the world's objects).
    fn ray(&mut self, o: DVec3, n: DVec3, length: f64) -> Option<StaticRayHit> {
        let a = self.statics.ray(o, n, length, true);
        let b = self.bodies.ray(o, n, length, true);
        match (a, b) {
            (Some(x), Some(y)) => Some(if y.t < x.t { y } else { x }),
            (x, y) => x.or(y),
        }
    }
}

impl<'w> WorldQueries<'w> {
    /// The queries of `world` as it is now (its bodies where they are: made again after a step).
    pub fn new(world: &'w VoxelWorld) -> Self {
        let mut bodies = StaticMatter::new(&world.palette);
        let list: Vec<_> = world.objects.values().filter(|o| is_body(o) && o.volume.solid_count > 0).map(|o| o.as_static_entry()).collect();
        let body_ids = list.iter().map(|e| e.id).collect();
        bodies.set_objects(list);
        Self { world, bodies, body_ids, parts: OnceCell::new() }
    }

    /// The animated actors' parts as static matter (`parts`), made once.
    fn parts(&self) -> &StaticMatter {
        self.parts.get_or_init(|| {
            let mut m = StaticMatter::new(&self.world.palette);
            let list = self
                .world
                .objects
                .iter()
                .filter(|(id, o)| is_animated_part(o) && o.volume.solid_count > 0 && self.world.model_actors.part_of.contains_key(id))
                .map(|(_, o)| o.as_static_entry())
                .collect();
            m.set_objects(list);
            m
        })
    }

    fn cursors(&self) -> Cursors<'_> {
        Cursors { statics: self.world.static_matter.cursor(), bodies: self.bodies.cursor() }
    }

    /// The candidates of box [lo, hi] as the filter says (`prepare`): every part of the actors `ignoreActors` names left out.
    fn prepare(&self, c: &mut Cursors<'_>, lo: DVec3, hi: DVec3, f: &QueryFilter) {
        let (statics, bodies) = (f.statics.unwrap_or(true), f.bodies.unwrap_or(true));
        let objects = &self.world.objects;
        let away = f.ignore_actors.resolve(self.world);
        let w = self.world;
        let ignored = |id: ObjectId| {
            (!f.ignore.is_empty() && objects.get(id).is_some_and(|o| f.ignore.iter().any(|x| *x == o.name))) || away.as_ref().is_some_and(|s| among(w, s, id))
        };
        let body_ids = &self.body_ids;
        let skip = |id: ObjectId| ignored(id) || (if body_ids.contains(&id) { !bodies } else { !statics });
        if f.whole {
            c.statics.prepare_whole(lo, hi, f.terrain.unwrap_or(true), skip, false);
        } else {
            c.statics.prepare(lo, hi, f.terrain.unwrap_or(true), skip, false);
        }
        c.bodies.prepare(lo, hi, false, |id| ignored(id) || !bodies, false);
    }

    /// The animated parts a filter asks for, prepared in box [lo, hi] (`prepareParts`): none when it asks for none.
    fn prepare_parts(&self, lo: DVec3, hi: DVec3, f: &QueryFilter) -> Option<StaticCursor<'_>> {
        let want = f.actors.resolve(self.world)?;
        if self.world.model_actors.list.is_empty() {
            return None;
        }
        let away = f.ignore_actors.resolve(self.world);
        let (w, objects) = (self.world, &self.world.objects);
        let mut c = self.parts().cursor();
        c.prepare(
            lo,
            hi,
            false,
            |id| {
                (!f.ignore.is_empty() && objects.get(id).is_some_and(|o| f.ignore.iter().any(|x| *x == o.name)))
                    || !among(w, &want, id)
                    || away.as_ref().is_some_and(|s| among(w, s, id))
            },
            false,
        );
        (!c.is_empty()).then_some(c)
    }

    /// The matters a filter keeps (`matterSet`): each named matter's (or entry's) matter.
    fn matter_set(&self, f: &QueryFilter) -> Option<FxHashSet<u8>> {
        if f.matters.is_empty() {
            return None;
        }
        let p = &self.world.palette;
        Some(f.matters.iter().filter_map(|m| p.material_index(m.as_str()).ok()).map(|i| p.matter_of(i)).collect())
    }

    /// Whether a column under box [lo, hi] is on its way (`pending`).
    pub fn pending(&self, lo: DVec3, hi: DVec3) -> bool {
        let t = &self.world.terrain;
        if t.gen_cfg.is_none() {
            return false;
        }
        let (x0, z0) = t.col_coords(lo.x, lo.z);
        let (x1, z1) = t.col_coords(hi.x, hi.z);
        for cz in z0..=z1 {
            for cx in x0..=x1 {
                if t.is_pending(cx, cz) {
                    return true;
                }
            }
        }
        false
    }

    /// How far along a ray from `o` along `n` the first column on its way begins (infinity when none): the columns it crosses in order,
    /// by their squares on the ground (`pendingAlong`).
    fn pending_along(&self, o: DVec3, n: DVec3, length: f64) -> f64 {
        let t = &self.world.terrain;
        let Some(cfg) = t.gen_cfg.as_ref() else { return f64::INFINITY };
        let (s, origin) = (COLUMN_METRES, cfg.spec.origin);
        let x = (o.x - origin[0]) / s;
        let z = (o.z - origin[2]) / s;
        let (mut cx, mut cz) = (x.floor() as i32, z.floor() as i32);
        let sx = if n.x > 0.0 { 1 } else if n.x < 0.0 { -1 } else { 0 };
        let sz = if n.z > 0.0 { 1 } else if n.z < 0.0 { -1 } else { 0 };
        let dx = if sx != 0 { (s / n.x).abs() } else { f64::INFINITY };
        let dz = if sz != 0 { (s / n.z).abs() } else { f64::INFINITY };
        let mut tx = if sx > 0 { (cx as f64 + 1.0 - x) * dx } else if sx < 0 { (x - cx as f64) * dx } else { f64::INFINITY };
        let mut tz = if sz > 0 { (cz as f64 + 1.0 - z) * dz } else if sz < 0 { (z - cz as f64) * dz } else { f64::INFINITY };
        let mut at = 0.0;
        for _ in 0..4096 {
            if at > length {
                break;
            }
            if t.is_pending(cx, cz) {
                return at;
            }
            if tx < tz {
                at = tx;
                tx += dx;
                cx += sx;
            } else {
                at = tz;
                tz += dz;
                cz += sz;
            }
        }
        f64::INFINITY
    }

    /// The first thing a ray from `o` along `d` (normalised here) meets within `length` m, as the filter says; `None` when nothing;
    /// [`Pending`] when a column on its way is reached before what it meets.
    pub fn ray(&self, o: DVec3, d: DVec3, length: f64, f: &QueryFilter) -> Query<Option<QueryHit>> {
        let l = js_hypot(&[d.x, d.y, d.z]);
        if !(l > 0.0) || !(length > 0.0) {
            return Ok(None);
        }
        let n = DVec3::new(d.x / l, d.y / l, d.z / l);
        let gap = self.pending_along(o, n, length);
        let reach = if f.relief { length } else { length.min(gap) };
        let end = DVec3::new(o.x + n.x * reach, o.y + n.y * reach, o.z + n.z * reach);
        let (lo, hi) = (o.min(end), o.max(end));
        let mut c = self.cursors();
        self.prepare(&mut c, lo, hi, f);
        let only = self.matter_set(f);
        let mut best: Option<QueryHit> = None;
        // (a matter not asked for: the ray goes on a cell past it)
        let mut from = 0.0;
        let mut k = 0;
        while k < RAY_MOST && from < reach {
            let p = DVec3::new(o.x + n.x * from, o.y + n.y * from, o.z + n.z * from);
            let Some(h) = c.ray(p, n, reach - from) else { break };
            let t = from + h.t;
            if only.as_ref().is_none_or(|s| s.contains(&self.world.palette.matter_of(h.matter))) {
                best = Some(self.hit_of(o, n, t, &h));
                break;
            }
            from = t + 0.011;
            k += 1;
        }
        // (the animated actors' parts, when asked: the nearer of the two)
        if let Some(mut parts) = self.prepare_parts(lo, hi, f) {
            let most = best.as_ref().map_or(reach, |b| b.t);
            let mut from2 = 0.0;
            let mut k = 0;
            while k < RAY_MOST && from2 < most {
                let p = DVec3::new(o.x + n.x * from2, o.y + n.y * from2, o.z + n.z * from2);
                let Some(h) = parts.ray(p, n, most - from2, true) else { break };
                let t = from2 + h.t;
                if only.as_ref().is_none_or(|s| s.contains(&self.world.palette.matter_of(h.matter))) {
                    if best.as_ref().is_none_or(|b| t < b.t) {
                        best = Some(self.hit_of(o, n, t, &h));
                    }
                    break;
                }
                from2 = t + 0.011;
                k += 1;
            }
        }
        if let Some(mut b) = best {
            // (the terrain met in a column on its way, its relief as generated)
            if b.object.is_none() && self.relief_at(b.point, n) {
                b.relief = true;
            }
            return Ok(Some(b));
        }
        if gap <= length && !f.relief { Err(Pending) } else { Ok(None) }
    }

    /// Whether the terrain's column under a hit is not loaded (its relief read as generated).
    fn relief_at(&self, point: DVec3, n: DVec3) -> bool {
        let t = &self.world.terrain;
        if t.gen_cfg.is_none() {
            return false;
        }
        let (cx, cz) = t.col_coords(point.x + n.x * 0.005, point.z + n.z * 0.005);
        !t.columns.contains_key(&(cx, cz))
    }

    /// A ray's hit as a query tells it (`hitOf`): its object (or the terrain's column).
    fn hit_of(&self, o: DVec3, n: DVec3, t: f64, h: &StaticRayHit) -> QueryHit {
        let point = DVec3::new(o.x + n.x * t, o.y + n.y * t, o.z + n.z * t);
        let tf = &self.world.terrain;
        let (object, column) = match (h.object, h.is_column) {
            (Some(id), false) => (self.world.objects.get(id).map(|x| x.name.clone()), None),
            _ if tf.gen_cfg.is_some() => {
                let (cx, cz) = tf.col_coords(point.x + n.x * 0.005, point.z + n.z * 0.005);
                (None, Some(tf.column_id(cx, cz)))
            }
            _ => (None, None),
        };
        let mut hit = QueryHit { t, point, normal: h.normal, object, matter: h.matter, column, relief: false, actor: None, part: None, local: None };
        // (an actor's part: its actor, its part's name, the point in its frame)
        if let Some((o, &(ai, _))) = h.object.and_then(|id| Some((self.world.objects.get(id)?, self.world.model_actors.part_of.get(&id)?))) {
            let actor = &self.world.model_actors.list[ai].id;
            let prefix = format!("{actor}/");
            hit.part = Some(o.name.strip_prefix(&prefix).unwrap_or(&o.name).to_string());
            hit.actor = Some(actor.clone());
            let q = [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w];
            hit.local = Some(DVec3::from_array(crate::model_actors::to_local_pose(point.to_array(), (o.position.to_array(), q))));
        }
        hit
    }

    /// Whether box [lo, hi] (world metres) holds nothing the filter reads; [`Pending`] when its columns are on their way.
    pub fn box_free(&self, lo: DVec3, hi: DVec3, f: &QueryFilter) -> Query<bool> {
        if !f.relief && self.pending(lo, hi) {
            return Err(Pending);
        }
        let mut c = self.cursors();
        self.prepare(&mut c, lo, hi, f);
        if c.clear(lo, hi) {
            return Ok(true);
        }
        // (exact at any size, no budget: the box halved where the static matter's bricks say it may hold matter, read cell by cell of
        // 2 cm only where it may)
        let only = self.matter_set(f);
        Ok(self.free_in(&mut c, lo, hi, only.as_ref(), 0))
    }

    fn free_in(&self, c: &mut Cursors<'_>, lo: DVec3, hi: DVec3, only: Option<&FxHashSet<u8>>, depth: u32) -> bool {
        if !c.select(lo, hi) {
            c.wide();
            return true;
        }
        let step = 0.02;
        let (sx, sy, sz) = (hi.x - lo.x, hi.y - lo.y, hi.z - lo.z);
        let n = (sx / step - 1e-9).ceil() * (sy / step - 1e-9).ceil() * (sz / step - 1e-9).ceil();
        if n <= 4096.0 || depth > 40 {
            let mut z = lo.z + step / 2.0;
            while z < hi.z {
                let mut y = lo.y + step / 2.0;
                while y < hi.y {
                    let mut x = lo.x + step / 2.0;
                    while x < hi.x {
                        let m = c.at(x, y, z);
                        if m != 0 && only.is_none_or(|s| s.contains(&self.world.palette.matter_of(m))) {
                            c.wide();
                            return false;
                        }
                        x += step;
                    }
                    y += step;
                }
                z += step;
            }
            c.wide();
            return true;
        }
        c.wide();
        // (halved across its longest side, on the 2 cm grid of its cells)
        let a = if sx >= sy && sx >= sz { 0 } else if sy >= sz { 1 } else { 2 };
        let mid = lo[a] + 1.0f64.max(js_round((hi[a] - lo[a]) / step / 2.0)) * step;
        let (mut h1, mut l2) = (hi, lo);
        h1[a] = mid;
        l2[a] = mid;
        self.free_in(c, lo, h1, only, depth + 1) && self.free_in(c, l2, hi, only, depth + 1)
    }

    /// Whether a prefab (`parts`, as `place` takes it) put down with its bottom's centre at `point` and turned by `yaw` degrees about y
    /// holds nothing the filter reads where its own cells are (its cells tested, not its box; its bottom centimetre left out: the support
    /// it stands on); [`Pending`] when its columns are on their way.
    pub fn shape_free(&self, prefab: &PartsPrefab, point: DVec3, yaw: f64, f: &QueryFilter) -> Result<Query<bool>, tp_scene::SceneError> {
        let dims = tp_scene::prefab::prefab_size(prefab)?;
        let palette = &self.world.palette;
        let shape = tp_scene::prefab::compile_prefab(prefab, |m| {
            palette.material_index(m).map_err(|e| tp_scene::SceneError::validation(format!("{e}")))
        })?;
        Ok(self.matter_free(&shape, dims, point, yaw, f))
    }

    /// [`Self::shape_free`] for the matter `shape` makes in a box of `dims` voxels.
    pub fn matter_free(&self, shape: &dyn tp_voxel::VoxelGenerator, dims: [i32; 3], point: DVec3, yaw: f64, f: &QueryFilter) -> Query<bool> {
        let palette = &self.world.palette;
        let h = yaw * std::f64::consts::PI / 360.0;
        let (s, c) = (js_sin(h), js_cos(h));
        // (the yaw's rotation, as `place` turns an object: x' = cos θ x + sin θ z, z' = −sin θ x + cos θ z)
        let (cs, sn) = (c * c - s * s, 2.0 * s * c);
        let (cx, cz) = (dims[0] as f64 * 0.005, dims[2] as f64 * 0.005);
        let corner = DVec3::new(point.x - (cs * cx + sn * cz), point.y, point.z - (-sn * cx + cs * cz));
        let to_world = |x: f64, y: f64, z: f64| DVec3::new(corner.x + cs * x + sn * z, corner.y + y, corner.z - sn * x + cs * z);
        let reach = js_hypot(&[dims[0] as f64, dims[2] as f64]) * 0.01;
        let lo = DVec3::new(point.x - reach, point.y, point.z - reach);
        let hi = DVec3::new(point.x + reach, point.y + dims[1] as f64 * 0.01, point.z + reach);
        if !f.relief && self.pending(lo, hi) {
            return Err(Pending);
        }
        let mut cur = self.cursors();
        self.prepare(&mut cur, lo, hi, f);
        if cur.clear(lo, hi) {
            return Ok(true);
        }
        let only = self.matter_set(f);
        let mut brick = [0u8; BRICK_CELLS];
        for bz in (0..dims[2]).step_by(16) {
            for by in (0..dims[1]).step_by(16) {
                for bx in (0..dims[0]).step_by(16) {
                    let bl = IVec3::new(bx, by, bz);
                    let bh = IVec3::new((bx + 16).min(dims[0]), (by + 16).min(dims[1]), (bz + 16).min(dims[2]));
                    let kind = shape.classify(bl, bh);
                    if kind == 0 {
                        continue;
                    }
                    // (the brick's box in the world, its corners turned)
                    let (mut blo, mut bhi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
                    for k in 0..8 {
                        let w = to_world(
                            (if k & 1 != 0 { bh.x } else { bl.x }) as f64 * 0.01,
                            (if k & 2 != 0 { bh.y } else { bl.y }) as f64 * 0.01,
                            (if k & 4 != 0 { bh.z } else { bl.z }) as f64 * 0.01,
                        );
                        blo = blo.min(w);
                        bhi = bhi.max(w);
                    }
                    if !cur.select(blo, bhi) {
                        cur.wide();
                        continue;
                    }
                    brick.fill(0);
                    if kind > 0 {
                        brick.fill(kind as u8);
                    } else {
                        shape.fill(bl, bh, &mut brick);
                    }
                    for z in bl.z..bh.z {
                        for y in bl.y.max(1)..bh.y {
                            for x in bl.x..bh.x {
                                if brick[((x & 15) + 16 * (y & 15) + 256 * (z & 15)) as usize] == 0 {
                                    continue;
                                }
                                let w = to_world((x as f64 + 0.5) * 0.01, (y as f64 + 0.5) * 0.01, (z as f64 + 0.5) * 0.01);
                                let m = cur.at(w.x, w.y, w.z);
                                if m != 0 && only.as_ref().is_none_or(|s| s.contains(&palette.matter_of(m))) {
                                    cur.wide();
                                    return Ok(false);
                                }
                            }
                        }
                    }
                    cur.wide();
                }
            }
        }
        Ok(true)
    }

    /// Whether an upright capsule standing at `feet` (radius, height) is free: its box clear, else no matter met by upright rays along its
    /// axis and two rings (at 0.5 and 0.98 of its radius, 4 and 8 of them), from just above its foot to its top.
    pub fn capsule_free(&self, feet: DVec3, radius: f64, height: f64, f: &QueryFilter) -> Query<bool> {
        let lo = DVec3::new(feet.x - radius, feet.y, feet.z - radius);
        let hi = DVec3::new(feet.x + radius, feet.y + height, feet.z + radius);
        if !f.relief && self.pending(lo, hi) {
            return Err(Pending);
        }
        {
            let mut c = self.cursors();
            self.prepare(&mut c, lo, hi, f);
            if c.clear(lo, hi) {
                return Ok(true);
            }
        }
        let pi = std::f64::consts::PI;
        let mut lines: Vec<(f64, f64)> = vec![(0.0, 0.0)];
        for k in 0..4 {
            lines.push((0.5 * radius * js_cos((k as f64 * pi) / 2.0), 0.5 * radius * js_sin((k as f64 * pi) / 2.0)));
        }
        for k in 0..8 {
            lines.push((0.98 * radius * js_cos((k as f64 * pi) / 4.0), 0.98 * radius * js_sin((k as f64 * pi) / 4.0)));
        }
        for (dx, dz) in lines {
            let o = DVec3::new(feet.x + dx, feet.y + 0.02, feet.z + dz);
            if self.ray(o, DVec3::Y, height - 0.04, f)?.is_some() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// An upright capsule standing at `feet` moved along `d` up to `length` m: how far it goes before it meets something (rays from its
    /// axis and its sides at three heights), the hit, or `None` when the whole way is free.
    pub fn sweep_capsule(&self, feet: DVec3, radius: f64, height: f64, d: DVec3, length: f64, f: &QueryFilter) -> Query<Option<QueryHit>> {
        let mut best: Option<QueryHit> = None;
        let l = js_hypot(&[d.x, d.y, d.z]);
        if !(l > 0.0) {
            return Ok(None);
        }
        let n = DVec3::new(d.x / l, d.y / l, d.z / l);
        let side = if n.y.abs() > 0.9 { DVec3::X } else { DVec3::new(-n.z, 0.0, n.x) };
        let s = js_hypot(&[side.x, side.z]);
        let s = if s == 0.0 || s.is_nan() { 1.0 } else { s };
        for h in [0.3f64.min(height / 4.0), height / 2.0, height - 0.05] {
            for k in [-1.0, 0.0, 1.0] {
                let o = DVec3::new(feet.x + (side.x / s) * radius * 0.75 * k, feet.y + h, feet.z + (side.z / s) * radius * 0.75 * k);
                if let Some(hit) = self.ray(o, n, length + radius, f)? {
                    // (the oracle compares a hit's own t with the best's, the radius already taken off it)
                    if best.as_ref().is_none_or(|b| hit.t < b.t) {
                        best = Some(QueryHit { t: (hit.t - radius).max(0.0), ..hit });
                    }
                }
            }
        }
        Ok(best)
    }

    /// The ground under (x, z) (`groundAt`): the first matter down from `above` m over `from` (or over the highest a ray could start at),
    /// as a hit, down to `below` m under it.
    pub fn ground_at(&self, x: f64, z: f64, from: Option<f64>, above: f64, below: f64, f: &QueryFilter) -> Query<Option<QueryHit>> {
        let top = match from {
            Some(y) if y.is_finite() => y + above,
            _ => self.top_at(x, z) + above,
        };
        self.ray(DVec3::new(x, top, z), DVec3::NEG_Y, above + below, f)
    }

    /// A height under which the ground under (x, z) surely is (`topAt`): the terrain's relief as generated plus its tallest objects.
    fn top_at(&self, x: f64, z: f64) -> f64 {
        let t = &self.world.terrain;
        let mut y = if t.gen_cfg.is_some() {
            t.pristine_top_at(x, z).unwrap_or(0.0) + 1.0
        } else {
            0.0
        };
        for o in self.world.objects.values() {
            if matches!(o.mode, Mode::Fluid | Mode::Debris) {
                continue;
            }
            let (lo, hi) = o.world_aabb();
            if x >= lo.x && x <= hi.x && z >= lo.z && z <= hi.z && hi.y > y {
                y = hi.y;
            }
        }
        y
    }

    /// A place for a body to appear near `near` (`findSpawn`): its feet on a ground no steeper than `slope` (the static matter and the
    /// terrain, never a body), the room of its capsule free of everything, the nearest such point on rings of `step` m within `reach` m.
    /// Its feet, `None` when there is none, [`Pending`] when the columns around are on their way.
    pub fn find_spawn(&self, near: DVec3, o: &SpawnOptions) -> Query<Option<DVec3>> {
        let pi = std::f64::consts::PI;
        let cos = js_cos((o.slope * pi) / 180.0);
        if self.pending(
            DVec3::new(near.x - o.reach, near.y - o.below, near.z - o.reach),
            DVec3::new(near.x + o.reach, near.y + o.above + o.height, near.z + o.reach),
        ) {
            return Err(Pending);
        }
        let ground = QueryFilter { bodies: Some(false), ..Default::default() };
        let mut ring = 0u32;
        while ring as f64 * o.step <= o.reach + 1e-9 {
            let r = ring as f64 * o.step;
            let n = if ring == 0 { 1 } else { 6.0f64.max(js_round((2.0 * pi * r) / o.step)) as u32 };
            for i in 0..n {
                let a = (2.0 * pi * i as f64) / n as f64;
                let (x, z) = (near.x + r * js_sin(a), near.z + r * js_cos(a));
                let Some(g) = self.ground_at(x, z, Some(near.y), o.above, o.below, &ground)? else { continue };
                if g.normal.y < cos {
                    continue;
                }
                let feet = DVec3::new(x, g.point.y + 0.01, z);
                if self.capsule_free(feet, o.radius, o.height, &QueryFilter::default())? {
                    return Ok(Some(feet));
                }
            }
            ring += 1;
        }
        Ok(None)
    }
}
