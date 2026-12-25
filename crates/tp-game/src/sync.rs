//! The world drawn as it is ([`WorldSync`], `tp-app`'s and every game's): its objects moved, edited, made and taken away, their
//! lights, the regional objects' edited bricks; the water, the weather, the effects and the particles; the terrain's edits and the
//! scattered objects taken out of its tree. And the camera shaken by blasts ([`shake_camera`]).

use std::collections::HashMap;

use glam::{DQuat, DVec3};
use tp_physics::{DustParticle, ObjectId};
use tp_render::splashes::{Jet, SplashWorld, Splashes};
use tp_render::{Camera, GpuContext, SeaMapData, VoxelRenderer};
use tp_world::VoxelWorld;
use web_time::Instant;

fn display_pose(
    world: &VoxelWorld,
    prev: &HashMap<ObjectId, (DVec3, DQuat)>,
    oid: ObjectId,
    position: DVec3,
    rotation: DQuat,
    alpha: f64,
) -> (DVec3, DQuat) {
    if alpha >= 0.999 || world.pose_at_frame(oid) {
        return (position, rotation);
    }
    let Some(&(p, q)) = prev.get(&oid) else { return (position, rotation) };
    // Snap across teleports (more than three metres in one fixed step).
    if p.distance_squared(position) > 9.0 {
        return (position, rotation);
    }
    let target = if q.dot(rotation) < 0.0 { -rotation } else { rotation };
    (p.lerp(position, alpha), q.slerp(target, alpha))
}

/// One drawn by a skin: an actor of the world, or a figure of the game's own.
struct Shown<'a> {
    id: &'a str,
    data: &'a std::sync::Arc<tp_scene::models::ModelData>,
    parts: &'a [ObjectId],
    cut: &'a [bool],
    actor: Option<&'a tp_world::model_actors::ModelActor>,
    own_cells: bool,
}

/// What the renderer was last given of a world.
pub struct WorldSync {
    pub(crate) appearance: crate::appearance::Appearance,
    /// Each object drawn: its name and the revision of its volume drawn.
    revisions: HashMap<ObjectId, (String, u64)>,
    /// Previous fixed-step poses of moving objects for sub-step render interpolation (`alpha`).
    prev_poses: HashMap<ObjectId, (DVec3, DQuat)>,
    /// The soft objects, drawn as their lattices carry them.
    softs: crate::soft::SoftDraws,
    /// The page's own drops (`renderer.ts:splash`): bodies falling into the water, the rain on the ground, the waterfalls, the jets.
    pub splashes: Splashes,
    /// The segments [`Self::water`] last gave the renderer (the world's, the drops), and the game's own for this image.
    particles: Vec<f32>,
    given: Vec<DustParticle>,
    /// Last uploaded `sea_map` revision (re-uploaded when coastal edits expand the sea mask).
    sea_revision: u64,
    /// The actors whose model has a skin, as the renderer was last told them: their parts and the revision of each, those cut from their parent.
    skins: HashMap<String, (Vec<(ObjectId, u64)>, Vec<bool>, std::sync::Weak<tp_scene::models::ModelData>)>,
    /// The game's own figures for the next image ([`Self::draw_skins`]).
    figures: Vec<crate::DisplaySkin>,
    /// Their cloth's objects, the renderer's alone (the world has none): the actor's, the part that carries it, its corner from that part's (m).
    cloths: HashMap<String, (String, ObjectId, DVec3)>,
    /// Per-actor `(last_feet, last_time_s, last_splash_s)` for wading, running, and splashdown ripples/drops.
    actor_water: HashMap<String, (DVec3, f64, f64)>,
}

impl WorldSync {
    /// A world just made from the scene the renderer just loaded: its water handed over whole, its objects as the scene drew them.
    pub fn new(ctx: &GpuContext, renderer: &mut VoxelRenderer, world: &mut VoxelWorld, camera: &Camera, aspect: f64) -> Self {
        let mut splashes = Splashes::new(world.palette.material_index("snow").unwrap_or(0));
        let mut actor_water = HashMap::new();
        let particles = sync_water(ctx, renderer, world, &mut splashes, &mut actor_water, camera, aspect, true, true);
        let revisions = world.objects.iter().map(|(id, o)| (id, (o.name.clone(), o.revision))).collect();
        let sea_revision = world.sea_map_revision();
        let mut me = Self { appearance: Default::default(), revisions, prev_poses: HashMap::new(), softs: Default::default(), splashes, particles, given: Vec::new(), sea_revision, skins: HashMap::new(), figures: Vec::new(), cloths: HashMap::new(), actor_water };
        me.sync_skins(world, renderer);
        me
    }

    /// Snapshot non-static object poses right before the final physics step of a frame so
    /// [`Self::objects_at`] can interpolate characters, held items, and vehicles smoothly at `alpha`.
    pub fn before_step(&mut self, world: &VoxelWorld) {
        self.prev_poses.clear();
        for (oid, obj) in &world.objects {
            if !matches!(obj.mode, tp_world::Mode::Static) {
                self.prev_poses.insert(oid, (obj.position, obj.rotation));
            }
        }
    }

    /// Moved, edited, made or taken away objects at their exact current step pose (`alpha = 1.0`).
    pub fn objects(&mut self, world: &mut VoxelWorld, renderer: &mut VoxelRenderer) {
        self.objects_at(world, renderer, 1.0);
    }

    /// Moved, edited, made or taken away objects interpolated at `alpha` (`0..=1`) between the
    /// previous fixed step and the current step: their trees, their lights, the regional objects'
    /// edited bricks.
    pub fn objects_at(&mut self, world: &mut VoxelWorld, renderer: &mut VoxelRenderer, alpha: f64) {
        let alpha = alpha.clamp(0.0, 1.0);

        // 1. Remove deleted objects from renderer.
        let stale: Vec<(ObjectId, String)> =
            self.revisions.iter().filter(|(oid, _)| !world.objects.contains_key(**oid)).map(|(&oid, (name, _))| (oid, name.clone())).collect();
        for (oid, name) in stale {
            renderer.remove_object(&name);
            self.revisions.remove(&oid);
            self.prev_poses.remove(&oid);
        }
        self.softs.retain(|oid| world.objects.contains_key(oid));

        let interp = |oid, p, q| display_pose(world, &self.prev_poses, oid, p, q, alpha);

        // 2. Sync poses and dirty/new volumes (not an intact scattered object: the terrain's render tree stamps it).
        for (oid, obj) in &world.objects {
            if let Some(s) = obj.scatter {
                if s.intact(obj) {
                    continue;
                }
                // (from its first change on drawn as an object, out of the terrain's tree: `VoxelRenderer::draw_scattered`)
                let ((p, q), d) = (s.stamped_at, obj.volume.dims);
                let o = tp_render::Stamped {
                    id: obj.name.clone(),
                    rule: s.rule,
                    seed: s.seed,
                    column: s.column,
                    position: p.to_array(),
                    rotation: [q.x, q.y, q.z, q.w],
                    dims: [d.x, d.y, d.z],
                };
                let changed = self.appearance.changed(oid) || self.revisions.get(&oid).is_none_or(|(_, rev)| *rev != obj.revision);
                let moving = !matches!(obj.mode, tp_world::Mode::Static);
                let (ip, iq) = if moving { interp(oid, obj.position, obj.rotation) } else { (obj.position, obj.rotation) };
                renderer.draw_scattered(&o, self.appearance.volume(oid, &obj.volume), ip.to_array(), [iq.x, iq.y, iq.z, iq.w], changed, moving);
                self.revisions.insert(oid, (obj.name.clone(), obj.revision));
                continue;
            }
            let moving = !matches!(obj.mode, tp_world::Mode::Static);
            let (ip, iq) = if moving { interp(oid, obj.position, obj.rotation) } else { (obj.position, obj.rotation) };
            let pos = ip.to_array();
            let rot = [iq.x, iq.y, iq.z, iq.w];
            let needs_upload = self.appearance.changed(oid) || self.revisions.get(&oid).is_none_or(|(_, rev)| *rev != obj.revision);
            // (a regional object: its tree sampled from its document, fed its edited bricks below, never the world's volume; one made
            // at run time, a player's construction, given its tree first)
            if let Some(part) = obj.regional.as_deref() {
                if !self.revisions.contains_key(&oid) && !renderer.is_regional_object(&obj.name) {
                    let d = obj.volume.dims;
                    renderer.add_regional_object(obj.name.clone(), part.regional.generator.clone(), [d.x, d.y, d.z], pos, rot);
                }
                self.revisions.insert(oid, (obj.name.clone(), obj.revision));
                continue;
            }
            // (soft matter: deformed as its lattice is, on a thread)
            if obj.soft.is_some() {
                let known = self.revisions.insert(oid, (obj.name.clone(), obj.revision)).is_some();
                self.softs.sync(oid, obj, ip, iq, known, renderer);
                continue;
            }
            if needs_upload {
                // (by the bricks that changed when it is drawn already: grains laid on a bush rebuilt it whole at every step)
                renderer.sync_object_volume(&obj.name, self.appearance.volume(oid, &obj.volume), pos, rot);
                self.revisions.insert(oid, (obj.name.clone(), obj.revision));
            } else if moving {
                renderer.sync_object_pose(&obj.name, pos, rot);
            }
        }

        // 3. The lights the objects carry (a torch's), interpolated along with moving carriers.
        let lights = world.objects.iter().flat_map(|(oid, o)| {
            let moving = !matches!(o.mode, tp_world::Mode::Static);
            let (ip, iq) = if moving { interp(oid, o.position, o.rotation) } else { (o.position, o.rotation) };
            o.lights.iter().map(move |l| {
                let p = ip + iq * l.local_pos.as_dvec3();
                (o.name.clone(), tp_render::ScenePointLight { position: p.to_array(), color: (l.color * l.intensity).to_array(), radius: l.radius })
            })
        });
        renderer.set_object_lights(lights);

        // (and their cloth's objects, each where the part that carries it is)
        for (name, (_, pin, corner)) in &self.cloths {
            if let Some(o) = world.objects.get(*pin) {
                let (p, q) = interp(*pin, o.position, o.rotation);
                renderer.sync_object_pose(name, (p + q * *corner).to_array(), q.to_array());
            }
        }

        // 4. The regional objects' edited bricks drawn as they are (`take_regional_edits`).
        for (oid, keys) in world.take_regional_edits() {
            let bricks = world.brick_contents(oid, &keys);
            let (name, d) = (world.objects[oid].name.clone(), world.objects[oid].volume.dims);
            renderer.edit_regional_object(&name, bricks, d.to_array());
        }

        // 5. The actors drawn by a skin, their cloth stepped by the time of these poses (a step's, or between two).
        self.sync_skins(world, renderer);
        renderer.skins.time = Some(world.time_s + (alpha - 1.0) * tp_world::FIXED_DT);
    }

    /// The figures of the game's own drawn by their skins with the world's actors from the next image on ([`Self::objects_at`] after it): `give` puts them all in an empty list, at
    /// each image. The world has none of them.
    pub fn draw_skins(&mut self, give: impl FnOnce(&mut Vec<crate::DisplaySkin>)) {
        self.figures.clear();
        give(&mut self.figures);
    }

    /// The actors and the game's figures drawn by a skin: told once, again when a part of theirs is hurt or cut off (their poses are their parts', above).
    fn sync_skins(&mut self, world: &VoxelWorld, renderer: &mut VoxelRenderer) {
        let actors = &world.model_actors;
        let has = |data: &tp_scene::models::ModelData| data.skin.is_some() || !data.garments.is_empty();
        let drawn = |a: &tp_world::model_actors::ModelActor| has(&a.data);
        if self.skins.is_empty() && !actors.list.iter().any(drawn) && self.figures.is_empty() {
            return;
        }
        // (one whose id is an actor's is not drawn beside it, nor one that lacks an object: given back to its parts)
        let mut figures = std::mem::take(&mut self.figures);
        figures.retain(|f| has(&f.data) && f.parts.len() == f.data.parts.len() && actors.index_of(&f.id).is_none() && f.parts.iter().all(|&o| world.objects.contains_key(o)));
        let before = self.skins.len();
        let visible = |id: &str| actors.index_of(id).is_some_and(|k| drawn(&actors.list[k])) || figures.iter().any(|f| f.id == id);
        self.skins.retain(|id, _| visible(id));
        if self.skins.len() != before {
            renderer.skins.retain(visible);
            self.cloths.retain(|name, (id, ..)| {
                let there = visible(id);
                if !there {
                    renderer.remove_object(name);
                }
                there
            });
        }
        let shown = actors.list.iter().filter(|a| drawn(a)).map(|a| Shown { id: &a.id, data: &a.data, parts: &a.parts, cut: &a.cut, actor: Some(a), own_cells: false });
        let given = figures.iter().map(|f| Shown { id: &f.id, data: &f.data, parts: &f.parts, cut: &[], actor: None, own_cells: f.own_cells });
        for a in shown.chain(given) {
            let objects: Option<Vec<_>> = a.parts.iter().map(|&o| world.objects.get(o)).collect();
            let Some(objects) = objects else { continue };
            let now: Vec<(ObjectId, u64)> = a.parts.iter().zip(&objects).map(|(id, o)| (*id, o.revision)).collect();
            // Replacing a model can keep every bone, object and revision, yet change a visual layer.
            let previous = self.skins.get(a.id);
            let replaced = previous.is_none_or(|(_, _, data)| data.as_ptr() != std::sync::Arc::as_ptr(a.data));
            if !replaced && previous.is_some_and(|(r, cut, _)| *r == now && cut == a.cut)
                && !a.parts.iter().any(|&id| self.appearance.changed(id))
            {
                continue;
            }
            // (each cloth an object of the renderer's, rigid, what is drawn of it where the cloth is not)
            let mut garments = Vec::new();
            for (k, g) in a.data.garments.iter().enumerate() {
                let name = format!("{}/{}", a.id, g.cells.name);
                let Some(pin) = objects.get(g.pin) else { continue };
                // (made anew for an actor made again under its name)
                if replaced || self.cloths.get(&name).is_none_or(|c| c.1 != a.parts[g.pin]) {
                    let d = g.cells.dims;
                    let mut v = tp_voxel::SparseVolume::new(glam::IVec3::from_array(d));
                    let cells = a.data.world_cells(&world.palette);
                    g.each(|c, colour| {
                        v.set(c[0] - g.cells.lo[0], c[1] - g.cells.lo[1], c[2] - g.cells.lo[2], cells[colour as usize]);
                    });
                    v.paint = a.data.garment_paint(k, &world.palette);
                    let lo = a.data.parts[g.pin].lo;
                    let corner = DVec3::new((g.cells.lo[0] - lo[0]) as f64, (g.cells.lo[1] - lo[1]) as f64, (g.cells.lo[2] - lo[2]) as f64) * 0.01;
                    renderer.upsert_object_volume(name.clone(), v, (pin.position + pin.rotation * corner).to_array(), pin.rotation.to_array(), None);
                    self.cloths.insert(name.clone(), (a.id.to_string(), a.parts[g.pin], corner));
                }
                garments.push(name);
            }
            self.cloths.retain(|name, (id, ..)| {
                let its = *id != a.id || garments.contains(name);
                if !its {
                    renderer.remove_object(name);
                }
                its
            });
            let volumes = a.parts.iter().zip(&objects).map(|(&id, o)| self.appearance.volume(id, &o.volume));
            let hurt = a.actor.map_or(a.own_cells, |x| volumes.clone().enumerate().any(|(k, v)| x.part_changed(k, v)));
            renderer.set_skin(tp_render::SkinActor {
                id: a.id.to_string(),
                data: std::sync::Arc::clone(a.data),
                parts: objects.iter().map(|o| o.name.clone()).collect(),
                garments,
                hurt: hurt.then(|| volumes.cloned().collect()),
                cut: a.cut.to_vec(),
                whole_only: a.actor.is_none(),
            });
            self.skins.insert(a.id.to_string(), (now, a.cut.to_vec(), std::sync::Arc::downgrade(a.data)));
        }
        self.figures = figures;
    }

    /// The water's and lava's changed tiles (a bounded number a frame: a river changes hundreds at every step), the weather, the effects,
    /// the particles and the drops; `aspect`: the image's width over its height.
    pub fn water(&mut self, ctx: &GpuContext, renderer: &mut VoxelRenderer, world: &mut VoxelWorld, camera: &Camera, aspect: f64) {
        let sea_dirty = world.sea_map_revision() != self.sea_revision;
        if sea_dirty {
            self.sea_revision = world.sea_map_revision();
        }
        self.particles = sync_water(ctx, renderer, world, &mut self.splashes, &mut self.actor_water, camera, aspect, false, sea_dirty);
    }

    /// Particles of the game's own drawn with the world's and the drops in this image ([`Self::water`] before it): `give` puts them in an
    /// empty list. The world has none of them.
    pub fn draw_particles(&mut self, ctx: &GpuContext, renderer: &mut VoxelRenderer, give: impl FnOnce(&mut Vec<DustParticle>)) {
        self.given.clear();
        give(&mut self.given);
        if self.given.is_empty() {
            return;
        }
        self.given.iter().for_each(|p| p.pack(&mut self.particles));
        renderer.set_particles(ctx, &self.particles);
    }

    /// The terrain's bricks dug, built, blasted or pressed (its render tree draws them, the columns are never drawn), the grass over
    /// them; the scattered objects taken out of the terrain's tree, their bricks made again without them (a few ms a frame).
    pub fn terrain(&mut self, world: &mut VoxelWorld, renderer: &mut VoxelRenderer) {
        // (the scattered objects that were no more when this world was joined or loaded: out of the terrain's tree)
        for (id, m, dims) in world.take_gone_scatter() {
            let (p, q) = m.stamped_at;
            let o = tp_render::Stamped {
                id,
                rule: m.rule,
                seed: m.seed,
                column: m.column,
                position: p.to_array(),
                rotation: [q.x, q.y, q.z, q.w],
                dims,
            };
            renderer.tree_lod.unstamp(&o);
        }
        let edits = world.take_terrain_edits();
        if !edits.is_empty() {
            // (the grass blades over what was dug or blasted: the loaded columns' tops, as the oracle's page reads its own)
            for (k, g) in world.ground_over(&edits, tp_render::blades::GRASS_CELL) {
                renderer.blades.set_ground(k.0, k.1, g);
            }
            renderer.tree_lod.queue_terrain_edits(edits);
        }
        if renderer.tree_lod.unstamps_waiting() > 0 {
            let terrain = &world.terrain;
            renderer.tree_lod.pump_unstamps(3.0, &|x, y, z| terrain.terrain_cell(x, y, z));
        }
    }
}

/// `app.ts:shakeOffset`: each shake a few tenths of a second (450 ms), fading as the square of its age, the eye moved along three
/// sines and turned (`SHAKE_TURN` 0.35 rad a metre: a translation alone barely shows at 10 m).
pub fn shake_camera(camera: &Camera, shakes: &mut Vec<(Instant, f64)>) -> Camera {
    let mut c = *camera;
    if shakes.is_empty() {
        return c;
    }
    let now = Instant::now();
    shakes.retain(|(t, _)| now.duration_since(*t).as_secs_f64() < 0.45);
    let mut out = [0.0f64; 5];
    for (k, &(t, amp)) in shakes.iter().enumerate() {
        let s = now.duration_since(t).as_secs_f64();
        let a = amp * (1.0 - s / 0.45).powi(2);
        // (the oracle's phases from its start in ms: here from its rank)
        let t0 = k as f64 * 997.0;
        out[0] += a * (s * 61.0 + t0).sin();
        out[1] += a * (s * 47.0 + t0 * 1.3).sin();
        out[2] += a * (s * 53.0 + t0 * 0.7).sin();
        out[3] += a * 0.35 * (s * 43.0 + t0 * 0.4).sin();
        out[4] += a * 0.35 * (s * 57.0 + t0 * 0.9).sin();
    }
    c.eye = [c.eye[0] + out[0], c.eye[1] + out[1], c.eye[2] + out[2]];
    c.yaw += out[3];
    c.pitch += out[4];
    c
}

/// Hand the world's water to the renderer: the sea's map (`first`, a scene loaded), then the water and lava tiles
/// changed since the last call (`first`: all of them; else at most 384 a layer, the rest at the next frame). The particles' segments, as given
/// to it too.
#[allow(clippy::too_many_arguments)]
fn sync_water(
    ctx: &GpuContext,
    renderer: &mut VoxelRenderer,
    world: &mut VoxelWorld,
    splashes: &mut Splashes,
    actor_water: &mut HashMap<String, (DVec3, f64, f64)>,
    camera: &Camera,
    aspect: f64,
    first: bool,
    sea_dirty: bool,
) -> Vec<f32> {
    // (the authority's weather events, when they changed: the same sky, rain and bolts as the world's)
    renderer.sync_weather(&world.scene_weather);
    let mut falls = Vec::new();
    // (the burning bricks, state; the dust and steam raised since the last frame, events aged from their step)
    let (dust, steam) = world.take_effects();
    let now = world.time_s;
    let fx = &mut renderer.effects.state;
    for (e, t) in dust {
        fx.dust([e.position.x, e.position.y, e.position.z], e.radius, e.opacity, e.color, t, now);
    }
    for (p, t) in steam {
        fx.steam([p.x, p.y, p.z], t);
    }
    fx.fires = world.fire_records();
    if first || sea_dirty {
        let map = world.water.sea_map.as_ref().map(|m| SeaMapData {
            level: m.level,
            x0: m.x0,
            z0: m.z0,
            cell: m.cell,
            nx: m.nx as u32,
            nz: m.nz as u32,
            mask: &m.mask,
            shore: &m.shore,
        });
        renderer.water.set_sea(&ctx.device, &ctx.queue, map);
    }
    if first {
        let far = world.water.sea_far.as_ref().map(|m| ([m.x0, m.z0, m.cell], m.nx as u32, &m.mask[..]));
        renderer.water.set_far_sea(&ctx.device, &ctx.queue, far);
        renderer.water.varied_swell = world.water.varied_swell;
        renderer.water.manning = world.water.config.manning as f32;
        renderer.water.flow = world.water.draw_flow;
        let rivers = world.standing_rivers().map_or_else(Vec::new, |r| r.segments());
        renderer.water.set_rivers(&ctx.device, &ctx.queue, &rivers);
    }
    // (the lakes as basins and the caves' water: before the tiles, whose corners read their levels)
    let basins = world.take_basin_draws(first);
    if !basins.is_empty() {
        let draws: Vec<tp_render::basins::BasinDraw> = basins
            .into_iter()
            .map(|b| tp_render::basins::BasinDraw {
                id: b.id,
                level: b.level,
                hollow: b.hollow,
                tiles: b.tiles.into_iter().map(|t| tp_render::basins::BasinDrawTile { key: t.key, mask: t.mask, ground: t.ground, roof: t.roof }).collect(),
            })
            .collect();
        let o = world.water.origin;
        renderer.water.basins.apply(&draws, world.water.config.cell, [o.x, o.y, o.z]);
    }
    for lava in [false, true] {
        loop {
            let tiles = world.take_water_draws(lava, if first { 4096 } else { 384 });
            if tiles.is_empty() {
                break;
            }
            if !lava {
                let o = world.water.origin;
                let surfaces: Vec<tp_render::basins::WaterTileSurface> = tiles
                    .iter()
                    .filter_map(|(k, _)| {
                        let t = world.water.tiles.get(k)?;
                        let mut g = Box::new([0.0f32; 256]);
                        let mut d = Box::new([0.0f32; 256]);
                        for i in 0..256 {
                            g[i] = t.ground[i] as f32;
                            d[i] = t.depth[i] as f32;
                        }
                        Some(tp_render::basins::WaterTileSurface { key: *k, ground: g, depth: d, basin: Box::new(t.basin) })
                    })
                    .collect();
                renderer.water.basins.apply_tiles(&surfaces, world.water.config.cell, [o.x, o.y, o.z], world.water.sea_level_cells);
            }
            renderer.water.upload_tiles(&ctx.device, &ctx.queue, lava, &tiles);
            if !first {
                break;
            }
        }
    }
    let eye = camera.eye;
    renderer.water.set_eye_fresh(world.standing_level(eye[0], eye[2]));
    renderer.water.set_eye_surface(
        tp_world::water_world::surface_at(&world.terrain, eye[0], eye[2]),
        world.sea_wave_at(eye[0], eye[2], world.time_s),
    );
    let ticks = world.time_s * 60.0;
    // (explosions in/near water + characters wading, running, or jumping into water:
    //  emit wake rings BEFORE `set_wakes` so they upload to GPU on this frame, plus spray droplets)
    let water_blasts = world.take_water_blasts();
    if renderer.water.active() {
        let surface_here = |w: &VoxelWorld, basins: &tp_render::basins::BasinPage, x: f64, y: f64, z: f64| -> Option<f64> {
            let mut best: Option<f64> = None;
            if let Some(m) = &w.water.sea_map {
                if w.water.sea_near(x, z) {
                    best = Some(m.level + w.sea_wave_at(x, z, w.time_s));
                }
            }
            if let Some(s) = w.water.surface_m_at(x, z) {
                best = Some(best.map_or(s, |b| b.max(s)));
            }
            if let Some(s) = basins.level_over_world(x, y, z) {
                best = Some(best.map_or(s, |b| b.max(s)));
            }
            best
        };
        for [cx, cy, cz, radius] in water_blasts {
            if let Some(lvl) = surface_here(world, &renderer.water.basins, cx, cy - radius, cz) {
                if cy <= lvl + radius + 1.5 && cy >= lvl - radius - 3.5 {
                    let drops = (95.0 * radius).clamp(60.0, 260.0) as usize;
                    let up = (4.2 + 2.4 * radius).min(11.0);
                    let out = (2.0 + 1.2 * radius).min(5.5);
                    splashes.splash([cx, lvl + 0.04, cz], lvl, drops, up, out, ticks, 2.5);
                    let strength = (0.14 + 0.06 * radius).min(0.30);
                    renderer.water.add_wake(cx, cz, now, strength);
                }
            }
        }
        let mut live_actors: Vec<(String, DVec3)> = world
            .model_actors
            .list
            .iter()
            .filter(|a| !a.ragdoll && a.riding.is_none())
            .map(|a| (a.id.clone(), DVec3::from_array(a.p)))
            .collect();
        actor_water.retain(|id, _| live_actors.iter().any(|(k, _)| k == id));
        let mut actor_waves: Vec<[f64; 4]> = Vec::new();
        for (id, feet) in live_actors.drain(..) {
            let prev = actor_water.get(&id).copied();
            let mut last_splash = prev.map_or(f64::NEG_INFINITY, |p| p.2);
            if let Some((prev_feet, prev_t, _)) = prev {
                if now > prev_t {
                    let dt = (now - prev_t).max(1e-4);
                    if let Some(lvl) = surface_here(world, &renderer.water.basins, feet.x, feet.y, feet.z) {
                        if lvl > feet.y + 0.03 && feet.y > lvl - 1.85 {
                            let hspeed = ((feet.x - prev_feet.x).hypot(feet.z - prev_feet.z)) / dt;
                            let vy = (feet.y - prev_feet.y) / dt;
                            let plunge = (prev_feet.y >= lvl - 0.06 && vy < -0.8) || (vy < -2.0 && now - last_splash >= 0.25);
                            if plunge {
                                let mag = (-vy).clamp(1.0, 8.0);
                                let drops = (24.0 + 16.0 * mag).min(80.0) as usize;
                                splashes.splash([feet.x, lvl + 0.03, feet.z], lvl, drops, (1.4 + 0.55 * mag).min(4.8), (0.9 + 0.35 * mag).min(3.0), ticks, 2.1);
                                renderer.water.add_wake(feet.x, feet.z, now, (0.045 * mag).clamp(0.05, 0.16));
                                if world.water_disturb_on() {
                                    actor_waves.push([feet.x, feet.z, 0.75, (0.35 * mag).clamp(0.35, 1.4)]);
                                }
                                last_splash = now;
                            } else if hspeed > 0.35 && now - last_splash >= 0.14 {
                                let drops = (6.0 + 3.5 * hspeed).min(24.0) as usize;
                                splashes.splash([feet.x, lvl + 0.02, feet.z], lvl, drops, (0.75 + 0.32 * hspeed).min(2.6), (0.5 + 0.26 * hspeed).min(1.8), ticks, 1.8);
                                renderer.water.add_wake(feet.x, feet.z, now, (0.015 * hspeed).clamp(0.018, 0.065));
                                if world.water_disturb_on() {
                                    actor_waves.push([feet.x, feet.z, 0.5, (0.12 * hspeed).clamp(0.12, 0.55)]);
                                }
                                last_splash = now;
                            }
                        }
                    }
                }
            }
            if prev.is_none_or(|p| now != p.1) {
                actor_water.insert(id, (feet, now, last_splash));
            }
        }
        for [wx, wz, r, s] in actor_waves {
            world.disturb_water(wx, wz, r, s);
        }

        let bodies: Vec<tp_render::water::WakeBody<'_>> = world
            .objects
            .iter()
            .filter(|(_, o)| o.mode == tp_world::Mode::Rigid && (o.body.is_some() || world.is_mirror()) && o.volume.solid_count > 0)
            .map(|(_, o)| {
                let (lo, hi) = o.world_aabb();
                tp_render::water::WakeBody {
                    key: o.key(),
                    lo: lo.to_array(),
                    hi: hi.to_array(),
                    position: o.position.to_array(),
                    rotation: o.rotation.to_array(),
                    volume: &o.volume,
                    revision: o.revision,
                }
            })
            .collect();
        let water = &world.water;
        let level_at = |x: f64, z: f64| match &water.sea_map {
            Some(m) if water.sea_near(x, z) => Some(m.level),
            _ => water.surface_m_at(x, z),
        };
        falls = renderer.water.set_wakes(&ctx.queue, &bodies, &level_at, now);
    }
    // (the page's drops, `renderer.ts:flushParticles`: falling in, the rain landing, the waterfalls' feet, the jets; in the shown
    // time's ticks, as the particles)
    for f in falls {
        splashes.splash([f[0], f[1], f[2]], f[1], f[3] as usize, f[4], f[5], ticks, 2.0);
    }
    {
        let terrain = &world.terrain;
        let water = &world.water;
        let basins_ref = &renderer.water.basins;
        let ground = |x: f64, z: f64| tp_world::water_world::surface_at(terrain, x, z);
        let level = |x: f64, z: f64, y: f64| {
            let mut l: Option<f64> = None;
            if let Some(m) = &water.sea_map {
                if water.sea_near(x, z) {
                    let s = m.level + world.sea_wave_at(x, z, world.time_s);
                    if s > y {
                        l = Some(s);
                    }
                }
            }
            if let Some(s) = basins_ref.level_over_world(x, y, z) {
                if s > l.unwrap_or(y) {
                    l = Some(s);
                }
            }
            l
        };
        let rain = world.scene_weather.state_at(eye[0], eye[2], world.time_s).rain;
        let sky = SplashWorld { ground: &ground, water: &level, rain };
        let (sy, cy) = camera.yaw.sin_cos();
        let cp = camera.pitch.cos();
        let forward = [sy * cp, camera.pitch.sin(), -cy * cp];
        let fov = (camera.fov_deg as f64 * std::f64::consts::PI / 360.0).tan();
        let feet: Vec<f32> = world.water_feet.values().flatten().copied().collect();
        let jets: Vec<Jet> = world
            .jets()
            .into_iter()
            .map(|j| Jet { point: [j.point[0], j.point[1], j.point[2]], rate: j.rate, direction: j.direction, speed: j.speed, spread: j.spread })
            .collect();
        splashes.flush(&sky, eye, forward, fov, aspect, &feet, water.config.cell, &jets, ticks);
    }
    // (the debris and grains in flight, state: the renderer draws them at the shown time until the next upload; the drops after them)
    let mut particles = world.particle_segments();
    particles.extend_from_slice(&splashes.list);
    renderer.set_particles(ctx, &particles);
    let rev = world.particle_water.revision;
    if !world.particle_water.particles.is_empty() || rev != 0 || first {
        let clusters = world.particle_water_volumes();
        renderer.sync_fluid_clusters(rev, clusters);
    }
    particles
}

#[cfg(test)]
mod tests {
    use super::*;
    use tp_voxel::{Palette, SparseVolume};
    use tp_world::Mode;

    #[test]
    fn frame_pose_survives_alpha_wrap_and_expires_with_the_object() {
        let mut world = VoxelWorld::new_empty(Palette::new());
        let make = |world: &mut VoxelWorld, mode| world.add_mirror_object(
            "part", mode, SparseVolume::new(glam::IVec3::ONE), DVec3::ZERO, DQuat::IDENTITY,
        );
        let oid = make(&mut world, Mode::Kinematic);
        let last = HashMap::from([(oid, (DVec3::ZERO, DQuat::IDENTITY))]);
        let at = |world: &VoxelWorld, alpha| display_pose(
            world, &last, oid, DVec3::X * 0.8, DQuat::from_rotation_y(0.42), alpha,
        );
        let rewind = at(&world, 0.95).0.x - at(&world, 0.05).0.x;
        assert!((rewind - 0.72).abs() < 1e-10);
        assert!(world.mark_at_frame(oid));
        let current = at(&world, 1.0);
        for alpha in [0.95, 0.05, 0.5, 0.0] {
            assert_eq!(at(&world, alpha), current);
        }
        eprintln!("alpha wrap: unmarked {rewind:.3} m, frame pose {:.3} m", at(&world, 0.95).0.x - at(&world, 0.05).0.x);
        world.make_mirror();
        assert_eq!(at(&world, 0.05), current);
        world.remove_object(oid);
        assert!(!world.mark_at_frame(oid));
        assert!(!world.pose_at_frame(oid));
        let next = make(&mut world, Mode::Kinematic);
        assert!(!world.pose_at_frame(next));
        world.mirror.as_mut().unwrap().at_frame.insert(next);
        assert!(world.pose_at_frame(next));
        assert!(world.mark_at_frame(next));
        world.mirror.as_mut().unwrap().at_frame.clear();
        assert!(world.pose_at_frame(next));
        world.remove_object(next);
        let fixed = make(&mut world, Mode::Static);
        assert!(!world.mark_at_frame(fixed));
    }
}
