//! The characters' skins (`docs/architecture/characters.md`): an actor whose model has one is drawn, near the eye, as one surface bent by its
//! parts (`tp_scene::models::skin`) in place of those parts. The surface, one mesh a model, is made once; at each image a compute pass carries its
//! corners by the parts' poses, then it is drawn into the view's own images (`view_a`, `view_b`, the depth) after the rays wrote them: the
//! lighting, the styles and the anti-aliasing read it as any object's cells.
//!
//! Its rigid parts stay among the objects, for every ray but the view's ([`SkinsGpu::unseen`], `SceneObjectsGpu::unseen`): their shadows, the sky they
//! hide, what a mirror or a pane shows. Farther than a cell's size in pixels ([`SkinOptions::least_px`]), they are drawn again and no skin is.
//!
//! A part hurt or cut off makes the actor a surface of its own, from its parts' cells as they are now, on a thread; parts cut from each other
//! share no corner.

use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use glam::{DQuat, DVec3};
use rustc_hash::{FxHashMap, FxHashSet};
use tp_scene::models::ModelData;
use tp_scene::models::skin::{SkinCells, SkinFace, SkinMesh, Surface};
use tp_voxel::{Palette, SparseVolume};
use wgpu::util::DeviceExt;

use crate::programs::Programs;
use crate::cloth::{ClothFrame, ClothModel, ClothPipes, ClothWorn, wind_at};
use crate::error::RenderError;
use crate::objects::ObjectTreeEntry;
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;

/// The tiles of the skins' shadows: one for each body of the sun's list (`shadow_boxes.rs`), their side (texels, `SKIN_TILE` of the rays' shaders).
const TILES: u32 = 8;
const TILE: u32 = 320;
/// What is added to a cloth's slot (`skin_draw.wgsl`).
const CLOTH_MARK: i32 = 65_536;
/// How the rays' table marks an object whose skin or cloth casts its shadow from the sun, and a sheet (a cape), which swings too far from where its
/// object stands for this one to hide the sky or a lamp either.
const SHADED: f32 = 0.05;
const SHEET: f32 = 0.03;
/// How much nearer the eye than it is a cloth is held to be before what it covers (1/10 mm), once a garment: limbs bulge where they bend, its nodes are
/// some centimetres apart, and what comes past it by less than this would show through it.
const CLOTH_OVER: i32 = 150;
/// How far a cloth may swing past its wearer's parts (m): counted in what is in the image and in its shadow's tile.
pub const CLOTH_REACH: f64 = 0.35;

/// How the skins are drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkinOptions {
    /// Off: every character in its rigid parts.
    pub on: bool,
    /// Off: its cloth rigid, carried by its part.
    pub cloth: bool,
    /// The size of a cell in the image from which an actor is drawn by its skin (pixels); smaller, farther, by its parts.
    pub least_px: f32,
}

impl Default for SkinOptions {
    fn default() -> Self {
        Self { on: true, cloth: true, least_px: 0.6 }
    }
}

/// An actor as the world has it.
pub struct SkinActor {
    pub id: String,
    pub data: Arc<ModelData>,
    /// Its parts' objects, in its model's order.
    pub parts: Vec<String>,
    /// Its cloth's objects, in its model's order: what is drawn of it in the cloth's place, rigid, when the cloth is not.
    pub garments: Vec<String>,
    /// Its parts' cells, once one of them is no longer as it was made.
    pub hurt: Option<Vec<Arc<SparseVolume>>>,
    /// The parts cut from their parent.
    pub cut: Vec<bool>,
    /// Drawn by the surface it had until the one of its cells is there, never by its model's meanwhile: a figure whose shape and colours change as one looks at it.
    pub whole_only: bool,
}

impl SkinActor {
    /// Whose surface it is drawn by: its model's, or one of these very cells.
    fn made_of(&self) -> MadeOf {
        MadeOf { data: Arc::clone(&self.data), cells: self.hurt.clone().filter(|_| self.whole_only) }
    }
}

/// What a surface was made of, held for as long as it is known by it (another one made at the same address would have its surface).
#[derive(Clone)]
struct MadeOf {
    data: Arc<ModelData>,
    cells: Option<Vec<Arc<SparseVolume>>>,
}

impl PartialEq for MadeOf {
    fn eq(&self, o: &Self) -> bool {
        let same = |a: &[Arc<SparseVolume>], b: &[Arc<SparseVolume>]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| Arc::ptr_eq(a, b));
        Arc::ptr_eq(&self.data, &o.data) && match (&self.cells, &o.cells) {
            (None, None) => true,
            (Some(a), Some(b)) => same(a, b),
            _ => false,
        }
    }
}

impl Eq for MadeOf {}

impl std::hash::Hash for MadeOf {
    fn hash<H: std::hash::Hasher>(&self, to: &mut H) {
        (Arc::as_ptr(&self.data) as usize).hash(to);
        self.cells.iter().flatten().for_each(|v| (Arc::as_ptr(v) as usize).hash(to));
    }
}

/// A surface on the GPU.
struct Mesh {
    corners: wgpu::Buffer,
    faces: wgpu::Buffer,
    corner_count: u32,
    face_count: u32,
}

/// An actor drawn.
struct Actor {
    id: String,
    data: Arc<ModelData>,
    of: MadeOf,
    parts: Vec<String>,
    /// Where each part was found among the drawn objects at the last image.
    at: Vec<usize>,
    /// Its parts still of one piece have the same number.
    group: Vec<u8>,
    /// None: a model without a skin, drawn by its parts (its cloth alone here).
    mesh: Option<Arc<Mesh>>,
    /// Its cloth: the object each stands for, and its own buffers once drawn.
    garments: Vec<Worn>,
    /// Its own surface on its way (a part hurt).
    coming: Option<Arc<Mutex<Option<SkinMesh>>>>,
    drawn: bool,
    /// Its cloth drawn as cloth.
    clothed: bool,
    gpu: Option<ActorGpu>,
}

/// A cloth of an actor.
struct Worn {
    name: String,
    /// Where its object was found among the drawn ones at the last image.
    at: usize,
    worn: ClothWorn,
    slots: wgpu::Buffer,
    draw: wgpu::BindGroup,
    shadow: wgpu::BindGroup,
}

struct ActorGpu {
    poses: wgpu::Buffer,
    slots: wgpu::Buffer,
    bend: wgpu::BindGroup,
    draw: wgpu::BindGroup,
    shadow: wgpu::BindGroup,
}

/// A part's motion from its model's rest to now (`skin_pose.wgsl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PartPose {
    real: [f32; 4],
    dual: [f32; 4],
}

/// The view's camera, as the passes after the rays have it.
#[derive(Debug, Clone, Copy)]
pub struct SkinCamera {
    pub eye: [f64; 3],
    pub forward: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub tan_half_fov: f32,
    pub width: u32,
    pub height: u32,
    /// Of a pixel (`GpuParams::jitter`).
    pub jitter: [f32; 2],
    pub near: f32,
    pub far: f32,
}

impl SkinCamera {
    /// Whether a ball of `r` m at `c` (from the eye) can be in the image.
    fn sees(&self, c: DVec3, r: f64) -> bool {
        let (f, s, u) = (DVec3::from_array(self.forward), DVec3::from_array(self.right), DVec3::from_array(self.up));
        let z = c.dot(f);
        let (ty, tx) = (self.tan_half_fov as f64, self.tan_half_fov as f64 * self.width as f64 / self.height.max(1) as f64);
        let inside = |v: f64, t: f64| v.abs() - z * t <= r * (1.0 + t * t).sqrt();
        z > -r && inside(c.dot(s), tx) && inside(c.dot(u), ty)
    }
}

pub struct SkinsGpu {
    bend_pipe: wgpu::ComputePipeline,
    draw_pipe: wgpu::RenderPipeline,
    shadow_pipe: wgpu::RenderPipeline,
    /// The shadows' tiles, 4 across, made with the first skin drawn; each one's camera, 256 bytes apart.
    shadows: Option<wgpu::Texture>,
    tiles_buf: wgpu::Buffer,
    tiles_group: wgpu::BindGroup,
    /// This image's: the actor each tile is for.
    tiles: Vec<(u32, usize)>,
    view_buf: wgpu::Buffer,
    view_group: wgpu::BindGroup,
    /// Two triangles a face, as many as the largest surface has.
    quads: wgpu::Buffer,
    quads_for: u32,
    models: FxHashMap<MadeOf, (Option<Arc<Mesh>>, Vec<Arc<ClothModel>>)>,
    /// Those whose surfaces are being made on a thread.
    making: FxHashMap<MadeOf, Arc<Mutex<Option<Made>>>>,
    cloth_pipes: ClothPipes,
    actors: Vec<Actor>,
    /// Those told since the last image.
    told: Vec<SkinActor>,
    /// Objects the view's rays do not meet, though all others do: the parts drawn by a skin this image, and those a game keeps from its own eye.
    pub unseen: FxHashSet<String>,
    /// The parts a game keeps from its own eye (`VoxelRenderer::hide_from_view`).
    pub kept_out: FxHashSet<String>,
    /// The time of the poses given (s), told with them: more than a step's, where they are drawn between two. None: the image's.
    pub time: Option<f64>,
}

impl SkinsGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        let (bend_pipe, draw_pipe, shadow_pipe) = pipes(device, shaders)?;
        let tiles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-skin-tiles"),
            size: TILES as u64 * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tiles_group = tiles_group(device, &shadow_pipe, &tiles_buf);
        let view_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-skin-view"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view_group = view_group(device, &draw_pipe, &view_buf);
        Ok(Self {
            bend_pipe,
            draw_pipe,
            shadow_pipe,
            shadows: None,
            tiles_buf,
            tiles_group,
            tiles: Vec::new(),
            view_buf,
            view_group,
            quads: quads(device, 4),
            quads_for: 4,
            models: FxHashMap::default(),
            making: FxHashMap::default(),
            cloth_pipes: ClothPipes::new(device, shaders)?,
            actors: Vec::new(),
            told: Vec::new(),
            unseen: FxHashSet::default(),
            kept_out: FxHashSet::default(),
            time: None,
        })
    }

    pub fn reload(&mut self, device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<(), RenderError> {
        (self.bend_pipe, self.draw_pipe, self.shadow_pipe) = pipes(device, shaders)?;
        self.tiles_group = tiles_group(device, &self.shadow_pipe, &self.tiles_buf);
        self.view_group = view_group(device, &self.draw_pipe, &self.view_buf);
        self.cloth_pipes = ClothPipes::new(device, shaders)?;
        for a in &mut self.actors {
            a.gpu = None;
            a.garments = a.garments.iter().map(|w| Worn::new(device, &self.cloth_pipes, [&self.draw_pipe, &self.shadow_pipe], w.name.clone(), &w.worn.model)).collect();
        }
        Ok(())
    }

    /// The scene before's forgotten.
    pub fn clear(&mut self) {
        self.actors.clear();
        self.told.clear();
        self.models.clear();
        self.making.clear();
        self.unseen.clear();
        self.kept_out.clear();
        self.time = None;
    }

    /// How many actors have a skin, and how many of them the last image drew by it.
    pub fn count(&self) -> (usize, usize) {
        (self.actors.len(), self.actors.iter().filter(|a| a.drawn).count())
    }

    /// Whether an actor has a skin or a cloth to draw.
    pub fn any(&self) -> bool {
        !self.actors.is_empty() || !self.told.is_empty()
    }

    /// Whether the last image drew actor `id` by its skin.
    pub fn drawn(&self, id: &str) -> bool {
        self.actors.iter().any(|a| a.id == id && a.drawn)
    }

    /// Whether the next image draws every actor told as it is, no surface of theirs still being made (`take`).
    pub fn ready(&self) -> bool {
        self.told.is_empty() && self.actors.iter().all(|a| a.coming.as_ref().is_none_or(|c| c.lock().is_ok_and(|m| m.is_some())))
    }

    /// An actor of a model with a skin, new or changed (a part hurt, cut off): drawn so from the next image on.
    pub fn set(&mut self, actor: SkinActor) {
        // (the one whose surface is being made is drawn first: a figure that changes at each image would be seen as it was until it stops)
        let making = &self.making;
        self.told.retain(|a| a.id != actor.id || a.whole_only && making.contains_key(&a.made_of()));
        self.told.push(actor);
    }

    /// An actor told, drawn from now on: given back when its model's surfaces are still being made (`now`: made here, whatever it takes). `lit`: how its
    /// parts are lit (`ObjectTreeEntry::smooth_mode`), its skin too.
    fn take(&mut self, device: &wgpu::Device, palette: &Palette, actor: SkinActor, lit: i32, now: bool) -> Option<SkinActor> {
        if actor.data.skin.is_none() && actor.data.garments.is_empty() {
            return None;
        }
        let entries = actor.data.drawn_cells(palette);
        let smooth: Vec<bool> = (0..=255u8).map(|m| lit > 0 || lit == 0 && palette.material(m).is_some_and(|x| x.smooth == Some(true))).collect();
        // Its model's, the same for all who are made of it.
        let key = actor.made_of();
        // (a part's cells as its object's are drawn: of a palette of its own, its colours)
        let drawn = |v: &Arc<SparseVolume>| tp_voxel::painted(v, palette).map_or_else(|| Arc::clone(v), |p| Arc::new(p.1));
        if !self.models.contains_key(&key) {
            let work = {
                let (data, smooth, cells) = (Arc::clone(&actor.data), smooth.clone(), key.cells.clone());
                let cells: Option<Vec<_>> = cells.filter(|_| !self.making.contains_key(&key)).map(|c| c.iter().map(drawn).collect());
                move || Made::of(&data, &entries, cells.as_deref(), &smooth)
            };
            let made = match self.making.get(&key) {
                Some(reply) => match reply.lock().ok().and_then(|mut r| r.take()) {
                    Some(m) => m,
                    None => return Some(actor),
                },
                None if now => work(),
                None => {
                    let reply = Arc::new(Mutex::new(None));
                    self.making.insert(key, Arc::clone(&reply));
                    aside(move || work(), reply);
                    return Some(actor);
                }
            };
            self.making.remove(&key);
            let cloth = made.cloth.into_iter().map(|(k, rest)| Arc::new(ClothModel::new(device, &actor.data.garments[k], rest))).collect();
            self.models.insert(key.clone(), (made.mesh.map(|m| Arc::new(upload(device, &m))), cloth));
        }
        let (mesh, cloth) = self.models[&key].clone();
        if self.actors.iter().any(|a| a.id == actor.id && !Arc::ptr_eq(&a.data, &actor.data)) {
            self.actors.retain(|a| a.id != actor.id);
        }
        let whole = (actor.hurt.is_none() || actor.whole_only) && !actor.cut.contains(&true);
        let at = match self.actors.iter().position(|a| a.id == actor.id) {
            Some(i) => {
                let a = &mut self.actors[i];
                if whole {
                    (a.mesh, a.gpu, a.coming) = (mesh, None, None);
                }
                a.at = vec![0; actor.parts.len()];
                a.group = groups(&actor.data, &actor.cut);
                a.parts = actor.parts;
                a.of = key;
                i
            }
            None => {
                let pipes = [&self.draw_pipe, &self.shadow_pipe];
                // (each by its part's name: one whose cells are too few for a grid is left to its object)
                let garments = cloth
                    .iter()
                    .filter_map(|m| Some((actor.garments.iter().find(|n| n.rsplit('/').next() == Some(m.part.as_str()))?.clone(), m)))
                    .map(|(name, m)| Worn::new(device, &self.cloth_pipes, pipes, name, m))
                    .collect();
                self.actors.push(Actor {
                    id: actor.id,
                    data: Arc::clone(&actor.data),
                    of: key,
                    at: vec![0; actor.parts.len()],
                    group: groups(&actor.data, &actor.cut),
                    parts: actor.parts,
                    mesh,
                    garments,
                    coming: None,
                    drawn: false,
                    clothed: false,
                    gpu: None,
                });
                self.actors.len() - 1
            }
        };
        if !whole {
            // (the surface it had, until its own is made: an image or two)
            let reply = Arc::new(Mutex::new(None));
            self.actors[at].coming = Some(Arc::clone(&reply));
            let hurt = actor.hurt.map(|h| h.iter().map(drawn).collect::<Vec<_>>());
            let (data, cut) = (actor.data, actor.cut);
            aside(move || data.skin_cells().map(|cells| surface(&data, &cells, &entries, hurt.as_deref(), &cut, &smooth)).unwrap_or_default(), reply);
        }
        None
    }

    /// The actors no longer there forgotten.
    pub fn retain(&mut self, keep: impl Fn(&str) -> bool) {
        self.told.retain(|a| keep(&a.id));
        self.actors.retain(|a| keep(&a.id));
        self.forget_unused();
    }

    /// The surfaces of what nobody is made of any more.
    fn forget_unused(&mut self) {
        let used: FxHashSet<MadeOf> = self.actors.iter().map(|a| a.of.clone()).chain(self.told.iter().map(SkinActor::made_of)).collect();
        self.models.retain(|k, _| used.contains(k));
        self.making.retain(|k, _| used.contains(k));
    }

    /// Which actors this image draws by their skin, and the objects its view's rays then leave out ([`Self::unseen`]); before the objects'
    /// table is written. `now`: the scene's first images, its models' surfaces made before they are drawn; later, a model new to the scene is drawn in its
    /// parts until they are.
    #[allow(clippy::too_many_arguments)]
    pub fn choose(
        &mut self,
        device: &wgpu::Device,
        palette: &Palette,
        entries: &[ObjectTreeEntry],
        eye: [f64; 3],
        tan_half_fov: f32,
        height: u32,
        options: &SkinOptions,
        now: bool,
    ) {
        let told = std::mem::take(&mut self.told);
        let changed = !told.is_empty();
        for actor in told {
            // (one of the same figure before it, its surface being made)
            if self.told.iter().any(|a| a.id == actor.id) {
                self.told.push(actor);
                continue;
            }
            let lit = actor.parts.first().and_then(|p| entries.iter().find(|e| e.id == *p)).map_or(0, |e| e.smooth_mode);
            let wait = self.take(device, palette, actor, lit, now);
            self.told.extend(wait);
        }
        if changed {
            self.forget_unused();
        }
        self.unseen.clone_from(&self.kept_out);
        // (a cell of 1 cm seen under `least_px` pixels)
        let most = 0.01 * height as f64 / (2.0 * tan_half_fov as f64 * (options.least_px as f64).max(0.05));
        for a in &mut self.actors {
            if let Some(mesh) = a.coming.as_ref().and_then(|c| c.lock().ok().and_then(|mut m| m.take())) {
                (a.mesh, a.gpu, a.coming) = (Some(Arc::new(upload(device, &mesh))), None, None);
            }
            let mut near = f64::INFINITY;
            for (name, at) in a.parts.iter().zip(&mut a.at) {
                if let Some(e) = entries.get(place_of(entries, name, at)) {
                    near = near.min(DVec3::from_array(e.position).distance(DVec3::from_array(eye)));
                }
            }
            a.drawn = options.on && near <= most * if a.drawn { 1.1 } else { 1.0 };
            a.clothed = a.drawn && options.cloth && !a.garments.is_empty();
            if a.drawn && a.mesh.is_some() {
                self.unseen.extend(a.parts.iter().cloned());
            }
            for g in &mut a.garments {
                if a.clothed {
                    self.unseen.insert(g.name.clone());
                } else {
                    g.worn.forget();
                }
            }
        }
    }

    /// The skins that cast their own shadow this image: those drawn among the bodies of the sun's list out of its maps (`bodies`: their place in it,
    /// their id); their parts' objects, and a bit for each place (`P.grids.y`).
    pub fn shade<'a>(&mut self, device: &wgpu::Device, bodies: impl Iterator<Item = (usize, &'a str)>) -> (FxHashMap<String, f32>, u32) {
        let (mut parts, mut bits) = (FxHashMap::default(), 0);
        self.tiles.clear();
        for (k, id) in bodies.filter(|b| b.0 < TILES as usize) {
            // (a cloth alone, over rigid parts: its object's shadow, and theirs, as before)
            if let Some(i) = self.actors.iter().position(|a| a.drawn && a.mesh.is_some() && a.id == id) {
                self.tiles.push((k as u32, i));
                bits |= 1 << k;
                let a = &self.actors[i];
                parts.extend(a.parts.iter().map(|p| (p.clone(), SHADED)));
                if a.clothed {
                    parts.extend(a.garments.iter().map(|g| (g.name.clone(), if g.worn.model.rest.closed { SHADED } else { SHEET })));
                }
            }
        }
        // (made before the frame's groups are: the rays read it in this very image)
        if bits != 0 && self.shadows.is_none() {
            self.shadows = Some(device.create_texture(&wgpu::TextureDescriptor {
                label: Some("tp-skin-shadows"),
                size: wgpu::Extent3d { width: 4 * TILE, height: TILES.div_ceil(4) * TILE, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }));
        }
        (parts, bits)
    }

    /// The actors whose cloth is drawn: their bodies wider in the sun's list (`ShadowBoxes::wider`).
    pub fn clothed(&self) -> impl Iterator<Item = &str> {
        self.actors.iter().filter(|a| a.clothed).map(|a| a.id.as_str())
    }

    /// Cloth `part` of actor `id`, as it hangs (a test's).
    pub fn worn(&self, id: &str, part: &str) -> Option<&ClothWorn> {
        self.actors.iter().find(|a| a.id == id)?.garments.iter().find(|g| g.worn.model.part == part).map(|g| &g.worn)
    }

    /// The shadows' tiles, once there are some (`torchMaps` of the rays' group).
    pub fn shadows(&self) -> Option<&wgpu::Texture> {
        self.shadows.as_ref()
    }

    /// The surfaces bent, then drawn into the view's images over what the rays met (the objects' table written: each part's slot is its place in
    /// `entries`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        entries: &[ObjectTreeEntry],
        camera: &SkinCamera,
        time: f64,
        indoor: bool,
        params: &crate::params::GpuParams,
        view_a: &wgpu::Texture,
        view_b: &wgpu::Texture,
        depth: &wgpu::TextureView,
        timer: &mut PassTimer,
    ) {
        let time = self.time.unwrap_or(time);
        let eye = DVec3::from_array(camera.eye);
        // (those bent, and of them those in the image: one behind the eye casts its shadow before it)
        let (mut posed, mut shown): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        let mut cloths: Vec<&ClothWorn> = Vec::new();
        let mut most = 0;
        for (i, a) in self.actors.iter_mut().enumerate().filter(|(_, a)| a.drawn) {
            let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
            let mut poses: Vec<PartPose> = Vec::with_capacity(a.parts.len());
            let mut slots: Vec<[i32; 4]> = Vec::with_capacity(a.parts.len());
            let mut places: Vec<(Option<(DVec3, DQuat)>, [i32; 3])> = Vec::with_capacity(a.parts.len());
            let mut ground = f64::INFINITY;
            for (k, (name, place)) in a.parts.iter().zip(&mut a.at).enumerate() {
                let rest = a.data.parts[k].lo;
                let at = place_of(entries, name, place);
                let Some(e) = entries.get(at) else {
                    poses.push(PartPose { real: [0.0, 0.0, 0.0, 1.0], dual: [0.0; 4] });
                    slots.push([rest[0], rest[1], rest[2], 0]);
                    places.push((None, rest));
                    continue;
                };
                let q = DQuat::from_array(e.rotation).normalize();
                places.push((Some((DVec3::from_array(e.position), q)), rest));
                let half = DVec3::new(e.dims[0] as f64, e.dims[1] as f64, e.dims[2] as f64) * 0.005;
                let m = glam::DMat3::from_quat(q);
                ground = ground.min(e.position[1] + (q * half).y - m.row(1).abs().dot(half));
                let (middle, r) = (DVec3::from_array(e.position) - eye + q * half, half.length());
                lo = lo.min(middle - r);
                hi = hi.max(middle + r);
                let corner = DVec3::new(rest[0] as f64, rest[1] as f64, rest[2] as f64) * 0.01;
                let shift = DVec3::from_array(e.position) - eye - q * corner;
                let dual = DQuat::from_xyzw(0.5 * shift.x, 0.5 * shift.y, 0.5 * shift.z, 0.0) * q;
                poses.push(PartPose { real: q.to_array().map(|v| v as f32), dual: dual.to_array().map(|v| v as f32) });
                let seen = !self.kept_out.contains(name);
                slots.push([rest[0], rest[1], rest[2], if seen { at as i32 + 1 } else { 0 }]);
            }
            // (a part whose object is gone, its surface not made again yet: it follows the nearest one that is there. Where it stood in the model, it was the eye's place)
            for k in 0..places.len() {
                let far = |j: &usize| (0..3).map(|x| (places[*j].1[x] - places[k].1[x]).pow(2)).sum::<i32>();
                if places[k].0.is_none()
                    && let Some(j) = (0..places.len()).filter(|&j| places[j].0.is_some()).min_by_key(far)
                {
                    poses[k] = poses[j];
                }
            }
            // (its cloth told at every image, seen or not: it hangs as it should when the eye turns to it)
            if a.clothed {
                let at = 0.5 * (lo + hi) + eye;
                let frame = ClothFrame { eye, time, parts: &places, group: &a.group, ground, wind: wind_at(params, at.x, at.z, time, indoor) };
                for g in &mut a.garments {
                    let there = g.worn.tell(queue, &frame) && !self.kept_out.contains(&g.name);
                    let at = place_of(entries, &g.name, &mut g.at);
                    let slot = if there && at != usize::MAX { CLOTH_MARK + at as i32 + 1 } else { 0 };
                    // (its cells are told from its own box's corner already; a garment over another drawn before it)
                    let over = CLOTH_OVER * (1 + g.worn.model.rest.over.min(2) as i32);
                    queue.write_buffer(&g.slots, 0, bytemuck::cast_slice(&[over, 0, 0, slot, -CLOTH_OVER, 0, 0, slot]));
                    most = most.max(g.worn.model.face_count);
                    cloths.push(&g.worn);
                }
            }
            let wide = if a.clothed { CLOTH_REACH } else { 0.0 };
            let seen = camera.sees(0.5 * (lo + hi), 0.5 * (hi - lo).length() + wide);
            if !seen && !self.tiles.iter().any(|t| t.1 == i) {
                continue;
            }
            if let Some(mesh) = &a.mesh {
                let gpu = a.gpu.get_or_insert_with(|| ActorGpu::new(device, [&self.draw_pipe, &self.shadow_pipe], &self.bend_pipe, mesh, a.parts.len()));
                queue.write_buffer(&gpu.poses, 0, bytemuck::cast_slice(&poses));
                queue.write_buffer(&gpu.slots, 0, bytemuck::cast_slice(&slots));
                most = most.max(mesh.face_count);
            }
            posed.push(i);
            if seen {
                shown.push(i);
            }
        }
        if posed.is_empty() && cloths.is_empty() {
            return;
        }
        if !cloths.is_empty() {
            let timestamp_writes = timer.compute_writes("cloth");
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cloth"), timestamp_writes });
            ClothWorn::encode(&cloths, &self.cloth_pipes, &mut cp);
        }
        drop(cloths);
        if most > self.quads_for {
            self.quads_for = most.next_power_of_two();
            self.quads = quads(device, self.quads_for);
        }
        let [f, r, u] = [camera.forward, camera.right, camera.up].map(|v| v.map(|x| x as f32));
        let (w, h) = (camera.width.max(1) as f32, camera.height.max(1) as f32);
        let t = camera.tan_half_fov;
        let (jx, jy) = (2.0 * camera.jitter[0] / w, 2.0 * camera.jitter[1] / h);
        let view: [f32; 16] = [f[0], f[1], f[2], t * w / h, r[0], r[1], r[2], t, u[0], u[1], u[2], 0.0, jx, jy, camera.near, camera.far];
        queue.write_buffer(&self.view_buf, 0, bytemuck::cast_slice(&view));
        {
            let timestamp_writes = timer.compute_writes("skin-pose");
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("skin-pose"), timestamp_writes });
            cp.set_pipeline(&self.bend_pipe);
            for &i in &posed {
                let a = &self.actors[i];
                if let (Some(g), Some(mesh)) = (&a.gpu, &a.mesh) {
                    cp.set_bind_group(0, &g.bend, &[]);
                    cp.dispatch_workgroups(mesh.corner_count.div_ceil(64), 1, 1);
                }
            }
        }
        self.encode_shadows(queue, encoder, params, timer);
        if shown.is_empty() {
            return;
        }
        let (va, vb) = (view_a.create_view(&Default::default()), view_b.create_view(&Default::default()));
        fn keep(view: &wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'_>> {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })
        }
        let timestamp_writes = timer.render_writes("skins");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("skins"),
            color_attachments: &[keep(&va), keep(&vb)],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.draw_pipe);
        rp.set_bind_group(0, &self.view_group, &[]);
        rp.set_index_buffer(self.quads.slice(..), wgpu::IndexFormat::Uint32);
        for &i in &shown {
            let a = &self.actors[i];
            if let (Some(g), Some(mesh)) = (&a.gpu, &a.mesh) {
                rp.set_bind_group(1, &g.draw, &[]);
                rp.draw_indexed(0..6 * mesh.face_count, 0, 0..1);
            }
            for g in a.garments.iter().filter(|_| a.clothed) {
                rp.set_bind_group(1, &g.draw, &[]);
                rp.draw_indexed(0..6 * g.worn.model.face_count, 0, 0..1);
            }
        }
    }
}

impl SkinsGpu {
    /// Each tile's skin as the sun sees it, by the frame's parameters (the rectangles the lighting reads).
    fn encode_shadows(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, p: &crate::params::GpuParams, timer: &mut PassTimer) {
        let Some(shadows) = self.shadows.as_ref().filter(|_| !self.tiles.is_empty()) else { return };
        let mut data = [0f32; TILES as usize * 64];
        for &(k, _) in &self.tiles {
            let (b, m, o) = (p.sun_boxes[k as usize], p.movers[k as usize], k as usize * 64);
            let (u, v, l) = (p.sun_box_u, p.sun_box_v, p.sun_dir);
            data[o..o + 20].copy_from_slice(&[
                u[0], u[1], u[2], b[0], v[0], v[1], v[2], b[1], l[0], l[1], l[2], m[3],
                m[0] - p.eye[0], m[1] - p.eye[1], m[2] - p.eye[2], 0.0,
                1.0 / (b[2] - b[0]).max(1e-3), 1.0 / (b[3] - b[1]).max(1e-3), 0.0, 0.0,
            ]);
        }
        queue.write_buffer(&self.tiles_buf, 0, bytemuck::cast_slice(&data));
        let view = shadows.create_view(&Default::default());
        let timestamp_writes = timer.render_writes("skin-shadows");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("skin-shadows"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.shadow_pipe);
        rp.set_index_buffer(self.quads.slice(..), wgpu::IndexFormat::Uint32);
        for &(k, i) in &self.tiles {
            let a = &self.actors[i];
            let (x, y) = (k % 4 * TILE, k / 4 * TILE);
            rp.set_viewport(x as f32, y as f32, TILE as f32, TILE as f32, 0.0, 1.0);
            rp.set_scissor_rect(x, y, TILE, TILE);
            rp.set_bind_group(0, &self.tiles_group, &[k * 256]);
            if let (Some(g), Some(mesh)) = (&a.gpu, &a.mesh) {
                rp.set_bind_group(1, &g.shadow, &[]);
                rp.draw_indexed(0..6 * mesh.face_count, 0, 0..1);
            }
            for g in a.garments.iter().filter(|_| a.clothed) {
                rp.set_bind_group(1, &g.shadow, &[]);
                rp.draw_indexed(0..6 * g.worn.model.face_count, 0, 0..1);
            }
        }
    }
}

/// The place of object `name` among `entries`, looked for where it was (`at`, told again): one emptied gives its place to the last one, within a frame too.
fn place_of(entries: &[ObjectTreeEntry], name: &str, at: &mut usize) -> usize {
    if entries.get(*at).is_none_or(|e| e.id != name) {
        *at = entries.iter().position(|e| e.id == name).unwrap_or(usize::MAX);
    }
    *at
}

impl Worn {
    fn new(device: &wgpu::Device, pipes: &ClothPipes, [draw, shadow]: [&wgpu::RenderPipeline; 2], name: String, model: &Arc<ClothModel>) -> Self {
        let worn = ClothWorn::new(device, pipes, Arc::clone(model));
        let slots = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-cloth-slot"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            draw: group(device, "tp-cloth-draw", &draw.get_bind_group_layout(1), &[&worn.posed, &model.faces, &slots]),
            shadow: group(device, "tp-cloth-shadow", &shadow.get_bind_group_layout(1), &[&worn.posed, &model.faces]),
            name,
            at: 0,
            worn,
            slots,
        }
    }
}

impl ActorGpu {
    fn new(device: &wgpu::Device, [draw, shadow]: [&wgpu::RenderPipeline; 2], bend: &wgpu::ComputePipeline, mesh: &Mesh, parts: usize) -> Self {
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(32), usage: wgpu::BufferUsages::STORAGE | usage, mapped_at_creation: false })
        };
        let poses = buffer("tp-skin-parts", parts as u64 * 32, wgpu::BufferUsages::COPY_DST);
        let slots = buffer("tp-skin-slots", parts as u64 * 16, wgpu::BufferUsages::COPY_DST);
        let posed = buffer("tp-skin-posed", mesh.corner_count as u64 * 16, wgpu::BufferUsages::COPY_SRC);
        Self {
            bend: group(device, "tp-skin-pose", &bend.get_bind_group_layout(0), &[&mesh.corners, &poses, &posed]),
            draw: group(device, "tp-skin-draw", &draw.get_bind_group_layout(1), &[&posed, &mesh.faces, &slots]),
            shadow: group(device, "tp-skin-shadow", &shadow.get_bind_group_layout(1), &[&posed, &mesh.faces]),
            poses,
            slots,
        }
    }
}

/// What is made once of a model: its surface, and each of its cloths that has one (their places among its garments).
struct Made {
    mesh: Option<SkinMesh>,
    cloth: Vec<(usize, tp_scene::models::cloth::ClothRest)>,
}

impl Made {
    fn of(data: &ModelData, entries: &[u8; 256], own: Option<&[Arc<SparseVolume>]>, smooth: &[bool]) -> Self {
        let lit = |m: u8| smooth[m as usize];
        let cloth = data.garments.iter().enumerate().filter_map(|(k, g)| Some((k, tp_scene::models::cloth::rest(data, g, entries, &lit)?))).collect();
        Self { mesh: data.skin_cells().map(|c| surface(data, &c, entries, own, &[], smooth)), cloth }
    }
}

/// `work` done on a thread of its own (here, where there is none), its result left in `reply`.
pub(crate) fn aside<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static, reply: Arc<Mutex<Option<T>>>) {
    let run = move || {
        let done = work();
        if let Ok(mut r) = reply.lock() {
            *r = Some(done);
        }
    };
    #[cfg(target_arch = "wasm32")]
    run();
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::spawn(run);
}

/// Each part with its parent, but those cut from it: the same number for all of one piece.
fn groups(data: &ModelData, cut: &[bool]) -> Vec<u8> {
    let mut group: Vec<u8> = Vec::with_capacity(data.parts.len());
    for (p, part) in data.parts.iter().enumerate() {
        let parent = usize::try_from(part.parent).ok().filter(|&q| q < p && !cut.get(p).copied().unwrap_or(false));
        group.push(parent.map_or(p as u8, |q| group[q]));
    }
    group
}

/// An actor's surface: its model's, or its parts' cells as they are now (`hurt`, in the world's entries); `entries`, each colour's entry.
fn surface(data: &ModelData, skin: &SkinCells, entries: &[u8; 256], hurt: Option<&[Arc<SparseVolume>]>, cut: &[bool], smooth: &[bool]) -> SkinMesh {
    let cells: Vec<u8> = match hurt {
        None => skin.cells.iter().map(|&c| entries[c as usize]).collect(),
        Some(volumes) => {
            let mut cells = vec![0u8; skin.cells.len()];
            for (p, v) in volumes.iter().enumerate() {
                let lo = data.parts[p].lo;
                v.each(|x, y, z, m| {
                    if let Some(k) = skin.bounds.at([x + lo[0], y + lo[1], z + lo[2]]).filter(|&k| skin.part[k] == p as u8 + 1) {
                        cells[k] = m;
                    }
                });
            }
            cells
        }
    };
    let group = groups(data, cut);
    let lo: Vec<[i32; 3]> = data.parts.iter().map(|p| p.lo).collect();
    let parents: Vec<i32> = data.parts.iter().map(|p| p.parent).collect();
    Surface {
        bounds: skin.bounds,
        cells: &cells,
        part: &skin.part,
        shares: &|k| skin.shares(k),
        group: &group,
        parents: &parents,
        lo: &lo,
        smooth: &|m| smooth[m as usize],
        round: data.skin.clone().and_then(|s| s.data()).and_then(|s| s.round).unwrap_or(0.0),
    }
    .mesh()
}

fn upload(device: &wgpu::Device, m: &SkinMesh) -> Mesh {
    let buffer = |label, contents: &[u8]| {
        let contents = if contents.is_empty() { &[0u8; 32][..] } else { contents };
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage: wgpu::BufferUsages::STORAGE })
    };
    Mesh {
        corners: buffer("tp-skin-corners", bytemuck::cast_slice(&m.corners)),
        faces: faces_buffer(device, &m.faces),
        corner_count: m.corners.len() as u32,
        face_count: m.faces.len() as u32,
    }
}

/// A surface's faces, 32 bytes each there (their four corners, aligned as four numbers are).
pub(crate) fn faces_buffer(device: &wgpu::Device, faces: &[SkinFace]) -> wgpu::Buffer {
    let mut data: Vec<[u32; 8]> = faces.iter().map(|f| [f.corners[0], f.corners[1], f.corners[2], f.corners[3], f.cell, f.look, 0, 0]).collect();
    data.resize(data.len().max(1), [0; 8]);
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("tp-skin-faces"), contents: bytemuck::cast_slice(&data), usage: wgpu::BufferUsages::STORAGE })
}

/// A group of buffers, bound in their order.
fn group(device: &wgpu::Device, label: &str, layout: &wgpu::BindGroupLayout, of: &[&wgpu::Buffer]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = of.iter().enumerate().map(|(k, b)| wgpu::BindGroupEntry { binding: k as u32, resource: b.as_entire_binding() }).collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
}

fn quads(device: &wgpu::Device, faces: u32) -> wgpu::Buffer {
    let index: Vec<u32> = (0..faces).flat_map(|f| [0, 1, 2, 0, 2, 3].map(|c| 4 * f + c)).collect();
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("tp-skin-quads"), contents: bytemuck::cast_slice(&index), usage: wgpu::BufferUsages::INDEX })
}

fn tiles_group(device: &wgpu::Device, shadow: &wgpu::RenderPipeline, tiles: &wgpu::Buffer) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tp-skin-tiles"),
        layout: &shadow.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: tiles, offset: 0, size: std::num::NonZeroU64::new(80) }),
        }],
    })
}

fn view_group(device: &wgpu::Device, draw: &wgpu::RenderPipeline, view: &wgpu::Buffer) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tp-skin-view"),
        layout: &draw.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: view.as_entire_binding() }],
    })
}

fn pipes(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<(wgpu::ComputePipeline, wgpu::RenderPipeline, wgpu::RenderPipeline), RenderError> {
    let module = shaders.load(device, "skin_pose")?;
    let bend = device.compute_program(&wgpu::ComputePipelineDescriptor {
        label: Some("skin-pose"),
        layout: None,
        module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let module = shaders.load(device, "skin_draw")?;
    let target = |format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL });
    let draw = device.render_program(&wgpu::RenderPipelineDescriptor {
        label: Some("skins"),
        layout: None,
        vertex: wgpu::VertexState { module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs"),
            targets: &[target(wgpu::TextureFormat::Rgba32Float), target(wgpu::TextureFormat::Rgba32Sint)],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let module = shaders.load(device, "skin_shadow")?;
    let buffer = |visibility, ty, dynamic, size| wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: std::num::NonZeroU64::new(size) },
        count: None,
    };
    let vertex = wgpu::ShaderStages::VERTEX;
    let read = wgpu::BufferBindingType::Storage { read_only: true };
    let tile = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tp-skin-tile"),
        entries: &[buffer(vertex, wgpu::BufferBindingType::Uniform, true, 80)],
    });
    let surface = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tp-skin-surface"),
        entries: &[buffer(vertex, read, false, 16), wgpu::BindGroupLayoutEntry { binding: 1, ..buffer(vertex, read, false, 32) }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-skin-shadow"),
        bind_group_layouts: &[Some(&tile), Some(&surface)],
        immediate_size: 0,
    });
    let shadow = device.render_program(&wgpu::RenderPipelineDescriptor {
        label: Some("skin-shadows"),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
        fragment: None,
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    Ok((bend, draw, shadow))
}
