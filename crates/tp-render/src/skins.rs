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
use tp_scene::models::skin::{SkinCells, SkinMesh, Surface};
use tp_voxel::{Palette, SparseVolume};
use wgpu::util::DeviceExt;

use crate::error::RenderError;
use crate::objects::ObjectTreeEntry;
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;

/// The tiles of the skins' shadows: one for each body of the sun's list (`shadow_boxes.rs`), their side (texels, `SKIN_TILE` of the rays' shaders).
const TILES: u32 = 8;
const TILE: u32 = 320;

/// How the skins are drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkinOptions {
    /// Off: every character in its rigid parts.
    pub on: bool,
    /// The size of a cell in the image from which an actor is drawn by its skin (pixels); smaller, farther, by its parts.
    pub least_px: f32,
}

impl Default for SkinOptions {
    fn default() -> Self {
        Self { on: true, least_px: 0.6 }
    }
}

/// An actor as the world has it.
pub struct SkinActor {
    pub id: String,
    pub data: Arc<ModelData>,
    /// Its parts' objects, in its model's order.
    pub parts: Vec<String>,
    /// Its parts' cells, once one of them is no longer as it was made.
    pub hurt: Option<Vec<Arc<SparseVolume>>>,
    /// The parts cut from their parent.
    pub cut: Vec<bool>,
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
    parts: Vec<String>,
    /// Where each part was found among the drawn objects at the last image.
    at: Vec<usize>,
    mesh: Arc<Mesh>,
    /// Its own surface on its way (a part hurt).
    coming: Option<Arc<Mutex<Option<SkinMesh>>>>,
    drawn: bool,
    gpu: Option<ActorGpu>,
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
    models: FxHashMap<usize, Arc<Mesh>>,
    actors: Vec<Actor>,
    /// Those told since the last image.
    told: Vec<SkinActor>,
    /// Objects the view's rays do not meet, though all others do: the parts drawn by a skin this image, and those a game keeps from its own eye.
    pub unseen: FxHashSet<String>,
    /// The parts a game keeps from its own eye (`VoxelRenderer::hide_from_view`).
    pub kept_out: FxHashSet<String>,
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
            actors: Vec::new(),
            told: Vec::new(),
            unseen: FxHashSet::default(),
            kept_out: FxHashSet::default(),
        })
    }

    pub fn reload(&mut self, device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<(), RenderError> {
        (self.bend_pipe, self.draw_pipe, self.shadow_pipe) = pipes(device, shaders)?;
        self.tiles_group = tiles_group(device, &self.shadow_pipe, &self.tiles_buf);
        self.view_group = view_group(device, &self.draw_pipe, &self.view_buf);
        for a in &mut self.actors {
            a.gpu = None;
        }
        Ok(())
    }

    /// The scene before's forgotten.
    pub fn clear(&mut self) {
        self.actors.clear();
        self.told.clear();
        self.models.clear();
        self.unseen.clear();
        self.kept_out.clear();
    }

    /// How many actors have a skin, and how many of them the last image drew by it.
    pub fn count(&self) -> (usize, usize) {
        (self.actors.len(), self.actors.iter().filter(|a| a.drawn).count())
    }

    /// Whether the last image drew actor `id` by its skin.
    pub fn drawn(&self, id: &str) -> bool {
        self.actors.iter().any(|a| a.id == id && a.drawn)
    }

    /// An actor of a model with a skin, new or changed (a part hurt, cut off): drawn so from the next image on.
    pub fn set(&mut self, actor: SkinActor) {
        self.told.retain(|a| a.id != actor.id);
        self.told.push(actor);
    }

    /// `lit`: how its parts are lit (`ObjectTreeEntry::smooth_mode`), its skin too.
    fn take(&mut self, device: &wgpu::Device, palette: &Palette, actor: SkinActor, lit: i32) {
        let Some(cells) = actor.data.skin_cells() else { return };
        let mut entries = [0u8; 256];
        for (k, id) in actor.data.palette.iter().enumerate().take(255) {
            entries[k + 1] = palette.material_index(id.as_str()).unwrap_or(0);
        }
        let key = Arc::as_ptr(&actor.data) as usize;
        let whole = actor.hurt.is_none() && !actor.cut.contains(&true);
        let make = {
            let (data, cut, hurt) = (Arc::clone(&actor.data), actor.cut, actor.hurt);
            let smooth: Vec<bool> = (0..=255u8).map(|m| lit > 0 || lit == 0 && palette.material(m).is_some_and(|x| x.smooth == Some(true))).collect();
            move || surface(&data, &cells, &entries, hurt.as_deref(), &cut, &smooth)
        };
        let known = self.actors.iter_mut().find(|a| a.id == actor.id);
        if !whole {
            if let Some(a) = known {
                // (the surface it had, until its own is made: an image or two)
                let reply = Arc::new(Mutex::new(None));
                a.coming = Some(Arc::clone(&reply));
                let run = move || {
                    let mesh = make();
                    if let Ok(mut r) = reply.lock() {
                        *r = Some(mesh);
                    }
                };
                #[cfg(target_arch = "wasm32")]
                run();
                #[cfg(not(target_arch = "wasm32"))]
                std::thread::spawn(run);
                return;
            }
            let mesh = Arc::new(upload(device, &make()));
            self.add(actor.id, actor.data, actor.parts, mesh);
            return;
        }
        let mesh = match self.models.get(&key) {
            Some(m) => Arc::clone(m),
            None => {
                let m = Arc::new(upload(device, &make()));
                self.models.insert(key, Arc::clone(&m));
                m
            }
        };
        match known {
            Some(a) => {
                (a.data, a.mesh, a.gpu, a.coming) = (actor.data, mesh, None, None);
                a.at = vec![0; actor.parts.len()];
                a.parts = actor.parts;
            }
            None => self.add(actor.id, actor.data, actor.parts, mesh),
        }
    }

    fn add(&mut self, id: String, data: Arc<ModelData>, parts: Vec<String>, mesh: Arc<Mesh>) {
        self.actors.push(Actor { id, data, at: vec![0; parts.len()], parts, mesh, coming: None, drawn: false, gpu: None });
    }

    /// The actors no longer there forgotten.
    pub fn retain(&mut self, keep: impl Fn(&str) -> bool) {
        self.told.retain(|a| keep(&a.id));
        self.actors.retain(|a| keep(&a.id));
        let used: FxHashSet<usize> = self.actors.iter().map(|a| Arc::as_ptr(&a.data) as usize).collect();
        self.models.retain(|k, _| used.contains(k));
    }

    /// Which actors this image draws by their skin, and the objects its view's rays then leave out ([`Self::unseen`]); before the objects'
    /// table is written.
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
    ) {
        for actor in std::mem::take(&mut self.told) {
            let lit = actor.parts.first().and_then(|p| entries.iter().find(|e| e.id == *p)).map_or(0, |e| e.smooth_mode);
            self.take(device, palette, actor, lit);
        }
        self.unseen.clone_from(&self.kept_out);
        // (a cell of 1 cm seen under `least_px` pixels)
        let most = 0.01 * height as f64 / (2.0 * tan_half_fov as f64 * (options.least_px as f64).max(0.05));
        for a in &mut self.actors {
            if let Some(mesh) = a.coming.as_ref().and_then(|c| c.lock().ok().and_then(|mut m| m.take())) {
                (a.mesh, a.gpu, a.coming) = (Arc::new(upload(device, &mesh)), None, None);
            }
            let mut near = f64::INFINITY;
            for (name, at) in a.parts.iter().zip(&mut a.at) {
                if entries.get(*at).is_none_or(|e| e.id != *name) {
                    *at = entries.iter().position(|e| e.id == *name).unwrap_or(usize::MAX);
                }
                if let Some(e) = entries.get(*at) {
                    near = near.min(DVec3::from_array(e.position).distance(DVec3::from_array(eye)));
                }
            }
            a.drawn = options.on && a.mesh.face_count > 0 && near <= most * if a.drawn { 1.1 } else { 1.0 };
            if a.drawn {
                self.unseen.extend(a.parts.iter().cloned());
            }
        }
    }

    /// The skins that cast their own shadow this image: those drawn among the bodies of the sun's list out of its maps (`bodies`: their place in it,
    /// their id); their parts' objects, and a bit for each place (`P.grids.y`).
    pub fn shade<'a>(&mut self, device: &wgpu::Device, bodies: impl Iterator<Item = (usize, &'a str)>) -> (FxHashSet<String>, u32) {
        let (mut parts, mut bits) = (FxHashSet::default(), 0);
        self.tiles.clear();
        for (k, id) in bodies.filter(|b| b.0 < TILES as usize) {
            if let Some(i) = self.actors.iter().position(|a| a.drawn && a.id == id) {
                self.tiles.push((k as u32, i));
                bits |= 1 << k;
                parts.extend(self.actors[i].parts.iter().cloned());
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
        params: &crate::params::GpuParams,
        view_a: &wgpu::Texture,
        view_b: &wgpu::Texture,
        depth: &wgpu::TextureView,
        timer: &mut PassTimer,
    ) {
        let eye = DVec3::from_array(camera.eye);
        // (those bent, and of them those in the image: one behind the eye casts its shadow before it)
        let (mut posed, mut shown): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        let mut most = 0;
        for (i, a) in self.actors.iter_mut().enumerate().filter(|(_, a)| a.drawn) {
            let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
            let mut poses: Vec<PartPose> = Vec::with_capacity(a.parts.len());
            let mut slots: Vec<[i32; 4]> = Vec::with_capacity(a.parts.len());
            for (k, (name, &at)) in a.parts.iter().zip(&a.at).enumerate() {
                let rest = a.data.parts[k].lo;
                let Some(e) = entries.get(at).filter(|e| e.id == *name) else {
                    poses.push(PartPose { real: [0.0, 0.0, 0.0, 1.0], dual: [0.0; 4] });
                    slots.push([rest[0], rest[1], rest[2], 0]);
                    continue;
                };
                let q = DQuat::from_array(e.rotation).normalize();
                let half = DVec3::new(e.dims[0] as f64, e.dims[1] as f64, e.dims[2] as f64) * 0.005;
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
            let seen = camera.sees(0.5 * (lo + hi), 0.5 * (hi - lo).length());
            if !seen && !self.tiles.iter().any(|t| t.1 == i) {
                continue;
            }
            let gpu = a.gpu.get_or_insert_with(|| ActorGpu::new(device, [&self.draw_pipe, &self.shadow_pipe], &self.bend_pipe, &a.mesh, a.parts.len()));
            queue.write_buffer(&gpu.poses, 0, bytemuck::cast_slice(&poses));
            queue.write_buffer(&gpu.slots, 0, bytemuck::cast_slice(&slots));
            most = most.max(a.mesh.face_count);
            posed.push(i);
            if seen {
                shown.push(i);
            }
        }
        if posed.is_empty() {
            return;
        }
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
                if let Some(g) = &a.gpu {
                    cp.set_bind_group(0, &g.bend, &[]);
                    cp.dispatch_workgroups(a.mesh.corner_count.div_ceil(64), 1, 1);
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
            if let Some(g) = &a.gpu {
                rp.set_bind_group(1, &g.draw, &[]);
                rp.draw_indexed(0..6 * a.mesh.face_count, 0, 0..1);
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
            if let Some(g) = &a.gpu {
                let (x, y) = (k % 4 * TILE, k / 4 * TILE);
                rp.set_viewport(x as f32, y as f32, TILE as f32, TILE as f32, 0.0, 1.0);
                rp.set_scissor_rect(x, y, TILE, TILE);
                rp.set_bind_group(0, &self.tiles_group, &[k * 256]);
                rp.set_bind_group(1, &g.shadow, &[]);
                rp.draw_indexed(0..6 * a.mesh.face_count, 0, 0..1);
            }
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
        let group = |label, layout: wgpu::BindGroupLayout, of: &[&wgpu::Buffer]| {
            let entries: Vec<wgpu::BindGroupEntry> =
                of.iter().enumerate().map(|(k, b)| wgpu::BindGroupEntry { binding: k as u32, resource: b.as_entire_binding() }).collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout: &layout, entries: &entries })
        };
        Self {
            bend: group("tp-skin-pose", bend.get_bind_group_layout(0), &[&mesh.corners, &poses, &posed]),
            draw: group("tp-skin-draw", draw.get_bind_group_layout(1), &[&posed, &mesh.faces, &slots]),
            shadow: group("tp-skin-shadow", shadow.get_bind_group_layout(1), &[&posed, &mesh.faces]),
            poses,
            slots,
        }
    }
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
    // (each part with its parent, but those cut from it)
    let mut group: Vec<u8> = Vec::with_capacity(data.parts.len());
    for (p, part) in data.parts.iter().enumerate() {
        let parent = usize::try_from(part.parent).ok().filter(|&q| q < p && !cut.get(p).copied().unwrap_or(false));
        group.push(parent.map_or(p as u8, |q| group[q]));
    }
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
    // (a face 32 bytes there: its four corners, aligned as four numbers are)
    let faces: Vec<[u32; 8]> = m.faces.iter().map(|f| [f.corners[0], f.corners[1], f.corners[2], f.corners[3], f.cell, f.look, 0, 0]).collect();
    Mesh {
        corners: buffer("tp-skin-corners", bytemuck::cast_slice(&m.corners)),
        faces: buffer("tp-skin-faces", bytemuck::cast_slice(&faces)),
        corner_count: m.corners.len() as u32,
        face_count: m.faces.len() as u32,
    }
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
    let bend = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("skin-pose"),
        layout: None,
        module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let module = shaders.load(device, "skin_draw")?;
    let target = |format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL });
    let draw = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
    let shadow = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
