//! Native & headless `wgpu 29` device creation, runtime capability detection, and offscreen targets.
//!
//! Enforces the Web-readiness guardrail: default bind-group layouts target the Browser WebGPU
//! baseline (`<= 8` storage buffers, `<= 16` sampled textures per stage, `< 64 KB` uniform `Params`),
//! while native features (`TIMESTAMP_QUERY`, `SUBGROUP`, `TEXTURE_BINDING_ARRAY`, `FLOAT32_FILTERABLE`)
//! are detected dynamically at runtime and cleanly gated.

use std::sync::Arc;

use crate::error::RenderError;

/// Runtime GPU capabilities detected on the active `wgpu::Adapter`.
#[derive(Debug, Clone)]
pub struct GpuCapabilities {
    pub adapter_name: String,
    pub backend: wgpu::Backend,
    pub driver: String,
    pub driver_info: String,
    pub timestamp_query: bool,
    pub timestamp_period_ns: f32,
    pub subgroup: bool,
    pub texture_binding_array: bool,
    pub float32_filterable: bool,
    pub max_storage_buffers_per_stage: u32,
    pub max_sampled_textures_per_stage: u32,
    pub max_uniform_buffer_binding_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
}

impl GpuCapabilities {
    /// Browser WebGPU baseline limits used by default bind-group layouts so the same shader
    /// topology stays compatible with `wasm32` WebGPU exports.
    pub const WEB_BASELINE_STORAGE_BUFFERS: u32 = 8;
    pub const WEB_BASELINE_SAMPLED_TEXTURES: u32 = 16;
    pub const MAX_UNIFORM_PARAMS_BYTES: usize = 65_536;
}

/// Errors of the graphics card nobody caught stop the program, as `wgpu` has it; a card without memory left is told as such. Two games open on a
/// card of 8 GB stopped on "Buffer with 'tp-water-instances' label is invalid": the buffer that could not be made, met later.
fn tell_a_full_card(device: &Arc<wgpu::Device>) {
    // (not kept by its own handler)
    let held = Arc::downgrade(device);
    device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
        let text = e.to_string();
        let out = matches!(e, wgpu::Error::OutOfMemory { .. }) || text.contains("emory left") || text.contains("ut of memory");
        let used = held.upgrade().and_then(|d| d.generate_allocator_report()).map_or(String::new(), |r| format!(" This program holds {} MB of it.", r.total_allocated_bytes >> 20));
        if out {
            panic!("The graphics card has no memory left.{used} Close the other programs that use it (another window of this game, a browser), or lower the view distance.\n{text}");
        }
        if text.contains("is invalid") {
            panic!("The graphics card refused something it was given: most often a buffer or an image that could not be made, for want of memory.{used}\n{text}");
        }
        panic!("wgpu error: {text}");
    }));
}

/// Core `wgpu` context shared by both headless (`tp-bench gpu` / `gen-parity`) and windowed (`tp-app`) paths. A clone is the same card.
#[derive(Clone)]
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub caps: GpuCapabilities,
}

impl GpuContext {
    /// Create a headless GPU context without any OS window (for automated benchmarks & parity tests).
    pub fn new_headless() -> Result<Self, RenderError> {
        // (without OpenGL, asked for along with the others by default: its driver opens windows of its own, and four tests that asked at once waited for one another for good)
        let asked = wgpu::InstanceDescriptor { backends: wgpu::Backends::PRIMARY, ..wgpu::InstanceDescriptor::new_without_display_handle() };
        pollster::block_on(Self::from_instance(wgpu::Instance::new(asked), None))
    }

    /// The context of a test that draws: `None` where the tests are run without a graphics card and say so (`TP_GPU_TESTS=off`, the machines of the
    /// CI: none, or one a processor plays). Without that word a card is wanted: a test that cannot have it fails, it is not skipped unseen.
    pub fn for_tests() -> Option<Self> {
        if std::env::var("TP_GPU_TESTS").is_ok_and(|v| v == "off") {
            eprintln!("TP_GPU_TESTS=off: skipped");
            return None;
        }
        Some(Self::new_headless().expect("a graphics card (TP_GPU_TESTS=off: without the tests that draw)"))
    }

    /// Create a GPU context compatible with an existing window surface (used by `tp-app`).
    pub fn new_with_surface<'a>(
        instance: wgpu::Instance,
        compatible_surface: &wgpu::Surface<'a>,
    ) -> Result<Self, RenderError> {
        pollster::block_on(Self::from_instance(instance, Some(compatible_surface)))
    }

    async fn from_instance<'a>(
        instance: wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'a>>,
    ) -> Result<Self, RenderError> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface,
                force_fallback_adapter: false,
            })
            .await
            .map_err(|_| RenderError::NoAdapter)?;

        let info = adapter.get_info();
        let supported = adapter.features();
        let adapter_limits = adapter.limits();

        let mut required_features = wgpu::Features::empty();
        let timestamp_query = supported.contains(wgpu::Features::TIMESTAMP_QUERY);
        if timestamp_query {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let float32_filterable = supported.contains(wgpu::Features::FLOAT32_FILTERABLE);
        if float32_filterable {
            required_features |= wgpu::Features::FLOAT32_FILTERABLE;
        }
        // (the programs kept from a launch to the next, `programs`)
        required_features |= supported & wgpu::Features::PIPELINE_CACHE;
        let subgroup = supported.contains(wgpu::Features::SUBGROUP);
        let texture_binding_array = supported.contains(wgpu::Features::TEXTURE_BINDING_ARRAY);

        // Request adapter limits bounded safely so buffers (like large brick atlases) work on desktop
        // while staying within what the hardware supports.
        let mut limits = wgpu::Limits::default();
        // (a storage buffer as large as the device allows, as the oracle asks its own `maxStorageBufferBindingSize`: the atlas's
        // bricks grow into it by doubling, only as they need; capped at 768 MB, the bricks of `test-river` looked around at LOD 0.5
        // and 12 m stopped at 512 MB, their next doubling refused, 2 047 MB on an RTX 2070 with 8 GB)
        limits.max_buffer_size = adapter_limits.max_buffer_size.min(4 * 1024 * 1024 * 1024);
        limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        limits.max_storage_buffers_per_shader_stage = adapter_limits
            .max_storage_buffers_per_shader_stage
            .min(16);
        limits.max_sampled_textures_per_shader_stage = adapter_limits
            .max_sampled_textures_per_shader_stage
            .min(32);
        limits.max_uniform_buffer_binding_size = adapter_limits
            .max_uniform_buffer_binding_size
            .min(65_536);
        limits.max_compute_workgroup_storage_size = adapter_limits
            .max_compute_workgroup_storage_size
            .min(32_768);
        limits.max_compute_invocations_per_workgroup = adapter_limits
            .max_compute_invocations_per_workgroup
            .min(256);
        limits.max_texture_array_layers = adapter_limits.max_texture_array_layers.min(2048);
        limits.max_texture_dimension_2d = adapter_limits.max_texture_dimension_2d.min(8192);
        limits.max_texture_dimension_3d = adapter_limits.max_texture_dimension_3d.min(512);

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("toopetit-rs-device"),
                required_features,
                required_limits: limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await?;

        let device = Arc::new(device);
        tell_a_full_card(&device);

        let timestamp_period_ns = queue.get_timestamp_period();
        let dev_limits = device.limits();
        let caps = GpuCapabilities {
            adapter_name: info.name,
            backend: info.backend,
            driver: info.driver,
            driver_info: info.driver_info,
            timestamp_query,
            timestamp_period_ns,
            subgroup,
            texture_binding_array,
            float32_filterable,
            max_storage_buffers_per_stage: dev_limits.max_storage_buffers_per_shader_stage,
            max_sampled_textures_per_stage: dev_limits.max_sampled_textures_per_shader_stage,
            max_uniform_buffer_binding_size: dev_limits.max_uniform_buffer_binding_size,
            max_storage_buffer_binding_size: dev_limits.max_storage_buffer_binding_size,
            max_buffer_size: dev_limits.max_buffer_size,
        };

        Ok(Self {
            instance,
            adapter,
            device,
            queue: Arc::new(queue),
            caps,
        })
    }

    /// Synchronously read back `byte_len` bytes from a `COPY_SRC` GPU buffer.
    pub fn read_buffer_sync(
        &self,
        src: &wgpu::Buffer,
        offset: u64,
        byte_len: u64,
    ) -> Result<Vec<u8>, RenderError> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read-buffer-staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("read-buffer-copy"),
            });
        enc.copy_buffer_to_buffer(src, offset, &staging, 0, byte_len);
        self.queue.submit(Some(enc.finish()));
        self.map_and_read(&staging, byte_len)
    }

    /// Map a `MAP_READ` staging buffer, poll the device, copy out its bytes, and unmap.
    pub fn map_and_read(
        &self,
        staging: &wgpu::Buffer,
        byte_len: u64,
    ) -> Result<Vec<u8>, RenderError> {
        let slice = staging.slice(0..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .map_err(|e| RenderError::BufferMap(e.to_string()))?
            .map_err(|e| RenderError::BufferMap(format!("{e:?}")))?;
        let data = slice.get_mapped_range().to_vec();
        staging.unmap();
        Ok(data)
    }
}

/// Offscreen `rgba8unorm` render target supporting headless PNG capture for `tp-bench gpu`.
pub struct OffscreenTarget {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

impl OffscreenTarget {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self::with_format(device, width, height, wgpu::TextureFormat::Rgba8Unorm)
    }

    /// A target of `format` (`Rgba8Unorm` or `Bgra8Unorm`: a window's surface format, the renderer's last pass built for it).
    pub fn with_format(device: &wgpu::Device, width: u32, height: u32, format: wgpu::TextureFormat) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen-target"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            width: width.max(1),
            height: height.max(1),
            format,
            texture,
            view,
        }
    }

    /// Read back tightly packed RGBA8 pixels (`width * height * 4` bytes).
    pub fn read_rgba8(&self, ctx: &GpuContext) -> Result<Vec<u8>, RenderError> {
        let bytes_per_pixel = 4u32;
        let unpadded_bpr = self.width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let buf_size = (padded_bpr as u64) * (self.height as u64);

        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen-readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("offscreen-copy"),
            });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue.submit(Some(enc.finish()));
        let raw = ctx.map_and_read(&staging, buf_size)?;
        let mut out = Vec::with_capacity((unpadded_bpr * self.height) as usize);
        for row in 0..self.height as usize {
            let start = row * padded_bpr as usize;
            out.extend_from_slice(&raw[start..start + unpadded_bpr as usize]);
        }
        Ok(out)
    }

    /// Save the rendered RGBA8 image to disk as a PNG file.
    pub fn save_png(&self, ctx: &GpuContext, path: &std::path::Path) -> Result<(), RenderError> {
        let mut pixels = self.read_rgba8(ctx)?;
        // (a BGRA target's pixels as RGBA)
        if matches!(self.format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb) {
            for p in pixels.chunks_exact_mut(4) {
                p.swap(0, 2);
            }
        }
        write_png(path, self.width, self.height, &pixels)
    }
}

/// Tightly packed RGBA8 pixels written as a PNG file, its folder made.
pub fn write_png(path: &std::path::Path, width: u32, height: u32, pixels: &[u8]) -> Result<(), RenderError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::File::create(path)?;
    let w = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| RenderError::Png(e.to_string()))?;
    writer.write_image_data(pixels).map_err(|e| RenderError::Png(e.to_string()))?;
    Ok(())
}
