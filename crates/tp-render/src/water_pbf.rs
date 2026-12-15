//! Native `wgpu 29` Position-Based Fluids (PBF) compute solver (`src/engine/physics/gpu/water-pbf.ts`).
//!
//! Implements [`tp_physics::WaterGpuBackend`] using 12 compute pipelines over `shaders/water_pbf.wgsl`
//! (1 uniform + 9 storage buffers; requires `max_storage_buffers_per_shader_stage >= 9`).
//!
//! Dispatches are strictly asynchronous: [`WaterPbfGpu::launch`] encodes, submits, and starts
//! `map_async` on the staging readback buffer without blocking; [`WaterPbfGpu::poll_result`] polls
//! `device.poll(PollType::Poll)` non-blockingly and unpacks the result once ready.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use tp_physics::{WaterGpuBackend, WaterStepArgs, WaterStepResult};

use crate::programs::Programs;
use crate::context::GpuContext;

const GRID_SIZE: u32 = 8192;
const WATER_PBF_WGSL: &str = include_str!("../../../shaders/water_pbf.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WaterPbfParams {
    count: u32,
    iterations: u32,
    h: f32,
    h2: f32,
    rho0: f32,
    dt: f32,
    gravity: f32,
    viscosity: f32,
    collider_count: u32,
    radius: f32,
    tree_count: u32,
    sleep: f32,
    cohesion: f32,
    static_friction: f32,
    kinetic_friction: f32,
    _pad: f32,
}

struct PbfBuffers {
    params: wgpu::Buffer,
    pos: wgpu::Buffer,
    vel: wgpu::Buffer,
    _pred: wgpu::Buffer,
    _lambda: wgpu::Buffer,
    _grid: wgpu::Buffer,
    _next: wgpu::Buffer,
    _correction: wgpu::Buffer,
    boxes: wgpu::Buffer,
    impulse: wgpu::Buffer,
    readback: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct PendingReadback {
    count: usize,
    ready: Arc<AtomicBool>,
    status: Arc<Mutex<Option<Result<(), String>>>>,
}

/// Native GPU PBF compute solver (`water-pbf.ts:WaterPbfGpu`).
pub struct WaterPbfGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    ready: bool,
    layout: wgpu::BindGroupLayout,
    clear_impulse: wgpu::ComputePipeline,
    clear_grid: wgpu::ComputePipeline,
    predict: wgpu::ComputePipeline,
    collide_friction: wgpu::ComputePipeline,
    insert: wgpu::ComputePipeline,
    compute_lambda: wgpu::ComputePipeline,
    apply_delta: wgpu::ComputePipeline,
    commit_delta: wgpu::ComputePipeline,
    collide: wgpu::ComputePipeline,
    finalize: wgpu::ComputePipeline,
    viscosity_pass: wgpu::ComputePipeline,
    commit_velocity: wgpu::ComputePipeline,
    bufs: Option<PbfBuffers>,
    cap: usize,
    box_cap: usize,
    pending: Option<PendingReadback>,
}

impl WaterPbfGpu {
    /// Create the GPU PBF compute pipelines on `ctx`.
    /// Returns `None` if the device supports fewer than 9 storage buffers per shader stage.
    pub fn new(ctx: &GpuContext) -> Option<Self> {
        if ctx.caps.max_storage_buffers_per_stage < 9 {
            return None;
        }
        let device = Arc::clone(&ctx.device);
        let queue = Arc::clone(&ctx.queue);

        let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..10u32)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: false }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water-pbf-bgl"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water-pbf-pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water-pbf-shader"),
            source: wgpu::ShaderSource::Wgsl(WATER_PBF_WGSL.into()),
        });
        let mk = |entry: &str| {
            device.compute_program(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        Some(Self {
            clear_impulse: mk("clearImpulse"),
            clear_grid: mk("clearGrid"),
            predict: mk("predict"),
            collide_friction: mk("collideFriction"),
            insert: mk("insert"),
            compute_lambda: mk("computeLambda"),
            apply_delta: mk("applyDelta"),
            commit_delta: mk("commitDelta"),
            collide: mk("collide"),
            finalize: mk("finalize"),
            viscosity_pass: mk("viscosityPass"),
            commit_velocity: mk("commitVelocity"),
            device,
            queue,
            ready: true,
            layout,
            bufs: None,
            cap: 0,
            box_cap: 0,
            pending: None,
        })
    }

    fn ensure(&mut self, count: usize, collider_count: usize) {
        if self.bufs.is_some() && self.cap >= count && self.box_cap >= collider_count {
            return;
        }
        self.bufs = None;
        let cap = count.max(64).next_power_of_two();
        let box_cap = collider_count.max(16).next_power_of_two();
        let mk = |label: &str, size: usize, usage: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (size.max(16)) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let params = mk("pbf-params", 64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let pos = mk("pbf-pos", cap * 16, storage);
        let vel = mk("pbf-vel", cap * 16, storage);
        let pred = mk("pbf-pred", cap * 16, storage);
        let lambda = mk("pbf-lambda", cap * 4, storage);
        let grid = mk(
            "pbf-grid",
            (GRID_SIZE as usize) * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let next = mk(
            "pbf-next",
            cap * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let correction = mk("pbf-correction", cap * 16, storage);
        let boxes = mk("pbf-boxes", (box_cap * 3).saturating_sub(1).max(1) * 48, storage);
        let impulse = mk("pbf-impulse", cap * 16, storage);
        let readback = mk(
            "pbf-readback",
            cap * 48,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water-pbf-bg"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pos.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: vel.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: pred.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: lambda.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: grid.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: next.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: correction.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: boxes.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: impulse.as_entire_binding() },
            ],
        });
        self.bufs = Some(PbfBuffers {
            params,
            pos,
            vel,
            _pred: pred,
            _lambda: lambda,
            _grid: grid,
            _next: next,
            _correction: correction,
            boxes,
            impulse,
            readback,
            bind_group,
        });
        self.cap = cap;
        self.box_cap = box_cap;
    }

    /// Synchronous convenience helper for unit/GPU validation tests (matching `gpu.html`).
    pub fn step_blocking(&mut self, args: WaterStepArgs) -> Result<WaterStepResult, String> {
        self.launch(args)?;
        self.wait_result().unwrap_or_else(|| Err("no in-flight PBF batch".into()))
    }
}

impl WaterGpuBackend for WaterPbfGpu {
    fn is_ready(&self) -> bool {
        self.ready
    }

    fn launch(&mut self, args: WaterStepArgs) -> Result<(), String> {
        if !self.ready {
            return Err("WaterPbfGpu not ready".into());
        }
        if self.pending.is_some() {
            return Err("WaterPbfGpu batch already in flight".into());
        }
        let count = args.positions.len() / 3;
        if count == 0 {
            let ready = Arc::new(AtomicBool::new(true));
            let status = Arc::new(Mutex::new(Some(Ok(()))));
            self.pending = Some(PendingReadback { count: 0, ready, status });
            return Ok(());
        }
        let collider_count = args.box_count as usize;
        let total_box_slots = args.colliders.len() / 12;
        let tree_count = total_box_slots.saturating_sub(collider_count) as u32;
        self.ensure(count, collider_count);

        let mut pos4 = vec![0.0f32; count * 4];
        let mut vel4 = vec![0.0f32; count * 4];
        for i in 0..count {
            pos4[i * 4] = args.positions[i * 3];
            pos4[i * 4 + 1] = args.positions[i * 3 + 1];
            pos4[i * 4 + 2] = args.positions[i * 3 + 2];
            vel4[i * 4] = args.velocities[i * 3];
            vel4[i * 4 + 1] = args.velocities[i * 3 + 1];
            vel4[i * 4 + 2] = args.velocities[i * 3 + 2];
            vel4[i * 4 + 3] = args.calm.get(i).copied().unwrap_or(1.0);
        }

        let substeps = args.substeps.max(1);
        let safe_dt = (args.dt / substeps as f32).max(1e-4);
        let params = WaterPbfParams {
            count: count as u32,
            iterations: args.iterations,
            h: args.h,
            h2: args.h * args.h,
            rho0: args.rho0,
            dt: safe_dt,
            gravity: 9.81,
            viscosity: args.viscosity,
            collider_count: collider_count as u32,
            radius: args.radius,
            tree_count,
            sleep: args.sleep,
            cohesion: args.cohesion,
            static_friction: args.static_friction,
            kinetic_friction: args.kinetic_friction,
            _pad: 0.0,
        };

        let bufs = self.bufs.as_ref().unwrap();
        if collider_count > 0 && !args.colliders.is_empty() {
            self.queue.write_buffer(&bufs.boxes, 0, bytemuck::cast_slice(&args.colliders));
        }
        self.queue.write_buffer(&bufs.params, 0, bytemuck::bytes_of(&params));
        self.queue.write_buffer(&bufs.pos, 0, bytemuck::cast_slice(&pos4));
        self.queue.write_buffer(&bufs.vel, 0, bytemuck::cast_slice(&vel4));

        let groups = (count as u32).div_ceil(64);
        let grid_groups = GRID_SIZE.div_ceil(64);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("water-pbf-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("water-pbf-pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bufs.bind_group, &[]);
            pass.set_pipeline(&self.clear_impulse);
            pass.dispatch_workgroups(groups, 1, 1);

            for _ in 0..substeps {
                pass.set_pipeline(&self.clear_grid);
                pass.dispatch_workgroups(grid_groups, 1, 1);
                pass.set_pipeline(&self.predict);
                pass.dispatch_workgroups(groups, 1, 1);
                pass.set_pipeline(&self.collide_friction);
                pass.dispatch_workgroups(groups, 1, 1);
                pass.set_pipeline(&self.insert);
                pass.dispatch_workgroups(groups, 1, 1);

                for it in 0..args.iterations {
                    pass.set_pipeline(&self.compute_lambda);
                    pass.dispatch_workgroups(groups, 1, 1);
                    pass.set_pipeline(&self.apply_delta);
                    pass.dispatch_workgroups(groups, 1, 1);
                    pass.set_pipeline(&self.commit_delta);
                    pass.dispatch_workgroups(groups, 1, 1);
                    pass.set_pipeline(&self.collide);
                    pass.dispatch_workgroups(groups, 1, 1);
                    if it + 1 < args.iterations {
                        pass.set_pipeline(&self.clear_grid);
                        pass.dispatch_workgroups(grid_groups, 1, 1);
                        pass.set_pipeline(&self.insert);
                        pass.dispatch_workgroups(groups, 1, 1);
                    }
                }

                pass.set_pipeline(&self.finalize);
                pass.dispatch_workgroups(groups, 1, 1);
                pass.set_pipeline(&self.clear_grid);
                pass.dispatch_workgroups(grid_groups, 1, 1);
                pass.set_pipeline(&self.insert);
                pass.dispatch_workgroups(groups, 1, 1);
                pass.set_pipeline(&self.viscosity_pass);
                pass.dispatch_workgroups(groups, 1, 1);
                pass.set_pipeline(&self.commit_velocity);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }

        let block_bytes = (count * 16) as u64;
        enc.copy_buffer_to_buffer(&bufs.pos, 0, &bufs.readback, 0, block_bytes);
        enc.copy_buffer_to_buffer(&bufs.vel, 0, &bufs.readback, block_bytes, block_bytes);
        enc.copy_buffer_to_buffer(&bufs.impulse, 0, &bufs.readback, block_bytes * 2, block_bytes);
        self.queue.submit(std::iter::once(enc.finish()));

        let ready = Arc::new(AtomicBool::new(false));
        let status: Arc<Mutex<Option<Result<(), String>>>> = Arc::new(Mutex::new(None));
        let r2 = Arc::clone(&ready);
        let s2 = Arc::clone(&status);
        bufs.readback.slice(0..block_bytes * 3).map_async(wgpu::MapMode::Read, move |res| {
            if let Ok(mut guard) = s2.lock() {
                *guard = Some(res.map_err(|e| format!("map_async failed: {e}")));
            }
            r2.store(true, Ordering::Release);
        });
        // Non-blocking kick so drivers begin servicing the submission immediately.
        let _ = self.device.poll(wgpu::PollType::Poll);

        self.pending = Some(PendingReadback { count, ready, status });
        Ok(())
    }

    fn poll_result(&mut self) -> Option<Result<WaterStepResult, String>> {
        let _ = self.device.poll(wgpu::PollType::Poll);
        let is_ready = self.pending.as_ref()?.ready.load(Ordering::Acquire);
        if !is_ready {
            return None;
        }
        let pending = self.pending.take().unwrap();
        if pending.count == 0 {
            return Some(Ok(WaterStepResult {
                positions: Vec::new(),
                velocities: Vec::new(),
                calm: Vec::new(),
                impulses: Vec::new(),
                contacts: Vec::new(),
            }));
        }
        let status = pending
            .status
            .lock()
            .ok()
            .and_then(|mut g| g.take())
            .unwrap_or_else(|| Err("readback status missing".into()));
        let Some(bufs) = self.bufs.as_ref() else {
            return Some(Err("PBF buffers destroyed".into()));
        };
        if let Err(e) = status {
            return Some(Err(e));
        }

        let count = pending.count;
        let block_bytes = (count * 16) as u64;
        let mapped = bufs.readback.slice(0..block_bytes * 3).get_mapped_range();
        let floats: &[f32] = bytemuck::cast_slice(&mapped);
        let out_pos = &floats[0..count * 4];
        let out_vel = &floats[count * 4..count * 8];
        let impulses = floats[count * 8..count * 12].to_vec();

        let mut positions = Vec::with_capacity(count * 3);
        let mut velocities = Vec::with_capacity(count * 3);
        let mut calm = Vec::with_capacity(count);
        let mut contacts = Vec::with_capacity(count);
        for i in 0..count {
            positions.push(out_pos[i * 4]);
            positions.push(out_pos[i * 4 + 1]);
            positions.push(out_pos[i * 4 + 2]);
            velocities.push(out_vel[i * 4]);
            velocities.push(out_vel[i * 4 + 1]);
            velocities.push(out_vel[i * 4 + 2]);
            calm.push(out_vel[i * 4 + 3]);
            contacts.push(out_pos[i * 4 + 3].max(0.0) as u32);
        }
        drop(mapped);
        bufs.readback.unmap();

        Some(Ok(WaterStepResult { positions, velocities, calm, impulses, contacts }))
    }

    fn wait_result(&mut self) -> Option<Result<WaterStepResult, String>> {
        if self.pending.is_none() {
            return None;
        }
        if !self.pending.as_ref().unwrap().ready.load(Ordering::Acquire) {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
        self.poll_result()
    }

    fn destroy(&mut self) {
        self.pending = None;
        self.bufs = None;
        self.cap = 0;
        self.box_cap = 0;
    }
}
