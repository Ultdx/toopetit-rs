//! Position-Based Fluids (PBF) particle water host controller (`src/engine/physics/water.ts` +
//! `src/engine/rendering/particle-volumes.ts`).
//!
//! 100% GPU-free and `wasm32`-clean: talks to the GPU solver through the [`WaterGpuBackend`] trait
//! (implemented in `tp-render::water_pbf::WaterPbfGpu`).
//!
//! Key invariants from oracle `AGENTS.md`:
//! - Asynchronous 1/30 s batches (4 substeps, 6 pressure iterations): the solid step never blocks
//!   on GPU readback unless `blocking == true` (tests only).
//! - Collides with the exact 1 cm union of nearby objects (`FluidBox`es filtered by a 16 cm
//!   [`CellGrid`]), packed into a stackless BVH (`pack_colliders_bvh`).
//! - Wall impulses summed per particle become a smoothed persistent force/torque (`LOAD_SMOOTHING = 0.35`)
//!   via `reset_forces(false)` / `add_force(..., false)` so a steady resting liquid never wakes a
//!   sleeping container (e.g. `lab`'s porcelain vase).
//! - Particles sleep on smoothed velocity (`calm` / `vel.w`); cohesion is a fraction of negative
//!   pressure; Coulomb friction applies on supporting surfaces only.
//! - [`ParticleWater::render_volumes`] produces 64-voxel-aligned density iso-surface clusters
//!   (`density_volumes`, `CLUSTER = 64`), never one volume spanning all particles.

use glam::{DQuat, DVec3, IVec3};
use rapier3d::prelude::{RigidBodyHandle, RigidBodySet, Vector};
use rustc_hash::FxHashMap;
use tp_math::{CellGrid, hypot2};
use tp_voxel::SparseVolume;
use web_time::Instant;

use crate::floating_origin::FloatingOrigin;

/// Fluid batch time step (1/30 s, `water.ts:STEP`).
pub const WATER_STEP_DT: f64 = 1.0 / 30.0;
/// Spatial culling grid cell size (16 cm, `water.ts:CELL`).
pub const WATER_CELL_M: f64 = 0.16;
/// Low-pass smoothing factor for fluid reaction loads on rigid containers (`water.ts:LOAD_SMOOTHING`).
pub const WATER_LOAD_SMOOTHING: f64 = 0.35;
/// World voxel cluster alignment for rendered fluid iso-surface volumes (`particle-volumes.ts:CLUSTER`).
pub const WATER_CLUSTER_VOXELS: i32 = 64;
/// Default PBF rest density (`water-pbf.ts:rho0`).
pub const WATER_DEFAULT_RHO0: f32 = 5.15625;

/// One liquid particle in world metres (`water.ts:WaterParticle`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterParticle {
    pub p: [f64; 3],
    pub v: [f64; 3],
    /// Smoothed speed (m/s) carried across GPU batches (`vel.w`, starts at 1.0).
    pub calm: f64,
}

impl WaterParticle {
    #[inline]
    pub fn new(p: [f64; 3], v: [f64; 3]) -> Self {
        Self { p, v, calm: 1.0 }
    }
}

/// An oriented solid collider box seen by the PBF fluid (`water.ts:FluidBox`).
#[derive(Debug, Clone, Copy)]
pub struct FluidBox {
    /// Box center in world metres.
    pub center: [f64; 3],
    /// Box half extents in local metres.
    pub half: [f64; 3],
    /// Orientation quaternion `[x, y, z, w]`.
    pub rotation: [f64; 4],
    /// World-space AABB half extent around `center`.
    pub extent: [f64; 3],
    /// World-space AABB min (`center - extent`).
    pub lo: [f64; 3],
    /// World-space AABB max (`center + extent`).
    pub hi: [f64; 3],
    /// Owning Rapier rigid body handle (`None` for static matter without a body, e.g. terrain).
    pub body: Option<RigidBodyHandle>,
}

impl FluidBox {
    /// Construct a [`FluidBox`] computing exact world AABB `extent`, `lo`, `hi` from `center`, `half`, `rotation`.
    pub fn from_obb(
        center: [f64; 3],
        half: [f64; 3],
        rotation: [f64; 4],
        body: Option<RigidBodyHandle>,
    ) -> Self {
        let q = DQuat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]);
        let inv = q.conjugate();
        let rx = inv * DVec3::X;
        let ry = inv * DVec3::Y;
        let rz = inv * DVec3::Z;
        let extent = [
            rx.x.abs() * half[0] + rx.y.abs() * half[1] + rx.z.abs() * half[2],
            ry.x.abs() * half[0] + ry.y.abs() * half[1] + ry.z.abs() * half[2],
            rz.x.abs() * half[0] + rz.y.abs() * half[1] + rz.z.abs() * half[2],
        ];
        let lo = [center[0] - extent[0], center[1] - extent[1], center[2] - extent[2]];
        let hi = [center[0] + extent[0], center[1] + extent[1], center[2] + extent[2]];
        Self { center, half, rotation, extent, lo, hi, body }
    }
}

/// GPU PBF step inputs (`water-pbf.ts:WaterStepArgs`).
#[derive(Debug, Clone)]
pub struct WaterStepArgs {
    /// Particle positions relative to batch origin (`count * 3` floats).
    pub positions: Vec<f32>,
    /// Particle velocities (`count * 3` floats).
    pub velocities: Vec<f32>,
    /// Smoothed calm speeds carried from previous batch (`count` floats).
    pub calm: Vec<f32>,
    pub dt: f32,
    pub h: f32,
    pub rho0: f32,
    pub viscosity: f32,
    pub iterations: u32,
    pub substeps: u32,
    pub radius: f32,
    pub sleep: f32,
    pub cohesion: f32,
    pub static_friction: f32,
    pub kinetic_friction: f32,
    /// Packed `box_count` OBBs (12 floats each) followed by `tree_count` stackless BVH nodes (12 floats each).
    pub colliders: Vec<f32>,
    pub box_count: u32,
}

/// GPU PBF step outputs (`water-pbf.ts:WaterStepResult`).
#[derive(Debug, Clone)]
pub struct WaterStepResult {
    /// Updated positions relative to batch origin (`count * 3` floats).
    pub positions: Vec<f32>,
    /// Updated velocities (`count * 3` floats).
    pub velocities: Vec<f32>,
    /// Updated smoothed calm speeds (`count` floats).
    pub calm: Vec<f32>,
    /// Accumulated wall velocity impulse `(ix, iy, iz, box_index_plus_1)` (`count * 4` floats).
    pub impulses: Vec<f32>,
    /// Last box contact index + 1 per particle (`count` u32s).
    pub contacts: Vec<u32>,
}

/// Asynchronous GPU compute backend interface for [`ParticleWater`] (`water.ts:WaterPhysics.gpu.water`).
///
/// Implemented in `tp-render::water_pbf::WaterPbfGpu` so `tp-physics` stays 100% GPU-free and
/// `wasm32`-compilable.
pub trait WaterGpuBackend: Send {
    /// Whether the GPU compute pipelines are initialized and the device meets limits (`>= 9` storage buffers).
    fn is_ready(&self) -> bool;

    /// Upload inputs, encode & submit the PBF compute pass, and initiate an asynchronous readback.
    /// Must return immediately without waiting for the GPU.
    fn launch(&mut self, args: WaterStepArgs) -> Result<(), String>;

    /// Non-blocking poll: returns `Some(result)` once the in-flight GPU readback has completed.
    fn poll_result(&mut self) -> Option<Result<WaterStepResult, String>>;

    /// Blocking wait for the in-flight GPU batch (used only when `ParticleWater::blocking` is true or
    /// in deterministic tests / snapshots via `settled()`).
    fn wait_result(&mut self) -> Option<Result<WaterStepResult, String>>;

    /// Release GPU buffers on world reset.
    fn destroy(&mut self) {}
}

/// Persistent smoothed fluid load applied to a dynamic container body (`water.ts:Load`).
#[derive(Debug, Clone, Copy, Default)]
pub struct WaterLoad {
    pub force: [f64; 3],
    pub torque: [f64; 3],
    /// Baseline resting force recorded when the body fell asleep; wakes only on genuine load change.
    pub rest: Option<[f64; 3]>,
}

/// Timing breakdown of the last completed PBF batch (`water.ts:timings`).
#[derive(Debug, Clone, Copy, Default)]
pub struct WaterTimings {
    pub gpu_ms: f64,
    pub contacts_ms: f64,
    pub box_count: usize,
}

/// One 64-voxel-aligned liquid iso-surface cluster volume (`particle-volumes.ts:ClusterVolume`).
#[derive(Clone)]
pub struct ClusterVolume {
    pub key: String,
    pub position: [f64; 3],
    pub dims: [i32; 3],
    pub volume: SparseVolume,
    pub count: usize,
    pub mass: f64,
}

struct InFlightBatch {
    handles: Vec<Option<RigidBodyHandle>>,
    ref_origin: [f64; 3],
    count: usize,
    started: Instant,
    encoded: Instant,
    box_count: usize,
}

/// Host controller for asynchronous GPU PBF particle water (`src/engine/physics/water.ts:Water`).
pub struct ParticleWater {
    pub spacing: f64,
    pub radius: f64,
    pub viscosity: f64,
    pub iterations: u32,
    pub substeps: u32,
    pub sleep: f64,
    pub cohesion: f64,
    pub static_friction: f64,
    pub kinetic_friction: f64,
    pub rho0: f32,
    pub particles: Vec<WaterParticle>,
    pub accumulator: f64,
    /// Far from focus: liquid pauses (`water.ts:frozen`).
    pub frozen: bool,
    /// Tests set this true to wait for each batch to finish inside `step`.
    pub blocking: bool,
    /// Last launched batch's expanded world AABB (`[lo, hi]`).
    pub bounds: Option<([f64; 3], [f64; 3])>,
    /// Active persistent smoothed loads per dynamic rigid body handle.
    pub loads: FxHashMap<RigidBodyHandle, WaterLoad>,
    /// Incremented whenever any particle moves by more than `2e-4 m` or is culled.
    pub revision: u64,
    pub timings: WaterTimings,
    in_flight: Option<InFlightBatch>,
}

impl Default for ParticleWater {
    fn default() -> Self {
        Self::new()
    }
}

impl ParticleWater {
    pub fn new() -> Self {
        let spacing = 0.02;
        Self {
            spacing,
            radius: spacing * 0.45,
            viscosity: 0.05,
            iterations: 6,
            substeps: 4,
            sleep: 0.04,
            cohesion: 0.1,
            static_friction: 0.5,
            kinetic_friction: 0.3,
            rho0: WATER_DEFAULT_RHO0,
            particles: Vec::new(),
            accumulator: 0.0,
            frozen: false,
            blocking: false,
            bounds: None,
            loads: FxHashMap::default(),
            revision: 0,
            timings: WaterTimings::default(),
            in_flight: None,
        }
    }

    #[inline]
    pub fn has_in_flight(&self) -> bool {
        self.in_flight.is_some()
    }

    /// Populate particles on the `spacing` lattice inside local box `[lo, hi)` of an object at
    /// `(host_pos, host_rot)`, optionally masked by a vertical cylinder `(center_xz, radius)`
    /// (`water.ts:130-141`).
    pub fn add_fill(
        &mut self,
        host_pos: DVec3,
        host_rot: DQuat,
        lo: [f64; 3],
        hi: [f64; 3],
        cylinder: Option<([f64; 2], f64)>,
    ) {
        let s = self.spacing;
        if !(s > 0.0) {
            return;
        }
        let mut y = lo[1];
        while y < hi[1] {
            let mut z = lo[2];
            while z < hi[2] {
                let mut x = lo[0];
                while x < hi[0] {
                    let ok = match cylinder {
                        Some(([cx, cz], r)) => hypot2(x - cx, z - cz) < r,
                        None => true,
                    };
                    if ok {
                        let w = host_pos + host_rot * DVec3::new(x, y, z);
                        self.particles.push(WaterParticle::new([w.x, w.y, w.z], [0.0; 3]));
                    }
                    x += s;
                }
                z += s;
            }
            y += s;
        }
        if !self.particles.is_empty() {
            self.revision = self.revision.wrapping_add(1);
        }
    }

    /// Mean Y coordinate of all particles (m), or `None` if empty.
    pub fn mean_y(&self) -> Option<f64> {
        if self.particles.is_empty() {
            return None;
        }
        let sum: f64 = self.particles.iter().map(|a| a.p[1]).sum();
        Some(sum / self.particles.len() as f64)
    }

    /// Build the 16 cm [`CellGrid`] of cells occupied or reached during a batch of length `dt`
    /// (`water.ts:190-218`), updating `self.bounds`.
    pub fn build_cell_grid(&mut self, dt: f64) -> (CellGrid, [f64; 3], [f64; 3]) {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for a in &self.particles {
            for j in 0..3 {
                let next = a.p[j] + a.v[j] * dt - if j == 1 { 9.81 * dt * dt } else { 0.0 };
                low[j] = low[j].min(a.p[j]).min(next);
                high[j] = high[j].max(a.p[j]).max(next);
            }
        }
        let margin = self.radius + 0.006 * 4.0 * 4.0;
        for j in 0..3 {
            low[j] -= margin;
            high[j] += margin;
        }
        self.bounds = Some((low, high));

        let cell_of = |v: f64| (v / WATER_CELL_M).floor() as i32;
        let reach = (margin / WATER_CELL_M).ceil() as i32;
        let grid_lo = IVec3::new(cell_of(low[0]) - reach, cell_of(low[1]) - reach, cell_of(low[2]) - reach);
        let grid_hi = IVec3::new(cell_of(high[0]) + reach, cell_of(high[1]) + reach, cell_of(high[2]) + reach);
        let mut cells = CellGrid::new(grid_lo, grid_hi);
        for a in &self.particles {
            let c0 = [cell_of(a.p[0]), cell_of(a.p[1]), cell_of(a.p[2])];
            let e0 = [
                cell_of(a.p[0] + a.v[0] * dt),
                cell_of(a.p[1] + a.v[1] * dt - 9.81 * dt * dt),
                cell_of(a.p[2] + a.v[2] * dt),
            ];
            cells.mark_cells(
                c0[0].min(e0[0]) - reach,
                c0[1].min(e0[1]) - reach,
                c0[2].min(e0[2]) - reach,
                c0[0].max(e0[0]) + reach,
                c0[1].max(e0[1]) + reach,
                c0[2].max(e0[2]) + reach,
            );
        }
        (cells, low, high)
    }

    /// Advance the asynchronous PBF controller by `dt` (`water.ts:step`).
    ///
    /// - Never blocks when `self.blocking == false`: harvests any ready GPU batch, and launches a
    ///   new 1/30 s batch when none is in flight and `accumulator >= 1/30 s`.
    /// - `gather_boxes` is called only when launching a new batch, receiving the marked 16 cm
    ///   [`CellGrid`] and expanded world region `[lo, hi]`.
    pub fn step<F>(
        &mut self,
        dt: f64,
        kill_y: f64,
        origin: &FloatingOrigin,
        bodies: &mut RigidBodySet,
        gpu: Option<&mut (dyn WaterGpuBackend + '_)>,
        gather_boxes: F,
    ) where
        F: FnOnce(&CellGrid, [f64; 3], [f64; 3], &RigidBodySet) -> Vec<FluidBox>,
    {
        self.accumulator = (self.accumulator + dt).min(2.0 * WATER_STEP_DT);
        let Some(gpu) = gpu else {
            return;
        };

        // 1. Harvest completed batch without blocking.
        if self.in_flight.is_some() {
            if let Some(res) = gpu.poll_result() {
                let job = self.in_flight.take().unwrap();
                self.finish_batch(job, res, kill_y, origin, bodies);
            }
        }

        if self.in_flight.is_some() || self.accumulator + 1e-9 < WATER_STEP_DT {
            return;
        }
        if self.frozen {
            self.accumulator = 0.0;
            return;
        }
        if !gpu.is_ready() || self.particles.is_empty() {
            return;
        }

        // 2. Launch a new 1/30 s batch.
        self.accumulator -= WATER_STEP_DT;
        let started = Instant::now();
        let (cells, low, high) = self.build_cell_grid(WATER_STEP_DT);
        let boxes = gather_boxes(&cells, low, high, bodies);
        let ref_origin = [origin.origin.x, origin.origin.y, origin.origin.z];
        let n = self.particles.len();
        let mut positions = Vec::with_capacity(n * 3);
        let mut velocities = Vec::with_capacity(n * 3);
        let mut calm = Vec::with_capacity(n);
        for a in &self.particles {
            positions.push((a.p[0] - ref_origin[0]) as f32);
            positions.push((a.p[1] - ref_origin[1]) as f32);
            positions.push((a.p[2] - ref_origin[2]) as f32);
            velocities.push(a.v[0] as f32);
            velocities.push(a.v[1] as f32);
            velocities.push(a.v[2] as f32);
            calm.push(a.calm as f32);
        }
        let colliders = pack_colliders_bvh(&boxes, ref_origin);
        let handles: Vec<Option<RigidBodyHandle>> = boxes.iter().map(|b| b.body).collect();
        let box_count = boxes.len();
        let args = WaterStepArgs {
            positions,
            velocities,
            calm,
            dt: WATER_STEP_DT as f32,
            h: (self.spacing * 2.0) as f32,
            rho0: self.rho0,
            viscosity: self.viscosity as f32,
            iterations: self.iterations,
            substeps: self.substeps,
            radius: self.radius as f32,
            sleep: self.sleep as f32,
            cohesion: self.cohesion as f32,
            static_friction: self.static_friction as f32,
            kinetic_friction: self.kinetic_friction as f32,
            colliders,
            box_count: box_count as u32,
        };
        if gpu.launch(args).is_ok() {
            let encoded = Instant::now();
            self.in_flight = Some(InFlightBatch {
                handles,
                ref_origin,
                count: n,
                started,
                encoded,
                box_count,
            });
            if self.blocking {
                self.settled(kill_y, origin, bodies, gpu);
            }
        }
    }

    /// Block until any in-flight GPU batch completes and apply its results (`water.ts:settled`).
    pub fn settled(
        &mut self,
        kill_y: f64,
        origin: &FloatingOrigin,
        bodies: &mut RigidBodySet,
        gpu: &mut (dyn WaterGpuBackend + '_),
    ) {
        if self.in_flight.is_none() {
            return;
        }
        if let Some(res) = gpu.wait_result() {
            let job = self.in_flight.take().unwrap();
            self.finish_batch(job, res, kill_y, origin, bodies);
        }
    }

    fn finish_batch(
        &mut self,
        job: InFlightBatch,
        res: Result<WaterStepResult, String>,
        kill_y: f64,
        origin: &FloatingOrigin,
        bodies: &mut RigidBodySet,
    ) {
        let computed = Instant::now();
        let Ok(result) = res else {
            return;
        };
        let n = job.count.min(self.particles.len()).min(result.positions.len() / 3);
        let mass = self.spacing * self.spacing * self.spacing * 1000.0;
        let mut loads: FxHashMap<RigidBodyHandle, WaterLoad> = FxHashMap::default();
        let mut moved = false;

        for i in 0..n {
            let px = result.positions[i * 3] as f64 + job.ref_origin[0];
            let py = result.positions[i * 3 + 1] as f64 + job.ref_origin[1];
            let pz = result.positions[i * 3 + 2] as f64 + job.ref_origin[2];
            let vx = result.velocities[i * 3] as f64;
            let vy = result.velocities[i * 3 + 1] as f64;
            let vz = result.velocities[i * 3 + 2] as f64;
            if !(px.is_finite()
                && py.is_finite()
                && pz.is_finite()
                && vx.is_finite()
                && vy.is_finite()
                && vz.is_finite())
            {
                continue;
            }
            let a = &mut self.particles[i];
            if !moved
                && (px - a.p[0]).abs() + (py - a.p[1]).abs() + (pz - a.p[2]).abs() > 2e-4
            {
                moved = true;
            }
            a.p = [px, py, pz];
            a.v = [vx, vy, vz];
            a.calm = result.calm[i] as f64;

            let contact = result.impulses[i * 4 + 3];
            if contact < 0.5 {
                continue;
            }
            let box_idx = (contact.round() as usize).saturating_sub(1);
            let Some(Some(handle)) = job.handles.get(box_idx).copied() else {
                continue;
            };
            let Some(rb) = bodies.get(handle) else {
                continue;
            };
            let fx = -(result.impulses[i * 4] as f64) * mass / WATER_STEP_DT;
            let fy = -(result.impulses[i * 4 + 1] as f64) * mass / WATER_STEP_DT;
            let fz = -(result.impulses[i * 4 + 2] as f64) * mass / WATER_STEP_DT;
            let com = origin.rapier_to_world(rb.center_of_mass());
            let rx = px - com.x;
            let ry = py - com.y;
            let rz = pz - com.z;
            let load = loads.entry(handle).or_default();
            load.force[0] += fx;
            load.force[1] += fy;
            load.force[2] += fz;
            load.torque[0] += ry * fz - rz * fy;
            load.torque[1] += rz * fx - rx * fz;
            load.torque[2] += rx * fy - ry * fx;
        }

        // Cull particles that fell out of the world (`water.ts:367-373`).
        if kill_y.is_finite() {
            let before = self.particles.len();
            self.particles.retain(|a| a.p[1] > kill_y);
            if self.particles.len() != before {
                moved = true;
            }
        }
        if moved {
            self.revision = self.revision.wrapping_add(1);
        }
        self.apply_loads(loads, bodies);

        let now = Instant::now();
        self.timings = WaterTimings {
            gpu_ms: (computed - job.encoded).as_secs_f64() * 1000.0,
            contacts_ms: ((job.encoded - job.started) + (now - computed)).as_secs_f64() * 1000.0,
            box_count: job.box_count,
        };
    }

    /// Apply smoothed persistent fluid loads to containers (`water.ts:applyLoads`).
    /// Never wakes a sleeping container unless the load genuinely changes (`> 1 + 0.15 * |rest|`).
    pub fn apply_loads(
        &mut self,
        mut loads: FxHashMap<RigidBodyHandle, WaterLoad>,
        bodies: &mut RigidBodySet,
    ) {
        for &handle in self.loads.keys() {
            loads.entry(handle).or_default();
        }
        let mut next: FxHashMap<RigidBodyHandle, WaterLoad> = FxHashMap::default();
        for (handle, load) in loads {
            let Some(rb) = bodies.get_mut(handle) else {
                continue;
            };
            if !rb.is_dynamic() {
                continue;
            }
            let prev = self.loads.get(&handle).copied().unwrap_or_default();
            let force = [
                prev.force[0] + (load.force[0] - prev.force[0]) * WATER_LOAD_SMOOTHING,
                prev.force[1] + (load.force[1] - prev.force[1]) * WATER_LOAD_SMOOTHING,
                prev.force[2] + (load.force[2] - prev.force[2]) * WATER_LOAD_SMOOTHING,
            ];
            let torque = [
                prev.torque[0] + (load.torque[0] - prev.torque[0]) * WATER_LOAD_SMOOTHING,
                prev.torque[1] + (load.torque[1] - prev.torque[1]) * WATER_LOAD_SMOOTHING,
                prev.torque[2] + (load.torque[2] - prev.torque[2]) * WATER_LOAD_SMOOTHING,
            ];
            rb.reset_forces(false);
            rb.reset_torques(false);
            rb.add_force(Vector::new(force[0] as f32, force[1] as f32, force[2] as f32), false);
            rb.add_torque(Vector::new(torque[0] as f32, torque[1] as f32, torque[2] as f32), false);
            let mut rest = prev.rest;
            if rb.is_sleeping() {
                let r = *rest.get_or_insert(force);
                let df = [force[0] - r[0], force[1] - r[1], force[2] - r[2]];
                let change = (df[0] * df[0] + df[1] * df[1] + df[2] * df[2]).sqrt();
                let r_len = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                if change > 1.0 + 0.15 * r_len {
                    rb.wake_up(true);
                    rest = None;
                }
            } else {
                rest = None;
            }
            let f_len = (force[0] * force[0] + force[1] * force[1] + force[2] * force[2]).sqrt();
            let l_len = (load.force[0] * load.force[0]
                + load.force[1] * load.force[1]
                + load.force[2] * load.force[2])
                .sqrt();
            if f_len > 1e-4 || l_len > 1e-4 {
                next.insert(handle, WaterLoad { force, torque, rest });
            }
        }
        self.loads = next;
    }

    /// Build 64-voxel-aligned density iso-surface cluster volumes (`water.ts:renderVolumes`).
    pub fn render_volumes(&self, water_material: u8) -> Vec<ClusterVolume> {
        let mass_per = self.spacing * self.spacing * self.spacing * 1000.0;
        let mut out = density_volumes(&self.particles, self.spacing, 0.35, water_material);
        for c in &mut out {
            c.mass = c.count as f64 * mass_per;
        }
        out
    }
}

/// Pack oriented [`FluidBox`]es followed by their stackless BVH into a flat `Vec<f32>`
/// (`12` floats per box, then `12` floats per BVH node, matching `water.ts:228-286`).
pub fn pack_colliders_bvh(boxes: &[FluidBox], ref_origin: [f64; 3]) -> Vec<f32> {
    let nb = boxes.len();
    if nb == 0 {
        return Vec::new();
    }
    let tree_nodes = 2 * nb - 1;
    let mut colliders = vec![0.0f32; (nb + tree_nodes) * 12];
    let mut lo = vec![0.0f32; nb * 3];
    let mut hi = vec![0.0f32; nb * 3];

    for (i, b) in boxes.iter().enumerate() {
        let o = i * 12;
        let cx = (b.center[0] - ref_origin[0]) as f32;
        let cy = (b.center[1] - ref_origin[1]) as f32;
        let cz = (b.center[2] - ref_origin[2]) as f32;
        colliders[o] = cx;
        colliders[o + 1] = cy;
        colliders[o + 2] = cz;
        colliders[o + 4] = b.half[0] as f32;
        colliders[o + 5] = b.half[1] as f32;
        colliders[o + 6] = b.half[2] as f32;
        colliders[o + 8] = b.rotation[0] as f32;
        colliders[o + 9] = b.rotation[1] as f32;
        colliders[o + 10] = b.rotation[2] as f32;
        colliders[o + 11] = b.rotation[3] as f32;
        let ex = b.extent[0] as f32;
        let ey = b.extent[1] as f32;
        let ez = b.extent[2] as f32;
        lo[3 * i] = cx - ex;
        lo[3 * i + 1] = cy - ey;
        lo[3 * i + 2] = cz - ez;
        hi[3 * i] = cx + ex;
        hi[3 * i + 1] = cy + ey;
        hi[3 * i + 2] = cz + ez;
    }

    let mut ids: Vec<usize> = (0..nb).collect();
    let mut count = 0usize;
    let base = nb * 12;

    fn build(
        start: usize,
        end: usize,
        ids: &mut [usize],
        lo: &[f32],
        hi: &[f32],
        colliders: &mut [f32],
        base: usize,
        count: &mut usize,
    ) {
        let node = *count;
        *count += 1;
        let (mut x0, mut y0, mut z0) = (f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let (mut x1, mut y1, mut z1) = (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &id in &ids[start..end] {
            let k = 3 * id;
            x0 = x0.min(lo[k]);
            y0 = y0.min(lo[k + 1]);
            z0 = z0.min(lo[k + 2]);
            x1 = x1.max(hi[k]);
            y1 = y1.max(hi[k + 1]);
            z1 = z1.max(hi[k + 2]);
        }
        if end - start > 1 {
            let dx = x1 - x0;
            let dy = y1 - y0;
            let dz = z1 - z0;
            let ax = if dx >= dy && dx >= dz {
                0
            } else if dy >= dz {
                1
            } else {
                2
            };
            let middle = start + ((end - start) >> 1);
            let rel = middle - start;
            ids[start..end].select_nth_unstable_by(rel, |&a, &b| {
                let ka = lo[3 * a + ax] + hi[3 * a + ax];
                let kb = lo[3 * b + ax] + hi[3 * b + ax];
                ka.total_cmp(&kb)
            });
            build(start, middle, ids, lo, hi, colliders, base, count);
            build(middle, end, ids, lo, hi, colliders, base, count);
        }
        let o = base + 12 * node;
        colliders[o] = x0;
        colliders[o + 1] = y0;
        colliders[o + 2] = z0;
        colliders[o + 3] = *count as f32;
        colliders[o + 4] = x1;
        colliders[o + 5] = y1;
        colliders[o + 6] = z1;
        colliders[o + 7] = if end - start == 1 { (ids[start] + 1) as f32 } else { 0.0 };
    }

    build(0, nb, &mut ids, &lo, &hi, &mut colliders, base, &mut count);
    colliders
}

/// Group particles into 64-voxel-aligned clusters and build smooth poly6 density iso-surface
/// [`ClusterVolume`]s (`src/engine/rendering/particle-volumes.ts:densityVolumes`).
pub fn density_volumes(
    particles: &[WaterParticle],
    radius_m: f64,
    threshold: f32,
    material: u8,
) -> Vec<ClusterVolume> {
    if particles.is_empty() || !(radius_m > 0.0) {
        return Vec::new();
    }
    let h = radius_m * 100.0;
    let h2 = h * h;
    let reach = h.ceil() as i32;

    struct Group {
        coords: [i32; 3],
        key: String,
        members: Vec<[f64; 3]>,
        lo: [i32; 3],
        hi: [i32; 3],
    }

    let mut groups: Vec<Group> = Vec::new();
    let mut by_coords: FxHashMap<[i32; 3], usize> = FxHashMap::default();
    for a in particles {
        let vx = a.p[0] * 100.0;
        let vy = a.p[1] * 100.0;
        let vz = a.p[2] * 100.0;
        if !(vx.is_finite() && vy.is_finite() && vz.is_finite()) {
            continue;
        }
        let coords = [
            (vx / WATER_CLUSTER_VOXELS as f64).floor() as i32,
            (vy / WATER_CLUSTER_VOXELS as f64).floor() as i32,
            (vz / WATER_CLUSTER_VOXELS as f64).floor() as i32,
        ];
        let gi = match by_coords.get(&coords) {
            Some(&i) => i,
            None => {
                let i = groups.len();
                by_coords.insert(coords, i);
                groups.push(Group {
                    coords,
                    key: format!("{},{},{}", coords[0], coords[1], coords[2]),
                    members: Vec::new(),
                    lo: [i32::MAX; 3],
                    hi: [i32::MIN; 3],
                });
                i
            }
        };
        let g = &mut groups[gi];
        g.members.push(a.p);
        let fv = [vx.floor() as i32, vy.floor() as i32, vz.floor() as i32];
        for axis in 0..3 {
            g.lo[axis] = g.lo[axis].min(fv[axis] - reach);
            g.hi[axis] = g.hi[axis].max(fv[axis] + reach + 1);
        }
    }

    let mut out = Vec::with_capacity(groups.len());
    let mut sources: Vec<[f64; 3]> = Vec::new();
    for g in &groups {
        let nx = (g.hi[0] - g.lo[0]).max(0) as usize;
        let ny = (g.hi[1] - g.lo[1]).max(0) as usize;
        let nz = (g.hi[2] - g.lo[2]).max(0) as usize;
        if nx == 0 || ny == 0 || nz == 0 {
            continue;
        }
        let mut field = vec![0.0f32; nx * ny * nz];
        sources.clear();
        // Neighbouring clusters contribute near borders: seamless iso-surface across cluster boundaries.
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nb = [g.coords[0] + dx, g.coords[1] + dy, g.coords[2] + dz];
                    if let Some(&ni) = by_coords.get(&nb) {
                        sources.extend_from_slice(&groups[ni].members);
                    }
                }
            }
        }
        for p in &sources {
            let cx = p[0] * 100.0 - g.lo[0] as f64;
            let cy = p[1] * 100.0 - g.lo[1] as f64;
            let cz = p[2] * 100.0 - g.lo[2] as f64;
            let x0 = ((cx - h).floor() as i32).max(0) as usize;
            let x1 = ((cx + h).floor() as i32).min(nx as i32 - 1);
            let y0 = ((cy - h).floor() as i32).max(0) as usize;
            let y1 = ((cy + h).floor() as i32).min(ny as i32 - 1);
            let z0 = ((cz - h).floor() as i32).max(0) as usize;
            let z1 = ((cz + h).floor() as i32).min(nz as i32 - 1);
            if x1 < x0 as i32 || y1 < y0 as i32 || z1 < z0 as i32 {
                continue;
            }
            for z in z0..=(z1 as usize) {
                let dz = z as f64 + 0.5 - cz;
                let dz2 = dz * dz;
                for y in y0..=(y1 as usize) {
                    let dy = y as f64 + 0.5 - cy;
                    let dyz2 = dy * dy + dz2;
                    let base = nx * (y + ny * z);
                    for x in x0..=(x1 as usize) {
                        let dx = x as f64 + 0.5 - cx;
                        let q = 1.0 - (dx * dx + dyz2) / h2;
                        if q > 0.0 {
                            field[base + x] += (q * q * q) as f32;
                        }
                    }
                }
            }
        }
        let dims = [nx as i32, ny as i32, nz as i32];
        let mut volume = SparseVolume::new(IVec3::from_array(dims));
        for z in 0..nz {
            for y in 0..ny {
                let base = nx * (y + ny * z);
                for x in 0..nx {
                    if field[base + x] >= threshold {
                        volume.set(x as i32, y as i32, z as i32, material);
                    }
                }
            }
        }
        if volume.solid_count > 0 {
            out.push(ClusterVolume {
                key: g.key.clone(),
                position: [
                    g.lo[0] as f64 * 0.01,
                    g.lo[1] as f64 * 0.01,
                    g.lo[2] as f64 * 0.01,
                ],
                dims,
                volume,
                count: g.members.len(),
                mass: 0.0,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_volumes_splits_distant_spills_into_64_voxel_clusters() {
        let mut w = ParticleWater::new();
        // Two small pools 3 m apart: must produce 2 separate tight clusters, never one 3 m volume!
        w.add_fill(DVec3::ZERO, DQuat::IDENTITY, [0.05, 0.05, 0.05], [0.15, 0.15, 0.15], None);
        w.add_fill(DVec3::new(3.0, 0.0, 0.0), DQuat::IDENTITY, [0.05, 0.05, 0.05], [0.15, 0.15, 0.15], None);
        let vols = w.render_volumes(10);
        assert_eq!(vols.len(), 2, "two distant pools must form 2 distinct 64-voxel clusters");
        for v in &vols {
            assert!(v.dims[0] < 32 && v.dims[1] < 32 && v.dims[2] < 32, "tight cluster dims {:?}", v.dims);
            assert!(v.volume.solid_count > 0);
        }
    }

    #[test]
    fn pack_colliders_bvh_produces_valid_stackless_tree() {
        let boxes = vec![
            FluidBox::from_obb([0.0, 0.0, 0.0], [0.5, 0.1, 0.5], [0.0, 0.0, 0.0, 1.0], None),
            FluidBox::from_obb([2.0, 0.0, 0.0], [0.2, 0.2, 0.2], [0.0, 0.0, 0.0, 1.0], None),
            FluidBox::from_obb([-2.0, 1.0, 0.5], [0.1, 0.3, 0.1], [0.0, 0.0, 0.0, 1.0], None),
        ];
        let packed = pack_colliders_bvh(&boxes, [0.0; 3]);
        assert_eq!(packed.len(), (3 + 5) * 12);
        // Root node escape index equals total tree nodes (5).
        let root = 3 * 12;
        assert_eq!(packed[root + 3], 5.0);
        assert_eq!(packed[root + 7], 0.0);
        assert!(packed[root] <= -2.1 && packed[root + 4] >= 2.2);
    }
}
