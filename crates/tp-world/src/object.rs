//! Canonical voxel object container (`object.ts`).
//!
//! Each object owns a copy-on-write `Arc<SparseVolume>` (1 cm voxels), double-precision world
//! pose (`DVec3`, `DQuat`), dynamic/static/kinematic mode, optional structural network,
//! soft-body lattice, footprint support tracker, and Rapier body binding.

use std::sync::Arc;

use glam::{DQuat, DVec3, Vec3};
use rapier3d::prelude::RigidBodyHandle;
use tp_physics::{
    ObjectId, PhysicsEngine, SoftBody, StructureNet, StaticObjectEntry,
};
use tp_voxel::{Palette, SparseVolume, VOXEL as VOXEL_SIZE_M};

/// Simulation mode for a [`VoxelObject`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    Static,
    Rigid,
    Soft,
    Fluid,
    Debris,
    Kinematic,
}

/// Optional point/emissive light attached to a voxel object in local metres.
#[derive(Debug, Clone, Copy)]
pub struct ObjectLight {
    pub local_pos: Vec3,
    pub color: Vec3,
    pub intensity: f32,
    pub radius: f32,
}

/// Named attachment anchor in local metres (SDK / vehicles / props).
#[derive(Debug, Clone)]
pub struct ObjectAnchor {
    pub name: String,
    pub local_pos: DVec3,
    pub local_rot: DQuat,
}

/// What a scattered object was made from (`VoxelObject::scatter`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScatterMark {
    pub rule: usize,
    pub seed: i32,
    pub column: (i32, i32),
    pub stamped_at: (DVec3, DQuat),
    pub born: u64,
    pub decor: bool,
}

impl ScatterMark {
    /// Still as it was stamped: neither written nor moved (`TreeLod.unstamp` not needed yet).
    pub fn intact(&self, o: &VoxelObject) -> bool {
        o.revision == self.born && o.mode == Mode::Static
    }
}

/// A live voxel entity in [`crate::VoxelWorld`].
#[derive(Clone)]
pub struct VoxelObject {
    pub id: ObjectId,
    pub name: String,
    /// Its name as told to the player where its id is not (`place/v1`'s `name`: the oracle's `o.name`, its id `placed-N` here).
    pub label: Option<String>,
    pub mode: Mode,
    pub volume: Arc<SparseVolume>,
    pub position: DVec3,
    pub rotation: DQuat,
    pub velocity: DVec3,
    pub angular_velocity: DVec3,
    pub mass: f64,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub body: Option<RigidBodyHandle>,
    pub revision: u64,
    pub edited_bricks: u64,
    pub streamed: bool,
    pub fragment: bool,
    pub felled: bool,
    /// The step it was cut free at (`freed`): a resting object released, a slice's pieces; damped as rubble once it lies on static
    /// matter ([`crate::VoxelWorld::damp_rubble`]).
    pub freed: Option<u64>,
    /// The body its rubble damping was set on (`damped`): set again on a body made again.
    pub damped: Option<RigidBodyHandle>,
    /// Where and since when it has rested as rubble (`restAt`, `damp_rubble`): frozen where it lies after a while.
    pub rest_at: Option<(DVec3, DQuat, u64)>,
    /// The step it was last found at rest with nothing to freeze it on: tried again `REST_STEPS` later (`restSteps = steps - 60`).
    pub rest_tried: Option<u64>,
    pub broken_of: Option<ObjectId>,
    /// A flying chunk's object (`ballistic`): no body; at rest it is static matter on what holds it, and flies again when that goes
    /// (`fractures.rs`, `settle_chunks`).
    pub chunk: bool,
    /// A chunk of ground that falls and is laid in the terrain where it comes to rest (`fractures.rs`, `deposit_chunk`), no object then.
    pub deposit: bool,
    pub actor_id: Option<u32>,
    pub vehicle_id: Option<u32>,
    pub is_machine: bool,
    pub calm_time: f64,
    /// Its matter's density times this (`densityScale`, the scene's): its mass and its lattice's loads.
    pub density_scale: f64,
    /// What it rests on (`restsOn`: placed on the terrain or on an object) and its footprint there (`supports.rs`).
    pub rests_on: Option<crate::supports::RestsOn>,
    /// A scattered instance of a terrain column made a world object (`o.scatter`, `stampedAt`): its rule and seed, its column, the
    /// pose it is stamped at in the terrain's render tree, its revision when made (intact while it is the same).
    pub scatter: Option<ScatterMark>,
    /// What of it stops what meets it, where that is not its cells (`scattered.rs`: its rule's `solid` or `collider`).
    pub(crate) contact: Option<Arc<crate::scattered::ObjectContact>>,
    pub footprint: Option<crate::supports::Footing>,
    /// The cells removed since the island pass last looked at it (`o.removed`), in the order they went: the seeds of its search and,
    /// when it falls, its hinge (`cut_resting.rs`).
    pub removed: Vec<glam::IVec3>,
    pub structure: Option<StructureNet>,
    pub soft: Option<SoftBody>,
    /// A regional object's (`"regional": true`): its volume generated where it is read, its edited bricks the truth (`regional.rs`).
    pub regional: Option<Box<crate::regional::RegionalPart>>,
    /// Slice planes applied to this object in local voxel coordinates: `(point_cells, outward_normal)`
    /// where solid matter satisfies `(x - point) · outward_normal <= 0`. Used to clip Rapier colliders
    /// flush to angled cut faces so sliced pieces never overhang or jitter against each other.
    pub cut_planes: Vec<(DVec3, DVec3)>,
    /// What a cut left lay on a corner of its boxes, none of its matter there: its body is of many (`piece_boxes.rs`).
    pub(crate) many_boxes: bool,
    pub lights: Vec<ObjectLight>,
    pub anchors: Vec<ObjectAnchor>,
}

/// The name of a piece of the object named `of`: its own. What is drawn is found by its name: two pieces of one name were drawn as one.
pub fn piece_name(of: &str, id: ObjectId) -> String {
    format!("{}#{}", of.split('#').next().unwrap_or("piece"), slotmap::Key::data(&id).as_ffi() & 0xffff_ffff)
}

impl VoxelObject {
    pub fn new(id: ObjectId, name: impl Into<String>, mode: Mode, volume: impl Into<Arc<SparseVolume>>) -> Self {
        Self {
            id,
            name: name.into(),
            label: None,
            mode,
            volume: volume.into(),
            position: DVec3::ZERO,
            rotation: DQuat::IDENTITY,
            velocity: DVec3::ZERO,
            angular_velocity: DVec3::ZERO,
            mass: 0.0,
            friction: 0.65,
            restitution: 0.1,
            linear_damping: 0.05,
            angular_damping: 0.08,
            body: None,
            revision: 1,
            edited_bricks: 0,
            streamed: false,
            fragment: false,
            felled: false,
            freed: None,
            damped: None,
            rest_at: None,
            rest_tried: None,
            broken_of: None,
            chunk: false,
            deposit: false,
            actor_id: None,
            vehicle_id: None,
            is_machine: false,
            calm_time: 0.0,
            density_scale: 1.0,
            rests_on: None,
            scatter: None,
            contact: None,
            footprint: None,
            removed: Vec::new(),
            structure: None,
            soft: None,
            regional: None,
            cut_planes: Vec::new(),
            many_boxes: false,
            lights: Vec::new(),
            anchors: Vec::new(),
        }
    }

    /// Obtain a mutable reference to the underlying volume via copy-on-write and bump revision.
    /// A number for this object, the same from step to step while it lives (its id's bits): what the page keys its own state by.
    pub fn key(&self) -> u64 {
        use slotmap::Key;
        self.id.data().as_ffi()
    }

    /// What its cell `c` shows: its entry's look, or its model's own colour where it has a palette of its own. Its matter is the entry itself,
    /// `volume.get`, always one of the world's.
    pub fn look_at<'a>(&self, palette: &'a Palette, c: glam::IVec3) -> Option<&'a tp_voxel::Look> {
        palette.look_at(&self.volume, c)
    }

    pub fn volume_mut(&mut self) -> &mut SparseVolume {
        self.revision = self.revision.wrapping_add(1);
        Arc::make_mut(&mut self.volume)
    }

    /// Its lights where it is now (a placed torch's): their place (world m), colour (times their intensity) and radius (m).
    pub fn world_lights(&self) -> impl Iterator<Item = (DVec3, Vec3, f32)> + '_ {
        self.lights.iter().map(|l| (self.position + self.rotation * l.local_pos.as_dvec3(), l.color * l.intensity, l.radius))
    }

    /// World-space AABB `(min, max)` in metres.
    pub fn world_aabb(&self) -> (DVec3, DVec3) {
        let sz = DVec3::new(
            self.volume.dims.x as f64 * VOXEL_SIZE_M,
            self.volume.dims.y as f64 * VOXEL_SIZE_M,
            self.volume.dims.z as f64 * VOXEL_SIZE_M,
        );
        if self.rotation.abs_diff_eq(DQuat::IDENTITY, 1e-6) {
            return (self.position, self.position + sz);
        }
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for ix in 0..2 {
            for iy in 0..2 {
                for iz in 0..2 {
                    let c = DVec3::new(
                        if ix == 0 { 0.0 } else { sz.x },
                        if iy == 0 { 0.0 } else { sz.y },
                        if iz == 0 { 0.0 } else { sz.z },
                    );
                    let w = self.position + self.rotation * c;
                    lo = lo.min(w);
                    hi = hi.max(w);
                }
            }
        }
        (lo, hi)
    }

    /// Approximate total mass (kg) from solid voxel count and average material density.
    pub fn estimate_mass(&self, palette: &Palette) -> f64 {
        Self::mass_of(&self.volume, palette)
    }

    /// The mass (kg) of matter `v`.
    pub(crate) fn mass_of(v: &SparseVolume, palette: &Palette) -> f64 {
        let mut mass = 0.0f64;
        let cell_vol = VOXEL_SIZE_M * VOXEL_SIZE_M * VOXEL_SIZE_M;
        for (&key, &mat) in &v.uniform {
            let _ = key;
            let dens = palette
                .material(palette.matter_of(mat))
                .map(|m| m.density)
                .unwrap_or(1000.0);
            mass += 4096.0 * cell_vol * dens;
        }
        // (the bricks' cells counted on every thread, their masses added in their order: a tree's took 9 ms of the frame that felled it)
        let count = |brick: &tp_voxel::Brick| {
            let mut counts = [0u32; 256];
            for &m in brick.cells.iter() {
                if m != 0 {
                    counts[m as usize] += 1;
                }
            }
            counts
        };
        let bricks: Vec<_> = v.bricks.values().collect();
        #[cfg(not(target_arch = "wasm32"))]
        let counted: Vec<[u32; 256]> = {
            use rayon::prelude::*;
            bricks.par_iter().with_min_len(64).map(|b| count(b)).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let counted: Vec<[u32; 256]> = bricks.iter().map(|b| count(b)).collect();
        for counts in &counted {
            for (m, &c) in counts.iter().enumerate() {
                if c > 0 {
                    let dens = palette
                        .material(palette.matter_of(m as u8))
                        .map(|mt| mt.density)
                        .unwrap_or(1000.0);
                    mass += (c as f64) * cell_vol * dens;
                }
            }
        }
        mass.max(0.25)
    }

    /// Build a [`StaticObjectEntry`] snapshot for registration in [`tp_physics::StaticMatter`].
    pub fn as_static_entry(&self) -> StaticObjectEntry {
        let (lo, hi) = self.world_aabb();
        StaticObjectEntry {
            id: self.id,
            position: self.position,
            inv_rotation: self.rotation.conjugate(),
            lo,
            hi,
            dims: [self.volume.dims.x, self.volume.dims.y, self.volume.dims.z],
            revision: self.revision,
            volume: Arc::clone(&self.volume),
        }
    }

    /// Copy live pose and velocities from the Rapier rigid body back into this object.
    pub fn sync_from_physics(&mut self, physics: &PhysicsEngine) {
        let Some(handle) = self.body else {
            return;
        };
        if let Some((pos, rot, lv, av, _sleeping)) = physics.body_pose(handle) {
            self.position = pos;
            self.rotation = rot;
            self.velocity = lv;
            self.angular_velocity = av;
        }
    }
}
