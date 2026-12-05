//! The world's side of a blast's fracture into blocks (`VoxelWorld.fractureBody`'s gates, `mainMatterOf`, `voxel-world.ts`): which
//! objects a blast breaks, and the crater it carves in those it does not (its `damageJob`).

use glam::DVec3;
use serde_json::Value;
use tp_physics::{ObjectId, StructureSettings};

use crate::object::Mode;
use crate::terrain_stream::CellSample;
use crate::world::VoxelWorld;

/// A piece of an earlier fracture under this many cells is pushed by a blast, not broken again (`HEAVY_CELLS`; `legacy` 'rebrise').
pub const HEAVY_CELLS: u64 = 262_144;

impl VoxelWorld {
    /// The matter most of an object's cells are (`mainMatterOf`, the first of equals), kept once known.
    pub fn main_matter_of(&mut self, oid: ObjectId) -> u8 {
        if let Some(&m) = self.main_matters.get(&oid) {
            return m;
        }
        let Some(o) = self.objects.get(oid) else { return 0 };
        let v = &o.volume;
        let h = v.known_histogram().copied().unwrap_or_else(|| {
            let mut h = [0u64; 256];
            for b in v.bricks.values() {
                for &m in b.cells.iter() {
                    h[m as usize] += 1;
                }
            }
            for (&key, &m) in &v.uniform {
                if m != 0 {
                    h[m as usize] += u64::from(v.brick_count_ref(key));
                }
            }
            h
        });
        let (mut best, mut n) = (0u8, 0u64);
        for (m, &c) in h.iter().enumerate().skip(1) {
            if c > n {
                n = c;
                best = m as u8;
            }
        }
        // (the objects gone since forgotten now and then)
        if self.main_matters.len() >= 4096 {
            let objects = &self.objects;
            self.main_matters.retain(|k, _| objects.contains_key(*k));
        }
        self.main_matters.insert(oid, best);
        best
    }

    /// Whether a blast breaks `oid` into blocks (`fractureBody`'s gates with a blast): never a soft body, an actor's part, a vehicle,
    /// decor, a kinematic, fluid or flying object, an empty one, nor a piece of an earlier fracture under [`HEAVY_CELLS`] (pushed,
    /// not broken again); else when its main matter has a `fracture`. A regional object is the regional objects' (by the matter
    /// where it is struck: `matterNear`), left as it was.
    pub(crate) fn blast_breaks(&mut self, oid: ObjectId) -> bool {
        let Some(o) = self.objects.get(oid) else { return false };
        if matches!(o.mode, Mode::Soft | Mode::Kinematic | Mode::Fluid | Mode::Debris)
            || self.model_actors.part_of.contains_key(&oid)
            || o.vehicle_id.is_some()
            || o.scatter.as_ref().is_some_and(|s| s.decor)
            || o.volume.solid_count == 0
            || (o.fragment && o.volume.solid_count < HEAVY_CELLS)
        {
            return false;
        }
        if o.regional.is_some() {
            return true;
        }
        let m = self.main_matter_of(oid);
        self.palette.material(m).is_some_and(|mat| mat.fracture.is_some())
    }

    /// The crater a blast at `center` of `radius_m` carves in an object it does not break (`damageJob(local, r, energy)`, as at once:
    /// matter m goes within r (1 − 0.35 hardness / energy) of the centre), when the object's box is within the radius; the cells taken,
    /// offered to `sample` (world point and matter) for the blast's particles (`blastParticles(body, removed, …)`).
    pub(crate) fn blast_crater(&mut self, oid: ObjectId, center: DVec3, radius_m: f64, energy: f64, sample: &mut CellSample) -> usize {
        let Some(o) = self.objects.get(oid) else { return 0 };
        if matches!(o.mode, Mode::Fluid | Mode::Debris) {
            return 0;
        }
        let (lo, hi) = o.world_aabb();
        if (center.clamp(lo, hi) - center).length() > radius_m {
            return 0;
        }
        let local = o.rotation.conjugate() * (center - o.position);
        let cells = self.damage_cells(oid, local, radius_m, energy);
        let o = &self.objects[oid];
        sample.offer(cells.len(), |i| {
            let c = cells[i];
            (o.position + o.rotation * ((c.as_dvec3() + DVec3::splat(0.5)) * tp_voxel::VOXEL), o.volume.get(c.x, c.y, c.z))
        });
        self.take_cells(oid, &cells)
    }
}

/// A scene's `world.structure` over `base` (`{ ...world.structure, ...d.world.structure }`): the keys it gives, the others kept.
pub fn structure_settings_of(v: &Value, base: StructureSettings) -> StructureSettings {
    let f = |k: &str, d: f64| v.get(k).and_then(Value::as_f64).unwrap_or(d);
    StructureSettings {
        strength: f("strength", base.strength),
        delay: f("delay", base.delay),
        slender: f("slender", base.slender),
        spread: f("spread", base.spread),
        margin: f("margin", base.margin),
        wave: f("wave", base.wave as f64) as usize,
        regional_wave: f("regionalWave", base.regional_wave as f64) as usize,
    }
}
