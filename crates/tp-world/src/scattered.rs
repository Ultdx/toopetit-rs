//! The scattered objects of the terrain's columns as world objects (`TerrainField.integrate`, `makeScatter`, `unload`): each instance
//! of a loaded column a static object resting on the terrain, its variant's volume shared until it is written, made when its column
//! arrives and dropped when it leaves; one written or released keeps living (a cut tree does not grow again: the oracle stores its
//! bricks with the column, the port keeps the object), one released is never made again.

use rustc_hash::FxHashMap;
use tp_physics::ObjectId;
use tp_voxel::SparseVolume;

use crate::object::{Mode, ScatterMark, VoxelObject};
use crate::supports::RestsOn;
use crate::world::VoxelWorld;

impl VoxelWorld {
    /// The scattered objects of the columns loaded and unloaded since the last call.
    pub fn integrate_scatter(&mut self) {
        let left = std::mem::take(&mut self.terrain.left);
        for key in left {
            if self.terrain.columns.contains_key(&key) {
                continue;
            }
            let Some(ids) = self.scatter_of.remove(&key) else { continue };
            let mut dropped = false;
            for id in ids {
                let intact = self.objects.get(id).is_some_and(|o| o.scatter.is_some_and(|s| s.intact(o)));
                if intact {
                    if let Some(o) = self.objects.remove(id) {
                        self.scatter_ids.remove(&o.name);
                        dropped = true;
                    }
                }
            }
            if dropped {
                self.static_objects_dirty = true;
            }
        }
        let arrived = std::mem::take(&mut self.terrain.arrived);
        for key in arrived {
            if !self.terrain.columns.contains_key(&key) || self.scatter_of.contains_key(&key) {
                continue;
            }
            let list = self.terrain.scattered(key.0, key.1);
            let mut ids = Vec::with_capacity(list.len());
            for s in list {
                if self.released_scatter.contains(&s.id) {
                    continue;
                }
                // (one kept from before its column left: the same object again)
                if let Some(&oid) = self.scatter_ids.get(&s.id) {
                    if self.objects.contains_key(oid) {
                        ids.push(oid);
                        continue;
                    }
                }
                let name = s.id.clone();
                let oid = self.objects.insert_with_key(|id| {
                    let mut o = VoxelObject::new(id, name, Mode::Static, SparseVolume::new(glam::IVec3::ONE));
                    o.volume = s.volume;
                    o.position = s.position;
                    o.rotation = s.rotation;
                    o.streamed = true;
                    o.rests_on = Some(RestsOn::Terrain);
                    o.scatter = Some(ScatterMark {
                        rule: s.rule,
                        seed: s.seed,
                        column: key,
                        stamped_at: (s.position, s.rotation),
                        born: o.revision,
                        decor: s.decor,
                    });
                    o
                });
                self.scatter_ids.insert(s.id, oid);
                ids.push(oid);
            }
            if !ids.is_empty() {
                self.static_objects_dirty = true;
            }
            self.scatter_of.insert(key, ids);
        }
    }

    /// A scattered object that left its column (it fell): never made again, no longer its column's.
    pub(crate) fn release_scattered(&mut self, oid: ObjectId) {
        let Some(o) = self.objects.get(oid) else { return };
        let Some(mark) = o.scatter else { return };
        self.released_scatter.insert(o.name.clone());
        if let Some(ids) = self.scatter_of.get_mut(&mark.column) {
            ids.retain(|&i| i != oid);
        }
    }

    /// Each column's scattered objects in the world, by id (those kept past their column's unload included).
    pub fn scattered_ids(&self) -> &FxHashMap<String, ObjectId> {
        &self.scatter_ids
    }
}
