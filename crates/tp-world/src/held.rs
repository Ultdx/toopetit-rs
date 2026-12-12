//! Objects held in a character's hand (a tool, a torch: the oracle demo's held tools, which its page draws apart from the simulation):
//! here an object of the world without a body, posed where the hand is after each step. It touches nothing and nothing touches it; it is
//! drawn and lit like any object.

use glam::{DQuat, DVec3};
use tp_physics::ObjectId;
use tp_voxel::SparseVolume;

use crate::object::Mode;
use crate::world::VoxelWorld;

impl VoxelWorld {
    /// A held object made of `volume` (named `name`), at `position` turned by `rotation`: kinematic, without a body.
    pub fn add_held_object(&mut self, name: impl Into<String>, volume: SparseVolume, position: DVec3, rotation: DQuat) -> ObjectId {
        let oid = self.add_object(name, Mode::Kinematic, volume, position, rotation);
        if let Some(o) = self.objects.get_mut(oid) {
            if let Some(h) = o.body.take() {
                self.physics.remove_body(h);
            }
        }
        self.physics.filter_meta.remove(&oid);
        // (this world's view alone: never sent, its poses never sent)
        self.visual_objects.insert(oid);
        oid
    }
}
