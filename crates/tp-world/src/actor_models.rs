//! A model added to a world already running, for an actor of a model its scene does not declare (`tp-app`'s Actor tool): its entries
//! added to the palette, then everything the world made from it made again (the tables of matters: densities, light matter, grains,
//! prints, grips), then the model itself, as a scene's are (`ModelActors::model_data`). Nothing is read nor made until it is asked for.
//! The renderer takes the same palette (`VoxelRenderer::extend_palette`).

use std::sync::Arc;

use tp_physics::{GripTable, ImprintTable};
use tp_scene::models::AddedModel;
use tp_scene::{SceneError, apply_paints};
use tp_voxel::Palette;

use crate::world::VoxelWorld;

/// The models the Actor tool asks for, in order, each with its clip at rest and the scene that declares it: Erika (her FBX in the
/// scenes' `models/local`, never committed), then test-models' humanoid.
pub const ACTOR_TOOL_MODELS: &[(&str, &str, &str)] = &[("erika", "idle", "test-mixamo"), ("human", "idle", "test-models")];

impl VoxelWorld {
    /// Whether the world's actors know model `id` (its scene's, or one added).
    pub fn knows_model(&self, id: &str) -> bool {
        self.model_actors.model_data.contains_key(id)
    }

    /// Model `m` added to the world (its entries in the palette first: refused whole, nothing changed, when it has no room for them).
    /// `false` when the world knew it. After `true`, the renderer takes [`VoxelWorld::palette`].
    pub fn add_model(&mut self, m: &AddedModel) -> Result<bool, SceneError> {
        if self.knows_model(&m.id) {
            return Ok(false);
        }
        let mut palette: Palette = (*self.palette).clone();
        apply_paints(&m.palette, &mut palette)?;
        self.take_palette(palette);
        self.model_actors.model_data.insert(m.id.clone(), Arc::clone(&m.data));
        if let Some(r) = m.ragdoll.as_ref() {
            self.model_actors.model_ragdolls.insert(m.id.clone(), r.clone());
        }
        Ok(true)
    }

    /// A palette grown by entries the world takes at run time (a model's, a vehicle's): it and each table that reads it made again, as
    /// `new_empty` makes them. The renderer then takes [`VoxelWorld::palette`].
    pub(crate) fn take_palette(&mut self, palette: Palette) {
        self.palette = Arc::new(palette);
        for (k, d) in self.density_lut.iter_mut().enumerate().skip(1) {
            if let Some(mat) = u8::try_from(k).ok().and_then(|k| self.palette.material(k)) {
                *d = mat.density;
            }
        }
        self.static_matter.refresh_palette(&self.palette);
        self.granular.refresh_palette(&self.palette);
        let palette = Arc::clone(&self.palette);
        self.physics.set_frictions(&palette, self.oracle_friction);
        self.imprint_table = ImprintTable::from_palette(&self.palette);
        self.vehicles_state.grips = GripTable::from_palette(&self.palette);
        self.terrain.palette = Arc::clone(&self.palette);
    }
}
