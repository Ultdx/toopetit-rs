//! A model added to a world already running, for an actor of a model its scene does not declare (`tp-app`'s Actor tool): its entries
//! added to the palette, then everything the world made from it made again (the tables of matters: densities, light matter, grains,
//! prints, grips), then the model itself, as a scene's are (`ModelActors::model_data`). Nothing is read nor made until it is asked for.
//! The renderer takes the same palette (`VoxelRenderer::extend_palette`).

use std::sync::Arc;

use tp_physics::{GripTable, ImprintTable};
use tp_scene::models::AddedModel;
use tp_scene::models::own::{fits_beside, own_palette};
use tp_scene::models::rig::Rig;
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

    /// The parts of `model` made now, all its next actors sharing them (`actor-spawn/v1`): its first one, in the middle of a game, costs its step no more than the others. A game that makes its
    /// world on another thread calls it there; one whose world runs makes them on any thread ([`crate::ModelParts::of`], with a copy of [`VoxelWorld::palette`]) and gives them to
    /// [`crate::model_actors::ModelActors::keep_parts`].
    pub fn prepare_model(&mut self, model: &str) -> Result<(), String> {
        self.model_actors.prepare(model, &self.palette)
    }

    /// Model `m` added to the world: its colours entries of its palette while they fit, else in a palette of their own; in one from the start when
    /// it asks for it, or when the scene's models have theirs (`tp_scene::models::own`). Refused whole, nothing changed, when its entries
    /// are wrong. `false` when the world knew it. After `true`, the renderer takes [`VoxelWorld::palette`].
    pub fn add_model(&mut self, m: &AddedModel) -> Result<bool, SceneError> {
        if self.knows_model(&m.id) {
            return Ok(false);
        }
        let mut palette: Palette = (*self.palette).clone();
        if m.own || !palette.own().is_empty() || !fits_beside(&palette, &m.palette) {
            let own = own_palette(&m.id, &m.palette, &palette)?;
            palette.put_own(own).map_err(|e| SceneError::validation(format!("model {}: palette: {e}", m.id)))?;
        } else {
            apply_paints(&m.palette, &mut palette)?;
        }
        palette.model_entries(&m.id, &m.data.palette)?;
        self.take_palette(palette);
        // (its data under its id: its own palette's)
        let mut data = Arc::clone(&m.data);
        if data.id != m.id {
            Arc::make_mut(&mut data).id.clone_from(&m.id);
        }
        if let Some(rig) = Arc::get_mut(&mut data).and_then(|d| d.skeleton.as_mut()) {
            self.share_rig(rig);
        }
        self.model_actors.model_data.insert(m.id.clone(), data);
        if let Some(r) = m.ragdoll.as_ref() {
            self.model_actors.model_ragdolls.insert(m.id.clone(), r.clone());
        }
        Ok(true)
    }

    /// The skeleton of a model that comes made one with that of a model this world has, when they are alike.
    fn share_rig(&self, rig: &mut Rig) {
        Rig::share(rig, self.model_actors.model_data.values().filter_map(|d| d.skeleton.as_ref()));
    }

    /// Model `id` as another world has it (`data`, `ragdoll`: a server's), its entries in this world's palette already (`grow_palette`).
    pub fn add_model_data(&mut self, id: &str, mut data: tp_scene::models::ModelData, ragdoll: Option<serde_json::Value>) -> Result<(), String> {
        data.id = id.to_string();
        if let Some(rig) = data.skeleton.as_mut() {
            self.share_rig(rig);
        }
        self.palette.model_entries(id, &data.palette).map_err(|e| e.to_string())?;
        self.model_actors.model_data.insert(id.to_string(), Arc::new(data));
        if let Some(r) = ragdoll {
            self.model_actors.model_ragdolls.insert(id.to_string(), r);
        }
        Ok(())
    }

    /// The paint of what is made of model `id` (a part, or the whole of it), its corner at cell `at` of it, when its palette is its own: how a
    /// save and a server say what a piece is painted with.
    pub fn paint_named(&self, id: &str, part: Option<usize>, at: [i32; 3]) -> Option<Arc<tp_voxel::Paint>> {
        let data = self.model_actors.model_data.get(id)?;
        let part = part.filter(|&p| p < data.parts.len()).map_or_else(|| part.is_none().then_some(None), |p| Some(Some(p)))?;
        Some(data.paint(part, &self.palette)?.moved(glam::IVec3::from_array(at)))
    }

    /// Model `id`'s data and ragdoll as this world has them.
    pub fn model_of(&self, id: &str) -> Option<(Arc<tp_scene::models::ModelData>, Option<serde_json::Value>)> {
        let data = self.model_actors.model_data.get(id)?;
        Some((Arc::clone(data), self.model_actors.model_ragdolls.get(id).cloned()))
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
