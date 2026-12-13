//! What a scene sets of its light, of its image and of its waters (`environment.light`, `environment.tone`, `water.look`, `water.riverLook`;
//! `docs/architecture/lighting.md`), given to the passes that draw them.

use tp_scene::{SceneDescription, SceneLight, SceneTone, WaterLook};

use crate::post::PostSettings;
use crate::renderer::VoxelRenderer;

impl VoxelRenderer {
    /// The light, the image and the waters `desc` asks for. For every scene loaded (`load_scene`): one that asks for nothing takes the
    /// engine's own back from the one before it.
    pub fn set_scene_look(&mut self, desc: &SceneDescription) {
        self.lighting.light = SceneLight::of(desc);
        self.water.look = WaterLook::of(desc);
        let tone = SceneTone::of(desc);
        // (the curve is a setting of the player's too (F3): taken from the scene when what the scenes ask for changes, left alone else)
        if tone.curve != self.post.tone.curve {
            self.options.post.tonemap = tone.curve.map_or(PostSettings::default().tonemap, Into::into);
        }
        self.post.tone = tone;
    }
}
