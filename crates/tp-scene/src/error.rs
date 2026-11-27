//! Error types for scene loading, validation, geometry compilation, and procedural generation.

use thiserror::Error;
use tp_voxel::PaletteError;

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("asset read error for '{path}': {message}")]
    Asset { path: String, message: String },

    #[error("JSON parse error in '{path}': {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },

    #[error("scene validation error: {0}")]
    Validation(String),

    #[error("palette error: {0}")]
    Palette(#[from] PaletteError),

    #[error("unknown prefab '{0}'")]
    UnknownPrefab(String),

    #[error("unknown generator '{0}'")]
    UnknownGenerator(String),

    #[error("unknown material '{0}'")]
    UnknownMaterial(String),

    #[error("invalid geometry: {0}")]
    Geometry(String),
}

impl SceneError {
    pub fn validation(msg: impl Into<String>) -> Self {
        Self::Validation(msg.into())
    }

    pub fn geometry(msg: impl Into<String>) -> Self {
        Self::Geometry(msg.into())
    }
}
