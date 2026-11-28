//! Renderer error types (all diagnostics in English).

use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("no compatible WebGPU adapter found")]
    NoAdapter,
    #[error("failed to request GPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    #[error("failed to create surface: {0}")]
    CreateSurface(#[from] wgpu::CreateSurfaceError),
    #[error("surface error: {0}")]
    Surface(String),
    #[error("shader '{name}' failed WGSL parsing: {message}")]
    WgslParse { name: String, message: String },
    #[error("shader '{name}' failed WGSL validation: {message}")]
    WgslValidate { name: String, message: String },
    #[error("shader '{name}' not found at {path}")]
    ShaderNotFound { name: String, path: PathBuf },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("scene error: {0}")]
    Scene(#[from] tp_scene::SceneError),
    #[error("GPU buffer map failed: {0}")]
    BufferMap(String),
    #[error("PNG encoding error: {0}")]
    Png(String),
    #[error("invalid render configuration: {0}")]
    Config(String),
}
