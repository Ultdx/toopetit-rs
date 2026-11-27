//! OS-agnostic asset source abstraction (`wasm32`-ready).
//!
//! Core scene loading reads JSON, prefab libraries, and binary terrain grids exclusively through
//! [`AssetSource`]. Native builds can use [`FsAssetSource`]; web (`wasm32`) and unit tests use
//! [`MemoryAssetSource`] or a custom HTTP/bundle implementation.

use rustc_hash::FxHashMap;

use crate::error::SceneError;

/// Abstract read-only source for scene assets (JSON documents and binary grids).
pub trait AssetSource: Send + Sync {
    /// Read a UTF-8 text asset (such as `lab.json` or `prefabs/plants.json`).
    fn read_text(&self, path: &str) -> Result<String, SceneError>;

    /// Read a raw binary asset (such as `.f32` heightmaps or `.u8` zone grids).
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError>;
}

/// In-memory asset store — works identically on native and `wasm32-unknown-unknown`.
#[derive(Debug, Default, Clone)]
pub struct MemoryAssetSource {
    files: FxHashMap<String, Vec<u8>>,
}

impl MemoryAssetSource {
    pub fn new() -> Self {
        Self::default()
    }

    /// Normalize relative paths (`\` -> `/`, strip leading `./` or `/`).
    fn normalize(path: &str) -> String {
        let s = path.replace('\\', "/");
        s.trim_start_matches("./").trim_start_matches('/').to_string()
    }

    pub fn insert_text(&mut self, path: impl AsRef<str>, content: impl Into<String>) {
        self.files
            .insert(Self::normalize(path.as_ref()), content.into().into_bytes());
    }

    pub fn insert_bytes(&mut self, path: impl AsRef<str>, bytes: Vec<u8>) {
        self.files.insert(Self::normalize(path.as_ref()), bytes);
    }

    pub fn contains(&self, path: &str) -> bool {
        self.files.contains_key(&Self::normalize(path))
    }
}

impl AssetSource for MemoryAssetSource {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        let key = Self::normalize(path);
        let bytes = self.files.get(&key).ok_or_else(|| SceneError::Asset {
            path: key.clone(),
            message: "not found in MemoryAssetSource".into(),
        })?;
        String::from_utf8(bytes.clone()).map_err(|e| SceneError::Asset {
            path: key,
            message: format!("invalid UTF-8: {e}"),
        })
    }

    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        let key = Self::normalize(path);
        self.files.get(&key).cloned().ok_or_else(|| SceneError::Asset {
            path: key,
            message: "not found in MemoryAssetSource".into(),
        })
    }
}

/// Native filesystem-backed asset source rooted at a scenes directory (unavailable on `wasm32`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct FsAssetSource {
    root: std::path::PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl FsAssetSource {
    pub fn new(root: impl Into<std::path::PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &std::path::Path {
        &self.root
    }

    fn resolve(&self, path: &str) -> std::path::PathBuf {
        let clean = path.trim_start_matches("./").trim_start_matches('/');
        self.root.join(clean)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl AssetSource for FsAssetSource {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        let full = self.resolve(path);
        std::fs::read_to_string(&full).map_err(|e| SceneError::Asset {
            path: full.display().to_string(),
            message: e.to_string(),
        })
    }

    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        let full = self.resolve(path);
        std::fs::read(&full).map_err(|e| SceneError::Asset {
            path: full.display().to_string(),
            message: e.to_string(),
        })
    }
}
