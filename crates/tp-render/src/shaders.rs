//! Standalone `.wgsl` shader loader with upfront `naga 29` validation for safe hot-reloading.

use std::path::{Path, PathBuf};

use rustc_hash::FxHashMap;

use crate::error::RenderError;

/// Loads, validates (via `naga`), and caches WGSL source modules from a shader directory.
pub struct ShaderLibrary {
    root: PathBuf,
    sources: FxHashMap<String, String>,
    modules: FxHashMap<String, wgpu::ShaderModule>,
}

impl ShaderLibrary {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            sources: FxHashMap::default(),
            modules: FxHashMap::default(),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Locate the workspace `shaders/` directory automatically from cwd or `CARGO_MANIFEST_DIR`.
    pub fn default_dir() -> PathBuf {
        let cwd_shaders = PathBuf::from("shaders");
        if cwd_shaders.is_dir() {
            return cwd_shaders;
        }
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        if let Some(ws) = manifest.parent().and_then(Path::parent) {
            let candidate = ws.join("shaders");
            if candidate.is_dir() {
                return candidate;
            }
        }
        cwd_shaders
    }

    /// Validate WGSL source strictly with `naga` before handing it to `wgpu` so hot-reload edits
    /// with syntax or type errors return a clean `Err` instead of triggering a device validation panic.
    pub fn validate_wgsl(name: &str, code: &str) -> Result<naga::Module, RenderError> {
        let module = naga::front::wgsl::parse_str(code).map_err(|err| RenderError::WgslParse {
            name: name.to_string(),
            message: err.emit_to_string(code),
        })?;
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .map_err(|err| RenderError::WgslValidate {
                name: name.to_string(),
                message: err.emit_to_string(code),
            })?;
        Ok(module)
    }

    /// Read a shader's WGSL source from disk (`<root>/<name>.wgsl`).
    pub fn read_source(&self, name: &str) -> Result<String, RenderError> {
        let path = self.root.join(format!("{name}.wgsl"));
        if !path.is_file() {
            return Err(RenderError::ShaderNotFound {
                name: name.to_string(),
                path,
            });
        }
        Ok(std::fs::read_to_string(&path)?)
    }

    /// Alias for [`Self::get_or_load`].
    pub fn load(
        &mut self,
        device: &wgpu::Device,
        name: &str,
    ) -> Result<&wgpu::ShaderModule, RenderError> {
        self.get_or_load(device, name)
    }

    /// Load, validate, and compile a shader module (cached by name).
    pub fn get_or_load(
        &mut self,
        device: &wgpu::Device,
        name: &str,
    ) -> Result<&wgpu::ShaderModule, RenderError> {
        if !self.modules.contains_key(name) {
            let code = self.read_source(name)?;
            Self::validate_wgsl(name, &code)?;
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(code.as_str().into()),
            });
            self.sources.insert(name.to_string(), code);
            self.modules.insert(name.to_string(), module);
        }
        Ok(&self.modules[name])
    }

    /// Re-read, validate, and hot-swap a shader module by name. If validation fails, the previous
    /// working module remains intact and the error is returned for logging / F3 overlay display.
    pub fn reload(&mut self, device: &wgpu::Device, name: &str) -> Result<bool, RenderError> {
        let code = self.read_source(name)?;
        if self.sources.get(name).is_some_and(|prev| prev == &code) {
            return Ok(false);
        }
        Self::validate_wgsl(name, &code)?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(code.as_str().into()),
        });
        self.sources.insert(name.to_string(), code);
        self.modules.insert(name.to_string(), module);
        Ok(true)
    }

    /// Compile an ad-hoc WGSL string (validated through `naga` first).
    pub fn compile_inline(
        device: &wgpu::Device,
        name: &str,
        code: &str,
    ) -> Result<wgpu::ShaderModule, RenderError> {
        Self::validate_wgsl(name, code)?;
        Ok(device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(code.into()),
        }))
    }

    /// Compile a WGSL string without the branches its constants never take (`prune`).
    pub(crate) fn compile_pruned(device: &wgpu::Device, name: &str, code: &str) -> Result<wgpu::ShaderModule, RenderError> {
        Self::validate_wgsl(name, code)?;
        let module = crate::prune::pruned(name, code)?;
        Ok(device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(module)) }))
    }

    /// The modules another library loaded, this one's from now on.
    pub(crate) fn take(&mut self, other: Self) {
        self.sources.extend(other.sources);
        self.modules.extend(other.modules);
    }

    pub fn loaded_names(&self) -> impl Iterator<Item = &str> {
        self.modules.keys().map(String::as_str)
    }
}
