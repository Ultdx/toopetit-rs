//! Non-blocking `.wgsl` and `.json` file watcher for live shader and scene hot-reloading.
//!
//! Gated to native targets (`#[cfg(not(target_arch = "wasm32"))]`); compiles as a no-op stub on `wasm32`.

use std::path::PathBuf;

/// Category of hot-reloaded asset change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReloadEvent {
    Shader { name: String, path: PathBuf },
    SceneJson { path: PathBuf },
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::{Path, PathBuf};
    use std::sync::mpsc::{self, Receiver};

    use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
    use rustc_hash::FxHashSet;

    use super::ReloadEvent;

    pub struct HotReloader {
        _watcher: RecommendedWatcher,
        rx: Receiver<ReloadEvent>,
    }

    impl HotReloader {
        /// Start watching one or more directories recursively for `.wgsl` and `.json` edits.
        pub fn new(dirs: &[&Path]) -> Result<Self, String> {
            let (tx, rx) = mpsc::channel();
            let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
                let Ok(ev) = res else {
                    return;
                };
                if !matches!(
                    ev.kind,
                    EventKind::Modify(_) | EventKind::Create(_) | EventKind::Any
                ) {
                    return;
                }
                for path in ev.paths {
                    let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    if ext.eq_ignore_ascii_case("wgsl") {
                        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                            let _ = tx.send(ReloadEvent::Shader {
                                name: stem.to_string(),
                                path,
                            });
                        }
                    } else if ext.eq_ignore_ascii_case("json") {
                        let _ = tx.send(ReloadEvent::SceneJson { path });
                    }
                }
            })
            .map_err(|e| format!("failed to initialize file watcher: {e}"))?;

            for dir in dirs {
                if dir.exists() {
                    watcher
                        .watch(dir, RecursiveMode::Recursive)
                        .map_err(|e| format!("failed to watch '{}': {e}", dir.display()))?;
                }
            }

            Ok(Self {
                _watcher: watcher,
                rx,
            })
        }

        /// Drain all pending deduplicated reload events without blocking.
        pub fn poll(&self) -> Vec<ReloadEvent> {
            let mut out = Vec::new();
            let mut seen_shaders: FxHashSet<String> = FxHashSet::default();
            let mut seen_json: FxHashSet<PathBuf> = FxHashSet::default();
            while let Ok(ev) = self.rx.try_recv() {
                match ev {
                    ReloadEvent::Shader { ref name, .. } => {
                        if seen_shaders.insert(name.clone()) {
                            out.push(ev);
                        }
                    }
                    ReloadEvent::SceneJson { ref path } => {
                        if seen_json.insert(path.clone()) {
                            out.push(ev);
                        }
                    }
                }
            }
            out
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm_stub {
    use std::path::{Path, PathBuf};

    use super::ReloadEvent;

    pub struct HotReloader;

    impl HotReloader {
        pub fn new(_dirs: &[&Path]) -> Result<Self, String> {
            Ok(Self)
        }
        pub fn poll(&self) -> Vec<ReloadEvent> {
            Vec::new()
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::HotReloader;
#[cfg(target_arch = "wasm32")]
pub use wasm_stub::HotReloader;
