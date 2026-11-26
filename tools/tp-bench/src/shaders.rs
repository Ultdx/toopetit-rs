//! Phase 0.1 — Validate all extracted WGSL shaders with `naga` and compile them
//! on a native headless `wgpu` device (Vulkan / DX12 / Metal).

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};

use crate::{flag_value, has_flag};

pub fn run(args: &[String]) -> ExitCode {
    let dir = PathBuf::from(flag_value(args, "dir").unwrap_or("shaders"));
    let naga_only = has_flag(args, "naga-only");

    let mut files: Vec<PathBuf> = match fs::read_dir(&dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wgsl"))
            .collect(),
        Err(e) => {
            eprintln!("Failed to read shader directory {}: {e}", dir.display());
            return ExitCode::FAILURE;
        }
    };
    files.sort();
    if files.is_empty() {
        eprintln!("No .wgsl files found in {}", dir.display());
        return ExitCode::FAILURE;
    }

    println!("=== Phase 0.1: WGSL Validation ({} shaders in {}) ===", files.len(), dir.display());
    let t0 = Instant::now();
    let mut naga_ok = 0usize;
    let mut naga_fail = 0usize;
    let mut modules: Vec<(String, String)> = Vec::with_capacity(files.len());

    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let src = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[FAIL] {name}: read error: {e}");
                naga_fail += 1;
                continue;
            }
        };
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        match wgsl::parse_str(&src) {
            Ok(module) => match validator.validate(&module) {
                Ok(_info) => {
                    naga_ok += 1;
                    modules.push((name, src));
                }
                Err(e) => {
                    eprintln!("[NAGA VALIDATE FAIL] {name}:\n{}", e.emit_to_string(&src));
                    naga_fail += 1;
                }
            },
            Err(e) => {
                eprintln!("[NAGA PARSE FAIL] {name}:\n{}", e.emit_to_string(&src));
                naga_fail += 1;
            }
        }
    }

    println!(
        "Naga check: {naga_ok}/{} passed, {naga_fail} failed ({:.1} ms)",
        files.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );

    if naga_only {
        return if naga_fail == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }

    // Headless native wgpu adapter probe + driver-level shader compilation check.
    let mut inst_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    inst_desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(inst_desc);
    let adapter = match pollster_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    })) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("No hardware wgpu adapter available: {e}");
            return ExitCode::FAILURE;
        }
    };

    let info = adapter.get_info();
    let limits = adapter.limits();
    let features = adapter.features();
    println!(
        "\nNative GPU Adapter: {} ({:?}, driver: {} {})",
        info.name, info.backend, info.driver, info.driver_info
    );
    println!(
        "Native Limits vs Browser WebGPU Baseline:\n  \
         max_sampled_textures_per_shader_stage : {} (browser baseline: 16)\n  \
         max_storage_buffers_per_shader_stage  : {} (browser baseline: 8)\n  \
         max_uniform_buffer_binding_size       : {} bytes\n  \
         max_storage_buffer_binding_size       : {} MB\n  \
         max_buffer_size                       : {} MB\n  \
         SUBGROUP                              : {}\n  \
         TEXTURE_BINDING_ARRAY                 : {}\n  \
         TIMESTAMP_QUERY                       : {}\n  \
         FLOAT32_FILTERABLE                    : {}",
        limits.max_sampled_textures_per_shader_stage,
        limits.max_storage_buffers_per_shader_stage,
        limits.max_uniform_buffer_binding_size,
        limits.max_storage_buffer_binding_size / (1024 * 1024),
        limits.max_buffer_size / (1024 * 1024),
        features.contains(wgpu::Features::SUBGROUP),
        features.contains(wgpu::Features::TEXTURE_BINDING_ARRAY),
        features.contains(wgpu::Features::TIMESTAMP_QUERY),
        features.contains(wgpu::Features::FLOAT32_FILTERABLE),
    );

    let (device, _queue) = match pollster_block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("tp-bench-headless"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::downlevel_defaults().using_resolution(limits.clone()),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    })) {
        Ok(dq) => dq,
        Err(e) => {
            eprintln!("Failed to open wgpu device: {e}");
            return ExitCode::FAILURE;
        }
    };

    let t1 = Instant::now();
    let mut gpu_ok = 0usize;
    let mut gpu_fail = 0usize;

    for (name, src) in &modules {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
        });
        if let Some(err) = pollster_block_on(scope.pop()) {
            eprintln!("[WGPU FAIL] {name}: {err}");
            gpu_fail += 1;
        } else {
            gpu_ok += 1;
        }
    }

    println!(
        "\nNative wgpu shader module creation: {gpu_ok}/{} passed, {gpu_fail} failed ({:.1} ms)",
        modules.len(),
        t1.elapsed().as_secs_f64() * 1000.0
    );

    if naga_fail == 0 && gpu_fail == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// Minimal single-threaded future executor (avoids pulling in tokio/pollster for Phase 0).
fn pollster_block_on<F: std::future::Future>(fut: F) -> F::Output {
    use std::pin::pin;
    use std::task::{Context, Poll, Wake, Waker};

    struct NoopWaker;
    impl Wake for NoopWaker {
        fn wake(self: std::sync::Arc<Self>) {}
    }

    let waker = Waker::from(std::sync::Arc::new(NoopWaker));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}
