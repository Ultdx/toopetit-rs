//! The card's programs kept on the disk from a launch to the next. A driver keeps them itself, as long as it has room: full (1 GB on one machine, of
//! a hundred other programs), it makes every one again at each launch, and a game that opened in 8 s took 25.
//!
//! Every pipeline is made here (`Programs`), with the cache of its device where a window asked for one (`keep`). `TP_PROGRAMS=1` tells what
//! each took.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::Instant;

use crate::context::GpuContext;
use crate::error::RenderError;
use crate::shaders::ShaderLibrary;

/// Over this, what was kept is let go and made again: it holds every version of every program there has been.
const MOST: usize = 128 << 20;
/// What a file begins with: its own mark, then the size and the print of what follows. (The driver takes it as it is: never what is not whole.)
const MARK: &[u8; 8] = b"tp-prog1";

struct Kept {
    device: wgpu::Device,
    cache: wgpu::PipelineCache,
    file: PathBuf,
}

static KEPT: RwLock<Option<Kept>> = RwLock::new(None);
/// The pipelines made, and those made when the file was last written.
static MADE: AtomicU64 = AtomicU64::new(0);
static SAVED: AtomicU64 = AtomicU64::new(0);
/// When the last one was.
static LAST: Mutex<Option<Instant>> = Mutex::new(None);

/// The programs of `ctx` kept in folder `dir`, those of the launches before taken from there. Nothing where its driver has no such thing.
pub fn keep(ctx: &GpuContext, dir: &Path) {
    if !ctx.device.features().contains(wgpu::Features::PIPELINE_CACHE) {
        return;
    }
    let Some(name) = wgpu::util::pipeline_cache_key(&ctx.adapter.get_info()) else { return };
    let file = dir.join(name);
    let data = std::fs::read(&file).ok().and_then(|f| whole(&f).map(<[u8]>::to_vec)).filter(|d| d.len() <= MOST);
    // SAFETY: the bytes are those `save` had of `get_data`, whole (their print is checked); the driver lets go those of another card or driver.
    let cache = unsafe {
        ctx.device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("tp-programs"), data: data.as_deref(), fallback: true })
    };
    *KEPT.write().unwrap_or_else(|e| e.into_inner()) = Some(Kept { device: (*ctx.device).clone(), cache, file });
}

/// Called each frame: once no program has been made for two seconds, those made since the last time are written to the disk, on a thread.
pub fn tend() {
    if MADE.load(Ordering::Relaxed) != SAVED.load(Ordering::Relaxed) && LAST.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|t| t.elapsed().as_secs_f64() > 2.0) {
        save(false);
    }
}

/// The programs made since the last time written to the disk, on a thread, or here (`wait`: the window closes). Nothing to do when none was.
pub fn save(wait: bool) {
    let made = MADE.load(Ordering::Relaxed);
    if SAVED.swap(made, Ordering::Relaxed) == made {
        return;
    }
    let kept = KEPT.read().unwrap_or_else(|e| e.into_inner());
    let Some(Kept { cache, file, .. }) = &*kept else { return };
    let (cache, file) = (cache.clone(), file.clone());
    let write = move || {
        // (one at a time: two would write the same file)
        static ONE: Mutex<()> = Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(data) = cache.get_data() else { return };
        let mut out = Vec::with_capacity(data.len() + 24);
        out.extend_from_slice(MARK);
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(&print(&data).to_le_bytes());
        out.extend_from_slice(&data);
        // (two games at once: each its own part)
        let part = file.with_extension(format!("part{}", std::process::id()));
        let told = file.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(&part, &out)).and_then(|()| std::fs::rename(&part, &file));
        if let Err(e) = told {
            eprintln!("the card's programs not kept ({}): {e}", file.display());
        }
    };
    drop(kept);
    if wait {
        write();
    } else {
        let _ = std::thread::Builder::new().name("tp-programs".into()).spawn(write);
    }
}

/// What a file holds, if it is whole.
fn whole(file: &[u8]) -> Option<&[u8]> {
    let (head, data) = file.split_at_checked(24)?;
    let word = |k: usize| Some(u64::from_le_bytes(head[k..k + 8].try_into().ok()?));
    (&head[..8] == MARK && word(8)? == data.len() as u64 && word(16)? == print(data)).then_some(data)
}

/// FNV-1a by words of 8 bytes.
fn print(data: &[u8]) -> u64 {
    data.chunks(8).fold(0xcbf2_9ce4_8422_2325, |h, c| {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        (h ^ u64::from_le_bytes(w)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Something with programs of its own, made on a thread, with a library of shaders of its own ([`Apart::begin`]): a driver takes a core for as long as a second for each
/// program, one after the other. In the browser, made at once.
pub(crate) struct Apart<'s, T> {
    #[cfg(not(target_arch = "wasm32"))]
    made: std::thread::ScopedJoinHandle<'s, Result<(T, ShaderLibrary), RenderError>>,
    #[cfg(target_arch = "wasm32")]
    made: (Result<(T, ShaderLibrary), RenderError>, std::marker::PhantomData<&'s ()>),
}

impl<'s, T: Send + 's> Apart<'s, T> {
    pub fn begin(on: &'s std::thread::Scope<'s, '_>, dir: &Path, make: impl FnOnce(&mut ShaderLibrary) -> Result<T, RenderError> + Send + 's) -> Self {
        let mut own = ShaderLibrary::new(dir);
        let work = move || make(&mut own).map(|t| (t, own));
        #[cfg(not(target_arch = "wasm32"))]
        return Self { made: on.spawn(work) };
        #[cfg(target_arch = "wasm32")]
        {
            let _ = on;
            Self { made: (work(), std::marker::PhantomData) }
        }
    }

    /// Waited for; the shaders it loaded are `shaders`' too.
    pub fn end(self, shaders: &mut ShaderLibrary) -> Result<T, RenderError> {
        #[cfg(not(target_arch = "wasm32"))]
        let made = self.made.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
        #[cfg(target_arch = "wasm32")]
        let made = self.made.0;
        let (t, own) = made?;
        shaders.take(own);
        Ok(t)
    }
}

/// The making of pipelines, with what is kept of them.
pub(crate) trait Programs {
    fn compute_program(&self, d: &wgpu::ComputePipelineDescriptor<'_>) -> wgpu::ComputePipeline;
    fn render_program(&self, d: &wgpu::RenderPipelineDescriptor<'_>) -> wgpu::RenderPipeline;
}

impl Programs for wgpu::Device {
    fn compute_program(&self, d: &wgpu::ComputePipelineDescriptor<'_>) -> wgpu::ComputePipeline {
        with_cache(self, d.label, |cache| self.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { cache, ..d.clone() }))
    }

    fn render_program(&self, d: &wgpu::RenderPipelineDescriptor<'_>) -> wgpu::RenderPipeline {
        with_cache(self, d.label, |cache| self.create_render_pipeline(&wgpu::RenderPipelineDescriptor { cache, ..d.clone() }))
    }
}

fn with_cache<T>(device: &wgpu::Device, label: wgpu::Label<'_>, make: impl FnOnce(Option<&wgpu::PipelineCache>) -> T) -> T {
    static TOLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let cache = {
        let kept = KEPT.read().unwrap_or_else(|e| e.into_inner());
        kept.as_ref().filter(|k| k.device == *device).map(|k| k.cache.clone())
    };
    let began = Instant::now();
    let made = make(cache.as_ref());
    MADE.fetch_add(1, Ordering::Relaxed);
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
    if *TOLD.get_or_init(|| std::env::var_os("TP_PROGRAMS").is_some()) {
        eprintln!("program {:>8.1} ms  {}", began.elapsed().as_secs_f64() * 1000.0, label.unwrap_or("?"));
    }
    made
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_cut_short_or_changed_is_not_taken() {
        let data: Vec<u8> = (0..1001u32).map(|k| (k * 7) as u8).collect();
        let mut file = MARK.to_vec();
        file.extend_from_slice(&(data.len() as u64).to_le_bytes());
        file.extend_from_slice(&print(&data).to_le_bytes());
        file.extend_from_slice(&data);
        assert_eq!(whole(&file), Some(&data[..]));
        assert_eq!(whole(&file[..file.len() - 1]), None);
        assert_eq!(whole(&file[..9]), None);
        *file.last_mut().unwrap() ^= 1;
        assert_eq!(whole(&file), None);
    }
}
