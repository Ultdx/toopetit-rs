//! `tp-bake` — a model baked off line (the oracle's `scripts/bake-model.mjs`): a `.fbx` or `.glb` voxelised once into a `voxel-model/1`
//! file, gzipped, that a scene reads instead of its model (`models: [{ "id": …, "baked": "models/x.vox.json.gz" }]`).
//!
//!   tp-bake <model.fbx|.glb> --id=name [--out=models/name.vox.json.gz]
//!     [--clips=idle=Idle.fbx,walk=Walking.fbx:inPlace,run=Running.fbx:inPlace] [--scale=1] [--cell=0.01] [--colors=16] [--min-cells=64]
//!     [--matter=plastic] [--interior=0.42,0.03,0.02[:matter[:skin]]] [--anchors=hat:head:0,0.18,0;weapon:handR:0.02,0,0.05]
//!     [--groups=skin:head,handL,handR;cloth:*] [--mask=mask.png:skin=#e0b090,cloth=#3050a0] [--compress=0.5,1] [--setup=setup.json]
//!     [--joints=overlap] [--skin] [--round=0..1] [--cloth='[{"part":"skirt","pin":"hips"}]']
//!
//! Clips' files, the mask and anchors' points are relative to the model's folder; an anchor's point is in metres in its part, from its
//! corner; a group is the colours whose cells lie mostly in its parts, `*` every colour no other group took; `--mask` an image over the
//! same texture coordinates whose colours name the groups; `--compress=degrees,mm` drops the clips' keys their neighbours' interpolation
//! gives within that; `--setup` a game's setup (`tp_voxel::Setup` as JSON: its matters, looks and paints in their order), so that
//! `--matter` may name one of its matters. `--joints`, `--skin`, `--cloth`: no gap at its joints, the mesh's own skin weights
//! kept, parts (or materials) that hang (`docs/architecture/characters.md`). The work is `tp_scene::models::bake` (no file system there); this tool
//! reads and writes the files.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use tp_scene::SceneError;
use tp_scene::models::bake::{bake, parse_bake_args};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tp-bake: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), SceneError> {
    // (a game's setup first: its matters are what `--matter` may name)
    let palette = match args.iter().find_map(|a| a.strip_prefix("--setup=")) {
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|e| SceneError::validation(format!("--setup {path}: {e}")))?;
            let setup: tp_voxel::Setup = serde_json::from_str(&text).map_err(|e| SceneError::validation(format!("--setup {path}: {e}")))?;
            setup.palette().map_err(|e| SceneError::validation(format!("--setup {path}: {e}")))?
        }
        None => tp_voxel::Palette::new(),
    };
    let a = parse_bake_args(args, &palette)?;
    let file = PathBuf::from(&a.file);
    let dir = file.parent().map(Path::to_path_buf).unwrap_or_default();
    let dir = if dir.as_os_str().is_empty() { PathBuf::from(".") } else { dir };
    let out = a.out.as_ref().map_or_else(|| dir.join(format!("{}.vox.json.gz", a.id)), PathBuf::from);
    let mut read = |name: &str| -> Result<Vec<u8>, SceneError> {
        let p = dir.join(name);
        std::fs::read(&p).map_err(|e| SceneError::validation(format!("{}: {e}", p.display())))
    };
    let start = std::time::Instant::now();
    let now = move || start.elapsed().as_secs_f64() * 1000.0;
    let baked = bake(&a, &mut read, &now)?;
    std::fs::write(&out, &baked.bytes).map_err(|e| SceneError::validation(format!("{}: {e}", out.display())))?;
    let mut summary = baked.summary;
    summary["out"] = serde_json::json!(out.display().to_string());
    println!("{summary}");
    Ok(())
}
