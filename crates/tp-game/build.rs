// The stamp of the engine's shaders this program is built with (`TP_SHADERS_STAMP`): a game warns at its start when those it reads are others.
include!("src/shader_stamp.rs");

fn main() {
    let dir = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../shaders");
    println!("cargo:rerun-if-changed={}", dir.display());
    println!("cargo:rerun-if-changed=src/shader_stamp.rs");
    println!("cargo:rustc-env=TP_SHADERS_STAMP={}", shaders_stamp(&dir).unwrap_or(0));
}
