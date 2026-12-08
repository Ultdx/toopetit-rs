//! The main thread's stack, 16 MB on Windows instead of its default 1 MB. Loading a scene nests the renderer's frames deep: on 6 December
//! 2026 the moved shadows' tracking took `tp-app`'s load past 1 MB ("thread 'main' has overflowed its stack" in every scene), where a test
//! thread has 2 MB and a Linux main thread 8 MB. Only the binaries are linked with it.
fn main() {
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("windows-msvc") {
        println!("cargo:rustc-link-arg-bins=/STACK:16777216");
    } else if target.contains("windows-gnu") {
        println!("cargo:rustc-link-arg-bins=-Wl,--stack,16777216");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
