// What the shaders a program reads are: the engine's as they were when it was built, or others. Also read by `build.rs` (`include!`): std alone,
// no inner doc comment.

/// A stamp of a folder's shaders: their names and their text, the lines' ends aside (FNV-1a). None: no shader there.
pub fn shaders_stamp(dir: &std::path::Path) -> Option<u64> {
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "wgsl"))
        .collect();
    if files.is_empty() {
        return None;
    }
    files.sort();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in &files {
        let name = p.file_name()?.to_str()?.as_bytes().to_vec();
        for b in name.into_iter().chain(std::fs::read(p).ok()?.into_iter().filter(|&b| b != b'\r')) {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    Some(h)
}
