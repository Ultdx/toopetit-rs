//! A game warns at its start when the shaders beside it are not those it was built with: a copy left from an older engine lost the graphics
//! card at the first frames (18/12), with nothing told before.

use std::path::Path;

use tp_game::host::stale_shaders;
use tp_game::shader_stamp::shaders_stamp;

#[test]
fn shaders_not_those_it_was_built_with_are_told() {
    let engine = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../shaders"));
    assert!(shaders_stamp(engine).is_some());
    assert_eq!(stale_shaders(engine), None, "the engine's own");
    // (a copy, its lines ended otherwise: the same)
    let copy = std::env::temp_dir().join(format!("tp-shader-stamp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&copy);
    std::fs::create_dir_all(&copy).unwrap();
    let mut first = None;
    for e in std::fs::read_dir(engine).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "wgsl") {
            let text = std::fs::read_to_string(&p).unwrap().replace("\r\n", "\n").replace('\n', "\r\n");
            std::fs::write(copy.join(p.file_name().unwrap()), text).unwrap();
            first.get_or_insert(p.file_name().unwrap().to_owned());
        }
    }
    assert_eq!(stale_shaders(&copy), None, "a copy");
    // (one of them changed, as an older engine's: told)
    let one = copy.join(first.unwrap());
    let text = std::fs::read_to_string(&one).unwrap();
    std::fs::write(&one, format!("{text}\n// another engine's\n")).unwrap();
    let told = stale_shaders(&copy).expect("told");
    assert!(told.contains("not those this program was built with"), "{told}");
    // (a folder with no shader: nothing told, the engine says what it misses)
    std::fs::remove_dir_all(&copy).unwrap();
    std::fs::create_dir_all(&copy).unwrap();
    assert_eq!(stale_shaders(&copy), None);
    std::fs::remove_dir_all(&copy).unwrap();
}
