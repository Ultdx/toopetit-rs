//! The water's shaders share one block, from `fn whash` to the end of `waterShade`: the sea, the columns, the basins, the lava and the
//! view from under the water draw the same water. WGSL has no includes, so each holds a copy, and this test keeps the copies the same.

use std::path::Path;

fn block(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders").join(format!("{name}.wgsl"));
    let s = std::fs::read_to_string(&path).unwrap().replace("\r\n", "\n");
    let a = s.find("fn whash(").expect("fn whash");
    let w = s.find("fn waterShade(").expect("fn waterShade");
    let b = s[w..].find("\n}\n").expect("waterShade's end") + w + 3;
    s[a..b].to_string()
}

#[test]
fn the_water_shaders_share_one_block() {
    let sea = block("sea");
    for name in ["water", "basin", "lava", "under"] {
        assert!(block(name) == sea, "{name}.wgsl's water block differs from sea.wgsl's: copy it over");
    }
}

/// Each water shader parses and validates (naga, as the renderer does before it hands one to wgpu): a capture with a broken one stops at
/// its first frame, after the scene's load.
#[test]
fn the_water_shaders_validate() {
    for name in ["sea", "water", "basin", "lava", "under"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders").join(format!("{name}.wgsl"));
        let code = std::fs::read_to_string(&path).unwrap();
        if let Err(e) = tp_render::shaders::ShaderLibrary::validate_wgsl(name, &code) {
            panic!("{name}.wgsl: {e}");
        }
    }
}
