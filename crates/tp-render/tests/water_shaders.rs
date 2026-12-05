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
