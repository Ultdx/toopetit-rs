//! The matter a blast strikes in a regional object (`matterNear`): golden `tools/oracle/dump_regional_matter.mjs`
//! (`tests/data/regional/matter-golden.json`), 183 cases in `big-city`'s building 10: the nearest, and the nearest that breaks into
//! blocks (a window's glass passed over), nothing generated for it.

use std::path::Path;
use std::sync::Arc;

use glam::DVec3;
use serde_json::Value;
use tp_math::IVec3;
use tp_scene::{FsAssetSource, load_scene, object_generator};
use tp_voxel::RegionalVolume;
use tp_world::regional::matter_near;

#[test]
fn the_matter_a_blast_strikes_is_the_oracles() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/regional/matter-golden.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let loaded = load_scene("big-city", &FsAssetSource::new(scenes)).unwrap();
    let spec = loaded.description.objects.iter().find(|o| o.id == "building-10").unwrap();
    let (g, _, dims) = object_generator(&loaded.description, &loaded.palette, spec).unwrap();
    let v = RegionalVolume::new(IVec3::from_array(dims), Arc::new(g), std::iter::empty());
    let palette = &loaded.palette;
    let breaks = |m: u8| palette.material(m).is_some_and(|x| x.fracture.is_some());
    let mine: Vec<u64> = (0..palette.len().min(256)).filter(|&i| breaks(i as u8)).map(|i| i as u64).collect();
    let theirs: Vec<u64> = golden["breaks"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    assert_eq!(mine, theirs, "the matters that break");
    let mut wrong = Vec::new();
    for c in golden["cases"].as_array().unwrap() {
        let p = DVec3::new(c[0][0].as_f64().unwrap(), c[0][1].as_f64().unwrap(), c[0][2].as_f64().unwrap());
        let reach = c[1].as_f64().unwrap();
        let any = matter_near(&v.regional, &v.volume, p, reach, &|_| true, false);
        let broken = matter_near(&v.regional, &v.volume, p, reach, &breaks, true);
        if [u64::from(any), u64::from(broken)] != [c[2].as_u64().unwrap(), c[3].as_u64().unwrap()] {
            wrong.push(format!("{p} within {reach}: {any}, {broken} against {}, {}", c[2], c[3]));
        }
    }
    assert!(wrong.is_empty(), "{} of them:\n{}", wrong.len(), wrong.join("\n"));
    assert!(v.regional.known.is_empty(), "nothing generated");
}
