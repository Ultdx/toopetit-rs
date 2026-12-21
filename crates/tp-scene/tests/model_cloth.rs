//! A model's cloth (`models/cloth.rs`): out of the model's parts as it is read, so that no world has it; its grid laid on its cells, hung from its
//! upper edge; the limbs it rests on; and the same through the bake.

use std::path::Path;

use serde_json::json;
use tp_scene::models::bake::{bake, parse_bake_args};
use tp_scene::models::cloth::{ClothRest, MAX_CAPSULES, rest};
use tp_scene::models::{ModelData, SceneModelSpec, model_data, read_baked};

const MODELS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes/models");

fn file(name: &str) -> Vec<u8> {
    std::fs::read(Path::new(MODELS).join(name)).unwrap()
}

/// The dressed character of `scenes/test-cloth.json`, not prepared yet.
fn dressed() -> ModelData {
    read_baked(&file("dressed.vox.json.gz"), "dressed").unwrap().model
}

fn prepared(more: serde_json::Value) -> Result<ModelData, String> {
    let mut d = dressed();
    d.prepare(&serde_json::from_value(more).unwrap()).map_err(|e| e.to_string())?;
    Ok(d)
}

fn hung(d: &ModelData, part: &str) -> ClothRest {
    let g = d.garments.iter().find(|g| g.cells.name == part).unwrap();
    let entries: [u8; 256] = std::array::from_fn(|k| k as u8);
    rest(d, g, &entries, &|_| true).unwrap()
}

/// A model of the scene's shape, its parts' names and its whole box's cells.
fn cells(d: &ModelData) -> u64 {
    d.bricks(None).values().map(|b| b.iter().filter(|&&c| c != 0).count() as u64).sum()
}

#[test]
fn a_models_cloth_leaves_its_parts() {
    let raw = dressed();
    let d = prepared(json!({ "id": "dressed", "joints": "cut" })).unwrap();
    assert_eq!(d.garments.iter().map(|g| g.cells.name.as_str()).collect::<Vec<_>>(), ["skirt", "cape"]);
    assert_eq!(d.parts.len() + 2, raw.parts.len());
    assert!(d.parts.iter().all(|p| p.name != "skirt" && p.name != "cape"), "no part of it left for a world to make an object of");
    for (p, part) in d.parts.iter().enumerate() {
        let of = raw.parts.iter().find(|r| r.name == part.name).unwrap();
        let parent = |d: &ModelData, p: i32| usize::try_from(p).ok().map(|p| d.parts[p].name.clone());
        assert_eq!(parent(&d, part.parent), parent(&raw, of.parent), "{}: the same parent, numbered again", part.name);
        assert!(part.parent < p as i32);
    }
    assert_eq!(d.garments.iter().map(|g| d.parts[g.pin].name.as_str()).collect::<Vec<_>>(), ["hips", "spine1"]);
    assert_eq!(cells(&d), cells(&raw), "the whole model's cells, its cloth with them, as they were");
    // (sent to another machine as a server sends it: the same)
    let mut sent: ModelData = serde_json::from_str(&serde_json::to_string(&d).unwrap()).unwrap();
    sent.prepare(&SceneModelSpec::default()).unwrap();
    assert_eq!(sent, d);
}

/// Parts taken out from the middle of the list: what they carried goes to their parent, every number after them moves.
#[test]
fn the_parts_after_a_cloth_are_numbered_again() {
    let d = prepared(json!({ "id": "dressed", "joints": "cut", "cloth": [{ "part": "upLegL" }, { "part": "spine1", "pin": "upLegR" }] })).unwrap();
    let raw = dressed();
    let name = |p: i32| usize::try_from(p).ok().map(|p| d.parts[p].name.as_str());
    let of = |n: &str| d.parts.iter().find(|p| p.name == n).unwrap().parent;
    assert_eq!(d.parts.len() + 2, raw.parts.len());
    assert_eq!((name(of("legL")), name(of("legR"))), (Some("hips"), Some("upLegR")));
    assert_eq!(name(of("head")), Some("hips"), "what the second one carried, to its own parent");
    assert_eq!(d.garments.iter().map(|g| name(g.pin as i32).unwrap()).collect::<Vec<_>>(), ["hips", "upLegR"]);
}

#[test]
fn what_cannot_be_cloth_is_told() {
    let why = |cloth: serde_json::Value| prepared(json!({ "id": "dressed", "cloth": [cloth] })).unwrap_err();
    assert!(why(json!({ "part": "tail" })).contains("no such part"));
    assert!(why(json!({ "part": "skirt", "pin": "tail" })).contains("no part tail"));
    assert!(why(json!({ "part": "skirt", "pin": "skirt" })).contains("another part"));
    assert!(why(json!({ "part": "skirt", "grid": [64, 64] })).contains("512 nodes"));
    assert!(why(json!({ "part": "skirt", "grid": [2, 10] })).contains("grid"));
    assert!(why(json!({ "part": "skirt", "wind": 1.5 })).contains("wind"));
    assert!(why(json!({ "part": "skirt", "collide": ["tail"] })).contains("no part tail"));
}

/// The grid at rest: its first row along the upper edge (the pins), its columns down to the foot, every corner of the surface on it.
#[test]
fn the_grid_is_laid_on_the_cells_and_hung_from_the_upper_edge() {
    let d = prepared(json!({ "id": "dressed" })).unwrap();
    for (part, closed) in [("skirt", true), ("cape", false)] {
        let r = hung(&d, part);
        let g = &d.garments.iter().find(|g| g.cells.name == part).unwrap().cells;
        let [nu, nv] = r.grid;
        assert_eq!((r.closed, r.nodes.len(), r.sewn.len()), (closed, nu * nv, nu), "{part}");
        let (top, foot) = ((g.lo[1] + g.dims[1]) as f64, g.lo[1] as f64);
        let spaced = (top - foot) / (nv - 1) as f64;
        for i in 0..nu {
            let (first, last) = (&r.nodes[i], &r.nodes[i + nu * (nv - 1)]);
            assert!(first.at[1] > top - spaced && first.down == 0.0, "{part}: its first row at the top: {first:?}");
            assert!(last.at[1] < foot + spaced, "{part}: its last row at the foot: {last:?}");
            assert!((last.down - (top - foot)).abs() < 0.25 * (top - foot), "{part}: a column as long as it: {}", last.down);
            for j in 1..nv {
                assert!(r.nodes[i + nu * j].down > r.nodes[i + nu * (j - 1)].down);
            }
        }
        for s in &r.sewn {
            assert_eq!(s.iter().map(|(_, w)| w as u32).sum::<u32>(), 255, "{part}: sewn to the skin");
        }
        for c in &r.corners {
            assert!((0.0..=nu as f32).contains(&c.u) && (-1.0..=nv as f32).contains(&c.v), "{part}: {c:?}");
        }
        // (its faces: those that look out and those that look to its wearer, about as many of each)
        let inward = r.faces.iter().filter(|f| f.look >> 8 & 255 == 1).count();
        assert!((0.2..0.6).contains(&(inward as f64 / r.faces.len() as f64)), "{part}: {inward} of {} look in", r.faces.len());
    }
}

#[test]
fn a_cloth_rests_on_the_limbs_under_it_and_on_what_is_worn_there() {
    let d = prepared(json!({ "id": "dressed" })).unwrap();
    let (skirt, cape) = (hung(&d, "skirt"), hung(&d, "cape"));
    let parts = |r: &ClothRest| r.capsules.iter().map(|c| d.parts[c.part].name.as_str()).collect::<Vec<_>>();
    for leg in ["upLegL", "upLegR", "legL", "legR", "hips"] {
        assert!(parts(&skirt).contains(&leg), "{leg}: {:?}", parts(&skirt));
    }
    assert!(parts(&cape).contains(&"spine1") && parts(&cape)[0] == "hips", "the skirt first, carried by the hips: {:?}", parts(&cape));
    assert!(parts(&cape).contains(&"legL") && !parts(&cape).contains(&"head"), "what it hangs over, not what is over it: {:?}", parts(&cape));
    assert_eq!((skirt.over, cape.over), (0, 1), "the cape over the skirt");
    for (name, r) in [("skirt", &skirt), ("cape", &cape)] {
        let n = r.capsules.len();
        assert!(n <= MAX_CAPSULES && r.clear.len() == n * r.nodes.len());
        for (k, node) in r.nodes.iter().enumerate() {
            for (c, cap) in r.capsules.iter().enumerate() {
                let (away, radius) = cap.away(node.at);
                let least = radius + r.clear[k * n + c] as f64;
                assert!(away >= least - 1e-3, "{name}: at rest nothing pushes it: node {k}, {away:.2} cells from limb {c}, held {least:.2} off");
            }
        }
    }
}

/// `humanoid.glb` with the last `share` of its triangles of a second material, `velvet`.
fn two_materials(share: f64) -> Vec<u8> {
    let b = file("humanoid.glb");
    let n = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let mut j: serde_json::Value = serde_json::from_slice(&b[20..20 + n]).unwrap();
    let mut velvet = j["materials"][0].clone();
    velvet["name"] = json!("velvet");
    j["materials"].as_array_mut().unwrap().push(velvet);
    let of = j["meshes"][0]["primitives"][0]["indices"].as_u64().unwrap() as usize;
    let mut tail = j["accessors"][of].clone();
    let all = tail["count"].as_u64().unwrap();
    let first = (all as f64 * (1.0 - share) / 3.0) as u64 * 3;
    let size = if tail["componentType"] == 5125 { 4 } else { 2 };
    tail["byteOffset"] = json!(tail["byteOffset"].as_u64().unwrap_or(0) + first * size);
    tail["count"] = json!(all - first);
    j["accessors"][of]["count"] = json!(first);
    let accessors = j["accessors"].as_array_mut().unwrap();
    accessors.push(tail);
    let at = accessors.len() - 1;
    let mut p = j["meshes"][0]["primitives"][0].clone();
    (p["indices"], p["material"]) = (json!(at), json!(1));
    j["meshes"][0]["primitives"].as_array_mut().unwrap().push(p);
    let mut text = serde_json::to_vec(&j).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');
    let rest = &b[20 + n..];
    let mut out = b[..8].to_vec();
    out.extend((20 + text.len() as u32 + rest.len() as u32).to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend(&b[16..20]);
    out.extend(text);
    out.extend(rest);
    out
}

/// `--cloth`: a part of the file, or the cells one of its materials colours; in the file baked, then out of its parts as it is read.
#[test]
fn a_cloth_goes_through_the_bake() {
    let args = |cloth: &str| ["humanoid.glb".to_string(), "--id=human".into(), "--skin".into(), format!("--cloth={cloth}")].to_vec();
    let made = |cloth: &str| {
        let spec = parse_bake_args(&args(cloth), &tp_voxel::Palette::new()).unwrap();
        bake(&spec, &mut |_| Ok(two_materials(0.2)), &|| 0.0).map(|b| read_baked(&b.bytes, "human").unwrap().model)
    };
    let mut d = made(r#"[{"part":"legL","grid":[8,6],"wind":0.7}]"#).unwrap();
    assert!(d.garments.is_empty() && d.parts.iter().any(|p| p.name == "legL"), "in the file a part, told to be cloth");
    d.prepare(&SceneModelSpec::default()).unwrap();
    assert_eq!((d.garments.len(), d.garments[0].cloth.grid, d.garments[0].cloth.wind), (1, [8, 6], 0.7));
    assert!(d.parts.iter().all(|p| p.name != "legL"));

    let plain = {
        let spec: SceneModelSpec = serde_json::from_value(json!({ "id": "human", "url": "humanoid.glb", "skin": true })).unwrap();
        model_data(&file("humanoid.glb"), &spec, &mut |_| unreachable!()).unwrap()
    };
    let mut d = made(r#"[{"part":"velvet","pin":"hips"}]"#).unwrap();
    d.prepare(&SceneModelSpec::default()).unwrap();
    let g = &d.garments[0];
    assert_eq!((g.cells.name.as_str(), d.parts[g.pin].name.as_str()), ("velvet", "hips"));
    assert!(g.cells.count > 500, "{} cells", g.cells.count);
    assert_eq!(d.parts.len(), plain.parts.len(), "no limb lost to it");
    assert_eq!(cells(&d), cells(&plain));
    assert!(made(r#"[{"part":"velvet"}]"#).is_err(), "a material has no part that carries it: one is asked for");
    assert!(made(r#"[{"part":"silk","pin":"hips"}]"#).is_err(), "neither a part nor a material");
}

#[test]
fn strands_preserve_bones_use_open_grids_and_refresh_cached_cells() {
    use tp_scene::models::cloth::{Garment, attach_garment, check_garment, detach_garment};
    let mut d = prepared(json!({ "id": "dressed" })).unwrap();
    let parts = d.parts.clone();
    let all = cells(&d);
    let mut g = detach_garment(&mut d, "cape").unwrap();
    let bare = cells(&d);
    assert!(bare < all);
    let plain = serde_json::to_value(&g).unwrap();
    assert!(plain.get("strands").is_none());
    assert!(!serde_json::from_value::<Garment>(plain).unwrap().strands);
    g.strands = true;
    g.cloth.closed = Some(false);
    let layer = serde_json::from_value::<Garment>(serde_json::to_value(&g).unwrap()).unwrap();
    assert_eq!(layer, g);
    for fix in 0..5 {
        let mut bad = g.clone();
        match fix {
            0 => bad.pin = usize::MAX,
            1 => bad.cloth.closed = Some(true),
            2 => bad.cloth.pin = Some("missing".into()),
            3 => bad.cloth.grid = [64, 64],
            _ => bad.cloth.stiffness = f64::NAN,
        }
        assert!(attach_garment(&mut d, bad).is_err());
    }
    attach_garment(&mut d, layer).unwrap();
    assert!(check_garment(&d, &g).is_err());
    assert_eq!(cells(&d), all);
    assert_eq!(d.parts, parts);
    let r = hung(&d, "cape");
    assert!(!r.closed);
    assert_eq!(r.sewn.len(), g.cloth.grid[0]);
    assert_eq!(r.nodes.len(), g.cloth.grid[0] * g.cloth.grid[1]);
}
