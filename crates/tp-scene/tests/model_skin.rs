//! A model's skin (`models/skin.rs`): a mesh's weights kept through the voxels, the bake and the load; the shares worked out from a model's shape
//! when its file has none; and the surface made of them, whole wherever the model is, apart where two limbs only touch.

use std::path::Path;

use rustc_hash::FxHashMap;
use serde_json::json;
use tp_scene::models::bake::{bake, parse_bake_args};
use tp_scene::models::cells::GridBox;
use tp_scene::models::skin::{Shares, SkinCells, SkinMesh, Surface, decode, encode};
use tp_scene::models::{ModelData, SceneModelSpec, model_data, read_baked};

const SCENES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");

fn file() -> Vec<u8> {
    std::fs::read(Path::new(SCENES).join("models/humanoid.glb")).unwrap()
}

fn spec(more: serde_json::Value) -> SceneModelSpec {
    let mut spec = json!({ "id": "human", "url": "models/humanoid.glb", "interior": { "color": [0.42, 0.03, 0.02] } });
    spec.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    serde_json::from_value(spec).unwrap()
}

fn humanoid(more: serde_json::Value) -> ModelData {
    let spec = spec(more);
    let mut d = model_data(&file(), &spec, &mut |_| unreachable!()).unwrap();
    d.prepare(&spec).unwrap();
    d
}

fn surface(d: &ModelData, c: &SkinCells, group: &[u8], round: f64) -> SkinMesh {
    let lo: Vec<[i32; 3]> = d.parts.iter().map(|p| p.lo).collect();
    let parents: Vec<i32> = d.parts.iter().map(|p| p.parent).collect();
    Surface { bounds: c.bounds, cells: &c.cells, part: &c.part, shares: &|k| c.shares(k), group, parents: &parents, lo: &lo, smooth: &|_| true, round }.mesh()
}

/// Whether a surface has no open edge: each edge of a face walked the other way by another.
fn closed(m: &SkinMesh) -> bool {
    let mut edges: FxHashMap<(u32, u32), i32> = FxHashMap::default();
    for f in &m.faces {
        let c = f.corners.map(|c| c & 0xff_ffff);
        for i in 0..4 {
            let (a, b) = (c[i], c[(i + 1) % 4]);
            *edges.entry((a.min(b), a.max(b))).or_insert(0) += if a < b { 1 } else { -1 };
        }
    }
    edges.values().all(|&n| n == 0)
}

#[test]
fn shares_are_written_and_read_back() {
    let mut list = vec![(3u8, 0.2), (1, 0.5), (3, 0.1), (9, 0.15), (4, 0.04), (7, 0.01)];
    let s = Shares::of(&mut list).unwrap();
    assert_eq!((s.of, s.weight.iter().map(|&w| w as u32).sum::<u32>()), ([1, 3, 9, 4], 255), "the four greatest, 255 in all");
    let cells = vec![(0, Shares::whole(7)), (1, s), (200, Shares::whole(0)), (1_000_000, s)];
    assert_eq!(decode(&encode(&cells)).unwrap(), cells);
    assert!(decode("gA==").is_none(), "a text cut in the middle of a number");
}

/// The file's weights, through the voxels: the same shares whether the scene reads the model itself or its bake.
#[test]
fn a_meshs_weights_go_through_the_bake_and_the_load() {
    let d = humanoid(json!({ "skin": true }));
    let cells = d.skin_cells().unwrap();
    assert!(cells.blended() > 1500, "{} cells between two bones", cells.blended());
    let args: Vec<String> = ["humanoid.glb", "--id=human", "--interior=0.42,0.03,0.02", "--skin", "--joints=overlap"].map(String::from).to_vec();
    let baked = bake(&parse_bake_args(&args, &tp_voxel::Palette::new()).unwrap(), &mut |_| Ok(file()), &|| 0.0).unwrap();
    let mut b = read_baked(&baked.bytes, "human").unwrap().model;
    let kept = b.clone_skin_weights().unwrap();
    assert!(decode(&kept).unwrap().len() > 10_000, "its surface cells' bones are in the file");
    b.prepare(&SceneModelSpec::default()).unwrap();
    let after = b.skin_cells().unwrap();
    assert_eq!((after.bounds, &after.cells), (cells.bounds, &cells.cells));
    for k in 0..after.bounds.len() {
        assert_eq!(after.shares(k), cells.shares(k), "cell {:?}", after.bounds.cell(k));
    }
    // (sent to another machine with its joints overlapped already, as a server sends a model: the same skin again)
    let text = serde_json::to_string(&b).unwrap();
    let mut sent: ModelData = serde_json::from_str(&text).unwrap();
    sent.prepare(&SceneModelSpec::default()).unwrap();
    let sent = sent.skin_cells().unwrap();
    let differ = (0..after.bounds.len()).filter(|&k| after.cells[k] != 0 && after.shares(k) != sent.shares(k)).count();
    assert_eq!(differ, 0, "cells whose shares differ once sent");
}

/// Without the option nothing is kept, nor written: the files and the scenes as they were.
#[test]
fn a_model_without_a_skin_is_as_it_was() {
    let d = humanoid(json!({}));
    assert!(d.skin.is_none() && d.skin_cells().is_none());
    let text = serde_json::to_value(&d).unwrap();
    for key in ["skin", "joints", "cloth", "garments"] {
        assert!(text.get(key).is_none(), "{key}");
    }
}

/// A file with parts and no weights (a game's own cells): each joint shared over its limb's radius, the rest of a limb its part's alone.
#[test]
fn a_models_shape_tells_its_shares_where_its_file_has_none() {
    let mut d = humanoid(json!({}));
    d.prepare(&spec(json!({ "skin": true, "joints": "overlap" }))).unwrap();
    let c = d.skin_cells().unwrap();
    let part = |n: &str| d.parts.iter().position(|p| p.name == n).unwrap() as u8;
    let (thigh, calf) = (part("upLegL"), part("legL"));
    let pivot = tp_scene::models::cells::pivots(&d)[calf as usize].unwrap();
    let mut last = 0;
    // (down the leg through the knee: the calf's share from nothing to all; back by a cell's step at most, the cut between two parts is not flat)
    for y in -14..=14 {
        let at = [pivot[0] as i32, pivot[1] as i32 - y, pivot[2] as i32];
        let s = c.shares(c.bounds.at(at).unwrap());
        let (a, b) = (s.weight_of(thigh) as i32, s.weight_of(calf) as i32);
        assert!(a + b >= 254, "{y}: the thigh {a}, the calf {b}");
        assert!(b >= last - 30, "{y}: {b} after {last}");
        last = b;
    }
    let far = |y: i32| c.shares(c.bounds.at([pivot[0] as i32, pivot[1] as i32 + y, pivot[2] as i32]).unwrap());
    assert_eq!((far(14), far(-14)), (Shares::whole(thigh), Shares::whole(calf)), "away from the knee, one part alone");
}

#[test]
fn the_surface_is_whole_and_parts_what_only_touches() {
    let d = humanoid(json!({ "skin": true }));
    let c = d.skin_cells().unwrap();
    let one = vec![0u8; d.parts.len()];
    let m = surface(&d, &c, &one, 0.0);
    assert!(m.faces.len() > 15_000 && m.corners.len() < m.faces.len() * 3 / 2, "{} faces, {} corners", m.faces.len(), m.corners.len());
    assert!(closed(&m), "no hole between two faces");
    // (rounded: the same faces on the same corners, moved by less than a cell)
    let r = surface(&d, &c, &one, 1.0);
    assert_eq!(r.faces, m.faces);
    assert!(r.corners.iter().zip(&m.corners).all(|(a, b)| (0..3).all(|k| (a.at[k] - b.at[k]).abs() <= 32)) && r.corners != m.corners);
    // (a leg cut from the body: whole again, its own corners, none of the body's shares in them)
    let leg = d.parts.iter().position(|p| p.name == "legL").unwrap();
    let mut group = one.clone();
    group[leg] = 1;
    let cut = surface(&d, &c, &group, 0.0);
    assert!(closed(&cut) && cut.faces.len() > m.faces.len(), "{} faces after {}", cut.faces.len(), m.faces.len());
    for f in &cut.faces {
        let mine = (f.look >> 8 & 255) as usize == leg;
        for k in f.corners {
            let s = cut.corners[(k & 0xff_ffff) as usize];
            assert!((0..4).all(|i| s.weight[i] == 0 || (s.of[i] as usize == leg) == mine), "{s:?}");
        }
    }
}

/// Two limbs that touch at rest, each its own: a wall between them, no corner in common. A joint between them: no wall.
#[test]
fn two_limbs_that_touch_do_not_hold_together() {
    let bounds = GridBox { dims: [8, 4, 4] };
    let (cells, part): (Vec<u8>, Vec<u8>) = (0..bounds.len()).map(|k| (1u8, if bounds.cell(k)[0] < 4 { 1u8 } else { 2 })).unzip();
    let apart = |k: usize| Shares::whole(part[k] - 1);
    let joint = |k: usize| {
        let x = bounds.cell(k)[0] as f64;
        Shares::of(&mut vec![(0, 7.0 - x), (1, x)]).unwrap()
    };
    let make = |shares: &dyn Fn(usize) -> Shares| {
        Surface { bounds, cells: &cells, part: &part, shares, group: &[0, 0], parents: &[-1, 0], lo: &[[0; 3], [4, 0, 0]], smooth: &|_| false, round: 0.0 }.mesh()
    };
    let (a, j) = (make(&apart), make(&joint));
    let outside = 2 * (8 * 4 + 8 * 4 + 4 * 4);
    assert_eq!((a.faces.len(), j.faces.len()), (outside + 2 * 16, outside));
    assert!(closed(&a) && closed(&j));
    assert!(a.corners.iter().all(|c| c.weight[0] == 255), "no corner between the two");
}
