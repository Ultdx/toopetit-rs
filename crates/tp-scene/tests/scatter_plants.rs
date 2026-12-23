//! What tells a scatter rule's plants apart (`scale`, `tint`, `align`), what of them stops what meets them (`solid`, `collider`), where
//! they grow (`zone` with `outside`, `densityZone`): on `scenes/test-plants.json`, its rules changed.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value, json};
use tp_math::{DVec3, IVec3};
use tp_scene::plants::{resized, retinted};
use tp_scene::{Contact, LoadedScene, MemoryAssetSource, SceneError, TerrainChunkJob, load_scene};
use tp_voxel::{Palette, SparseVolume};

fn scenes() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes")
}

/// `test-plants`, its rules changed by `f`.
fn plants_with(f: impl FnOnce(&mut Vec<Value>)) -> Result<LoadedScene, SceneError> {
    let mut scene: Value = serde_json::from_str(&std::fs::read_to_string(scenes().join("test-plants.json")).unwrap()).unwrap();
    f(scene["terrain"]["scatter"].as_array_mut().unwrap());
    let mut source = MemoryAssetSource::new();
    source.insert_bytes("plants.json", scene.to_string().into_bytes());
    for m in ["mastic", "young-pine", "fescue", "pebbles"] {
        let file = format!("models/{m}.vox.json.gz");
        source.insert_bytes(&file, std::fs::read(scenes().join(&file)).unwrap());
    }
    load_scene("plants", &source)
}

fn job_of(s: &LoadedScene) -> TerrainChunkJob {
    let mut job = TerrainChunkJob::new(s.description.terrain.clone().unwrap(), s.description.seed, s.description.prefabs.clone(), s.palette.clone());
    job.volumes = s.volumes.clone();
    job.warm_probe().unwrap();
    job
}

/// One rule alone, of a model, with these options.
fn rule(model: &str, options: Value) -> Value {
    let mut r = json!({ "id": "plant", "generator": { "type": "model", "params": { "model": model } }, "density": 0.4, "placeMode": "centre" });
    r.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
    r
}

fn alone(model: &str, options: Value) -> Result<LoadedScene, SceneError> {
    plants_with(|rules| *rules = vec![rule(model, options)])
}

const ALL: ([f64; 3], [f64; 3]) = ([11_000.0, -1e5, 9_000.0], [21_000.0, 1e5, 17_000.0]);

fn cells(v: &SparseVolume) -> Vec<([i32; 3], u8)> {
    let mut out = Vec::new();
    v.each(|x, y, z, m| out.push(([x, y, z], m)));
    out
}

/// How many pieces a volume is in, its cells touching by a face, an edge or a corner.
fn pieces(v: &SparseVolume) -> usize {
    let mut left: BTreeSet<[i32; 3]> = cells(v).into_iter().map(|c| c.0).collect();
    let mut n = 0;
    while let Some(first) = left.pop_first() {
        n += 1;
        let mut stack = vec![first];
        while let Some(c) = stack.pop() {
            for k in 0..27 {
                let q = [c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1];
                if left.remove(&q) {
                    stack.push(q);
                }
            }
        }
    }
    n
}

/// At every size a sheet a cell thick is one still, without a hole, a stalk that climbs by its corners stays whole, and a block grows as it
/// is asked.
#[test]
fn a_size_keeps_what_is_thin_whole() {
    let palette = Palette::new();
    let mut v = SparseVolume::new(IVec3::new(48, 48, 48));
    for x in 0..32 {
        for z in 0..32 {
            v.set(x, 20, z, 5);
        }
        // (a stalk by its corners, from the sheet up)
        v.set(x, (21 + x / 2).min(47), x, 4);
    }
    for (x, y, z) in (0..10).flat_map(|x| (0..10).flat_map(move |y| (0..10).map(move |z| (x, y, z)))) {
        v.set(36 + x, y, 36 + z, 3);
    }
    assert_eq!(pieces(&v), 2);
    for size in [0.5, 0.6, 0.77, 0.8, 0.95, 1.1, 1.25, 1.37, 1.6, 1.99, 2.0] {
        let r = resized(&v, size, &palette);
        let all = cells(&r);
        assert_eq!(pieces(&r), 2, "at {size}");
        // (the sheet: one cell in each column it reaches, every column of its square)
        let sheet: Vec<[i32; 3]> = all.iter().filter(|c| c.1 == 5).map(|c| c.0).collect();
        let (side, level) = (sheet.iter().map(|c| c[0]).max().unwrap() + 1, sheet[0][1]);
        assert!(sheet.iter().all(|c| c[1] == level), "at {size}: the sheet is at one height");
        let under = sheet.len() as i32 + all.iter().filter(|c| c.1 == 4 && c.0[1] == level).count() as i32;
        assert_eq!(under, side * side, "at {size}: a hole in the sheet");
        assert!((side as f64 - 32.0 * size).abs() <= 1.0, "at {size}: {side} wide");
        let block = all.iter().filter(|c| c.1 == 3).count() as f64;
        // (one cell stays one: ten are nine times the size, and one)
        assert!((block.cbrt() - (9.0 * size + 1.0)).abs() < 1.0, "at {size}: a block of {block} cells");
    }
}

/// Each variant has a size and a tint of its own, between those asked; what is drawn, at every level, and what the world holds are that plant.
#[test]
fn each_plant_has_its_size_and_its_tint() {
    let s = alone("mastic", json!({ "variants": 8, "scale": [0.6, 1.4], "tint": { "from": [0.7, 0.9, 0.8], "to": [1.4, 1.1, 0.9], "steps": 3, "of": ["mastic-dark", "mastic", "mastic-light"] } })).unwrap();
    let mut job = job_of(&s);
    let drawn = s.description.model_data["mastic"].dims;
    let found = job.instances_in(ALL.0, ALL.1);
    let mut dims = BTreeSet::new();
    let mut tints: BTreeMap<String, usize> = BTreeMap::new();
    for i in &found {
        if !dims.insert((i.seed, i.dims)) {
            continue;
        }
        let v = job.variant_volume(i.rule_index, i.seed, false).unwrap();
        assert_eq!(v.dims.to_array(), i.dims);
        let of = |cells: &[u8]| -> BTreeSet<String> {
            let ids = cells.iter().filter(|&&m| m != 0).map(|&m| s.palette.material(m).unwrap().id.clone());
            ids.filter(|id| id.starts_with("mastic")).map(|id| id.split_once('~').map_or("", |t| t.1).to_string()).collect()
        };
        let near = of(&cells(&v).iter().map(|c| c.1).collect::<Vec<u8>>());
        assert_eq!(near.len(), 1, "one tint a plant: {near:?}");
        for k in [1, 2, 3, 4, 5] {
            let far = job.variant_cells(i.rule_index, i.seed, 1 << k).unwrap();
            assert_eq!(of(&far.cells), near, "level {k}");
        }
        *tints.entry(near.into_iter().next().unwrap()).or_default() += 1;
    }
    assert_eq!(dims.len(), 8, "the variants that grow");
    assert_eq!(tints.len(), 3, "{tints:?}");
    let sizes: Vec<f64> = dims.iter().map(|d| d.1[1] as f64 / drawn[1] as f64).collect();
    let (least, most) = (sizes.iter().copied().fold(f64::MAX, f64::min), sizes.iter().copied().fold(0.0, f64::max));
    assert!((0.6..0.7).contains(&least) && (1.25..1.42).contains(&most), "{sizes:?}");
    // (a tinted entry is its own entry's matter: what burns, weighs, crumbles is the same)
    for m in s.palette.materials().iter().filter(|m| m.id.contains('~')) {
        let own = s.palette.material(s.palette.material_index(m.id.split('~').next().unwrap()).unwrap()).unwrap();
        assert_eq!((m.matter, m.density), (own.matter, own.density), "{}", m.id);
        assert_ne!(m.color, own.color);
    }
}

/// A scene's own entries stay where they were, whatever its rules tint; a tint two rules ask for is written once.
#[test]
fn tints_are_added_after_the_scenes_entries() {
    let tint = json!({ "from": [0.8, 0.8, 0.8], "to": [1.2, 1.2, 1.2], "of": ["mastic"] });
    let (plain, one) = (alone("mastic", json!({})).unwrap(), alone("mastic", json!({ "tint": tint })).unwrap());
    let both = plants_with(|r| {
        *r = vec![rule("mastic", json!({ "tint": tint })), rule("mastic", json!({ "id": "other", "tint": tint, "density": 0.1 }))];
    })
    .unwrap();
    let n = plain.palette.len();
    assert_eq!(&one.palette.materials()[..n], plain.palette.materials());
    // (three tints, that of the middle its own colour)
    assert_eq!((one.palette.len(), both.palette.len()), (n + 2, n + 2));
}

/// A rule's `sway` is its own plants' alone: those of another rule keep the matters they share as the scene has them; its tints sway as it says too.
#[test]
fn a_rules_sway_is_its_own_plants() {
    // (the scene's own leaves told to sway by 0.8)
    let mut scene: Value = serde_json::from_str(&std::fs::read_to_string(scenes().join("test-plants.json")).unwrap()).unwrap();
    for m in scene["palette"].as_array_mut().unwrap().iter_mut().filter(|m| m["matter"] == "foliage") {
        m["look"]["sway"] = json!(0.8);
    }
    let tint = json!({ "from": [0.8, 0.8, 0.8], "to": [1.2, 1.2, 1.2], "of": ["mastic"] });
    let still = json!({ "id": "still", "sway": 0, "density": 0.1 });
    let less = json!({ "id": "less", "sway": 0.25, "density": 0.1, "tint": tint, "variants": 6 });
    scene["terrain"]["scatter"] = json!([rule("mastic", json!({})), rule("mastic", still), rule("mastic", less)]);
    let mut source = MemoryAssetSource::new();
    source.insert_bytes("plants.json", scene.to_string().into_bytes());
    source.insert_bytes("models/mastic.vox.json.gz", std::fs::read(scenes().join("models/mastic.vox.json.gz")).unwrap());
    let s = load_scene("plants", &source).unwrap();
    let mut job = job_of(&s);
    let mut sways: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    let mut shapes: BTreeMap<usize, usize> = BTreeMap::new();
    for i in job.instances_in(ALL.0, ALL.1) {
        let v = job.variant_volume(i.rule_index, i.seed, false).unwrap();
        let told: BTreeSet<u8> = cells(&v).into_iter().map(|c| c.1).collect();
        shapes.insert(i.rule_index, cells(&v).len());
        let leaves = told.into_iter().filter(|m| s.palette.material(s.palette.matter_of(*m)).unwrap().id == "foliage");
        sways.entry(i.rule_index).or_default().extend(leaves.map(|m| (1000.0 * s.palette.look(s.palette.look_of(m)).unwrap().sway.unwrap_or(0.0)).round() as u32));
    }
    assert_eq!(sways, BTreeMap::from([(0, BTreeSet::from([800])), (1, BTreeSet::from([0])), (2, BTreeSet::from([200]))]));
    assert!(shapes.values().all(|n| *n == shapes[&0]), "the same plant but for that");
}

/// The same model is the same cells for every variant and every rule that scatters it: made and held once, at each size and tint.
#[test]
fn what_is_the_same_plant_is_made_once() {
    let s = plants_with(|r| *r = vec![rule("mastic", json!({})), rule("mastic", json!({ "id": "other", "solid": false, "density": 0.1 })), rule("mastic", json!({ "id": "sized", "variants": 2, "scale": [0.8, 1.2] }))]).unwrap();
    let mut job = job_of(&s);
    let found = job.instances_in(ALL.0, ALL.1);
    let mut held: Vec<Arc<SparseVolume>> = Vec::new();
    for i in &found {
        let v = job.variant_volume(i.rule_index, i.seed, false).unwrap();
        if !held.iter().any(|h| Arc::ptr_eq(h, &v)) {
            held.push(v);
        }
    }
    let seeds: BTreeSet<_> = found.iter().map(|i| (i.rule_index, i.seed)).collect();
    assert_eq!(seeds.len(), 18, "variants: 8, 8 and 2");
    assert_eq!(held.len(), 3, "volumes: the model, and two sizes of it");
}

/// On a slope, a mat of grass laid along it touches the ground at its four corners; upright, half of it was in the ground and half over it. And
/// the object it becomes stands where its cells were drawn.
#[test]
fn a_plant_lies_along_the_slope() {
    let off = |align: f64| -> (f64, usize) {
        let s = alone("fescue", json!({ "align": align, "slope": [14, 40], "variants": 3, "scale": [0.8, 1.3], "density": 0.2 })).unwrap();
        let mut job = job_of(&s);
        let o = DVec3::from_array(job.spec.origin);
        let found = job.instances_in(ALL.0, ALL.1);
        assert!(found.len() > 60, "{}", found.len());
        let mut far = 0.0;
        for i in &found {
            for (u, v) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                let p = DVec3::from_array(i.position) + i.rotation * (DVec3::new(u * i.dims[0] as f64, 0.0, v * i.dims[2] as f64) * 0.01);
                far += (p.y - job.height_at_world(p.x, p.z).unwrap()).abs() / (4 * found.len()) as f64;
            }
            if align == 0.0 {
                assert!(i.rotation.x == 0.0 && i.rotation.z == 0.0);
            }
        }
        // (stamped cell by cell, or moved as an object: the same voxels at the same place)
        let i = found.iter().max_by(|a, b| (a.rotation * DVec3::Y).y.total_cmp(&(b.rotation * DVec3::Y).y).reverse()).unwrap();
        let v = job.variant_volume(i.rule_index, i.seed, false).unwrap();
        let again = job.instance_of(&i.id, i.rule_index, i.seed, (i.col_x, i.col_z), i.position, i.rotation, i.dims);
        for a in 0..3 {
            assert!((again.lo[a] - i.lo[a]).abs() < 1e-6 && (again.hi[a] - i.hi[a]).abs() < 1e-6, "{:?} against {:?}", again.lo, i.lo);
        }
        let mut seen = 0;
        for (c, _) in cells(&v).into_iter().step_by(13) {
            let mid = DVec3::new(c[0] as f64 + 0.5, c[1] as f64 + 0.5, c[2] as f64 + 0.5);
            let p = (DVec3::from_array(i.position) + i.rotation * (mid * 0.01) - o) * 100.0;
            let d = DVec3::from_array(i.turn.to_plant((p.floor() + 0.5 - DVec3::from_array(i.p)).to_array())) - mid;
            assert!(d.length() < 0.87, "the cell drawn there reads a voxel {d:?} away");
            assert!((0..3).all(|a| p[a] > i.lo[a] - 1e-6 && p[a] < i.hi[a] + 1e-6), "out of its box");
            let b = p.floor().as_ivec3();
            assert!(job.instance_touches(i, b.as_dvec3().to_array(), (b.as_dvec3() + 1.0).to_array()));
            seen += 1;
        }
        (far, seen)
    };
    let (upright, laid) = (off(0.0), off(1.0));
    println!("the corners of a mat are {:.1} cm off the ground upright, {:.1} laid ({} cells read)", upright.0 * 100.0, laid.0 * 100.0, laid.1);
    assert!(laid.0 < 0.025 && laid.0 * 4.0 < upright.0);
}

/// The regions of the far levels and the world's columns place the same plants, whatever their options.
#[test]
fn regions_and_columns_place_the_same_plants() {
    let s = plants_with(|_| {}).unwrap();
    let (mut world, mut far) = (job_of(&s), job_of(&s));
    let mut seen = 0;
    for i in far.instances_in_lod([14_000.0, -1e5, 14_000.0], [16_500.0, 1e5, 16_500.0], 0, false) {
        let o = world.instances(i.col_x, i.col_z, None);
        let o = o.iter().find(|o| o.rule_index == i.rule_index && o.index == i.index).expect("its column has it");
        assert_eq!((i.position, i.rotation, i.seed, i.dims), (o.position, o.rotation, o.seed, o.dims), "{}", i.id);
        seen += 1;
    }
    assert!(seen > 200, "{seen}");
    // (taken out by its name, put back)
    let i = far.instances_in_lod([15_000.0, -1e5, 15_000.0], [15_300.0, 1e5, 15_300.0], 0, false).remove(0);
    let there = |job: &mut TerrainChunkJob| job.instances_in_lod(i.lo, i.hi, 0, false).iter().any(|x| x.id == i.id);
    assert!(there(&mut far) && far.unstamped.insert(i.id.clone()) && !far.unstamped.insert(i.id.clone()));
    assert!(!there(&mut far) && far.unstamped.remove(&i.id) && there(&mut far));
}

/// The same candidates in the same order, including a fixed point outside
/// its zone, where the region can reject every density draw for that rule.
#[test]
fn regions_keep_column_draws_across_zone_boundaries() {
    let scene = plants_with(|rules| {
        rules.clear();
        for i in 0..64 {
            let options = match i {
                0 => json!({"zone":"wood", "points":[[-128.0, -128.0, 0.0]]}),
                1 => json!({"outside":"wood"}),
                2 => json!({"densityZone":{"zone":"wood","share":[1, 0]}}),
                3 => json!({"densityZone":{"zone":"path"}}),
                _ => json!({"zone":"wood", "outside":"path"}),
            };
            let mut item = rule("mastic", options);
            item["id"] = json!(format!("tree-{i}"));
            item["density"] = json!(0.02);
            rules.push(item);
        }
    }).unwrap();
    let mut job = job_of(&scene);
    let some: Vec<bool> = (0..64).map(|i| i % 2 == 0).collect();
    for only in [None, Some(some.as_slice())] {
        for (rx, rz) in [(3, 3), (14, 14), (19, 16), (21, 12)] {
            let made = job.place_region(rx, rz, only);
            let mut at = 0;
            for z in 16 * rz..16 * rz + 16 {
                for x in 16 * rx..16 * rx + 16 {
                    for item in job.instances(x, z, only) {
                        let found = &made[at];
                        assert_eq!((found.col_x, found.col_z, found.rule_index, found.index), (x, z, item.rule_index, item.index));
                        assert_eq!((found.seed, found.position, found.rotation, found.dims), (item.seed, item.position, item.rotation, item.dims));
                        at += 1;
                    }
                }
            }
            assert_eq!(made.len(), at);
            if rx == 3 {
                assert!(made.iter().any(|i| i.rule_index == 0));
            }
        }
    }
}

/// A rule grows in its zone and out of the other; a zone scales its density from one share to the other, in proportion to its weight.
#[test]
fn zones_hold_together_and_scale_the_density() {
    let count = |options: Value| -> (BTreeMap<u8, usize>, usize) {
        let s = alone("pebbles", options).unwrap();
        let mut job = job_of(&s);
        let o = job.spec.origin;
        let probe = job.tree_relief(0, 0, 0).unwrap();
        let (mut by, mut on_path) = (BTreeMap::new(), 0);
        for i in job.instances_in([0.0, -1e5, 0.0], [32_000.0, 1e5, 32_000.0]) {
            // (the middle of its foot, where it was drawn)
            let foot = DVec3::from_array(i.position) + i.rotation * (DVec3::new(i.dims[0] as f64, 0.0, i.dims[2] as f64) * 0.005);
            let (x, z) = ((foot.x - o[0]) * 100.0, (foot.z - o[2]) * 100.0);
            *by.entry(probe.zone_weight("wood", x.floor(), z.floor()) / 86).or_default() += 1;
            on_path += (probe.zone_weight("path", x.floor(), z.floor()) > 250) as usize;
        }
        (by, on_path)
    };
    let (zone, crossed) = count(json!({ "density": 1.0, "zone": "wood" }));
    let (both, on_path) = count(json!({ "density": 1.0, "zone": "wood", "outside": "path" }));
    assert!(crossed > 100 && on_path < 10, "{crossed} of its zone on the path, {on_path} with the path out of it");
    let sum = |b: &BTreeMap<u8, usize>| b.values().sum::<usize>();
    assert!(sum(&both) < sum(&zone) && sum(&both) * 10 > sum(&zone) * 8);
    // (by thirds of the zone's weight, what a rule without a zone has there)
    let (plain, _) = count(json!({ "density": 1.0 }));
    let (scaled, _) = count(json!({ "density": 1.0, "densityZone": { "zone": "wood", "share": [1, 0.2] } }));
    let share = |k: u8| scaled.get(&k).copied().unwrap_or(0) as f64 / plain[&k] as f64;
    println!("shares where the wood is none, half, whole: {:.2} {:.2} {:.2}", share(0), share(1), share(2));
    assert!((share(0) - 1.0).abs() < 0.05 && (0.45..0.75).contains(&share(1)) && (0.18..0.4).contains(&share(2)));
}

/// What stops what meets a plant: nothing, its wood, a cylinder at the foot of its trunk as tall as its size says; what is left of it once cut.
#[test]
fn a_plants_contacts_are_its_rules() {
    let contact = |model: &str, options: Value| {
        let s = alone(model, options).unwrap();
        let mut job = job_of(&s);
        let i = job.instances_in(ALL.0, ALL.1).remove(0);
        let rules = job.contact_rules();
        let whole = job.variant_volume(i.rule_index, i.seed, false).unwrap();
        (job.variant_contact(i.rule_index, i.seed).unwrap(), rules[0].as_ref().map(|r| r.of_written(&whole)), whole, s)
    };
    assert!(matches!(contact("mastic", json!({})).0, Contact::Cells));
    assert!(matches!(contact("mastic", json!({ "solid": true })).0, Contact::Cells));
    for options in [json!({ "solid": false }), json!({ "collider": "none" })] {
        let (of, written, ..) = contact("mastic", options);
        assert!(matches!((of, written), (Contact::Nothing, Some(Contact::Nothing))));
    }
    // (its leaves by the matter they are painted on, tinted ones too)
    let (of, written, whole, s) = contact("mastic", json!({ "solid": { "except": ["foliage"] }, "tint": { "from": [0.5, 0.5, 0.5], "to": [0.6, 0.6, 0.6], "of": ["mastic"] } }));
    let Contact::Shape(wood) = of else { panic!("{of:?}") };
    let bark = s.palette.material_index("plant-bark").unwrap();
    assert!(wood.solid_count > 100 && wood.solid_count * 5 < whole.solid_count);
    assert!(cells(&wood).iter().all(|c| c.1 == bark));
    assert!(matches!(written, Some(Contact::Shape(v)) if v.solid_count == wood.solid_count));
    let (of, written, whole, s) = contact("young-pine", json!({ "collider": { "cylinder": [0.2, 1.5] }, "sink": 0.1, "variants": 1 }));
    let Contact::Shape(trunk) = of else { panic!("{of:?}") };
    let all = cells(&trunk);
    let (least, most) = (0..3).fold(([0; 3], [0; 3]), |(mut lo, mut hi), a| {
        (lo[a], hi[a]) = (all.iter().map(|c| c.0[a]).min().unwrap(), all.iter().map(|c| c.0[a]).max().unwrap() + 1);
        (lo, hi)
    });
    assert_eq!((least[1], most[1]), (0, 160), "from its sunk foot to 1.5 m over the ground");
    assert!((39..=41).contains(&(most[0] - least[0])) && (39..=41).contains(&(most[2] - least[2])));
    assert!(((least[0] + most[0]) / 2 - whole.dims.x / 2).abs() < 8, "about its trunk");
    assert_eq!(all[0].1, s.palette.material_index("pine-bark").unwrap());
    assert!(matches!(written, Some(Contact::Cells)), "cut, its cells say what is left of it");
}

/// What a rule may not ask stops the load, the rule and the reason told.
#[test]
fn wrong_options_are_told() {
    let said = |options: Value| alone("mastic", options).err().map_or_else(|| "accepted".into(), |e| e.to_string());
    for (options, words) in [
        (json!({ "scale": [0.2, 1.0] }), "scale"),
        (json!({ "scale": [1.2, 0.9] }), "scale"),
        (json!({ "scale": "big" }), "scale"),
        (json!({ "scale": [0.8, 1.2], "variants": 1 }), "variants"),
        (json!({ "tint": 2 }), "tint"),
        (json!({ "tint": { "from": [1, 1, 1] } }), "tint"),
        (json!({ "tint": { "from": [1, 1, 1], "to": [2, 2, 2], "steps": 40 } }), "steps"),
        (json!({ "tint": { "from": [1, 1, 1], "to": [2, 2, 2], "of": ["no-such-leaf"] } }), "no-such-leaf"),
        (json!({ "sway": -1 }), "sway"),
        (json!({ "solid": ["foliage"] }), "except"),
        (json!({ "solid": false, "collider": "none" }), "collider"),
        (json!({ "collider": "box" }), "cylinder"),
        (json!({ "collider": { "cylinder": [0.0, 1.0] } }), "cylinder"),
        (json!({ "align": 1.5 }), "align"),
        (json!({ "densityZone": { "zone": "nowhere" } }), "nowhere"),
        (json!({ "densityZone": { "zone": "wood", "share": [0, 3] } }), "share"),
        (json!({ "outside": "nowhere", "zone": "wood" }), "nowhere"),
    ] {
        let e = said(options.clone());
        assert!(e.contains(words), "{options}: {e}");
    }
    // (more tints than the palette holds)
    let e = plants_with(|r| {
        *r = (0..24)
            .map(|k| rule("mastic", json!({ "id": format!("m{k}"), "tint": { "from": [0.5, 0.5, 0.5], "to": [1.5 + 0.01 * k as f64, 1.0, 1.0], "steps": 8 } })))
            .collect();
    })
    .err()
    .expect("refused")
    .to_string();
    assert!(e.contains("palette") && e.contains("steps"), "{e}");
}

/// A tint changes what its pairs say and nothing else.
#[test]
fn retinted_changes_its_pairs_alone() {
    let mut v = SparseVolume::new(IVec3::splat(32));
    v.set_uniform(tp_voxel::BrickKey::new(1, 0, 0), 7);
    v.set(3, 3, 3, 7);
    v.set(4, 3, 3, 9);
    retinted(&mut v, &[(7, 12)]);
    assert_eq!([v.get(3, 3, 3), v.get(4, 3, 3), v.get(20, 5, 5), v.get(5, 3, 3)], [12, 9, 12, 0]);
}

/// What the regions' lists hold of each plant.
#[test]
fn a_plant_in_a_list_is_72_bytes() {
    assert_eq!(std::mem::size_of::<tp_scene::Plant>(), 72);
}

/// What each variant of the scene's plants costs: its cells made, held, and held on the card near the eye (`--ignored --nocapture`).
#[test]
#[ignore]
fn variants_cost() {
    for model in ["mastic", "young-pine", "fescue"] {
        for scale in [None, Some(0.6), Some(1.0), Some(1.35)] {
            let s = alone(model, scale.map_or(json!({ "variants": 1 }), |v| json!({ "variants": 1, "scale": [v, v] }))).unwrap();
            let mut job = job_of(&s);
            let i = job.instances_in(ALL.0, ALL.1).remove(0);
            // (another job, the volumes of the scene's not its own: nothing made yet)
            job.volumes = Default::default();
            let mut job = TerrainChunkJob::new(job.spec.clone(), job.seed, job.prefabs.clone(), job.palette.clone());
            let t = std::time::Instant::now();
            let v = job.variant_volume(i.rule_index, i.seed, false).unwrap();
            let grown = t.elapsed();
            let t = std::time::Instant::now();
            job.warm_variants(&[(i.rule_index, i.seed, true)]);
            let levels: usize = (1..=10).map(|k| job.variant_cells(i.rule_index, i.seed, 1 << k).unwrap()).map(|c| c.cells.len() + c.chance.as_ref().map_or(0, |c| c.len())).sum();
            println!(
                "{model} at {:>5}: {:?}, {:>6} cells, {:>4} bricks = {:>5} KB, levels {:>4} KB, on the card {:>5} KB; made in {:>5.1} ms, its levels in {:>5.1}",
                scale.map_or("own".into(), |s: f64| s.to_string()),
                v.dims.to_array(),
                v.solid_count,
                v.bricks.len(),
                v.bricks.len() * 4,
                levels / 1024,
                v.bricks.len() * 5,
                grown.as_secs_f64() * 1e3,
                t.elapsed().as_secs_f64() * 1e3,
            );
        }
    }
}
