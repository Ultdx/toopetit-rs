//! What the far canopy and the default fronds read of a scene's trees (`TerrainChunkJob::canopy_rules`, `default_foliage`; the port's
//! own, Session 39): their crowns' cover as the placed trees give it, their kinds and colours.

use std::path::Path;

use tp_scene::{FsAssetSource, TerrainChunkJob, load_scene};

fn job_of(scene: &str) -> Option<(TerrainChunkJob, tp_scene::TerrainSpec, tp_voxel::Palette)> {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return None;
    }
    let loaded = load_scene(scene, &FsAssetSource::new(scenes)).unwrap();
    let d = &loaded.description;
    let spec = d.terrain.clone().unwrap();
    let mut job = TerrainChunkJob::new(spec.clone(), d.seed, d.prefabs.clone(), loaded.palette.clone());
    job.warm_probe().unwrap();
    Some((job, spec, loaded.palette.clone()))
}

#[test]
fn the_canopy_covers_the_ground_as_the_trees_placed_there() {
    let Some((mut job, spec, _)) = job_of("mountains") else { return };
    let rules = job.canopy_rules();
    let scatter = spec.scatter.clone().unwrap();
    let tree = scatter.iter().position(|r| r.id.as_deref() == Some("tree")).unwrap();
    let c = rules.iter().find(|c| c.rule_index == tree).expect("the trees' rule in the canopy");
    // (what else is sown by density is read too, whatever it is made of)
    let by_density = scatter.iter().filter(|r| r.density > 0.0 && r.around.is_none() && r.points.as_ref().is_none_or(Vec::is_empty)).count();
    assert_eq!(rules.len(), by_density, "{rules:?}");
    let area = c.cover / scatter[tree].density;
    assert!(c.on.is_empty() == scatter[tree].on.is_none(), "the ground it grows on");
    assert!((3.0..120.0).contains(&area), "a crown over {area} m² as the stamping draws it");
    assert!(c.crown[0] > 0.0 && c.crown[0] < c.crown[1] && c.crown[1] <= c.max_dim as f64, "{c:?}");
    assert_eq!(c.base[1], 10_000.0, "below 100 m");

    // (the trees placed over 160 × 160 columns of the valley (102 m), against what the canopy's rule expects there: its density over
    // the columns whose base is within its bounds)
    let mask: Vec<bool> = (0..scatter.len()).map(|r| r == tree).collect();
    let (mut placed, mut expected) = (0usize, 0.0f64);
    for (x0, z0) in [(-384.0, -400.0), (-200.0, -300.0)] {
        let (cx0, cz0) = (((x0 - spec.origin[0]) / 0.64) as i32, ((z0 - spec.origin[2]) / 0.64) as i32);
        for cz in cz0..cz0 + 160 {
            for cx in cx0..cx0 + 160 {
                placed += job.instances(cx, cz, Some(&mask)).len();
                let (x, z) = (spec.origin[0] + (cx as f64 + 0.5) * 0.64, spec.origin[2] + (cz as f64 + 0.5) * 0.64);
                let Some(h) = job.pristine_height(x, z) else { continue };
                let base = (h - spec.origin[1]) * 100.0 - c.sink;
                if base >= c.base[0] && base <= c.base[1] {
                    expected += scatter[tree].density * 0.64 * 0.64;
                }
            }
        }
    }
    assert!(expected > 200.0, "{expected} trees expected: not a forest");
    let ratio = placed as f64 / expected;
    eprintln!("canopy: {c:?}; {placed} trees placed, {expected:.0} expected");
    assert!((0.85..1.15).contains(&ratio), "{placed} trees placed, {expected:.0} expected");
}

#[test]
fn a_scene_without_fronds_of_its_own_gets_its_trees_default_ones() {
    let Some((mut job, spec, palette)) = job_of("test-river") else { return };
    let look = job.default_foliage().expect("fronds for the trees");
    let scatter = spec.scatter.clone().unwrap();
    // (its one rule of trees, broadleaved, in its crown's colour; its bushes too, of the tree generator)
    let shape = look.rules.get("tree").expect("the trees' rule");
    let s = look.shapes.iter().find(|s| &s.id == shape).unwrap();
    assert_eq!(s.leaf, Some(tp_scene::fronds::LeafKind::Leaf));
    let traits = job.tree_traits();
    let r = scatter.iter().position(|r| r.id.as_deref() == Some("tree")).unwrap();
    let crown = traits[r].as_ref().unwrap().crown;
    let rgb = palette.look(palette.look_of(crown)).unwrap().color;
    for a in 0..3 {
        assert!((s.color[a] - rgb[a] * 0.92).abs() < 1e-9 && (s.tip.unwrap()[a] - rgb[a] * 1.3).abs() < 1e-9, "{s:?} {rgb:?}");
    }
    assert!(tp_scene::fronds::validate_foliage(&look, &scatter.iter().map(|r| r.id.as_deref().unwrap_or("")).collect::<Vec<_>>()).is_ok());

    // (test-forest's conifers in needles, its oaks in leaves, as its own look has them)
    let Some((mut job, _, _)) = job_of("test-forest") else { return };
    let look = job.default_foliage().unwrap();
    let kind = |id: &str| look.shapes.iter().find(|s| Some(&s.id) == look.rules.get(id)).and_then(|s| s.leaf);
    assert_eq!(kind("e-fir-01"), Some(tp_scene::fronds::LeafKind::Needle));
    assert_eq!(kind("e-pine-01"), Some(tp_scene::fronds::LeafKind::Needle));
    assert_eq!(kind("e-oak-01"), Some(tp_scene::fronds::LeafKind::Leaf));
    assert_eq!(kind("e-silver-birch-01"), Some(tp_scene::fronds::LeafKind::Leaf));
}

/// (a measure, not a check: the share of level 7's columns whose crowns the stamping draws, against the canopy's chance there)
#[test]
#[ignore]
fn the_stamped_crowns_cover_measured() {
    let Some((mut job, spec, _)) = job_of("mountains") else { return };
    let rules = job.canopy_rules();
    let c = rules[0].clone();
    let crown = c.entry;
    for k in [5u32, 6, 7] {
        let size = 16i32 << k;
        let (mut cols, mut crowned) = (0usize, 0usize);
        for (x0, z0) in [(-384.0, -400.0), (-200.0, -300.0)] {
            let at = |v: f64, o: f64| (((v - o) * 100.0) / size as f64).floor() as i32;
            let (bx0, bz0) = (at(x0, spec.origin[0]), at(z0, spec.origin[2]));
            let n = (10_000 / size).max(1);
            for bz in bz0..bz0 + n {
                for bx in bx0..bx0 + n {
                    let mid = [spec.origin[0] + (bx as f64 + 0.5) * size as f64 * 0.01, spec.origin[2] + (bz as f64 + 0.5) * size as f64 * 0.01];
                    let Some(h) = job.pristine_height(mid[0], mid[1]) else { continue };
                    let by = (((h - spec.origin[1]) * 100.0) / size as f64).floor() as i32;
                    let mut column = [false; 256];
                    for y in by - 1..=by + 2 {
                        let node = job.generate_node(k, bx, y, bz, true).unwrap();
                        if let tp_voxel::NodeContent::Detailed(cells) = node.content {
                            for (i, m) in cells.iter().enumerate() {
                                if *m == crown {
                                    column[(i & 15) + 16 * (i >> 8)] = true;
                                }
                            }
                        }
                    }
                    cols += 256;
                    crowned += column.iter().filter(|&&c| c).count();
                }
            }
        }
        eprintln!("level {k}: {:.3} of the columns crowned; the canopy's chance {:.3} ({c:?})", crowned as f64 / cols as f64, 1.0 - (-c.cover).exp());
    }
}

/// Plants that are models (`scenes/test-plants.json`): seen from above, each as wide and as high as it is, in the colour most of it shows.
#[test]
fn a_sown_model_is_read_from_above() {
    let Some((mut job, spec, palette)) = job_of("test-plants") else { return };
    let rules = job.canopy_rules();
    let scatter = spec.scatter.clone().unwrap();
    let of = |id: &str| {
        let r = scatter.iter().position(|r| r.id.as_deref() == Some(id)).unwrap();
        (scatter[r].density, rules.iter().find(|c| c.rule_index == r).unwrap_or_else(|| panic!("{id} not read")).clone())
    };
    for id in ["pine", "mastic-heath", "fescue"] {
        let (density, c) = of(id);
        let box_m2 = (c.max_dim as f64 * 0.01).powi(2);
        // (over half a cell of its first level, its crown as the stamping draws it, wider than it is)
        let most = if c.max_dim < 128 { box_m2 } else { box_m2 + 4.0 * 0.9 * 1.28 * (box_m2 / std::f64::consts::PI).sqrt() };
        assert!(c.cover > 0.0 && c.cover / density <= most, "{id}: {} m2 each, {} voxels at most: {c:?}", c.cover / density, c.max_dim);
        assert!(c.crown[0] >= 0.0 && c.crown[0] < c.crown[1] && c.crown[1] <= c.max_dim as f64 + 4.0 && c.width <= c.max_dim as f64 * 1.5 + 8.0, "{id}: {c:?}");
        let [r, g, b] = palette.look(palette.look_of(c.entry)).expect("its look").color;
        assert!(g > b && g > 0.6 * r, "{id} seen from above is of its leaves: {:?} {:?}", palette.material(c.entry).map(|m| m.id.clone()), [r, g, b]);
        assert_eq!((c.on.len(), c.slope), (0, [0.0, 90.0]));
    }
    assert!(of("pine").1.max_dim > of("mastic-heath").1.max_dim && of("mastic-heath").1.max_dim > of("fescue").1.max_dim);
}
