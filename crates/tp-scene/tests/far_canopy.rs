//! What the far canopy and the default fronds read of a scene's trees (`TerrainChunkJob::canopy_rules`, `default_foliage`; the port's
//! own, Session 39): their crowns' cover as the placed trees give it, their kinds and colours.

use std::path::Path;

use tp_scene::{FsAssetSource, TerrainChunkJob, load_scene};

fn job_of(scene: &str) -> Option<(TerrainChunkJob, tp_scene::TerrainSpec, tp_voxel::Palette)> {
    let scenes = Path::new("C:/Development/Projects/test-voxel-engine/scenes");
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
    // (one rule a tree: the rocks, grass, flowers and bushes have no crown of the tree generator's, or are no tree)
    assert!(rules.iter().all(|c| scatter[c.rule_index].id.as_deref() != Some("rock")), "{rules:?}");
    let area = c.cover / scatter[tree].density;
    assert!((3.0..80.0).contains(&area), "a crown over {area} m²");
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
