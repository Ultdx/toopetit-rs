//! What the fronds' pass reads of the scattered trees (`planner.ts:foliageGather`, `foliageMake`): the regions its job holds, never a
//! variant's voxels, and anchors made on a thread of their own.

use std::collections::BTreeSet;
use std::path::Path;

use tp_scene::{FsAssetSource, TerrainChunkJob, load_scene};

#[test]
fn the_fronds_trees_are_read_from_the_regions_held_and_their_anchors_made_apart() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let loaded = load_scene("test-forest", &FsAssetSource::new(scenes)).unwrap();
    let d = &loaded.description;
    let spec = d.terrain.clone().unwrap();
    let rules = spec.scatter.clone().unwrap();
    let want: Vec<bool> = rules.iter().map(|r| r.id.as_deref().is_some_and(|i| i.starts_with("e-") || i == "thicket")).collect();
    let mut job = TerrainChunkJob::new(spec.clone(), d.seed, d.prefabs.clone(), loaded.palette.clone());
    let [x, z] = [(137.96 - spec.origin[0]) * 100.0, (162.45 - spec.origin[2]) * 100.0];
    let far = 3000.0 + job.instance_reach();

    // (every instance of the rules around, column by column: those in reach, and those whose crown may be within 30 m; a tree's foot is
    // its box's corner, metres from its column)
    let (mut all, mut due) = (BTreeSet::new(), BTreeSet::new());
    let side = ((far + job.instance_reach()) / 64.0).ceil() as i32 + 1;
    let (cx, cz) = ((x / 64.0).floor() as i32, (z / 64.0).floor() as i32);
    for c in cx - side..=cx + side {
        for e in cz - side..=cz + side {
            for s in job.instances(c, e, Some(&want)) {
                let p = [0, 2].map(|a| (s.position[a] - spec.origin[a]) * 100.0);
                let id = job.instance_id(s.rule_index, c, e, s.index);
                if (p[0] - x).hypot(p[1] - z) <= far {
                    all.insert(id.clone());
                }
                let q = s.rotation * tp_math::DVec3::new(s.dims[0] as f64 * 0.5, 0.0, s.dims[2] as f64 * 0.5);
                if (p[0] + q.x - x).hypot(p[1] + q.z - z) <= 3000.0 + s.dims[0].max(s.dims[2]) as f64 * 0.5 {
                    due.insert(id);
                }
            }
        }
    }
    assert!(due.len() > 60, "{} trees around a tree to fell", due.len());

    // (nothing held, nothing placed: no tree; then a region a call until none is missing)
    let mut held = BTreeSet::new();
    let missing = job.instances_held(x, z, far, &want, 0, |s| {
        held.insert(s.id.clone());
    });
    assert!(missing > 20 && held.is_empty(), "{missing} regions missing, {} trees", held.len());
    let mut calls = 0;
    while job.instances_held(x, z, far, &want, 1, |_| {}) > 0 {
        calls += 1;
    }
    assert_eq!(calls, missing - 1);
    let mut near = Vec::new();
    job.instances_held(x, z, far, &want, 0, |s| near.push((s.id.clone(), s.rule_index, s.seed)));
    let ids: BTreeSet<String> = near.iter().map(|n| n.0.clone()).collect();
    let (lost, odd): (Vec<_>, Vec<_>) = (due.difference(&ids).collect(), ids.difference(&all).collect());
    assert!(lost.is_empty() && odd.is_empty(), "trees missing {lost:?}, trees out of reach {odd:?}");
    assert_eq!(ids.len(), near.len(), "a tree listed twice");

    // (one taken out of the terrain's tree is no longer listed)
    job.unstamped.insert(near[0].0.clone());
    let mut left = 0;
    job.instances_held(x, z, far, &want, 0, |_| left += 1);
    assert_eq!(left, near.len() - 1);

    // (the anchors: none until their thread replies, then those of the variant's generator)
    let keys: BTreeSet<(usize, i32)> = near.iter().map(|n| (n.1, n.2)).collect();
    let keys: Vec<(usize, i32)> = keys.into_iter().collect();
    assert!(keys.iter().all(|k| job.anchors_held(k.0, k.1).is_none()));
    let mut tries = 0;
    while !job.warm_anchors_detached(&keys) {
        tries += 1;
        assert!(tries < 2000, "the anchors never arrived");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(tries > 0, "the anchors were made by the call that asked for them");
    let mut other = TerrainChunkJob::new(spec, d.seed, d.prefabs.clone(), loaded.palette.clone());
    for &(r, s) in &keys {
        let made = job.anchors_held(r, s).expect("made").map(|a| a.to_vec());
        assert!(made.as_ref().is_some_and(|a| !a.is_empty()), "rule {r} has no anchors");
        assert_eq!(made, other.variant_anchors(r, s));
    }
}
