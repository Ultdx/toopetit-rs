//! No plant is sown in the fresh water a game gives its land, but by a rule that asks for it (`inWater`); elsewhere each stands where it did.

use std::path::Path;

use tp_scene::{FreshWater, FsAssetSource, Lake, LoadedScene, River, ScatterInstance, TerrainChunkJob, load_scene};

fn sown(scene: &LoadedScene) -> (Vec<ScatterInstance>, TerrainChunkJob) {
    let d = &scene.description;
    let mut job = TerrainChunkJob::new(d.terrain.clone().unwrap(), d.seed, d.prefabs.clone(), scene.palette.clone());
    job.warm_probe().unwrap();
    let all = (0..40).flat_map(|cx| (0..40).map(move |cz| (cx, cz))).flat_map(|(cx, cz)| job.instances(cx, cz, None)).collect();
    (all, job)
}

#[test]
fn no_plant_is_sown_in_the_water() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("scenes not found: skipped");
    }
    let before = load_scene("test-plants", &FsAssetSource::new(dir)).unwrap();
    let (was, job) = sown(&before);
    assert!(was.len() > 200, "{} plants", was.len());
    let foot = |p: &ScatterInstance| {
        let m = glam::DVec3::from(p.position) + p.rotation * glam::DVec3::new(p.dims[0] as f64 * 0.005, 0.0, p.dims[2] as f64 * 0.005);
        [m.x, m.z]
    };
    // A river from one corner of what was sown to the other, 4 m wide; a pool in its middle; their water 30 cm over the ground of their middle.
    let (lo, hi) = was.iter().map(foot).fold(([f64::MAX; 2], [f64::MIN; 2]), |(a, b), p| ([a[0].min(p[0]), a[1].min(p[1])], [b[0].max(p[0]), b[1].max(p[1])]));
    let ground = |x: f64, z: f64| job.height_at_world(x, z).unwrap();
    let points: Vec<[f64; 4]> = (0..=40)
        .map(|k| {
            let t = f64::from(k) / 40.0;
            let (x, z) = (lo[0] + t * (hi[0] - lo[0]), lo[1] + t * (hi[1] - lo[1]));
            [x, z, ground(x, z) + 0.3, 2.0]
        })
        .collect();
    let mid = [0.25 * lo[0] + 0.75 * hi[0], 0.75 * lo[1] + 0.25 * hi[1]];
    let pool = Lake { contour: vec![[mid[0] - 4.0, mid[1] - 4.0], [mid[0] + 4.0, mid[1] - 4.0], [mid[0] + 4.0, mid[1] + 4.0], [mid[0] - 4.0, mid[1] + 4.0]], level: ground(mid[0], mid[1]) + 0.3 };
    let mut scene = before.clone();
    scene.give_fresh_water(FreshWater { rivers: vec![River { points }], lakes: vec![pool] }).unwrap();
    let water = scene.description.terrain.as_ref().unwrap().water.clone().unwrap();
    let wet = |p: &ScatterInstance| {
        let [x, z] = foot(p);
        water.over(x, z).is_some_and(|(level, _)| ground(x, z) < level)
    };

    let (now, _) = sown(&scene);
    let key = |p: &ScatterInstance| (p.rule_index, p.seed, p.position.map(f64::to_bits));
    let stays: Vec<_> = was.iter().filter(|p| !wet(p)).map(key).collect();
    let drowned = was.len() - stays.len();
    println!("{} plants, {drowned} of them in the water", was.len());
    assert!(drowned >= 10, "{drowned} in the water");
    assert!(now.iter().map(key).eq(stays), "{} sown, {} were dry", now.len(), was.len() - drowned);

    // (the rule that asks for it has its own there as before)
    let rule = was.iter().find(|p| wet(p)).unwrap().rule_index;
    scene.description.terrain.as_mut().unwrap().scatter.as_mut().unwrap()[rule].in_water = Some(true);
    let (now, _) = sown(&scene);
    assert!(now.iter().map(key).eq(was.iter().filter(|p| p.rule_index == rule || !wet(p)).map(key)));
}
