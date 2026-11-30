//! Floating bodies float (`VoxelWorld::float_points`, the oracle's `floatPoints` and the buoyancy of `PhysicsWorld.step`): the barque
//! of the oracle's `test-mer`, dropped from 1 m over the sea, sank to its floor (nothing applied the water's push). Measured as the
//! oracle's `water-bench.mjs --scenes=flottaison` measures it, from 5 to 20 s: its draft (the water's level at its centre less its
//! bottom, on average), its least freeboard (its top over the water) and its greatest heel. The oracle: draft 12.6 cm, freeboard
//! 22.7 cm, heel 31.4°, 43.3 kg (30/11/2026).

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{FIXED_DT, VoxelWorld};

#[test]
fn the_barque_floats_on_the_sea_as_in_the_oracle() {
    let dir = Path::new("C:/Development/Projects/test-voxel-engine/scenes");
    if !dir.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-mer", &FsAssetSource::new(dir)).unwrap());
    let id = w.objects.iter().find(|(_, o)| o.name == "barque" || o.name == "Barque").map(|(id, _)| id).unwrap();
    let (mut draft, mut n, mut freeboard, mut heel) = (0.0, 0, f64::INFINITY, 0.0f64);
    for s in 0..1200 {
        w.step(FIXED_DT);
        if s < 300 {
            continue;
        }
        let o = &w.objects[id];
        let (lo, hi) = o.world_aabb();
        let level = w.water_level_at((lo.x + hi.x) / 2.0, (lo.z + hi.z) / 2.0).unwrap_or(f64::NAN);
        draft += level - lo.y;
        n += 1;
        freeboard = freeboard.min(hi.y - level);
        heel = heel.max((o.rotation * DVec3::Y).y.min(1.0).acos().to_degrees());
    }
    let draft = draft / n as f64 * 100.0;
    let freeboard = freeboard * 100.0;
    eprintln!("draft {draft:.1} cm, freeboard {freeboard:.1} cm, heel {heel:.1}°, mass {:.1} kg (the oracle: 12.6, 22.7, 31.4°, 43.3)", w.objects[id].mass);
    assert!((draft - 12.6).abs() < 4.0, "draft {draft:.1} cm against the oracle's 12.6");
    assert!(freeboard > 10.0, "least freeboard {freeboard:.1} cm (the oracle: 22.7)");
    assert!(heel < 45.0, "greatest heel {heel:.1}° (the oracle: 31.4)");
}
