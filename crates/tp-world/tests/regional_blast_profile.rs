//! Where a blast into a regional building goes (perf's hotspot #1: 160 to 350 ms a blast call in `big-city` and `fortress`):
//! `cargo test --release -p tp-world --test regional_blast_profile -- --ignored --nocapture`, the scenes in `TP_SCENES` (default
//! `big-city,fortress`). perf's walk without the GPU (`tp-bench gpu --dig-walk=20,1.5,blast`): from the scene's camera, a spiral of 0.6 m
//! steps around where it looks, a blast of 1.5 m and force 1,600 at the point each ray toward it meets, every 6 steps of the world, each
//! blast call and the steps between timed.

use std::path::Path;
use std::time::Instant;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, VoxelWorld};

#[test]
#[ignore]
fn where_a_blast_into_a_regional_building_goes() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let list = std::env::var("TP_SCENES").unwrap_or_else(|_| "big-city,fortress".into());
    for name in list.split(',') {
        let loaded = load_scene(name, &FsAssetSource::new(dir)).unwrap();
        let c = loaded.description.camera.as_ref().expect("an orbit camera");
        let target = DVec3::from_array(c.target);
        let cp = c.pitch.cos();
        let eye = target + DVec3::new(c.distance * c.yaw.sin() * cp, c.distance * c.pitch.sin(), c.distance * c.yaw.cos() * cp);
        let fwd = (target - eye).normalize();
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        w.focus = eye;
        let centre = w.raycast(eye, fwd, 300.0).map(|h| h.point).expect("the camera looks at something");
        eprintln!("{name}: the walk around {:.2?}, {} objects", centre.to_array(), w.objects.len());
        let (mut blasts, mut steps) = (Vec::new(), Vec::new());
        for f in 0..240usize {
            if f % 6 == 0 && f / 6 < 20 {
                let k = f / 6;
                let a = (k as f64).sqrt() * 3.6;
                let d = 0.6 * (k as f64).sqrt();
                let to = centre + DVec3::new(a.cos() * d, 0.0, a.sin() * d) - eye;
                if let Some(h) = w.raycast(eye, to.normalize(), 300.0) {
                    let t = Instant::now();
                    let r = w.apply_command(Command::Explode { center: h.point, radius_m: 1.5, force: 1600.0, ignite: false, seed: k as u32 });
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    if let CommandOutcome::Explode(r) = r {
                        eprintln!(
                            "  blast f{f}: {ms:.1} ms ({:.1} in the world), {} objects breaking, {} object cells, {} objects now",
                            w.stats.last_blast_ms,
                            r.fractured_objects,
                            r.object_cells_removed,
                            w.objects.len()
                        );
                    }
                    blasts.push(ms);
                }
            }
            let t = Instant::now();
            w.step(FIXED_DT);
            steps.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let sorted = |v: &[f64]| {
            let mut v = v.to_vec();
            v.sort_by(f64::total_cmp);
            v
        };
        let (b, s) = (sorted(&blasts), sorted(&steps));
        eprintln!(
            "{name}: blast calls median {:.1} ms, worst {:.1}; steps median {:.1} ms, p99 {:.1}, worst {:.1}",
            b[b.len() / 2],
            b[b.len() - 1],
            s[s.len() / 2],
            s[s.len() * 99 / 100],
            s[s.len() - 1]
        );
    }
}
