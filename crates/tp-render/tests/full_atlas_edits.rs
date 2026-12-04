//! Blasts on a slope with the atlas full: the rays meet what the world's columns hold (Yohan, 04/12: blocks left floating over a crater,
//! which a blast no longer touches).

use std::path::PathBuf;

use tp_render::{GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, FIXED_DT, VoxelWorld};

#[test]
fn blasts_in_a_full_atlas_show_what_the_columns_hold() {
    let scenes = PathBuf::from(r"C:\Development\Projects\test-voxel-engine\scenes");
    if !scenes.is_dir() {
        return;
    }
    let ctx = GpuContext::new_headless().expect("headless wgpu context");
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    let loaded = load_scene("test-river", &FsAssetSource::new(&scenes)).expect("load scene");
    let mut cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
    // (a fine detail in an atlas of 65,536 rows: full before the first blast)
    renderer.options.detail_scale = 0.4;
    renderer.options.detail_reach_m = 8.0;
    renderer.atlas.most_layers = 32;
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    world.focus = glam::DVec3::from_array(cam.eye);
    for _ in 0..60 {
        world.step(FIXED_DT);
    }
    // (the eye and the world's focus about 3 m from the blasts: their columns stay loaded, every edit is sent)
    let first = world
        .raycast(glam::DVec3::from_array(cam.eye), glam::DVec3::from_array(cam.forward()), 60.0)
        .expect("the slope before the eye")
        .point;
    let back = -glam::DVec3::new(cam.yaw.sin(), 0.0, -cam.yaw.cos());
    let eye = first + back * 2.2 + glam::DVec3::Y * 2.0;
    cam = tp_render::Camera::look_at(eye.to_array(), first.to_array(), cam.fov_deg);
    world.focus = first;
    for _ in 0..60 {
        world.step(FIXED_DT);
    }
    renderer.warm_up(&ctx, &cam, target.width, target.height, 8).expect("warm_up");
    let frame = |renderer: &mut VoxelRenderer, cam: &tp_render::Camera| {
        renderer.render_frame(&ctx, cam, &target.view, target.width, target.height, 1.0).expect("render_frame");
        let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    };
    let yaw = cam.yaw;
    for f in 0..360 {
        cam.yaw = yaw + (f as f64).to_radians();
        frame(&mut renderer, &cam);
    }
    cam.yaw = yaw;
    let room = renderer.atlas.rows_room();
    assert!(room < 16_384, "the atlas filled before the blasts: {room} rows left");

    let mut written = rustc_hash::FxHashSet::default();
    for k in 0..12u32 {
        let a = k as f64 * 2.4;
        let to = first + glam::DVec3::new(a.cos(), 0.0, a.sin()) * 0.5 * (k as f64).sqrt() - eye;
        let Some(hit) = world.raycast(eye, to.normalize(), 60.0) else { continue };
        world.apply_command(Command::Explode { center: hit.point, radius_m: 0.65, force: 1600.0, ignite: false, seed: k });
        for _ in 0..20 {
            world.step(FIXED_DT);
            let edits = world.take_terrain_edits();
            written.extend(edits.iter().map(|e| e.0));
            renderer.tree_lod.queue_terrain_edits(edits);
            frame(&mut renderer, &cam);
        }
    }
    // (the last grains laid, the edits applied and the nodes given their rows)
    for _ in 0..240 {
        world.step(FIXED_DT);
        let edits = world.take_terrain_edits();
        written.extend(edits.iter().map(|e| e.0));
        renderer.tree_lod.queue_terrain_edits(edits);
        frame(&mut renderer, &cam);
    }
    assert!(written.len() > 200, "{} bricks written by the blasts", written.len());

    // Every voxel of the written bricks near the eye: at 1 cm, the column's; nowhere coarser than 4 cm.
    let o = world.terrain.origin;
    let (mut voxels, mut wrong, mut coarse) = (0usize, 0usize, 0usize);
    for b in &written {
        for i in 0..64i32 {
            let v = [b[0] * 16 + (i & 3) * 4 + 2, b[1] * 16 + ((i >> 2) & 3) * 4 + 2, b[2] * 16 + (i >> 4) * 4 + 2];
            let p = [0, 1, 2].map(|a| o[a] + (v[a] as f64 + 0.5) * 0.01);
            let Some(cell) = world.terrain.terrain_cell(v[0], v[1], v[2]) else { continue };
            let Some((k, shown)) = renderer.tree_lod.shown_at(p) else { continue };
            voxels += 1;
            if k == 0 {
                wrong += usize::from((shown != 0) != (cell != 0));
            } else if k > 2 {
                coarse += 1;
            }
        }
    }
    assert!(voxels > 10_000, "{voxels} voxels compared");
    assert_eq!(wrong, 0, "voxels drawn solid where the column is air, or the reverse, of {voxels}");
    assert!(coarse * 100 < voxels, "{coarse} voxels of {voxels} drawn in cells of 8 cm or more");
}
