//! The player's choices of the image changed while a scene is drawn: each in force at the next images, none of them breaks one, and back to the first ones the image is as it was.

use std::path::Path;

use tp_game::{AaMode, VideoSettings};
use tp_render::{GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};

const W: u32 = 640;
const H: u32 = 360;

#[test]
fn each_choice_is_drawn_at_once_and_taken_back() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let loaded = load_scene("test-plants", &FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")))).unwrap();
    let target = OffscreenTarget::new(&ctx.device, W, H);
    let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
    // (the detail held: what the frame rate does to it is not what is looked at)
    let first = VideoSettings { adapts: false, ..Default::default() };
    first.apply(&mut renderer.options);
    let cam = renderer.load_scene(&ctx, &loaded).unwrap();
    renderer.warm_up(&ctx, &cam, W, H, 16).unwrap();
    let mut draw = |v: &VideoSettings, n: usize| {
        v.apply(&mut renderer.options);
        let mut stats = None;
        for _ in 0..n {
            stats = Some(renderer.render_frame(&ctx, &cam, &target.view, W, H, 1.0).expect("a frame"));
        }
        (target.read_rgba8(&ctx).unwrap(), stats.unwrap())
    };
    let differ = |a: &[u8], b: &[u8]| a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 12)).count() as f64 / (W * H) as f64;
    // (until the land is whole: what it still changes of itself, between two looks at the same choices)
    let (mut was, _) = draw(&first, 200);
    let mut itself = 1.0;
    for _ in 0..20 {
        std::thread::sleep(std::time::Duration::from_millis(200));
        let (now, _) = draw(&first, 100);
        itself = differ(&was, &now);
        was = now;
        if itself < 0.004 {
            break;
        }
    }
    println!("of itself: {:.2} %", 100.0 * itself);
    let choices = [
        ("smaa", VideoSettings { antialiasing: AaMode::Smaa, ..first.clone() }),
        ("no smoothing", VideoSettings { antialiasing: AaMode::None, ..first.clone() }),
        ("half the pixels", VideoSettings { resolution: 0.5, least_resolution: 0.5, ..first.clone() }),
        ("coarse", VideoSettings { detail: 2.0, fine_reach: 0.0, ..first.clone() }),
        ("no grass", VideoSettings { grass: false, ..first.clone() }),
        ("near shadows", VideoSettings { shadows: [12.0, 60.0], ..first.clone() }),
        ("small shadows", VideoSettings { contact_shadows: true, ..first.clone() }),
        ("near crowns", VideoSettings { fine_crowns: 10.0, ..first.clone() }),
        ("no glow nor clouds", VideoSettings { bloom: false, clouds: false, light_shafts: true, ..first.clone() }),
    ];
    for (name, v) in &choices {
        let (image, stats) = draw(v, 30);
        println!("{name}: {:.1} % of the image changed, {} by {} traced, detail {}, fine to {} m", 100.0 * differ(&was, &image), stats.trace_width, stats.trace_height, stats.detail_scale, stats.detail_reach_m);
        assert_eq!((stats.detail_scale, stats.trace_width), (v.detail, (W as f32 * v.resolution) as u32), "{name}");
        assert!(image.chunks_exact(4).any(|p| p[0] > 30), "{name}: an image");
    }
    let mut off = 1.0;
    for _ in 0..20 {
        std::thread::sleep(std::time::Duration::from_millis(200));
        off = differ(&was, &draw(&first, 100).0);
        if off < itself + 0.01 {
            break;
        }
    }
    println!("back: {:.2} % changed", 100.0 * off);
    assert!(off < itself + 0.01, "{off} of the image is not as it was ({itself} of itself)");
}
