//! Models whose palette is their own, drawn as a game's frames draw them (`docs/architecture/palette.md`): beside a scene that fills its
//! palette and ten other models, each is the picture it is alone with its colours in the scene's. Its layers, its metal, its glow and its glass with it.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use tp_game::WorldSync;
use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{AssetSource, FsAssetSource, SceneError, load_scene};
use tp_world::{Command, FIXED_DT, VoxelWorld};

const W: u32 = 480;
const H: u32 = 480;
/// Where the images are taken from.
const EYE: glam::DVec3 = glam::DVec3::new(0.9, 1.2, 2.4);
const SCENES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");

/// The repository's scenes, and `as`: one of them changed.
struct With(FsAssetSource, Value);

impl AssetSource for With {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        if path == "as.json" { Ok(self.1.to_string()) } else { self.0.read_text(path) }
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        self.0.read_bytes(path)
    }
}

fn scene(id: &str) -> Value {
    serde_json::from_str(&FsAssetSource::new(Path::new(SCENES)).read_text(&format!("{id}.json")).unwrap()).unwrap()
}

/// Only `actor` and the ground kept in a scene, the actor at its middle.
fn alone(mut s: Value, actor: &str) -> Value {
    s["objects"].as_array_mut().unwrap().retain(|o| o["id"] == "ground");
    s["actors"].as_array_mut().unwrap().retain(|a| a["id"] == actor);
    s["actors"][0]["position"] = json!([0, 0, 0]);
    s
}

/// The image of scene `s` after `steps`, `act` done at their start, its skins as the wounds left them; the world and what the renderer was told of it.
fn image(ctx: &GpuContext, s: Value, steps: u32, skins: bool, act: impl FnOnce(&mut VoxelWorld)) -> (Vec<u8>, VoxelWorld) {
    let loaded = load_scene("as", &With(FsAssetSource::new(Path::new(SCENES)), s)).expect("load scene");
    let target = OffscreenTarget::new(&ctx.device, W, H);
    let mut renderer = VoxelRenderer::new(ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    renderer.options.post.aa_mode = AaMode::None;
    renderer.options.skins.on = skins;
    renderer.load_scene(ctx, &loaded).expect("renderer load_scene");
    let cam = Camera::look_at(EYE.to_array(), [0.0, 0.85, 0.0], 45.0);
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    let mut sync = WorldSync::new(ctx, &mut renderer, &mut world, &cam, 1.0);
    act(&mut world);
    for _ in 0..steps {
        world.step(FIXED_DT);
        sync.objects(&mut world, &mut renderer);
        renderer.render_frame(ctx, &cam, &target.view, W, H, world.time_s as f32).expect("render_frame");
    }
    // (a skin is made again on a thread: waited for, then as many images whatever it took)
    let began = std::time::Instant::now();
    while !renderer.skins_ready() {
        assert!(began.elapsed().as_secs() < 60, "its skin never made again");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    for _ in 0..2 {
        renderer.render_frame(ctx, &cam, &target.view, W, H, world.time_s as f32).expect("render_frame");
    }
    (target.read_rgba8(ctx).expect("read the image"), world)
}

/// How many pixels of two images differ by more than `by` levels.
fn differ(a: &[u8], b: &[u8], by: u8) -> usize {
    a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > by)).count()
}

/// `TP_PICTURES=<folder>`: the images kept, to be looked at.
fn keep(name: &str, image: &[u8]) {
    let Some(dir) = std::env::var_os("TP_PICTURES").map(PathBuf::from) else { return };
    let mut bmp = Vec::with_capacity(image.len() + 54);
    let size = (image.len() + 54) as u32;
    bmp.extend_from_slice(b"BM");
    for v in [size, 0, 54, 40, W, H.wrapping_neg(), 1 | 32 << 16, 0, 0, 0, 0, 0, 0] {
        bmp.extend_from_slice(&v.to_le_bytes());
    }
    bmp.extend(image.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0], 255]));
    std::fs::write(dir.join(format!("{name}.bmp")), bmp).unwrap();
}

#[test]
fn each_outfit_is_what_it_is_with_its_colours_in_the_scenes_palette() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let all = scene("test-palettes");
    let mut seen: Vec<Vec<u8>> = Vec::new();
    for outfit in ["crimson", "checked", "knight", "lantern", "ghost"] {
        // (beside: the scene's 200 entries, every model's palette; then alone, no palette of its own)
        let beside = alone(all.clone(), &format!("p-{outfit}"));
        let shared = shared(&beside, outfit);
        for skins in [true, false] {
            let (a, wa) = image(&ctx, beside.clone(), 12, skins, |_| {});
            let (b, wb) = image(&ctx, shared.clone(), 12, skins, |_| {});
            assert_eq!((wa.palette.own().len(), wa.palette.len(), wb.palette.own().len()), (11, 237, 0));
            let how = if skins { "skin" } else { "parts" };
            keep(&format!("{outfit}-{how}-own"), &a);
            keep(&format!("{outfit}-{how}-scene"), &b);
            let (off, far) = (differ(&a, &b, 2), differ(&a, &b, 24));
            eprintln!("{outfit}, {how}: {off} pixels differ by more than 2 levels, {far} by more than 24");
            assert!(off < 60 && far < 12, "{outfit}, {how}: {off} and {far} pixels");
            if skins {
                // (and they are not all the same, nor the bare matter's grey)
                assert!(seen.iter().all(|s| differ(s, &a, 24) > 3000), "{outfit} looks like another");
                seen.push(a);
            }
        }
    }
}

/// The same scene with the colours of `model` in its palette, no other model.
fn shared(beside: &Value, model: &str) -> Value {
    let mut s = beside.clone();
    let mut m = s["models"].as_array().unwrap().iter().find(|m| m["id"] == model).unwrap().clone();
    s["palette"] = m.as_object_mut().unwrap().remove("palette").unwrap_or(Value::Null);
    s["models"] = json!([m]);
    s
}

#[test]
fn a_character_cut_and_a_statue_shot_keep_their_colours() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let beside = alone(scene("test-palettes"), "p-crimson");
    // (an arm off, a hole in its chest)
    let hurt = |w: &mut VoxelWorld| {
        w.apply_command(Command::ModelActor(json!({ "type": "actor/v1", "id": "p-crimson", "sever": "foreArmL" })));
        let chest = w.objects.iter().find(|(_, o)| o.name == "p-crimson/spine1").map(|(id, _)| id).unwrap();
        let before = w.objects[chest].volume.solid_count;
        let (lo, hi) = w.objects[chest].world_aabb();
        let dir = ((lo + hi) * 0.5 - EYE).normalize();
        let hit = w.raycast(EYE, dir, 5.0).unwrap();
        w.bullet_hit(hit.point, dir, 0.06, 4.0, 5.0, Some(chest));
        assert!(w.objects[chest].volume.solid_count < before, "a hole");
    };
    for skins in [true, false] {
        let (whole, _) = image(&ctx, beside.clone(), 8, skins, |_| {});
        let (a, _) = image(&ctx, beside.clone(), 8, skins, hurt);
        let (b, _) = image(&ctx, shared(&beside, "crimson"), 8, skins, hurt);
        let how = if skins { "skin" } else { "parts" };
        keep(&format!("hurt-{how}-own"), &a);
        keep(&format!("hurt-{how}-scene"), &b);
        let (off, seen) = (differ(&a, &b, 8), differ(&a, &whole, 24));
        eprintln!("hurt, {how}: {off} pixels differ by more than 8 levels, {seen} from the one unhurt");
        assert!(off < 60 && seen > 150, "{how}: {off} and {seen} pixels");
        // (the hole itself, in its chest)
        let chest = |i: &[u8]| (110..150).flat_map(|y| i[4 * (y * W as usize + 215)..4 * (y * W as usize + 265)].to_vec()).collect::<Vec<_>>();
        let hole = differ(&chest(&a), &chest(&whole), 24);
        eprintln!("  {hole} of them where its chest was shot");
        assert!(hole > 300, "{how}: no hole to be seen, {hole} pixels");
    }

    // A statue shot: the specks in the air are its stone's colours, not the bare stone's.
    let mut beside = beside;
    beside["actors"] = json!([]);
    beside["objects"].as_array_mut().unwrap().push(json!({ "id": "statue", "model": "statue", "mode": "STATIC", "position": [-0.5, 0, -0.5] }));
    let shot = |w: &mut VoxelWorld| {
        let it = w.objects.iter().find(|(_, o)| o.name == "statue").map(|(id, _)| id).unwrap();
        let (lo, hi) = w.objects[it].world_aabb();
        let dir = ((lo + hi) * 0.5 - EYE).normalize();
        let hit = w.raycast(EYE, dir, 5.0).unwrap();
        w.bullet_hit(hit.point, dir, 0.15, 6.0, 5.0, Some(it));
    };
    let (a, wa) = image(&ctx, beside.clone(), 8, true, shot);
    let (b, wb) = image(&ctx, shared(&beside, "statue"), 8, true, shot);
    keep("statue-own", &a);
    keep("statue-scene", &b);
    let tinted = wa.debris.particles.iter().filter(|p| p.tint > 1).count();
    let off = differ(&a, &b, 8);
    eprintln!("statue: {off} pixels differ by more than 8 levels; {tinted} specks of {} of its colours", wa.debris.particles.len());
    assert!(tinted > 5 && wb.debris.particles.iter().all(|p| p.tint == 0));
    assert!(off < 60, "{off} pixels");
}
