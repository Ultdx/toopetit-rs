//! The characters' skins and cloth as a game's frames draw them (`tp_render::skins`): told by the world's sync, in place of their rigid parts for the
//! eye alone, off at a setting, a surface of its own for one whose arm is cut off; and nothing of it in a scene that has none.

use std::path::Path;

use serde_json::json;
use tp_game::WorldSync;
use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{AssetSource, FsAssetSource, LoadedScene, SceneError, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, VoxelWorld};

const W: u32 = 480;
const H: u32 = 360;

fn scenes() -> FsAssetSource {
    FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")))
}

/// The scenes, and one more.
struct OneMore(String);

impl AssetSource for OneMore {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        if path == "one-more.json" { Ok(self.0.clone()) } else { scenes().read_text(path) }
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        if path == "one-more.json" { Ok(self.0.clone().into_bytes()) } else { scenes().read_bytes(path) }
    }
}

struct Play {
    ctx: GpuContext,
    target: OffscreenTarget,
    renderer: VoxelRenderer,
    world: VoxelWorld,
    sync: WorldSync,
    cam: Camera,
}

impl Play {
    fn new(scene: &str, look: Option<Camera>) -> Option<Self> {
        Self::of(&load_scene(scene, &scenes()).expect("load scene"), look)
    }
    fn of(scene: &LoadedScene, look: Option<Camera>) -> Option<Self> {
        let ctx = GpuContext::for_tests()?;
        let target = OffscreenTarget::new(&ctx.device, W, H);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        // (each image by itself: none of the ones before in it)
        renderer.options.post.aa_mode = AaMode::None;
        let own = renderer.load_scene(&ctx, scene).expect("renderer load_scene");
        let cam = look.unwrap_or(own);
        let mut world = VoxelWorld::from_loaded_scene(scene);
        let sync = WorldSync::new(&ctx, &mut renderer, &mut world, &cam, W as f64 / H as f64);
        Some(Self { ctx, target, renderer, world, sync, cam })
    }
    fn act(&mut self, mut c: serde_json::Value) {
        c["type"] = json!("actor/v1");
        let r = self.world.apply_command(Command::ModelActor(c.clone()));
        assert!(matches!(r, CommandOutcome::Ok), "{c}: {r:?}");
    }
    /// `n` images, a step of the world before each (`still`: none), and the last one.
    fn images(&mut self, n: u32, still: bool) -> Vec<u8> {
        for _ in 0..n {
            if !still {
                self.world.step(FIXED_DT);
            }
            self.sync.objects(&mut self.world, &mut self.renderer);
            self.renderer.render_frame(&self.ctx, &self.cam, &self.target.view, W, H, self.world.time_s as f32).expect("render_frame");
        }
        self.target.read_rgba8(&self.ctx).expect("read the image")
    }
}

/// How many pixels of two images differ by more than 24 levels.
fn differ(a: &[u8], b: &[u8]) -> usize {
    a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 24)).count()
}

#[test]
fn a_dressed_character_is_drawn_by_its_skin() {
    let Some(mut p) = Play::new("test-cloth", Some(Camera::look_at([0.6, 0.9, 2.6], [0.0, 0.6, 0.0], 45.0))) else { return };
    p.images(40, false);
    let skins = &p.renderer.skins;
    let (all, drawn) = skins.count();
    assert_eq!(all, 4);
    assert!(skins.drawn("crouched") && drawn >= 1);
    for part in ["crouched/hips", "crouched/skirt", "crouched/cape"] {
        assert!(skins.unseen.contains(part), "{part}: the view's rays pass it");
        assert!(p.renderer.objects.entries.iter().any(|e| e.id == part), "{part}: there for the others");
    }
    assert!(p.renderer.objects.unseen_nodes > 0 && skins.shadows().is_some() && skins.worn("crouched", "cape").is_some());
    assert!(p.world.objects.iter().all(|(_, o)| !o.name.ends_with("/cape")), "the world knows nothing of it");

    // Its cloth off, then its skin: other images of the same moment, the rigid parts back for the eye.
    let skin = p.images(2, true);
    p.renderer.options.skins.cloth = false;
    let bare = p.images(2, true);
    assert!(!p.renderer.skins.unseen.contains("crouched/skirt") && p.renderer.skins.unseen.contains("crouched/hips"));
    p.renderer.options.skins.on = false;
    let rigid = p.images(2, true);
    assert!(p.renderer.skins.unseen.is_empty() && p.renderer.skins.count().1 == 0 && p.renderer.objects.unseen_nodes == 0);
    assert!(differ(&skin, &bare) > 300 && differ(&bare, &rigid) > 300, "{} and {} pixels", differ(&skin, &bare), differ(&bare, &rigid));
    // (the same character all the same: most of its pixels are)
    assert!(differ(&bare, &rigid) < (W * H / 12) as usize, "{} pixels", differ(&bare, &rigid));
    (p.renderer.options.skins.on, p.renderer.options.skins.cloth) = (true, true);

    // A part kept from the eye: gone from the image, and seen again once it is not asked any more.
    let whole = p.images(2, true);
    p.renderer.hide_from_view(["crouched/head".to_string()]);
    let headless = p.images(2, true);
    assert!(differ(&whole, &headless) > 300, "{} pixels of its head", differ(&whole, &headless));
    p.renderer.hide_from_view([]);
    let again = p.images(2, true);
    assert!(differ(&whole, &again) < 60, "{} pixels", differ(&whole, &again));

    // A forearm cut off: a surface of its own, still drawn. Each image meanwhile: no part of it drawn out to the eye, whose object is gone and whose surface is not made again yet.
    // (beside the same moments of the same scene, its arm whole: its cloth and its skin off and on again as here, for a cloth put back falls from where its body is)
    let Some(mut other) = Play::new("test-cloth", Some(Camera::look_at([0.6, 0.9, 2.6], [0.0, 0.6, 0.0], 45.0))) else { return };
    other.images(40, false);
    for (on, cloth, times) in [(true, true, 1), (true, false, 1), (false, false, 1), (true, true, 3)] {
        (other.renderer.options.skins.on, other.renderer.options.skins.cloth) = (on, cloth);
        (0..times).for_each(|_| drop(other.images(2, true)));
    }
    let still = other.images(2, true);
    assert!(differ(&p.images(2, true), &still) < 60, "the two are not alike before the cut");
    p.act(json!({ "id": "crouched", "sever": "foreArmL" }));
    let mut most = 0;
    for image in 0..12 {
        let (cut, whole) = (p.images(1, false), other.images(1, false));
        if let Some(d) = std::env::var_os("TP_PICTURES") {
            p.target.save_png(&p.ctx, &std::path::Path::new(&d).join(format!("arm-cut-{image}.png"))).unwrap();
            other.target.save_png(&other.ctx, &std::path::Path::new(&d).join(format!("arm-whole-{image}.png"))).unwrap();
        }
        eprintln!("{image} images after the cut: {} pixels from the arm whole, {} from the image before", differ(&whole, &cut), differ(&again, &cut));
        most = most.max(differ(&whole, &cut));
    }
    assert!(most < (W * H / 40) as usize, "{most} pixels");
    let a = p.world.model_actors.list.iter().find(|a| a.id == "crouched").unwrap();
    assert!(a.cut.iter().any(|&c| c), "cut off");
    assert!(p.renderer.skins.drawn("crouched"));
}

/// The shadow of a skin on the ground is that of the rigid parts it is bent over, whatever the hour: its head at the far end, its feet at its feet.
/// (Its tile was read from the other end: the shadow of one upside down.)
#[test]
fn a_skin_s_shadow_stands_on_its_feet() {
    let read = |name: &str| serde_json::from_str::<serde_json::Value>(&scenes().read_text(name).unwrap()).unwrap();
    let (land, cloth) = (read("dunes.json"), read("test-cloth.json"));
    let mut terrain = land["terrain"].clone();
    for gone in ["scatter", "clearings"] {
        terrain.as_object_mut().unwrap().remove(gone);
    }
    // (on a slab over the dunes, under their sun)
    let mut slab = cloth["objects"][0].clone();
    slab["position"] = json!([-5.0, 40.4, -5.0]);
    let mut actor = cloth["actors"].as_array().unwrap().iter().find(|a| a["id"] == "crouched").unwrap().clone();
    actor["position"] = json!([0.0, 40.6, 0.0]);
    let scene = json!({
        "format": "voxel-scene/1", "name": "A shadow", "seed": 1, "environment": land["environment"], "camera": land["camera"],
        "terrain": terrain, "models": cloth["models"], "objects": [slab], "actors": [actor]
    });
    let scene = load_scene("one-more", &OneMore(scene.to_string())).expect("load scene");
    let Some(mut p) = Play::of(&scene, Some(Camera::look_at([2.6, 45.1, 2.6], [0.0, 40.9, 0.0], 45.0))) else { return };
    p.renderer.options.default_sun_world = true;
    p.renderer.options.skins.cloth = false;
    p.renderer.warm_up(&p.ctx, &p.cam, W, H, 8).expect("warm_up");
    for hour in [8.0, 12.0, 16.0] {
        p.renderer.options.time_of_day = Some(hour);
        // (the ground in the shadow: darker than most of it, the character's own pixels among both)
        let mut dark = |skin: bool| {
            p.renderer.options.skins.on = skin;
            let image = p.images(30, true);
            let light: Vec<u32> = image.chunks_exact(4).map(|c| c[0] as u32 + c[1] as u32 + c[2] as u32).collect();
            let mut sorted = light.clone();
            sorted.sort_unstable();
            let lit = sorted[sorted.len() / 2];
            light.iter().map(|&l| l * 10 < lit * 9).collect::<Vec<bool>>()
        };
        let (skin, rigid) = (dark(true), dark(false));
        // (its rigid parts have its cape and its skirt too: the shadow of its skin is within theirs)
        let of = skin.iter().filter(|d| **d).count();
        let within = skin.iter().zip(&rigid).filter(|(a, b)| **a && **b).count();
        eprintln!("at {hour}: {within} of {of} dark pixels within the rigid parts'");
        assert!(of > 800 && within * 100 > of * 93, "at {hour}: {within} of {of} dark pixels within the rigid parts'");
    }
}

/// An object emptied leaves its place to the last one drawn: a part of a character, whose skin is bent over it all the same in that very image. (It was drawn at the eye, for one.)
#[test]
fn a_skin_keeps_its_parts_as_an_object_goes() {
    let mut scene: serde_json::Value = serde_json::from_str(&scenes().read_text("test-cloth.json").unwrap()).unwrap();
    scene["actors"].as_array_mut().unwrap().retain(|a| a["id"] == "crouched");
    let ground = scene["objects"][0].clone();
    for k in 0..12 {
        let mut stone = ground.clone();
        (stone["id"], stone["dims"], stone["position"]) = (json!(format!("stone-{k}")), json!([20, 20, 20]), json!([k, 0.0, 30.0]));
        scene["objects"].as_array_mut().unwrap().push(stone);
    }
    let scene = load_scene("one-more", &OneMore(scene.to_string())).expect("load scene");
    let Some(mut p) = Play::of(&scene, Some(Camera::look_at([0.6, 0.9, 2.6], [0.0, 0.6, 0.0], 45.0))) else { return };
    p.images(40, false);
    let whole = p.images(2, true);
    assert!(p.renderer.skins.drawn("crouched"));
    let mut moved = 0;
    for k in 0..12 {
        let last = p.renderer.objects.entries.last().unwrap().id.clone();
        moved += usize::from(last.starts_with("crouched/"));
        let gone = std::sync::Arc::new(tp_voxel::SparseVolume::new(glam::IVec3::splat(20)));
        p.renderer.sync_object_volume(&format!("stone-{k}"), &gone, [f64::from(k), 0.0, 30.0], [0.0, 0.0, 0.0, 1.0]);
        // (it leaves the list a few images after, once the pieces it could have left would be drawn: each of them looked at)
        for image in 0..5 {
            let now = p.images(1, true);
            assert!(differ(&whole, &now) < 60, "{} pixels {image} images after stone {k} went, {last} in its place", differ(&whole, &now));
        }
        assert!(p.renderer.objects.entries.iter().all(|e| e.id != format!("stone-{k}")), "stone {k} is gone");
    }
    assert!(moved > 6, "{moved} parts of it moved in the list");
}

#[test]
fn a_scene_without_skins_has_nothing_of_them() {
    let Some(mut p) = Play::new("test-models", None) else { return };
    p.images(6, false);
    let skins = &p.renderer.skins;
    assert_eq!((skins.count(), skins.unseen.len(), p.renderer.objects.unseen_nodes), ((0, 0), 0, 0));
    assert!(skins.shadows().is_none() && p.renderer.objects.skin_shadowed.is_empty());
}

/// A figure the game poses itself (`Game::draw_skins`): the picture of the same model in the same pose as an actor; repainted or of another shape, in no image without its surface;
/// given no more, nothing of it left.
#[test]
fn a_figure_of_the_game_is_drawn_as_an_actor_is() {
    let mut scene: serde_json::Value = serde_json::from_str(&scenes().read_text("test-cloth.json").unwrap()).unwrap();
    scene["actors"].as_array_mut().unwrap().retain(|a| a["id"] == "crouched");
    let look = Camera::look_at([0.6, 0.9, 2.6], [0.0, 0.6, 0.0], 45.0);
    let actors = load_scene("one-more", &OneMore(scene.to_string())).expect("load scene");
    // (the same, its actor behind the eye: a world that knows its model, and shows nobody)
    scene["actors"][0]["position"][2] = json!(60.0);
    let empty = load_scene("one-more", &OneMore(scene.to_string())).expect("load scene");
    let Some(mut p) = Play::of(&actors, Some(look.clone())) else { return };
    p.renderer.options.skins.cloth = false;
    p.images(40, false);
    let actor = p.images(2, true);
    let Some(mut q) = Play::of(&empty, Some(look)) else { return };
    q.renderer.options.skins.cloth = false;
    let nobody = q.images(8, true);
    assert!(differ(&actor, &nobody) > 2_000);

    let crouched = |w: &tp_world::VoxelWorld| w.model_actors.list.iter().find(|a| a.id == "crouched").map(|a| (a.data.clone(), a.parts.clone())).unwrap();
    let ((data, its), (_, posed)) = (crouched(&q.world), crouched(&p.world));
    let mut figure = tp_game::DisplaySkin { id: "shown".into(), data, parts: Vec::new(), own_cells: false };
    for (k, (&own, &like)) in its.iter().zip(&posed).enumerate() {
        let (volume, at) = ((*q.world.objects[own].volume).clone(), &p.world.objects[like]);
        let name = format!("shown/{}", figure.data.parts[k].name);
        figure.parts.push(q.world.add_mirror_object(name, tp_world::Mode::Kinematic, volume, at.position, at.rotation));
    }
    // (its surface on its way: its parts meanwhile, its first images only)
    let until_ready = |q: &mut Play, figure: &tp_game::DisplaySkin, kept: bool| {
        for image in 0..400 {
            q.sync.draw_skins(|out| out.push(figure.clone()));
            q.images(1, true);
            let drawn = q.renderer.skins.drawn("shown") && q.renderer.skins.unseen.contains("shown/hips");
            assert!(drawn || !kept, "image {image}: drawn by its parts");
            if drawn && q.renderer.skins.ready() {
                // (then the light and the shadows of what has just come, over some images)
                return q.images(60, true);
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("its surface never came");
    };
    let shown = until_ready(&mut q, &figure, false);
    assert!(differ(&actor, &shown) < 60, "{} pixels from the actor's", differ(&actor, &shown));

    // Repainted: its cells as they are now, and in no image its parts, nor its colours of before once the new ones are there.
    let grey = q.world.palette.material_index("concrete").unwrap();
    figure.own_cells = true;
    for &id in &figure.parts {
        let o = &mut q.world.objects[id];
        let mut v = (*o.volume).clone();
        let d = v.dims;
        (0..d.x * d.y * d.z).map(|i| (i % d.x, i / d.x % d.y, i / (d.x * d.y))).for_each(|(x, y, z)| {
            if v.get(x, y, z) != 0 {
                v.set(x, y, z, grey);
            }
        });
        v.paint = None;
        o.volume = std::sync::Arc::new(v);
        o.revision += 1;
    }
    let grey = until_ready(&mut q, &figure, true);
    assert!(differ(&shown, &grey) > 1_000, "{} pixels of its colours", differ(&shown, &grey));

    // Of another shape at every image (the same one made anew here): never drawn by its parts, and the last one drawn in the end.
    for _ in 0..30 {
        figure.data = std::sync::Arc::new((*figure.data).clone());
        q.sync.draw_skins(|out| out.push(figure.clone()));
        q.images(1, true);
        assert!(q.renderer.skins.drawn("shown") && q.renderer.skins.unseen.contains("shown/hips"));
    }
    let last = until_ready(&mut q, &figure, true);
    assert!(differ(&grey, &last) < 60, "{} pixels", differ(&grey, &last));

    // A part whose object is gone: its parts drawn. Given no more: no skin, and nothing of it once its objects are gone.
    let hand = q.world.objects[*figure.parts.last().unwrap()].name.clone();
    q.world.remove_object(*figure.parts.last().unwrap());
    q.sync.draw_skins(|out| out.push(figure.clone()));
    q.images(2, true);
    // (its world's own actor left alone)
    let of_it = |q: &Play| q.renderer.skins.drawn("shown") || q.renderer.skins.count().0 != 1 || q.renderer.skins.unseen.iter().any(|p| p.starts_with("shown/"));
    assert!(!of_it(&q), "{hand} gone");
    q.sync.draw_skins(|_| ());
    for &id in &figure.parts {
        q.world.remove_object(id);
    }
    let after = q.images(8, true);
    assert!(!of_it(&q) && differ(&nobody, &after) < 60, "{} pixels left of it", differ(&nobody, &after));
}
