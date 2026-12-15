//! The characters' skins and cloth as a game's frames draw them (`tp_render::skins`): told by the world's sync, in place of their rigid parts for the
//! eye alone, off at a setting, a surface of its own for one whose arm is cut off; and nothing of it in a scene that has none.

use std::path::Path;

use serde_json::json;
use tp_game::WorldSync;
use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, VoxelWorld};

const W: u32 = 480;
const H: u32 = 360;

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
        let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        let scene = load_scene(scene, &FsAssetSource::new(dir)).expect("load scene");
        let ctx = GpuContext::for_tests()?;
        let target = OffscreenTarget::new(&ctx.device, W, H);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        // (each image by itself: none of the ones before in it)
        renderer.options.post.aa_mode = AaMode::None;
        let own = renderer.load_scene(&ctx, &scene).expect("renderer load_scene");
        let cam = look.unwrap_or(own);
        let mut world = VoxelWorld::from_loaded_scene(&scene);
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

    // A forearm cut off: a surface of its own, still drawn.
    p.act(json!({ "id": "crouched", "sever": "foreArmL" }));
    p.images(12, false);
    let a = p.world.model_actors.list.iter().find(|a| a.id == "crouched").unwrap();
    assert!(a.cut.iter().any(|&c| c), "cut off");
    assert!(p.renderer.skins.drawn("crouched"));
}

#[test]
fn a_scene_without_skins_has_nothing_of_them() {
    let Some(mut p) = Play::new("test-models", None) else { return };
    p.images(6, false);
    let skins = &p.renderer.skins;
    assert_eq!((skins.count(), skins.unseen.len(), p.renderer.objects.unseen_nodes), ((0, 0), 0, 0));
    assert!(skins.shadows().is_none() && p.renderer.objects.skin_shadowed.is_empty());
}
