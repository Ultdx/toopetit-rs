//! Models whose palette is their own in a world that runs (`docs/architecture/palette.md`): every cell of theirs an entry of the world's palette,
//! for a ray, an edit, a blast; every piece cut off them painted as it was; saved, made again; a model added to a world whose palette is full.

use std::path::Path;

use glam::{DQuat, DVec3, IVec3};
use serde_json::{Value, json};
use tp_physics::ObjectId;
use tp_scene::models::read_scene_model;
use tp_scene::{AssetSource, FsAssetSource, SceneError, load_scene};
use tp_voxel::{Look, MaterialRef, OwnLook, VOXEL};
use tp_world::saved::ObjectSave;
use tp_world::{Command, CommandOutcome, FIXED_DT, ModifyOp, ModifyShape, UndoMode, VoxelObject, VoxelWorld, WorldHitTarget};

const SCENES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");

/// The repository's scenes, and `as`: `test-palettes` changed.
struct With(FsAssetSource, Value);

impl AssetSource for With {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        if path == "as.json" { Ok(self.1.to_string()) } else { self.0.read_text(path) }
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        self.0.read_bytes(path)
    }
}

fn world(change: impl FnOnce(&mut Value)) -> VoxelWorld {
    let files = FsAssetSource::new(Path::new(SCENES));
    let mut scene: Value = serde_json::from_str(&files.read_text("test-palettes.json").unwrap()).unwrap();
    change(&mut scene);
    VoxelWorld::from_loaded_scene(&load_scene("as", &With(files, scene)).unwrap())
}

fn named(w: &VoxelWorld, name: &str) -> ObjectId {
    w.objects.iter().find(|(_, o)| o.name == name).map(|(id, _)| id).unwrap_or_else(|| panic!("no {name}"))
}

/// Each solid cell of `o` as its model has it: the cell of the model's part, its look.
fn looks(w: &VoxelWorld, o: &VoxelObject) -> Vec<(IVec3, Look)> {
    let at = o.volume.paint.as_ref().map_or(IVec3::ZERO, |p| p.at);
    let mut out = Vec::new();
    o.volume.each(|x, y, z, _| {
        let c = IVec3::new(x, y, z);
        out.push((c + at, o.look_at(&w.palette, c).unwrap().clone()));
    });
    out.sort_by_key(|(c, _)| c.to_array());
    out
}

/// Every cell of `o` shows what the cell of `whole` at its place did (how many do); one that was not there, a grain fallen on it, its matter.
fn painted_as(w: &VoxelWorld, o: &VoxelObject, whole: &rustc_hash::FxHashMap<IVec3, Look>) -> usize {
    let at = o.volume.paint.as_ref().expect("painted").at;
    let mut own = 0;
    for (c, l) in &looks(w, o) {
        let there = c - at;
        let m = o.volume.get(there.x, there.y, there.z);
        assert_eq!(Some(l), whole.get(c).or_else(|| w.palette.look(w.palette.look_of(m))), "{} at {c}", o.name);
        own += usize::from(whole.contains_key(c));
    }
    own
}

#[test]
fn live_terrain_rows_refresh_even_with_unchanged_table_lengths() {
    use tp_voxel::{LookSpec, MaterialDraft, Palette};
    let mut p = Palette::new();
    let stone = p.world_entry("stone").unwrap();
    while p.len() < 255 {
        p.reserve_terrain_gap(stone).unwrap();
    }
    p.define_paint(MaterialRef::Index(stone), LookSpec::Index(1), Some("top")).unwrap();
    let mut w = VoxelWorld::new_empty(p.clone());
    let row = p.define_terrain_material(MaterialDraft {
        id: "marl".into(), base: Some("stone".into()), density: Some(1660.0), ..Default::default()
    }).unwrap();
    assert!(w.grow_palette(&p.state()).unwrap());
    assert_eq!(w.density_lut[row as usize], 1660.0);
    let at = p.define_terrain_paint(MaterialRef::Index(stone), LookSpec::Index(p.look_of(row)), "finish").unwrap();
    assert_eq!(p.len(), w.palette.len());
    assert_eq!(p.looks().len(), w.palette.looks().len());
    assert!(w.grow_palette(&p.state()).unwrap());
    assert!(!w.grow_palette(&p.state()).unwrap());
    assert_eq!(w.terrain.palette.world_entry("finish"), Some(at));
    assert_eq!(w.palette.world_entry("top"), Some(255));
}

#[test]
fn every_cell_is_an_entry_of_the_worlds_palette() {
    let w = world(|_| {});
    let mut own = 0;
    for o in w.objects.values().filter(|o| o.volume.paint.is_some()) {
        let palette = w.palette.own_of_volume(&o.volume).unwrap().1;
        o.volume.each(|x, y, z, m| {
            // (what a game reads in the volume and asks of the palette: the matter of that colour, a built-in one here)
            assert!(m < 37, "{}", o.name);
            let p = o.volume.paint.as_ref().unwrap();
            let e = palette.colour(p.colours.colour(IVec3::new(x, y, z))).unwrap();
            assert_eq!(e.matter, m);
            own += usize::from(matches!(e.look, OwnLook::Own(_)));
        });
        assert!((o.mass - tp_world::model_actors::oracle_mass(&o.volume, &w.palette)).abs() < 1e-6 || o.name == "statue");
    }
    assert!(own > 900_000, "{own}");
}

#[test]
fn a_ray_and_an_edit_tell_the_worlds_matters() {
    let mut w = world(|_| {});
    w.step(FIXED_DT);
    let cloth = w.palette.material_index("cloth").unwrap();
    let steel = w.palette.material_index("steel").unwrap();
    let id = named(&w, "p-knight/spine1");
    let (lo, hi) = w.objects[id].world_aabb();
    let middle = (lo + hi) * 0.5;
    let from = middle + DVec3::new(0.0, 0.0, 1.5);
    // (its breastplate, then the cell met: its matter, its look, its own)
    let hit = w.raycast(from, DVec3::NEG_Z, 3.0).unwrap();
    assert!(matches!(hit.target, WorldHitTarget::ActorPart(o) if o == id), "{:?}", hit.target);
    assert_eq!(hit.material, steel);
    let o = &w.objects[id];
    let c = (o.rotation.conjugate() * (hit.point - DVec3::Z * 0.004 - o.position) / VOXEL).floor().as_ivec3();
    assert_eq!(o.volume.get(c.x, c.y, c.z), steel);
    assert_eq!(o.look_at(&w.palette, c).unwrap().metallic, Some(0.9));

    // An edit for the scene's own entries alone, those where the characters' colours stand in a picture, swept through them: not a cell.
    let cells = |w: &VoxelWorld| w.objects.values().filter(|o| o.volume.paint.is_some()).map(|o| o.volume.solid_count).sum::<u64>();
    let before = cells(&w);
    let sweep = |w: &mut VoxelWorld, only: Vec<u8>| {
        let shape = ModifyShape::Sphere { center: middle.to_array(), radius_m: 0.12 };
        let targets = Some(vec![id]);
        w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: Some(only), undo: UndoMode::None, targets });
    };
    sweep(&mut w, (37..237).collect());
    assert_eq!(cells(&w), before);
    let plastic = w.palette.material_index("plastic").unwrap();
    sweep(&mut w, vec![steel, cloth, plastic]);
    let after = cells(&w);
    assert!(after < before, "{before}, {after}");
}

#[test]
fn what_is_laid_on_a_model_shows_as_what_it_is() {
    let mut w = world(|_| {});
    let id = named(&w, "statue");
    let (stone, glow) = (w.palette.material_index("stone").unwrap(), w.palette.material_index("swatch-190").unwrap());
    let c = {
        let mut at = None;
        w.objects[id].volume.each(|x, y, z, _| at = Some(IVec3::new(x, y, z)));
        at.unwrap()
    };
    let was = w.objects[id].look_at(&w.palette, c).unwrap().clone();
    assert_eq!(w.objects[id].volume.get(c.x, c.y, c.z), stone);
    w.objects[id].volume_mut().set(c.x, c.y, c.z, glow);
    assert_eq!(w.objects[id].look_at(&w.palette, c).unwrap().id, "swatch-190");
    // (taken back, its matter laid there again: the stone as it was painted)
    w.objects[id].volume_mut().set(c.x, c.y, c.z, stone);
    assert_eq!(w.objects[id].look_at(&w.palette, c), Some(&was));
}

#[test]
fn the_pieces_of_a_model_keep_its_colours() {
    // (sliced in two, then blown up)
    let mut w = world(|s| {
        let o = s["objects"].as_array_mut().unwrap().iter_mut().find(|o| o["id"] == "statue").unwrap();
        o["mode"] = json!("RIGID");
    });
    let id = named(&w, "statue");
    let whole: rustc_hash::FxHashMap<IVec3, Look> = looks(&w, &w.objects[id]).into_iter().collect();
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    let (lo, hi) = w.objects[id].world_aabb();
    let middle = (lo + hi) * 0.5;
    let r = w.apply_command(Command::Slice { object: id, point: middle, normal: DVec3::new(0.3, 1.0, 0.2).normalize(), apart_mps: 0.5 });
    assert!(matches!(r, CommandOutcome::Sliced(_)), "{r:?}");
    let of_it = |w: &VoxelWorld| w.objects.iter().filter(|(_, o)| o.name.starts_with("statue")).map(|(id, _)| id).collect::<Vec<_>>();
    let halves = of_it(&w);
    assert!(halves.len() >= 2);
    for &h in &halves {
        assert!(painted_as(&w, &w.objects[h], &whole) > 1000);
    }
    w.apply_command(Command::Explode { center: middle + DVec3::new(0.1, 0.0, 0.1), radius_m: 0.5, force: 900.0, ignite: false, seed: 5 });
    for _ in 0..90 {
        w.step(FIXED_DT);
    }
    let pieces = of_it(&w);
    let cells: usize = pieces.iter().map(|&p| painted_as(&w, &w.objects[p], &whole)).sum();
    eprintln!("{} pieces, {cells} cells", pieces.len());
    assert!(pieces.len() > halves.len() && cells > 5000);
}

#[test]
fn what_flies_off_a_model_keeps_the_colour_it_had() {
    let mut w = world(|_| {});
    let id = named(&w, "statue");
    let stone = w.palette.material_index("stone").unwrap();
    let (lo, hi) = w.objects[id].world_aabb();
    let from = (lo + hi) * 0.5 + DVec3::new(0.0, 0.0, 2.0);
    let hit = w.raycast(from, DVec3::NEG_Z, 4.0).unwrap();
    assert_eq!(hit.material, stone);
    w.bullet_hit(hit.point, DVec3::NEG_Z, 0.12, 6.0, 5.0, Some(id));
    let one = w.palette.own_of("statue").unwrap().entries.iter().filter_map(|e| match &e.look {
        OwnLook::Own(l) => Some(l.color),
        OwnLook::World(_) => None,
    });
    let colours: Vec<[f64; 3]> = one.collect();
    w.step(FIXED_DT);
    assert!(w.debris.particles.len() > 5);
    for p in &w.debris.particles {
        // (its matter the stone's, where it falls; its colour one of the statue's, to a 254th of its root)
        assert_eq!(p.material, stone);
        let t = p.tint - 2;
        let c = [t % 255, t / 255 % 255, t / 65025 % 255].map(|v| f64::from(v) / 254.0);
        assert!(colours.iter().any(|k| (0..3).all(|a| (k[a].sqrt() - c[a]).abs() < 0.003)), "{c:?}");
    }
}

#[test]
fn a_limb_cut_off_a_piece_shot_out_saved_and_made_again() {
    let mut w = world(|_| {});
    for _ in 0..5 {
        w.step(FIXED_DT);
    }
    let spine = named(&w, "p-checked/head");
    let whole: rustc_hash::FxHashMap<IVec3, Look> = looks(&w, &w.objects[spine]).into_iter().collect();
    // (the head cut through its middle: the top falls, a piece of its own)
    let d = w.objects[spine].volume.dims;
    let cut: Vec<IVec3> = (0..d.x * d.z).map(|i| IVec3::new(i % d.x, d.y / 2, i / d.x)).collect();
    assert!(w.take_cells(spine, &cut) > 100);
    for _ in 0..10 {
        w.step(FIXED_DT);
    }
    let piece = w.objects.iter().find(|(_, o)| o.name.starts_with("p-checked/head-piece")).map(|(id, _)| id).expect("the top of its head");
    assert!(painted_as(&w, &w.objects[piece], &whole) > 500);
    assert!(painted_as(&w, &w.objects[spine], &whole) > 500);

    // Both as a save keeps them, read back, in a world made again from the scene.
    let kept: Vec<ObjectSave> = [piece, spine]
        .iter()
        .map(|&o| {
            let s = w.save_object(o, true).unwrap();
            let text = serde_json::to_string(&s).unwrap();
            assert!(text.contains(r#""paint":["checked","#), "{text}");
            let mut back: ObjectSave = serde_json::from_str(&text).unwrap();
            back.bricks = s.bricks;
            back
        })
        .collect();
    let mut other = world(|_| {});
    assert!(other.load_part(&kept[1]).is_some());
    let again = other.load_object(&kept[0]).unwrap();
    let head = named(&other, "p-checked/head");
    for (here, there) in [(piece, again), (spine, head)] {
        assert_eq!(looks(&w, &w.objects[here]), looks(&other, &other.objects[there]));
    }
    // (an object of no such model: its cells as they are, unpainted)
    let mut strange = kept[0].clone();
    (strange.name, strange.paint) = ("strange".into(), Some(("nobody".into(), None, [0; 3])));
    let o = other.load_object(&strange).unwrap();
    assert!(other.objects[o].volume.paint.is_none());
}

#[test]
fn a_model_added_to_a_world_whose_palette_is_full() {
    let source = FsAssetSource::new(Path::new(SCENES));
    let human = read_scene_model("test-models", "human", &source).unwrap().unwrap();
    assert!(!human.own);
    let spawn = |w: &mut VoxelWorld| {
        let c = json!({ "type": "actor-spawn/v1", "id": "walker", "model": "human", "position": [0, 0, 0] });
        assert!(matches!(w.apply_command(Command::ModelActor(c)), CommandOutcome::Ok));
        named(w, "walker/head")
    };
    // (room for it: entries of the world's, as ever)
    let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
    let before = w.palette.len();
    assert!(w.add_model(&human).unwrap());
    assert_eq!((w.palette.len(), w.palette.own().len()), (before + 17, 0));
    let o = spawn(&mut w);
    assert!(w.objects[o].volume.paint.is_none());
    let want = looks(&w, &w.objects[o]);
    // (none left: its own)
    let mut p = tp_voxel::Palette::new();
    for k in p.len()..250 {
        let look = tp_voxel::LookDraft::color([0.001 * k as f64, 0.4, 0.4]);
        p.define_paint(MaterialRef::Id("stone"), tp_voxel::LookSpec::Inline(look), Some(&format!("s-{k}"))).unwrap();
    }
    let mut full = VoxelWorld::new_empty(p);
    let version = full.palette.version();
    assert!(full.add_model(&human).unwrap() && !full.add_model(&human).unwrap());
    assert_eq!((full.palette.len(), full.palette.own().len()), (250, 1));
    assert_ne!(full.palette.version(), version, "its renderer is to take it");
    let o = spawn(&mut full);
    let got = looks(&full, &full.objects[o]);
    assert_eq!(got.len(), want.len());
    assert!(got.iter().zip(&want).all(|(a, b)| a.0 == b.0 && a.1.same_appearance(&b.1)));
    assert_eq!(full.objects[o].rotation, DQuat::IDENTITY * full.objects[o].rotation);
}
