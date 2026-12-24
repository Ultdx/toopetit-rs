//! A save its store could not write: told, and the next one writes all of the world again.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use common::scene;
use glam::{DQuat, DVec3};
use tp_net::store::{Threaded, WorldStore};
use tp_net::{MemoryStore, WorldSaver};
use tp_world::saved::Baseline;
use tp_world::{Command, Mode, UndoMode, VoxelWorld};

fn block(dims_cm: [i32; 3], origin: DVec3, material: u8) -> Command {
    Command::AddBlock { name: "a block".into(), origin, rotation: DQuat::IDENTITY, dims_cm, material, mode: Mode::Static, undo: UndoMode::None }
}

/// A store that refuses every commit while `full`.
struct Full {
    kept: MemoryStore,
    full: Arc<AtomicBool>,
}

impl WorldStore for Full {
    fn load(&mut self) -> Result<Vec<(String, Vec<u8>)>, String> {
        self.kept.load()
    }
    fn commit(&mut self, put: Vec<(String, Vec<u8>)>, gone: Vec<String>) -> Result<(), String> {
        if self.full.load(Ordering::Relaxed) { Err("the disk is full".into()) } else { self.kept.commit(put, gone) }
    }
}

#[test]
fn a_save_that_failed_is_written_whole_by_the_next() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    for threaded in [false, true] {
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        let base = || Baseline::of(&VoxelWorld::from_loaded_scene(&loaded));
        let (kept, full) = (MemoryStore::default(), Arc::new(AtomicBool::new(false)));
        let store = Full { kept: kept.clone(), full: Arc::clone(&full) };
        let mut saver = WorldSaver::new(if threaded { Box::new(Threaded::new(Box::new(store))) } else { Box::new(store) }, id, base());
        let at = w.focus;
        let mut save = |w: &VoxelWorld| saver.save(w, &serde_json::Value::Null, &|_| false).map(|_| ()).and_then(|()| saver.flush());
        let stone = w.palette.material_index("stone").unwrap();
        let first = w.apply_command(block([30, 30, 30], at + DVec3::Y * 4.0, stone));
        w.apply_command(Command::Dig { center: at, radius_m: 0.6, material: None });
        save(&w).expect("written");
        // (while it is refused: matter dug, an object made, one gone)
        full.store(true, Ordering::Relaxed);
        w.apply_command(Command::Dig { center: at + DVec3::X * 3.0, radius_m: 0.6, material: None });
        w.apply_command(block([20, 40, 20], at + DVec3::new(1.0, 4.0, 0.0), stone));
        let tp_world::CommandOutcome::Spawned(first) = first else { panic!("{first:?}") };
        w.apply_command(Command::RemoveObject { object: first, undo: UndoMode::None });
        assert!(save(&w).is_err(), "told");
        full.store(false, Ordering::Relaxed);
        save(&w).expect("written");
        let whole = MemoryStore::default();
        WorldSaver::new(Box::new(whole.clone()), id, base()).save(&w, &serde_json::Value::Null, &|_| false).unwrap();
        // (an object's number is its saver's own)
        let told = |s: &MemoryStore| {
            let mut v: Vec<(String, Vec<u8>)> = s.0.lock().unwrap().iter().map(|(k, v)| (if k.starts_with("obj/") { "obj".into() } else { k.clone() }, v.clone())).collect();
            v.sort();
            v
        };
        let (a, b) = (told(&kept), told(&whole));
        assert!(a.iter().any(|r| r.0.starts_with("col/")) && a.iter().any(|r| r.0 == "obj"));
        let differ: Vec<&str> = a.iter().filter(|r| !b.contains(r)).chain(b.iter().filter(|r| !a.contains(r))).map(|r| r.0.as_str()).collect();
        assert!(differ.is_empty(), "threaded {threaded}: {differ:?}");
    }
}

/// A world read back whose first save is refused: all of it is written by the next, what was read known as written no more.
#[test]
fn a_world_read_back_whose_first_save_failed_is_written_whole_by_the_next() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let made = || VoxelWorld::from_loaded_scene(&loaded);
    let nobody = &serde_json::Value::Null;
    for threaded in [false, true] {
        let kept = MemoryStore::default();
        let mut w = made();
        let (at, stone) = (w.focus, w.palette.material_index("stone").unwrap());
        w.apply_command(block([30, 30, 30], at + DVec3::Y * 4.0, stone));
        w.apply_command(Command::Dig { center: at, radius_m: 0.6, material: None });
        WorldSaver::new(Box::new(kept.clone()), id, Baseline::of(&made())).save(&w, nobody, &|_| false).unwrap();

        let full = Arc::new(AtomicBool::new(false));
        let store = Full { kept: kept.clone(), full: Arc::clone(&full) };
        let mut w = made();
        let mut saver = WorldSaver::new(if threaded { Box::new(Threaded::new(Box::new(store))) } else { Box::new(store) }, id, Baseline::of(&w));
        saver.load(&mut w, &mut |_, _| {}).unwrap().expect("a save");
        full.store(true, Ordering::Relaxed);
        w.apply_command(Command::Dig { center: at + DVec3::X * 3.0, radius_m: 0.6, material: None });
        assert!(saver.save(&w, nobody, &|_| false).map(|_| ()).and_then(|()| saver.flush()).is_err(), "told");
        // (as a disk may leave it: some of what was there is no more)
        kept.0.lock().unwrap().retain(|k, _| !k.starts_with("col/") && !k.starts_with("obj/"));
        full.store(false, Ordering::Relaxed);
        saver.save(&w, nobody, &|_| false).unwrap();
        saver.flush().unwrap();
        let whole = MemoryStore::default();
        WorldSaver::new(Box::new(whole.clone()), id, Baseline::of(&made())).save(&w, nobody, &|_| false).unwrap();
        let (a, b) = (kept.0.lock().unwrap().clone(), whole.0.lock().unwrap().clone());
        assert!(a.keys().any(|k| k.starts_with("col/")) && a.keys().any(|k| k.starts_with("obj/")));
        assert!(a.keys().eq(b.keys()), "threaded {threaded}: {:?} and {:?}", a.keys(), b.keys());
        assert!(a == b, "threaded {threaded}");
    }
}
