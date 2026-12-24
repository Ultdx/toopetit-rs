//! A blast's chunks thrown against a tall wall come to rest on the floor, none in the air beside the wall (Yohan, 5/12: after a wall was
//! blasted, pieces hung beside it). Sliding down along a wall counted among a chunk's slides, as the oracle's: a chunk sliding down 3 m
//! of wall spent its 600 in a second or two and froze where it was.

use std::sync::Arc;

use glam::{DQuat, DVec3, IVec3};
use slotmap::SlotMap;
use tp_physics::static_matter::{StaticMatter, StaticObjectEntry};
use tp_physics::{FlyingChunk, ObjectId, chunk_holder, step_flying_chunks};
use tp_voxel::{BrickKey, Palette, SparseVolume};

/// A static box of `dims` cells (whole bricks of stone) with its corner at `at` (m).
fn slab(id: ObjectId, at: DVec3, dims: IVec3) -> StaticObjectEntry {
    let mut v = SparseVolume::new(dims);
    for z in 0..dims.z / 16 {
        for y in 0..dims.y / 16 {
            for x in 0..dims.x / 16 {
                v.set_uniform(BrickKey::new(x as u32, y as u32, z as u32), 1);
            }
        }
    }
    let size = dims.as_dvec3() * 0.01;
    StaticObjectEntry {
        id,
        position: at,
        inv_rotation: DQuat::IDENTITY,
        lo: at,
        hi: at + size,
        dims: dims.to_array(),
        revision: 1,
        volume: Arc::new(v),
    }
}

#[test]
fn chunks_thrown_against_a_wall_rest_on_the_floor() {
    let palette = Palette::new();
    let mut ids: SlotMap<ObjectId, ()> = SlotMap::with_key();
    let (floor, wall) = (ids.insert(()), ids.insert(()));
    let mut statics = StaticMatter::new(&palette);
    // (a floor 6.4 × 6.4 m, its top at 0; a wall 16 cm thick and 4.8 m tall standing on it at x = 3.2 m)
    statics.set_objects(vec![
        slab(floor, DVec3::new(0.0, -0.32, 0.0), IVec3::new(640, 32, 640)),
        slab(wall, DVec3::new(3.2, 0.0, 0.0), IVec3::new(16, 480, 640)),
    ]);
    // (chunks of 8 to 24 cm, at 1 to 4.5 m, thrown at the wall, tumbling)
    let mut chunks = Vec::new();
    for k in 0..24 {
        let edge = 8 + (k % 3) * 8;
        let mut v = SparseVolume::new(IVec3::splat(edge));
        for z in 0..edge {
            for y in 0..edge {
                for x in 0..edge {
                    v.set(x, y, z, 1);
                }
            }
        }
        let (center_local, feet_local) = FlyingChunk::compute_feet(&v);
        let y = 1.0 + 0.15 * k as f64;
        chunks.push(FlyingChunk {
            object: ids.insert(()),
            parent: None,
            born_tick: 0,
            position: DVec3::new(2.4 + 0.02 * k as f64, y, 0.8 + 0.2 * k as f64),
            rotation: DQuat::from_rotation_y(0.3 * k as f64),
            velocity: DVec3::new(3.0 + 0.2 * k as f64, 1.0 - 0.1 * k as f64, 0.3),
            angular_velocity: DVec3::new(0.5, 2.0, -1.0) * (k % 4) as f64,
            center_local,
            feet_local,
            cells: (edge * edge * edge) as usize,
            slides: 0,
            through: false,
            bounced: false,
            leans: false,
            settled: false,
        });
    }
    for tick in 1..=1200 {
        step_flying_chunks(&mut chunks, 1.0 / 60.0, tick, -50.0, &statics);
        if chunks.iter().all(|c| c.settled) {
            break;
        }
    }
    let mut aired = Vec::new();
    for c in &chunks {
        assert!(c.settled, "a chunk still flying after 20 s at {:.2}", c.position);
        let low = c.feet_local.iter().map(|f| (c.position + c.rotation * *f).y).fold(f64::INFINITY, f64::min);
        let held = chunk_holder(&statics, c.object, &c.feet_local, c.position, c.rotation);
        // (on the floor: its lowest point within a few cm of its top; or held from under it, on another's ledge)
        if low > 0.08 || held.is_none() {
            aired.push(format!("{:.2} (its lowest point at {low:.2} m, held {})", c.position, held.is_some()));
        }
    }
    assert!(aired.is_empty(), "{} of {} chunks at rest in the air: {aired:#?}", aired.len(), chunks.len());
}
