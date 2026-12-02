//! Soft bodies as the oracle's (`physics/soft.ts`, `rendering/deform.ts`): golden `tools/oracle/dump_soft.mjs`
//! (`tests/data/soft/soft-golden.json`), on `lab`'s rubber block and cushion. Every test is ignored until the step of
//! `docs/plans/physics-port.md` that ports what it compares (section "Soft bodies"): the port's `SoftBody` is a Phase 3 lattice of
//! 16-voxel cells with three link directions, the oracle's a fixed 5 × 4 × 5 lattice with eleven, driven by its carrier's contacts.
//! Where the port has no counterpart yet, the test checks the golden's shape and names the function that will complete it.

use std::path::Path;

use glam::DVec3;
use serde_json::Value;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::object::Mode;
use tp_world::VoxelWorld;

fn golden() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/soft/soft-golden.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// `lab` built by the port, or `None` without the oracle's scenes on this computer.
fn lab() -> Option<VoxelWorld> {
    let scenes = Path::new("C:/Development/Projects/test-voxel-engine/scenes");
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return None;
    }
    let loaded = load_scene("lab", &FsAssetSource::new(scenes)).unwrap();
    Some(VoxelWorld::from_loaded_scene(&loaded))
}

fn v3(x: &Value) -> DVec3 {
    DVec3::new(x[0].as_f64().unwrap(), x[1].as_f64().unwrap(), x[2].as_f64().unwrap())
}

const GRID: usize = 5 * 4 * 5;

/// Soft step 2 (the lattice): each soft object's nodes (rest, mass, centre of mass, box) and links (ends, length) to the bit, the
/// masses summed in the order `each` visits the bricks (`order`: the non-uniform bricks, then the uniform ones, in the oracle's
/// insertion order).
#[test]
#[ignore = "until soft step 2: the oracle's 5 x 4 x 5 lattice (SoftBody::new, update_mass)"]
fn the_lattice_is_the_oracles() {
    let g = golden();
    let Some(w) = lab() else { return };
    let mut problems = Vec::new();
    for want in g["objects"].as_array().unwrap() {
        let id = want["id"].as_str().unwrap();
        let o = w.objects.values().find(|o| o.name == id).unwrap_or_else(|| panic!("{id} not made"));
        assert_eq!(o.mode, Mode::Soft, "{id}");
        assert_eq!(o.volume.solid_count, want["count"].as_u64().unwrap(), "{id}: its cells");
        let s = o.soft.as_ref().unwrap_or_else(|| panic!("{id}: no lattice"));
        let nodes = want["nodes"].as_array().unwrap();
        assert_eq!(nodes.len(), GRID);
        if s.nodes.len() != GRID {
            problems.push(format!("{id}: {} nodes against {GRID}", s.nodes.len()));
            continue;
        }
        for (i, (n, m)) in s.nodes.iter().zip(nodes).enumerate() {
            let mass = m["mass"].as_f64().unwrap();
            if n.rest != v3(&m["rest"]) || n.mass != mass || n.com != v3(&m["com"]) {
                problems.push(format!(
                    "{id}: node {i}: rest {:?} mass {} com {:?} against {} {} {}",
                    n.rest, n.mass, n.com, m["rest"], m["mass"], m["com"]
                ));
            }
            if mass > 0.0 && (n.min != v3(&m["min"]) || n.max != v3(&m["max"])) {
                problems.push(format!("{id}: node {i}: box {:?} {:?} against {} {}", n.min, n.max, m["min"], m["max"]));
            }
        }
        let links = want["links"].as_array().unwrap();
        if s.springs.len() != links.len() {
            problems.push(format!("{id}: {} links against {}", s.springs.len(), links.len()));
        } else {
            for (k, (l, m)) in s.springs.iter().zip(links).enumerate() {
                if [l.a, l.b] != [m[0].as_u64().unwrap() as usize, m[1].as_u64().unwrap() as usize] || l.rest_len != m[2].as_f64().unwrap() {
                    problems.push(format!("{id}: link {k}: {} {} {} against {m}", l.a, l.b, l.rest_len));
                }
            }
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
}

/// Soft step 2: `kick` on a fresh rubber block, three times; every node's rate after (the oracle's `w`, the port's `vel`).
#[test]
#[ignore = "until soft step 2: the oracle's kick (exp(-25 d), bounded to 2 m/s a kick)"]
fn kicks_are_the_oracles() {
    let g = golden();
    let Some(w) = lab() else { return };
    let k = &g["kicks"];
    let o = w.objects.values().find(|o| o.name == k["id"].as_str().unwrap()).unwrap();
    let mut s = o.soft.clone().expect("a lattice");
    for kick in k["kicks"].as_array().unwrap() {
        s.kick(v3(&kick[0]), v3(&kick[1]));
    }
    let want = k["w"].as_array().unwrap();
    assert_eq!(s.nodes.len(), want.len(), "nodes");
    for (i, (n, m)) in s.nodes.iter().zip(want).enumerate() {
        assert_eq!(n.vel, v3(m), "node {i}");
    }
}

/// Soft step 4 (the world): a SOFT object has a carrier body (the oracle's `addObject`: one dynamic Rapier body, its colliders the
/// lattice's node boxes). The port's world gives it none: it hangs where it was placed and nothing touches it.
#[test]
#[ignore = "until soft step 4: a soft object's carrier body and node colliders"]
fn a_soft_object_has_a_carrier_body() {
    let Some(w) = lab() else { return };
    for id in ["rubber", "cushion"] {
        let o = w.objects.values().find(|o| o.name == id).unwrap();
        assert!(o.body.is_some(), "{id}: no carrier body");
    }
}

/// Soft step 2: `cut` (links crossed by a sphere broken) and `update_mass` after a box of cells is removed. Not in the port: the
/// golden's shape is checked; `SoftBody::cut`, `update_mass` and `refresh_topology` complete it (compare `broken`, `fractures`,
/// `topology.active`, `topology.neighbours`, and after the removal every node as in `the_lattice_is_the_oracles`).
#[test]
#[ignore = "until soft step 2: SoftBody::cut, update_mass, refresh_topology"]
fn cuts_and_removals_are_the_oracles() {
    let g = golden();
    let cuts = g["cuts"].as_array().unwrap();
    assert_eq!(cuts.len(), 2);
    assert!(cuts.iter().all(|c| c["broken"].is_array() && c["topology"]["active"].is_array()));
    let r = &g["removal"];
    assert_eq!(r["nodes"].as_array().unwrap().len(), GRID);
    assert!(r["removed"].as_u64().unwrap() > 0 && r["fractures"].as_u64().unwrap() > 0);
    panic!("SoftBody::cut and update_mass are not ported");
}

/// Soft step 3 (the step): each run's steps on a stub carrier and stub contacts. Not in the port (its `step(dt)` reads neither):
/// the golden's shape is checked; `SoftBody::step(dt, carrier, contacts)` completes it: feed each step's carrier and contacts (a null
/// `contacts` repeats the step before's; a contact is `[node, other, impulses, normal, world points, flipped]`, `other` the floor
/// (collider 500, body 9) or the load (collider 501, no body)), then compare `hash` (FNV-1a 64 of the active nodes' `u`, `w` and
/// smoothed force as little-endian f64 bytes, in node order), `stress`, `sleeping`, the collider moves (`placed`, `placedHash`) and,
/// where given, `nodes` and `moves` in full.
#[test]
#[ignore = "until soft step 3: SoftBody::step(dt, carrier, contacts) as the oracle's implicit lattice"]
fn steps_are_the_oracles() {
    let g = golden();
    let runs = g["runs"].as_array().unwrap();
    let names: Vec<&str> = runs.iter().map(|r| r["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["rubber-drop", "cushion-load", "rubber-grab", "rubber-asleep"]);
    for r in runs {
        let steps = r["steps"].as_array().unwrap();
        assert!(steps[0]["contacts"].is_array(), "{}: the first step's contacts given", r["name"]);
        assert!(steps.iter().all(|s| s["hash"].is_string() && s["stress"].is_f64()));
    }
    panic!("SoftBody::step with a carrier and contacts is not ported");
}

/// Soft step 5 (the drawing): `forwardVoxelize` of the dropped block's surface cells with its lattice's f32 positions (dims, offset,
/// count, each brick's FNV-1a 64, the source map's hash) and `displacement` at five points. Not in the port.
#[test]
#[ignore = "until soft step 5: displacement and forward_voxelize (the deformation drawn)"]
fn the_drawn_deformation_is_the_oracles() {
    let g = golden();
    let d = &g["deform"];
    assert_eq!(d["count"], d["sources"]);
    assert_eq!(d["samples"].as_array().unwrap().len(), 5);
    panic!("the soft deformation is not drawn by the port");
}
