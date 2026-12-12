//! Soft bodies as the oracle's (`physics/soft.ts`, `rendering/deform.ts`): golden `tools/oracle/dump_soft.mjs`
//! (`tests/data/soft/soft-golden.json`), on `lab`'s rubber block and cushion. The lattice, its cuts, a box of cells removed, kicks
//! and the step on a stub carrier and stub contacts (every number the lattice reads given by the golden, none from Rapier) are the
//! oracle's to the bit since soft steps 2 and 3 (Session 29). Still ignored: the world's carrier body (soft step 4) and the drawn
//! deformation (soft step 5). Skipped without the oracle's scenes on this computer.

use std::path::Path;

use glam::DVec3;
use rapier3d::prelude::ColliderHandle;
use serde_json::Value;
use tp_physics::{SOFT_GRID, SoftBody, SoftCarrier, SoftContacts, SoftManifold, densities};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::VoxelWorld;
use tp_world::object::Mode;

fn golden() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/soft/soft-golden.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// `lab` built by the port, or `None` without the oracle's scenes on this computer.
fn lab() -> Option<VoxelWorld> {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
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

fn u32s(x: &Value) -> Vec<u32> {
    x.as_array().unwrap().iter().map(|k| k.as_u64().unwrap() as u32).collect()
}

fn usizes(x: &Value) -> Vec<usize> {
    x.as_array().unwrap().iter().map(|k| k.as_u64().unwrap() as usize).collect()
}

const GRID: usize = SOFT_GRID[0] * SOFT_GRID[1] * SOFT_GRID[2];

/// FNV-1a 64 of the little-endian bytes of a list of doubles (the script's `fnvF64`).
fn fnv_f64(xs: &[f64]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in xs {
        for b in x.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:x}")
}

/// The lattice against the golden's (nodes: rest, mass, centre of mass, box; links: ends, length, broken; fractures).
fn lattice_problems(id: &str, s: &SoftBody, want: &Value) -> Vec<String> {
    let mut problems = Vec::new();
    let nodes = want["nodes"].as_array().unwrap();
    if s.nodes.len() != nodes.len() {
        return vec![format!("{id}: {} nodes against {}", s.nodes.len(), nodes.len())];
    }
    for (i, (n, m)) in s.nodes.iter().zip(nodes).enumerate() {
        let mass = m["mass"].as_f64().unwrap();
        if n.rest != v3(&m["rest"]) || n.mass != mass || n.com != v3(&m["com"]) {
            problems.push(format!("{id}: node {i}: rest {:?} mass {} com {:?} against {} {} {}", n.rest, n.mass, n.com, m["rest"], m["mass"], m["com"]));
        }
        if mass > 0.0 && (n.min != v3(&m["min"]) || n.max != v3(&m["max"])) {
            problems.push(format!("{id}: node {i}: box {:?} {:?} against {} {}", n.min, n.max, m["min"], m["max"]));
        }
    }
    let links = want["links"].as_array().unwrap();
    if s.links.len() != links.len() {
        problems.push(format!("{id}: {} links against {}", s.links.len(), links.len()));
    } else {
        for (k, (l, m)) in s.links.iter().zip(links).enumerate() {
            let w = [0, 1].map(|a| m[a].as_u64().unwrap() as usize);
            if [l.a, l.b] != w || l.length != m[2].as_f64().unwrap() || l.broken != (m[3].as_u64().unwrap() == 1) {
                problems.push(format!("{id}: link {k}: {} {} {} {} against {m}", l.a, l.b, l.length, l.broken));
            }
        }
    }
    if u64::from(s.fractures) != want["fractures"].as_u64().unwrap() {
        problems.push(format!("{id}: {} fractures against {}", s.fractures, want["fractures"]));
    }
    problems
}

fn topology_problems(id: &str, s: &mut SoftBody, want: &Value) -> Vec<String> {
    let t = s.refresh_topology();
    let mut problems = Vec::new();
    if t.active != usizes(&want["active"]) {
        problems.push(format!("{id}: active nodes differ"));
    }
    let neighbours: Vec<Vec<usize>> = want["neighbours"].as_array().unwrap().iter().map(usizes).collect();
    if t.neighbours != neighbours {
        problems.push(format!("{id}: neighbours differ"));
    }
    problems
}

fn soft_of(w: &VoxelWorld, id: &str) -> SoftBody {
    let o = w.objects.values().find(|o| o.name == id).unwrap_or_else(|| panic!("{id} not made"));
    assert_eq!(o.mode, Mode::Soft, "{id}");
    o.soft.clone().unwrap_or_else(|| panic!("{id}: no lattice"))
}

/// Soft step 2 (the lattice): each soft object's nodes and links to the bit, the masses summed in the order `each` visits the
/// bricks (`order`: the bricks of several matters, then the uniform ones, in the oracle's insertion order: ascending keys for a
/// volume built whole).
#[test]
fn the_lattice_is_the_oracles() {
    let g = golden();
    let Some(w) = lab() else { return };
    let mut problems = Vec::new();
    for want in g["objects"].as_array().unwrap() {
        let id = want["id"].as_str().unwrap();
        let o = w.objects.values().find(|o| o.name == id).unwrap();
        assert_eq!(o.volume.solid_count, want["count"].as_u64().unwrap(), "{id}: its cells");
        assert_eq!(want["densityScale"].as_f64().unwrap(), 1.0, "{id}: its density scale");
        let mut bricks: Vec<u32> = o.volume.bricks.keys().map(|k| k.0).collect();
        bricks.sort_unstable();
        let mut uniform: Vec<u32> = o.volume.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, _)| k.0).collect();
        uniform.sort_unstable();
        assert_eq!((bricks, uniform), (u32s(&want["order"]["bricks"]), u32s(&want["order"]["uniform"])), "{id}: its bricks");
        let mut s = soft_of(&w, id);
        assert_eq!(u64::from(s.matter), want["material"].as_u64().unwrap(), "{id}: its matter");
        assert_eq!(s.nodes.len(), GRID);
        problems.extend(lattice_problems(id, &s, want));
        problems.extend(topology_problems(id, &mut s, &want["topology"]));
    }
    assert!(problems.is_empty(), "{problems:#?}");
}

/// Soft step 2: `kick` on a fresh rubber block, three times; every node's rate after.
#[test]
fn kicks_are_the_oracles() {
    let g = golden();
    let Some(w) = lab() else { return };
    let k = &g["kicks"];
    let mut s = soft_of(&w, k["id"].as_str().unwrap());
    for kick in k["kicks"].as_array().unwrap() {
        s.kick(v3(&kick[0]), v3(&kick[1]));
    }
    let want = k["w"].as_array().unwrap();
    assert_eq!(s.nodes.len(), want.len(), "nodes");
    for (i, (n, m)) in s.nodes.iter().zip(want).enumerate() {
        assert_eq!(n.w, v3(m), "node {i}");
    }
}

/// Soft step 4 (the world, Session 29): a SOFT object has a carrier body (the oracle's `addObject`: one dynamic body, its colliders
/// the lattice's node boxes, its mass theirs); stepped, it comes to rest on what is under it and its lattice is driven (no numbers
/// compared: Rapier 0.36's contacts are not the oracle's 0.17's).
#[test]
fn a_soft_object_has_a_carrier_body() {
    let Some(mut w) = lab() else { return };
    let mut start = Vec::new();
    for id in ["rubber", "cushion"] {
        let o = w.objects.values().find(|o| o.name == id).unwrap();
        let body = o.body.unwrap_or_else(|| panic!("{id}: no carrier body"));
        let s = o.soft.as_ref().unwrap();
        let colliders = s.nodes.iter().filter(|n| n.collider.is_some()).count();
        assert_eq!(colliders, s.nodes.iter().filter(|n| n.mass > 0.0).count(), "{id}: a collider a node with matter");
        let mass = s.nodes.iter().map(|n| n.mass).sum::<f64>();
        let rb = w.physics.bodies.get(body).unwrap();
        assert!((f64::from(rb.mass()) - mass).abs() < 1e-3 * mass, "{id}: its body's mass {} against its lattice's {mass}", rb.mass());
        start.push((id, o.position.y));
    }
    let mut driven = [false; 2];
    for _ in 0..240 {
        w.step(1.0 / 60.0);
        for (k, (id, _)) in start.iter().enumerate() {
            let o = w.objects.values().find(|o| o.name == *id).unwrap();
            driven[k] |= o.soft.as_ref().unwrap().nodes.iter().any(|n| n.u.length() > 1e-5);
        }
    }
    for (k, (id, y0)) in start.iter().enumerate() {
        let o = w.objects.values().find(|o| o.name == *id).unwrap();
        assert!(o.position.y <= y0 + 1e-6 && o.position.y > y0 - 2.0, "{id}: from {y0} to {}", o.position.y);
        assert!(o.velocity.length() < 0.05, "{id}: still moving at {:?}", o.velocity);
        assert!(driven[k], "{id}: its lattice never moved");
    }
}

/// Soft step 2: `cut` (links crossed by a sphere broken, one cut after the other) and `update_mass` after a box of the cushion's
/// cells is removed (its bricks visited in the oracle's order after the edit, given by the golden).
#[test]
fn cuts_and_removals_are_the_oracles() {
    let g = golden();
    let Some(w) = lab() else { return };
    let mut problems = Vec::new();
    let mut s = soft_of(&w, "rubber");
    for (k, c) in g["cuts"].as_array().unwrap().iter().enumerate() {
        s.cut(v3(&c["center"]), c["radius"].as_f64().unwrap());
        let broken: Vec<usize> = s.links.iter().enumerate().filter(|(_, l)| l.broken).map(|(i, _)| i).collect();
        if broken != usizes(&c["broken"]) || u64::from(s.fractures) != c["fractures"].as_u64().unwrap() {
            problems.push(format!("cut {k}: links broken {broken:?} against {}", c["broken"]));
        }
        problems.extend(topology_problems(&format!("cut {k}"), &mut s, &c["topology"]));
    }
    let r = &g["removal"];
    let o = w.objects.values().find(|o| o.name == r["id"].as_str().unwrap()).unwrap();
    let mut s = o.soft.clone().unwrap();
    let mut vol = (*o.volume).clone();
    let b = usizes(&r["box"]);
    let mut removed = 0u64;
    for z in b[2]..b[5] {
        for y in b[1]..b[4] {
            for x in b[0]..b[3] {
                let (x, y, z) = (x as i32, y as i32, z as i32);
                if vol.get(x, y, z) != 0 {
                    vol.set(x, y, z, 0);
                    removed += 1;
                }
            }
        }
    }
    assert_eq!(removed, r["removed"].as_u64().unwrap(), "cells removed");
    let density = densities(&w.palette);
    s.update_mass_in_order(&vol, &density, &u32s(&r["order"]["bricks"]), &u32s(&r["order"]["uniform"]));
    problems.extend(lattice_problems("removal", &s, r));
    problems.extend(topology_problems("removal", &mut s, &r["topology"]));
    assert!(problems.is_empty(), "{problems:#?}");
}

/// The script's stub contacts: the step's entries `[node, other, impulses, normal, points, flipped]`, `contactPairsWith` once per
/// entry of the node, `contactPair` every entry of the node and that other (the floor: collider 500 of body 9; the load: collider
/// 501 without a body).
struct Stub<'a>(&'a [Value]);

impl SoftContacts for Stub<'_> {
    fn each(&self, node: usize, f: &mut dyn FnMut(i64, &SoftManifold)) {
        let key = |other: &str| if other == "floor" { 9 } else { -1 - 501 };
        for e in self.0.iter().filter(|e| e[0].as_u64() == Some(node as u64)) {
            let other = e[1].as_str().unwrap();
            for m in self.0.iter().filter(|m| m[0].as_u64() == Some(node as u64) && m[1].as_str() == Some(other)) {
                let manifold = SoftManifold {
                    points: m[4].as_array().unwrap().iter().map(v3).collect(),
                    impulses: m[2].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect(),
                    normal: v3(&m[3]),
                    flipped: m[5].as_bool().unwrap(),
                };
                f(key(other), &manifold);
            }
        }
    }
}

/// Soft step 3 (the step): each run's steps on a stub carrier and stub contacts (a null `contacts` repeats the step before's), then
/// the hash of the active nodes' `u`, `w` and smoothed force, the stress, asleep or not, the collider moves (count and hash), the
/// carrier woken; in full at a few steps; the f32 positions at the end.
#[test]
fn steps_are_the_oracles() {
    let g = golden();
    let Some(w) = lab() else { return };
    let mut problems = Vec::new();
    for r in g["runs"].as_array().unwrap() {
        let name = r["name"].as_str().unwrap();
        let mut s = soft_of(&w, r["id"].as_str().unwrap());
        let mat = w.palette.material(s.matter).unwrap();
        let (compliance, zeta) = (mat.shape_compliance.unwrap_or(1e-3), mat.damping_ratio.unwrap_or(0.3));
        for (i, n) in s.nodes.iter_mut().enumerate() {
            if n.mass > 0.0 {
                n.collider = Some(ColliderHandle::from_raw_parts(i as u32, 0));
            }
        }
        let dt = r["dt"].as_f64().unwrap();
        if !r["grab"].is_null() {
            s.begin_grab(v3(&r["grab"]["at"]));
        }
        let mut now: Vec<Value> = Vec::new();
        for (k, step) in r["steps"].as_array().unwrap().iter().enumerate() {
            let c = &step["carrier"];
            let q = c["q"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect::<Vec<_>>();
            let carrier = SoftCarrier {
                velocity: v3(&c["v"]),
                rotation: [q[0], q[1], q[2], q[3]],
                translation: v3(&c["t"]),
                sleeping: c["sleeping"].as_bool().unwrap(),
            };
            if let Some(list) = step["contacts"].as_array() {
                now = list.clone();
            }
            if let (false, Some(grab)) = (r["grab"].is_null(), s.grab.as_mut()) {
                grab.1 = v3(&r["grab"]["target"]);
            }
            let out = s.step(dt, &carrier, &Stub(&now), compliance, zeta);
            let state: Vec<f64> = s
                .nodes
                .iter()
                .filter(|n| n.mass > 0.0)
                .flat_map(|n| {
                    let f = n.force.unwrap_or(DVec3::ZERO);
                    [n.u.x, n.u.y, n.u.z, n.w.x, n.w.y, n.w.z, f.x, f.y, f.z]
                })
                .collect();
            let placed: Vec<f64> = out.moves.iter().flat_map(|(i, t)| [*i as f64, t.x, t.y, t.z]).collect();
            let at = format!("{name}: step {k}");
            if fnv_f64(&state) != step["hash"].as_str().unwrap() {
                let detail = step["nodes"].as_array().and_then(|nodes| {
                    nodes.iter().find_map(|m| {
                        let n = &s.nodes[m["i"].as_u64().unwrap() as usize];
                        (n.u != v3(&m["u"]) || n.w != v3(&m["w"])).then(|| format!(" (node {}: u {:?} w {:?} against {} {})", m["i"], n.u, n.w, m["u"], m["w"]))
                    })
                });
                problems.push(format!("{at}: the lattice differs{}", detail.unwrap_or_default()));
            }
            if s.stress.to_bits() != step["stress"].as_f64().unwrap().to_bits() {
                problems.push(format!("{at}: stress {} against {}", s.stress, step["stress"]));
            }
            if s.sleeping != step["sleeping"].as_bool().unwrap() {
                problems.push(format!("{at}: asleep {} against {}", s.sleeping, step["sleeping"]));
            }
            if out.moves.len() as u64 != step["placed"].as_u64().unwrap() || fnv_f64(&placed) != step["placedHash"].as_str().unwrap() {
                problems.push(format!("{at}: {} colliders moved against {}", out.moves.len(), step["placed"]));
            }
            if u64::from(out.wake) != step["woke"].as_u64().unwrap() {
                problems.push(format!("{at}: woke {} against {}", out.wake, step["woke"]));
            }
        }
        let positions: Vec<u32> = s.positions().iter().map(|p| p.to_bits()).collect();
        let want: Vec<u32> = r["positions"].as_array().unwrap().iter().map(|p| (p.as_f64().unwrap() as f32).to_bits()).collect();
        if positions != want {
            problems.push(format!("{name}: positions differ"));
        }
    }
    assert!(problems.is_empty(), "{} problems:\n{}", problems.len(), problems.join("\n"));
}

/// Soft step 5 (the drawing): `forwardVoxelize` of the dropped block's surface cells with its lattice's f32 positions (dims, offset,
/// count, each brick's FNV-1a 64, the source map's hash) and `displacement` at five points.
#[test]
fn the_drawn_deformation_is_the_oracles() {
    use tp_physics::deform::{displacement, forward_voxelize, surface_cells};
    let g = golden();
    let Some(w) = lab() else { return };
    let d = &g["deform"];
    let o = w.objects.values().find(|o| o.name == d["id"].as_str().unwrap()).unwrap();
    let nodes: Vec<f32> = g["runs"][0]["positions"].as_array().unwrap().iter().map(|p| p.as_f64().unwrap() as f32).collect();
    let size = o.volume.dims.as_dvec3() * 0.01;
    for s in d["samples"].as_array().unwrap() {
        assert_eq!(displacement(v3(&s["p"]), size, &nodes), v3(&s["d"]), "displacement at {}", s["p"]);
    }
    let cells = surface_cells(&o.volume);
    assert_eq!(cells.len() as u64, d["surface"].as_u64().unwrap());
    let out = forward_voxelize(o.volume.dims, &cells, &nodes).expect("within its bounds");
    assert_eq!(serde_json::json!(out.volume.dims.to_array()), d["dims"]);
    assert_eq!(out.offset, v3(&d["offset"]));
    assert_eq!(out.volume.solid_count, d["count"].as_u64().unwrap());
    let fnv = |xs: &mut dyn Iterator<Item = i64>| format!("{:x}", xs.fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3)));
    for b in d["bricks"].as_array().unwrap() {
        let key = tp_voxel::BrickKey(b[0].as_u64().unwrap() as u32);
        let cells = out.volume.brick_data(key);
        assert_eq!(fnv(&mut cells.iter().map(|&c| i64::from(c))), b[1].as_str().unwrap(), "brick {key:?}");
    }
    assert_eq!(out.sources.len() as u64, d["sources"].as_u64().unwrap());
    assert_eq!(fnv(&mut out.sources.iter().flat_map(|s| [s.0, s.1])), d["sourcesHash"].as_str().unwrap());
}
