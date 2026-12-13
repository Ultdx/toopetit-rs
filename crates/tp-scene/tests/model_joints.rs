//! `joints: "overlap"` (`models/joints.rs`): the cells around a joint held by both its parts. Nothing made nor lost at rest, the ball they
//! share whole in each, so that no hole opens there however far the joint bends; and without the option, the model as it always was.

use std::path::Path;

use serde_json::json;
use tp_scene::models::cells::{ModelGrid, each_cell};
use tp_scene::models::joints::cuts;
use tp_scene::models::{ModelData, SceneModelSpec, model_data};

const SCENES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");

fn humanoid(more: serde_json::Value) -> ModelData {
    let mut spec = json!({ "id": "human", "url": "models/humanoid.glb", "interior": { "color": [0.42, 0.03, 0.02] } });
    spec.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    let spec: SceneModelSpec = serde_json::from_value(spec).unwrap();
    let bytes = std::fs::read(Path::new(SCENES).join("models/humanoid.glb")).unwrap();
    let mut d = model_data(&bytes, &spec, &mut |_| unreachable!()).unwrap();
    d.prepare(&spec).unwrap();
    d
}

#[test]
fn a_joint_overlapped_is_whole_in_both_its_parts() {
    let (cut, shared) = (humanoid(json!({})), humanoid(json!({ "joints": "overlap" })));
    assert_eq!(cut, humanoid(json!({ "joints": "cut" })), "cut: the model as it is without the option");
    assert_eq!(cut.parts.len(), shared.parts.len());
    let (a, b) = (ModelGrid::of(&cut).unwrap(), ModelGrid::of(&shared).unwrap());
    // (at rest: the same matter at the same places, and each part still has all that was its own)
    assert!(a.cells.iter().zip(&b.cells).all(|(x, y)| (*x == 0) == (*y == 0)), "the model at rest has the same cells");
    for p in 0..cut.parts.len() {
        each_cell(&cut, p, |c, colour| {
            let lo = shared.parts[p].lo;
            assert_eq!(shared.cell_of(p, c[0] - lo[0], c[1] - lo[1], c[2] - lo[2]), colour, "{}: {c:?}", cut.parts[p].name);
        });
    }
    let joints = cuts(&cut, &a);
    assert_eq!(joints.len(), cut.parts.len() - 1, "each part but the root has its joint");
    let name = |p: usize| cut.parts[p].name.as_str();
    assert!(joints.iter().any(|c| name(c.child) == "legL" && name(c.parent) == "upLegL"), "a knee");
    let holds = |p: usize, c: [i32; 3]| {
        let lo = shared.parts[p].lo;
        shared.cell_of(p, c[0] - lo[0], c[1] - lo[1], c[2] - lo[2]) != 0
    };
    for j in &joints {
        println!("{:10} on {:10} limb {:5.1} reach {:5.1} within {:5.1}", name(j.child), name(j.parent), j.limb, j.reach, j.within);
        // (the ball: whole in both, unless a third part has some of it: a wrist by a finger)
        let r = j.within;
        let (mut inside, mut missing) = (0, 0);
        for z in -20..=20 {
            for y in -20..=20 {
                for x in -20..=20 {
                    let c = [0, 1, 2].map(|k| j.pivot[k].floor() as i32 + [x, y, z][k]);
                    let d: f64 = (0..3).map(|k| (c[k] as f64 + 0.5 - j.pivot[k]).powi(2)).sum();
                    let Some(k) = a.bounds.at(c).filter(|_| d.sqrt() < r) else { continue };
                    if a.part[k] as usize != j.child + 1 && a.part[k] as usize != j.parent + 1 {
                        continue;
                    }
                    inside += 1;
                    missing += usize::from(!holds(j.child, c) || !holds(j.parent, c));
                }
            }
        }
        assert_eq!(missing, 0, "{} on {}: {missing} of {inside} cells of the ball not in both", name(j.child), name(j.parent));
        assert!(j.within <= j.reach && j.limb > 0.0);
    }
    // (an elbow and a knee are limbs whose pivot is their axis: the ball is the limb's, and closes it)
    for limb in ["foreArmL", "legR"] {
        let j = joints.iter().find(|c| name(c.child) == limb).unwrap();
        assert!(j.within > 0.6 * j.limb, "{limb}: a ball of {:.1} cells in a limb of {:.1}", j.within, j.limb);
    }
}
