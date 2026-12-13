//! The dressed character of `scenes/test-cloth.json` (`scenes/models/dressed.vox.json.gz`), made again from the generated humanoid
//! (`scenes/models/humanoid.glb`): a pleated skirt and a cape laid over its body, cell by cell, each a part of its own, and two clips more, a crouch
//! and a roll. Its file says its skin, its joints and its cloth: what a game that makes its characters in cells writes.
//!
//! cargo run --release -p tp-scene --example dressed_humanoid

use std::io::Write;
use std::path::Path;

use serde_json::json;
use tp_scene::models::cells::{each_cell, pack_part};
use tp_scene::models::skin::{SkinData, SkinOption, decode, encode};
use tp_scene::models::{ClipData, JointsMode, ModelData, ModelPartData, SceneModelSpec, TrackData, model_data, to_base64};

/// Cells of room made around the body for its clothes.
const ROOM: i32 = 32;

fn floats(v: &[f32]) -> String {
    to_base64(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

/// A turn about x (degrees): a leg forward, a forearm up below 0.
fn pitch(deg: f64) -> [f32; 4] {
    let h = deg.to_radians() * 0.5;
    [h.sin() as f32, 0.0, 0.0, h.cos() as f32]
}

/// A clip of `duration` s: each bone's pitch at evenly spaced keys, and the hips' height and way forward (m).
fn clip(d: &ModelData, name: &str, duration: f64, bones: &[(&str, &[f64])], hips: &[[f64; 2]]) -> ClipData {
    let bone = |n: &str| d.skeleton.as_ref().unwrap().bones.iter().position(|b| b.name == n).unwrap() as i32;
    let times = |n: usize| floats(&(0..n).map(|k| (k as f64 / (n - 1) as f64 * duration) as f32).collect::<Vec<_>>());
    let mut tracks: Vec<TrackData> = bones
        .iter()
        .map(|(n, keys)| TrackData {
            bone: bone(n),
            path: "rotation".into(),
            step: false,
            times: times(keys.len()),
            values: floats(&keys.iter().flat_map(|&k| pitch(k)).collect::<Vec<_>>()),
        })
        .collect();
    tracks.push(TrackData {
        bone: bone("hips"),
        path: "translation".into(),
        step: false,
        times: times(hips.len()),
        values: floats(&hips.iter().flat_map(|h| [0.0, h[0] as f32, h[1] as f32]).collect::<Vec<_>>()),
    });
    ClipData { name: name.into(), duration, pace: None, tracks }
}

fn main() {
    let scenes = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/models");
    let spec: SceneModelSpec = serde_json::from_value(json!({ "id": "dressed", "skin": true, "interior": { "color": [0.42, 0.03, 0.02] } })).unwrap();
    let mut d = model_data(&std::fs::read(scenes.join("humanoid.glb")).unwrap(), &spec, &mut |_| unreachable!()).unwrap();

    // Room around it: its box larger, its parts where they were in the model's space, its skin's cells numbered again.
    let old = d.dims;
    d.dims = [old[0] + 2 * ROOM, old[1], old[2] + 2 * ROOM];
    d.origin = [d.origin[0] - ROOM as f64 * d.cell, d.origin[1], d.origin[2] - ROOM as f64 * d.cell];
    for p in &mut d.parts {
        (p.lo[0], p.lo[2]) = (p.lo[0] + ROOM, p.lo[2] + ROOM);
    }
    let Some(SkinOption::With(skin)) = d.skin.take() else { panic!("a skin") };
    let moved: Vec<_> = decode(&skin.weights.unwrap())
        .unwrap()
        .into_iter()
        .map(|(k, s)| {
            let (x, y, z) = (k as i32 % old[0], k as i32 / old[0] % old[1], k as i32 / (old[0] * old[1]));
            ((x + ROOM + d.dims[0] * (y + d.dims[1] * (z + ROOM))) as u32, s)
        })
        .collect();
    d.skin = Some(SkinOption::With(SkinData { weights: Some(encode(&moved)), ..skin_near() }));

    let [nx, ny, nz] = d.dims;
    let at = |c: [i32; 3]| (c[0] + nx * (c[1] + ny * c[2])) as usize;
    let mut body = vec![false; (nx * ny * nz) as usize];
    let mut arm = body.clone();
    for p in 0..d.parts.len() {
        let is_arm = d.parts[p].name.contains("Arm") || d.parts[p].name.contains("hand");
        each_cell(&d, p, |c, _| {
            body[at(c)] = true;
            arm[at(c)] |= is_arm;
        });
    }
    // Its colours: after the body's.
    let mut colour = |name: &str, c: [f64; 3]| {
        d.palette.push(format!("dressed-{name}"));
        d.colors.push(c);
        d.palette.len() as u8
    };
    let (cloth, hem, cape, band) = (colour("cloth", [0.62, 0.55, 0.4]), colour("hem", [0.4, 0.07, 0.04]), colour("cape", [0.05, 0.16, 0.2]), colour("band", [0.7, 0.5, 0.16]));
    let cell = |m: f64, a: usize| ((m - d.origin[a]) / d.cell).floor() as i32;
    let (cx, cz) = (cell(0.0, 0), cell(0.0, 2));

    // The skirt: from the hips to over the knees, round the body and wider as it goes down, in pleats.
    let (top, foot) = (cell(1.02, 1), cell(0.62, 1));
    let mut skirt = Vec::new();
    for y in foot..=top {
        let t = (top - y) as f64 / (top - foot) as f64;
        // (how far the body goes in each direction there, its arms left out)
        let out = |a: f64| (0..60).filter(|&r| {
            let c = [cx + (a.sin() * r as f64).round() as i32, y, cz + (a.cos() * r as f64).round() as i32];
            c[0] > 0 && c[0] < nx && c[2] > 0 && c[2] < nz && body[at(c)] && !arm[at(c)]
        }).max().unwrap_or(0) as f64;
        for z in 0..nz {
            for x in 0..nx {
                let (u, v) = ((x - cx) as f64, (z - cz) as f64);
                let (a, r) = (u.atan2(v), u.hypot(v));
                let flare = 1.0 / ((a.sin() / (17.0 + 9.0 * t)).powi(2) + (a.cos() / (13.0 + 10.0 * t)).powi(2)).sqrt();
                let ring = flare.max(out(a) + 1.0) + 1.1 * t * (14.0 * a).sin();
                // (over an arm that hangs there at rest: each part has its own cells, they part as soon as it moves)
                if r >= ring && r < ring + 2.0 && (!body[at([x, y, z])] || arm[at([x, y, z])]) {
                    skirt.push(([x, y, z], if y < foot + 3 { hem } else { cloth }));
                }
            }
        }
    }
    // The cape: from the shoulders to the calves, laid on the back, then off it, in folds.
    let (top, foot) = (cell(1.42, 1), cell(0.42, 1));
    let mut sheet = Vec::new();
    // (where the back is there, a hand's width around; past the shoulders, as at their end)
    let back_at = |x: i32, y: i32| -> Option<i32> { (x - 3..=x + 3).filter_map(|x| (1..cz).find(|&z| body[at([x, y, z])] && !arm[at([x, y, z])])).min() };
    let back = |x: i32, y: i32| (0..24).find_map(|k| back_at(if x < cx { x + k } else { x - k }, y)).unwrap_or(cz - 8) as f64;
    let shoulder: Vec<f64> = (-26..=26).map(|k| back(cx + k, top)).collect();
    for y in foot..=top {
        let t = (top - y) as f64 / (top - foot) as f64;
        let half = 19.0 + 7.0 * t;
        let mut row: Vec<(i32, i32)> = Vec::new();
        for x in (cx - half as i32)..=(cx + half as i32) {
            let hung = shoulder[(x - cx + 26) as usize] - 1.0 - 16.0 * (1.6 * t).min(1.0) + 1.8 * (0.35 * (x - cx) as f64).sin() * (2.0 * t).min(1.2);
            row.push((x, hung.min(back(x, y) - 2.0).round() as i32));
        }
        // (no column more than a cell behind the next: its two cells thick, a step of two would be a slit)
        for k in 1..row.len() {
            row[k].1 = row[k].1.min(row[k - 1].1 + 1);
        }
        for k in (1..row.len()).rev() {
            row[k - 1].1 = row[k - 1].1.min(row[k].1 + 1);
        }
        for (x, z) in row {
            for k in 0..2 {
                let c = [x, y, z - k];
                sheet.push((c, if (4..7).contains(&(y - foot)) { band } else { cape }));
            }
        }
    }
    let part = |n: &str| d.parts.iter().position(|p| p.name == n).unwrap();
    for (name, pin, cells) in [("skirt", part("hips"), &skirt), ("cape", part("spine1"), &sheet)] {
        let of = ModelPartData { name: name.into(), parent: pin as i32, ..d.parts[pin].clone() };
        d.parts.push(pack_part(&of, cells));
    }

    // Two clips more: crouched on one knee (a slow breath), and a roll forward.
    let crouch = clip(
        &d,
        "crouch",
        2.0,
        &[
            ("upLegL", &[-105.0, -108.0, -105.0]), ("legL", &[100.0, 103.0, 100.0]), ("upLegR", &[-35.0, -38.0, -35.0]), ("legR", &[115.0, 118.0, 115.0]),
            ("spine1", &[28.0, 31.0, 28.0]), ("head", &[-18.0, -18.0, -18.0]), ("upperArmL", &[-55.0, -55.0, -55.0]), ("foreArmL", &[-40.0, -40.0, -40.0]),
            ("upperArmR", &[-20.0, -20.0, -20.0]), ("foreArmR", &[-30.0, -30.0, -30.0]),
        ],
        &[[0.56, 0.0], [0.54, 0.0], [0.56, 0.0]],
    );
    let tuck = |deep: f64| [0.0, 0.7 * deep, deep, deep, deep, 0.7 * deep, 0.0];
    let roll = clip(
        &d,
        "roll",
        1.2,
        &[
            ("hips", &[0.0, 60.0, 120.0, 180.0, 240.0, 300.0, 360.0]), ("upLegL", &tuck(-120.0)), ("upLegR", &tuck(-115.0)), ("legL", &tuck(125.0)),
            ("legR", &tuck(120.0)), ("spine1", &tuck(45.0)), ("head", &tuck(35.0)), ("upperArmL", &tuck(-70.0)), ("upperArmR", &tuck(-70.0)),
            ("foreArmL", &tuck(-80.0)), ("foreArmR", &tuck(-80.0)),
        ],
        // (on the spot: it comes back to where it started)
        &[[0.95, 0.0], [0.62, 0.2], [0.45, 0.35], [0.34, 0.4], [0.36, 0.3], [0.6, 0.1], [0.95, 0.0]],
    );
    d.skeleton.as_mut().unwrap().clips.extend([crouch, roll]);
    d.joints = Some(JointsMode::Overlap);
    d.cloth = Some(serde_json::from_value(json!([
        { "part": "skirt", "pin": "hips", "grid": [24, 10], "collide": ["upLegL", "upLegR", "legL", "legR", "hips"] },
        { "part": "cape", "pin": "spine1", "grid": [14, 18] }
    ])).unwrap());
    let cells: u64 = d.parts.iter().map(|p| p.count).sum();
    d.stats = json!({ "cells": cells, "parts": d.parts.len() });

    let file = json!({ "format": "voxel-model/1", "matter": "plastic", "model": d });
    let out = scenes.join("dressed.vox.json.gz");
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    gz.write_all(serde_json::to_string(&file).unwrap().as_bytes()).unwrap();
    let bytes = gz.finish().unwrap();
    std::fs::write(&out, &bytes).unwrap();
    println!("{}: {} KB, {} cells of skirt, {} of cape", out.display(), bytes.len() / 1024, skirt.len(), sheet.len());
}

fn skin_near() -> SkinData {
    SkinData { near: true, ..SkinData::plain() }
}
