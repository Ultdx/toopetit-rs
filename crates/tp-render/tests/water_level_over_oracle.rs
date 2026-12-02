//! Oracle parity test for `WaterSurface.levelOver` (`tools/oracle/dump_water_rest.mjs`, `levelOver` case in
//! `crates/tp-world/tests/data/water-rest.json`).

use serde_json::Value;
use tp_render::basins::{BasinDraw, BasinDrawTile, BasinPage, WaterTileSurface};

fn set_bit(mask: &mut [u32; 8], x: i32, z: i32) {
    let i = ((x & 15) + 16 * (z & 15)) as usize;
    mask[i >> 5] |= 1u32 << (i & 31);
}

#[test]
fn water_surface_level_over_matches_oracle() {
    let golden: Value = serde_json::from_str(include_str!("../../tp-world/tests/data/water-rest.json")).unwrap();
    let g = &golden["levelOver"];

    let mut page = BasinPage::default();
    let cell = 0.16;
    let origin = [10.0, -5.0, 20.0];

    let ground = Box::new([10.0f32; 256]);
    let mut depth = Box::new([0.0f32; 256]);
    let mut basin = Box::new([0u8; 256]);
    depth[2 + 16 * 3] = 5.0;
    depth[4 + 16 * 3] = 0.05;
    basin[6 + 16 * 3] = 1;

    let mut lake_mask = [0u32; 8];
    set_bit(&mut lake_mask, 6, 3);
    set_bit(&mut lake_mask, 10, 10);
    let mut lake_ground = Box::new([10.0f32; 256]);
    lake_ground[10 + 16 * 10] = 12.0;

    let mut cave_mask = [0u32; 8];
    set_bit(&mut cave_mask, 12, 12);
    set_bit(&mut cave_mask, 10, 10);
    let mut cave_ground = Box::new([0.0f32; 256]);
    let mut cave_roof = Box::new([0.0f32; 256]);
    cave_ground[12 + 16 * 12] = 2.0;
    cave_roof[12 + 16 * 12] = 8.0;
    cave_ground[10 + 16 * 10] = 2.0;
    cave_roof[10 + 16 * 10] = 7.0;

    page.apply(
        &[
            BasinDraw {
                id: 0,
                level: 20.0,
                hollow: false,
                tiles: vec![BasinDrawTile { key: (0, 0), mask: lake_mask, ground: lake_ground, roof: None }],
            },
            BasinDraw {
                id: 128,
                level: 6.0,
                hollow: false,
                tiles: vec![BasinDrawTile { key: (0, 0), mask: cave_mask, ground: cave_ground, roof: Some(cave_roof) }],
            },
        ],
        cell,
        origin,
    );
    page.apply_tiles(
        &[WaterTileSurface { key: (0, 0), ground, depth, basin }],
        cell,
        origin,
        Some(14.0),
    );

    let results = g["results"].as_array().unwrap();
    assert_eq!(results.len(), 34);
    for r in results {
        let p = r["p"].as_array().unwrap();
        let x = p[0].as_i64().unwrap() as i32;
        let y = p[1].as_f64().unwrap();
        let z = p[2].as_i64().unwrap() as i32;
        let want = r["level"].as_f64();
        let got = page.level_over(x, y, z);
        assert_eq!(got, want, "level_over({x}, {y}, {z}): got {got:?} vs oracle {want:?}");
        // Also check world-space wrapper agrees.
        let wx = origin[0] + (x as f64 + 0.5) * cell;
        let wy = origin[1] + y * cell;
        let wz = origin[2] + (z as f64 + 0.5) * cell;
        let got_w = page.level_over_world(wx, wy, wz);
        match (got_w, want) {
            (Some(a), Some(b)) => assert!((a - (origin[1] + b * cell)).abs() <= 1e-12),
            (None, None) => {}
            other => panic!("level_over_world({wx}, {wy}, {wz}) mismatch: {other:?}"),
        }
    }
}
