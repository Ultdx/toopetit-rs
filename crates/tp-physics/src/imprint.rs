//! Bekker pressure-sinkage footprints, vehicle ruts, and gait step generator
//! (`imprint.ts`, Phase 25).
//!
//! Soft ground (snow, sand, soil, grass, gravel) sinks under boots, tyres, and tracks according
//! to Bekker's terramechanics law `z = depth * ((p - yield) / pressure)^(1/n)`. Compacted snow
//! converts up to 2 layers into `packed_snow` so a second pass sinks far less; displaced sand
//! and soil raise small side rims. Compaction work returns rolling resistance in Newtons.

use glam::{DVec3, IVec3};
use serde::{Deserialize, Serialize};
use tp_voxel::{Palette, SparseVolume};

/// Maximum packed snow layers written beneath a print (`PACKED_CELLS`).
pub const PACKED_CELLS: i32 = 2;
pub const SOLE_LENGTH: f64 = 0.28;
pub const SOLE_WIDTH: f64 = 0.105;

/// Precomputed per-material Bekker terramechanics parameters.
#[derive(Debug, Clone, Copy)]
pub struct ImprintParams {
    pub depth: f64,
    pub pressure: f64,
    pub n: f64,
    pub inv_n: f64,
    pub max_sink: f64,
    pub packed: u8,
    pub ratio: f64,
    pub rim: f64,
    pub yield_pressure: f64,
}

/// Per-palette lookup table of Bekker imprint parameters.
#[derive(Debug, Clone)]
pub struct ImprintTable {
    pub params: [Option<ImprintParams>; 256],
    pub deepest: f64,
}

impl ImprintTable {
    pub fn from_palette(palette: &Palette) -> Self {
        let mut params = [None; 256];
        let mut deepest = 0.0f64;
        for m in 0..palette.len().min(256) {
            let Some(mat) = palette.material(m as u8) else { continue };
            let Some(ref spec) = mat.imprint else { continue };
            let packed = spec
                .packed
                .as_deref()
                .and_then(|id| palette.material_index(id).ok())
                .unwrap_or(m as u8);
            let d0 = mat.density;
            let d1 = palette.material(packed).map_or(d0, |pm| pm.density);
            let max_sink = spec.max.unwrap_or(0.3);
            let ratio = if d1 > d0 {
                (d0 / (d1 - d0)).min(4.0)
            } else {
                0.0
            };
            params[m] = Some(ImprintParams {
                depth: spec.depth,
                pressure: spec.pressure,
                n: spec.n,
                inv_n: 1.0 / spec.n.max(1e-6),
                max_sink,
                packed,
                ratio,
                rim: spec.rim.unwrap_or(0.0),
                yield_pressure: spec.yield_pressure.unwrap_or(0.0),
            });
            deepest = deepest.max(max_sink);
        }
        Self { params, deepest }
    }

    /// Bekker pressure-sinkage depth (metres) for material `m` under pressure `p` (Pa).
    #[inline]
    pub fn sinkage(&self, m: u8, p: f64) -> f64 {
        let Some(q) = self.params[m as usize] else {
            return 0.0;
        };
        if p <= q.yield_pressure {
            return 0.0;
        }
        (q.depth * ((p - q.yield_pressure) / q.pressure).powf(q.inv_n)).min(q.max_sink)
    }

    /// Bekker compaction rolling resistance (Newtons) over `width` (m) to sinkage `z` (m).
    #[inline]
    pub fn compaction(&self, m: u8, z: f64, width: f64) -> f64 {
        let Some(q) = self.params[m as usize] else {
            return 0.0;
        };
        if z <= 0.0 {
            return 0.0;
        }
        (width * q.pressure * q.depth * (z / q.depth).powf(q.n + 1.0)) / (q.n + 1.0)
    }

    #[inline]
    pub fn imprints(&self, m: u8) -> bool {
        self.params[m as usize].is_some()
    }

    /// Solve coupled rolling-wheel contact chord length and Bekker sinkage in 4 iterations.
    pub fn wheel_contact(&self, m: u8, load: f64, radius: f64, width: f64, least: f64) -> (f64, f64, f64) {
        let mut length = least.max(0.02);
        let w = width.max(0.02);
        let mut p = load / (length * w);
        for _ in 0..4 {
            let z = self.sinkage(m, p);
            length = least.max(2.0 * (2.0 * radius * z - z * z).max(0.0).sqrt());
            p = load / (length * w);
        }
        (self.sinkage(m, p), p, length)
    }
}

/// Boot foot side for detailed lugged footprints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FootSide {
    Left,
    Right,
}

/// Rectangular tread pattern for tyres or caterpillar tracks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TreadKind {
    Tyre,
    Track,
}

/// A single ground imprint stamp (footstep, tyre patch, track, or landing skid).
#[derive(Debug, Clone)]
pub struct Stamp {
    pub at: DVec3,
    /// Heading in radians around `+Y` (long axis `[sin(h), 0, cos(h)]`).
    pub heading: f64,
    pub length: f64,
    pub width: f64,
    /// Normal load in Newtons.
    pub load: f64,
    pub foot: Option<FootSide>,
    pub radius: Option<f64>,
    pub tread: Option<TreadKind>,
    pub rolled: f64,
    /// Optional previous contact position for swept wheel/track stamping.
    pub from: Option<DVec3>,
    pub from_length: f64,
}

/// Outcome of applying one [`Stamp`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StampResult {
    pub sink: f64,
    pub resist: f64,
    pub ground_y: Option<f64>,
    pub cells_changed: usize,
    pub matter: u8,
    pub stamped: bool,
    pub length: f64,
}

/// Boot sole shape (`28 × 10.5 cm`) with heel/ball lug grooves.
/// Returns `0.0` outside, `> 0.0` for raised rubber lug share, `< 0.0` for recessed groove.
pub fn sole_pattern(u: f64, v: f64) -> f64 {
    let heel = ((u + 0.095) / 0.047).powi(2) + (v / 0.04).powi(2) <= 1.0;
    let ball = ((u - 0.065) / 0.075).powi(2) + ((v - 0.006) / 0.052).powi(2) <= 1.0;
    let waist = u > -0.1 && u < 0.03 && v > -0.026 && v < 0.038;
    if !heel && !ball && !waist {
        return 0.0;
    }
    let share = 1.08 - 0.32 * ((u + 0.14) / 0.28).clamp(0.0, 1.0);
    let groove = if ball && u > -0.005 {
        ((u * 100.0 + v.abs() * 60.0 + 100.0) % 2.5) < 1.0
    } else if heel && u < -0.06 {
        ((u * 100.0 + 100.0) % 2.2) < 0.9
    } else {
        false
    };
    if groove { -share } else { share }
}

/// Tyre or track groove check along rolled distance `s` and lateral offset `v` (metres).
#[inline]
pub fn tread_groove(kind: TreadKind, s: f64, v: f64) -> bool {
    match kind {
        TreadKind::Tyre => (((s + v.abs() * 0.7) * 100.0).rem_euclid(5.0)) < 1.6,
        TreadKind::Track => ((s * 100.0).rem_euclid(15.0)) >= 3.0,
    }
}

/// Alternating left/right human walking gait tracker producing boot [`Stamp`]s.
#[derive(Debug, Clone)]
pub struct Gait {
    pub stride: f64,
    pub stance_half_width: f64,
    pub mass_kg: f64,
    distance: f64,
    next_foot: FootSide,
    was_grounded: bool,
}

impl Default for Gait {
    fn default() -> Self {
        Self {
            stride: 0.65,
            stance_half_width: 0.11,
            mass_kg: 75.0,
            distance: 0.0,
            next_foot: FootSide::Left,
            was_grounded: false,
        }
    }
}

impl Gait {
    /// Emit footsteps along motion from `before` to `after` when grounded.
    pub fn step(
        &mut self,
        before: DVec3,
        after: DVec3,
        grounded: bool,
        dt: f64,
        out: &mut Vec<Stamp>,
    ) {
        if !grounded {
            self.was_grounded = false;
            return;
        }
        let d = after - before;
        let horiz = d.x.hypot(d.z);
        let heading = if horiz > 1e-4 {
            d.x.atan2(d.z)
        } else {
            0.0
        };
        let speed = if dt > 0.0 { horiz / dt } else { 0.0 };

        // Landing step stamps both feet with impact load factor.
        if !self.was_grounded {
            self.was_grounded = true;
            let load = self.mass_kg * 9.81 * 1.4;
            for side in [FootSide::Left, FootSide::Right] {
                let lat = if side == FootSide::Left { -self.stance_half_width } else { self.stance_half_width };
                let right = DVec3::new(heading.cos(), 0.0, -heading.sin());
                out.push(Stamp {
                    at: after + right * lat,
                    heading,
                    length: SOLE_LENGTH,
                    width: SOLE_WIDTH,
                    load,
                    foot: Some(side),
                    radius: None,
                    tread: None,
                    rolled: 0.0,
                    from: None,
                    from_length: 0.0,
                });
            }
            return;
        }

        self.distance += horiz;
        let step_len = (self.stride * (0.85 + 0.08 * speed.min(6.0))).max(0.45);
        if self.distance >= step_len {
            self.distance -= step_len;
            let side = self.next_foot;
            self.next_foot = match side {
                FootSide::Left => FootSide::Right,
                FootSide::Right => FootSide::Left,
            };
            let lat = if side == FootSide::Left { -self.stance_half_width } else { self.stance_half_width };
            let right = DVec3::new(heading.cos(), 0.0, -heading.sin());
            let load = self.mass_kg * 9.81 * (1.15 + 0.1 * speed.min(5.0));
            out.push(Stamp {
                at: after + right * lat,
                heading,
                length: SOLE_LENGTH,
                width: SOLE_WIDTH,
                load,
                foot: Some(side),
                radius: None,
                tread: None,
                rolled: 0.0,
                from: None,
                from_length: 0.0,
            });
        }
    }
}

/// Press a [`Stamp`] directly into a local [`SparseVolume`] whose origin is `vol_origin`.
pub fn press_stamp_in_volume(
    table: &ImprintTable,
    stamp: &Stamp,
    vol: &mut SparseVolume,
    vol_origin: DVec3,
) -> StampResult {
    let mut res = StampResult {
        length: stamp.length,
        ..Default::default()
    };
    if let Some(prev) = stamp.from {
        if (stamp.at - prev).length() < 0.01 {
            return res;
        }
    }
    let sh = stamp.heading.sin();
    let ch = stamp.heading.cos();
    let half_l = stamp.length * 0.5;
    let half_w = stamp.width * 0.5;
    let reach = half_l.hypot(half_w) + 0.04;

    let x0 = (((stamp.at.x - reach - vol_origin.x) * 100.0).floor() as i32).max(0);
    let x1 = (((stamp.at.x + reach - vol_origin.x) * 100.0).ceil() as i32).min(vol.dims.x - 1);
    let z0 = (((stamp.at.z - reach - vol_origin.z) * 100.0).floor() as i32).max(0);
    let z1 = (((stamp.at.z + reach - vol_origin.z) * 100.0).ceil() as i32).min(vol.dims.z - 1);
    if x0 > x1 || z0 > z1 {
        return res;
    }

    let y_hi = (((stamp.at.y + 0.15 - vol_origin.y) * 100.0).floor() as i32).min(vol.dims.y - 1);
    let y_lo = (((stamp.at.y - table.deepest - 0.10 - vol_origin.y) * 100.0).floor() as i32).max(0);
    if y_lo > y_hi {
        return res;
    }

    // Probe center matter to determine contact length & pressure.
    let cx = (((stamp.at.x - vol_origin.x) * 100.0).floor() as i32).clamp(0, vol.dims.x - 1);
    let cz = (((stamp.at.z - vol_origin.z) * 100.0).floor() as i32).clamp(0, vol.dims.z - 1);
    let mut center_m = 0u8;
    let mut center_y = None;
    for y in (y_lo..=y_hi).rev() {
        let m = vol.get(cx, y, cz);
        if m != 0 {
            center_m = m;
            center_y = Some(y);
            break;
        }
    }
    res.matter = center_m;
    let Some(cy) = center_y else { return res };
    let (center_sink, pressure, eff_len) = if let Some(rad) = stamp.radius {
        table.wheel_contact(center_m, stamp.load, rad, stamp.width, stamp.length)
    } else {
        let area = (stamp.length * stamp.width).max(1e-4);
        let p = stamp.load / area;
        (table.sinkage(center_m, p), p, stamp.length)
    };
    res.sink = center_sink;
    res.resist = table.compaction(center_m, center_sink, stamp.width);
    res.length = eff_len;
    res.ground_y = Some(vol_origin.y + (cy as f64 + 1.0) * 0.01 - center_sink);

    if center_sink < 0.005 {
        return res;
    }
    res.stamped = true;
    let eff_half_l = eff_len * 0.5;
    let mut rim_candidates: Vec<(IVec3, u8)> = Vec::new();

    for vz in z0..=z1 {
        let wz = vol_origin.z + (vz as f64 + 0.5) * 0.01;
        let dz = wz - stamp.at.z;
        for vx in x0..=x1 {
            let wx = vol_origin.x + (vx as f64 + 0.5) * 0.01;
            let dx = wx - stamp.at.x;
            let u = dx * sh + dz * ch;
            let v_raw = dx * ch - dz * sh;
            let v = if stamp.foot == Some(FootSide::Left) { -v_raw } else { v_raw };

            let share = if stamp.foot.is_some() {
                sole_pattern(u, v)
            } else if u.abs() <= eff_half_l && v.abs() <= half_w {
                1.0
            } else {
                0.0
            };

            // Find top solid voxel in column (vx, vz).
            let mut top_y = -1i32;
            let mut top_m = 0u8;
            for y in (y_lo..=y_hi).rev() {
                let m = vol.get(vx, y, vz);
                if m != 0 {
                    top_y = y;
                    top_m = m;
                    break;
                }
            }
            if top_y < 0 {
                continue;
            }
            let Some(par) = table.params[top_m as usize] else {
                continue;
            };

            if share == 0.0 {
                // Collect rim edge cells just outside the footprint when material displaces a rim.
                if par.rim > 0.0 && u.abs() <= eff_half_l + 0.03 && v.abs() <= half_w + 0.03 {
                    rim_candidates.push((IVec3::new(vx, top_y + 1, vz), top_m));
                }
                continue;
            }

            let z_m = table.sinkage(top_m, pressure) * share.abs();
            let mut cells_down = (z_m * 100.0).round() as i32;
            if share < 0.0 && cells_down > 1 {
                cells_down -= 1; // Boot lug groove stays 1 cm shallower.
            }
            if cells_down <= 0 {
                continue;
            }

            for k in 0..cells_down {
                let y = top_y - k;
                if y >= 0 && vol.get(vx, y, vz) != 0 {
                    vol.set(vx, y, vz, 0);
                    res.cells_changed += 1;
                }
            }

            // Pack up to `PACKED_CELLS` beneath the depression (leaving tyre/track grooves unpacked).
            let in_tread_groove = stamp
                .tread
                .is_some_and(|tk| tread_groove(tk, stamp.rolled + u, v));
            if !in_tread_groove && par.packed != top_m && par.ratio > 0.0 {
                let pack_n = ((cells_down as f64 * par.ratio).ceil() as i32).clamp(1, PACKED_CELLS);
                for k in 0..pack_n {
                    let y = top_y - cells_down - k;
                    if y >= 0 && vol.get(vx, y, vz) == top_m {
                        vol.set(vx, y, vz, par.packed);
                        res.cells_changed += 1;
                    }
                }
            }
        }
    }

    // Raise small displaced rim around sand/soil prints.
    if res.cells_changed > 0 && !rim_candidates.is_empty() {
        for (idx, (p, m)) in rim_candidates.into_iter().enumerate() {
            if idx % 3 == 0 && p.y < vol.dims.y && vol.get(p.x, p.y, p.z) == 0 {
                vol.set(p.x, p.y, p.z, m);
                res.cells_changed += 1;
            }
        }
    }

    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use tp_voxel::BrickKey;

    #[test]
    fn bekker_bootprint_sinks_into_snow_packs_underneath_and_ignores_stone() {
        let palette = Palette::new();
        let snow = palette.material_index("snow").unwrap();
        let packed = palette.material_index("packed-snow").unwrap();
        let stone = palette.material_index("stone").unwrap();
        let table = ImprintTable::from_palette(&palette);

        assert!(table.sinkage(snow, 30_000.0) > 0.02);
        assert_eq!(table.sinkage(stone, 100_000.0), 0.0);

        let mut vol = SparseVolume::new(IVec3::new(64, 32, 64));
        for bz in 0..4u32 {
            for bx in 0..4u32 {
                vol.set_uniform(BrickKey::new(bx, 0, bz), snow);
            }
        }
        let stamp = Stamp {
            at: DVec3::new(0.32, 0.16, 0.32),
            heading: 0.0,
            length: SOLE_LENGTH,
            width: SOLE_WIDTH,
            load: 900.0,
            foot: Some(FootSide::Right),
            radius: None,
            tread: None,
            rolled: 0.0,
            from: None,
            from_length: 0.0,
        };
        let res = press_stamp_in_volume(&table, &stamp, &mut vol, DVec3::ZERO);
        assert!(res.stamped && res.cells_changed > 20 && res.sink > 0.01);
        // Check that packed snow appeared below the cleared depression.
        let mut saw_packed = false;
        for y in 0..16 {
            if vol.get(32, y, 32) == packed {
                saw_packed = true;
                break;
            }
        }
        assert!(saw_packed, "snow footprint should compact snow underneath into packed_snow");
    }
}
