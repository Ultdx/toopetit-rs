//! Optional local residency policy and a CPU probe of the terrain table visible to the renderer.

use super::{RenderTreeLod, TerrainRuntime, WarmFrustum, UNSEEN_FROM};

const KEEP: f64 = 5000.0;
const INNER: f64 = 1200.0;

pub(super) fn profile() -> u8 {
    let parse = |s: &str| s.parse::<u8>().ok().filter(|n| *n <= 4);
    std::env::var("TP_NEAR_RETENTION").ok().as_deref().and_then(parse)
        .or_else(|| option_env!("TP_NEAR_RETENTION").and_then(parse)).unwrap_or(0)
}

/// The circumradius keeps any box intersecting the expanded viewport.
/// The projection already includes an extra 15% for camera motion.
#[inline]
pub(super) fn outside(view: WarmFrustum, cc: [f64; 3], z: f64, size: f64) -> bool {
    let radius = 0.87 * size;
    let project = |axis: [f64; 3]| (cc[0] * axis[0] + cc[1] * axis[1] + cc[2] * axis[2]).abs();
    z < -radius || project(view.right) > z.max(0.0) * view.fov_x + radius * view.sec_x
        || project(view.up) > z.max(0.0) * view.fov_y + radius * view.sec_y
}

/// If ordinary pressure relief cannot make room, stop protecting the
/// outer rings first. The input is the smaller share of free rows and bytes.
pub(super) fn reserve(was: f64, free: f64, pressure: f64) -> f64 {
    if free < 0.04 && pressure >= 1.8 {
        (was + 0.125).min(1.0)
    } else if free > 0.17 && pressure < 1.7 {
        (was - 0.025).max(0.0)
    } else {
        was
    }
}

/// Keep a resident split through a turn. Fill the back more conservatively
/// than the front and yield to actual atlas pressure.
#[inline]
pub(super) fn factor(profile: u8, d: f64, behind: bool, split: bool, unseen: f64, pressure: f64, reserve: f64) -> f64 {
    if !behind || d <= UNSEEN_FROM {
        return 1.0;
    }
    if profile == 0 || d >= KEEP + 1000.0 || reserve >= 1.0 {
        return unseen;
    }
    let inner = if profile == 1 { 900.0 } else { INNER };
    let outer = ((d - inner) / (KEEP - inner)).clamp(0.0, 1.0);
    let taper = ((d - KEEP) / 1000.0).max(0.0);
    let strain = (pressure - 1.0).clamp(0.0, 1.0);
    let back = if split { 0.0 } else { outer * 0.4 };
    let last = match (split, profile) {
        (false, _) => (outer * 2.0).min(1.0),
        (true, 1) => outer,
        (true, 2) => outer * 0.33,
        _ => outer * 0.18,
    };
    let retreat = if profile >= 3 {
        // Spend the first three quarters of retreat on the outer rings.
        // Prefer reusing an existing split over warming an unseen branch.
        let ring = ((d - INNER) / 1600.0).clamp(0.0, 1.0);
        let release = reserve * ring * if split { 1.25 } else { 2.0 };
        release.max((reserve - 0.75) * 4.0).min(1.0)
    } else {
        (reserve * 2.0 - ((INNER - d) / (INNER - UNSEEN_FROM)).clamp(0.0, 1.0)).clamp(0.0, 1.0)
    };
    let loss = taper.max(back + strain * (last - back));
    1.0 + (unseen - 1.0) * (loss + retreat * (1.0 - loss))
}

/// Only mixed surface cells can get ahead of rays. Back off speculative
/// refinement before restricting the retention of already populated leaves.
pub(super) fn anticipate(d: f64, ratio2: f64, split2: f64, unseen: f64, pressure: f64) -> bool {
    d <= KEEP && pressure < 1.0 && (unseen < 0.3 || ratio2 > 4.0 * split2)
}

#[derive(Default, Clone, Copy)]
struct Samples {
    count: usize,
    cm: usize,
    late: usize,
}

impl Samples {
    fn add(&mut self, k: u8, goal: f64) {
        self.count += 1;
        self.cm += 1 << k;
        self.late += usize::from(k > 0 && (1 << k) as f64 > goal);
    }
}

/// In demand mode use the ordinary ray and gross-error path outside
/// the core. Only admission changes. Already split nodes still use the
/// full retention radius, independently of camera orientation.
#[inline]
pub(super) fn demand_only(profile: u8, d: f64, buried: bool) -> bool {
    profile == 4 && !buried && d > INNER
}

/// A single split can cost eight rows and eight uncompressed cell pages.
/// Count the same reservations against both resources before issuing work.
pub(super) fn admission(rows: usize, pages: usize, dirty: usize, in_flight: usize) -> usize {
    rows.min(pages).saturating_sub(super::EDIT_ROWS + dirty + 8 * in_flight) / 8
}

impl RenderTreeLod {
    pub(crate) fn note_room(&mut self, atlas: &crate::atlas::BrickAtlas) {
        self.rows_room = atlas.rows_room();
        let mut share = atlas.free_room_share();
        self.cell_room = usize::MAX;
        if self.near_retention > 0 || atlas.automatic.is_some() {
            self.cell_room = atlas.pages_left();
            share = share.min(atlas.page_share());
        }
        self.over_target = false;
        if let Some(goal) = atlas.automatic {
            let (rows, cells, free, over) = crate::video_memory::room(goal, atlas.used_rows(), atlas.cell_occupancy().0);
            self.rows_room = self.rows_room.min(rows);
            self.cell_room = self.cell_room.min(cells);
            self.over_target = over;
            share = share.min(free);
        } else {
            self.memory_scale = 1.0;
        }
        self.press(share);
    }

    /// Walk only links published in the draw table. A child being generated
    /// but not yet reachable from its parent does not count as resident.
    pub(super) fn displayed_node(&self, rt: &TerrainRuntime, v: [i32; 3]) -> Option<(usize, u8, i32)> {
        self.displayed_down_to(rt, v, 0)
    }

    /// The same, no finer than level `least`.
    pub(super) fn displayed_down_to(&self, rt: &TerrainRuntime, v: [i32; 3], least: u8) -> Option<(usize, u8, i32)> {
        let root = v.map(|c| c.div_euclid(rt.root_size_voxels()));
        let s = rt.slots;
        let slot = (root[0].rem_euclid(s[0]) + s[0] * (root[1].rem_euclid(s[1]) + s[1] * root[2].rem_euclid(s[2]))) as usize;
        if rt.slot_coords.get(slot).copied().flatten() != Some(root) {
            return None;
        }
        let (mut id, mut k) = (*self.store.roots.get(slot)? as usize, rt.root_level);
        loop {
            let child = *self.tree_table.get(id * 4 + 1)?;
            if k <= least || child <= 0 {
                return Some((id, k, self.tree_table[id * 4]));
            }
            let o = v.map(|c| ((c >> (k + 3)) & 1) as usize);
            id = child as usize + o[0] + 2 * o[1] + 4 * o[2];
            k -= 1;
        }
    }

    /// Diagnostic only. Sample fixed world bearings, grouped by horizontal
    /// field of view. Each vertical column counts at most one plant and one
    /// ground hit. These are available cells, not pixel or occlusion queries.
    pub fn report_near(&self, atlas: &crate::atlas::BrickAtlas, yaw: f64, tan_x: f64, mut tell: impl FnMut(&str, f64)) {
        let Some(rt) = self.terrain.as_ref() else { return };
        let (eye, detail, reach) = self.sight;
        let front = 1.0 / (1.0 + tan_x * tan_x).sqrt();
        let palette = &rt.job.palette;
        let plant = ["wood", "foliage", "stem"].map(|name| palette.material_index(name).unwrap_or(0));
        tell("near.on", f64::from(self.near_retention));
        tell("near.reserve", self.near_reserve);
        // Post-sync snapshot. No device queries or allocation when diagnostics are off.
        let (used, limit) = atlas.cell_occupancy();
        let mib = (1 << 20) as f64;
        let free = atlas.rows_room();
        let pages = atlas.pages_left();
        let (limit_rows, limit_pages) = if let Some(goal) = atlas.automatic {
            // The high-water allocation may exceed the current residency budget.
            let (rows, cells, _, _) = crate::video_memory::room(goal, atlas.used_rows(), used);
            (free.min(rows), pages.min(cells))
        } else {
            (free, if self.near_retention > 0 { pages } else { usize::MAX })
        };
        let slots = admission(limit_rows, limit_pages, self.store.modified.len(), self.in_flight.len());
        tell("near.pages", pages as f64);
        tell("near.page_free", atlas.page_share());
        tell("near.layers", atlas.layers() as f64);
        tell("near.max_layers", atlas.most_layers as f64);
        tell("near.rows", atlas.used_rows() as f64);
        tell("near.free_rows", free as f64);
        tell("near.cell_mib", atlas.data_bytes() as f64 / mib);
        tell("near.used_mib", used as f64 / mib);
        tell("near.max_mib", limit as f64 / mib);
        tell("near.free", atlas.free_room_share());
        tell("near.admit", slots as f64);
        tell("near.full", f64::from(u8::from(slots == 0)));
        tell("near.pressure", self.pressure);
        tell("near.unseen", self.unseen);
        tell("near.mrad", detail * 1000.0);
        tell("near.reach", reach);
        for (start, end) in [(0, 5), (5, 10), (10, 25), (25, 50)] {
            let mut bins = [[Samples::default(); 2]; 2];
            for i in 0..48 {
                let bearing = std::f64::consts::TAU * i as f64 / 48.0;
                let sector = usize::from((bearing - yaw).cos() < front);
                let (sx, sz) = bearing.sin_cos();
                for j in [0.25, 0.75] {
                    let d = 100.0 * (start as f64 + (end - start) as f64 * j);
                    let x = (eye[0] + d * sx).floor() as i32;
                    let z = (eye[2] - d * sz).floor() as i32;
                    let mut y = eye[1].floor() as i32 + 1800;
                    let bottom = y - 3000;
                    let mut found = false;
                    'column: while y >= bottom {
                        let Some((id, k, row)) = self.displayed_node(rt, [x, y, z]) else { break };
                        let base = (y >> (k + 4)) << (k + 4);
                        if row != 0 {
                            let at = (((x >> k) & 15) + 256 * ((z >> k) & 15)) as usize;
                            for iy in (0..=((y >> k) & 15)).rev() {
                                let top = base + (iy << k) + (1 << k);
                                if top <= bottom {
                                    break 'column;
                                }
                                let entry = if row < 0 { -row as u8 } else { self.store.cell(id, at + 16 * iy as usize).unwrap_or(0) };
                                if entry == 0 {
                                    continue;
                                }
                                let veg = plant.contains(&palette.matter_of(entry));
                                if !veg || !found {
                                    let goal = (d.hypot(top as f64 - eye[1]) - reach) * detail;
                                    bins[sector][usize::from(veg)].add(k, goal);
                                }
                                if !veg {
                                    break 'column;
                                }
                                found = true;
                            }
                        }
                        y = base - 1;
                    }
                }
            }
            for (sector, by_kind) in ["f", "o"].into_iter().zip(bins) {
                for (kind, b) in ["g", "v"].into_iter().zip(by_kind) {
                    let name = format!("near.{sector}{end}.{kind}");
                    tell(&format!("{name}.n"), b.count as f64);
                    if b.count != 0 {
                        tell(&format!("{name}.cm"), b.cm as f64 / b.count as f64);
                        tell(&format!("{name}.late"), b.late as f64);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::{BudgetState, FrameBudget, FrameLoad};

    /// An already refined horizontal surface, sampled on the original sight
    /// axis before and after a turn. Each point follows its real 16-cell box
    /// through the hierarchy. No approximation of the frame time or atlas size.
    fn surface(before: bool, keep: bool, depth: f64, pressure: f64) -> u8 {
        let strain = pressure.max(1.0);
        let reach = 300.0 / strain;
        let detail = super::super::DEFAULT_DETAIL_RAD * 0.5 * strain;
        let merge = 0.6 + 0.32 * pressure.min(1.0);
        for k in (1u8..=8).rev() {
            let cell = (1 << k) as f64;
            let size = 16.0 * cell;
            let z = (depth / size).floor() * size;
            let d = 170.0f64.hypot(z);
            let behind = !before && d > size;
            let g = factor(u8::from(keep), d, behind, true, 4.0, pressure, 0.0);
            let initial = cell / (d - reach).max(1e-3);
            let held = cell / (d - reach / g).max(1e-3) / g;
            if initial <= detail || held < detail * merge {
                return k;
            }
        }
        0
    }

    #[test]
    fn retained_ground_after_a_half_turn() {
        for pressure in [0.0, 1.0, 1.5, 2.0] {
            for (lo, hi) in [(0, 500), (500, 1000), (1000, 2500), (2500, 5000)] {
                let mut lost = [0; 2];
                let mut pitch = [0; 3];
                for z in lo..hi {
                    let before = surface(true, false, z as f64, pressure);
                    let old = surface(false, false, z as f64, pressure);
                    let kept = surface(false, true, z as f64, pressure);
                    assert!(before <= kept && kept <= old);
                    lost[0] += i32::from(old > before);
                    lost[1] += i32::from(kept > before);
                    for (mean, k) in pitch.iter_mut().zip([before, old, kept]) {
                        *mean += 1 << k;
                    }
                }
                let mean = pitch.map(|s| s as f64 / (hi - lo) as f64);
                println!("strain={pressure:.1} span={lo}..{hi}cm lost={lost:?} pitch={mean:?}");
                if hi <= 1000 || pressure <= 1.0 {
                    assert_eq!(lost[1], 0);
                }
                if lo == 500 {
                    assert!(lost[0] > 0);
                }
            }
        }
    }

    #[test]
    fn eager_surface_work_yields_to_pressure_and_preserves_the_horizon() {
        assert!(anticipate(4500.0, 1.1, 1.0, 0.1, 0.0));
        assert!(!anticipate(4500.0, 1.1, 1.0, 1.0, 0.0));
        assert!(anticipate(4500.0, 4.1, 1.0, 1.0, 0.0));
        assert!(!anticipate(4500.0, 100.0, 1.0, 1.0, 1.0));
        assert!(!anticipate(5001.0, 100.0, 1.0, 0.0, 0.0));
        for pressure in [0.0, 1.0, 1.5, 2.0] {
            for d in [400.0, 1000.0, 2000.0, 5000.0, 6000.0, 2e6] {
                let split = factor(1, d, true, true, 4.0, pressure, 0.0);
                let fill = factor(1, d, true, false, 4.0, pressure, 0.0);
                assert!(split >= 1.0 && fill >= split && fill <= 4.0);
                assert_eq!(factor(1, d, false, false, 4.0, pressure, 0.0), 1.0);
                if d >= 6000.0 {
                    assert_eq!(split, 4.0);
                }
            }
        }
    }

    #[test]
    fn admission_yields_under_sustained_pressure_in_both_profiles() {
        let mut r = 0.0;
        for _ in 0..8 {
            r = reserve(r, 0.01, 2.0);
        }
        assert_eq!(r, 1.0);
        for profile in [1, 2, 3, 4] {
            for d in [401.0, 650.0, 1000.0, 2500.0, 4500.0] {
                assert_eq!(factor(profile, d, true, true, 4.0, 2.0, r), 4.0);
                assert_eq!(factor(profile, d, false, true, 4.0, 2.0, r), 1.0);
            }
        }
        assert_eq!(reserve(r, 0.12, 1.5), 1.0);
        assert!(reserve(r, 0.20, 1.3) < 1.0);
    }

    #[test]
    fn admission_reserves_edit_capacity_on_both_axes() {
        let held = super::super::EDIT_ROWS + 15 + 8 * 4;
        for (rows, pages) in [(held, 1000), (1000, held), (0, 0), (held + 7, held + 8)] {
            assert_eq!(admission(rows, pages, 15, 4), 0);
        }
        assert_eq!(admission(held + 16, held + 8, 15, 4), 1);
        assert_eq!(admission(held + 24, held + 16, 15, 4), 2);
        assert_eq!(admission(held + 24, usize::MAX, 15, 4), 3);
    }

    #[test]
    fn core_keeps_loaded_cells_until_the_outer_rings_have_retired() {
        for retreat in [0.0, 0.25, 0.5, 0.75] {
            for d in [500.0, 900.0, 1200.0] {
                assert_eq!(factor(3, d, true, true, 4.0, 2.0, retreat), 1.0);
                assert_eq!(factor(0, d, true, true, 4.0, 2.0, retreat), 4.0);
            }
            for d in [1600.0, 2500.0, 4900.0] {
                let held = factor(3, d, true, true, 4.0, 2.0, retreat);
                let cold = factor(3, d, true, false, 4.0, 2.0, retreat);
                assert!(held <= cold && cold <= 4.0);
            }
        }
        assert!(factor(3, 900.0, true, true, 4.0, 2.0, 0.9) > 1.0);
    }

    #[test]
    fn demand_mode_waits_for_rays_without_releasing_previous_splits() {
        for d in [400.0, 1000.0, 1200.0, 1201.0, 2000.0, 2500.0, 5000.0] {
            assert_eq!(demand_only(4, d, false), d > INNER);
            assert!(!demand_only(4, d, true));
            for mode in 0..4 {
                assert!(!demand_only(mode, d, false));
            }
            for reserve in [0.0, 0.25, 0.75, 1.0] {
                assert_eq!(
                    factor(4, d, true, true, 4.0, 2.0, reserve),
                    factor(3, d, true, true, 4.0, 2.0, reserve)
                );
            }
        }
    }

    #[test]
    fn side_and_top_contacts_survive_a_view_margin() {
        let v = WarmFrustum::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5, 2.0);
        for sign in [-1.0, 1.0] {
            assert!(!outside(v, [sign * 114.0, 57.0, -100.0], 100.0, 1.0));
            assert!(!outside(v, [sign * 118.0, 60.0, -100.0], 100.0, 8.0));
            assert!(outside(v, [sign * 135.0, 60.0, -100.0], 100.0, 8.0));
            assert!(outside(v, [0.0, sign * 72.0, -100.0], 100.0, 8.0));
        }
    }

    #[test]
    fn observed_detail_separates_frame_budget_from_memory_pressure() {
        let b = FrameBudget::app();
        let mut state = BudgetState::default();
        for f in 0..600 {
            state.frame(&b, f, FrameLoad::gpu(30.0 - f64::from(state.detail_steps)), 1.0, true);
            if [9, 29, 59, 119, 299, 599].contains(&f) {
                println!("frame={} detail={} steps={}", f + 1, state.effective_detail_scale(&b, 0.5), state.detail_steps);
            }
        }
        assert_eq!(state.effective_reach_m(&b, 3.0), 3.0);
        assert_eq!(state.effective_detail_scale(&b, 0.5), 1.0);
        let fixed = FrameBudget { enabled: false, ..b };
        assert_eq!(state.effective_detail_scale(&fixed, 0.5), 0.5);
    }
}
