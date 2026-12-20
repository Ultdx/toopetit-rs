//! Optional local residency policy and a CPU probe of the terrain table visible to the renderer.

use super::{RenderTreeLod, TerrainRuntime, UNSEEN_FROM};

const KEEP: f64 = 5000.0;
const INNER: f64 = 1200.0;

pub(super) fn enabled() -> bool {
    let compiled = option_env!("TP_NEAR_RETENTION") == Some("1");
    match std::env::var("TP_NEAR_RETENTION").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => compiled,
    }
}

/// Keep a resident split through a turn. Fill the back more conservatively than
/// the front, taper the protected range and yield to actual atlas pressure.
pub(super) fn factor(enabled: bool, d: f64, behind: bool, split: bool, unseen: f64, pressure: f64) -> f64 {
    if !behind || d <= UNSEEN_FROM {
        return 1.0;
    }
    if !enabled || d >= KEEP + 1000.0 {
        return unseen;
    }
    let outer = ((d - INNER) / (KEEP - INNER)).clamp(0.0, 1.0);
    let taper = ((d - KEEP) / 1000.0).max(0.0);
    let strain = (pressure - 1.0).clamp(0.0, 1.0);
    let back = if split { 0.0 } else { 0.25 * outer };
    1.0 + (unseen - 1.0) * taper.max(back + strain * (outer - back))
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

impl RenderTreeLod {
    /// Walk only links published in the draw table. A child being generated
    /// but not yet reachable from its parent does not count as resident.
    pub(super) fn displayed_node(&self, rt: &TerrainRuntime, v: [i32; 3]) -> Option<(usize, u8, i32)> {
        let root = v.map(|c| c.div_euclid(rt.root_size_voxels()));
        let s = rt.slots;
        let slot = (root[0].rem_euclid(s[0]) + s[0] * (root[1].rem_euclid(s[1]) + s[1] * root[2].rem_euclid(s[2]))) as usize;
        if rt.slot_coords.get(slot).copied().flatten() != Some(root) {
            return None;
        }
        let (mut id, mut k) = (*self.store.roots.get(slot)? as usize, rt.root_level);
        loop {
            let child = *self.tree_table.get(id * 4 + 1)?;
            if k == 0 || child <= 0 {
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
    pub fn report_near(&self, yaw: f64, tan_x: f64, mut tell: impl FnMut(&str, f64)) {
        let Some(rt) = self.terrain.as_ref() else { return };
        let (eye, detail, reach) = self.sight;
        let front = 1.0 / (1.0 + tan_x * tan_x).sqrt();
        let palette = &rt.job.palette;
        let plant = ["wood", "foliage", "stem"].map(|name| palette.material_index(name).unwrap_or(0));
        tell("near.on", f64::from(u8::from(self.near_retention)));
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
            let g = factor(keep, d, behind, true, 4.0, pressure);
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
                let split = factor(true, d, true, true, 4.0, pressure);
                let fill = factor(true, d, true, false, 4.0, pressure);
                assert!(split >= 1.0 && fill >= split && fill <= 4.0);
                assert_eq!(factor(true, d, false, false, 4.0, pressure), 1.0);
                if d >= 6000.0 {
                    assert_eq!(split, 4.0);
                }
            }
        }
    }

    #[test]
    fn observed_detail_separates_frame_budget_from_memory_pressure() {
        let b = FrameBudget::app();
        let mut state = BudgetState::default();
        for f in 0..600 {
            state.frame(&b, f, FrameLoad::gpu(30.0), 1.0, true);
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
