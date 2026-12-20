//! Reorder only the already coarse requests of a newly exposed mid-distance surface.
use super::{Instant, SEEN_COARSE, WarmFrustum, near};

#[derive(Default)]
pub(super) struct Turn {
    anchor: Option<(Instant, [f64; 2])>,
    turned: Option<Instant>,
    view: Option<([f64; 3], WarmFrustum)>,
}

impl Turn {
    /// Recognise at least 120 degrees in 600 ms, independently of frame rate.
    /// Keep a small dead zone around the old bearing while the camera is steady.
    pub(super) fn observe(&mut self, now: Instant, forward: [f64; 3], frustum: Option<WarmFrustum>) {
        let span = forward[0].hypot(forward[2]);
        if span < 0.5 || frustum.is_none() {
            *self = Self::default();
            return;
        }
        let heading = [forward[0] / span, forward[2] / span];
        let (since, old) = self.anchor.get_or_insert((now, heading));
        let dot = old[0] * heading[0] + old[1] * heading[1];
        if now.duration_since(*since).as_millis() > 600 {
            (*since, *old) = (now, heading);
        } else if dot <= -0.5 {
            self.turned = Some(now);
            (*since, *old) = (now, heading);
        } else if dot > 0.98 {
            *since = now;
        }
        self.view = if self.turned.is_some_and(|t| now.duration_since(t).as_millis() < 3200) {
            frustum.map(|v| (forward, v))
        } else {
            None
        };
    }

    /// The first 16 to 8 cm split is often ranked after thousands of distant
    /// leaves just over the gross-error threshold. Put it just above that
    /// threshold for a short time. Larger errors and the fine quota stay intact.
    #[inline]
    pub(super) fn score(&self, key: f64, k: u8, d: f64, center: impl FnOnce() -> [f64; 3]) -> f64 {
        let Some((forward, view)) = self.view else { return key };
        if k != 4 || !(2500.0..5000.0).contains(&d) || !(SEEN_COARSE..4352.0).contains(&key) {
            return key;
        }
        let c = center();
        let ahead = c[0] * forward[0] + c[1] * forward[1] + c[2] * forward[2];
        if ahead <= 0.0 || near::outside(view, c, ahead, 256.0) {
            return key;
        }
        1024.0 * 4.25 + 4096.0 / (64.0 + d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn view() -> Option<WarmFrustum> {
        Some(WarmFrustum::new([1.,0.,0.], [0.,1.,0.], 0.5, 1.7))
    }

    #[test]
    fn only_a_fast_reversal_opens_the_short_window() {
        let t = Instant::now();
        let mut turn = Turn::default();
        for (ms, deg, active) in [(0,0,false), (80,80,false), (1000,180,false), (1100,90,false), (1200,0,true), (4399,0,true), (4400,0,false)] {
            let (s, c) = (deg as f64).to_radians().sin_cos();
            turn.observe(t + Duration::from_millis(ms), [s,0.,c], view());
            assert_eq!(turn.view.is_some(), active);
        }
        turn.observe(t + Duration::from_millis(4500), [0.,1.,0.], view());
        turn.observe(t + Duration::from_millis(4600), [0.,0.,-1.], view());
        assert!(turn.view.is_none());
    }

    #[test]
    fn mid_distance_splits_advance_with_the_same_parent_budget() {
        let t = Instant::now();
        let mut turn = Turn::default();
        turn.observe(t, [0.,0.,-1.], view());
        turn.observe(t + Duration::from_millis(15), [0.,0.,1.], view());
        let rank = |promote: bool| {
            let mut queue = Vec::new();
            for k in 2u8..=7 {
                for step in 1..=128 {
                    let d = 100.0 * f64::from(step);
                    let initial = super::super::want_first((1u64 << k) as f64 / d, d, 0.001, false, false);
                    let score = if promote { turn.score(initial, k, d, || [0.,0.,d+128.]) } else { initial };
                    assert_eq!(initial >= SEEN_COARSE, score >= SEEN_COARSE);
                    queue.push((score, k, step));
                }
            }
            queue.sort_by(|a,b| b.0.total_cmp(&a.0));
            let rank = |level, distance| queue.iter().position(|&(_,k,step)| k==level && step==distance).unwrap();
            (rank(4,44), rank(3,10), queue.len())
        };
        let before = rank(false);
        let after = rank(true);
        assert!(after.0 < before.0);
        assert_eq!((after.1,after.2), (before.1,before.2));
        println!("44 m split rank {} to {}, 10 m rank {}, {} requests", before.0, after.0, before.1, before.2);
    }

    #[test]
    fn a_turn_changes_only_the_order_of_visible_coarse_requests() {
        let t = Instant::now();
        let mut turn = Turn::default();
        turn.observe(t, [0.,0.,-1.], view());
        turn.observe(t + Duration::from_millis(15), [0.,0.,1.], view());
        let priority = |k, d| super::super::want_first((1u64 << k) as f64 / d, d, 0.001, false, false);
        let old = priority(4, 4375.);
        let distant = priority(5, 7800.);
        let near = priority(3, 1100.);
        let promoted = turn.score(old, 4, 4375., || [0.,0.,4500.]);
        assert!(old >= SEEN_COARSE && old < distant && distant < promoted && promoted < near);
        for (k, d, key) in [(3,4375.,101.), (4,2300.,101.), (4,5000.,101.), (4,4375.,99.), (4,4375.,5000.)] {
            assert_eq!(turn.score(key, k, d, || panic!("ineligible")),key);
        }
        for c in [[0.,0.,-4500.], [4500.,0.,100.], [0.,4500.,100.]] {
            assert_eq!(turn.score(old, 4, 4375., || c), old);
        }
        turn.observe(t + Duration::from_secs(4), [0.,0.,1.], view());
        assert_eq!(turn.score(old, 4, 4375., || panic!("expired")),old);
    }
}
