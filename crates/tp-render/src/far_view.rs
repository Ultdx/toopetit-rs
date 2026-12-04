//! The terrain tree's window of roots, wide enough for the scene's view (phase 41: the oracle's page gives it by hand, `?racines=13:16,4,16`
//! for 21 km; `test-landscape` sees 10 km and its own window ends at 1).

/// The coarsest roots: the view's target holds a hit within 22 bits of voxels of the window's corner (`viewB`), 32 roots of this level.
const ROOT_MOST: u8 = 13;

/// The roots' level and their count on each side for a view of `view_m` metres: the scene's own when they cover it, else roots doubled until
/// no more of them than the scene asked cover it, a quarter of them (4 at least) in height.
pub fn root_window(level: u8, slots: [i32; 3], view_m: f64) -> (u8, [i32; 3]) {
    let side = |k: u8| 0.16 * (1u64 << k) as f64;
    let across = slots[0].min(slots[2]);
    if view_m <= across as f64 * 0.5 * side(level) {
        return (level, slots);
    }
    // (the eye anywhere in its root: one more than the view on each side)
    let wanted = |k: u8| 2 * ((view_m / side(k)).ceil() as i32 + 1);
    let mut k = level;
    while k < ROOT_MOST && wanted(k) > across.max(16) {
        k += 1;
    }
    let n = wanted(k).min(32);
    (k, [n, (n / 4).max(4), n])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_root_window_covers_the_view() {
        // (the scenes whose window covers their view keep it: test-forest, test-river, mountains, dunes)
        assert_eq!(root_window(9, [26, 8, 26], 900.0), (9, [26, 8, 26]));
        assert_eq!(root_window(9, [26, 8, 26], 1000.0), (9, [26, 8, 26]));
        assert_eq!(root_window(9, [16, 8, 16], 600.0), (9, [16, 8, 16]));
        assert_eq!(root_window(9, [26, 8, 26], 0.0), (9, [26, 8, 26]));
        // (test-landscape: 10 km, whatever the eye's place in its root)
        let (k, n) = root_window(9, [26, 16, 26], 10_000.0);
        let side = 0.16 * (1u64 << k) as f64;
        assert!((n[0] / 2 - 1) as f64 * side >= 10_000.0 && n[0] <= 26, "{k} {n:?}");
        assert!(n[0] as f64 * side < 41_943.0, "a hit fits the view's target");
        assert!(n[1] >= 4);
    }
}
