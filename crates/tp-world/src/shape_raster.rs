//! A [`ModifyShape`] read by spans and by whole bricks. Every shape is convex: a row of cells is in it from one cell to another, a box is
//! in it when its eight corners are. An edit then costs what its surface has, not what the box around it holds: a thin disc 8 m wide went
//! through 512 million cells to take 1.5 million.
//!
//! The cells found are those [`shape_contains`] says, to the last one: a span is solved for the shape a hair larger and a hair smaller,
//! what lies between the two is asked cell by cell.

use glam::{DQuat, DVec3, IVec3};
use tp_voxel::VOXEL as VOXEL_SIZE_M;

use crate::commands::ModifyShape;
use crate::transactions::{SLAB_NEAR, shape_contains, slab_axes};

/// Half the diagonal of the box of a brick's cell centres (m).
const BRICK_RADIUS_M: f64 = 7.5 * VOXEL_SIZE_M * 1.732_050_807_568_877_2;

/// A shape seen from the frame of a volume at `origin`, turned by `rotation`.
pub struct ShapeRaster<'a> {
    shape: &'a ModifyShape,
    origin: DVec3,
    rotation: DQuat,
    /// The volume's axes in the world, a cell long.
    axes: [DVec3; 3],
    kind: Kind,
    /// The centre of the cell at the frame's corner.
    first: DVec3,
    rows: Rows,
    /// What the arithmetic may be wrong by at these places (m).
    slack: f64,
    /// A box along the volume's axes: the first and last cells it holds. A game cuts by hundreds of small ones: nothing is solved for their rows.
    cells: Option<(IVec3, IVec3)>,
}

enum Kind {
    Ball { center: DVec3, r: f64 },
    Slabs { lo: DVec3, hi: DVec3 },
    /// A box turned: no further from its centre than `half` along each of its `axes`.
    Turned { center: DVec3, axes: [DVec3; 3], half: DVec3 },
    /// Across `n` (a unit, or zero: a ball) no further than `t`, around it no further than `w`.
    Disc { center: DVec3, n: DVec3, w: f64, t: f64 },
}

/// What every row shares: they all go one way.
enum Rows {
    /// The way is not fit for the short cut (along the disc's face or its axis), or the shape has none.
    Any,
    Ball { inv: f64 },
    Disc { un: f64, along: DVec3, inv: f64 },
}

/// The whole numbers `>= a` and `<= b`, `a` and `b` between -1 and the length of a row. (`ceil` is a call where the processor is not said.)
fn whole_between(a: f64, b: f64, most: i32) -> Option<(i32, i32)> {
    let up = a as i32 + i32::from(a > f64::from(a as i32));
    let (a, b) = (if a <= 0.0 { 0 } else { up }, if b < 0.0 { return None } else { (b as i32).min(most) });
    (a <= b).then_some((a, b))
}

/// Where `a s² + 2 b s + c ≤ 0`.
fn under(a: f64, b: f64, c: f64) -> Option<(f64, f64)> {
    if a <= 1e-18 {
        // (the row goes along the axis: the same distance all along)
        return (c <= 0.0).then_some((f64::NEG_INFINITY, f64::INFINITY));
    }
    let d = b * b - a * c;
    if d < 0.0 {
        return None;
    }
    let d = d.sqrt();
    Some(((-b - d) / a, (-b + d) / a))
}

/// Where `lo ≤ p + s u ≤ hi`.
fn between(p: f64, u: f64, lo: f64, hi: f64) -> Option<(f64, f64)> {
    if u.abs() <= 1e-12 {
        return (p >= lo && p <= hi).then_some((f64::NEG_INFINITY, f64::INFINITY));
    }
    let (a, b) = ((lo - p) / u, (hi - p) / u);
    let (a, b) = (a.min(b), a.max(b));
    (a <= b && lo <= hi).then_some((a, b))
}

/// The cells of a volume at `origin`, not turned, whose centres are in `lo..=hi`: asked at both ends as [`shape_contains`] asks. None too far to be counted.
fn cells_between(origin: DVec3, lo: DVec3, hi: DVec3) -> Option<(IVec3, IVec3)> {
    let (mut first, mut last) = (IVec3::ZERO, IVec3::ZERO);
    for i in 0..3 {
        let centre = |c: i32| origin[i] + (f64::from(c) + 0.5) * VOXEL_SIZE_M;
        let near = |p: f64| ((p - origin[i]) / VOXEL_SIZE_M - 0.5).round();
        let (a, b) = (near(lo[i]), near(hi[i]));
        if !(a.abs() < 1e9 && b.abs() < 1e9) {
            return None;
        }
        (first[i], last[i]) = (a as i32 - 1, b as i32 + 1);
        while centre(first[i]) < lo[i] {
            first[i] += 1;
        }
        while centre(last[i]) > hi[i] {
            last[i] -= 1;
        }
    }
    Some((first, last))
}

fn both(a: (f64, f64), b: (f64, f64)) -> Option<(f64, f64)> {
    let c = (a.0.max(b.0), a.1.min(b.1));
    (c.0 <= c.1).then_some(c)
}

impl<'a> ShapeRaster<'a> {
    pub fn new(shape: &'a ModifyShape, origin: DVec3, rotation: DQuat) -> Self {
        let kind = match *shape {
            ModifyShape::Sphere { center, radius_m } => Kind::Ball { center: DVec3::from_array(center), r: radius_m.abs() },
            ModifyShape::Box { min, max } => {
                let (a, b) = (DVec3::from_array(min), DVec3::from_array(max));
                Kind::Slabs { lo: a.min(b), hi: a.max(b) }
            }
            ModifyShape::Blade { center, normal, half_width_m, half_thickness_m } => Kind::Disc {
                center: DVec3::from_array(center),
                n: DVec3::from_array(normal).normalize_or_zero(),
                w: half_width_m.abs(),
                t: half_thickness_m,
            },
            ModifyShape::Slab { center, half_extents, rotation } => Kind::Turned {
                center: DVec3::from_array(center),
                axes: slab_axes(rotation),
                half: DVec3::from_array(half_extents).abs() + SLAB_NEAR,
            },
        };
        let axes = [DVec3::X, DVec3::Y, DVec3::Z].map(|a| rotation * a * VOXEL_SIZE_M);
        let u = axes[0];
        let rows = match kind {
            Kind::Ball { .. } => Rows::Ball { inv: 1.0 / u.length_squared() },
            Kind::Disc { n, .. } => {
                let un = u.dot(n);
                let along = u - n * un;
                let a = along.length_squared();
                if un.abs() > 1e-9 && a > 1e-12 { Rows::Disc { un, along, inv: 1.0 / a } } else { Rows::Any }
            }
            Kind::Slabs { .. } | Kind::Turned { .. } => Rows::Any,
        };
        let (lo, hi) = crate::transactions::shape_world_aabb(shape);
        let far = origin.abs().max_element().max(lo.abs().max_element()).max(hi.abs().max_element());
        let mut raster = Self {
            shape,
            origin,
            rotation,
            axes,
            kind,
            first: origin + rotation * DVec3::splat(0.5 * VOXEL_SIZE_M),
            rows,
            slack: 1e-8 + 1e-13 * far,
            cells: None,
        };
        if let (Kind::Slabs { lo, hi }, true) = (&raster.kind, rotation == DQuat::IDENTITY && raster.sound()) {
            raster.cells = cells_between(origin, *lo, *hi);
        }
        raster
    }

    /// Are its numbers fit to be solved? A scene's or a player's own may not be: every cell is asked then.
    fn sound(&self) -> bool {
        self.slack.is_finite() && self.slack < 1e-3 && self.axes.iter().all(|a| a.is_finite())
    }

    fn centre_of(&self, c: IVec3) -> DVec3 {
        self.origin + self.rotation * ((c.as_dvec3() + DVec3::splat(0.5)) * VOXEL_SIZE_M)
    }

    pub fn holds(&self, c: IVec3) -> bool {
        shape_contains(self.shape, self.centre_of(c))
    }

    /// The part of the line `p + s u` in the shape grown by `grow` (m; shrunk under zero).
    fn line(&self, p: DVec3, u: DVec3, grow: f64) -> Option<(f64, f64)> {
        match self.kind {
            Kind::Ball { center, r } => {
                let (d, r) = (p - center, r + grow);
                (r >= 0.0).then(|| under(u.length_squared(), d.dot(u), d.length_squared() - r * r)).flatten()
            }
            Kind::Slabs { lo, hi } => {
                let mut s = (f64::NEG_INFINITY, f64::INFINITY);
                for i in 0..3 {
                    s = both(s, between(p[i], u[i], lo[i] - grow, hi[i] + grow)?)?;
                }
                Some(s)
            }
            Kind::Turned { center, axes, half } => {
                let (d, mut s) = (p - center, (f64::NEG_INFINITY, f64::INFINITY));
                for (a, h) in axes.iter().zip(half.to_array()) {
                    s = both(s, between(d.dot(*a), u.dot(*a), -h - grow, h + grow)?)?;
                }
                Some(s)
            }
            Kind::Disc { center, n, w, t } => {
                let (d, w) = (p - center, w + grow);
                if w < 0.0 {
                    return None;
                }
                let (dn, un) = (d.dot(n), u.dot(n));
                let across = between(dn, un, -t - grow, t + grow)?;
                let (d, u) = (d - n * dn, u - n * un);
                both(across, under(u.length_squared(), d.dot(u), d.length_squared() - w * w)?)
            }
        }
    }

    /// The first and last of the cells `x0..=x1` of row `(y, z)` in the shape.
    pub fn row(&self, x0: i32, x1: i32, y: i32, z: i32) -> Option<(i32, i32)> {
        if x0 > x1 {
            return None;
        }
        if let Some((lo, hi)) = self.cells {
            let (a, b) = (x0.max(lo.x), x1.min(hi.x));
            return (a <= b && lo.y <= y && y <= hi.y && lo.z <= z && z <= hi.z).then_some((a, b));
        }
        let ask = |mut a: i32, mut b: i32| {
            while a <= b && !self.holds(IVec3::new(a, y, z)) {
                a += 1;
            }
            while b > a && !self.holds(IVec3::new(b, y, z)) {
                b -= 1;
            }
            (a <= b).then_some((a, b))
        };
        if !self.sound() {
            return ask(x0, x1);
        }
        let p = self.first + self.axes[0] * f64::from(x0) + self.axes[1] * f64::from(y) + self.axes[2] * f64::from(z);
        let (most, wide) = (f64::from(x1 - x0), self.slack);
        // (the row in the shape a hair larger, then in it a hair smaller: a cell between the two is asked)
        let ((a, b), sure) = match (&self.kind, &self.rows) {
            (Kind::Ball { center, r }, Rows::Ball { inv }) => {
                let d = p - *center;
                let (m, dd) = (-d.dot(self.axes[0]) * inv, d.length_squared());
                let half = |r: f64| {
                    let h = m * m - (dd - r * r) * inv;
                    (h >= 0.0 && r >= 0.0).then(|| h.sqrt())
                };
                let h = half(r + wide)?;
                let (a, b) = whole_between((m - h).clamp(-1.0, most + 1.0), (m + h).clamp(-1.0, most + 1.0), x1 - x0)?;
                ((a, b), half(r - wide).is_some_and(|h| m - h <= f64::from(a) && f64::from(b) <= m + h))
            }
            (Kind::Disc { center, n, w, t }, Rows::Disc { un, along, inv }) => {
                let d = p - *center;
                let dn = d.dot(*n);
                let (mid, slab) = (-dn / un, t / un.abs());
                let e = wide / un.abs();
                if slab + e < 0.0 || mid + slab + e < 0.0 || mid - slab - e > most {
                    return None;
                }
                let d = d - *n * dn;
                let (m, dd) = (-d.dot(*along) * inv, d.length_squared());
                let half = |w: f64| {
                    let h = m * m - (dd - w * w) * inv;
                    (h >= 0.0 && w >= 0.0).then(|| h.sqrt())
                };
                let h = half(w + wide)?;
                let (from, to) = ((m - h).max(mid - slab - e), (m + h).min(mid + slab + e));
                let (a, b) = whole_between(from.clamp(-1.0, most + 1.0), to.clamp(-1.0, most + 1.0), x1 - x0)?;
                let (fa, fb) = (f64::from(a), f64::from(b));
                ((a, b), mid - slab + e <= fa && fb <= mid + slab - e && half(w - wide).is_some_and(|h| m - h <= fa && fb <= m + h))
            }
            _ => {
                let u = self.axes[0];
                let (from, to) = self.line(p, u, wide)?;
                let (a, b) = whole_between(from.clamp(-1.0, most + 1.0), to.clamp(-1.0, most + 1.0), x1 - x0)?;
                ((a, b), self.line(p, u, -wide).is_some_and(|(s, e)| s <= f64::from(a) && f64::from(b) <= e))
            }
        };
        let (a, b) = (x0 + a, x0 + b);
        if sure { Some((a, b)) } else { ask(a, b) }
    }

    /// Of the bricks `b0..=b1` of row `(by, bz)`, the first and last that may hold a cell of the shape.
    pub fn bricks(&self, b0: i32, b1: i32, by: i32, bz: i32) -> Option<(i32, i32)> {
        if b0 > b1 {
            return None;
        }
        if let Some((lo, hi)) = self.cells {
            let (a, b) = (b0.max(lo.x >> 4), b1.min(hi.x >> 4));
            let in_it = lo.cmple(hi).all() && lo.y >> 4 <= by && by <= hi.y >> 4 && lo.z >> 4 <= bz && bz <= hi.z >> 4;
            return (a <= b && in_it).then_some((a, b));
        }
        if !self.sound() {
            return Some((b0, b1));
        }
        let p = self.origin + self.rotation * (DVec3::new(f64::from(b0) + 0.5, f64::from(by) + 0.5, f64::from(bz) + 0.5) * 16.0 * VOXEL_SIZE_M);
        let (a, b) = self.line(p, self.axes[0] * 16.0, BRICK_RADIUS_M + self.slack)?;
        let (a, b) = (a.max(0.0).ceil(), b.min(f64::from(b1 - b0)).floor());
        (a <= b).then(|| (b0 + a as i32, b0 + b as i32))
    }

    /// Is every cell of the box `[lo, hi]` in the shape?
    pub fn whole(&self, lo: IVec3, hi: IVec3) -> bool {
        if let Some((a, b)) = self.cells {
            return a.cmple(lo).all() && hi.cmple(b).all();
        }
        self.sound()
            && (0..8).all(|c| {
                let at = IVec3::new(if c & 1 == 0 { lo.x } else { hi.x }, if c & 2 == 0 { lo.y } else { hi.y }, if c & 4 == 0 { lo.z } else { hi.z });
                self.line(self.centre_of(at), DVec3::ZERO, -self.slack).is_some()
            })
    }

    /// May the box `[lo, hi]` of cells hold one of the shape? (Sure when it says no.)
    pub fn meets(&self, lo: IVec3, hi: IVec3) -> bool {
        if !self.sound() {
            return true;
        }
        if let Some((a, b)) = self.cells {
            return a.max(lo).cmple(b.min(hi)).all();
        }
        let half = (hi - lo).as_dvec3() * 0.5;
        let p = self.origin + self.rotation * ((lo.as_dvec3() + half + DVec3::splat(0.5)) * VOXEL_SIZE_M);
        let round = half.length() * VOXEL_SIZE_M + self.slack;
        if let Kind::Disc { center, n, t, .. } = self.kind {
            let reach: f64 = (0..3).map(|i| half[i] * self.axes[i].dot(n).abs()).sum();
            if (p - center).dot(n).abs() > t + reach + self.slack {
                return false;
            }
        }
        if let Kind::Turned { center, axes, half: side } = self.kind {
            let reach = |a: DVec3| -> f64 { (0..3).map(|i| half[i] * self.axes[i].dot(a).abs()).sum() };
            return axes.iter().zip(side.to_array()).all(|(&a, h)| (p - center).dot(a).abs() <= h + reach(a) + self.slack);
        }
        self.line(p, DVec3::ZERO, round).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Any shape anywhere, turned any way: the cells of its rows, its bricks and its whole boxes are those asked one by one.
    #[test]
    fn spans_and_whole_boxes_are_the_cells_asked_one_by_one() {
        let mut rng = tp_math::Mulberry32::new(7);
        let mut r = |a: f64, b: f64| a + (b - a) * rng.next_f64();
        let (mut held, mut wholes, mut aligned) = (0u32, 0, 0);
        for round in 0..1200 {
            let far = if round % 3 == 0 { 40_000.0 } else { 0.0 };
            let origin = DVec3::new(r(-1.0, 1.0) + far, r(-1.0, 1.0), r(-1.0, 1.0) - far);
            // (each shape turned one time in two)
            let rotation = if round / 4 % 2 == 0 { DQuat::IDENTITY } else { DQuat::from_euler(glam::EulerRot::XYZ, r(-3.0, 3.0), r(-3.0, 3.0), r(-3.0, 3.0)) };
            let near = |r: &mut dyn FnMut(f64, f64) -> f64| {
                let p = origin + rotation * DVec3::new(r(-0.1, 0.42), r(-0.1, 0.42), r(-0.1, 0.42));
                // (some right on the cells' centres and sides)
                if round % 5 == 0 { (p * 200.0).round() / 200.0 } else { p }
            };
            let c = near(&mut r);
            let shape = match if round < 800 { round % 4 } else { 4 } {
                // (turned as the volume one time in three: a cell right on its face)
                4 => {
                    let q = if round % 3 == 0 { rotation } else { DQuat::from_euler(glam::EulerRot::XYZ, r(-3.0, 3.0), r(-3.0, 3.0), r(-3.0, 3.0)) };
                    ModifyShape::Slab { center: c.to_array(), half_extents: [0; 3].map(|_| (r(0.0, 0.4) * 200.0).round() / 200.0), rotation: q.to_array() }
                }
                0 => ModifyShape::Sphere { center: c.to_array(), radius_m: (r(0.0, 0.4) * 200.0).round() / 200.0 },
                1 => ModifyShape::Box { min: c.to_array(), max: near(&mut r).to_array() },
                2 => ModifyShape::Blade { center: c.to_array(), normal: [r(-1.0, 1.0), r(-1.0, 1.0), r(-1.0, 1.0)], half_width_m: r(0.0, 0.5), half_thickness_m: r(0.0, 0.1) },
                _ => ModifyShape::Blade { center: c.to_array(), normal: [0.0, 0.0, if round % 8 == 3 { 0.0 } else { 2.0 }], half_width_m: 0.25, half_thickness_m: 0.05 },
            };
            let s = ShapeRaster::new(&shape, origin, rotation);
            aligned += u32::from(s.cells.is_some());
            let has = |x, y, z| s.holds(IVec3::new(x, y, z));
            for z in 0..32 {
                for y in 0..32 {
                    let want: Vec<i32> = (0..32).filter(|&x| has(x, y, z)).collect();
                    let got = s.row(0, 31, y, z).map_or(Vec::new(), |(a, b)| (a..=b).collect());
                    assert_eq!(got, want, "round {round}, row {y} {z}, {shape:?}");
                    held += want.len() as u32;
                }
            }
            for bz in 0..2 {
                for by in 0..2 {
                    let there = s.bricks(0, 1, by, bz);
                    for bx in 0..2 {
                        let (lo, hi) = (IVec3::new(bx, by, bz) * 16, IVec3::new(bx, by, bz) * 16 + 15);
                        let n = (0..4096).filter(|i| has(lo.x + (i & 15), lo.y + ((i >> 4) & 15), lo.z + (i >> 8))).count();
                        if n > 0 {
                            assert!(s.meets(lo, hi), "round {round}, {shape:?}");
                            assert!(there.is_some_and(|(a, b)| (a..=b).contains(&bx)), "round {round}, {shape:?}");
                        }
                        if s.whole(lo, hi) {
                            assert_eq!(n, 4096, "round {round}, {shape:?}");
                            wholes += 1;
                        }
                    }
                }
            }
        }
        assert!(held > 100_000 && wholes > 100 && aligned > 80, "{held} cells, {wholes} whole bricks, {aligned} boxes along the axes");
    }

    /// The passages a game digs aslant, on the level or down a slope: their cells are those whose centre is in the box, and two laid end to end leave none between them.
    #[test]
    fn slabs_end_to_end_leave_no_cell_between_them() {
        use glam::EulerRot::YXZ;
        for (turn, slope) in [0.0f64, 22.5, 45.0, 90.0].into_iter().flat_map(|t| [0.0f64, 30.0].map(|s| (t, s))) {
            let q = DQuat::from_euler(YXZ, turn.to_radians(), slope.to_radians(), 0.0);
            // (their common face through the centre of a cell)
            let (at, half) = (DVec3::splat(0.645), DVec3::new(0.3, 0.25, 0.1));
            let slab = |k: f64, half: DVec3| ModifyShape::Slab { center: (at + q * DVec3::new(0.0, 0.0, k)).to_array(), half_extents: half.to_array(), rotation: q.to_array() };
            let (one, two, whole) = (slab(-0.1, half), slab(0.1, half), slab(0.0, DVec3::new(0.3, 0.25, 0.2)));
            let [a, b, all] = [&one, &two, &whole].map(|s| ShapeRaster::new(s, DVec3::ZERO, DQuat::IDENTITY));
            let (mut n, mut twice) = (0, 0);
            for y in 0..130 {
                for z in 0..130 {
                    let [a, b, all] = [&a, &b, &all].map(|s| s.row(0, 129, y, z).map_or(0..0, |(a, b)| a..b + 1));
                    for x in 0..130 {
                        let p = q.conjugate() * ((DVec3::new(f64::from(x), f64::from(y), f64::from(z)) + 0.5) * VOXEL_SIZE_M - at);
                        let deep = (p.abs() - DVec3::new(0.3, 0.25, 0.2)).max_element();
                        assert!(deep.abs() < 1e-7 || (deep < 0.0) == all.contains(&x), "{turn}° {slope}°: cell {x} {y} {z}, {deep} m out");
                        assert_eq!(a.contains(&x) || b.contains(&x), all.contains(&x), "{turn}° {slope}°: cell {x} {y} {z} between them");
                        n += u32::from(all.contains(&x));
                        twice += u32::from(a.contains(&x) && b.contains(&x));
                    }
                }
            }
            assert!((110_000..=130_000).contains(&n) && twice > 0, "{turn}° {slope}°: {n} cells, {twice} on the face they share");
        }
    }

    /// No cell of a shape is out of the box around it, which is no larger than it needs.
    #[test]
    fn the_box_around_a_shape_holds_it_closely() {
        let mut rng = tp_math::Mulberry32::new(11);
        let mut r = |a: f64, b: f64| a + (b - a) * rng.next_f64();
        for round in 0..60 {
            let (center, way) = ([0.64; 3], [r(-1.0, 1.0), r(-1.0, 1.0), r(-1.0, 1.0)]);
            let shape = match round % 3 {
                // (as thick as it is wide: a cylinder's corners)
                0 => ModifyShape::Blade { center, normal: way, half_width_m: 0.25, half_thickness_m: 0.25 },
                1 => ModifyShape::Blade { center, normal: way, half_width_m: 0.5, half_thickness_m: 0.03 },
                _ => ModifyShape::Slab { center, half_extents: [0.4, 0.1, 0.2], rotation: DQuat::from_euler(glam::EulerRot::XYZ, way[0] * 3.0, way[1] * 3.0, way[2] * 3.0).to_array() },
            };
            let (lo, hi) = crate::transactions::shape_world_aabb(&shape);
            let (mut a, mut b) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
            for i in 0..128 * 128 * 128 {
                let p = (DVec3::new(f64::from(i & 127), f64::from((i >> 7) & 127), f64::from(i >> 14)) + 0.5) * VOXEL_SIZE_M;
                if shape_contains(&shape, p) {
                    (a, b) = (a.min(p), b.max(p));
                }
            }
            assert!(a.cmpge(lo).all() && b.cmple(hi).all(), "round {round}: cells {a} to {b} out of {lo} to {hi}, {shape:?}");
            // (a thin one's edge holds few cells' centres: a hand's breadth)
            assert!((a - lo).max_element() < 0.06 && (hi - b).max_element() < 0.06, "round {round}: cells {a} to {b} in {lo} to {hi}, {shape:?}");
        }
    }

    #[test]
    fn numbers_that_cannot_be_solved_are_asked_cell_by_cell() {
        let shape = ModifyShape::Sphere { center: [1e13, 0.0, 0.0], radius_m: 1e13 };
        let s = ShapeRaster::new(&shape, DVec3::ZERO, DQuat::IDENTITY);
        assert!(!s.sound() && !s.whole(IVec3::ZERO, IVec3::splat(15)) && s.meets(IVec3::ZERO, IVec3::splat(15)));
        let want: Vec<i32> = (0..16).filter(|&x| s.holds(IVec3::new(x, 3, 4))).collect();
        assert_eq!(s.row(0, 15, 3, 4).map_or(Vec::new(), |(a, b)| (a..=b).collect::<Vec<_>>()), want);
        let none = ModifyShape::Sphere { center: [f64::NAN, 0.0, 0.0], radius_m: 1.0 };
        assert_eq!(ShapeRaster::new(&none, DVec3::ZERO, DQuat::IDENTITY).row(0, 15, 0, 0), None);
    }
}
