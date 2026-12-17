//! The fresh water a game gives its land besides the scene's (`LoadedScene::give_fresh_water`): rivers and lakes that stand where they are told, seen as
//! far as the land is and swum in, never stepped. For a relief made of tiles as it is read (`GivenRelief`), whose generator knows its water whole.

use crate::error::SceneError;

/// Rivers and lakes, in the world's metres.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FreshWater {
    pub rivers: Vec<River>,
    pub lakes: Vec<Lake>,
}

/// A river: x, z, its water's level and half its width at each of its points, upstream first; straight from one to the next, its level and its width too. Its
/// water ends at that width, or before, where the ground stands over it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct River {
    pub points: Vec<[f64; 4]>,
}

/// A lake, or a pool: the line round it (x, z) and its water's level. Its water ends at that line, or before, where the ground stands over it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Lake {
    pub contour: Vec<[f64; 2]>,
    pub level: f64,
}

/// The points of rivers given at most, and of a lake's line.
pub const RIVER_POINTS: usize = 65_536;
pub const LAKE_POINTS: usize = 4096;

impl FreshWater {
    /// What is wrong with it, told by its place in the lists.
    pub fn check(&self) -> Result<(), SceneError> {
        let wrong = |what: String| Err(SceneError::validation(format!("fresh water: {what}")));
        for (i, r) in self.rivers.iter().enumerate() {
            if r.points.len() < 2 {
                return wrong(format!("river {i}: two points at least expected"));
            }
            if let Some(p) = r.points.iter().find(|p| p.iter().any(|v| !v.is_finite()) || !(0.05..=5000.0).contains(&p[3])) {
                return wrong(format!("river {i}: {p:?}: x, z, a level and half a width of 0.05 to 5000 m expected"));
            }
        }
        if self.rivers.iter().map(|r| r.points.len()).sum::<usize>() > RIVER_POINTS {
            return wrong(format!("{RIVER_POINTS} points of rivers at most"));
        }
        for (i, l) in self.lakes.iter().enumerate() {
            if !(3..=LAKE_POINTS).contains(&l.contour.len()) || !l.level.is_finite() || l.contour.iter().flatten().any(|v| !v.is_finite()) {
                return wrong(format!("lake {i}: a level and 3 to {LAKE_POINTS} points round it expected"));
            }
        }
        Ok(())
    }
}

impl Lake {
    /// Whether `(x, z)` is within its line.
    pub fn holds(&self, x: f64, z: f64) -> bool {
        let n = self.contour.len();
        (0..n).fold(false, |within, i| {
            let ([ax, az], [bx, bz]) = (self.contour[i], self.contour[(i + 1) % n]);
            within ^ ((az > z) != (bz > z) && x < ax + (z - az) / (bz - az) * (bx - ax))
        })
    }

    /// Where the line `z` goes through it: from x to x, each time.
    pub fn across(&self, z: f64) -> Vec<[f64; 2]> {
        let n = self.contour.len();
        let mut at: Vec<f64> = (0..n)
            .filter_map(|i| {
                let ([ax, az], [bx, bz]) = (self.contour[i], self.contour[(i + 1) % n]);
                ((az > z) != (bz > z)).then(|| ax + (z - az) / (bz - az) * (bx - ax))
            })
            .collect();
        at.sort_by(f64::total_cmp);
        at.chunks_exact(2).map(|p| [p[0], p[1]]).collect()
    }

    /// Its box: the least and the most x, z.
    pub fn bounds(&self) -> [[f64; 2]; 2] {
        let fold = |f: fn(f64, f64) -> f64, from: f64| [0, 1].map(|a| self.contour.iter().map(|p| p[a]).fold(from, f));
        [fold(f64::min, f64::INFINITY), fold(f64::max, f64::NEG_INFINITY)]
    }
}

impl crate::LoadedScene {
    /// The fresh water of its land, given by the game (in `Game::scene_loaded`: the same on every machine), in place of what was given before.
    pub fn give_fresh_water(&mut self, water: FreshWater) -> Result<(), SceneError> {
        water.check()?;
        self.description.fresh_water = Some(std::sync::Arc::new(water));
        Ok(())
    }
}
