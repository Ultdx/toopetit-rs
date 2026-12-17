//! The hour one sees, gliding from each hour a game tells to the next.
//!
//! A game tells the hour a few times a minute (`Command::SunHour`), and the whole sky went by as many jumps: at 30 s a game hour, told every
//! 4 s, the sun and the moon moved 2 degrees at once, and a dusk lasted 5 pictures.

/// The steps the hour goes by (hours): 0.15 degrees of the sun, what its nearest shadows are made again for.
const STEP: f64 = 0.01;
/// Told farther than this from the one seen (hours), it is shown at once: a game that sets the hour.
const JUMP: f64 = 1.0;
/// The longest glide (s).
const LONGEST: f64 = 10.0;

#[derive(Debug, Default)]
pub(crate) struct SeenHour {
    told: Option<f32>,
    /// Since it was told (s).
    since: f64,
    from: f64,
    /// How far it goes (hours, either way round the day), in how long (s).
    way: f64,
    lasts: f64,
}

impl SeenHour {
    /// The hour to draw, `dt` s after the last one asked, for the hour the world has.
    pub(crate) fn at(&mut self, told: Option<f32>, dt: f64) -> Option<f32> {
        self.since += dt;
        if told != self.told {
            let seen = self.told.map(|_| self.gliding());
            self.told = told;
            let to = f64::from(told?);
            let way = seen.map_or(f64::MAX, |s| (to - s + 12.0).rem_euclid(24.0) - 12.0);
            // (as long as the hour before took to come: it is there as the next one is told)
            (self.from, self.way, self.lasts) = if way.abs() > JUMP { (to, 0.0, 0.0) } else { (seen.unwrap_or(to), way, self.since.min(LONGEST)) };
            self.since = 0.0;
        }
        let told = told?;
        if self.since >= self.lasts {
            return Some(told);
        }
        Some((((self.gliding() / STEP).round() * STEP).rem_euclid(24.0)) as f32)
    }

    fn gliding(&self) -> f64 {
        let share = if self.lasts > 0.0 { (self.since / self.lasts).min(1.0) } else { 1.0 };
        (self.from + self.way * share).rem_euclid(24.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A night at 30 s an hour, told every 4 s, drawn 60 times a second, over midnight.
    #[test]
    fn the_hour_glides_between_those_told() {
        let mut seen = SeenHour::default();
        let dt = 1.0 / 60.0;
        assert_eq!(seen.at(Some(22.0), dt), Some(22.0));
        let (mut told, mut last, mut moved) = (22.0f32, 22.0f32, 0);
        for k in 1..60 * 120 {
            if k % 240 == 0 {
                told = (told + 4.0 / 30.0) % 24.0;
            }
            let now = seen.at(Some(told), dt).unwrap();
            let way = (now - last + 12.0).rem_euclid(24.0) - 12.0;
            assert!((-0.0001..0.012).contains(&way), "picture {k}: {last} then {now}");
            let late = (told - now + 12.0).rem_euclid(24.0) - 12.0;
            assert!((-0.006..0.14).contains(&late), "picture {k}: {now} where {told} was told");
            moved += usize::from(way > 0.0);
            last = now;
        }
        assert!(moved > 350, "{moved} steps in 4 hours");
        // (set by the game, taken away, given back)
        assert_eq!(seen.at(Some(12.0), dt), Some(12.0));
        assert_eq!(seen.at(None, dt), None);
        assert_eq!(seen.at(Some(12.2), dt), Some(12.2));
        // (back a little: by the short way)
        for _ in 0..120 {
            seen.at(Some(12.2), dt);
        }
        let back = seen.at(Some(12.0), dt).unwrap();
        assert!((12.0..=12.2).contains(&back) && back > 12.15, "{back}");
    }
}
