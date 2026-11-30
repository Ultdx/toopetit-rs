//! The page's own drops (`renderer.ts`: `splash`, `jet`, `rainSplashes`, `flushParticles`): a body falling into the water, the
//! rain landing around the eye, the feet of the waterfalls, the scene's fountains. Particles of the page alone, never of the
//! simulation: drawn with the debris and the grains (`PARTICLE_FLOATS` each: start, its tick, velocity, 0, end tick, matter, size,
//! 0), dropped when they end. Their randomness is the oracle's (Park-Miller from 12 345), its calls in its order.

use crate::particles::PARTICLE_FLOATS;

/// At most this many drops at a time (`12 * 3000` numbers).
pub const SPLASHES_MOST: usize = 3000;

/// What `flush` reads of the world: the ground under a point (m; `None`: no terrain there), the water's surface over a point at a
/// height (m; `None`: no water over it), the rain where the eye is (0 to 1).
pub struct SplashWorld<'a> {
    pub ground: &'a dyn Fn(f64, f64) -> Option<f64>,
    pub water: &'a dyn Fn(f64, f64, f64) -> Option<f64>,
    pub rain: f64,
}

/// A fountain's jet (`WaterJet` of a scene's source): from `point`, `rate` L/s.
#[derive(Debug, Clone, Copy)]
pub struct Jet {
    pub point: [f64; 3],
    pub rate: f64,
    pub direction: [f64; 3],
    pub speed: f64,
    pub spread: f64,
}

/// The settings of the rain's drops on the ground (`options.rainSplash`, `rainSplashRadius`, `rainSplashSize`).
#[derive(Debug, Clone, Copy)]
pub struct RainSplashOptions {
    pub per_second: f64,
    pub radius: f64,
    pub size: f64,
}

impl Default for RainSplashOptions {
    fn default() -> Self {
        Self { per_second: 1200.0, radius: 14.0, size: 1.5 }
    }
}

pub struct Splashes {
    pub list: Vec<f32>,
    seed: f64,
    clock: f64,
    /// Changed since the particles were last sent.
    pub dirty: bool,
    pub rain: RainSplashOptions,
    /// The palette entry of the drops (`snow`: white).
    pub drop: u8,
}

impl Splashes {
    pub fn new(drop: u8) -> Self {
        Self { list: Vec::new(), seed: 12345.0, clock: f64::NAN, dirty: false, rain: RainSplashOptions::default(), drop }
    }

    fn random(&mut self) -> f64 {
        self.seed = (self.seed * 16807.0) % 2147483647.0;
        self.seed / 2147483647.0
    }

    /// `n` drops from `p` over a water at `level`, thrown up at `up` m/s and out at `out` m/s, at tick `now`; `size`: the smallest,
    /// in cells (up to twice that).
    pub fn splash(&mut self, p: [f64; 3], level: f64, n: usize, up: f64, out: f64, now: f64, size: f64) {
        let mut k = 0;
        while k < n && self.list.len() < PARTICLE_FLOATS * SPLASHES_MOST {
            let a = self.random() * 2.0 * std::f64::consts::PI;
            let r = out * (0.3 + 0.7 * self.random());
            let vy = up * (0.4 + 0.6 * self.random());
            let h = (p[1] - level).max(0.0);
            let life = (vy + (vy * vy + 2.0 * 9.81 * h).sqrt()) / 9.81;
            let s = size + size * self.random();
            self.list.extend_from_slice(&[
                p[0] as f32,
                p[1] as f32,
                p[2] as f32,
                now as f32,
                (tp_math::js_cos(a) * r) as f32,
                vy as f32,
                (tp_math::js_sin(a) * r) as f32,
                0.0,
                (now + life * 60.0) as f32,
                self.drop as f32,
                s as f32,
                0.0,
            ]);
            k += 1;
        }
        self.dirty = true;
    }

    /// Drops of a jet: `n` from `p` along `d` at `speed` m/s, spread over `spread` degrees, falling back to `p`'s height, at tick
    /// `now`.
    pub fn jet(&mut self, p: [f64; 3], d: [f64; 3], speed: f64, spread: f64, n: usize, now: f64) {
        let l = {
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if l == 0.0 { 1.0 } else { l }
        };
        let a = [d[0] / l, d[1] / l, d[2] / l];
        // (two directions across the jet)
        let u = if a[1].abs() < 0.9 { [a[2], 0.0, -a[0]] } else { [1.0, 0.0, 0.0] };
        let ul = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        let w = [a[1] * u[2] - a[2] * u[1], a[2] * u[0] - a[0] * u[2], a[0] * u[1] - a[1] * u[0]];
        let cone = (spread * std::f64::consts::PI / 180.0).tan();
        let mut k = 0;
        while k < n && self.list.len() < PARTICLE_FLOATS * SPLASHES_MOST {
            let r = cone * self.random().sqrt();
            let t = self.random() * 2.0 * std::f64::consts::PI;
            let s = speed * (0.92 + 0.16 * self.random());
            let (ct, st) = (tp_math::js_cos(t), tp_math::js_sin(t));
            let v: [f64; 3] = std::array::from_fn(|i| (a[i] + r * ((ct * u[i]) / ul + st * w[i] / ul)) * s);
            let life = ((2.0 * v[1]) / 9.81).max(0.05);
            let size = 2.0 + 2.0 * self.random();
            self.list.extend_from_slice(&[
                p[0] as f32,
                p[1] as f32,
                p[2] as f32,
                now as f32,
                v[0] as f32,
                v[1] as f32,
                v[2] as f32,
                0.0,
                (now + life * 60.0) as f32,
                self.drop as f32,
                size as f32,
                0.0,
            ]);
            k += 1;
        }
        self.dirty = true;
    }

    /// Where the rain lands: one or two drops at each impact, in the view around the eye (`per_second` impacts a second under the
    /// heaviest rain, out to `radius` m), on the ground or the water over it.
    fn rain_splashes(&mut self, world: &SplashWorld<'_>, eye: [f64; 3], forward: [f64; 3], fov: f64, aspect: f64, dt: f64, now: f64) {
        let o = self.rain;
        if world.rain <= 0.0 || o.per_second <= 0.0 || o.radius <= 0.0 {
            return;
        }
        let n = (o.per_second * world.rain * dt).min(40.0);
        let count = n.floor() as usize + if self.random() < n % 1.0 { 1 } else { 0 };
        let facing = forward[2].atan2(forward[0]);
        let wide = (fov * aspect).atan() + 0.1;
        for _ in 0..count {
            let a = facing + (self.random() * 2.0 - 1.0) * wide;
            let r = 0.8 + (o.radius - 0.8) * self.random();
            let x = eye[0] + tp_math::js_cos(a) * r;
            let z = eye[2] + tp_math::js_sin(a) * r;
            let Some(ground) = (world.ground)(x, z) else { continue };
            let y = (world.water)(x, z, ground).map_or(ground, |l| l.max(ground));
            let k = if self.random() < 0.5 { 1 } else { 2 };
            self.splash([x, y + 0.01, z], y, k, 1.1, 0.45, now, o.size);
        }
    }

    /// The drops of this image (`flushParticles`): the rain's, the waterfalls' feet near the eye (x, y, z, height of the fall each),
    /// the jets; those ended dropped. `now`: the shown time in ticks.
    #[allow(clippy::too_many_arguments)]
    pub fn flush(
        &mut self,
        world: &SplashWorld<'_>,
        eye: [f64; 3],
        forward: [f64; 3],
        fov: f64,
        aspect: f64,
        feet: &[f32],
        cell: f64,
        jets: &[Jet],
        now: f64,
    ) {
        let dt = if self.clock == self.clock { ((now - self.clock) / 60.0).clamp(0.0, 0.1) } else { 0.0 };
        self.clock = now;
        if dt > 0.0 {
            self.rain_splashes(world, eye, forward, fov, aspect, dt, now);
        }
        let near = |x: f64, y: f64, z: f64, r: f64| {
            let (a, b, c) = (x - eye[0], y - eye[1], z - eye[2]);
            (a * a + b * b + c * c).sqrt() <= r
        };
        // (drops by the fall's width and height, 250 a second per m², 600 a second for all the feet near the eye)
        if dt > 0.0 && !feet.is_empty() {
            let mut wanted = 0.0;
            for f in feet.chunks_exact(4) {
                if near(f[0] as f64, f[1] as f64, f[2] as f64, 40.0) {
                    wanted += 250.0 * cell * f[3] as f64;
                }
            }
            let scale = (600.0 / wanted.max(1e-6)).min(1.0);
            for f in feet.chunks_exact(4) {
                let (x, y, z, h) = (f[0] as f64, f[1] as f64, f[2] as f64, f[3] as f64);
                if !near(x, y, z, 40.0) {
                    continue;
                }
                // (a fraction of a drop carried to the next image by chance)
                let n = 250.0 * cell * h * scale * dt;
                let k = n.floor() as usize + if self.random() < n % 1.0 { 1 } else { 0 };
                if k > 0 {
                    self.splash([x, y + 0.02, z], y, k, 1.2 + h, 0.8, now, 2.0);
                }
            }
        }
        // (a jet: 80 drops a second for each L/s, 600 at most, within 60 m)
        if dt > 0.0 {
            for j in jets {
                if !near(j.point[0], j.point[1], j.point[2], 60.0) {
                    continue;
                }
                let n = (80.0 * j.rate.abs()).min(600.0) * dt;
                let k = n.floor() as usize + if self.random() < n % 1.0 { 1 } else { 0 };
                if k > 0 {
                    self.jet(j.point, j.direction, j.speed, j.spread, k, now);
                }
            }
        }
        if !self.list.is_empty() {
            let before = self.list.len();
            let mut kept = Vec::with_capacity(before);
            for p in self.list.chunks_exact(PARTICLE_FLOATS) {
                if p[8] as f64 > now {
                    kept.extend_from_slice(p);
                }
            }
            if kept.len() != before {
                self.list = kept;
                self.dirty = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_fly_and_end() {
        let mut s = Splashes::new(3);
        s.splash([0.0, 1.0, 0.0], 0.0, 10, 2.0, 1.0, 100.0, 2.0);
        assert_eq!(s.list.len(), 10 * PARTICLE_FLOATS);
        for p in s.list.chunks_exact(PARTICLE_FLOATS) {
            assert!(p[8] > 100.0 && p[5] > 0.0 && p[10] >= 2.0 && p[10] <= 4.0);
        }
        let ground = |_: f64, _: f64| Some(0.0);
        let water = |_: f64, _: f64, _: f64| None;
        let world = SplashWorld { ground: &ground, water: &water, rain: 0.0 };
        s.flush(&world, [0.0; 3], [1.0, 0.0, 0.0], 0.8, 1.6, &[], 0.16, &[], 100.0);
        s.flush(&world, [0.0; 3], [1.0, 0.0, 0.0], 0.8, 1.6, &[], 0.16, &[], 10_000.0);
        assert!(s.list.is_empty());
    }

    #[test]
    fn a_jet_throws_along_its_direction() {
        let mut s = Splashes::new(3);
        s.jet([0.0; 3], [0.0, 1.0, 0.0], 4.0, 6.0, 50, 0.0);
        for p in s.list.chunks_exact(PARTICLE_FLOATS) {
            assert!(p[5] > 3.0 && p[4].abs() < 0.6 && p[6].abs() < 0.6);
        }
    }
}
