//! Weather, clouds, moving front, precipitation, lightning, and snow accumulation
//! (`weather.ts`, Phase 32).

use glam::{DVec3, Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// Named weather presets matching `WEATHER_PRESETS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WeatherPreset {
    Clear,
    Cloudy,
    Overcast,
    Rain,
    Storm,
    Snow,
    Blizzard,
}

/// Weather front sweeping across the world.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WeatherFront {
    pub enabled: bool,
    /// Unit horizontal direction of front motion.
    pub dir: [f64; 2],
    /// Front origin along `dir` at `t = 0` (metres).
    pub offset_m: f64,
    /// Advance speed (m/s).
    pub speed_mps: f64,
    /// Transition band width (metres).
    pub width_m: f64,
}

impl Default for WeatherFront {
    fn default() -> Self {
        Self {
            enabled: false,
            dir: [1.0, 0.0],
            offset_m: -200.0,
            speed_mps: 8.0,
            width_m: 120.0,
        }
    }
}

/// Active lightning strike event for rendering & thunder audio.
#[derive(Debug, Clone, Copy)]
pub struct LightningStrike {
    pub position: DVec3,
    pub age_s: f64,
    pub duration_s: f64,
    pub intensity: f32,
    pub seed: u32,
}

/// Editable weather parameters (all configurable — zero hidden shader constants).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WeatherConfig {
    pub coverage: f64,
    pub cloud_base_m: f64,
    pub cloud_top_m: f64,
    pub cloud_density: f64,
    pub wind_mps: [f64; 2],
    pub rain_rate: f64,
    pub snow_rate: f64,
    pub lightning_rate: f64,
    pub temperature_c: f64,
    pub snow_melt_rate: f64,
    pub front: WeatherFront,
}

impl Default for WeatherConfig {
    fn default() -> Self {
        Self::preset(WeatherPreset::Clear)
    }
}

impl WeatherConfig {
    pub fn preset(p: WeatherPreset) -> Self {
        match p {
            WeatherPreset::Clear => Self {
                coverage: 0.22,
                cloud_base_m: 180.0,
                cloud_top_m: 340.0,
                cloud_density: 0.65,
                wind_mps: [3.5, 1.2],
                rain_rate: 0.0,
                snow_rate: 0.0,
                lightning_rate: 0.0,
                temperature_c: 18.0,
                snow_melt_rate: 0.002,
                front: WeatherFront::default(),
            },
            WeatherPreset::Cloudy => Self {
                coverage: 0.52,
                cloud_base_m: 150.0,
                cloud_top_m: 320.0,
                cloud_density: 0.85,
                wind_mps: [6.0, 2.5],
                rain_rate: 0.0,
                snow_rate: 0.0,
                lightning_rate: 0.0,
                temperature_c: 14.0,
                snow_melt_rate: 0.001,
                front: WeatherFront::default(),
            },
            WeatherPreset::Overcast => Self {
                coverage: 0.84,
                cloud_base_m: 120.0,
                cloud_top_m: 300.0,
                cloud_density: 1.0,
                wind_mps: [7.5, -2.0],
                rain_rate: 0.05,
                snow_rate: 0.0,
                lightning_rate: 0.0,
                temperature_c: 11.0,
                snow_melt_rate: 0.0005,
                front: WeatherFront::default(),
            },
            WeatherPreset::Rain => Self {
                coverage: 0.88,
                cloud_base_m: 110.0,
                cloud_top_m: 310.0,
                cloud_density: 1.1,
                wind_mps: [9.0, 3.0],
                rain_rate: 0.65,
                snow_rate: 0.0,
                lightning_rate: 0.02,
                temperature_c: 9.0,
                snow_melt_rate: 0.004,
                front: WeatherFront::default(),
            },
            WeatherPreset::Storm => Self {
                coverage: 0.96,
                cloud_base_m: 95.0,
                cloud_top_m: 360.0,
                cloud_density: 1.35,
                wind_mps: [16.0, 7.0],
                rain_rate: 1.0,
                snow_rate: 0.0,
                lightning_rate: 0.25,
                temperature_c: 7.0,
                snow_melt_rate: 0.005,
                front: WeatherFront::default(),
            },
            WeatherPreset::Snow => Self {
                coverage: 0.80,
                cloud_base_m: 120.0,
                cloud_top_m: 280.0,
                cloud_density: 0.95,
                wind_mps: [5.0, -3.0],
                rain_rate: 0.0,
                snow_rate: 0.60,
                lightning_rate: 0.0,
                temperature_c: -4.0,
                snow_melt_rate: 0.0,
                front: WeatherFront::default(),
            },
            WeatherPreset::Blizzard => Self {
                coverage: 0.98,
                cloud_base_m: 70.0,
                cloud_top_m: 260.0,
                cloud_density: 1.4,
                wind_mps: [22.0, -9.0],
                rain_rate: 0.0,
                snow_rate: 1.0,
                lightning_rate: 0.03,
                temperature_c: -14.0,
                snow_melt_rate: 0.0,
                front: WeatherFront::default(),
            },
        }
    }
}

/// Snapshot published to the renderer each frame for clouds, precip, grass wind, and flashes.
#[derive(Debug, Clone, Copy, Default)]
pub struct WeatherSnapshot {
    pub time_s: f32,
    pub coverage: f32,
    pub rain: f32,
    pub snow: f32,
    pub wind: Vec2,
    pub snow_depth_m: f32,
    pub lightning_flash: f32,
    pub lightning_pos: Vec3,
    pub sun_attenuation: f32,
}

/// Deterministic weather simulation state.
pub struct Weather {
    pub config: WeatherConfig,
    pub time_s: f64,
    pub snow_depth_m: f64,
    pub strikes: Vec<LightningStrike>,
    next_strike_s: f64,
    strike_counter: u32,
}

impl Default for Weather {
    fn default() -> Self {
        Self::new(WeatherConfig::default())
    }
}

impl Weather {
    pub fn new(config: WeatherConfig) -> Self {
        Self {
            config,
            time_s: 0.0,
            snow_depth_m: 0.0,
            strikes: Vec::new(),
            next_strike_s: 3.0,
            strike_counter: 1,
        }
    }

    pub fn set_preset(&mut self, preset: WeatherPreset) {
        self.config = WeatherConfig::preset(preset);
    }

    /// Spatial front factor `[0, 1]` at world `(x, z)` (1 behind front, 0 ahead).
    #[inline]
    pub fn front_factor(&self, x: f64, z: f64) -> f64 {
        if !self.config.front.enabled {
            return 1.0;
        }
        let f = &self.config.front;
        let len = f.dir[0].hypot(f.dir[1]).max(1e-6);
        let dx = f.dir[0] / len;
        let dz = f.dir[1] / len;
        let proj = x * dx + z * dz;
        let front_pos = f.offset_m + f.speed_mps * self.time_s;
        let t = ((front_pos - proj) / f.width_m.max(1.0) + 0.5).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// Local rainfall rate `[0, 1]` at `(x, z)`.
    #[inline]
    pub fn rain_at(&self, x: f64, z: f64) -> f64 {
        self.config.rain_rate * self.front_factor(x, z)
    }

    /// Local snowfall rate `[0, 1]` at `(x, z)`.
    #[inline]
    pub fn snow_at(&self, x: f64, z: f64) -> f64 {
        self.config.snow_rate * self.front_factor(x, z)
    }

    /// Local horizontal wind vector `(wx, wz)` in m/s including gentle deterministic gusts.
    #[inline]
    pub fn wind_at(&self, x: f64, z: f64) -> [f64; 2] {
        let gust = 1.0
            + 0.18 * (self.time_s * 0.73 + x * 0.021).sin()
            + 0.11 * (self.time_s * 1.41 - z * 0.031).cos();
        let f = 0.4 + 0.6 * self.front_factor(x, z);
        [
            self.config.wind_mps[0] * gust * f,
            self.config.wind_mps[1] * gust * f,
        ]
    }

    /// Advance weather clock, snow cover, and deterministic lightning bolts.
    pub fn step(&mut self, dt: f64, focus: DVec3) {
        self.time_s += dt;
        // Snow accumulation / melt.
        let s_rate = self.snow_at(focus.x, focus.z);
        if s_rate > 0.0 {
            self.snow_depth_m = (self.snow_depth_m + s_rate * 0.008 * dt).min(0.45);
        } else if self.config.temperature_c > 0.0 {
            let melt = self.config.snow_melt_rate * (1.0 + self.rain_at(focus.x, focus.z) * 2.0);
            self.snow_depth_m = (self.snow_depth_m - melt * dt).max(0.0);
        }

        // Advance active lightning bolts.
        for s in &mut self.strikes {
            s.age_s += dt;
        }
        self.strikes.retain(|s| s.age_s < s.duration_s);

        // Spawn deterministic lightning when stormy.
        let rate = self.config.lightning_rate * self.front_factor(focus.x, focus.z);
        if rate > 1e-4 && self.time_s >= self.next_strike_s {
            let h1 = weather_hash(self.strike_counter, 11);
            let h2 = weather_hash(self.strike_counter, 29);
            let h3 = weather_hash(self.strike_counter, 53);
            let ang = h1 * std::f64::consts::TAU;
            let dist = 35.0 + h2 * 180.0;
            self.strikes.push(LightningStrike {
                position: DVec3::new(focus.x + ang.cos() * dist, focus.y, focus.z + ang.sin() * dist),
                age_s: 0.0,
                duration_s: 0.22 + h3 * 0.14,
                intensity: 1.0,
                seed: self.strike_counter,
            });
            self.strike_counter = self.strike_counter.wrapping_add(1);
            self.next_strike_s = self.time_s + (0.5 + h3 * 1.5) / rate.max(0.05);
        }
    }

    /// Snapshot for rendering at `focus`.
    pub fn snapshot(&self, focus: DVec3) -> WeatherSnapshot {
        let w = self.wind_at(focus.x, focus.z);
        let rain = self.rain_at(focus.x, focus.z) as f32;
        let snow = self.snow_at(focus.x, focus.z) as f32;
        let cov = (self.config.coverage * self.front_factor(focus.x, focus.z)) as f32;
        let (flash, lpos) = self
            .strikes
            .iter()
            .map(|s| {
                let f = ((1.0 - s.age_s / s.duration_s).max(0.0) as f32).powi(2) * s.intensity;
                (f, Vec3::new(s.position.x as f32, s.position.y as f32, s.position.z as f32))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or((0.0, Vec3::ZERO));
        WeatherSnapshot {
            time_s: self.time_s as f32,
            coverage: cov,
            rain,
            snow,
            wind: Vec2::new(w[0] as f32, w[1] as f32),
            snow_depth_m: self.snow_depth_m as f32,
            lightning_flash: flash,
            lightning_pos: lpos,
            sun_attenuation: (1.0 - 0.65 * cov).clamp(0.2, 1.0),
        }
    }
}

#[inline]
fn weather_hash(n: u32, salt: u32) -> f64 {
    let mut h = n.wrapping_mul(2654435761) ^ salt.wrapping_mul(2246822519);
    h = (h ^ (h >> 15)).wrapping_mul(3266489917);
    ((h ^ (h >> 13)) as f64) / 4_294_967_296.0
}
