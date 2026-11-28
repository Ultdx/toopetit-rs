//! Deterministic brick-level fire & combustion automaton (`fire.ts`, Phase 32.6–32.7).
//!
//! Tracks only active burning bricks with deterministic cell/brick budgets per turn (never
//! wall-clock ms). Burns voxels across 4 deterministic phases, spreads to wind-biased neighbors
//! with fuel, and extinguishes into steam when doused or under rain/water.

use glam::{DQuat, DVec3, Vec3};
use rustc_hash::FxHashMap;
use tp_voxel::{BRICK_CELLS, Brick, BrickKey, Palette, SparseVolume};

use crate::static_matter::ObjectId;

/// Default fire automaton parameters matching `FIRE_DEFAULTS`.
#[derive(Debug, Clone, Copy)]
pub struct FireConfig {
    pub bricks_per_step: usize,
    pub cells_per_step: usize,
    pub max_bricks: usize,
    pub wind_gain: f64,
    pub rain_douse: f64,
    pub phases: u8,
    pub spread_rate: f64,
}

impl Default for FireConfig {
    fn default() -> Self {
        Self {
            bricks_per_step: 6,
            cells_per_step: 8000,
            max_bricks: 4096,
            wind_gain: 1.5,
            rain_douse: 0.3,
            phases: 4,
            spread_rate: 0.25,
        }
    }
}

/// Active burning brick record.
#[derive(Debug, Clone)]
pub struct BurningBrick {
    pub object: ObjectId,
    pub key: BrickKey,
    pub lit_tick: u64,
    pub last_tick: u64,
    pub life_ticks: u64,
    pub burnt_phases: u8,
    pub heat: f64,
    pub world_pos: DVec3,
}

/// Flame emitter sent to the GPU `flames` pass.
#[derive(Debug, Clone, Copy)]
pub struct FlameEmitter {
    pub position: Vec3,
    pub heat: f32,
}

/// Fire diagnostics.
#[derive(Debug, Clone, Copy, Default)]
pub struct FireStats {
    pub cells_burnt: u64,
    pub bricks_lit: u64,
    pub bricks_doused: u64,
    pub turns: u64,
}

#[inline]
fn fire_hash(a: u32, b: u32, c: u32) -> f64 {
    let mut h = (a ^ 0x9e37_79b9).wrapping_mul(2654435761)
        ^ b.wrapping_mul(2246822519)
        ^ c.wrapping_mul(3266489917);
    h = (h ^ (h >> 15)).wrapping_mul(2246822519);
    h = (h ^ (h >> 13)).wrapping_mul(3266489917);
    ((h ^ (h >> 16)) as f64) / 4_294_967_296.0
}

const AROUND: [[i32; 3]; 14] = [
    [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, 1, 0], [0, -1, 0],
    [1, 1, 0], [-1, 1, 0], [0, 1, 1], [0, 1, -1],
    [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
];

/// Brick-level combustion automaton.
pub struct Fire {
    pub config: FireConfig,
    pub bricks: FxHashMap<(ObjectId, u32), BurningBrick>,
    pub steam_events: Vec<Vec3>,
    pub revision: u64,
    pub stats: FireStats,
    cursor: usize,
    cell_order: Box<[f32; BRICK_CELLS]>,
}

impl Default for Fire {
    fn default() -> Self {
        Self::new(FireConfig::default())
    }
}

impl Fire {
    pub fn new(config: FireConfig) -> Self {
        let mut order = Box::new([0.0f32; BRICK_CELLS]);
        for i in 0..BRICK_CELLS {
            order[i] = fire_hash(i as u32, 17, 5) as f32;
        }
        Self {
            config,
            bricks: FxHashMap::default(),
            steam_events: Vec::new(),
            revision: 0,
            stats: FireStats::default(),
            cursor: 0,
            cell_order: order,
        }
    }

    pub fn len(&self) -> usize {
        self.bricks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bricks.is_empty()
    }

    /// Best fuel `(ignite, time_s, heat)` in brick `key` of `vol`, or `None` if non-flammable.
    pub fn brick_fuel(vol: &SparseVolume, key: BrickKey, palette: &Palette) -> Option<(f64, f64, f64)> {
        if !vol.has_brick(key) {
            return None;
        }
        if let Some(&u) = vol.uniform.get(&key) {
            let b = palette.material(palette.matter_of(u))?.burn.as_ref()?;
            return Some((b.ignite, b.time, b.heat));
        }
        let brick = vol.bricks.get(&key)?;
        let mut best_ign = 0.0f64;
        let mut best_time = 0.0f64;
        let mut best_heat = 0.0f64;
        let mut last = 255u8;
        for &m in brick.cells.iter() {
            if m == 0 || m == last {
                continue;
            }
            last = m;
            if let Some(b) = palette.material(palette.matter_of(m)).and_then(|mt| mt.burn.as_ref()) {
                best_ign = best_ign.max(b.ignite);
                best_time = best_time.max(b.time);
                best_heat = best_heat.max(b.heat);
            }
        }
        (best_time > 0.0).then_some((best_ign, best_time, best_heat))
    }

    /// Light a specific brick if it contains fuel and is not already burning.
    pub fn light_brick(
        &mut self,
        object: ObjectId,
        key: BrickKey,
        vol: &SparseVolume,
        obj_pos: DVec3,
        obj_rot: DQuat,
        tick: u64,
        palette: &Palette,
    ) -> bool {
        if self.bricks.len() >= self.config.max_bricks || self.bricks.contains_key(&(object, key.0)) {
            return false;
        }
        let Some((_, time_s, heat)) = Self::brick_fuel(vol, key, palette) else {
            return false;
        };
        let local_mid = DVec3::new(
            (key.bx() as f64 + 0.5) * 0.16,
            (key.by() as f64 + 0.5) * 0.16,
            (key.bz() as f64 + 0.5) * 0.16,
        );
        let world_pos = obj_pos + obj_rot * local_mid;
        self.bricks.insert(
            (object, key.0),
            BurningBrick {
                object,
                key,
                lit_tick: tick,
                last_tick: tick,
                life_ticks: (time_s * 60.0).round().max(1.0) as u64,
                burnt_phases: 0,
                heat,
                world_pos,
            },
        );
        self.stats.bricks_lit += 1;
        self.revision += 1;
        true
    }

    /// Ignite all flammable bricks of `object` within `radius_m` of world `point`.
    #[allow(clippy::too_many_arguments)]
    pub fn ignite_object(
        &mut self,
        object: ObjectId,
        vol: &SparseVolume,
        obj_pos: DVec3,
        obj_rot: DQuat,
        point: DVec3,
        radius_m: f64,
        tick: u64,
        palette: &Palette,
    ) -> usize {
        let local = obj_rot.conjugate() * (point - obj_pos);
        let r = radius_m * 100.0;
        let bx0 = ((local.x * 100.0 - r) / 16.0).floor().max(0.0) as i32;
        let by0 = ((local.y * 100.0 - r) / 16.0).floor().max(0.0) as i32;
        let bz0 = ((local.z * 100.0 - r) / 16.0).floor().max(0.0) as i32;
        let bx1 = (((local.x * 100.0 + r) / 16.0).floor() as i32).min((vol.dims.x + 15) / 16 - 1);
        let by1 = (((local.y * 100.0 + r) / 16.0).floor() as i32).min((vol.dims.y + 15) / 16 - 1);
        let bz1 = (((local.z * 100.0 + r) / 16.0).floor() as i32).min((vol.dims.z + 15) / 16 - 1);
        if bx0 > bx1 || by0 > by1 || bz0 > bz1 {
            return 0;
        }
        let mut lit = 0usize;
        for by in by0..=by1 {
            for bz in bz0..=bz1 {
                for bx in bx0..=bx1 {
                    let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                    if self.light_brick(object, key, vol, obj_pos, obj_rot, tick, palette) {
                        lit += 1;
                    }
                }
            }
        }
        lit
    }

    /// Extinguish all burning bricks within `radius_m` of `point`, emitting steam events.
    pub fn douse(&mut self, point: DVec3, radius_m: f64) -> usize {
        let r2 = radius_m * radius_m;
        let mut count = 0usize;
        self.bricks.retain(|_, b| {
            if (b.world_pos - point).length_squared() <= r2 {
                self.steam_events.push(Vec3::new(
                    b.world_pos.x as f32,
                    b.world_pos.y as f32,
                    b.world_pos.z as f32,
                ));
                count += 1;
                false
            } else {
                true
            }
        });
        if count > 0 {
            self.stats.bricks_doused += count as u64;
            self.revision += 1;
        }
        count
    }

    /// Safe zero-`unsafe` step advancing up to `config.bricks_per_step` burning bricks directly on
    /// an indexed map of `(pos, rot, &mut SparseVolume)`.
    pub fn step_volumes<R, W, Water>(
        &mut self,
        tick: u64,
        palette: &Palette,
        volumes: &mut FxHashMap<ObjectId, (DVec3, DQuat, &mut SparseVolume)>,
        mut rain_at: R,
        mut wind_at: W,
        mut water_above: Water,
    ) -> Vec<(ObjectId, BrickKey)>
    where
        R: FnMut(f64, f64) -> f64,
        W: FnMut(f64, f64) -> [f64; 2],
        Water: FnMut(DVec3) -> bool,
    {
        if self.bricks.is_empty() {
            return Vec::new();
        }
        self.stats.turns += 1;
        let keys: Vec<(ObjectId, u32)> = self.bricks.keys().copied().collect();
        let n_visit = self.config.bricks_per_step.min(keys.len());
        let mut cell_budget = self.config.cells_per_step;
        let mut to_remove: Vec<(ObjectId, u32)> = Vec::new();
        let mut to_light: Vec<(ObjectId, BrickKey)> = Vec::new();
        let mut damaged: Vec<(ObjectId, BrickKey)> = Vec::new();

        for _ in 0..n_visit {
            if cell_budget == 0 {
                break;
            }
            self.cursor = (self.cursor + 1) % keys.len();
            let id = keys[self.cursor];
            let Some(snap) = self.bricks.get(&id).cloned() else {
                continue;
            };
            if !volumes.contains_key(&snap.object) {
                to_remove.push(id);
                continue;
            }
            let since = tick.saturating_sub(snap.last_tick);
            let tenths = ((since as f64) / 6.0).min(10.0);
            if let Some(b) = self.bricks.get_mut(&id) {
                b.last_tick = tick;
            }

            let rain = rain_at(snap.world_pos.x, snap.world_pos.z);
            if water_above(snap.world_pos)
                || fire_hash(snap.key.0, tick as u32, 3) < rain * self.config.rain_douse * tenths
            {
                self.steam_events.push(Vec3::new(
                    snap.world_pos.x as f32,
                    snap.world_pos.y as f32,
                    snap.world_pos.z as f32,
                ));
                self.stats.bricks_doused += 1;
                to_remove.push(id);
                continue;
            }

            // Spread to adjacent bricks inside the same object (wind-biased, rain-damped).
            let wind = wind_at(snap.world_pos.x, snap.world_pos.z);
            let w_speed = wind[0].hypot(wind[1]);
            let (obj_pos, obj_rot, ref mut vol) = *volumes.get_mut(&snap.object).unwrap();
            let bx = snap.key.bx() as i32;
            let by = snap.key.by() as i32;
            let bz = snap.key.bz() as i32;
            let max_bx = (vol.dims.x + 15) / 16;
            let max_by = (vol.dims.y + 15) / 16;
            let max_bz = (vol.dims.z + 15) / 16;

            for (k_idx, a) in AROUND.iter().enumerate() {
                let nx = bx + a[0];
                let ny = by + a[1];
                let nz = bz + a[2];
                if nx < 0 || ny < 0 || nz < 0 || nx >= max_bx || ny >= max_by || nz >= max_bz {
                    continue;
                }
                let nk = BrickKey::new(nx as u32, ny as u32, nz as u32);
                if self.bricks.contains_key(&(snap.object, nk.0)) {
                    continue;
                }
                if let Some((ignite, _, _)) = Self::brick_fuel(vol, nk, palette) {
                    let mut chance = (1.0 - 0.8 * (rain * 2.0).min(1.0))
                        * if a[1] > 0 { 1.6 } else if a[1] < 0 { 0.35 } else { 1.0 };
                    if w_speed > 0.0 {
                        let a_len = ((a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) as f64).sqrt();
                        chance *= (1.0
                            + self.config.wind_gain * ((a[0] as f64) * wind[0] + (a[2] as f64) * wind[1])
                                / ((w_speed + 1.0) * a_len))
                            .max(0.15);
                    }
                    if fire_hash(snap.key.0 ^ ((k_idx as u32) * 977), tick as u32, 7)
                        < self.config.spread_rate * snap.heat * chance * tenths * ignite
                    {
                        to_light.push((snap.object, nk));
                    }
                }
            }

            // Phase burnout: progressively consume fuel cells in deterministic random order.
            let elapsed = tick.saturating_sub(snap.lit_tick);
            let target_phase = (((elapsed as f64 / snap.life_ticks as f64) * self.config.phases as f64)
                .floor() as u8)
                .min(self.config.phases);
            if target_phase > snap.burnt_phases {
                let threshold = (target_phase as f32) / (self.config.phases as f32);
                let prev_threshold = (snap.burnt_phases as f32) / (self.config.phases as f32);
                let mut cells = vol.brick_data(snap.key);
                let mut burnt_now = 0u64;
                let mut remaining = 0u32;
                for i in 0..BRICK_CELLS {
                    let m = cells[i];
                    if m == 0 {
                        continue;
                    }
                    let o = self.cell_order[i];
                    if o >= prev_threshold && o <= threshold {
                        if let Some(burn) = palette
                            .material(palette.matter_of(m))
                            .and_then(|mt| mt.burn.as_ref())
                        {
                            let rest_m = burn
                                .rest
                                .as_deref()
                                .and_then(|rid| palette.material_index(rid).ok())
                                .unwrap_or(0);
                            cells[i] = rest_m;
                            burnt_now += 1;
                            if rest_m != 0 {
                                remaining += 1;
                            }
                            continue;
                        }
                    }
                    remaining += 1;
                }
                if burnt_now > 0 {
                    if remaining == 0 {
                        vol.set_uniform(snap.key, 0);
                    } else {
                        vol.insert_brick(snap.key, Brick::from_box(cells), remaining);
                    }
                    self.stats.cells_burnt += burnt_now;
                    damaged.push((snap.object, snap.key));
                }
                if let Some(b) = self.bricks.get_mut(&id) {
                    b.burnt_phases = target_phase;
                }
                cell_budget = cell_budget.saturating_sub(BRICK_CELLS);
                if target_phase >= self.config.phases {
                    to_remove.push(id);
                }
            }
            let _ = (obj_pos, obj_rot);
        }

        for id in to_remove {
            if self.bricks.remove(&id).is_some() {
                self.revision += 1;
            }
        }
        for (oid, key) in to_light {
            if let Some(&(pos, rot, ref vol)) = volumes.get(&oid) {
                self.light_brick(oid, key, vol, pos, rot, tick, palette);
            }
        }
        damaged
    }

    /// Gather active flame emitters for the renderer's `flames` pass.
    pub fn emitters(&self) -> Vec<FlameEmitter> {
        self.bricks
            .values()
            .map(|b| FlameEmitter {
                position: Vec3::new(
                    b.world_pos.x as f32,
                    b.world_pos.y as f32,
                    b.world_pos.z as f32,
                ),
                heat: b.heat as f32,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use slotmap::SlotMap;
    use tp_math::IVec3;

    #[test]
    fn fire_ignites_wood_consumes_cells_and_douses_to_steam() {
        let palette = Palette::new();
        let wood = palette.material_index("wood").unwrap();
        let mut ids: SlotMap<ObjectId, ()> = SlotMap::with_key();
        let log_id = ids.insert(());

        let mut vol = SparseVolume::new(IVec3::new(32, 32, 16));
        vol.set_uniform(BrickKey::new(0, 0, 0), wood);
        vol.set_uniform(BrickKey::new(1, 0, 0), wood);
        let initial = vol.solid_count;

        let mut fire = Fire::default();
        let lit = fire.ignite_object(
            log_id,
            &vol,
            DVec3::ZERO,
            DQuat::IDENTITY,
            DVec3::new(0.08, 0.08, 0.08),
            0.12,
            0,
            &palette,
        );
        assert!(lit >= 1);

        // Advance simulation long enough for at least one burnout phase.
        for tick in 1..600u64 {
            let mut map = FxHashMap::default();
            map.insert(log_id, (DVec3::ZERO, DQuat::IDENTITY, &mut vol));
            fire.step_volumes(tick, &palette, &mut map, |_, _| 0.0, |_, _| [2.0, 0.0], |_| false);
        }
        assert!(fire.stats.cells_burnt > 0 || vol.solid_count < initial);

        // Ignite again and verify douse extinguishes into steam.
        fire.ignite_object(
            log_id,
            &vol,
            DVec3::ZERO,
            DQuat::IDENTITY,
            DVec3::new(0.24, 0.08, 0.08),
            0.20,
            600,
            &palette,
        );
        let doused = fire.douse(DVec3::new(0.16, 0.08, 0.08), 1.0);
        assert!(doused >= 1 && !fire.steam_events.is_empty());
    }
}
