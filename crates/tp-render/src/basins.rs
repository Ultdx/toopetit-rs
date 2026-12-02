//! Lakes as basins and caves' water drawn (`shallow.ts:WaterSurface.basins`, `basinTile`; `renderer.ts`'s basin pass, phase 18.1): a
//! quad per tile of a basin's region at its level (a slot of levels per basin: its level changing changes one number), its columns
//! out of the basin or too shallow dropped by the fragment, the shore cut by the depth test against the rays. A pocket under the rock
//! is drawn the same way, its columns those with cells, its grounds their lowest cells, not over its highest (`roof`).
//!
//! The pass knows nothing of the simulation: it is given the basins' messages (`ShallowWater::take_basins`, as [`BasinDraw`]).

use rustc_hash::{FxHashMap, FxHashSet};

/// Floats per basin tile instance (`shallow.ts:BASIN_FLOATS`): its corner (world x, z), the cell (m; negative: a hollow's basin,
/// drawn as a river's water), the basin's slot of levels.
pub const BASIN_FLOATS: usize = 4;
const DRAWN_M: f64 = 0.02;
const SEA_BASIN: u8 = 255;

/// Shallow-water tile surface mirror for [`BasinPage::level_over`] (`WaterSurface.tiles`).
#[derive(Debug, Clone)]
pub struct WaterTileSurface {
    pub key: (i32, i32),
    pub ground: Box<[f32; 256]>,
    pub depth: Box<[f32; 256]>,
    pub basin: Box<[u8; 256]>,
}

struct ShallowTileState {
    ground: Box<[f32; 256]>,
    depth: Box<[f32; 256]>,
    basin: Box<[u8; 256]>,
}

/// A basin for the page (`BasinMessage`): its id (a pocket's 128 + its id), level (cells), whether a hollow, tiles of its region.
#[derive(Debug, Clone)]
pub struct BasinDraw {
    pub id: usize,
    pub level: f64,
    pub hollow: bool,
    pub tiles: Vec<BasinDrawTile>,
}

/// A tile of a basin: its key, its columns (a bit each), their grounds (cells) and, a pocket's, their highest cells (cells).
#[derive(Debug, Clone)]
pub struct BasinDrawTile {
    pub key: (i32, i32),
    pub mask: [u32; 8],
    pub ground: Box<[f32; 256]>,
    pub roof: Option<Box<[f32; 256]>>,
}

struct TileState {
    mask: [u32; 8],
    ground: Box<[f32; 256]>,
    roof: Option<Box<[f32; 256]>>,
    slot: u32,
}

struct BasinState {
    level: f64,
    hollow: bool,
    tiles: FxHashMap<(i32, i32), TileState>,
}

/// The buffers of the basins' tiles: instances, columns' bits, grounds (world y), levels (one per basin id, 256).
pub(crate) struct BasinBuffers {
    pub instances: wgpu::Buffer,
    pub masks: wgpu::Buffer,
    pub grounds: wgpu::Buffer,
    pub levels: wgpu::Buffer,
    slots: u32,
}

/// The page's copy of the basins, shallow tile mirror, and their slots (`WaterSurface.basins`, `WaterSurface.tiles`,
/// `basinSlots`, `freeBasins`, `basinDirty`, `basinOf`).
#[derive(Default)]
pub struct BasinPage {
    basins: FxHashMap<usize, BasinState>,
    /// Insertion order of `basins` (matches JS `Map` iteration order in `WaterSurface.levelOver`).
    order: Vec<usize>,
    /// Shallow water tiles mirrored for `level_over` (`WaterSurface.tiles`).
    tiles: FxHashMap<(i32, i32), ShallowTileState>,
    sea: Option<f64>,
    pub(crate) slots: u32,
    free: Vec<u32>,
    dirty: FxHashSet<u32>,
    basin_of: Vec<Option<(usize, (i32, i32))>>,
    cell: f64,
    origin: [f64; 3],
    pub(crate) gpu: Option<BasinBuffers>,
}

impl BasinPage {
    /// Forget them (a new scene).
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Update the shallow-water tile mirror (`WaterSurface.apply`'s tiles) used by [`Self::level_over`].
    pub fn apply_tiles(&mut self, tiles: &[WaterTileSurface], cell: f64, origin: [f64; 3], sea: Option<f64>) {
        self.cell = cell;
        self.origin = origin;
        self.sea = sea;
        for t in tiles {
            self.tiles.insert(
                t.key,
                ShallowTileState { ground: t.ground.clone(), depth: t.depth.clone(), basin: t.basin.clone() },
            );
        }
    }

    /// The ground of column `(x, z)` in cells, `-Infinity` without its tile (`WaterSurface.groundAt`).
    pub fn ground_at(&self, x: i32, z: i32) -> f64 {
        let key = (x.div_euclid(16), z.div_euclid(16));
        let i = (x.rem_euclid(16) + 16 * z.rem_euclid(16)) as usize;
        self.tiles.get(&key).map_or(f64::NEG_INFINITY, |t| t.ground[i] as f64)
    }

    /// Water level of column `(x, z)` in cells, `None` when dry (`WaterSurface.level`).
    pub fn level(&self, x: i32, z: i32) -> Option<f64> {
        let key = (x.div_euclid(16), z.div_euclid(16));
        let i = (x.rem_euclid(16) + 16 * z.rem_euclid(16)) as usize;
        let t = self.tiles.get(&key)?;
        let b = t.basin[i];
        if b != 0 {
            let l = if b == SEA_BASIN {
                self.sea?
            } else {
                self.basins.get(&(b as usize - 1))?.level
            };
            return ((l - t.ground[i] as f64) * self.cell > 0.0).then_some(l);
        }
        let d = t.depth[i] as f64;
        (d * self.cell > DRAWN_M).then(|| t.ground[i] as f64 + d)
    }

    /// Water level over cell `(x, y, z)` in cells, `None` when none (`WaterSurface.levelOver`, `shallow.ts:1135`):
    /// a shallow column or basin over its ground, or a pocket's cells under their highest (`roof`).
    pub fn level_over(&self, x: i32, y: f64, z: i32) -> Option<f64> {
        if let Some(l) = self.level(x, z) {
            if y < l && y > self.ground_at(x, z) {
                return Some(l);
            }
        }
        let key = (x.div_euclid(16), z.div_euclid(16));
        let i = (x.rem_euclid(16) + 16 * z.rem_euclid(16)) as usize;
        for &id in &self.order {
            let Some(b) = self.basins.get(&id) else { continue };
            let Some(t) = b.tiles.get(&key) else { continue };
            if (t.mask[i >> 5] & (1u32 << (i & 31))) != 0
                && y >= t.ground[i] as f64
                && y < b.level
                && t.roof.as_ref().is_none_or(|r| y < r[i] as f64)
            {
                return Some(b.level);
            }
        }
        None
    }

    /// Water level over world point `(wx, wy, wz)` in world metres (`renderer.ts:7100-7108, 7215-7220`).
    pub fn level_over_world(&self, wx: f64, wy: f64, wz: f64) -> Option<f64> {
        if self.cell <= 0.0 {
            return None;
        }
        let c = self.cell;
        let [ox, oy, oz] = self.origin;
        let x = ((wx - ox) / c).floor() as i32;
        let z = ((wz - oz) / c).floor() as i32;
        let y = (wy - oy) / c;
        self.level_over(x, y, z).map(|l| oy + l * c)
    }

    /// The basins' messages applied (`WaterSurface.apply`'s basins): a pocket gone (its level under -1e8, no tile) has its slots
    /// emptied and given again; a basin's tiles each a slot, written again when they come; a pocket's level into another layer
    /// writes its tiles again (its columns drawn are those whose highest cell is over it). `cell` (m) and `origin` (the terrain's,
    /// the water's columns counted from it).
    pub fn apply(&mut self, msgs: &[BasinDraw], cell: f64, origin: [f64; 3]) {
        self.cell = cell;
        self.origin = origin;
        for b in msgs {
            if b.level <= -1e8 && b.tiles.is_empty() {
                if let Some(old) = self.basins.remove(&b.id) {
                    self.order.retain(|&id| id != b.id);
                    for t in old.tiles.values() {
                        self.basin_of[t.slot as usize] = None;
                        self.dirty.insert(t.slot);
                        self.free.push(t.slot);
                    }
                }
                continue;
            }
            if !self.basins.contains_key(&b.id) {
                self.order.push(b.id);
            }
            let basin = self.basins.entry(b.id).or_insert_with(|| BasinState { level: b.level, hollow: false, tiles: FxHashMap::default() });
            if b.hollow {
                basin.hollow = true;
            }
            if basin.level.floor() != b.level.floor() {
                for t in basin.tiles.values() {
                    if t.roof.is_some() {
                        self.dirty.insert(t.slot);
                    }
                }
            }
            basin.level = b.level;
            for t in &b.tiles {
                let slot = match basin.tiles.get(&t.key) {
                    Some(old) => old.slot,
                    None => self.free.pop().unwrap_or_else(|| {
                        self.slots += 1;
                        self.slots - 1
                    }),
                };
                basin.tiles.insert(t.key, TileState { mask: t.mask, ground: t.ground.clone(), roof: t.roof.clone(), slot });
                if self.basin_of.len() <= slot as usize {
                    self.basin_of.resize(slot as usize + 1, None);
                }
                self.basin_of[slot as usize] = Some((b.id, t.key));
                self.dirty.insert(slot);
            }
        }
    }

    /// The renderer's instance of slot `slot` ([`BASIN_FLOATS`]), its columns' bits and grounds (world y), `None` for a slot emptied
    /// (`WaterSurface.basinTile`); a pocket's columns not over its highest cell.
    fn tile(&self, slot: u32) -> Option<([f32; BASIN_FLOATS], [u32; 8], Box<[f32; 256]>)> {
        let (id, key) = (*self.basin_of.get(slot as usize)?)?;
        let b = self.basins.get(&id)?;
        let t = b.tiles.get(&key)?;
        let (c, [ox, oy, oz]) = (self.cell, self.origin);
        let mut mask = t.mask;
        if let Some(roof) = &t.roof {
            for i in 0..256 {
                if b.level >= roof[i] as f64 {
                    mask[i >> 5] &= !(1u32 << (i & 31));
                }
            }
        }
        let instance = [
            (ox + (key.0 * 16) as f64 * c) as f32,
            (oz + (key.1 * 16) as f64 * c) as f32,
            (if b.hollow { -c } else { c }) as f32,
            id as f32,
        ];
        let mut ground = Box::new([0.0f32; 256]);
        for i in 0..256 {
            ground[i] = (oy + t.ground[i] as f64 * c) as f32;
        }
        Some((instance, mask, ground))
    }

    /// Its tiles' slots written when new or changed (grown: all again), their levels every frame (one number each).
    pub(crate) fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.slots == 0 {
            return;
        }
        if self.gpu.as_ref().is_none_or(|g| g.slots < self.slots) {
            let slots = (self.slots * 2).max(64);
            let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
            };
            self.gpu = Some(BasinBuffers {
                instances: buffer("tp-basin-instances", slots as u64 * 4 * BASIN_FLOATS as u64, wgpu::BufferUsages::VERTEX),
                masks: buffer("tp-basin-masks", slots as u64 * 32, wgpu::BufferUsages::STORAGE),
                grounds: buffer("tp-basin-grounds", slots as u64 * 1024, wgpu::BufferUsages::STORAGE),
                levels: buffer("tp-basin-levels", 1024, wgpu::BufferUsages::STORAGE),
                slots,
            });
            self.dirty.extend(0..self.slots);
        }
        let g = self.gpu.as_ref().unwrap();
        for &s in &self.dirty {
            match self.tile(s) {
                // (a slot emptied: no column drawn)
                None => queue.write_buffer(&g.masks, s as u64 * 32, bytemuck::cast_slice(&[0u32; 8])),
                Some((instance, mask, ground)) => {
                    queue.write_buffer(&g.instances, s as u64 * 4 * BASIN_FLOATS as u64, bytemuck::cast_slice(&instance));
                    queue.write_buffer(&g.masks, s as u64 * 32, bytemuck::cast_slice(&mask));
                    queue.write_buffer(&g.grounds, s as u64 * 1024, bytemuck::cast_slice(&ground[..]));
                }
            }
        }
        self.dirty.clear();
        let mut levels = [0.0f32; 256];
        for (&id, b) in &self.basins {
            if id < 256 {
                levels[id] = (self.origin[1] + b.level * self.cell + 0.004) as f32;
            }
        }
        queue.write_buffer(&g.levels, 0, bytemuck::cast_slice(&levels));
    }
}
