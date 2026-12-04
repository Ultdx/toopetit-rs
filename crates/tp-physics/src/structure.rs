//! Structural integrity lattice solver (`structure.ts`, Phase 33.5 & 33.10).
//!
//! Tracks a 32-voxel (`0.32 m`) cell lattice over scene buildings and evaluates:
//! - Ground/pillar standing support (requiring both vertical brick halves to bear `>= BEARS`).
//! - Horizontal cantilever span (`<= span` cells across connected X/Z brick halves).
//! - Top-down hanging-from-above stubs.
//! - Bidirectional gravitational load accumulation & compressive stress failure (`> strength * margin`).
//! - Per-component **slender tipping** (when upper-body CoM overhangs the standing support box).
//! - Intact calibration (`seat`, `need`, `free`) so large city buildings stand intact as designed
//!   and collapse progressively wave by wave once sapped.

use std::collections::VecDeque;

use rustc_hash::FxHashSet;
use tp_math::js_hypot;
use tp_voxel::{BrickKey, Palette, SparseVolume};

use crate::fracture::FractureMask;

/// Lattice cell edge in voxels (`32` = `0.32 m`, 2 bricks per side).
pub const STRUCT_CELL: usize = 32;
/// Minimum cell fill fraction to be considered solid (`512` voxels).
pub const SOLID_SHARE: f32 = 1.0 / 64.0;
/// Minimum half-cell fill fraction to carry load vertically.
pub const BEARS_SHARE: f32 = 0.10;
const CELL_AREA: f64 = 0.32 * 0.32;
const GRAVITY: f64 = 9.81;

/// Material structural parameters derived from a [`Palette`].
#[derive(Debug, Clone)]
pub struct StructureRules {
    /// Compressive yield strength (Pa; `f64::INFINITY` = unbreakable).
    pub strength: [f64; 256],
    /// Maximum horizontal cantilever / hanging span in 32-voxel lattice cells.
    pub span: [i32; 256],
    /// Material density (kg/m³).
    pub density: [f64; 256],
    pub no_tip: bool,
    /// Infinite-strength decor/furniture rests on any holding cell below.
    pub rests: bool,
    /// Safety factor multiplier on calibrated intact stress (`need`).
    pub margin: f64,
}

impl StructureRules {
    /// The rules a world makes with the oracle's default settings ([`StructureSettings::default`]: strength × 0.12, margin 1.5).
    pub fn from_palette(palette: &Palette) -> Self {
        StructureSettings::default().rules(palette)
    }

    /// The rules of the lattices from the palette (`rulesOfStructure`): each matter with a `fracture` its strength × `strength_scale`
    /// and its span in cells; any other never gives way; a calibrated cell gives way past `margin` times its need.
    pub fn from_palette_scaled(palette: &Palette, strength_scale: f64, margin: f64) -> Self {
        let mut r = Self {
            strength: [f64::INFINITY; 256],
            span: [i32::MAX / 4; 256],
            density: [0.0; 256],
            no_tip: false,
            rests: true,
            margin,
        };
        for i in 0..palette.len().min(256) {
            let Some(m) = palette.material(i as u8) else { continue };
            r.density[i] = m.density;
            if let Some(ref f) = m.fracture {
                r.strength[i] = m.strength * strength_scale;
                r.span[i] = (f.span / (STRUCT_CELL as f64)).floor().max(0.0) as i32;
            }
        }
        r
    }
}

/// A world's structural settings (`VoxelWorld.structure`, a scene's `world.structure` over them): strength scale, delay before a
/// solve (s), slender ratio, spread, margin of a calibrated cell, the cells of a wave, of a regional object's wave.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StructureSettings {
    pub strength: f64,
    pub delay: f64,
    pub slender: f64,
    pub spread: f64,
    pub margin: f64,
    pub wave: usize,
    pub regional_wave: usize,
}

impl Default for StructureSettings {
    /// The oracle's: `{ strength: 0.12, delay: 0.08, slender: 3, spread: 4, margin: 1.5, wave: STRUCT_WAVE (512), regionalWave: 4096 }`.
    fn default() -> Self {
        Self { strength: 0.12, delay: 0.08, slender: 3.0, spread: 4.0, margin: 1.5, wave: 512, regional_wave: 4096 }
    }
}

impl StructureSettings {
    /// Its lattices' rules from the palette (`rulesOfStructure`).
    pub fn rules(&self, palette: &Palette) -> StructureRules {
        StructureRules::from_palette_scaled(palette, self.strength, self.margin)
    }
}

/// Output collapse wave ready to feed into [`crate::fracture::FracturePlan::mask`].
#[derive(Debug, Clone)]
pub struct StructureWave {
    pub mask: FractureMask,
    pub count: usize,
    pub center_voxels: [f64; 3],
    pub radius_voxels: f64,
}

/// 32-voxel structural integrity lattice for a single building/object.
#[derive(Debug, Clone)]
pub struct StructureNet {
    pub dims: [usize; 3],
    pub fill: Vec<f32>,
    pub mass: Vec<f64>,
    pub matter: Vec<u8>,
    pub half_y: Vec<f32>,
    pub half_x: Vec<f32>,
    pub half_z: Vec<f32>,
    from_key: Vec<u32>,
    /// Last solve state: `0` unsupported, `1` standing, `2` hanging cantilever, `3` held from above.
    pub state: Vec<u8>,
    /// Cumulative downward force borne by each cell (Newtons).
    pub load: Vec<f64>,
    /// Lowest layer index that tipped during the last solve (`None` if none).
    pub tipped: Option<usize>,
    /// Intact design calibration: cells allowed to rest on thin floors below.
    pub seat: Option<Vec<u8>>,
    /// Intact design calibration: stress (Pa) already borne intact above material strength.
    pub need: Option<Vec<f32>>,
    /// Intact design calibration: cells beyond cantilever span intact (kept while attached).
    pub free: Option<Vec<u8>>,
}

impl StructureNet {
    pub fn new(voxel_dims: [i32; 3]) -> Self {
        let nx = (voxel_dims[0].max(1) as usize).div_ceil(STRUCT_CELL);
        let ny = (voxel_dims[1].max(1) as usize).div_ceil(STRUCT_CELL);
        let nz = (voxel_dims[2].max(1) as usize).div_ceil(STRUCT_CELL);
        let cells = nx * ny * nz;
        Self {
            dims: [nx, ny, nz],
            fill: vec![0.0; cells],
            mass: vec![0.0; cells],
            matter: vec![0; cells],
            half_y: vec![0.0; cells * 2],
            half_x: vec![0.0; cells * 2],
            half_z: vec![0.0; cells * 2],
            from_key: vec![u32::MAX; cells],
            state: vec![0; cells],
            load: vec![0.0; cells],
            tipped: None,
            seat: None,
            need: None,
            free: None,
        }
    }

    #[inline]
    pub fn index(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.dims[0] * (k + self.dims[2] * j)
    }

    #[inline]
    pub fn center_voxels(&self, c: usize) -> [f64; 3] {
        let [nx, _, nz] = self.dims;
        let layer = nx * nz;
        let j = c / layer;
        let r = c % layer;
        let i = r % nx;
        let k = r / nx;
        [
            (i as f64 + 0.5) * (STRUCT_CELL as f64),
            (j as f64 + 0.5) * (STRUCT_CELL as f64),
            (k as f64 + 0.5) * (STRUCT_CELL as f64),
        ]
    }

    /// A brick's matter added to its cell (`add`): its count, its one matter or the first of its cells. The cell is the oracle's
    /// `x + nx (z + nz y)` of the brick's halves, skipped only past the lattice's last cell (as the oracle: a key inside the volume
    /// always falls in its own cell).
    fn add_brick(&mut self, key: u32, count: u32, m: u8, density: &[f64; 256], scale: f64) {
        if count == 0 || m == 0 {
            return;
        }
        let [nx, _, nz] = self.dims;
        let c = ((key & 1023) >> 1) as usize + nx * (((key >> 20) >> 1) as usize + nz * (((key >> 10) & 1023) >> 1) as usize);
        if c >= self.fill.len() {
            return;
        }
        // (every sum a multiple of 2⁻¹⁵ or 2⁻¹⁴ under 1: exact in `f32`, as the oracle's `f64` sum stored in a `Float32Array`)
        let cf = count as f32;
        self.fill[c] += cf / ((STRUCT_CELL * STRUCT_CELL * STRUCT_CELL) as f32);
        let half_denom = (STRUCT_CELL * STRUCT_CELL * 16) as f32;
        self.half_y[2 * c + ((key >> 10) & 1) as usize] += cf / half_denom;
        self.half_x[2 * c + (key & 1) as usize] += cf / half_denom;
        self.half_z[2 * c + ((key >> 20) & 1) as usize] += cf / half_denom;
        self.mass[c] += f64::from(count) * density[m as usize] * 1e-6 * scale;
        if self.matter[c] == 0 || key < self.from_key[c] {
            self.matter[c] = m;
            self.from_key[c] = key;
        }
    }

    /// What a brick of `vol` adds to the lattice: its count and its one matter, or a mixed brick's count and the first matter of its
    /// cells (the scan stops there); `None` for air.
    fn brick_of(vol: &SparseVolume, key: BrickKey) -> Option<(u32, u8)> {
        let u = vol.uniform_at(key);
        if u != 0 {
            return Some((4096, u));
        }
        let b = vol.bricks.get(&key)?;
        let m = b.cells.iter().copied().find(|&m| m != 0)?;
        Some((vol.brick_count_ref(key), m))
    }

    /// The lattice read whole from a [`SparseVolume`], as the world's read sums it (`readChunks`): each cell's bricks in ascending
    /// key order, so its mass to the last bit (the oracle's whole `read` sums them in its maps' order: another last bit in 10 of
    /// `test-city`'s wall's cells; the world never reads that way).
    pub fn read_volume(&mut self, vol: &SparseVolume, density: &[f64; 256], density_scale: f64) {
        self.fill.fill(0.0);
        self.mass.fill(0.0);
        self.matter.fill(0);
        self.half_y.fill(0.0);
        self.half_x.fill(0.0);
        self.half_z.fill(0.0);
        self.from_key.fill(u32::MAX);
        let mut keys: Vec<BrickKey> = vol.uniform.iter().filter(|(_, u)| **u != 0).map(|(k, _)| *k).collect();
        keys.extend(vol.bricks.keys().copied());
        keys.sort_unstable();
        for key in keys {
            if let Some((count, m)) = Self::brick_of(vol, key) {
                self.add_brick(key.0, count, m, density, density_scale);
            }
        }
    }

    /// The cells of the chunks of 64 voxels in `chunks` read again and taken out of it (`readChunks`), `most` chunks at most, in
    /// their order: each chunk's 8 cells emptied, its bricks added again z, then y, then x (each cell's bricks in ascending key
    /// order: the same lattice as [`Self::read_volume`] to the bit). `of`, when given, says what each brick holds instead of the
    /// volume (`count × 256 + first matter`, 0 none: a regional object's design).
    pub fn read_chunks(
        &mut self,
        vol: &SparseVolume,
        density: &[f64; 256],
        scale: f64,
        chunks: &mut ChunkSet,
        most: usize,
        of: Option<&dyn Fn(u32) -> u32>,
    ) {
        let [nx, ny, nz] = self.dims;
        let mut read = 0;
        while let Some(ck) = chunks.front() {
            if read >= most {
                break;
            }
            read += 1;
            chunks.pop_front();
            let (cx, cy, cz) = ((ck & 1023) as usize, ((ck >> 10) & 1023) as usize, (ck >> 20) as usize);
            for j in (2 * cy)..(2 * cy + 2).min(ny) {
                for k in (2 * cz)..(2 * cz + 2).min(nz) {
                    for i in (2 * cx)..(2 * cx + 2).min(nx) {
                        let c = i + nx * (k + nz * j);
                        self.fill[c] = 0.0;
                        self.mass[c] = 0.0;
                        self.matter[c] = 0;
                        for h in [2 * c, 2 * c + 1] {
                            self.half_y[h] = 0.0;
                            self.half_x[h] = 0.0;
                            self.half_z[h] = 0.0;
                        }
                    }
                }
            }
            for bz in (4 * cz as u32)..(4 * cz as u32 + 4) {
                for by in (4 * cy as u32)..(4 * cy as u32 + 4) {
                    for bx in (4 * cx as u32)..(4 * cx as u32 + 4) {
                        let key = bx | (by << 10) | (bz << 20);
                        if let Some(of) = of {
                            let c = of(key);
                            if c != 0 {
                                self.add_brick(key, c >> 8, (c & 255) as u8, density, scale);
                            }
                            continue;
                        }
                        if let Some((count, m)) = Self::brick_of(vol, BrickKey(key)) {
                            self.add_brick(key, count, m, density, scale);
                        }
                    }
                }
            }
        }
    }

    /// The bricks `keys[from..to]` added to the lattice (`readKeys`), each by `of` (`count × 256 + first matter`, 0 none): a regional
    /// object's lattice read the first time by the bricks its design and its volume have.
    pub fn read_keys(&mut self, keys: &[u32], from: usize, to: usize, of: &dyn Fn(u32) -> u32, density: &[f64; 256], scale: f64) {
        for &key in &keys[from..to] {
            let c = of(key);
            if c != 0 {
                self.add_brick(key, c >> 8, (c & 255) as u8, density, scale);
            }
        }
    }

    /// The cells that rest on the cell under them as the lattice is now (`seats`, intact): solid both, the one under not bearing.
    pub fn seats(&self) -> Vec<u8> {
        let [nx, _, nz] = self.dims;
        let layer = nx * nz;
        let mut out = vec![0u8; self.fill.len()];
        for c in layer..self.fill.len() {
            let d = c - layer;
            if self.fill[c] >= SOLID_SHARE
                && self.fill[d] >= SOLID_SHARE
                && !(self.half_y[2 * d] >= BEARS_SHARE && self.half_y[2 * d + 1] >= BEARS_SHARE)
            {
                out[c] = 1;
            }
        }
        out
    }

    /// After a solve that gave `gives` (`needs`): the stress each cell that stood overloaded bore, Pa, rounded to `f32`.
    pub fn needs(&self, gives: &[usize]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.fill.len()];
        for &c in gives {
            if self.state[c] == 1 {
                out[c] = (self.load[c] / (f64::from(self.fill[c]) * CELL_AREA)) as f32;
            }
        }
        out
    }

    /// After a solve that gave `gives` (`frees`): the cells that did not hold.
    pub fn frees(&self, gives: &[usize]) -> Vec<u8> {
        let mut out = vec![0u8; self.fill.len()];
        for &c in gives {
            if self.state[c] == 0 {
                out[c] = 1;
            }
        }
        out
    }

    /// Calibrated on the lattice as it is (intact, as designed): `seats`, a solve on them alone, then `needs` and `frees` of what it
    /// gave (the oracle's calibration of a fresh lattice: no earlier `need` nor `free` in its solve).
    pub fn calibrate_intact(&mut self, rules: &StructureRules) {
        self.need = None;
        self.free = None;
        self.seat = Some(self.seats());
        let gives = self.solve(rules);
        self.need = Some(self.needs(&gives));
        self.free = Some(self.frees(&gives));
    }

    /// The cells that give way, lowest layer first, then by their place in the layer; `state`, `load` and `tipped` say what the
    /// others do. [`Self::steps`] driven to its end.
    pub fn solve(&mut self, rules: &StructureRules) -> Vec<usize> {
        let mut run = self.steps(usize::MAX);
        loop {
            if let Some(gives) = run.next(self, rules) {
                return gives;
            }
        }
    }

    /// The solve a layer at a time (`steps`): `budget` cells of its layers between two yields (0: a layer a yield), the oracle's
    /// passes counted alike, so that a world drives it over ticks as the oracle does. Not to be read again meanwhile.
    pub fn steps(&self, budget: usize) -> StructureSolve {
        let total = self.fill.len();
        let layer = self.dims[0] * self.dims[2];
        StructureSolve {
            phase: Phase::Start,
            step: 0,
            went: 0,
            budget: budget.max(1),
            out: Vec::new(),
            dist: vec![-1; total],
            root: vec![0; total],
            queue: vec![0; layer],
            part: vec![-1; total],
            tips: Vec::new(),
            sums: Vec::new(),
            boxes: Vec::new(),
            box_layer: Vec::new(),
            in_layer: Vec::new(),
            keep: None,
        }
    }

    /// The first `most` cells that gave way as what is broken at once (`wave`): a mask of the lattice, their count, the centre of
    /// their centres and the sphere around it (voxels; its radius by `Math.hypot`, as the oracle).
    pub fn build_wave(&self, failing: &[usize], most: usize) -> StructureWave {
        let count = failing.len().min(most);
        let mut cells = vec![0u8; self.fill.len()];
        let mut center = [0.0f64; 3];
        for &c in &failing[..count] {
            cells[c] = 1;
            let p = self.center_voxels(c);
            for a in 0..3 {
                center[a] += p[a] / (count as f64);
            }
        }
        let mut radius = 0.0f64;
        for &c in &failing[..count] {
            let p = self.center_voxels(c);
            radius = radius.max(js_hypot(&[p[0] - center[0], p[1] - center[1], p[2] - center[2]]));
        }
        StructureWave {
            mask: FractureMask { dims: self.dims, cells },
            count,
            center_voxels: center,
            radius_voxels: radius,
        }
    }
}

/// The chunks of 64 voxels of a lattice written since it was read (`latticeDirty`, a JavaScript `Set`): in the order they were first
/// added, each once; read and taken out from the front.
#[derive(Debug, Clone, Default)]
pub struct ChunkSet {
    order: VecDeque<u32>,
    member: FxHashSet<u32>,
}

impl ChunkSet {
    /// `chunk` added at the end, unless it is in already.
    pub fn insert(&mut self, chunk: u32) {
        if self.member.insert(chunk) {
            self.order.push_back(chunk);
        }
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    pub fn contains(&self, chunk: u32) -> bool {
        self.member.contains(&chunk)
    }

    fn front(&self) -> Option<u32> {
        self.order.front().copied()
    }

    fn pop_front(&mut self) {
        if let Some(c) = self.order.pop_front() {
            self.member.remove(&c);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Start,
    Stand,
    Held,
    LoadUp,
    LoadDown,
    Join,
    Tip,
    Keep,
    Gives,
    Done,
}

/// A solve under way ([`StructureNet::steps`], the oracle's `steps` generator): its passes, then the cells that give way. Each
/// [`Self::next`] goes on to the oracle's next yield: once `budget` cells of layers have been gone through since the last one.
#[derive(Debug, Clone)]
pub struct StructureSolve {
    phase: Phase,
    /// (the layers of the phase done, in its own direction)
    step: usize,
    went: usize,
    budget: usize,
    out: Vec<usize>,
    dist: Vec<i32>,
    root: Vec<usize>,
    queue: Vec<usize>,
    part: Vec<i32>,
    /// (by part: the layer where it tips, -1 none)
    tips: Vec<i32>,
    /// (by part: its mass and its moments over the layers done)
    sums: Vec<[f64; 3]>,
    /// (by part: its box of standing cells in the layer, and the layer it was set for)
    boxes: Vec<[usize; 4]>,
    box_layer: Vec<usize>,
    in_layer: Vec<usize>,
    keep: Option<Vec<u8>>,
}

impl StructureSolve {
    /// On to the next yield; the cells that give way once the solve is done (then `net`'s `state`, `load` and `tipped` are its).
    pub fn next(&mut self, net: &mut StructureNet, rules: &StructureRules) -> Option<Vec<usize>> {
        let [nx, ny, nz] = net.dims;
        let layer = nx * nz;
        loop {
            let steps = match self.phase {
                Phase::Start => 0,
                Phase::Held => ny.saturating_sub(1),
                Phase::Keep => usize::from(self.keep.is_some()),
                Phase::Done => return Some(std::mem::take(&mut self.out)),
                _ => ny,
            };
            if self.step >= steps {
                self.enter_next(net, rules);
                continue;
            }
            let step = self.step;
            self.step += 1;
            let cost = match self.phase {
                Phase::Stand => self.stand(net, rules, step),
                Phase::Held => self.held(net, rules, ny - 2 - step),
                Phase::LoadUp => self.load_up(net, step),
                Phase::LoadDown => self.load_down(net, ny - 1 - step),
                Phase::Join => self.join_layer(net, step),
                Phase::Tip => self.tip(net, rules, ny - 1 - step),
                Phase::Keep => self.flood(net, rules),
                Phase::Gives => self.gives(net, rules, step),
                Phase::Start | Phase::Done => unreachable!(),
            };
            debug_assert!(cost == layer || self.phase == Phase::Keep);
            self.went += cost;
            if self.went >= self.budget {
                self.went = 0;
                return None;
            }
        }
    }

    /// The work between two phases (none of it counted).
    fn enter_next(&mut self, net: &mut StructureNet, rules: &StructureRules) {
        self.step = 0;
        self.phase = match self.phase {
            Phase::Start => {
                net.state.fill(0);
                Phase::Stand
            }
            Phase::Stand => Phase::Held,
            Phase::Held => Phase::LoadUp,
            Phase::LoadUp => Phase::LoadDown,
            Phase::LoadDown => {
                for (c, p) in self.part.iter_mut().enumerate() {
                    *p = if net.state[c] != 0 { c as i32 } else { -1 };
                }
                Phase::Join
            }
            Phase::Join => {
                let total = net.fill.len();
                self.tips = vec![-1; total];
                self.sums = vec![[0.0; 3]; total];
                self.boxes = vec![[0; 4]; total];
                self.box_layer = vec![usize::MAX; total];
                Phase::Tip
            }
            Phase::Tip => {
                let tip = self.tips.iter().copied().filter(|&t| t >= 0).min();
                net.tipped = tip.map(|t| t as usize);
                self.keep = (net.free.is_some() || rules.rests).then(|| vec![0u8; net.fill.len()]);
                Phase::Keep
            }
            Phase::Keep => Phase::Gives,
            Phase::Gives | Phase::Done => Phase::Done,
        };
    }

    fn find(part: &mut [i32], mut c: usize) -> usize {
        while part[c] != c as i32 {
            part[c] = part[part[c] as usize];
            c = part[c] as usize;
        }
        c
    }

    /// What stands and what hangs in layer `j`: standing cells, then breadth first within `span` cells of their matter.
    fn stand(&mut self, net: &mut StructureNet, rules: &StructureRules, j: usize) -> usize {
        let [nx, _, nz] = net.dims;
        let layer = nx * nz;
        let base = layer * j;
        let (mut head, mut tail) = (0usize, 0usize);
        for c in base..base + layer {
            self.dist[c] = -1;
            if net.fill[c] < SOLID_SHARE {
                continue;
            }
            if j == 0
                || (net.state[c - layer] != 0
                    && (net.bears(c - layer)
                        || net.seat.as_ref().is_some_and(|s| s[c] != 0)
                        || (rules.rests && rules.strength[net.matter[c] as usize] == f64::INFINITY)))
            {
                net.state[c] = 1;
                self.dist[c] = 0;
                self.root[c] = c;
                self.queue[tail] = c;
                tail += 1;
            }
        }
        while head < tail {
            let c = self.queue[head];
            head += 1;
            let i = (c - base) % nx;
            let k = (c - base) / nx;
            for f in 0..4 {
                let edge = match f {
                    0 => i == 0,
                    1 => i == nx - 1,
                    2 => k == 0,
                    _ => k == nz - 1,
                };
                if edge {
                    continue;
                }
                let d = match f {
                    0 => c - 1,
                    1 => c + 1,
                    2 => c - nx,
                    _ => c + nx,
                };
                if self.dist[d] >= 0 || net.fill[d] < SOLID_SHARE || self.dist[c] + 1 > rules.span[net.matter[d] as usize] {
                    continue;
                }
                let linked = match f {
                    0 => net.across_x(d, c),
                    1 => net.across_x(c, d),
                    2 => net.across_z(d, c),
                    _ => net.across_z(c, d),
                };
                if !linked {
                    continue;
                }
                self.dist[d] = self.dist[c] + 1;
                self.root[d] = self.root[c];
                net.state[d] = 2;
                self.queue[tail] = d;
                tail += 1;
            }
        }
        layer
    }

    /// What is held from above in layer `j` (from the top down): under a cell that holds, `span` cells under one not so held at most.
    fn held(&mut self, net: &mut StructureNet, rules: &StructureRules, j: usize) -> usize {
        let layer = net.dims[0] * net.dims[2];
        let base = layer * j;
        for c in base..base + layer {
            if net.fill[c] < SOLID_SHARE || net.state[c] != 0 || net.state[c + layer] == 0 {
                continue;
            }
            let drop = (if net.state[c + layer] == 3 { self.dist[c + layer] } else { 0 }) + 1;
            if drop <= rules.span[net.matter[c] as usize] {
                net.state[c] = 3;
                self.dist[c] = drop;
            }
        }
        layer
    }

    /// Own weights, and what is held from above given to the cell over it (layer `j`, from the lowest up).
    fn load_up(&mut self, net: &mut StructureNet, j: usize) -> usize {
        let [nx, ny, nz] = net.dims;
        let layer = nx * nz;
        let base = layer * j;
        if j == 0 {
            for c in 0..layer {
                net.load[c] = if net.state[c] != 0 { net.mass[c] * GRAVITY } else { 0.0 };
            }
        }
        if j + 1 < ny {
            for c in base + layer..base + 2 * layer {
                net.load[c] = if net.state[c] != 0 { net.mass[c] * GRAVITY } else { 0.0 };
            }
            for c in base..base + layer {
                if net.state[c] == 3 {
                    net.load[c + layer] += net.load[c];
                }
            }
        }
        layer
    }

    /// What hangs to its root, what stands to the cell under it (layer `j`, from the top down).
    fn load_down(&mut self, net: &mut StructureNet, j: usize) -> usize {
        let layer = net.dims[0] * net.dims[2];
        let base = layer * j;
        for c in base..base + layer {
            if net.state[c] == 2 {
                let r = self.root[c];
                net.load[r] += net.load[c];
            }
        }
        if j > 0 {
            for c in base..base + layer {
                if net.state[c] == 1 {
                    net.load[c - layer] += net.load[c];
                }
            }
        }
        layer
    }

    /// The parts of what holds (cells joined by their faces), layer `j`'s joins.
    fn join_layer(&mut self, net: &StructureNet, j: usize) -> usize {
        let [nx, ny, nz] = net.dims;
        let layer = nx * nz;
        let base = layer * j;
        let part = &mut self.part;
        let mut join = |a: usize, b: usize| {
            let (ra, rb) = (Self::find(part, a), Self::find(part, b));
            if ra != rb {
                part[ra.max(rb)] = ra.min(rb) as i32;
            }
        };
        for c in base..base + layer {
            if net.state[c] == 0 {
                continue;
            }
            let i = (c - base) % nx;
            if i + 1 < nx && net.state[c + 1] != 0 && net.across_x(c, c + 1) {
                join(c, c + 1);
            }
            if c - base + nx < layer && net.state[c + nx] != 0 && net.across_z(c, c + nx) {
                join(c, c + nx);
            }
            if j + 1 < ny && net.state[c + layer] != 0 && net.across_y(c, c + layer) {
                join(c, c + layer);
            }
        }
        layer
    }

    /// What tips at layer `j` (from the top down): each part's centre of mass above the layer against the box of its standing cells
    /// there that bear; then the layer's cells added to their parts' sums.
    fn tip(&mut self, net: &StructureNet, rules: &StructureRules, j: usize) -> usize {
        let nx = net.dims[0];
        let layer = nx * net.dims[2];
        let base = layer * j;
        if !rules.no_tip {
            self.in_layer.clear();
            for c in base..base + layer {
                if net.state[c] != 1 || !net.bears(c) {
                    continue;
                }
                let r = Self::find(&mut self.part, c);
                let (i, k) = ((c - base) % nx, (c - base) / nx);
                if self.box_layer[r] != j {
                    self.box_layer[r] = j;
                    self.boxes[r] = [i, i + 1, k, k + 1];
                    self.in_layer.push(r);
                } else {
                    let b = &mut self.boxes[r];
                    b[0] = b[0].min(i);
                    b[1] = b[1].max(i + 1);
                    b[2] = b[2].min(k);
                    b[3] = b[3].max(k + 1);
                }
            }
            for &r in &self.in_layer {
                let s = self.sums[r];
                // (a part with no mass above: none)
                if !(s[0] > 0.0) {
                    continue;
                }
                let (x, z) = (s[1] / s[0], s[2] / s[0]);
                let b = self.boxes[r];
                if x < b[0] as f64 || x > b[1] as f64 || z < b[2] as f64 || z > b[3] as f64 {
                    self.tips[r] = j as i32;
                }
            }
        }
        for c in base..base + layer {
            if net.state[c] == 0 {
                continue;
            }
            let r = Self::find(&mut self.part, c);
            let (i, k) = ((c - base) % nx, (c - base) / nx);
            let s = &mut self.sums[r];
            s[0] += net.mass[c];
            s[1] += net.mass[c] * (i as f64 + 0.5);
            s[2] += net.mass[c] * (k as f64 + 0.5);
        }
        layer
    }

    /// What does not hold but is kept: a cell of a matter that never gives way (`rests`) or that did not hold intact (`free`),
    /// touching by its faces, by cells kept, one that holds.
    fn flood(&mut self, net: &StructureNet, rules: &StructureRules) -> usize {
        let [nx, ny, nz] = net.dims;
        let layer = nx * nz;
        let cells = net.fill.len();
        let Some(keep) = self.keep.as_mut() else { return 0 };
        let keeps = |d: usize, keep: &[u8]| {
            keep[d] == 0
                && net.state[d] == 0
                && net.fill[d] >= SOLID_SHARE
                && (net.free.as_ref().is_some_and(|f| f[d] != 0)
                    || (rules.rests && rules.strength[net.matter[d] as usize] == f64::INFINITY))
        };
        let mut flood: Vec<usize> = Vec::new();
        let from = |c: usize, keep: &mut [u8], flood: &mut Vec<usize>| {
            let r = c % layer;
            let (i, k, j) = (r % nx, r / nx, c / layer);
            for (ok, d) in [
                (i > 0, c.wrapping_sub(1)),
                (i + 1 < nx, c + 1),
                (k > 0, c.wrapping_sub(nx)),
                (k + 1 < nz, c + nx),
                (j > 0, c.wrapping_sub(layer)),
                (j + 1 < ny, c + layer),
            ] {
                if ok && keeps(d, keep) {
                    keep[d] = 1;
                    flood.push(d);
                }
            }
        };
        for c in 0..cells {
            if net.state[c] != 0 {
                from(c, keep, &mut flood);
            }
        }
        let mut head = 0;
        while head < flood.len() {
            let c = flood[head];
            head += 1;
            from(c, keep, &mut flood);
        }
        cells
    }

    /// What gives way in layer `j`: what does not hold and is not kept, what stands overloaded or tipped.
    fn gives(&mut self, net: &StructureNet, rules: &StructureRules, j: usize) -> usize {
        let layer = net.dims[0] * net.dims[2];
        let base = layer * j;
        for c in base..base + layer {
            if net.fill[c] >= SOLID_SHARE && net.state[c] == 0 {
                if self.keep.as_ref().is_none_or(|k| k[c] == 0) {
                    self.out.push(c);
                }
            } else if net.state[c] == 1 {
                let tipped = self.tips[Self::find(&mut self.part, c)] == j as i32;
                let need = net.need.as_ref().map_or(0.0, |n| f64::from(n[c]) * rules.margin);
                let limit = rules.strength[net.matter[c] as usize].max(need);
                if tipped || net.load[c] > limit * f64::from(net.fill[c]) * CELL_AREA {
                    self.out.push(c);
                }
            }
        }
        layer
    }
}

impl StructureNet {
    #[inline]
    fn bears(&self, c: usize) -> bool {
        self.half_y[2 * c] >= BEARS_SHARE && self.half_y[2 * c + 1] >= BEARS_SHARE
    }

    // (matter on both sides of the face between c and its neighbour d along x, along z, or the cell over it)
    #[inline]
    fn across_x(&self, c: usize, d: usize) -> bool {
        self.half_x[2 * c + 1] >= SOLID_SHARE && self.half_x[2 * d] >= SOLID_SHARE
    }

    #[inline]
    fn across_z(&self, c: usize, d: usize) -> bool {
        self.half_z[2 * c + 1] >= SOLID_SHARE && self.half_z[2 * d] >= SOLID_SHARE
    }

    #[inline]
    fn across_y(&self, c: usize, d: usize) -> bool {
        self.half_y[2 * c + 1] >= SOLID_SHARE && self.half_y[2 * d] >= SOLID_SHARE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tp_math::IVec3;

    #[test]
    fn structure_net_holds_intact_building_and_fails_when_sapped_or_notched() {
        let palette = Palette::new();
        let brick = palette.material_index("brick").unwrap();
        let rules = StructureRules::from_palette(&palette);

        // 2x4x2 cell (64x128x64 voxels) masonry tower.
        let mut vol = SparseVolume::new(IVec3::new(64, 128, 64));
        for bz in 0..4u32 {
            for by in 0..8u32 {
                for bx in 0..4u32 {
                    vol.set_uniform(BrickKey::new(bx, by, bz), brick);
                }
            }
        }
        let mut net = StructureNet::new([64, 128, 64]);
        net.read_volume(&vol, &rules.density, 1.0);
        let intact_fails = net.solve(&rules);
        assert!(intact_fails.is_empty(), "intact tower should stand");

        // Sap the entire ground layer (by = 0..2).
        for bz in 0..4u32 {
            for by in 0..2u32 {
                for bx in 0..4u32 {
                    vol.uniform.remove(&BrickKey::new(bx, by, bz));
                }
            }
        }
        net.read_volume(&vol, &rules.density, 1.0);
        let sapped_fails = net.solve(&rules);
        assert!(!sapped_fails.is_empty(), "sapped tower must fail");

        // Tall overhanging L-chimney tips when its CoM leaves its base support box.
        let mut chim = SparseVolume::new(IVec3::new(128, 128, 32));
        // Narrow 1-cell base (bx=0..2, by=0..8) + heavy 3-cell upper overhang (bx=2..8, by=4..8).
        for bz in 0..2u32 {
            for by in 0..8u32 {
                for bx in 0..2u32 {
                    chim.set_uniform(BrickKey::new(bx, by, bz), brick);
                }
            }
            for by in 4..8u32 {
                for bx in 2..8u32 {
                    chim.set_uniform(BrickKey::new(bx, by, bz), brick);
                }
            }
        }
        let mut cnet = StructureNet::new([128, 128, 32]);
        cnet.read_volume(&chim, &rules.density, 1.0);
        let tip_fails = cnet.solve(&rules);
        assert!(cnet.tipped.is_some() && !tip_fails.is_empty(), "overhanging chimney must tip");
    }
}
