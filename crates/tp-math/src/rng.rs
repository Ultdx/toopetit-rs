//! Deterministic PRNGs and integer hashes with bit-exact parity against
//! the TypeScript reference engine (`test-voxel-engine`).

/// Deterministic Mulberry32 PRNG matching `src/engine/math.ts:random`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mulberry32 {
    state: u32,
}

impl Mulberry32 {
    #[inline]
    pub const fn new(seed: i32) -> Self {
        Self { state: seed as u32 }
    }

    #[inline]
    pub const fn from_u32(seed: u32) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut t = (self.state ^ (self.state >> 15)).wrapping_mul(1 | self.state);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t));
        t ^ (t >> 14)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u32() as f64) / 4_294_967_296.0
    }
}

/// First draw of `Mulberry32` without constructing the generator, matching `math.ts:firstRandom`.
#[inline]
pub fn first_random(seed: i32) -> f64 {
    let s = (seed as u32).wrapping_add(0x6d2b_79f5);
    let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
    t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t));
    ((t ^ (t >> 14)) as f64) / 4_294_967_296.0
}

/// Deterministic Xorshift32 PRNG matching `StepContext.random` in `step-rules.ts`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Xorshift32 {
    state: u32,
}

impl Xorshift32 {
    #[inline]
    pub const fn new(world_seed: i32) -> Self {
        let s = (world_seed as u32) ^ 0x9e37_79b9;
        Self {
            state: if s == 0 { 1 } else { s },
        }
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u32() as f64) / 4_294_967_296.0
    }
}

/// 2D integer lattice hash in `[0, 1)`, bit-exact with `procedural.ts:valueNoise` / `structureHash`.
#[inline]
pub fn hash2_f64(x: i32, z: i32, seed: i32) -> f64 {
    let mut h = x
        .wrapping_mul(374_761_393)
        .wrapping_add(z.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(2_147_483_647));
    h = (h ^ ((h as u32) >> 13) as i32).wrapping_mul(1_274_126_177);
    let u = (h as u32) ^ ((h as u32) >> 16);
    (u as f64) / 4_294_967_296.0
}

/// 3D integer lattice hash in `[0, 1)`, bit-exact with `procedural.ts:valueNoise3`.
#[inline]
pub fn hash3_f64(x: i32, y: i32, z: i32, seed: i32) -> f64 {
    let mut h = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(1_442_695_041))
        .wrapping_add(z.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(2_147_483_647));
    h = (h ^ ((h as u32) >> 13) as i32).wrapping_mul(1_274_126_177);
    let u = (h as u32) ^ ((h as u32) >> 16);
    (u as f64) / 4_294_967_296.0
}

/// 2D column + seed integer hash matching `procedural.ts:ruleHash` and WGSL `terrain_gen`.
#[inline]
pub const fn rule_hash(x: i32, z: i32, seed: i32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x9e37_79b1)
        ^ (z as u32).wrapping_mul(0x85eb_ca77)
        ^ (seed as u32).wrapping_mul(0xc2b2_ae3d);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}

/// 3D cell + level integer hash matching `brick-tree.ts:coverHash`.
#[inline]
pub const fn cover_hash(x: i32, y: i32, z: i32, k: i32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f)
        ^ (k.wrapping_add(1) as u32).wrapping_mul(0x9e37_79b1);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}

/// Scatter instance coverage threshold in `0..=254`, bit-exact with `terrain.ts:instanceThreshold`.
#[inline]
pub const fn instance_threshold(rule: i32, cx: i32, cz: i32, i: i32) -> u8 {
    let mut h = (rule.wrapping_add(1) as u32).wrapping_mul(0x8da6_b343)
        ^ (cx as u32).wrapping_mul(0xd816_3841)
        ^ (cz as u32).wrapping_mul(0xcb1a_b31f)
        ^ (i.wrapping_add(1) as u32).wrapping_mul(0x9e37_79b1);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    ((h ^ (h >> 15)) % 255) as u8
}
