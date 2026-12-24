//! Palette-compressed GPU brick atlas (`planner.ts:UnitAllocator` & `stage` parity).
//!
//! Each brick row holds a `16³` voxel brick packed into `1`, `2`, or `8` units of `128` `u32` words
//! (`512` B/unit) inside a growable storage buffer (`atlas`), addressed by a `256 × N` `Rgba32Uint`
//! `subblocks` lookup texture. Companion 2D texture arrays (`treeNormals`, `treeSurface`, `treeAo`)
//! store per-`2³`-block octahedral normals, smooth surface planes, and 4-bit contact occlusion /
//! coverage using `ATLAS_HEIGHT = 2048` (`ROW_BITS = 11`, `ROW_MASK = 2047`), matching every
//! extracted WGSL shader in `shaders/`.

use rustc_hash::{FxHashMap, FxHashSet};
use tp_voxel::BRICK_CELLS;

/// Rows per 2D array layer (`1 << ROW_BITS`, exact match with `ROW_BITS = 11u` in `shaders/*.wgsl`).
pub const ROW_BITS: u32 = 11;
pub const ATLAS_HEIGHT: u32 = 1 << ROW_BITS; // 2048
pub const ROW_MASK: u32 = ATLAS_HEIGHT - 1;  // 2047

/// Initial layers allocated (`32 × 2048 = 65,536` bricks, avoiding mid-flight `grow_layers`
/// reallocation stalls across typical `30k–45k` brick outdoor terrain scenes).
pub const INITIAL_ATLAS_LAYERS: u32 = 32;
/// Maximum layers allocated (`192 × 2048 = 393,216` bricks: the oracle's `ATLAS_MOST`, raised from 262,144 in its session 67, a
/// mountain at 2 pixels a cell wanting ~245,000 nodes at rest and more behind a moving eye; within WebGPU's 256 layers).
pub const MAX_ATLAS_LAYERS: u32 = 192;

/// Words per storage unit (`128` `u32` = `512` bytes).
pub const UNIT_WORDS: usize = 128;
pub const UNIT_BYTES: usize = UNIT_WORDS * 4;
pub const SUBBLOCKS_WIDTH: u32 = 256;

/// Brick storage format in the palette-compressed atlas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BrickFormat {
    /// Number of 512-byte units (`1` = 1-bit, `2` = 2-bit, `8` = 8-bit).
    pub size: usize,
    /// Packed 4-byte brick palette (`m0 | (m1 << 8) | (m2 << 16) | (m3 << 24)`).
    pub palette: u32,
    /// Up to 4 distinct material entries when `size < 8`.
    pub seen: [u8; 4],
    pub seen_len: usize,
}

impl BrickFormat {
    /// Format tag stored in `subblocks.z & 3`: `0` = 8-bit, `1` = 2-bit, `2` = 1-bit.
    #[inline]
    pub const fn tag(&self) -> u32 {
        match self.size {
            8 => 0,
            2 => 1,
            _ => 2,
        }
    }
}

/// The low bit of each byte of a word.
const LOW: u64 = 0x0101_0101_0101_0101;

/// Which of eight cells are matter `m`: a bit each, the first cell's the lowest.
#[inline]
fn cells_of(word: u64, m: u8) -> u32 {
    let other = word ^ (LOW * u64::from(m));
    // (the high bit of each byte that is 0, no other's: nothing carries from one to the next)
    let zero = !(((other & (LOW * 0x7f)) + LOW * 0x7f) | other | (LOW * 0x7f));
    ((zero >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u32
}

/// The 16 low bits of `x`, one in two.
#[inline]
fn one_in_two(mut x: u32) -> u32 {
    x = (x | x << 8) & 0x00ff_00ff;
    x = (x | x << 4) & 0x0f0f_0f0f;
    x = (x | x << 2) & 0x3333_3333;
    (x | x << 1) & 0x5555_5555
}

/// Inspect a `16³` brick and determine whether it fits in 1-bit (<= 2 materials),
/// 2-bit (<= 4 materials), or 8-bit (> 4 materials) palette-compressed storage.
pub fn brick_format(cells: &[u8; BRICK_CELLS]) -> BrickFormat {
    let mut seen = [0u8; 4];
    let mut seen_len = 0usize;
    // (eight cells at a time: most hold nothing the brick has not shown already)
    for eight in cells.as_chunks::<8>().0 {
        let word = u64::from_le_bytes(*eight);
        let mut left = seen[..seen_len].iter().fold(0xff, |left, &m| left & !cells_of(word, m));
        while left != 0 {
            let m = eight[left.trailing_zeros() as usize];
            left &= !cells_of(word, m);
            if seen_len >= 4 {
                return BrickFormat {
                    size: 8,
                    palette: 0,
                    seen: [0; 4],
                    seen_len: 0,
                };
            }
            seen[seen_len] = m;
            seen_len += 1;
        }
    }
    let mut palette = 0u32;
    for (k, &m) in seen[..seen_len].iter().enumerate() {
        palette |= (m as u32) << (8 * k);
    }
    BrickFormat {
        size: if seen_len <= 2 { 1 } else { 2 },
        palette,
        seen,
        seen_len,
    }
}

/// Decode the GPU terrain generator's summary palette word (`known[2]`) into a [`BrickFormat`].
pub fn known_format(word: u32) -> BrickFormat {
    if word == 0xffff_ffff {
        return BrickFormat {
            size: 8,
            palette: 0,
            seen: [0; 4],
            seen_len: 0,
        };
    }
    let mut seen = [0u8; 4];
    let mut seen_len = 0usize;
    for k in 0..4 {
        let m = ((word >> (8 * k)) & 255) as u8;
        if seen_len == 0 || m != seen[seen_len - 1] {
            seen[seen_len] = m;
            seen_len += 1;
        }
    }
    let mut palette = 0u32;
    for (k, &m) in seen[..seen_len].iter().enumerate() {
        palette |= (m as u32) << (8 * k);
    }
    BrickFormat {
        size: if seen_len <= 2 { 1 } else { 2 },
        palette,
        seen,
        seen_len,
    }
}

/// Pack a `16³` brick into `fmt.size * UNIT_WORDS` `u32` words (`1` = 1-bit, `2` = 2-bit).
pub fn pack_brick_words(cells: &[u8; BRICK_CELLS], fmt: &BrickFormat) -> Vec<u32> {
    let of = |eight: &[u8; 8], k: usize| if k < fmt.seen_len { cells_of(u64::from_le_bytes(*eight), fmt.seen[k]) } else { 0 };
    let mut out = Vec::with_capacity(fmt.size * UNIT_WORDS);
    if fmt.size == 1 {
        for row in cells.as_chunks::<32>().0 {
            out.push(row.as_chunks::<8>().0.iter().enumerate().fold(0, |w, (i, eight)| w | of(eight, 1) << (8 * i)));
        }
    } else {
        for row in cells.as_chunks::<16>().0 {
            let (mut low, mut high) = (0, 0);
            for (i, eight) in row.as_chunks::<8>().0.iter().enumerate() {
                let (one, two, three) = (of(eight, 1), of(eight, 2), of(eight, 3));
                low |= (one | three) << (8 * i);
                high |= (two | three) << (8 * i);
            }
            out.push(one_in_two(low) | one_in_two(high) << 1);
        }
        // (a format of eight units holds whole cells: nothing of it is packed)
        out.resize(fmt.size * UNIT_WORDS, 0);
    }
    out
}

/// Page-based allocator for 512-byte atlas units (`planner.ts:UnitAllocator` parity).
///
/// Pages are 8 units (`4 KB`). Each page is either whole (8-bit brick) or split into
/// 1-unit or 2-unit slots; freed pages coalesce automatically when their bitmask clears.
pub struct UnitAllocator {
    capacity: usize,
    used: usize,
    free_pages: Vec<usize>,
    lists: [Vec<usize>; 3], // index 1 -> 1-unit, index 2 -> 2-unit
    kind: Vec<u8>,
    mask: Vec<u8>,
}

impl UnitAllocator {
    pub fn new(units: usize) -> Self {
        let mut alloc = Self {
            capacity: 0,
            used: 0,
            free_pages: Vec::new(),
            lists: [Vec::new(), Vec::new(), Vec::new()],
            kind: Vec::new(),
            mask: Vec::new(),
        };
        alloc.grow(units);
        alloc
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn used_units(&self) -> usize {
        self.used
    }

    /// Whole pages available for a worst-case brick, including unallocated
    /// growth. Holes on partial pages cannot hold an eight-unit brick.
    fn pages_left(&self, max_bytes: u64) -> usize {
        let pages = (max_bytes / (8 * UNIT_BYTES) as u64) as usize;
        self.free_pages.len() + pages.saturating_sub(self.capacity / 8)
    }

    pub fn grow(&mut self, units: usize) {
        let units = units.div_ceil(8) * 8;
        let pages = self.capacity / 8;
        let added = units / 8;
        self.kind.resize(pages + added, 0);
        self.mask.resize(pages + added, 0);
        for p in (pages..pages + added).rev() {
            self.free_pages.push(p);
        }
        self.capacity += units;
    }

    pub fn alloc(&mut self, size: usize) -> Option<usize> {
        if size == 8 {
            let p = self.free_pages.pop()?;
            self.kind[p] = 8;
            self.mask[p] = 255;
            self.used += 8;
            return Some(p * 8);
        }
        let bits: u8 = if size == 1 { 1 } else { 3 };
        let list = &mut self.lists[size];
        while let Some(u) = list.pop() {
            let p = u >> 3;
            let b = bits << (u & 7);
            if self.kind[p] as usize == size && (self.mask[p] & b) == 0 {
                self.mask[p] |= b;
                self.used += size;
                return Some(u);
            }
        }
        let p = self.free_pages.pop()?;
        self.kind[p] = size as u8;
        self.mask[p] = bits;
        let mut u = 8 - size;
        while u >= size {
            self.lists[size].push(p * 8 + u);
            u -= size;
        }
        self.used += size;
        Some(p * 8)
    }

    pub fn free(&mut self, u: usize, size: usize) {
        self.used = self.used.saturating_sub(size);
        let p = u >> 3;
        if size == 8 {
            self.kind[p] = 0;
            self.mask[p] = 0;
            self.free_pages.push(p);
            return;
        }
        let bits: u8 = if size == 1 { 1 } else { 3 };
        self.mask[p] &= !(bits << (u & 7));
        if self.mask[p] == 0 {
            self.kind[p] = 0;
            self.free_pages.push(p);
        } else {
            self.lists[size].push(u);
        }
    }
}

/// The atlas's free rows, one bit each (set: free), handed out in address order from the last one taken (next fit): the bricks a
/// frame adds sit side by side and go up in a few copies ([`BrickAtlas::flush`]). Taken from a stack, they were the rows freed in
/// the frames before, scattered over the atlas: a walk's 300 new bricks a frame came in 170 runs (250 after 1,000 frames), 700
/// copies; in address order, 85 runs and 420 copies, the flush a third shorter. Near a full atlas the free rows are single holes
/// again, and the runs as short (passing over the holes of fewer than 8 rows made them no longer).
struct RowAllocator {
    free: Vec<u64>,
    count: usize,
    rows: usize,
    /// Where the next search starts: the row after the last one taken.
    cursor: usize,
}

impl RowAllocator {
    fn new(rows: usize) -> Self {
        let mut a = Self { free: Vec::new(), count: 0, rows: 0, cursor: 0 };
        a.grow(rows);
        a.cursor = 0;
        a
    }

    /// Rows `rows..` added, free, the next taken from the first of them.
    fn grow(&mut self, rows: usize) {
        self.free.resize(rows.div_ceil(64), 0);
        for r in self.rows..rows {
            self.free[r >> 6] |= 1 << (r & 63);
        }
        self.count += rows.saturating_sub(self.rows);
        self.cursor = self.rows;
        self.rows = rows;
    }

    /// All rows free again, taken from the first.
    fn clear(&mut self) {
        let rows = self.rows;
        (self.free, self.count, self.rows) = (Vec::new(), 0, 0);
        self.grow(rows);
        self.cursor = 0;
    }

    #[inline]
    fn is_free(&self, r: usize) -> bool {
        r < self.rows && self.free[r >> 6] & (1 << (r & 63)) != 0
    }

    /// The first free row of `from..to`.
    fn next_free(&self, from: usize, to: usize) -> Option<usize> {
        let mut w = from >> 6;
        let mut bits = self.free.get(w)? & (!0u64 << (from & 63));
        loop {
            if bits != 0 {
                let r = (w << 6) + bits.trailing_zeros() as usize;
                return (r < to).then_some(r);
            }
            w += 1;
            if w << 6 >= to {
                return None;
            }
            bits = self.free[w];
        }
    }

    fn take(&mut self) -> Option<u32> {
        if self.count == 0 {
            return None;
        }
        let start = if self.cursor < self.rows { self.cursor } else { 0 };
        let r = self.next_free(start, self.rows).or_else(|| self.next_free(0, start))?;
        self.free[r >> 6] &= !(1 << (r & 63));
        self.count -= 1;
        self.cursor = r + 1;
        Some(r as u32)
    }

    /// `row` free again (a row given back twice counted once).
    fn give(&mut self, row: u32) {
        let r = row as usize;
        if r >= self.rows || self.is_free(r) {
            return;
        }
        self.free[r >> 6] |= 1 << (r & 63);
        self.count += 1;
    }
}

/// A resident edit can reuse the normal texture, but must still invalidate its fitted planes and AO.
enum NormalRow {
    Keep,
    Write(Option<Vec<u8>>),
}

/// GPU brick atlas + companion normal/surface/AO 2D texture arrays.
pub struct BrickAtlas {
    pub atlas_buf: wgpu::Buffer,
    pub subblocks_tex: wgpu::Texture,
    pub tree_normals_tex: wgpu::Texture,
    pub tree_surface_tex: wgpu::Texture,
    pub tree_ao_tex: wgpu::Texture,
    pub light_bake_buf: wgpu::Buffer,

    layers: u32,
    /// The layers it may grow to (`MAX_ATLAS_LAYERS`; fewer in a test of a full atlas).
    pub most_layers: u32,
    /// The bound `limit` was last given (`RenderOptions::atlas_most`): given again, it changes nothing.
    pub bound: Option<[u32; 2]>,
    /// Soft residency target. Physical capacity remains valid for pending uploads.
    pub(crate) automatic: Option<[u32; 2]>,
    max_data_bytes: u64,
    rows: RowAllocator,
    row_unit: Vec<i32>,
    row_size: Vec<u8>,
    units: UnitAllocator,

    subblocks_cpu: Vec<u32>,
    dirty_subblock_rows: FxHashSet<u32>,
    dirty_bricks: FxHashMap<u32, Vec<u8>>,
    dirty_normals: FxHashMap<u32, NormalRow>,
    dirty_cover: FxHashMap<u32, [u8; 256]>,

    /// What [`Self::flush`] sends, gathered in one buffer and copied from there: `queue.write_texture` and `write_buffer` make a
    /// staging buffer of their own at every call (wgpu-core 29: a buffer created and mapped), and a brick took four or five of
    /// them (its cells, its normals, its surface, its cover), 2.5 to 7 ms a frame of a walk or of `big-city` for a few hundred bricks.
    upload_buf: Option<wgpu::Buffer>,
    upload_cpu: Vec<u8>,
    /// The most one upload holds before it is sent ([`UPLOAD_MOST`]; less in a test).
    upload_most: usize,

    /// Incremented whenever any GPU resource is reallocated (signals bind group rebuild).
    pub version: u64,
}

/// One copy out of the upload buffer ([`BrickAtlas::flush`]).
enum UploadCopy {
    /// Into the atlas's storage buffer at `dst` (bytes).
    Cells { src: u64, dst: u64, size: u64 },
    /// Rows of one of the atlas's textures (`z`: the array layer).
    Rows { tex: AtlasTexture, src: u64, bytes_per_row: u32, width: u32, y: u32, z: u32, rows: u32 },
}

#[derive(Clone, Copy)]
enum AtlasTexture {
    Subblocks,
    Normals,
    Surface,
    Cover,
}

/// The most one upload holds before it is sent and the buffer used again (bytes): a warm-up stages tens of thousands of bricks.
const UPLOAD_MOST: usize = 32 << 20;
/// The most bytes of cells one copy takes (a run of contiguous units is cut there).
const RUN_MOST: usize = 8 << 20;

/// The uploads of one [`BrickAtlas::flush`]: its bytes and the copies out of them, sent each time they fill [`UPLOAD_MOST`].
struct UploadBatch {
    bytes: Vec<u8>,
    copies: Vec<UploadCopy>,
}

impl UploadBatch {
    /// Room for `size` bytes (a multiple of 256), its offset in the upload: what was gathered sent first if it would not fit.
    fn room(&mut self, atlas: &mut BrickAtlas, device: &wgpu::Device, queue: &wgpu::Queue, size: usize) -> usize {
        let mut start = self.bytes.len().next_multiple_of(256);
        if start + size > atlas.upload_most && !self.copies.is_empty() {
            self.send(atlas, device, queue);
            start = 0;
        }
        self.bytes.resize(start + size, 0);
        start
    }

    /// The bytes written to the upload buffer, then copied where they go, in one submission of their own (before the frame's: a
    /// pass of this frame reads them, as it read what `write_texture` sent).
    fn send(&mut self, atlas: &mut BrickAtlas, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.copies.is_empty() {
            self.bytes.clear();
            return;
        }
        let need = self.bytes.len().next_multiple_of(256) as u64;
        self.bytes.resize(need as usize, 0);
        if atlas.upload_buf.as_ref().is_none_or(|b| b.size() < need) {
            atlas.upload_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tp-atlas-upload"),
                size: need.next_power_of_two().max(1 << 20),
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let upload = atlas.upload_buf.as_ref().unwrap();
        queue.write_buffer(upload, 0, &self.bytes);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tp-atlas-flush") });
        for c in self.copies.drain(..) {
            match c {
                UploadCopy::Cells { src, dst, size } => enc.copy_buffer_to_buffer(upload, src, &atlas.atlas_buf, dst, size),
                UploadCopy::Rows { tex, src, bytes_per_row, width, y, z, rows } => {
                    let texture = match tex {
                        AtlasTexture::Subblocks => &atlas.subblocks_tex,
                        AtlasTexture::Normals => &atlas.tree_normals_tex,
                        AtlasTexture::Surface => &atlas.tree_surface_tex,
                        AtlasTexture::Cover => &atlas.tree_ao_tex,
                    };
                    enc.copy_buffer_to_texture(
                        wgpu::TexelCopyBufferInfo {
                            buffer: upload,
                            layout: wgpu::TexelCopyBufferLayout { offset: src, bytes_per_row: Some(bytes_per_row), rows_per_image: Some(rows) },
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d { x: 0, y, z },
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d { width, height: rows, depth_or_array_layers: 1 },
                    );
                }
            }
        }
        queue.submit(Some(enc.finish()));
        self.bytes.clear();
    }
}

impl BrickAtlas {
    pub fn new(device: &wgpu::Device) -> Self {
        let layers = INITIAL_ATLAS_LAYERS;
        let total_rows = (ATLAS_HEIGHT * layers) as usize;
        let init_units = total_rows * 2;
        let max_data_bytes = device
            .limits()
            .max_storage_buffer_binding_size
            .min(device.limits().max_buffer_size);

        let atlas_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-atlas"),
            size: (init_units * UNIT_BYTES) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let sb_height = (total_rows as u32).div_ceil(SUBBLOCKS_WIDTH);
        let subblocks_tex = create_tex_2d(device, "tp-subblocks", SUBBLOCKS_WIDTH, sb_height, wgpu::TextureFormat::Rgba32Uint);
        let tree_normals_tex = create_tex_2d_array(device, "tp-tree-normals", 512, ATLAS_HEIGHT, layers, wgpu::TextureFormat::Rg8Uint);
        let tree_surface_tex = create_tex_2d_array(device, "tp-tree-surface", 512, ATLAS_HEIGHT, layers, wgpu::TextureFormat::R8Uint);
        let tree_ao_tex = create_tex_2d_array(device, "tp-tree-ao", 256, ATLAS_HEIGHT, layers, wgpu::TextureFormat::R8Uint);
        let light_bake_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-light-bake"),
            size: (total_rows * 1024) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mut dirty_subblock_rows = FxHashSet::default();
        for r in 0..sb_height {
            dirty_subblock_rows.insert(r);
        }

        Self {
            atlas_buf,
            subblocks_tex,
            tree_normals_tex,
            tree_surface_tex,
            tree_ao_tex,
            light_bake_buf,
            layers,
            most_layers: crate::video_memory::limits(&device.limits())[0].min(MAX_ATLAS_LAYERS),
            bound: None,
            automatic: None,
            max_data_bytes,
            rows: RowAllocator::new(total_rows),
            row_unit: vec![-1; total_rows],
            row_size: vec![0; total_rows],
            units: UnitAllocator::new(init_units),
            subblocks_cpu: vec![0u32; (sb_height * SUBBLOCKS_WIDTH * 4) as usize],
            dirty_subblock_rows,
            dirty_bricks: FxHashMap::default(),
            dirty_normals: FxHashMap::default(),
            dirty_cover: FxHashMap::default(),
            upload_buf: None,
            upload_cpu: Vec::new(),
            upload_most: UPLOAD_MOST,
            version: 1,
        }
    }

    #[inline]
    pub fn total_rows(&self) -> usize {
        (ATLAS_HEIGHT * self.layers) as usize
    }

    #[inline]
    pub fn used_rows(&self) -> usize {
        self.total_rows() - self.rows.count
    }

    #[inline]
    pub fn free_row_count(&self) -> usize {
        self.rows.count
    }

    #[inline]
    pub fn layers(&self) -> u32 {
        self.layers
    }

    #[inline]
    pub fn data_bytes(&self) -> usize {
        self.units.capacity() * UNIT_BYTES
    }

    /// Occupied and maximum cell bytes, separate from the allocation in `data_bytes`.
    pub(crate) fn cell_occupancy(&self) -> (usize, u64) {
        (self.units.used_units() * UNIT_BYTES, self.max_data_bytes)
    }

    pub(crate) fn pages_left(&self) -> usize {
        self.units.pages_left(self.max_data_bytes)
    }

    pub(crate) fn page_share(&self) -> f64 {
        let pages = self.max_data_bytes / (8 * UNIT_BYTES) as u64;
        self.pages_left() as f64 / pages.max(1) as f64
    }

    /// Fraction (`0.0..=1.0`) of remaining atlas headroom across both brick rows (`131,072` soft
    /// ceiling, matching oracle `ATLAS_MOST`) and compressed storage buffer bytes (`<= 512 MB`).
    /// Drives `RenderTreeLod::press` hysteresis tightening before the atlas can ever saturate.
    /// At most `layers` of 2048 bricks and `data_mb` MB of their cells (`RenderOptions::atlas_most`; `None`: `MAX_ATLAS_LAYERS` and all the
    /// device lets a buffer be). Never under what it holds already. Its textures follow its layers: 5.5 MB a layer, 1 GB at 192.
    pub fn limit(&mut self, layers: Option<u32>, data_mb: Option<u32>, device: &wgpu::Device) {
        let device_most = device.limits().max_storage_buffer_binding_size.min(device.limits().max_buffer_size);
        self.automatic = None;
        let ceiling = crate::video_memory::limits(&device.limits())[0].min(MAX_ATLAS_LAYERS);
        self.most_layers = layers.unwrap_or(ceiling).clamp(INITIAL_ATLAS_LAYERS, ceiling).max(self.layers);
        let held = (self.units.capacity() * UNIT_BYTES) as u64;
        self.max_data_bytes = data_mb.map_or(device_most, |mb| (u64::from(mb) << 20).min(device_most)).max(held);
    }

    /// Reduce admissions before growing again, without invalidating row IDs
    /// already held by the GPU, an edit, or an in-flight batch.
    pub(crate) fn limit_automatic(&mut self, goal: [u32; 2]) {
        self.automatic = Some(goal);
        self.most_layers = goal[0].max(self.layers);
        self.max_data_bytes = (u64::from(goal[1]) << 20).max(self.data_bytes() as u64);
    }

    /// The rows free and those the atlas can still grow.
    pub fn rows_room(&self) -> usize {
        ((ATLAS_HEIGHT * self.most_layers) as usize).saturating_sub(self.used_rows())
    }

    pub fn free_room_share(&self) -> f64 {
        // (the rows free and those the atlas can still grow, of all it may hold: the oracle's `press` argument, `(rows.length +
        // maxAtlasBricks - atlasLayers × atlasHeight) / maxAtlasBricks`; counted of 131,072 rows while the atlas held twice that, the
        // pressure was at its most from half full on, every cell drawn twice as large, and the atlas filled to its end all the same)
        // (and the bricks' data, of all the device lets it grow to: the oracle grows it to `maxStorageBufferBindingSize`; a soft
        // 512 MB of the 768 the device gave pressed the tree at seven eighths of its rows)
        let most_rows = (ATLAS_HEIGHT * self.most_layers) as usize;
        let soft_bytes = self.max_data_bytes as usize;
        let row_room = most_rows.saturating_sub(self.used_rows()) as f64 / most_rows as f64;
        let used_bytes = self.units.used_units() * UNIT_BYTES;
        let data_room = soft_bytes.saturating_sub(used_bytes) as f64 / soft_bytes.max(1) as f64;
        row_room.min(data_room)
    }

    /// Clear all allocated rows back to the free list (used on scene reset).
    pub fn clear(&mut self) {
        let total = self.total_rows();
        for r in 0..total {
            if self.row_size[r] > 0 {
                self.units.free(self.row_unit[r] as usize, self.row_size[r] as usize);
                self.row_size[r] = 0;
                self.row_unit[r] = -1;
            }
        }
        self.rows.clear();
        self.subblocks_cpu.fill(0);
        self.dirty_bricks.clear();
        self.dirty_normals.clear();
        self.dirty_cover.clear();
        let sb_h = (total as u32).div_ceil(SUBBLOCKS_WIDTH);
        for r in 0..sb_h {
            self.dirty_subblock_rows.insert(r);
        }
    }

    /// Allocate a brick row, growing atlas layers automatically if needed.
    pub fn alloc_row(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<u32> {
        if self.rows.count == 0 && self.layers < self.most_layers {
            self.grow_layers(device, queue);
        }
        self.rows.take()
    }

    /// Free a previously allocated brick row and recycle its storage units.
    pub fn release_row(&mut self, row: u32) {
        let r = row as usize;
        self.dirty_bricks.remove(&row);
        self.dirty_normals.remove(&row);
        self.dirty_cover.remove(&row);
        if r < self.row_size.len() && self.row_size[r] > 0 {
            self.units.free(self.row_unit[r] as usize, self.row_size[r] as usize);
            self.row_size[r] = 0;
            self.row_unit[r] = -1;
        }
        self.rows.give(row);
    }

    /// Stage a `16³` brick into `row`, optionally using precomputed GPU summary words & packed words.
    pub fn stage_brick(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        row: u32,
        cells: &[u8; BRICK_CELLS],
        known: Option<(&[u32], Option<&[u32]>)>,
    ) {
        let _ = self.try_stage_brick(device, queue, row, cells, known);
    }

    /// Preserve the old row on failure. A new row is not drawable until this succeeds.
    pub(crate) fn try_stage_brick(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        row: u32,
        cells: &[u8; BRICK_CELLS],
        known: Option<(&[u32], Option<&[u32]>)>,
    ) -> bool {
        let fmt = match known {
            Some((words, _)) if words.len() >= 3 => known_format(words[2]),
            _ => brick_format(cells),
        };
        let r = row as usize;
        if self.row_size[r] as usize != fmt.size {
            // (the new units found first, the old freed after: freed first, a data store that could not grow left the row
            // pointing at units another brick took, its cells drawn there)
            let u = loop {
                if let Some(u) = self.units.alloc(fmt.size) {
                    break u;
                }
                if !self.grow_data(device, queue) {
                    return false;
                }
            };
            if self.row_size[r] > 0 {
                self.units.free(self.row_unit[r] as usize, self.row_size[r] as usize);
            }
            self.row_unit[r] = u as i32;
            self.row_size[r] = fmt.size as u8;
        }

        let bytes: Vec<u8> = if fmt.size == 8 {
            cells.to_vec()
        } else if let Some((_, Some(packed))) = known {
            let need = fmt.size * UNIT_WORDS;
            if packed.len() >= need {
                bytemuck::cast_slice(&packed[..need]).to_vec()
            } else {
                let words = pack_brick_words(cells, &fmt);
                bytemuck::cast_slice(&words).to_vec()
            }
        } else {
            let words = pack_brick_words(cells, &fmt);
            bytemuck::cast_slice(&words).to_vec()
        };
        self.dirty_bricks.insert(row, bytes);

        let (lo, hi) = match known {
            Some((words, _)) if words.len() >= 2 => (words[0], words[1]),
            _ => {
                let m = tp_voxel::subblock_mask(cells);
                (m[0], m[1])
            }
        };
        let sb = r * 4;
        self.subblocks_cpu[sb] = lo;
        self.subblocks_cpu[sb + 1] = hi;
        self.subblocks_cpu[sb + 2] = ((self.row_unit[r] as u32) << 2) | fmt.tag();
        self.subblocks_cpu[sb + 3] = fmt.palette;
        self.dirty_subblock_rows.insert(row >> 8);
        true
    }

    /// Stage normals (`1024` B) and optional smooth surface bytes (`512` B after normals) for `row`.
    pub fn stage_normals(
        &mut self,
        row: u32,
        normals_and_surface: Option<&[u8]>,
        cover: Option<&[u8; 256]>,
    ) {
        self.dirty_normals
            .insert(row, NormalRow::Write(normals_and_surface.map(|s| s.to_vec())));
        if let Some(c) = cover {
            self.dirty_cover.insert(row, *c);
        } else {
            self.dirty_cover.remove(&row);
        }
    }

    pub(crate) fn retain_normals(&mut self, row: u32) {
        // A generator upload still pending is also a valid source, including an explicit clear.
        if let NormalRow::Write(Some(data)) = self.dirty_normals.entry(row).or_insert(NormalRow::Keep) {
            data.truncate(1024);
        }
        self.dirty_cover.remove(&row);
    }

    /// Upload all staged bricks, subblock masks, and normal/surface/AO rows to the GPU: gathered in one upload (sent again each
    /// time it fills 32 MB) and copied from there, contiguous rows and units in one copy.
    pub fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.dirty_bricks.is_empty() && self.dirty_subblock_rows.is_empty() && self.dirty_normals.is_empty() {
            return;
        }
        let dirty_bricks = std::mem::take(&mut self.dirty_bricks);
        let dirty_normals = std::mem::take(&mut self.dirty_normals);
        let mut batch = UploadBatch { bytes: std::mem::take(&mut self.upload_cpu), copies: Vec::new() };

        // 1. Brick cell data into the atlas storage buffer (contiguous units in one copy).
        if !dirty_bricks.is_empty() {
            let mut rows: Vec<u32> = dirty_bricks.keys().copied().filter(|&r| self.row_size[r as usize] > 0).collect();
            rows.sort_unstable_by_key(|&r| self.row_unit[r as usize]);
            let mut i = 0;
            while i < rows.len() {
                let first_unit = self.row_unit[rows[i] as usize] as usize;
                let mut end_unit = first_unit + self.row_size[rows[i] as usize] as usize;
                let mut j = i;
                while j + 1 < rows.len()
                    && self.row_unit[rows[j + 1] as usize] as usize == end_unit
                    && (end_unit - first_unit) * UNIT_BYTES < RUN_MOST
                {
                    j += 1;
                    end_unit += self.row_size[rows[j] as usize] as usize;
                }
                let size = (end_unit - first_unit) * UNIT_BYTES;
                let src = batch.room(self, device, queue, size);
                for &r in &rows[i..=j] {
                    let off = src + (self.row_unit[r as usize] as usize - first_unit) * UNIT_BYTES;
                    let bytes = &dirty_bricks[&r];
                    batch.bytes[off..off + bytes.len()].copy_from_slice(bytes);
                }
                batch.copies.push(UploadCopy::Cells { src: src as u64, dst: (first_unit * UNIT_BYTES) as u64, size: size as u64 });
                i = j + 1;
            }
        }

        // 2. Subblock mask rows (`256` texels × `16` bytes = `4096` bytes/row).
        if !self.dirty_subblock_rows.is_empty() {
            let mut sb_rows: Vec<u32> = self.dirty_subblock_rows.drain().collect();
            sb_rows.sort_unstable();
            let stride = (SUBBLOCKS_WIDTH as usize) * 16;
            let mut i = 0;
            while i < sb_rows.len() {
                let start = sb_rows[i];
                let mut j = i;
                while j + 1 < sb_rows.len() && sb_rows[j + 1] == sb_rows[j] + 1 && (j + 1 - i) * stride < RUN_MOST {
                    j += 1;
                }
                let count = (j - i + 1) as u32;
                let size = count as usize * stride;
                let src = batch.room(self, device, queue, size);
                let raw: &[u8] = bytemuck::cast_slice(&self.subblocks_cpu);
                let from = start as usize * stride;
                batch.bytes[src..src + size].copy_from_slice(&raw[from..from + size]);
                batch.copies.push(UploadCopy::Rows {
                    tex: AtlasTexture::Subblocks,
                    src: src as u64,
                    bytes_per_row: stride as u32,
                    width: SUBBLOCKS_WIDTH,
                    y: start,
                    z: 0,
                    rows: count,
                });
                i = j + 1;
            }
        }

        // 3. Normals (`Rg8Uint` 512×1 = 1024 B), smooth surface (`R8Uint` 512×1 = 512 B), and AO/coverage (`R8Uint` 256×1 = 256 B)
        //    of the staged rows, the rows that follow each other in a layer in one copy each.
        if !dirty_normals.is_empty() {
            let mut rows: Vec<u32> = dirty_normals.keys().copied().collect();
            rows.sort_unstable();
            let mut i = 0;
            while i < rows.len() {
                let mut j = i;
                let keep = matches!(dirty_normals[&rows[i]], NormalRow::Keep);
                while j + 1 < rows.len() && rows[j + 1] == rows[j] + 1 && (rows[j + 1] & ROW_MASK) != 0
                    && j + 1 - i < 4096 && matches!(dirty_normals[&rows[j + 1]], NormalRow::Keep) == keep
                {
                    j += 1;
                }
                let run = &rows[i..=j];
                let (y, z, n) = (run[0] & ROW_MASK, run[0] >> ROW_BITS, run.len());
                for (tex, row_bytes, width) in [(AtlasTexture::Normals, 1024, 512), (AtlasTexture::Surface, 512, 512), (AtlasTexture::Cover, 256, 256)] {
                    if keep && matches!(tex, AtlasTexture::Normals) {
                        continue;
                    }
                    let src = batch.room(self, device, queue, n * row_bytes);
                    for (k, r) in run.iter().enumerate() {
                        let out = &mut batch.bytes[src + k * row_bytes..src + (k + 1) * row_bytes];
                        let data = match &dirty_normals[r] {
                            NormalRow::Keep => None,
                            NormalRow::Write(bytes) => bytes.as_deref(),
                        };
                        match tex {
                            AtlasTexture::Normals => match data {
                                Some(d) if d.len() >= 1024 => out.copy_from_slice(&d[..1024]),
                                _ => out.fill(0),
                            },
                            AtlasTexture::Surface => match data {
                                Some(d) if d.len() >= 1536 => out.copy_from_slice(&d[1024..1536]),
                                _ => out.fill(0),
                            },
                            _ => match self.dirty_cover.get(r) {
                                Some(c) => out.copy_from_slice(c),
                                None => out.fill(0),
                            },
                        }
                    }
                    batch.copies.push(UploadCopy::Rows {
                        tex,
                        src: src as u64,
                        bytes_per_row: row_bytes as u32,
                        width,
                        y,
                        z,
                        rows: n as u32,
                    });
                }
                i = j + 1;
            }
        }

        batch.send(self, device, queue);
        // (a warm-up's upload kept no longer than it is needed; the maps kept with their room, as `clear` kept it)
        if batch.bytes.capacity() <= 2 * UPLOAD_MOST {
            self.upload_cpu = batch.bytes;
        }
        let (mut bricks, mut normals) = (dirty_bricks, dirty_normals);
        bricks.clear();
        normals.clear();
        (self.dirty_bricks, self.dirty_normals) = (bricks, normals);
    }

    fn grow_layers(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.flush(device, queue);
        let old_layers = self.layers;
        let add_layers = (old_layers.min(16)).min(self.most_layers.saturating_sub(old_layers));
        if add_layers == 0 {
            return;
        }
        let new_layers = old_layers + add_layers;
        let old_rows = (ATLAS_HEIGHT * old_layers) as usize;
        let new_rows = (ATLAS_HEIGHT * new_layers) as usize;

        let new_nrm = create_tex_2d_array(device, "tp-tree-normals", 512, ATLAS_HEIGHT, new_layers, wgpu::TextureFormat::Rg8Uint);
        let new_surf = create_tex_2d_array(device, "tp-tree-surface", 512, ATLAS_HEIGHT, new_layers, wgpu::TextureFormat::R8Uint);
        let new_ao = create_tex_2d_array(device, "tp-tree-ao", 256, ATLAS_HEIGHT, new_layers, wgpu::TextureFormat::R8Uint);
        let new_bake = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-light-bake"),
            size: (new_rows * 1024) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tp-atlas-grow-layers"),
        });
        enc.copy_texture_to_texture(
            self.tree_normals_tex.as_image_copy(),
            new_nrm.as_image_copy(),
            wgpu::Extent3d { width: 512, height: ATLAS_HEIGHT, depth_or_array_layers: old_layers },
        );
        enc.copy_texture_to_texture(
            self.tree_surface_tex.as_image_copy(),
            new_surf.as_image_copy(),
            wgpu::Extent3d { width: 512, height: ATLAS_HEIGHT, depth_or_array_layers: old_layers },
        );
        enc.copy_texture_to_texture(
            self.tree_ao_tex.as_image_copy(),
            new_ao.as_image_copy(),
            wgpu::Extent3d { width: 256, height: ATLAS_HEIGHT, depth_or_array_layers: old_layers },
        );
        enc.copy_buffer_to_buffer(&self.light_bake_buf, 0, &new_bake, 0, (old_rows * 1024) as u64);
        queue.submit(Some(enc.finish()));

        self.tree_normals_tex = new_nrm;
        self.tree_surface_tex = new_surf;
        self.tree_ao_tex = new_ao;
        self.light_bake_buf = new_bake;

        let new_sb_h = (new_rows as u32).div_ceil(SUBBLOCKS_WIDTH);
        self.subblocks_cpu.resize((new_sb_h * SUBBLOCKS_WIDTH * 4) as usize, 0);
        self.subblocks_tex = create_tex_2d(device, "tp-subblocks", SUBBLOCKS_WIDTH, new_sb_h, wgpu::TextureFormat::Rgba32Uint);
        for r in 0..new_sb_h {
            self.dirty_subblock_rows.insert(r);
        }

        self.row_unit.resize(new_rows, -1);
        self.row_size.resize(new_rows, 0);
        self.rows.grow(new_rows);
        self.layers = new_layers;
        self.version += 1;
    }

    fn grow_data(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let old_units = self.units.capacity();
        let max_units = ((self.max_data_bytes as usize) / UNIT_BYTES) & !7;
        let target_units = (old_units * 2).min(max_units);
        if target_units <= old_units {
            return false;
        }
        self.flush(device, queue);
        let add_units = target_units - old_units;
        let new_bytes = (target_units * UNIT_BYTES) as u64;
        let new_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-atlas"),
            size: new_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tp-atlas-grow-data"),
        });
        enc.copy_buffer_to_buffer(&self.atlas_buf, 0, &new_buf, 0, (old_units * UNIT_BYTES) as u64);
        queue.submit(Some(enc.finish()));
        self.atlas_buf = new_buf;
        self.units.grow(add_units);
        self.version += 1;
        true
    }
}

fn create_tex_2d(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn create_tex_2d_array(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    layers: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: layers.max(1),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;

    /// Cell by cell, as the format is told: what [`brick_format`] and [`pack_brick_words`] give eight at a time.
    fn plainly(cells: &[u8; BRICK_CELLS]) -> (BrickFormat, Vec<u32>) {
        let mut seen: Vec<u8> = Vec::new();
        for m in cells {
            if !seen.contains(m) {
                seen.push(*m);
            }
        }
        if seen.len() > 4 {
            return (BrickFormat { size: 8, palette: 0, seen: [0; 4], seen_len: 0 }, Vec::new());
        }
        let size = if seen.len() <= 2 { 1 } else { 2 };
        let mut words = vec![0u32; size * UNIT_WORDS];
        let (bits, a_word) = (size, 32 / size);
        for (i, m) in cells.iter().enumerate() {
            words[i / a_word] |= (seen.iter().position(|s| s == m).unwrap() as u32) << ((i % a_word) * bits);
        }
        let palette = seen.iter().enumerate().fold(0, |p, (k, &m)| p | u32::from(m) << (8 * k));
        let mut four = [0u8; 4];
        four[..seen.len()].copy_from_slice(&seen);
        (BrickFormat { size, palette, seen: four, seen_len: seen.len() }, words)
    }

    #[test]
    fn a_brick_is_packed_eight_cells_at_a_time_as_one_by_one() {
        let mut x = 0x9e37_79b9u32;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for case in 0..600 {
            let matters: Vec<u8> = match case % 6 {
                0 => vec![0, 255, 128, 127],
                1 => vec![0, 1],
                2 => vec![1, 0, 2, 129],
                _ => (0..1 + case % 7).map(|_| next() as u8).collect(),
            };
            // (one by one, by runs, or one matter with a cell of another)
            let run = [1, 5, 37, 4095][case % 4];
            let mut cells = [0u8; BRICK_CELLS];
            for of in cells.chunks_mut(run) {
                of.fill(matters[next() as usize % matters.len()]);
            }
            let (format, words) = plainly(&cells);
            assert_eq!(brick_format(&cells), format, "case {case}");
            if format.size < 8 {
                assert_eq!(pack_brick_words(&cells, &format), words, "case {case}");
            }
        }
    }

    #[test]
    fn full_pages_exclude_fragments_but_include_growth_and_releases() {
        let mut a = UnitAllocator::new(16);
        let limit = 3 * 4096;
        assert_eq!(a.pages_left(limit), 3);
        let small = a.alloc(1).unwrap();
        let medium = a.alloc(2).unwrap();
        assert_eq!(a.used_units(), 3);
        assert!(a.alloc(8).is_none());
        assert_eq!(a.pages_left(2 * 4096), 0);
        assert_eq!(a.pages_left(limit), 1);
        a.grow(8);
        let large = a.alloc(8).unwrap();
        assert_eq!(a.pages_left(limit), 0);
        a.free(small, 1);
        assert_eq!(a.pages_left(limit), 1);
        a.free(medium, 2);
        a.free(large, 8);
        assert_eq!(a.pages_left(limit), 3);
    }

    /// Every row handed out once until none is left, never one still in use, the free count exact; in address order from the
    /// first row, after the last row taken; grown and cleared.
    #[test]
    fn rows_are_handed_out_once() {
        {
            let mut a = RowAllocator::new(300);
            let mut live = vec![false; 300];
            for want in 0..300u32 {
                let r = a.take().unwrap();
                assert_eq!(r, want, "first rows in order");
                live[r as usize] = true;
            }
            assert_eq!((a.take(), a.count), (None, 0));

            // (rows given back here and there, twice for some, taken again: never a live one, all of them in the end)
            let mut h = 12_345u32;
            for round in 0..200 {
                for _ in 0..20 {
                    h ^= h << 13;
                    h ^= h >> 17;
                    h ^= h << 5;
                    let r = h % 300;
                    let was = live[r as usize];
                    a.give(r);
                    if round % 7 == 0 {
                        a.give(r);
                    }
                    live[r as usize] = false;
                    assert_eq!(a.count, live.iter().filter(|l| !**l).count(), "count after give (was live {was})");
                }
                for _ in 0..(h % 25) {
                    let Some(r) = a.take() else { break };
                    assert!(!live[r as usize], "row {r} handed out while in use");
                    live[r as usize] = true;
                }
                assert_eq!(a.count, live.iter().filter(|l| !**l).count());
            }
            while let Some(r) = a.take() {
                assert!(!live[r as usize]);
                live[r as usize] = true;
            }
            assert!(live.iter().all(|l| *l) && a.count == 0);

            // (grown: the new rows next, in order; cleared: from the first again)
            a.grow(400);
            assert_eq!(a.count, 100);
            assert_eq!(a.take(), Some(300));
            assert_eq!(a.take(), Some(301));
            a.clear();
            assert_eq!((a.count, a.take(), a.take()), (400, Some(0), Some(1)));
        }

        // (holes given back behind the cursor, which wrapped: taken in address order, the cursor going on from the last one)
        let mut a = RowAllocator::new(64);
        for _ in 0..64 {
            a.take();
        }
        for r in [40, 41, 10, 11, 20, 21, 22] {
            a.give(r);
        }
        let got: Vec<u32> = std::iter::from_fn(|| a.take()).collect();
        assert_eq!(got, vec![10, 11, 20, 21, 22, 40, 41]);
        a.give(15);
        a.give(50);
        assert_eq!((a.take(), a.take()), (Some(50), Some(15)), "after 41: 50 first, then 15 once wrapped");
    }

    /// The cells of a test brick: `kinds` materials (1, 2, 4 or more: the three formats), placed by `seed`.
    fn test_cells(seed: u32, kinds: u32) -> Box<[u8; BRICK_CELLS]> {
        let mut cells = Box::new([0u8; BRICK_CELLS]);
        let mut h = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        for c in cells.iter_mut() {
            h ^= h << 13;
            h ^= h >> 17;
            h ^= h << 5;
            *c = (h % kinds) as u8 + if kinds > 1 { 0 } else { 3 };
        }
        cells
    }

    fn texture_rows(ctx: &GpuContext, tex: &wgpu::Texture, bytes_per_row: u32, layers: u32) -> Vec<u8> {
        let size = (bytes_per_row * tex.height() * layers) as u64;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atlas-test-read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes_per_row), rows_per_image: Some(tex.height()) },
            },
            wgpu::Extent3d { width: tex.width(), height: tex.height(), depth_or_array_layers: layers },
        );
        ctx.queue.submit(Some(enc.finish()));
        ctx.map_and_read(&staging, size).expect("read back")
    }

    /// Staged rows read back as they were staged: contiguous rows, scattered ones, rows across a layer's end, a row staged twice, a
    /// released row, with an upload far smaller than what is staged (sent several times in one flush) and over two flushes.
    #[test]
    fn a_flush_writes_what_was_staged() {
        let Some(ctx) = GpuContext::for_tests() else { return };
        let (device, queue) = (&*ctx.device, &*ctx.queue);
        let mut atlas = BrickAtlas::new(device);
        atlas.upload_most = 16 << 10;
        let mut rows: Vec<u32> = (0..40).collect();
        rows.extend([100, 205, 777, 2045, 2046, 2047, 2048, 2049, 4095, 4096, 6000]);
        // (row -> its cells, its normals and surface, its cover)
        let mut expect: FxHashMap<u32, (Box<[u8; BRICK_CELLS]>, Option<Vec<u8>>, Option<[u8; 256]>)> = FxHashMap::default();
        for round in 0..2u32 {
            for (i, &row) in rows.iter().enumerate() {
                // (the second flush: a third of the rows staged again)
                if round == 1 && i % 3 != 0 {
                    continue;
                }
                let seed = row * 7 + round * 1000;
                let cells = test_cells(seed, [1, 2, 4, 9][(row as usize + round as usize) % 4]);
                atlas.stage_brick(device, queue, row, &cells, None);
                let normals = match row % 3 {
                    0 => None,
                    1 => Some((0..1024).map(|k| (k as u32 * 31 + seed) as u8).collect::<Vec<u8>>()),
                    _ => Some((0..1536).map(|k| (k as u32 * 17 + seed) as u8).collect::<Vec<u8>>()),
                };
                let cover = (row % 2 == 0).then(|| std::array::from_fn(|k| (k as u32 + seed) as u8));
                atlas.stage_normals(row, normals.as_deref(), cover.as_ref());
                expect.insert(row, (cells, normals, cover));
            }
            if round == 0 {
                // (staged twice before a flush: the second kept; staged then released: nothing of it sent)
                let again = test_cells(99, 9);
                atlas.stage_brick(device, queue, 5, &again, None);
                expect.get_mut(&5).unwrap().0 = again;
                atlas.stage_brick(device, queue, 9000, &test_cells(5, 9), None);
                atlas.stage_normals(9000, Some(&[7u8; 1536]), Some(&[7u8; 256]));
                atlas.release_row(9000);
            }
            atlas.flush(device, queue);

            let layers = 5;
            let nrm = texture_rows(&ctx, &atlas.tree_normals_tex, 1024, layers);
            let surf = texture_rows(&ctx, &atlas.tree_surface_tex, 512, layers);
            let cover = texture_rows(&ctx, &atlas.tree_ao_tex, 256, layers);
            let sb = texture_rows(&ctx, &atlas.subblocks_tex, SUBBLOCKS_WIDTH * 16, 1);
            let sb_cpu: &[u8] = bytemuck::cast_slice(&atlas.subblocks_cpu);
            for (&row, (cells, normals, cov)) in &expect {
                let r = row as usize;
                let fmt = brick_format(cells);
                let want: Vec<u8> = if fmt.size == 8 { cells.to_vec() } else { bytemuck::cast_slice(&pack_brick_words(cells, &fmt)).to_vec() };
                let got = ctx.read_buffer_sync(&atlas.atlas_buf, (atlas.row_unit[r] as usize * UNIT_BYTES) as u64, want.len() as u64).unwrap();
                assert!(got == want, "round {round}, row {row}: its cells");
                assert_eq!(&sb[r * 16..r * 16 + 16], &sb_cpu[r * 16..r * 16 + 16], "round {round}, row {row}: its subblocks");
                let n = normals.as_deref();
                let want_n = n.filter(|d| d.len() >= 1024).map_or(vec![0; 1024], |d| d[..1024].to_vec());
                let want_s = n.filter(|d| d.len() >= 1536).map_or(vec![0; 512], |d| d[1024..1536].to_vec());
                let want_c = cov.map_or(vec![0; 256], |c| c.to_vec());
                assert!(nrm[r * 1024..(r + 1) * 1024] == want_n[..], "round {round}, row {row}: its normals");
                assert!(surf[r * 512..(r + 1) * 512] == want_s[..], "round {round}, row {row}: its surface");
                assert!(cover[r * 256..(r + 1) * 256] == want_c[..], "round {round}, row {row}: its cover");
            }
            // (row 9000, released: its normals never sent)
            assert!(nrm[9000 * 1024..9001 * 1024].iter().all(|&b| b == 0), "row 9000, released: its normals sent");
            assert!(cover[9000 * 256..9001 * 256].iter().all(|&b| b == 0), "row 9000, released: its cover sent");
        }
    }
}
