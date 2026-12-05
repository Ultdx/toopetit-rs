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

/// Inspect a `16³` brick and determine whether it fits in 1-bit (<= 2 materials),
/// 2-bit (<= 4 materials), or 8-bit (> 4 materials) palette-compressed storage.
pub fn brick_format(cells: &[u8; BRICK_CELLS]) -> BrickFormat {
    let mut present = [false; 256];
    let mut seen = [0u8; 4];
    let mut seen_len = 0usize;
    for &m in cells.iter() {
        if present[m as usize] {
            continue;
        }
        present[m as usize] = true;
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
    let mut out = vec![0u32; fmt.size * UNIT_WORDS];
    let mut lut = [0u32; 256];
    for (k, &m) in fmt.seen[..fmt.seen_len].iter().enumerate() {
        lut[m as usize] = k as u32;
    }
    if fmt.size == 1 {
        for (i, &m) in cells.iter().enumerate() {
            out[i >> 5] |= lut[m as usize] << (i & 31);
        }
    } else {
        for (i, &m) in cells.iter().enumerate() {
            out[i >> 4] |= lut[m as usize] << ((i & 15) * 2);
        }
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
    max_data_bytes: u64,
    free_rows: Vec<u32>,
    row_unit: Vec<i32>,
    row_size: Vec<u8>,
    units: UnitAllocator,

    subblocks_cpu: Vec<u32>,
    dirty_subblock_rows: FxHashSet<u32>,
    dirty_bricks: FxHashMap<u32, Vec<u8>>,
    dirty_normals: FxHashMap<u32, Option<Vec<u8>>>,
    dirty_cover: FxHashMap<u32, [u8; 256]>,

    /// Incremented whenever any GPU resource is reallocated (signals bind group rebuild).
    pub version: u64,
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

        let mut free_rows = Vec::with_capacity(total_rows);
        for r in (0..total_rows as u32).rev() {
            free_rows.push(r);
        }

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
            most_layers: MAX_ATLAS_LAYERS,
            max_data_bytes,
            free_rows,
            row_unit: vec![-1; total_rows],
            row_size: vec![0; total_rows],
            units: UnitAllocator::new(init_units),
            subblocks_cpu: vec![0u32; (sb_height * SUBBLOCKS_WIDTH * 4) as usize],
            dirty_subblock_rows,
            dirty_bricks: FxHashMap::default(),
            dirty_normals: FxHashMap::default(),
            dirty_cover: FxHashMap::default(),
            version: 1,
        }
    }

    #[inline]
    pub fn total_rows(&self) -> usize {
        (ATLAS_HEIGHT * self.layers) as usize
    }

    #[inline]
    pub fn used_rows(&self) -> usize {
        self.total_rows() - self.free_rows.len()
    }

    #[inline]
    pub fn free_row_count(&self) -> usize {
        self.free_rows.len()
    }

    #[inline]
    pub fn layers(&self) -> u32 {
        self.layers
    }

    #[inline]
    pub fn data_bytes(&self) -> usize {
        self.units.capacity() * UNIT_BYTES
    }

    /// Fraction (`0.0..=1.0`) of remaining atlas headroom across both brick rows (`131,072` soft
    /// ceiling, matching oracle `ATLAS_MOST`) and compressed storage buffer bytes (`<= 512 MB`).
    /// Drives `RenderTreeLod::press` hysteresis tightening before the atlas can ever saturate.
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
        self.free_rows.clear();
        for r in (0..total as u32).rev() {
            self.free_rows.push(r);
        }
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
        if self.free_rows.is_empty() && self.layers < self.most_layers {
            self.grow_layers(device, queue);
        }
        self.free_rows.pop()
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
        self.free_rows.push(row);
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
                    return;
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
    }

    /// Stage normals (`1024` B) and optional smooth surface bytes (`512` B after normals) for `row`.
    pub fn stage_normals(
        &mut self,
        row: u32,
        normals_and_surface: Option<&[u8]>,
        cover: Option<&[u8; 256]>,
    ) {
        self.dirty_normals
            .insert(row, normals_and_surface.map(|s| s.to_vec()));
        if let Some(c) = cover {
            self.dirty_cover.insert(row, *c);
        } else {
            self.dirty_cover.remove(&row);
        }
    }

    /// Upload all staged bricks, subblock masks, and normal/surface/AO rows to the GPU.
    pub fn flush(&mut self, _device: &wgpu::Device, queue: &wgpu::Queue) {
        // 1. Brick cell data into atlas storage buffer (coalesce contiguous units).
        if !self.dirty_bricks.is_empty() {
            let mut rows: Vec<u32> = self
                .dirty_bricks
                .keys()
                .copied()
                .filter(|&r| self.row_size[r as usize] > 0)
                .collect();
            rows.sort_unstable_by_key(|&r| self.row_unit[r as usize]);

            let mut i = 0;
            while i < rows.len() {
                let first_unit = self.row_unit[rows[i] as usize] as usize;
                let mut end_unit = first_unit + self.row_size[rows[i] as usize] as usize;
                let mut j = i;
                while j + 1 < rows.len()
                    && self.row_unit[rows[j + 1] as usize] as usize == end_unit
                {
                    j += 1;
                    end_unit += self.row_size[rows[j] as usize] as usize;
                }
                if i == j {
                    let bytes = &self.dirty_bricks[&rows[i]];
                    queue.write_buffer(&self.atlas_buf, (first_unit * UNIT_BYTES) as u64, bytes);
                } else {
                    let mut run = vec![0u8; (end_unit - first_unit) * UNIT_BYTES];
                    for &r in &rows[i..=j] {
                        let off = (self.row_unit[r as usize] as usize - first_unit) * UNIT_BYTES;
                        let bytes = &self.dirty_bricks[&r];
                        run[off..off + bytes.len()].copy_from_slice(bytes);
                    }
                    queue.write_buffer(&self.atlas_buf, (first_unit * UNIT_BYTES) as u64, &run);
                }
                i = j + 1;
            }
            self.dirty_bricks.clear();
        }

        // 2. Subblock mask rows (`256` texels × `16` bytes = `4096` bytes/row).
        if !self.dirty_subblock_rows.is_empty() {
            let mut sb_rows: Vec<u32> = self.dirty_subblock_rows.drain().collect();
            sb_rows.sort_unstable();
            let stride = (SUBBLOCKS_WIDTH as usize) * 16;
            let raw: &[u8] = bytemuck::cast_slice(&self.subblocks_cpu);
            let mut i = 0;
            while i < sb_rows.len() {
                let start = sb_rows[i];
                let mut j = i;
                while j + 1 < sb_rows.len() && sb_rows[j + 1] == sb_rows[j] + 1 {
                    j += 1;
                }
                let count = (j - i + 1) as u32;
                let byte_start = (start as usize) * stride;
                let byte_end = ((start + count) as usize) * stride;
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.subblocks_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: 0, y: start, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &raw[byte_start..byte_end],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(stride as u32),
                        rows_per_image: Some(count),
                    },
                    wgpu::Extent3d {
                        width: SUBBLOCKS_WIDTH,
                        height: count,
                        depth_or_array_layers: 1,
                    },
                );
                i = j + 1;
            }
        }

        // 3. Normals (`Rg8Uint` 512×1 = 1024 B), smooth surface (`R8Uint` 512×1 = 512 B),
        //    and AO/coverage (`R8Uint` 256×1 = 256 B).
        if !self.dirty_normals.is_empty() {
            let zero_1024 = [0u8; 1024];
            let entries: Vec<(u32, Option<Vec<u8>>)> = self.dirty_normals.drain().collect();
            for (row, data) in entries {
                let origin = wgpu::Origin3d {
                    x: 0,
                    y: row & ROW_MASK,
                    z: row >> ROW_BITS,
                };
                let nrm_bytes: &[u8] = match data.as_deref() {
                    Some(d) if d.len() >= 1024 => &d[..1024],
                    _ => &zero_1024,
                };
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.tree_normals_tex,
                        mip_level: 0,
                        origin,
                        aspect: wgpu::TextureAspect::All,
                    },
                    nrm_bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(1024),
                        rows_per_image: Some(1),
                    },
                    wgpu::Extent3d {
                        width: 512,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );

                let surf_bytes: &[u8] = match data.as_deref() {
                    Some(d) if d.len() >= 1536 => &d[1024..1536],
                    _ => &zero_1024[..512],
                };
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.tree_surface_tex,
                        mip_level: 0,
                        origin,
                        aspect: wgpu::TextureAspect::All,
                    },
                    surf_bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(512),
                        rows_per_image: Some(1),
                    },
                    wgpu::Extent3d {
                        width: 512,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );

                let ao_bytes: &[u8] = self
                    .dirty_cover
                    .get(&row)
                    .map(|c| c.as_slice())
                    .unwrap_or(&zero_1024[..256]);
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.tree_ao_tex,
                        mip_level: 0,
                        origin,
                        aspect: wgpu::TextureAspect::All,
                    },
                    ao_bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(1),
                    },
                    wgpu::Extent3d {
                        width: 256,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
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
        let mut added = Vec::with_capacity(new_rows - old_rows);
        for r in (old_rows as u32..new_rows as u32).rev() {
            added.push(r);
        }
        added.extend_from_slice(&self.free_rows);
        self.free_rows = added;
        self.layers = new_layers;
        self.version += 1;
    }

    fn grow_data(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        self.flush(device, queue);
        let old_units = self.units.capacity();
        let max_units = ((self.max_data_bytes as usize) / UNIT_BYTES) & !7;
        let target_units = (old_units * 2).min(max_units);
        if target_units <= old_units {
            return false;
        }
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
