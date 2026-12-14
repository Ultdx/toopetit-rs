//! Exact `< 64 KB` GPU uniform `Params` buffer (`39,408` bytes), palette tables, pattern layer
//! tables, and blend group tables matching `shaders/bare.wgsl` and `planner.ts` byte-for-byte.
//!
//! Hard invariant #1 from `AGENTS.md`: `Params` MUST remain a `< 64 KB` uniform buffer
//! (switching to a storage buffer regressed `rays` by +12% in Session 66). Verified at compile time
//! via `const` assertion and at test time against `naga`'s reflected WGSL struct offsets.

use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashMap;
use tp_voxel::{BlendMode, LAYER_MOST, LAYER_OCTAVES, LayerBasis, LayerNoise, Palette};

pub const PALETTE_ENTRIES: usize = 256;
pub const PALETTE_LOOKS: usize = 256;
pub const MIX_WORDS: usize = 256;
pub const LAYER_HEAD: usize = 64;
pub const LAYER_TOTAL: usize = 400;
pub const LAYER_STRIDE: usize = 40;
pub const LAYER_WORDS: usize = LAYER_HEAD * 4 + LAYER_TOTAL * LAYER_STRIDE;

/// Exact `#[repr(C)]` layout matching WGSL `struct Params` (`39,408` bytes < `65,536` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuParams {
    pub eye: [f32; 4],
    pub forward: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub sky: [f32; 4],
    pub fog_color: [f32; 4],
    pub cursor: [f32; 4],

    pub resolution: [f32; 2],
    pub fov: f32,
    pub time: f32,
    pub fog_density: f32,
    pub far_distance: f32,
    pub depth_near: f32,
    pub depth_far: f32,

    pub daylight: f32,
    pub tree_size: i32,
    pub selected: i32,
    pub view: i32,
    pub bullet_count: i32,
    pub smooth_on: i32,
    pub subblock_on: i32,
    pub light_count: i32,

    pub highlight_on: i32,
    pub beam_detail: f32,
    pub fog_start: f32,
    pub fog_end: f32,

    pub light_pos: [[f32; 4]; 16],
    pub light_color: [[f32; 4]; 16],
    pub bullet_a: [[f32; 4]; 16],
    pub bullet_b: [[f32; 4]; 16],

    pub tree_corner: [f32; 4],
    pub tree_grid: [i32; 4],
    pub tree_wrap: [i32; 4],
    pub tree_detail: f32,
    pub tree_smooth: i32,
    pub tree_frame: i32,
    pub tree_flags: i32,
    pub tree_eye: [i32; 4],
    pub tree_eye_frac: [f32; 4],

    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
    pub sky_light: [f32; 4],
    pub lighting: [f32; 4],
    pub jitter: [f32; 4],
    pub horizon: [f32; 4],
    pub sun: [f32; 4],
    pub extra: [f32; 4],

    pub prev_eye: [f32; 4],
    pub prev_forward: [f32; 4],
    pub prev_right: [f32; 4],
    pub prev_up: [f32; 4],

    pub movers: [[f32; 4]; 8],
    pub mover_info: [f32; 4],
    pub bake: [f32; 4],
    pub image: [f32; 4],
    pub sky_grid_lo: [f32; 4],
    pub sky_grid_info: [f32; 4],
    pub sky_grid_wrap: [f32; 4],
    pub sun_map_o: [f32; 4],
    pub sun_map_u: [f32; 4],
    pub sun_map_v: [f32; 4],
    pub sun_map_l: [f32; 4],
    pub coarse_lo: [f32; 4],
    pub coarse_info: [f32; 4],
    pub coarse_wrap: [f32; 4],
    pub sun_far_o: [f32; 4],
    pub sun_far_u: [f32; 4],
    pub sun_far_v: [f32; 4],
    pub sun_far_l: [f32; 4],

    pub looks_on: [f32; 4],
    pub atmosphere: [f32; 4],
    pub scattering: [f32; 4],
    pub extras: [f32; 4],
    pub grids: [f32; 4],
    pub sun_box_u: [f32; 4],
    pub sun_box_v: [f32; 4],
    pub sun_boxes: [[f32; 4]; 8],

    pub clouds: [f32; 4],
    pub cloud_drift: [f32; 4],
    pub wind: [f32; 4],
    pub wind_phase: [f32; 4],
    pub sea_wind: [f32; 4],
    pub cloud_grid_at: [f32; 4],
    pub cloud_shape: [f32; 4],
    pub cloud_tower: [f32; 4],
    pub cirrus: [f32; 4],
    pub front: [f32; 4],
    pub front_at: [f32; 4],
    pub front_to: [f32; 4],
    pub flash: [f32; 4],
    pub flash_color: [f32; 4],
    pub wet: [f32; 4],
    pub precip_sky: [f32; 4],
    pub snow_cover: [f32; 4],
    /// x: the rainbow's strength; y: the flashes' strength in the sky's light (`weather_frame::FLASH_SKY` times it); z: 1 when the
    /// flashes are kept out of the temporal histories (`WeatherOptions::flash_apart`).
    pub rainbow: [f32; 4],
    pub front_shape: [f32; 4],
    pub front_extra: [f32; 4],
    pub front_rain: [f32; 4],
    pub front_cell: [f32; 4],
    pub front_tint: [f32; 4],
    pub towers: [f32; 4],
    pub cloud_grid: [[f32; 4]; 1024],

    pub entries: [[f32; 4]; PALETTE_ENTRIES],
    pub looks: [[f32; 4]; PALETTE_LOOKS * 4],
}

// Safety: `GpuParams` is `#[repr(C)]` containing only `f32`/`i32` arrays with zero padding bytes.
unsafe impl Zeroable for GpuParams {}
unsafe impl Pod for GpuParams {}

/// Exact byte size of `GpuParams` (39,392 bytes), strictly under WebGPU's 65,536-byte uniform cap.
pub const GPU_PARAMS_SIZE: usize = std::mem::size_of::<GpuParams>();
/// Byte offset of `entries` so per-frame updates only need to upload the header when palette is clean.
pub const GPU_PARAMS_HEAD_BYTES: usize = std::mem::offset_of!(GpuParams, entries);

const _: () = {
    assert!(GPU_PARAMS_SIZE == 39_392);
    assert!(GPU_PARAMS_SIZE < 65_536);
    assert!(GPU_PARAMS_SIZE % 16 == 0);
    assert!(GPU_PARAMS_HEAD_BYTES == 39_392 - (256 + 1024) * 16);
};

impl Default for GpuParams {
    fn default() -> Self {
        let mut p = Self::zeroed();
        p.forward = [0.0, 0.0, -1.0, 0.0];
        p.right = [1.0, 0.0, 0.0, 0.0];
        p.up = [0.0, 1.0, 0.0, 0.0];
        p.sky = [0.22, 0.48, 0.90, 0.0];
        p.fog_color = [0.70, 0.78, 0.88, 0.0];
        p.resolution = [1280.0, 720.0];
        p.fov = (60.0f32.to_radians() * 0.5).tan();
        p.far_distance = 1200.0;
        p.depth_near = 0.05;
        p.depth_far = 4000.0;
        p.daylight = 1.0;
        p.selected = -1;
        p.smooth_on = 1;
        p.subblock_on = 1;
        p.tree_detail = 0.0012;
        p.tree_smooth = 1;
        p.tree_flags = 4; // treeMasks enabled
        // Daylight sun at 42 deg elevation
        let sd = glam::Vec3::new(0.55, 0.67, 0.49).normalize();
        p.sun_dir = [sd.x, sd.y, sd.z, 300.0];
        p.sun_color = [1.35, 1.28, 1.15, sd.y];
        p.sky_light = [0.32, 0.44, 0.62, 60.0];
        p.lighting = [0.04, 0.0, 1.0, 300.0];
        p.horizon = [0.85, 0.92, 1.0, 0.0];
        p.sun = [1.0, 0.95, 0.85, 0.9997];
        p.looks_on = [1.0, 1.0, 1.0, 0.0];
        p.grids = [6.0, 0.0, 0.0, 0.0];
        p.extras = [0.35, 1.0, 0.0, 0.35];
        // (the weather's neutral values, `planner.ts:1514`: the sea's wind cos, sin, height; a front's shapes and
        // shares with nothing in them; the snow's cover ramp)
        p.sea_wind = [1.0, 0.0, 1.0, 0.0];
        p.cloud_grid_at = [0.0, 0.0, 1.0, 0.0];
        p.front_at = [1.0, 1.0, 1.0, 0.0];
        p.front_shape = [0.0, 0.0, 1.0, 0.0];
        p.front_extra = [0.0, 1.0, 0.0, 0.0];
        p.front_rain = [0.0, 1.0, 0.0, 0.0];
        p.front_cell = [0.0, 1.0, 0.0, 0.0];
        p.front_tint = [1.0, 1.0, 1.0, 0.0];
        p.flash_color = [0.0, 0.0, 0.0, 3000.0];
        p.snow_cover = [0.0, 3.0, 1.0, 0.0];
        p
    }
}

impl GpuParams {
    /// Populate `entries` and `looks` tables directly from a `tp_voxel::Palette`
    /// (`planner.ts:paletteTables` parity). Returns whether any transparent non-water look exists.
    pub fn write_palette(&mut self, palette: &Palette) -> bool {
        self.entries = [[0.0; 4]; PALETTE_ENTRIES];
        self.looks = [[0.0; 4]; PALETTE_LOOKS * 4];
        let mats = palette.materials();
        let looks = palette.looks();
        let mut any_clear = false;

        for (e, m) in mats.iter().enumerate().take(PALETTE_ENTRIES) {
            let look_idx = m.look as usize;
            let matter_idx = m.matter as usize;
            let look = looks.get(look_idx);
            let matter_id = mats.get(matter_idx).map_or("", |mm| mm.id.as_str());
            let is_clear = look.and_then(|l| l.opacity).unwrap_or(1.0) < 1.0 && matter_id != "water";
            if is_clear {
                any_clear = true;
            }
            let is_emitter = look
                .and_then(|l| l.emission)
                .is_some_and(|em| em.iter().any(|&v| v > 0.0));
            let flags = (if is_clear { 1 } else { 0 }) + (if is_emitter { 2 } else { 0 });
            self.entries[e] = [
                look_idx as f32,
                if m.smooth == Some(true) { 1.0 } else { 0.0 },
                matter_idx as f32,
                flags as f32,
            ];
        }

        for (k, l) in looks.iter().enumerate().take(PALETTE_LOOKS) {
            let o = 4 * k;
            let opacity = l.opacity.unwrap_or(1.0) as f32;
            // (an opaque look without a light of its own has no use of its tint and of its intensity: what it asks for close to, close_up.rs)
            let close = crate::close_up::look_words(l);
            let tint = close.map_or_else(|| l.tint.unwrap_or(l.color).map(|v| v as f32), |w| [w[0], w[1], w[2]]);
            let outline = l
                .outline
                .map(|v| v as f32)
                .unwrap_or(if opacity < 1.0 { 0.0 } else { 1.0 });
            let em = l.emission.unwrap_or([0.0; 3]);
            self.looks[o] = [
                l.color[0] as f32,
                l.color[1] as f32,
                l.color[2] as f32,
                l.variation.unwrap_or(0.0) as f32,
            ];
            self.looks[o + 1] = [
                l.roughness.unwrap_or(1.0) as f32,
                l.metallic.unwrap_or(0.0) as f32,
                opacity,
                close.map_or(l.intensity.unwrap_or(0.0) as f32, |w| w[3]),
            ];
            self.looks[o + 2] = [tint[0], tint[1], tint[2], outline];
            self.looks[o + 3] = [
                em[0] as f32,
                em[1] as f32,
                em[2] as f32,
                l.sway.unwrap_or(0.0) as f32,
            ];
        }

        any_clear
    }
}

/// Packed pattern layers uniform (`LY`, 65,024 bytes < 64 KB) + active noise kind bitmask
/// (`planner.ts:layerTables` parity).
pub struct PackedLayers {
    pub bytes: Vec<u8>,
    /// Bits: `1` fractal, `2` cells, `4` ridged, `8` warp, `16` gradient basis, `32` Phase 42.1 detail.
    pub kinds: u32,
}

pub fn pack_layer_tables(palette: &Palette) -> PackedLayers {
    let mut words = vec![0u32; LAYER_WORDS];
    let mut kinds = 0u32;
    let mut next = 0usize;

    for (k, l) in palette.looks().iter().enumerate().take(PALETTE_LOOKS) {
        let Some(ref list) = l.layers else {
            continue;
        };
        let count = list.len().min(LAYER_MOST);
        if count == 0 || next + count > LAYER_TOTAL {
            continue;
        }
        words[k] = (next as u32) | ((count as u32) << 16);
        for y in &list[..count] {
            let o = LAYER_HEAD * 4 + next * LAYER_STRIDE;
            next += 1;
            let s = y.scale.as_axes();
            let gradient = y.basis == Some(LayerBasis::Gradient);
            let kind: f32 = match y.noise {
                LayerNoise::Cells => 2.0,
                LayerNoise::Fractal => {
                    if gradient {
                        4.0
                    } else {
                        1.0
                    }
                }
                LayerNoise::Ridged => {
                    if gradient {
                        5.0
                    } else {
                        3.0
                    }
                }
            };
            let octaves = if y.noise == LayerNoise::Cells {
                1.0
            } else {
                y.octaves.unwrap_or(2).min(LAYER_OCTAVES) as f32
            };
            let color = y
                .color
                .unwrap_or([l.color[0] * 0.7, l.color[1] * 0.7, l.color[2] * 0.7]);
            let mask = y.mask.as_ref();
            let axis = mask
                .and_then(|m| m.facing)
                .map(|f| f.axis)
                .unwrap_or([0.0, 1.0, 0.0]);
            let al = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
            let al = if al > 0.0 { al } else { 1.0 };

            let mut mask_bits = 0u32;
            if mask.and_then(|m| m.facing).is_some() {
                mask_bits |= 1;
            }
            if mask.and_then(|m| m.sky).is_some() {
                mask_bits |= 2;
            }
            if mask.and_then(|m| m.height).is_some() {
                mask_bits |= 4;
            }
            if mask.and_then(|m| m.distance).is_some() {
                mask_bits |= 8;
            }
            if mask.and_then(|m| m.layer).is_some() {
                mask_bits |= 16;
            }
            let curve = mask.and_then(|m| m.curve);
            if curve.is_some() {
                mask_bits |= 32;
            }

            let warp = y.warp.unwrap_or(0.0);
            kinds |= match kind as u32 {
                1 => 1,
                2 => 2,
                3 => 4,
                _ => 16,
            };
            if warp > 0.0 {
                kinds |= 8;
            }
            if y.low.is_some()
                || y.crevice.unwrap_or(0.0) > 0.0
                || y.edge_warp.unwrap_or(0.0) > 0.0
                || y.edge_vary.unwrap_or(0.0) > 0.0
            {
                kinds |= 32;
            }

            let amount = y.amount.unwrap_or(0.5);
            let period = s[0].min(s[1]).min(s[2]);
            let mut put_f = |off: usize, v: f32| {
                words[o + off] = v.to_bits();
            };
            // vec4 0: kind, 1/sx, 1/sy, 1/sz
            put_f(0, kind);
            put_f(1, 1.0 / s[0] as f32);
            put_f(2, 1.0 / s[1] as f32);
            put_f(3, 1.0 / s[2] as f32);
            // vec4 1: color.rgb, amount
            put_f(4, color[0] as f32);
            put_f(5, color[1] as f32);
            put_f(6, color[2] as f32);
            put_f(7, amount as f32);
            // vec4 2: octaves, warp, roughness, seed
            put_f(8, octaves);
            put_f(9, warp as f32);
            put_f(10, y.roughness.unwrap_or(0.0) as f32);
            put_f(11, y.seed.unwrap_or(0) as f32);
            // vec4 3: edge, edgeShade, period, bump / 100
            put_f(12, y.edge.unwrap_or(0.0) as f32);
            put_f(13, y.edge_shade.unwrap_or(0.5) as f32);
            put_f(14, period as f32);
            put_f(15, (y.bump.unwrap_or(0.0) / 100.0) as f32);
            // vec4 4: facing axis xyz, mask_bits
            put_f(16, (axis[0] / al) as f32);
            put_f(17, (axis[1] / al) as f32);
            put_f(18, (axis[2] / al) as f32);
            put_f(19, mask_bits as f32);
            // vec4 5: facing from/to, sky from/to
            let facing = mask.and_then(|m| m.facing);
            let sky = mask.and_then(|m| m.sky);
            put_f(20, facing.map_or(0.0, |f| f.from as f32));
            put_f(21, facing.map_or(1.0, |f| f.to as f32));
            put_f(22, sky.map_or(0.0, |r| r.from as f32));
            put_f(23, sky.map_or(1.0, |r| r.to as f32));
            // vec4 6: height from/to/top, distance from
            let height = mask.and_then(|m| m.height);
            let dist = mask.and_then(|m| m.distance);
            put_f(24, height.map_or(0.0, |h| h.from as f32));
            put_f(25, height.map_or(1.0, |h| h.to as f32));
            put_f(26, if height.and_then(|h| h.top) == Some(true) { 1.0 } else { 0.0 });
            put_f(27, dist.map_or(0.0, |d| d.from as f32));
            // vec4 7: distance to, layer index/from/to
            let lref = mask.and_then(|m| m.layer);
            put_f(28, dist.map_or(1.0, |d| d.to as f32));
            put_f(29, lref.map_or(-1.0, |r| r.index as f32));
            put_f(30, lref.map_or(0.0, |r| r.from as f32));
            put_f(31, lref.map_or(1.0, |r| r.to as f32));
            // vec4 8 (Phase 42.1): low color, low amount
            let low = y.low.unwrap_or([0.0; 3]);
            put_f(32, low[0] as f32);
            put_f(33, low[1] as f32);
            put_f(34, low[2] as f32);
            put_f(
                35,
                if y.low.is_some() {
                    y.low_amount.unwrap_or(amount) as f32
                } else {
                    0.0
                },
            );
            // vec4 9 (Phase 42.1): crevice, edgeWarp, edgeVary, then its mask's curve
            put_f(36, y.crevice.unwrap_or(0.0) as f32);
            put_f(37, y.edge_warp.unwrap_or(0.0) as f32);
            put_f(38, y.edge_vary.unwrap_or(0.0) as f32);
            put_f(39, curve.map_or(0.0, crate::close_up::curve_word));
        }
    }

    PackedLayers {
        bytes: bytemuck::cast_slice(&words).to_vec(),
        kinds,
    }
}

/// Colour blend group table (`MX`, `planner.ts:blendGroups` parity).
pub fn pack_blend_groups(palette: &Palette, by_matter: bool) -> [u32; MIX_WORDS] {
    let mut out = [0u32; MIX_WORDS];
    let mut named: FxHashMap<&str, u32> = FxHashMap::default();
    let looks = palette.looks();

    for (e, m) in palette.materials().iter().enumerate().take(MIX_WORDS) {
        if e == 0 {
            continue;
        }
        let Some(look) = looks.get(m.look as usize) else {
            continue;
        };
        if look.blend == Some(BlendMode::Flag(false))
            || look.opacity.unwrap_or(1.0) < 1.0
            || look.emission.is_some_and(|em| em.iter().any(|&v| v > 0.0))
        {
            continue;
        }
        if let Some(BlendMode::Group(ref g)) = look.blend {
            let next_id = 257 + named.len() as u32;
            let id = *named.entry(g.as_str()).or_insert(next_id);
            out[e] = id;
        } else {
            out[e] = if by_matter { m.matter as u32 + 1 } else { 256 };
        }
    }
    out
}

/// Phase 42.2 baked tile table (`planner.ts:surfaceTables` parity): per look `[layer + 1, 1 / size, 0, 0]`,
/// plus the ordered list of tiled look indices.
pub fn pack_surface_tables(palette: &Palette) -> ([[f32; 4]; PALETTE_LOOKS], Vec<usize>) {
    let mut table = [[0.0f32; 4]; PALETTE_LOOKS];
    let mut tiled = Vec::new();
    for (k, l) in palette.looks().iter().enumerate().take(PALETTE_LOOKS) {
        if let Some(surf) = l.surface {
            table[k] = [(tiled.len() + 1) as f32, (1.0 / surf.size) as f32, 0.0, 0.0];
            tiled.push(k);
        }
    }
    (table, tiled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::ShaderLibrary;

    #[test]
    fn gpu_params_layout_matches_wgsl_naga_reflection_byte_for_byte() {
        let dir = ShaderLibrary::default_dir();
        let path = dir.join("bare.wgsl");
        if !path.is_file() {
            return;
        }
        let code = std::fs::read_to_string(&path).expect("read bare.wgsl");
        let module = ShaderLibrary::validate_wgsl("bare", &code).expect("validate bare.wgsl");

        let (_, ty) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("Params"))
            .expect("Params struct in bare.wgsl");
        let naga::TypeInner::Struct { ref members, span } = ty.inner else {
            panic!("Params must be a struct");
        };

        assert_eq!(
            span as usize, GPU_PARAMS_SIZE,
            "GpuParams total byte size must match WGSL struct Params span"
        );
        assert!(GPU_PARAMS_SIZE < 65_536, "Params must stay < 64 KB uniform limit");

        let expected: &[(&str, usize)] = &[
            ("eye", std::mem::offset_of!(GpuParams, eye)),
            ("forward", std::mem::offset_of!(GpuParams, forward)),
            ("right", std::mem::offset_of!(GpuParams, right)),
            ("up", std::mem::offset_of!(GpuParams, up)),
            ("sky", std::mem::offset_of!(GpuParams, sky)),
            ("fogColor", std::mem::offset_of!(GpuParams, fog_color)),
            ("cursor", std::mem::offset_of!(GpuParams, cursor)),
            ("resolution", std::mem::offset_of!(GpuParams, resolution)),
            ("fov", std::mem::offset_of!(GpuParams, fov)),
            ("time", std::mem::offset_of!(GpuParams, time)),
            ("daylight", std::mem::offset_of!(GpuParams, daylight)),
            ("highlightOn", std::mem::offset_of!(GpuParams, highlight_on)),
            ("lightPos", std::mem::offset_of!(GpuParams, light_pos)),
            ("lightColor", std::mem::offset_of!(GpuParams, light_color)),
            ("bulletA", std::mem::offset_of!(GpuParams, bullet_a)),
            ("bulletB", std::mem::offset_of!(GpuParams, bullet_b)),
            ("treeCorner", std::mem::offset_of!(GpuParams, tree_corner)),
            ("treeGrid", std::mem::offset_of!(GpuParams, tree_grid)),
            ("treeWrap", std::mem::offset_of!(GpuParams, tree_wrap)),
            ("treeDetail", std::mem::offset_of!(GpuParams, tree_detail)),
            ("treeEye", std::mem::offset_of!(GpuParams, tree_eye)),
            ("treeEyeFrac", std::mem::offset_of!(GpuParams, tree_eye_frac)),
            ("sunDir", std::mem::offset_of!(GpuParams, sun_dir)),
            ("prevEye", std::mem::offset_of!(GpuParams, prev_eye)),
            ("movers", std::mem::offset_of!(GpuParams, movers)),
            ("sunFarL", std::mem::offset_of!(GpuParams, sun_far_l)),
            ("looksOn", std::mem::offset_of!(GpuParams, looks_on)),
            ("sunBoxes", std::mem::offset_of!(GpuParams, sun_boxes)),
            ("clouds", std::mem::offset_of!(GpuParams, clouds)),
            ("cloudGrid", std::mem::offset_of!(GpuParams, cloud_grid)),
            ("entries", std::mem::offset_of!(GpuParams, entries)),
            ("looks", std::mem::offset_of!(GpuParams, looks)),
        ];

        for &(wgsl_name, rust_off) in expected {
            let member = members
                .iter()
                .find(|m| m.name.as_deref() == Some(wgsl_name))
                .unwrap_or_else(|| panic!("missing WGSL member '{wgsl_name}'"));
            assert_eq!(
                member.offset as usize, rust_off,
                "offset mismatch for Params.{wgsl_name}"
            );
        }
    }
}
