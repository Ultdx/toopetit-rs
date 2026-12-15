//! What a look and a scene ask of the matters seen close (`docs/architecture/matters.md`): worn edges and hollows, a relief finer than a voxel, the
//! cut of a displaced rock, the sun through leaves, a wet shore. The lighting pass reads them in `ray_phase42.wgsl` and its cel-shaded twin,
//! under `MATTERS`: a scene that asks for none has the pass compiled without, as `SKINS` does for the characters' skins.
//!
//! **Where the values are.** `Params` did not grow and has no table more. A look's own go where an opaque look without a light of its own has
//! nothing: its tint's three floats (`P.looks[4 l + 2].xyz`, a glass's alone) and its intensity (`P.looks[4 l + 1].w`, a lamp's alone), each a
//! whole number of 24 bits, exact in a float. A layer's `mask.curve` takes the last float of its ten rows, which was 0. The scene's are in the
//! lighting pass's own small uniform (`CS`, the contact shadows'), which grew from 16 bytes to 33 KB.

use tp_scene::{SceneDescription, displacement::DISPLACE_WORDS};
use tp_voxel::{CURVE_REACH, CurveRamp, Look, LookCut, Palette, masked_by_curve};

use crate::tree_lod::TerrainRuntime;

/// The rules of the cut the pass reads (columns, strata and blocks, the first of them).
const CUT_RULES: usize = 6;
/// `struct Contact`: a, b, c, d, the cut's frame and rules, the sea's bits.
const CUT_AT: usize = 16;
const SEA_AT: usize = CUT_AT + 16 * (1 + CUT_RULES);
const SEA_WORDS: usize = 8192;
/// The size of the lighting pass's uniform `CS`.
pub const CONTACT_BYTES: u64 = 4 * (SEA_AT + SEA_WORDS) as u64;

/// A share, 0 to 1, in 8 bits.
fn share(v: f64) -> u32 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u32
}

/// A size from `lo` to `hi`, in 8 bits, by equal ratios.
fn size(v: f64, lo: f64, hi: f64) -> u32 {
    share((v / lo).log2() / (hi / lo).log2())
}

/// What look `l` has of its own close to, as the pass reads it: in the place of its tint and of its intensity. `None`: a glass or a lamp, whose
/// tint and intensity those are.
pub fn look_words(l: &Look) -> Option<[f32; 4]> {
    if l.opacity.unwrap_or(1.0) < 1.0 || l.emission.is_some_and(|e| e.iter().any(|&v| v > 0.0)) {
        return None;
    }
    let (w, g, c) = (l.wear.unwrap_or_default(), l.grain, l.cut.unwrap_or_default());
    let turned = l.wear.is_some() || masked_by_curve(l.layers.as_deref());
    let word = |a: u32, b: u32, c: u32| (a | (b << 8) | (c << 16)) as f32;
    // (a colour by its square root: as finely as the eye sees it)
    let warm = c.color.unwrap_or(LookCut::COLOR).map(|v| share(v.sqrt()));
    Some([
        word(share(l.translucency.unwrap_or(0.0)), share(w.edges.unwrap_or(0.0)), share(w.hollows.unwrap_or(0.0))),
        g.map_or(0.0, |g| word(size(g.size, 0.002, 0.1), share(g.relief.unwrap_or(0.5)), share(g.shade.unwrap_or(0.3)))),
        word(
            share(c.blocks.unwrap_or(0.0)),
            share(c.fissures.unwrap_or(0.0)),
            if turned { size(w.reach.unwrap_or(CURVE_REACH), 0.03, 2.0).max(1) } else { 0 },
        ),
        if l.cut.is_some() { word(warm[0], warm[1], warm[2]) } else { 0.0 },
    ])
}

/// A layer's `mask.curve`: its two ends in 8 bits each, -1 to 1.
pub fn curve_word(r: CurveRamp) -> f32 {
    let end = |v: f64| ((v.clamp(-1.0, 1.0) + 1.0) * 127.0).round() as u32;
    (end(r.from) | (end(r.to) << 8)) as f32
}

/// What the pass has of them for the scene loaded.
#[derive(Default)]
pub struct CloseUp {
    /// Whether a look or the scene asks for any: the pass is compiled with them then (`MATTERS`).
    pub wanted: bool,
    /// How high over the sea's level its rocks are wet (m) and how much.
    wet: Option<[f32; 2]>,
    /// The sea's map last sent: its level, corner and cell, and its count of cells.
    sea: Option<([f64; 4], usize)>,
}

impl CloseUp {
    /// For a scene just loaded, its terrain's generator made.
    pub fn of_scene(&mut self, queue: &wgpu::Queue, buf: &wgpu::Buffer, desc: &SceneDescription, palette: &Palette, terrain: Option<&TerrainRuntime>) {
        let wet = desc.water.as_ref().and_then(|w| w.sea.as_ref()).and_then(|s| s.wet.as_ref());
        self.wet = wet.map(|w| [w.height.unwrap_or(1.0) as f32, w.strength.unwrap_or(0.7) as f32]).filter(|w| w[1] > 0.0);
        self.sea = None;
        self.wanted = self.wet.is_some();
        self.of_palette(palette);
        let mut head = [0u32; SEA_AT];
        let rules = terrain.map(|t| t.gpu_gen.displacement_words()).unwrap_or_default();
        // (those that cut: a noise has neither blocks nor fissures, and the small stones of a wall, under an eighth as deep as its blocks and without a
        // fissure, would cost as much to find as its pillars)
        let deepest = rules.iter().skip(1).filter(|r| matches!(r[0], 0 | 1 | 4)).map(|r| r[3]).max().unwrap_or(0);
        let cuts: Vec<_> = rules.iter().skip(1).filter(|r| matches!(r[0], 0 | 1 | 4) && (r[6] > 0 || 8 * r[3] > deepest)).take(CUT_RULES).collect();
        for (k, r) in rules.iter().take(1).chain(cuts.iter().copied()).enumerate() {
            for (j, v) in r[..16.min(DISPLACE_WORDS)].iter().enumerate() {
                head[CUT_AT + 16 * k + j] = *v as u32;
            }
        }
        // (the sum of their depths, by which the shades drawn for a place's blocks are weighed)
        head[CUT_AT + 14] = cuts.iter().map(|r| r[3]).sum::<i32>() as u32;
        head[7] = (cuts.len() as f32).to_bits();
        if let Some(t) = terrain {
            for (w, v) in head[8..11].iter_mut().zip(t.origin) {
                *w = (v as f32).to_bits();
            }
        }
        // (its first 16 bytes, the contact shadows', are the frame's)
        queue.write_buffer(buf, 16, bytemuck::cast_slice(&head[4..]));
    }

    /// For a palette that grew: a look added to a running world may be the first to ask.
    pub fn of_palette(&mut self, palette: &Palette) {
        self.wanted |= palette.looks().iter().chain(crate::own::own_looks(palette)).any(|l| {
            l.translucency.is_some() || l.wear.is_some() || l.grain.is_some() || l.cut.is_some() || masked_by_curve(l.layers.as_deref())
        });
    }

    /// The sea's map sent when it is new (at a load, and when an edit let the sea further in): its level, corner x, z and cell, its cells a side,
    /// 255 where the sea is or is beside.
    pub fn follow_sea(&mut self, queue: &wgpu::Queue, buf: &wgpu::Buffer, sea: Option<([f64; 4], u32, u32, &[u8])>) {
        let Some([height, strength]) = self.wet else { return };
        let Some((at, nx, nz, mask)) = sea else { return };
        let key = (at, mask.iter().filter(|&&m| m > 0).count());
        if self.sea == Some(key) {
            return;
        }
        self.sea = Some(key);
        // (a bit a cell; a map of more than 512 cells a side by blocks of them)
        let most = (SEA_WORDS * 32).isqrt() as u32;
        let by = nx.max(nz).div_ceil(most).max(1);
        let side = nx.max(nz).div_ceil(by);
        let mut bits = vec![0u32; SEA_WORDS];
        for j in 0..nz {
            for i in 0..nx {
                if mask[(i + nx * j) as usize] > 0 {
                    let k = (i / by + side * (j / by)) as usize;
                    bits[k >> 5] |= 1 << (k & 31);
                }
            }
        }
        queue.write_buffer(buf, 16, bytemuck::cast_slice(&[at[0] as f32, height, strength]));
        queue.write_buffer(buf, 48, bytemuck::cast_slice(&[at[1] as f32, at[2] as f32, (1.0 / (at[3] * by as f64)) as f32, side as f32]));
        queue.write_buffer(buf, 4 * SEA_AT as u64, bytemuck::cast_slice(&bits));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::ShaderLibrary;

    /// The code they are drawn by, in a ray shader: from its heading to the lighting itself.
    fn code(name: &str) -> String {
        let s = ShaderLibrary::new(ShaderLibrary::default_dir()).read_source(name).unwrap().replace("\r\n", "\n");
        let from = s.find("// ---- The matters seen close").unwrap_or_else(|| panic!("{name}: its heading"));
        s[from..s.find("// The lighting of a pixel. By tiles").unwrap()].to_string()
    }

    #[test]
    fn the_two_ray_shaders_hold_the_same_code() {
        assert!(code("ray_phase42") == code("ray_phase42_toon"), "a change made in one of them alone");
    }

    #[test]
    fn the_uniform_is_the_shaders_to_the_byte() {
        for name in ["ray_phase42", "ray_phase42_toon"] {
            let s = ShaderLibrary::new(ShaderLibrary::default_dir()).read_source(name).unwrap();
            let module = ShaderLibrary::validate_wgsl(name, &s).unwrap();
            let (_, ty) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("Contact")).expect("struct Contact");
            let naga::TypeInner::Struct { ref members, span } = ty.inner else { panic!() };
            let at = |n: &str| members.iter().find(|m| m.name.as_deref() == Some(n)).map(|m| m.offset as usize);
            assert_eq!((at("b"), at("c"), at("d")), (Some(16), Some(32), Some(48)));
            assert_eq!((at("cut"), at("sea"), span as u64), (Some(4 * CUT_AT), Some(4 * SEA_AT), CONTACT_BYTES), "{name}");
        }
        assert!(CONTACT_BYTES < 65_536);
    }

    #[test]
    fn a_looks_words_are_whole_numbers_a_float_holds() {
        let l: Look = serde_json::from_value(serde_json::json!({"id": "x", "color": [0.5, 0.5, 0.5], "translucency": 1, "wear": {"edges": 1, "hollows": 1, "reach": 2},
            "grain": {"size": 0.1, "relief": 1, "shade": 1}, "cut": {"blocks": 1, "fissures": 1, "color": [1, 1, 1]}})).unwrap();
        assert_eq!(look_words(&l).unwrap(), [16_777_215.0; 4]);
        let plain: Look = serde_json::from_value(serde_json::json!({"id": "x", "color": [0.5, 0.5, 0.5]})).unwrap();
        assert_eq!(look_words(&plain).unwrap(), [0.0; 4]);
        for other in [serde_json::json!({"id": "x", "color": [1, 1, 1], "opacity": 0.4}), serde_json::json!({"id": "x", "color": [1, 1, 1], "emission": [1, 0, 0]})] {
            assert!(look_words(&serde_json::from_value(other).unwrap()).is_none(), "its tint or its strength is its own");
        }
        assert_eq!(curve_word(CurveRamp { from: -1.0, to: 1.0 }), (254 << 8) as f32);
    }

    /// The fissures the shader works out again are those the generator cut: with rules whose blocks are flush and whose edges are sharp, all that
    /// is left of the generator's depth is its fissures.
    #[test]
    fn the_shaders_fissures_are_the_generators() {
        use std::sync::Arc;
        use tp_scene::displacement::{DisplacementSpec, DisplacementSpecs, build_displacements};
        use wgpu::util::DeviceExt;
        let Ok(ctx) = crate::GpuContext::new_headless() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let zone: Vec<tp_scene::zones::ZoneSpec> = serde_json::from_str(r#"[{"id": "z", "box": [0, 0, 1000, 1000]}]"#).unwrap();
        let zones = Arc::new(tp_scene::zones::build_zone_maps(Some(&zone)).unwrap());
        for shape in ["columns", "strata", "blocks"] {
            // (a crack of 24 voxels: the depth the shader counts as the whole of it)
            let spec: DisplacementSpec = serde_json::from_value(serde_json::json!({"zone": "z", "bend": {"size": [70, 90], "by": [17, 20]}, "rules": [
                {"shape": shape, "size": [120, 90], "depth": 1, "lean": 0.3, "crack": [12, 24], "irregular": 1, "patchy": 0.4, "seed": 2}]}))
            .unwrap();
            let rules = build_displacements(Some(&DisplacementSpecs(vec![spec])), &zones).unwrap().unwrap();
            let (frames, all) = rules.words();
            let words = crate::terrain_gen::first_walls(&frames, &all);
            let mut cs = vec![0u32; (CONTACT_BYTES / 4) as usize];
            cs[7] = 1f32.to_bits();
            for (k, r) in words.iter().enumerate() {
                for j in 0..16 {
                    cs[CUT_AT + 16 * k + j] = r[j] as u32;
                }
            }
            let all = code("ray_phase42");
            let cut = &all[all.find("// How a displaced rock is cut").unwrap()..all.find("// At point p of a wall that faces n").unwrap()];
            let wgsl = format!(
                "struct Contact {{ a: vec4f, b: vec4f, c: vec4f, d: vec4f, cut: array<vec4i, 28>, sea: array<vec4u, 2048> }};
                @group(0) @binding(0) var<uniform> CS: Contact; @group(0) @binding(1) var<storage, read_write> out: array<f32>;
                {cut}
                @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {{
                  let q = vec2f(vec2i(i32(g.x % 128u), i32(g.x / 128u)) * vec2i(5, 3) - vec2i(300, 200));
                  for (var f = 0; f < 2; f++) {{ out[2u * g.x + u32(f)] = cutAt(q, f, 0.0).y; }}
                }}"
            );
            let module = ShaderLibrary::compile_inline(&ctx.device, "cut", &wgsl).unwrap();
            let pipe = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            let n = 128 * 128usize;
            let uniform = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&cs), usage: wgpu::BufferUsages::UNIFORM });
            let mk = |usage| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 8 * n as u64, usage, mapped_at_creation: false });
            let out = mk(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
            let read = mk(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() },
                ],
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut p = enc.begin_compute_pass(&Default::default());
                p.set_pipeline(&pipe);
                p.set_bind_group(0, &group, &[]);
                p.dispatch_workgroups(n as u32 / 64, 1, 1);
            }
            enc.copy_buffer_to_buffer(&out, 0, &read, 0, 8 * n as u64);
            ctx.queue.submit([enc.finish()]);
            read.slice(..).map_async(wgpu::MapMode::Read, |_| ());
            ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
            let got: Vec<f32> = bytemuck::cast_slice(&read.slice(..).get_mapped_range()).to_vec();
            // (in 1/16 of a voxel, out of 24 voxels; a block's own face is within one)
            let cut = |family: usize, p: i32, y: i32| (-rules.recipes[0].depth(family, p, y, 1) as f32 / (16.0 * 24.0)).max(0.0);
            let (mut deep, mut off) = (0, 0);
            for k in 0..n {
                let (p, y) = ((k % 128) as i32 * 5 - 300, (k / 128) as i32 * 3 - 200);
                for family in 0..2 {
                    let (want, has) = (cut(family, p, y), got[2 * k + family]);
                    deep += u32::from(want > 0.3);
                    // (where two fissures meet the generator adds them and the shader keeps the deeper; on the line between two blocks, a rounding puts
                    // the place in one or in the other, whose own fissure is elsewhere: the same as a place beside it then)
                    let same = |w: f32| (has - w).abs() <= 0.15;
                    if !same(want) && !(0..9).any(|b| same(cut(family, p + b % 3 - 1, y + b / 3 - 1))) {
                        off += 1;
                    }
                }
            }
            println!("{shape}: {deep} places deep in a fissure, {off} of {} not the generator's", 2 * n);
            assert!(deep > 200 && off < 2 * n / 1000, "{shape}: {deep} deep, {off} of {} not the generator's", 2 * n);
        }
    }
}
