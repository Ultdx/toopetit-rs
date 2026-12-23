//! The plants of the terrain leaning in the wind, in the image alone (`docs/architecture/plants.md`): no voxel of theirs is moved. The view's rays go through the
//! leaves near the eye, and a second walk along a bent way (`viewLeaning`, `view_tile_compute.wgsl`) reads each where it stood before the wind moved it. What the
//! world, its queries, the network and a save know of them does not change.

/// How far from the eye they lean at most (m): the heights of the ground kept about it reach no farther.
pub const LEAN_MOST: f32 = 14.0;
/// The ground's heights kept about the eye, a metre apart: how many a side.
const SIDE: i64 = 32;
/// The swings that cross the plants, along the wind and across it (radians a metre), as `leanOf` has them.
const SWINGS: [[f64; 2]; 2] = [[2.0, 1.1], [0.6, 1.7]];
/// The gusts along the wind, over the world (x, z): the water's and the grass's own.
const GUSTS: [[f64; 2]; 2] = [[-0.0487174, -0.0232669], [-0.0335107, -0.0077273]];

/// What the shaders read of it (`P.lean` and the rows after it).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeanRows {
    /// The wind's direction (x, z), how far it moves the top of a blade of grass that sways by 1 (m), how far from the eye it does (m; 0: nowhere).
    pub lean: [f32; 4],
    /// The eye in the ground's heights (x and z in their square, y as they are), how much more a gust's front lays them down.
    pub at: [f32; 4],
    /// The phases of the two swings and of the two gusts now, and at the image before, for the same place.
    pub beat: [f32; 4],
    pub was: [f32; 4],
    /// How much the leaves of the two kinds sway ([`Kinds`]).
    pub swings: [f32; 4],
    /// The ground's heights (world, m), a square of [`SIDE`] that wraps about the eye.
    pub ground: [[f32; 4]; (SIDE * SIDE / 4) as usize],
}

// Safety: `#[repr(C)]`, `f32` arrays alone, no padding.
unsafe impl bytemuck::Zeroable for LeanRows {}
unsafe impl bytemuck::Pod for LeanRows {}

impl Default for LeanRows {
    fn default() -> Self {
        Self { lean: [0.0; 4], at: [0.0; 4], beat: [0.0; 4], was: [0.0; 4], swings: [0.0; 4], ground: [[0.0; 4]; (SIDE * SIDE / 4) as usize] }
    }
}

/// The wind at the eye.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Wind {
    /// (x, z), m/s.
    pub speed: [f32; 2],
    /// How gusty it is, 0 to 1, and the phases of its two gusts along it (`P.windPhase`).
    pub gust: f32,
    pub phases: [f32; 2],
    /// How much the leaves of the two kinds sway.
    pub swings: [f32; 2],
}

/// The plants' matters in two kinds, those that sway the more and the less: each is walked through along its own way (`viewLeaning`), and what the leaves of a kind
/// move is one. A scene whose leaves sway by one or two amounts has them exactly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Kinds {
    pub swings: [f32; 2],
    /// By entry of the palette: 0 still, 1 the first kind, 2 the second.
    pub of: [u8; 256],
}

impl Kinds {
    /// From how much each entry sways.
    pub fn of(sways: &[f32; 256]) -> Self {
        let mut told: Vec<f32> = sways.iter().copied().filter(|s| *s > 0.0).collect();
        told.sort_by(|a, b| b.total_cmp(a));
        told.dedup();
        let mean = |l: &[f32]| if l.is_empty() { 0.0 } else { l.iter().sum::<f32>() / l.len() as f32 };
        // (cut where each differs the least from its kind's)
        let apart = |l: &[f32]| { let m = mean(l); l.iter().map(|s| (s - m).powi(2)).sum::<f32>() };
        let cut = (1..=told.len()).min_by(|&a, &b| (apart(&told[..a]) + apart(&told[a..])).total_cmp(&(apart(&told[..b]) + apart(&told[b..])))).unwrap_or(0);
        let least = cut.checked_sub(1).map_or(f32::INFINITY, |k| told[k]);
        Self { swings: [mean(&told[..cut]), mean(&told[cut..])], of: std::array::from_fn(|e| if sways[e] <= 0.0 { 0 } else if sways[e] >= least { 1 } else { 2 }) }
    }
}

/// What it keeps from one image to the next.
#[derive(Default)]
pub(crate) struct Leaning {
    pub rows: LeanRows,
    /// The corner of the square of heights held (m), and the eye and the time of the last image.
    corner: Option<[i64; 2]>,
    last: Option<([f64; 3], f64)>,
    beat: [f64; 2],
    gusts: [f64; 2],
}

impl Leaning {
    /// Another land: nothing it knows of the ground holds.
    pub fn forget(&mut self) {
        *self = Self::default();
    }

    /// The rows of an image seen from `eye` at `time` (s), the plants leaning up to `reach` (m); `height`: the ground's at a place (none: nothing leans there).
    /// `false`: nothing leans.
    pub fn frame(&mut self, eye: [f64; 3], time: f64, wind: Wind, reach: f32, height: impl Fn(f64, f64) -> Option<f64>) -> bool {
        let speed = f64::from(wind.speed[0].hypot(wind.speed[1]));
        if speed < 0.05 || wind.swings[0] <= 0.0 || reach <= 0.0 {
            self.rows.lean = [0.0; 4];
            self.last = None;
            return false;
        }
        self.look_down(eye, height);
        let d = [f64::from(wind.speed[0]) / speed, f64::from(wind.speed[1]) / speed];
        let on = |v: [f64; 3]| [v[0] * d[0] + v[2] * d[1], v[2] * d[0] - v[0] * d[1]];
        // (as fast as the wind, no faster than a stem swings back)
        let rate = [SWINGS[0][0], 1.2].map(|r| r * speed.min(4.0));
        // (the phases are the eye's: they follow the place it leaves, so that a wind that turns does not make the far plants jump)
        let tau = std::f64::consts::TAU;
        let gusts: [f64; 2] = std::array::from_fn(|k| GUSTS[k][0] * eye[0] + GUSTS[k][1] * eye[2]);
        let phases = wind.phases.map(f64::from);
        let (was, blew) = match self.last {
            Some((e, t)) => {
                let m = on([eye[0] - e[0], 0.0, eye[2] - e[2]]);
                let before: [f64; 2] = std::array::from_fn(|k| self.beat[k] - (SWINGS[k][0] * m[0] + SWINGS[k][1] * m[1]));
                let dt = (time - t).clamp(0.0, 0.25);
                self.beat = std::array::from_fn(|k| before[k] + rate[k] * dt);
                (before, self.gusts)
            }
            None => {
                let m = on(eye);
                self.beat = std::array::from_fn(|k| rate[k] * time - (SWINGS[k][0] * m[0] + SWINGS[k][1] * m[1]));
                (self.beat, phases)
            }
        };
        (self.last, self.gusts) = (Some((eye, time)), phases);
        // (as f32 they keep their precision however long one plays; both by the same turns, the way between them stays short)
        let turns = self.beat.map(|b| (b / tau).floor() * tau);
        let row = |b: [f64; 2], p: [f64; 2]| [(b[0] - turns[0]) as f32, (b[1] - turns[1]) as f32, (gusts[0] + p[0]).rem_euclid(tau) as f32, (gusts[1] + p[1]).rem_euclid(tau) as f32];
        (self.rows.beat, self.rows.was) = (row(self.beat, phases), row(was, blew));
        self.beat = std::array::from_fn(|k| self.beat[k] - turns[k]);
        // (7 cm for the top of a blade of grass in 3.6 m/s, no more than 2.5 times that in a storm)
        self.rows.lean = [d[0] as f32, d[1] as f32, 0.07 * (speed as f32 / 3.6).min(2.5), reach.min(LEAN_MOST)];
        self.rows.swings = [wind.swings[0], wind.swings[1], 0.0, 0.0];
        let side = SIDE as f64;
        self.rows.at = [eye[0].rem_euclid(side) as f32, eye[1] as f32, eye[2].rem_euclid(side) as f32, (0.25 + 1.5 * wind.gust).clamp(0.0, 1.0)];
        true
    }

    /// The heights of the square about the eye, those it did not hold.
    fn look_down(&mut self, eye: [f64; 3], height: impl Fn(f64, f64) -> Option<f64>) {
        let corner = [eye[0].floor() as i64 - SIDE / 2, eye[2].floor() as i64 - SIDE / 2];
        if self.corner == Some(corner) {
            return;
        }
        let held = self.corner.replace(corner);
        for z in corner[1]..corner[1] + SIDE {
            for x in corner[0]..corner[0] + SIDE {
                if held.is_some_and(|h| (h[0]..h[0] + SIDE).contains(&x) && (h[1]..h[1] + SIDE).contains(&z)) {
                    continue;
                }
                let i = (x.rem_euclid(SIDE) + SIDE * z.rem_euclid(SIDE)) as usize;
                self.rows.ground[i >> 2][i & 3] = height(x as f64, z as f64).map_or(1e9, |y| y as f32);
            }
        }
    }
}

/// Where the ray of each pixel met leaves that lean, a bit for each 32nd of the way they lean to, a word for each of the two kinds: `[1, 1]` while nothing leans, the view's programs having it bound.
pub(crate) fn spans_image(device: &wgpu::Device, size: [u32; 2]) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tp-lean-spans"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg32Uint,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

/// The tiles of the image the wind brings leaves to (`leaning_tiles.wgsl`), from what the view's rays went through (`spans_image`).
pub(crate) struct LeanTiles {
    pipe: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    size: [u32; 2],
    pub spans: wgpu::Texture,
    /// Where each tile of 8 x 8 pixels may see some, a word for each of the two kinds.
    pub tiles: wgpu::Buffer,
}

impl LeanTiles {
    pub fn new(device: &wgpu::Device, shaders: &mut crate::ShaderLibrary, size: [u32; 2]) -> Result<Self, crate::RenderError> {
        use crate::programs::Programs;
        let entry = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let buffer = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-lean-tiles-bgl"),
            entries: &[
                entry(0, buffer(wgpu::BufferBindingType::Uniform)),
                entry(1, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Uint, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(2, buffer(wgpu::BufferBindingType::Storage { read_only: false })),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("tp-lean-tiles-pl"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipe = device.compute_program(&wgpu::ComputePipelineDescriptor {
            label: Some("leaning_tiles"),
            layout: Some(&pl),
            module: shaders.load(device, "leaning_tiles")?,
            entry_point: Some("leanTiles"),
            compilation_options: Default::default(),
            cache: None,
        });
        let (spans, tiles) = Self::sized(device, size);
        Ok(Self { pipe, layout, size, spans, tiles })
    }

    fn sized(device: &wgpu::Device, size: [u32; 2]) -> (wgpu::Texture, wgpu::Buffer) {
        let tiles = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-lean-tiles"),
            size: (u64::from(size[0].div_ceil(8) * size[1].div_ceil(8)) * 8).max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        (spans_image(device, size), tiles)
    }

    /// Images of `size` pixels from now on.
    pub fn resize(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        if self.size != size {
            self.size = size;
            (self.spans, self.tiles) = Self::sized(device, size);
        }
    }

    /// From what the rays met to where the tiles may see some (`tiles` cleared before the pass).
    pub fn spread(&self, device: &wgpu::Device, pass: &mut wgpu::ComputePass<'_>, params: &wgpu::Buffer) {
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-lean-tiles-bg"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.spans.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 2, resource: self.tiles.as_entire_binding() },
            ],
        });
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(self.size[0].div_ceil(64), self.size[1].div_ceil(64), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BREEZE: Wind = Wind { speed: [3.0, 4.0], gust: 0.0, phases: [1.0, 2.0], swings: [1.0, 0.0] };

    /// A place's phases, as the shader has them: the two swings', the two gusts'.
    fn phase(l: &Leaning, beat: [f32; 4], place: [f64; 2], eye: [f64; 3], k: usize) -> f64 {
        let p = [place[0] - eye[0], place[1] - eye[2]];
        let [dx, dz] = [f64::from(l.rows.lean[0]), f64::from(l.rows.lean[1])];
        match k {
            0 | 1 => SWINGS[k][0] * (p[0] * dx + p[1] * dz) + SWINGS[k][1] * (p[1] * dx - p[0] * dz) - f64::from(beat[k]),
            _ => GUSTS[k - 2][0] * p[0] + GUSTS[k - 2][1] * p[1] + f64::from(beat[k]),
        }
    }

    #[test]
    fn a_place_keeps_its_phase_as_the_eye_moves() {
        let mut l = Leaning::default();
        // (far from the origin, where a wave read at the place itself would have no fraction left)
        let (a, b, place) = ([40_000.3, 12.0, -7.0], [40_001.7, 12.5, -9.0], [40_003.0, -4.0]);
        assert!(l.frame(a, 100.0, BREEZE, 9.0, |_, _| Some(0.0)));
        let seen: [f64; 4] = std::array::from_fn(|k| phase(&l, l.rows.beat, place, a, k));
        assert!(l.frame(b, 100.0, BREEZE, 9.0, |_, _| Some(0.0)));
        for k in 0..4 {
            for beat in [l.rows.beat, l.rows.was] {
                let turned = (phase(&l, beat, place, b, k) - seen[k]) / std::f64::consts::TAU;
                assert!((turned - turned.round()).abs() < 1e-5, "wave {k}: {turned} turns apart");
            }
        }
        // (and time moves them on, the image before told apart from this one)
        l.frame(b, 100.1, Wind { phases: [1.5, 2.0], ..BREEZE }, 9.0, |_, _| Some(0.0));
        assert!((f64::from(l.rows.beat[0] - l.rows.was[0]) - 2.0 * 4.0 * 0.1).abs() < 1e-3);
        assert!((f64::from(l.rows.beat[2] - l.rows.was[2]).rem_euclid(std::f64::consts::TAU) - 0.5).abs() < 1e-3);
    }

    /// Leaves that sway by two amounts are two kinds, each as it is; by one, one; by more, the nearest together.
    #[test]
    fn the_leaves_are_of_two_kinds_at_most() {
        let of = |told: &[f32]| {
            let mut s = [0.0; 256];
            s[1..=told.len()].copy_from_slice(told);
            let k = Kinds::of(&s);
            (k.swings, k.of[1..=told.len()].to_vec())
        };
        assert_eq!(of(&[0.0]), ([0.0, 0.0], vec![0]));
        assert_eq!(of(&[0.4, 0.4]), ([0.4, 0.0], vec![1, 1]));
        assert_eq!(of(&[0.2, 1.0, 0.0, 0.2]), ([1.0, 0.2], vec![2, 1, 0, 2]));
        let (swings, kinds) = of(&[0.3, 0.9, 1.0, 0.2]);
        assert!((swings[0] - 0.95).abs() < 1e-6 && (swings[1] - 0.25).abs() < 1e-6 && kinds == [2, 1, 1, 2]);
    }

    #[test]
    fn the_heights_about_the_eye_follow_it() {
        let mut l = Leaning::default();
        let ground = |x: f64, z: f64| (x > -20.0).then_some(0.25 * x + 3.0 * z);
        for eye in [[0.4, 0.0, 0.4], [5.6, 0.0, -3.2], [200.0, 0.0, 77.0], [-9.0, 0.0, 77.0]] {
            let asked = std::cell::Cell::new(0);
            let before = l.corner;
            l.frame(eye, 0.0, BREEZE, 9.0, |x, z| {
                asked.set(asked.get() + 1);
                ground(x, z)
            });
            for (dx, dz) in [(-15, -15), (15, 15), (0, 0), (-14, 9)] {
                let (x, z) = (eye[0].floor() as i64 + dx, eye[2].floor() as i64 + dz);
                let i = (x.rem_euclid(SIDE) + SIDE * z.rem_euclid(SIDE)) as usize;
                assert_eq!(l.rows.ground[i >> 2][i & 3], ground(x as f64, z as f64).map_or(1e9, |y| y as f32), "{x}, {z} seen from {eye:?}");
            }
            if before.is_some_and(|b| (b[0] - eye[0] as i64).abs() < 30) {
                assert!(asked.get() < SIDE * SIDE, "those it held are not asked again");
            }
        }
    }

    /// The field itself, run on the card: where `places` (m from the eye, which stands 2 m over a flat ground) are moved to at each of `times`, by leaves that sway by 1.
    fn moved(ctx: &crate::GpuContext, wind: impl Fn(f64) -> Wind, places: &[[f32; 3]], times: &[f64]) -> Vec<Vec<[f32; 3]>> {
        let code = std::fs::read_to_string(crate::ShaderLibrary::default_dir().join("leaning_tiles.wgsl")).unwrap().replace('\r', "");
        let (head, end) = (code.find("@group(0) @binding(1)").unwrap(), code.find("// (the end of the field)").unwrap());
        let field = &code[code.find("fn leanGroundAt(").unwrap()..end];
        let entry = "@group(0) @binding(1) var<storage, read_write> at: array<vec4f>;\n@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) g: vec3u) { at[g.x] = vec4f(leanOf(at[g.x].xyz, P.leanBeat), 0.0); }";
        let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(format!("{}{field}{entry}", &code[..head]).into()) });
        let pipe = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let mut l = Leaning::default();
        let size = 16 * places.len() as u64;
        let buffer = |size: u64, usage| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let params = buffer(crate::params::GPU_PARAMS_SIZE as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let at = buffer(size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let back = buffer(size, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        times
            .iter()
            .map(|&t| {
                assert!(l.frame([0.0, 2.0, 0.0], t, wind(t), LEAN_MOST, |_, _| Some(0.0)));
                let mut p: crate::params::GpuParams = bytemuck::Zeroable::zeroed();
                p.lean = l.rows;
                ctx.queue.write_buffer(&params, 0, bytemuck::bytes_of(&p));
                let rows: Vec<[f32; 4]> = places.iter().map(|p| [p[0], p[1], p[2], 0.0]).collect();
                ctx.queue.write_buffer(&at, 0, bytemuck::cast_slice(&rows));
                let entries = [(0, &params), (1, &at)].map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() });
                let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
                let mut e = ctx.device.create_command_encoder(&Default::default());
                {
                    let mut pass = e.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipe);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(places.len() as u32, 1, 1);
                }
                e.copy_buffer_to_buffer(&at, 0, &back, 0, size);
                ctx.queue.submit([e.finish()]);
                back.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
                ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
                let out = bytemuck::cast_slice::<u8, [f32; 4]>(&back.slice(..).get_mapped_range()).iter().map(|v| [v[0], v[1], v[2]]).collect();
                back.unmap();
                out
            })
            .collect()
    }

    /// In a breeze of 3.6 m/s: a blade's foot holds, its top goes some cm from one side to the other, no less than a bush's; and a gust reaches what is down the wind after the rest.
    #[test]
    fn grass_leans_from_its_foot_and_gusts_cross_it() {
        let Some(ctx) = crate::GpuContext::for_tests() else { return };
        // (the wind along the gusts, which go by at its pace)
        let g = GUSTS[0][0].hypot(GUSTS[0][1]);
        let to = [-GUSTS[0][0] / g, -GUSTS[0][1] / g];
        let wind = |t: f64| {
            let phase = |k: usize| (-(GUSTS[k][0] * to[0] + GUSTS[k][1] * to[1]) * 3.6 * t).rem_euclid(std::f64::consts::TAU) as f32;
            Wind { speed: [3.6 * to[0] as f32, 3.6 * to[1] as f32], gust: 0.3, phases: [phase(0), phase(1)], swings: [1.0, 0.0] }
        };
        let times: Vec<f64> = (0..600).map(|k| f64::from(k) / 60.0).collect();
        let over = |up: f32| [0.0, up - 2.0, 0.0];
        let down = |m: f64| [(m * to[0]) as f32, 0.3 - 2.0, (m * to[1]) as f32];
        let at = moved(&ctx, wind, &[over(0.0), over(0.12), over(0.3), over(1.0), over(2.0), down(-6.0), down(6.0)], &times);
        let along = |k: usize| at.iter().map(|m| f64::from(m[k][0]) * to[0] + f64::from(m[k][2]) * to[1]).collect::<Vec<f64>>();
        let swing = |k: usize| { let a = along(k); a.iter().copied().fold(f64::MIN, f64::max) - a.iter().copied().fold(f64::MAX, f64::min) };
        let told = [0, 1, 2, 3].map(swing);
        println!("from one end to the other: {told:.3?} m at the foot, 12 cm, 30 cm and 1 m up");
        assert!(told[0] < 1e-4 && (0.015..0.04).contains(&told[1]) && (0.04..0.08).contains(&told[2]) && (0.05..0.09).contains(&told[3]), "{told:?}");
        // (12 m farther along the wind: as many seconds later as it takes to go there)
        let (first, then) = (along(5), along(6));
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let alike = |late: usize| {
            let (a, b) = (&first[..first.len() - late], &then[late..]);
            let (ma, mb) = (mean(a), mean(b));
            a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f64>() / a.len() as f64
        };
        let late = (0..300).max_by(|&a, &b| alike(a).total_cmp(&alike(b))).unwrap() as f64 / 60.0;
        println!("a gust 12 m farther: {late:.2} s later");
        assert!((2.6..4.1).contains(&late), "{late} s");
    }

    #[test]
    fn nothing_leans_without_a_wind_or_without_leaves_that_sway() {
        let mut l = Leaning::default();
        for w in [Wind { speed: [0.0; 2], ..BREEZE }, Wind { swings: [0.0; 2], ..BREEZE }] {
            assert!(!l.frame([0.0; 3], 1.0, w, 9.0, |_, _| Some(0.0)) && l.rows == LeanRows::default());
        }
        assert!(!l.frame([0.0; 3], 1.0, BREEZE, 0.0, |_, _| Some(0.0)));
        assert!(l.frame([0.0; 3], 1.0, BREEZE, 99.0, |_, _| Some(0.0)) && l.rows.lean[3] == LEAN_MOST);
    }

    /// The field is told in the shader that draws the plants and in the one that follows them from an image to the next: the same words.
    #[test]
    fn the_field_is_the_same_in_every_shader() {
        let field = |name: &str| {
            let code = std::fs::read_to_string(crate::ShaderLibrary::default_dir().join(name)).expect("the shader").replace('\r', "");
            let from = code.find("fn leanGroundAt(").expect("its field");
            code[from..from + code[from..].find("\n// (the end of the field)").expect("its end")].to_string()
        };
        let one = field("view_tile_compute.wgsl");
        assert_eq!(one, field("view_tile_compute_smooth.wgsl"));
        assert_eq!(one, field("taa.wgsl"));
        assert_eq!(one, field("leaning_tiles.wgsl"));
        for w in SWINGS {
            assert!(one.contains(&format!("{:.1} * a + {:.1} * c", w[0], w[1])), "swing {w:?}");
        }
        for g in GUSTS {
            let told = format!("vec2f({}, {}))", g[0], g[1]);
            let sea = std::fs::read_to_string(crate::ShaderLibrary::default_dir().join("sea.wgsl")).expect("the sea");
            assert!(one.contains(&told) && sea.contains(&told), "gust {g:?}: the water's");
        }
    }
}
