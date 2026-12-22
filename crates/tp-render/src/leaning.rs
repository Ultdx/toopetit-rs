//! The plants of the terrain leaning in the wind, in the image alone (`docs/architecture/plants.md`): no voxel of theirs is moved. The view's rays go through the
//! leaves near the eye, and a second walk along a bent way (`viewLeaning`, `view_tile_compute.wgsl`) reads each where it stood before the wind moved it. What the
//! world, its queries, the network and a save know of them does not change.

/// How far from the eye they lean at most (m): the heights of the ground kept about it reach no farther.
pub const LEAN_MOST: f32 = 14.0;
/// The ground's heights kept about the eye, a metre apart: how many a side.
const SIDE: i64 = 32;
/// The waves that cross the plants, along the wind and across it (radians a metre), as `leanOf` has them.
const WAVES: [[f64; 2]; 3] = [[0.7, 0.2], [2.0, 1.1], [0.6, 1.7]];

/// What the shaders read of it (`P.lean` and the rows after it).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeanRows {
    /// The wind's direction (x, z), how far it moves the top of a plant (m), how far from the eye it does (m; 0: nowhere).
    pub lean: [f32; 4],
    /// The eye in the ground's heights (x and z in their square, y as they are), the share of the lean that holds between two gusts.
    pub at: [f32; 4],
    /// The waves' phases now, and at the image before, for the same place.
    pub beat: [f32; 4],
    pub was: [f32; 4],
    /// The ground's heights (world, m), a square of [`SIDE`] that wraps about the eye.
    pub ground: [[f32; 4]; (SIDE * SIDE / 4) as usize],
}

// Safety: `#[repr(C)]`, `f32` arrays alone, no padding.
unsafe impl bytemuck::Zeroable for LeanRows {}
unsafe impl bytemuck::Pod for LeanRows {}

impl Default for LeanRows {
    fn default() -> Self {
        Self { lean: [0.0; 4], at: [0.0; 4], beat: [0.0; 4], was: [0.0; 4], ground: [[0.0; 4]; (SIDE * SIDE / 4) as usize] }
    }
}

/// The wind at the eye.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Wind {
    /// (x, z), m/s.
    pub speed: [f32; 2],
    /// Where the long gusts are there: -1 between two, 1 in one.
    pub gust: f32,
    /// The most a leaf of the scene sways (`look.sway`).
    pub sway: f32,
}

/// What it keeps from one image to the next.
#[derive(Default)]
pub(crate) struct Leaning {
    pub rows: LeanRows,
    /// The corner of the square of heights held (m), and the eye and the time of the last image.
    corner: Option<[i64; 2]>,
    last: Option<([f64; 3], f64)>,
    beat: [f64; 3],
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
        if speed < 0.05 || wind.sway <= 0.0 || reach <= 0.0 {
            self.rows.lean = [0.0; 4];
            self.last = None;
            return false;
        }
        self.look_down(eye, height);
        let d = [f64::from(wind.speed[0]) / speed, f64::from(wind.speed[1]) / speed];
        let on = |v: [f64; 3]| [v[0] * d[0] + v[2] * d[1], v[2] * d[0] - v[0] * d[1]];
        // (each wave as fast as the wind, the short ones no faster than a stem swings back)
        let rate = [WAVES[0][0] * speed, WAVES[1][0] * speed.min(4.0), 1.2 * speed.min(4.0)];
        // (the phases are the eye's: they follow the place it leaves, so that a wind that turns does not make the far plants jump)
        let was = match self.last {
            Some((e, t)) => {
                let m = on([eye[0] - e[0], 0.0, eye[2] - e[2]]);
                let before: [f64; 3] = std::array::from_fn(|k| self.beat[k] - (WAVES[k][0] * m[0] + WAVES[k][1] * m[1]));
                let dt = (time - t).clamp(0.0, 0.25);
                self.beat = std::array::from_fn(|k| before[k] + rate[k] * dt);
                before
            }
            None => {
                let m = on(eye);
                self.beat = std::array::from_fn(|k| rate[k] * time - (WAVES[k][0] * m[0] + WAVES[k][1] * m[1]));
                self.beat
            }
        };
        self.last = Some((eye, time));
        // (as f32 they keep their precision however long one plays; both by the same turns, the way between them stays short)
        let tau = std::f64::consts::TAU;
        let turns = self.beat.map(|b| (b / tau).floor() * tau);
        let row = |b: [f64; 3]| [(b[0] - turns[0]) as f32, (b[1] - turns[1]) as f32, (b[2] - turns[2]) as f32, 0.0];
        (self.rows.beat, self.rows.was) = (row(self.beat), row(was));
        self.beat = std::array::from_fn(|k| self.beat[k] - turns[k]);
        let most = (0.02 * speed as f32).min(0.25) * wind.sway.min(1.0);
        self.rows.lean = [d[0] as f32, d[1] as f32, most, reach.min(LEAN_MOST)];
        let side = SIDE as f64;
        self.rows.at = [eye[0].rem_euclid(side) as f32, eye[1] as f32, eye[2].rem_euclid(side) as f32, 0.6 + 0.3 * wind.gust.clamp(-1.0, 1.0)];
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

/// Where the ray of each pixel met leaves that lean, a bit for each 32nd of the way they lean to: `[1, 1]` while nothing leans, the view's programs having it bound.
pub(crate) fn spans_image(device: &wgpu::Device, size: [u32; 2]) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tp-lean-spans"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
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
    /// Where each tile of 8 x 8 pixels may see some, a word each.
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
            size: (u64::from(size[0].div_ceil(8) * size[1].div_ceil(8)) * 4).max(16),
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

    const BREEZE: Wind = Wind { speed: [3.0, 4.0], gust: 0.0, sway: 1.0 };

    /// A place's phase of wave `k`, as the shader has it.
    fn phase(l: &Leaning, beat: [f32; 4], place: [f64; 2], eye: [f64; 3], k: usize) -> f64 {
        let p = [place[0] - eye[0], place[1] - eye[2]];
        let [dx, dz] = [f64::from(l.rows.lean[0]), f64::from(l.rows.lean[1])];
        WAVES[k][0] * (p[0] * dx + p[1] * dz) + WAVES[k][1] * (p[1] * dx - p[0] * dz) - f64::from(beat[k])
    }

    #[test]
    fn a_place_keeps_its_phase_as_the_eye_moves() {
        let mut l = Leaning::default();
        // (far from the origin, where a wave read at the place itself would have no fraction left)
        let (a, b, place) = ([40_000.3, 12.0, -7.0], [40_001.7, 12.5, -9.0], [40_003.0, -4.0]);
        assert!(l.frame(a, 100.0, BREEZE, 9.0, |_, _| Some(0.0)));
        let seen: [f64; 3] = std::array::from_fn(|k| phase(&l, l.rows.beat, place, a, k));
        assert!(l.frame(b, 100.0, BREEZE, 9.0, |_, _| Some(0.0)));
        for k in 0..3 {
            for beat in [l.rows.beat, l.rows.was] {
                let turned = (phase(&l, beat, place, b, k) - seen[k]) / std::f64::consts::TAU;
                assert!((turned - turned.round()).abs() < 1e-5, "wave {k}: {turned} turns apart");
            }
        }
        // (and time moves them on, the image before told apart from this one)
        l.frame(b, 100.1, BREEZE, 9.0, |_, _| Some(0.0));
        assert!((f64::from(l.rows.beat[0] - l.rows.was[0]) - 0.7 * 5.0 * 0.1).abs() < 1e-3);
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

    #[test]
    fn nothing_leans_without_a_wind_or_without_leaves_that_sway() {
        let mut l = Leaning::default();
        for w in [Wind { speed: [0.0; 2], ..BREEZE }, Wind { sway: 0.0, ..BREEZE }] {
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
        for w in WAVES {
            assert!(one.contains(&format!("{:.1} * a + {:.1} * c", w[0], w[1])), "wave {w:?}");
        }
    }
}
