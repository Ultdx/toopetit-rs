//! The plants of the terrain pushed aside by who walks through them, in the image alone (`docs/architecture/plants.md`): no voxel of theirs is moved, the view's rays
//! read the leaves about a body where they stood before it pushed them (`viewParted`, `view_tile_compute.wgsl`). What the world, its queries, the network and a save
//! know of them does not change.

/// The bodies an image counts at most: the nearest to the eye.
pub const PARTINGS_MOST: usize = 8;
/// How far from the eye they still do (m).
const SEEN_TO: f64 = 30.0;
/// The two waves the middle of the gap they leave wanders by, over the world (x, y, z; radians a centimetre), as `unparted` has them: read from the body, they went over the leaves
/// with it, which shivered from one side to the other. Square to each other over the ground, for one of them to cross any way.
const WANDERS: [[f64; 3]; 2] = [[0.066, 0.17, 0.088], [-0.23, 0.41, 0.17]];

/// A body that pushes the plants about it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parting {
    /// Its feet (world, m).
    pub feet: [f64; 3],
    pub height: f64,
    /// How far it pushes the leaves nearest to it, and how far from its middle leaves are still moved (m).
    pub aside: f64,
    pub reach: f64,
    /// How much it pushes: 1 all of `aside`, 0 not at all.
    pub push: f64,
    /// Its way (radians: 0 along +z, a quarter turn along +x): its leaves go to the left or to the right of it, none forward nor back. None: out from its middle.
    /// It must turn a little at a time, and stay when the body goes back the way it came: the gap wanders otherwise for a way and for the opposite one.
    pub way: Option<f64>,
}

impl Parting {
    /// The box of what it moves (world).
    pub(crate) fn bounds(&self) -> [f64; 6] {
        let ([x, y, z], r) = (self.feet, self.reach);
        [x - r, y - 0.2, z - r, x + r, y + self.height + 0.4, z + r]
    }
}

/// Those an image counts, seen from `eye`: the nearest first.
pub(crate) fn seen(all: &[Parting], eye: [f64; 3]) -> Vec<Parting> {
    let far = |p: &Parting| (0..3).map(|k| (p.feet[k] - eye[k]).powi(2)).sum::<f64>();
    let mut near: Vec<Parting> = all.iter().copied().filter(|p| p.push > 0.02 && p.reach > 2.0 * p.aside && far(p) < SEEN_TO * SEEN_TO).collect();
    near.sort_by(|a, b| far(a).total_cmp(&far(b)));
    near.truncate(PARTINGS_MOST);
    near
}

/// The tiles of 8 by 8 pixels of an image of `size` that what they move may be seen in: the first (x, y), and how many each way. `axes`: forward, right and up;
/// `fov`: half the image's height a metre ahead.
pub(crate) fn tiles(seen: &[Parting], eye: [f64; 3], axes: [[f64; 3]; 3], fov: f64, size: [u32; 2]) -> [[u32; 2]; 2] {
    let all = size.map(|s| s.div_ceil(8));
    let half = size.map(|s| s as f64 * 0.5);
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for b in seen.iter().map(Parting::bounds) {
        for k in 0..8 {
            let d = [0, 1, 2].map(|a| b[a + 3 * (k >> a & 1)] - eye[a]);
            let [ahead, right, up] = axes.map(|v| (0..3).map(|a| v[a] * d[a]).sum::<f64>());
            // (a corner beside the eye or behind it: anywhere)
            if ahead < 0.05 {
                return [[0; 2], all];
            }
            let at = [half[0] + right / ahead * half[1] / fov, half[1] - up / ahead * half[1] / fov];
            (0..2).for_each(|a| (lo[a], hi[a]) = (lo[a].min(at[a]), hi[a].max(at[a])));
        }
    }
    // (a pixel or two more: the image is jittered)
    let from = [0, 1].map(|a| (((lo[a] - 2.0) / 8.0).floor().max(0.0) as u32).min(all[a]));
    let to = [0, 1].map(|a| (((hi[a] + 2.0) / 8.0).floor().max(-1.0) + 1.0).min(all[a] as f64) as u32);
    [from, [0, 1].map(|a| to[a].saturating_sub(from[a]))]
}

/// Their rows in the shaders' parameters, in centimetres from the eye (a reach of 0 ends them), after the first tile they reach and the phases of the gap's waves at the eye:
/// counted from there, a wave keeps its precision far from the world's origin.
pub(crate) fn rows(seen: &[Parting], eye: [f64; 3], first: [u32; 2]) -> [[f32; 4]; 1 + 2 * PARTINGS_MOST] {
    let mut out = [[0.0; 4]; 1 + 2 * PARTINGS_MOST];
    let phase = WANDERS.map(|w| (0..3).map(|k| w[k] * eye[k] * 100.0).sum::<f64>().rem_euclid(std::f64::consts::TAU) as f32);
    out[0] = [first[0] as f32, first[1] as f32, phase[0], phase[1]];
    for (p, rows) in seen.iter().zip(out[1..].chunks_exact_mut(2)) {
        let [x, y, z] = [0, 1, 2].map(|k| ((p.feet[k] - eye[k]) * 100.0) as f32);
        rows[0] = [x, y, z, (p.reach * 100.0) as f32];
        // (the direction across its way; none is told by 0, a way across +x by a whole turn. By whole turns alone: brought within a half, its two sides changed places there)
        let across = p.way.map_or(0.0, |w| (-w).rem_euclid(std::f64::consts::TAU) + std::f64::consts::TAU);
        rows[1] = [(p.aside * 100.0) as f32, (p.height * 100.0) as f32, p.push.min(1.0) as f32, across as f32];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const WALKER: Parting = Parting { feet: [0.0; 3], height: 1.75, aside: 0.06, reach: 0.75, push: 1.0, way: Some(0.0) };

    /// The side the leaves go to turns with the way, a little for a little, through whole turns and both ways round; and it is square to it.
    #[test]
    fn the_sides_turn_with_the_way() {
        let side = |way: f64| {
            let across = f64::from(rows(&[Parting { way: Some(way), ..WALKER }], [0.0; 3], [0; 2])[2][3]);
            assert!(across != 0.0, "a way of its own at {way}");
            [across.cos(), across.sin()]
        };
        let step = 0.5f64.to_radians();
        for k in -1500..1500 {
            let way = step * f64::from(k);
            let (a, b) = (side(way), side(way + step));
            assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1.01 * step, "from {way} on, the sides jump: {a:?}, {b:?}");
            assert!((a[0] * way.sin() + a[1] * way.cos()).abs() < 1e-6, "across {way}: {a:?}");
        }
        assert_eq!(rows(&[Parting { way: None, ..WALKER }], [0.0; 3], [0; 2])[2][3], 0.0, "no way of its own");
    }

    /// The gap's waves are the world's: a place has its phases wherever the eye is, far from the origin too; and the shaders count them by the same numbers.
    #[test]
    fn the_gap_wanders_over_the_world() {
        let place = [40_003.12, 7.3, -21_004.45];
        let phases = |eye: [f64; 3]| {
            let row = rows(&[Parting { feet: eye, ..WALKER }], eye, [3, 5])[0];
            assert_eq!(row[..2], [3.0, 5.0]);
            [0, 1].map(|k| (0..3).map(|a| WANDERS[k][a] as f32 * ((place[a] - eye[a]) * 100.0) as f32).sum::<f32>() + row[2 + k])
        };
        let seen = phases([40_000.3, 8.0, -21_007.0]);
        for eye in [[40_001.7, 8.4, -21_004.0], [40_009.0, 5.0, -21_000.9]] {
            for (a, b) in phases(eye).iter().zip(seen) {
                let turned = (a - b) / std::f32::consts::TAU;
                assert!((turned - turned.round()).abs() < 1e-3, "{turned} turns apart from {eye:?}");
            }
        }
        for shader in ["view_tile_compute.wgsl", "view_tile_compute_smooth.wgsl"] {
            let code = std::fs::read_to_string(crate::ShaderLibrary::default_dir().join(shader)).expect("the shader");
            for w in WANDERS {
                assert!(code.contains(&format!("vec3f({}, {}, {})", w[0], w[1], w[2])), "{shader}: the wave {w:?}");
            }
        }
    }

    /// As a body walks by, what is seen at a place stays pushed to the side it was: the shader's own field (`unparted`), run on the card.
    #[test]
    fn a_leaf_keeps_its_side_as_a_body_walks_by() {
        let Some(ctx) = crate::GpuContext::for_tests() else { return };
        let code = std::fs::read_to_string(crate::ShaderLibrary::default_dir().join("view_tile_compute.wgsl")).unwrap().replace('\r', "");
        let field = &code[code.find("override PARTED").unwrap()..code.find("// Where the wind moves the leaves.").unwrap()];
        let entry = "@group(0) @binding(1) var<storage, read_write> at: array<vec4f>;\n@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) g: vec3u) { let p = at[g.x].xyz; findPartings(normalize(p)); at[g.x] = unparted(p); }";
        let head = format!("{}\n}};\n@group(0) @binding(0) var<uniform> P: Params;\n", &code[..code.find("\n};").unwrap()]);
        let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(format!("{head}{field}{entry}").into()) });
        let pipe = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        // (over the way, 16 cm wide and 1.2 m long, from 30 cm to 1.2 m up)
        let places: Vec<[f64; 3]> = (0..33 * 31 * 4).map(|i| [f64::from(i % 33 - 16) * 0.005, 0.3 + 0.3 * f64::from(i / 1023), f64::from(i / 33 % 31 - 15) * 0.04]).collect();
        let size = 16 * places.len() as u64;
        let buffer = |size: u64, usage| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let params = buffer(crate::params::GPU_PARAMS_SIZE as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let at = buffer(size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let entries = [(0, &params), (1, &at)].map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
        let eye = [2.6, 1.7, 0.3];
        for way in [0.0f64, 0.8, 2.0, 3.6] {
            let ([s, c], mut sides, mut moved, mut changed) = ([way.sin(), way.cos()], vec![0.0; places.len()], 0, 0);
            // (1.5 m/s, 60 images a second, the ground going up and down a cm)
            for f in 0..80 {
                let along = 0.025 * f64::from(f) - 1.0;
                let body = Parting { feet: [s * along, 0.01 * (0.3 * f64::from(f)).sin(), c * along], way: Some(way), ..WALKER };
                let mut p: crate::params::GpuParams = bytemuck::Zeroable::zeroed();
                p.partings = rows(&[body], eye, [0; 2]);
                ctx.queue.write_buffer(&params, 0, bytemuck::bytes_of(&p));
                let seen: Vec<[f32; 4]> = places.iter().map(|q| { let [x, y, z] = [c * q[0] + s * q[2], q[1], c * q[2] - s * q[0]]; [x - eye[0], y - eye[1], z - eye[2], 0.0].map(|v| (v * 100.0) as f32) }).collect();
                ctx.queue.write_buffer(&at, 0, bytemuck::cast_slice(&seen));
                let mut e = ctx.device.create_command_encoder(&Default::default());
                {
                    let mut pass = e.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipe);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(places.len() as u32, 1, 1);
                }
                ctx.queue.submit([e.finish()]);
                let bytes = ctx.read_buffer_sync(&at, 0, size).unwrap();
                for ((stood, q), side) in bytemuck::cast_slice::<u8, [f32; 4]>(&bytes).iter().zip(&seen).zip(&mut sides) {
                    let aside = f64::from(q[0] - stood[0]) * c - f64::from(q[2] - stood[2]) * s;
                    if stood[3] > 0.5 && aside.abs() > 0.5 {
                        moved += 1;
                        changed += usize::from(aside * *side < 0.0);
                        *side = aside.signum();
                    }
                }
            }
            println!("a walk along {way}: {changed} changes of side for {moved} places pushed, image after image");
            assert!(moved > 50_000 && changed == 0, "along {way}: {changed} of {moved}");
        }
    }
}
