//! The characters' cloth (`tp_scene::models::cloth`, `docs/architecture/characters.md`), hung and drawn on the GPU (`cloth.wgsl`): at each image the part
//! that carries it and the limbs it rests on are told where they are, its grid is stepped by the time gone since the last one, and its surface is
//! carried by the grid into the same form as a skin's (`skins.rs`), which draws it and casts its shadow. Nothing is read back, nothing is sent: each
//! machine has its own.

use std::sync::Arc;

use glam::{DQuat, DVec3};
use tp_scene::models::cloth::{Capsule, ClothRest, MAX_CAPSULES, MAX_WIDE};
use tp_scene::models::skin::Shares;
use wgpu::util::DeviceExt;

use crate::programs::Programs;
use crate::error::RenderError;
use crate::shaders::ShaderLibrary;

/// A substep of the simulation at most (s), and how many an image takes at most.
const STEP: f64 = 1.0 / 240.0;
const STEPS: i32 = 8;
/// The substeps in which a cloth laid at rest is brought to its wearer as it stands, its limbs coming from where they were at rest: a thigh held out
/// takes the cloth up with it, none starts through it.
const LAID: i32 = 24;
/// A gap between two images after which a cloth is laid at rest again (s), and the move of its wearer in one (m) that carries it there at once.
const LOST: f64 = 0.25;
const JUMP: f64 = 2.0;

/// A cloth of a model, the same for all who wear it.
pub struct ClothModel {
    pub rest: ClothRest,
    pub pin: usize,
    pub part: String,
    wind: f64,
    stiffness: f64,
    strands: bool,
    damping: f64,
    /// (1/s²)
    shape: f64,
    inertia: f64,
    rest_buf: wgpu::Buffer,
    clear_buf: wgpu::Buffer,
    corners: wgpu::Buffer,
    pub faces: wgpu::Buffer,
    pub face_count: u32,
}

/// One worn by an actor.
pub struct ClothWorn {
    pub model: Arc<ClothModel>,
    uniform: wgpu::Buffer,
    nodes: wgpu::Buffer,
    pub posed: wgpu::Buffer,
    simulate: wgpu::BindGroup,
    drape: wgpu::BindGroup,
    last: Option<Last>,
}

/// A cloth's last image.
struct Last {
    pin: Pose,
    /// Its capsules' ends.
    ends: Vec<[DVec3; 2]>,
    /// How far its wearer's skin had taken each node of its first row from where the carrying part alone has it (m, in that part).
    lean: Vec<DVec3>,
    time: f64,
}

/// Where a part is: its corner and its turn.
pub type Pose = (DVec3, DQuat);

/// What a cloth's image is told.
pub struct ClothFrame<'a> {
    pub eye: DVec3,
    pub time: f64,
    /// Each part of its wearer: where it is (none: gone), its corner in the model's box.
    pub parts: &'a [(Option<Pose>, [i32; 3])],
    /// The parts still of one piece have the same number.
    pub group: &'a [u8],
    /// The lowest point of its wearer (m): the ground it stands on.
    pub ground: f64,
    /// The wind there (m/s).
    pub wind: DVec3,
}

pub struct ClothPipes {
    simulate: wgpu::ComputePipeline,
    drape: wgpu::ComputePipeline,
}

const CELL: f64 = 0.01;

/// How far from where part `pin` alone has it the skin takes point `p` of the model's box (cells), moved by `shares` (m, in that part): skin_pose.wgsl's
/// blend.
fn lean(f: &ClothFrame, pin: usize, shares: &Shares, p: [f64; 3]) -> DVec3 {
    let Some(&(Some((at, turn)), lo)) = f.parts.get(pin) else { return DVec3::ZERO };
    let x = DVec3::from_array(p) * CELL;
    let (mut real, mut dual) = (DQuat::from_array([0.0; 4]), DQuat::from_array([0.0; 4]));
    for (part, w) in shares.iter() {
        let part = part as usize;
        let Some(&(Some((c, q)), l)) = f.parts.get(part).filter(|_| f.group.get(part) == f.group.get(pin)) else { continue };
        let shift = c - at - q * (DVec3::new(l[0] as f64, l[1] as f64, l[2] as f64) * CELL);
        let w = if q.dot(turn) < 0.0 { -(w as f64) } else { w as f64 };
        real = real + q * w;
        dual = dual + DQuat::from_xyzw(0.5 * shift.x, 0.5 * shift.y, 0.5 * shift.z, 0.0) * q * w;
    }
    let l = real.length();
    if l < 1e-6 {
        return DVec3::ZERO;
    }
    let (real, dual) = (real * (1.0 / l), dual * (1.0 / l));
    let (r, e) = (real.xyz(), dual.xyz());
    let moved = real * x + 2.0 * (real.w * e - dual.w * r + r.cross(e));
    turn.inverse() * (moved - (carried((at, turn), lo, p) - at))
}

/// Point `p` of the model's box (cells) where part `pose`, of corner `lo`, has it.
fn carried(pose: Pose, lo: [i32; 3], p: [f64; 3]) -> DVec3 {
    pose.0 + pose.1 * ((DVec3::from_array(p) - DVec3::new(lo[0] as f64, lo[1] as f64, lo[2] as f64)) * CELL)
}

fn v4(v: DVec3, w: f64) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, w as f32]
}

impl ClothPipes {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        let module = shaders.load(device, "cloth")?;
        let pipe = |label| {
            device.compute_program(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module,
                entry_point: Some(label),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Ok(Self { simulate: pipe("simulate"), drape: pipe("drape") })
    }
}

impl ClothModel {
    pub fn new(device: &wgpu::Device, garment: &tp_scene::models::cloth::Garment, rest: ClothRest) -> Self {
        let buffer = |label, contents: &[u8]| {
            let contents = if contents.is_empty() { &[0u8; 32][..] } else { contents };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage: wgpu::BufferUsages::STORAGE })
        };
        let nodes: Vec<[f32; 8]> = rest
            .nodes
            .iter()
            .map(|n| {
                let (a, o) = (n.at.map(|v| (v * CELL) as f32), n.out.map(|v| v as f32));
                [a[0], a[1], a[2], (n.down * CELL) as f32, o[0], o[1], o[2], 0.0]
            })
            .collect();
        let clear: Vec<f32> = rest.clear.iter().map(|c| c * CELL as f32).collect();
        let corners: Vec<[f32; 8]> =
            rest.corners.iter().map(|c| [c.at[0] * CELL as f32, c.at[1] * CELL as f32, c.at[2] * CELL as f32, c.u, c.v, 0.0, 0.0, 0.0]).collect();
        let c = &garment.cloth;
        Self {
            pin: garment.pin,
            part: garment.cells.name.clone(),
            wind: c.wind,
            stiffness: c.stiffness,
            strands: garment.strands,
            damping: c.damping,
            // (the pull back to its shape against its weight, the same for a short cloth and a long one: at 0.15, it gives way by a third of its length)
            shape: c.shape.unwrap_or(if rest.closed { 0.15 } else { 0.02 }) * 20.0 * 9.81 / (rest.nodes.iter().map(|n| n.down * CELL).fold(0.05, f64::max)),
            inertia: c.inertia,
            rest_buf: buffer("tp-cloth-rest", bytemuck::cast_slice(&nodes)),
            clear_buf: buffer("tp-cloth-clear", bytemuck::cast_slice(&clear)),
            corners: buffer("tp-cloth-corners", bytemuck::cast_slice(&corners)),
            faces: crate::skins::faces_buffer(device, &rest.faces),
            face_count: rest.faces.len() as u32,
            rest,
        }
    }
}

impl ClothWorn {
    pub fn new(device: &wgpu::Device, pipes: &ClothPipes, model: Arc<ClothModel>) -> Self {
        let buffer = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(32) as u64, usage, mapped_at_creation: false })
        };
        use wgpu::BufferUsages as U;
        let uniform = buffer("tp-cloth-u", UNIFORM * 4, U::UNIFORM | U::COPY_DST);
        let nodes = buffer("tp-cloth-nodes", model.rest.nodes.len() * 32, U::STORAGE | U::COPY_SRC);
        let posed = buffer("tp-cloth-posed", model.rest.corners.len() * 16, U::STORAGE | U::COPY_SRC);
        let group = |label, pipe: &wgpu::ComputePipeline, of: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<wgpu::BindGroupEntry> = of.iter().map(|(k, b)| wgpu::BindGroupEntry { binding: *k, resource: b.as_entire_binding() }).collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout: &pipe.get_bind_group_layout(0), entries: &entries })
        };
        let (rest, corners) = (&model.rest_buf, &model.corners);
        Self {
            simulate: group("tp-cloth-simulate", &pipes.simulate, &[(0, &uniform), (1, rest), (2, &model.clear_buf), (3, &nodes)]),
            drape: group("tp-cloth-drape", &pipes.drape, &[(0, &uniform), (1, rest), (2, &model.clear_buf), (4, corners), (5, &posed), (6, &nodes)]),
            uniform,
            nodes,
            posed,
            model,
            last: None,
        }
    }

    /// Its nodes as the last image left them (a test's: positions from its carrying part's corner, m, then speeds).
    pub fn nodes(&self) -> &wgpu::Buffer {
        &self.nodes
    }

    /// Laid at rest at the next image.
    pub fn forget(&mut self) {
        self.last = None;
    }

    /// This image told (before [`Self::encode`]): false when the part that carries it is gone.
    pub fn tell(&mut self, queue: &wgpu::Queue, f: &ClothFrame) -> bool {
        let m = &self.model;
        let [nu, nv] = m.rest.grid;
        let Some(&(Some(pin), pin_lo)) = f.parts.get(m.pin) else { return false };
        let ends: Vec<[DVec3; 2]> = m
            .rest
            .capsules
            .iter()
            .map(|c| match f.parts.get(c.part) {
                Some(&(Some(p), lo)) => [carried(p, lo, c.a), carried(p, lo, c.b)],
                // (a limb gone: far under, it holds nothing off)
                _ => [pin.0 - DVec3::Y * 1e3; 2],
            })
            .collect();
        // (an image drawn again, its time a hair before the last one's: the same)
        let gone = self.last.as_ref().map_or(f64::INFINITY, |l| f.time - l.time);
        let gone = if (-0.02..0.0).contains(&gone) { 0.0 } else { gone };
        let lost = !(0.0..=LOST).contains(&gone) || self.last.as_ref().is_some_and(|l| l.pin.0.distance(pin.0) > JUMP);
        let leans: Vec<DVec3> = m.rest.sewn.iter().zip(&m.rest.nodes).map(|(s, n)| lean(f, m.pin, s, n.at)).collect();
        let now = Last { pin, ends, lean: leans, time: f.time };
        let was = self.last.take().filter(|_| !lost).unwrap_or_else(|| Last {
            pin,
            ends: m.rest.capsules.iter().map(|c| [carried(pin, pin_lo, c.a), carried(pin, pin_lo, c.b)]).collect(),
            lean: vec![DVec3::ZERO; nu],
            time: f.time,
        });
        let before = was.pin;
        let steps = if lost { LAID } else { ((gone / STEP).ceil() as i32).min(STEPS) };
        let dt = if steps > 0 && !lost { gone / steps as f64 } else { STEP };
        // (the nodes told from the carrying part's corner, where it is now: no large number on the GPU, wherever the world's origin is)
        let origin = pin.0;
        let corner = |p: Pose| carried(p, pin_lo, [0.0; 3]) - origin;
        let mut u = [0f32; UNIFORM];
        let topology = if m.strands { 2 } else { i32::from(m.rest.closed) };
        let ints = [nu as i32, nv as i32, topology, steps].map(|v| f32::from_bits(v as u32));
        let held = (m.rest.half + 0.3) * CELL;
        let count = m.rest.capsules.len().min(MAX_CAPSULES);
        let head = [
            ints,
            [
                dt as f32,
                (-m.damping * 8.0 * dt).exp() as f32,
                (0.25 + 0.75 * m.stiffness) as f32,
                (m.shape * dt * dt).min(0.5) as f32,
            ],
            v4(f.wind, f.time % 1000.0),
            v4(before.0 - origin, 1.0 - m.inertia),
            [(f.ground - origin.y + held) as f32, held as f32, count as f32, if lost { 1.0 } else { 0.0 }],
            before.1.to_array().map(|v| v as f32),
            v4(corner(before), 0.0),
            pin.1.to_array().map(|v| v as f32),
            v4(corner(pin), 0.0),
            v4(origin - f.eye, m.wind * 8.0),
        ];
        for (k, v) in head.iter().enumerate() {
            u[4 * k..4 * k + 4].copy_from_slice(v);
        }
        for (k, (c, (now, was))) in m.rest.capsules.iter().zip(now.ends.iter().zip(&was.ends)).take(MAX_CAPSULES).enumerate() {
            let Capsule { ra, rb, .. } = *c;
            for (i, (p, r)) in [(was[0], ra), (was[1], rb), (now[0], ra), (now[1], rb)].into_iter().enumerate() {
                let o = 4 * (HEAD + 4 * k + i);
                u[o..o + 4].copy_from_slice(&v4(p - origin, r * CELL));
            }
        }
        for (k, (now, was)) in now.lean.iter().zip(&was.lean).take(MAX_WIDE).enumerate() {
            let o = 4 * (HEAD + 4 * MAX_CAPSULES + 2 * k);
            u[o..o + 4].copy_from_slice(&v4(*was, 0.0));
            u[o + 4..o + 8].copy_from_slice(&v4(*now, 0.0));
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&u));
        self.last = Some(now);
        true
    }

    /// The grids of `worn` stepped, then their surfaces carried, in a compute pass (all the grids first: side by side on the GPU, no one waits for
    /// another's surface).
    pub fn encode(worn: &[&Self], pipes: &ClothPipes, pass: &mut wgpu::ComputePass) {
        pass.set_pipeline(&pipes.simulate);
        for w in worn {
            pass.set_bind_group(0, &w.simulate, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        pass.set_pipeline(&pipes.drape);
        for w in worn {
            pass.set_bind_group(0, &w.drape, &[]);
            pass.dispatch_workgroups((w.model.rest.corners.len() as u32).div_ceil(64), 1, 1);
        }
    }
}

/// The uniform's numbers: its head's rows of four, then four a capsule, then two a node of its first row.
const HEAD: usize = 10;
const UNIFORM: usize = 4 * (HEAD + 4 * MAX_CAPSULES + 2 * MAX_WIDE);

/// The wind at `(x, z)` as the frame's shaders have it (`grass.wgsl:windAt`), m/s; where there is none, outdoors, a breath of air that turns.
pub fn wind_at(p: &crate::params::GpuParams, x: f64, z: f64, time: f64, indoor: bool) -> DVec3 {
    let (w, f) = (p.wind.map(f64::from), p.wind_phase.map(f64::from));
    if w[0] == 0.0 && w[1] == 0.0 {
        let a = 0.11 * time;
        return if indoor { DVec3::ZERO } else { DVec3::new(a.cos(), 0.0, a.sin()) * (0.9 + 0.5 * (0.7 * time).sin()) };
    }
    let along = 1.0 + w[2] * 0.5 * ((-0.0487174 * x - 0.0232669 * z + f[0]).sin() + (-0.0335107 * x - 0.0077273 * z + f[1]).sin());
    let across = w[2] * 0.25 * ((0.0190941 * x - 0.0290014 * z + f[2]).sin() + (-0.0431115 * x - 0.0414326 * z + f[3]).sin());
    DVec3::new(w[0] * along - w[1] * across, 0.0, w[1] * along + w[0] * across)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloth_transport_precedes_neighbour_reads_and_the_velocity_baseline() {
        let shader = include_str!("../../../shaders/cloth.wgsl");
        ShaderLibrary::validate_wgsl("cloth", shader).unwrap();
        let body = shader.split_once("fn simulate(").unwrap().1.split_once("fn drape(").unwrap().0;
        let (start, step) = body.split_once("for (var s = 0; s < steps; s++)").unwrap();
        assert_eq!(body.matches("C.shift.xyz").count(), 1);
        assert!(start.contains("if (steps == 0) { carry(k, C.at0.xyz, C.turn0, C.at1.xyz, C.turn1); }"));
        let (move_nodes, predict) = step.split_once("workgroupBarrier();").unwrap();
        assert!(move_nodes.contains("if (!laid)"));
        assert!(move_nodes.contains("carry(k, beforeAt, beforeTurn, at, turn)"));
        assert!(move_nodes.contains("beforeAt = at; beforeTurn = turn;"));
        assert!(predict.contains("nodes[k].at = vec4f(p, 0.0);"));
        assert!(predict.contains("mix(q.a0.xyz, q.a1.xyz, f)"));
    }

    /// The translation-only case. A node initially on the back of a moving
    /// capsule must not start on the inside before the contact projection.
    #[test]
    fn a_moving_support_does_not_run_a_frame_ahead_of_its_capsule() {
        let radius = 0.09;
        let speed = 6.0;
        let share = 0.5;
        for hz in [30, 60, 120] {
            let frame = speed / f64::from(hz);
            let steps = ((frame / speed / STEP).round() as i32).min(STEPS);
            let first = frame / f64::from(steps);
            let old_penetration = (frame * share - first).max(0.0);
            let mut p = -frame - radius;
            let mut from = -frame;
            for step in 1..=steps {
                let to = -frame + frame * f64::from(step) / f64::from(steps);
                p += (to - from) * share;
                assert!(((to - p) - radius - 0.0125 * f64::from(step)).abs() < 1e-8);
                from = to;
            }
            assert!((old_penetration - match hz { 30 => 0.075, 60 => 0.025, _ => 0.0 }).abs() < 1e-8);
            assert!((p + radius + frame * (1.0 - share)).abs() < 1e-8);
        }
    }
}
