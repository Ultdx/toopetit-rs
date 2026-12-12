//! The particle water's solver without a GPU (a dedicated server's): `water_pbf.wgsl`'s passes in their order, on a thread of their own,
//! behind the same [`WaterGpuBackend`]. The scenes' liquids are some hundreds of particles (a vase, a barrel): a batch takes a few
//! milliseconds.

use glam::{Quat, Vec3};
use rustc_hash::FxHashMap;

use crate::water_particles::{WaterGpuBackend, WaterStepArgs, WaterStepResult};

const GRAVITY: f32 = 9.81;

struct Box3 {
    centre: Vec3,
    half: Vec3,
    rotation: Quat,
}

struct Node {
    lo: Vec3,
    hi: Vec3,
    skip: usize,
    leaf: usize,
}

type Cell = [i32; 3];

/// How far beyond the kernel the neighbours are kept (m): read again once a particle has gone half of it, not at every pass (the shader's
/// grid, made again at each).
const MARGIN: f32 = 0.012;

struct Solver {
    a: WaterStepArgs,
    n: usize,
    dt: f32,
    h2: f32,
    boxes: Vec<Box3>,
    nodes: Vec<Node>,
    pos: Vec<Vec3>,
    vel: Vec<Vec3>,
    calm: Vec<f32>,
    pred: Vec<Vec3>,
    contact: Vec<u32>,
    impulse: Vec<(Vec3, u32)>,
    grid: FxHashMap<Cell, Vec<u32>>,
    /// Each particle's neighbours within the kernel and its margin, and where the particles were when they were read.
    near: Vec<Vec<u32>>,
    read_at: Vec<Vec3>,
}

impl Solver {
    fn new(a: WaterStepArgs) -> Self {
        let n = a.positions.len() / 3;
        let v3 = |l: &[f32], i: usize| Vec3::new(l[3 * i], l[3 * i + 1], l[3 * i + 2]);
        let (pos, vel) = ((0..n).map(|i| v3(&a.positions, i)).collect::<Vec<_>>(), (0..n).map(|i| v3(&a.velocities, i)).collect());
        let nb = (a.box_count as usize).min(a.colliders.len() / 12);
        let at = |i: usize| &a.colliders[12 * i..12 * i + 12];
        let boxes = (0..nb)
            .map(|i| {
                let c = at(i);
                Box3 { centre: Vec3::new(c[0], c[1], c[2]), half: Vec3::new(c[4], c[5], c[6]), rotation: Quat::from_xyzw(c[8], c[9], c[10], c[11]) }
            })
            .collect();
        let nodes = (nb..a.colliders.len() / 12)
            .map(|i| {
                let c = at(i);
                Node { lo: Vec3::new(c[0], c[1], c[2]), hi: Vec3::new(c[4], c[5], c[6]), skip: c[3] as usize, leaf: c[7] as usize }
            })
            .collect();
        let substeps = a.substeps.max(1);
        Self {
            n,
            dt: (a.dt / substeps as f32).max(1e-4),
            h2: a.h * a.h,
            boxes,
            nodes,
            vel,
            calm: a.calm.clone(),
            pred: pos.clone(),
            pos,
            contact: vec![0; n],
            impulse: vec![(Vec3::ZERO, 0); n],
            grid: FxHashMap::default(),
            near: vec![Vec::new(); n],
            read_at: Vec::new(),
            a,
        }
    }

    fn cell(&self, p: Vec3) -> Cell {
        let side = self.a.h + MARGIN;
        [(p.x / side).floor() as i32, (p.y / side).floor() as i32, (p.z / side).floor() as i32]
    }

    fn insert(&mut self) {
        let far = (MARGIN * 0.5).powi(2);
        if self.read_at.len() == self.n && self.pred.iter().zip(&self.read_at).all(|(a, b)| a.distance_squared(*b) < far) {
            return;
        }
        self.read_at.clone_from(&self.pred);
        let reach = (self.a.h + MARGIN).powi(2);
        self.grid.values_mut().for_each(Vec::clear);
        for i in 0..self.n {
            let c = self.cell(self.pred[i]);
            self.grid.entry(c).or_default().push(i as u32);
        }
        for i in 0..self.n {
            let p = self.pred[i];
            let c = self.cell(p);
            let mut l = std::mem::take(&mut self.near[i]);
            l.clear();
            for z in -1..=1 {
                for y in -1..=1 {
                    for x in -1..=1 {
                        if let Some(g) = self.grid.get(&[c[0] + x, c[1] + y, c[2] + z]) {
                            l.extend(g.iter().copied().filter(|&j| j as usize != i && p.distance_squared(self.pred[j as usize]) < reach));
                        }
                    }
                }
            }
            self.near[i] = l;
        }
    }

    /// `friction`: only a surface that holds the liquid up brakes it along itself.
    fn friction(&self, start: Vec3, mut end: Vec3, axis: usize, push: f32, q: Quat) -> Vec3 {
        let mut n = Vec3::ZERO;
        n[axis] = end[axis].signum();
        let depth = push * (q * n).y.max(0.0);
        if depth <= 0.0 {
            return end;
        }
        let mut t = end - start;
        t[axis] = 0.0;
        let l = t.length();
        end -= if l <= self.a.static_friction * depth { t } else { t * (self.a.kinetic_friction * depth / l).min(1.0) };
        end
    }

    /// `collideParticle`.
    fn collide(&mut self, i: usize, friction: bool) {
        let (from, r) = (self.pos[i], self.a.radius);
        let mut to = self.pred[i];
        let mut contact = self.contact[i];
        let mut node = 0;
        while node < self.nodes.len() {
            let n = &self.nodes[node];
            let (lo, hi) = (from.min(to) - r, from.max(to) + r);
            if hi.cmplt(n.lo).any() || lo.cmpgt(n.hi).any() {
                node = n.skip.max(node + 1);
                continue;
            }
            node += 1;
            if n.leaf == 0 {
                continue;
            }
            let b = &self.boxes[n.leaf - 1];
            let reach = b.half.length() + r + (to - from).length();
            let offset = from - b.centre;
            if offset.length_squared() > reach * reach {
                continue;
            }
            let inv = b.rotation.conjugate();
            let (start, mut end) = (inv * offset, inv * (to - b.centre));
            let half = b.half + r;
            let d = end - start;
            let (mut enter, mut leave, mut axis, mut sign, mut valid) = (0.0f32, 1.0f32, None, 0.0f32, true);
            for a in 0..3 {
                if d[a].abs() < 1e-8 {
                    valid &= start[a].abs() <= half[a];
                    continue;
                }
                let (t1, t2) = ((-half[a] - start[a]) / d[a], (half[a] - start[a]) / d[a]);
                if t1.min(t2) > enter {
                    enter = t1.min(t2);
                    axis = Some(a);
                    sign = if d[a] > 0.0 { -1.0 } else { 1.0 };
                }
                leave = leave.min(t1.max(t2));
            }
            let out = match axis.filter(|_| valid && enter <= leave) {
                Some(a) => Some((a, sign)),
                None if end.abs().cmplt(half).all() => {
                    let left = half - start.abs();
                    let mut a = usize::from(left.y < left.x);
                    if left.z < left[a] {
                        a = 2;
                    }
                    Some((a, if start[a] >= 0.0 { 1.0 } else { -1.0 }))
                }
                None => None,
            };
            if let Some((a, sign)) = out {
                let surface = sign * (half[a] + 0.00002);
                let depth = (surface - end[a]).abs();
                end[a] = surface;
                if friction {
                    end = self.friction(start, end, a, depth, b.rotation);
                }
                to = b.centre + b.rotation * end;
                contact = n.leaf as u32;
            }
        }
        if contact > 0 {
            let e = &mut self.impulse[i];
            *e = (e.0 + (to - self.pred[i]) / self.dt, contact);
        }
        self.pred[i] = to;
        self.contact[i] = contact;
    }

    fn pressure(&mut self) {
        let k = -6.0 / (self.h2 * self.a.rho0);
        let lambda: Vec<f32> = (0..self.n)
            .map(|i| {
                let a = self.pred[i];
                let (mut rho, mut sum, mut g) = (1.0f32, 0.0f32, Vec3::ZERO);
                for &j in &self.near[i] {
                    let d = a - self.pred[j as usize];
                    let r2 = d.length_squared();
                    if r2 < self.h2 {
                        let q = 1.0 - r2 / self.h2;
                        rho += q * q * q;
                        let gg = d * (k * q * q);
                        g += gg;
                        sum += gg.length_squared();
                    }
                }
                let denom = sum + g.length_squared() + 1e-6;
                let c = rho / self.a.rho0 - 1.0;
                // (compression solved whole; a share of the tension holds the liquid together)
                if c >= 0.0 { -c / denom } else { -c * self.a.cohesion / (denom + 200.0) }
            })
            .collect();
        let moves: Vec<Vec3> = (0..self.n)
            .map(|i| {
                let a = self.pred[i];
                let mut dx = Vec3::ZERO;
                for &j in &self.near[i] {
                    let d = a - self.pred[j as usize];
                    let r2 = d.length_squared();
                    if r2 < self.h2 {
                        let q = 1.0 - r2 / self.h2;
                        dx += d * ((lambda[i] + lambda[j as usize]) * k * q * q);
                    }
                }
                dx * (0.006 / dx.length().max(1e-6)).min(1.0)
            })
            .collect();
        for (p, m) in self.pred.iter_mut().zip(moves) {
            *p += m;
        }
    }

    fn run(mut self) -> WaterStepResult {
        for _ in 0..self.a.substeps.max(1) {
            for i in 0..self.n {
                self.vel[i].y -= GRAVITY * self.dt;
                self.pred[i] = self.pos[i] + self.vel[i] * self.dt;
                self.contact[i] = 0;
            }
            for i in 0..self.n {
                self.collide(i, true);
            }
            self.insert();
            let iterations = self.a.iterations;
            for it in 0..iterations {
                self.pressure();
                for i in 0..self.n {
                    self.collide(i, false);
                }
                if it + 1 < iterations {
                    self.insert();
                }
            }
            for i in 0..self.n {
                let (p, was) = (self.pred[i], self.pos[i]);
                let mut v = (p - was) / self.dt;
                let speed = v.length();
                // (asleep on its smoothed speed: pressure's jitter averages out and stops)
                let calm = self.calm[i] + (speed - self.calm[i]) * 0.2;
                self.calm[i] = calm;
                if calm < self.a.sleep {
                    self.pred[i] = was;
                    self.vel[i] = Vec3::ZERO;
                    continue;
                }
                if speed > 14.0 {
                    v *= 14.0 / speed;
                }
                self.pos[i] = p;
                self.vel[i] = v;
            }
            self.insert();
            let k = self.a.viscosity / self.a.rho0;
            let vel: Vec<Vec3> = (0..self.n)
                .map(|i| {
                    let a = self.pred[i];
                    let mut dv = Vec3::ZERO;
                    for &j in &self.near[i] {
                        let q = (1.0 - (a - self.pred[j as usize]).length_squared() / self.h2).max(0.0);
                        dv += (self.vel[j as usize] - self.vel[i]) * (q * q * q * k);
                    }
                    self.vel[i] + dv
                })
                .collect();
            self.vel = vel;
        }
        let flat = |l: &[Vec3]| l.iter().flat_map(|v| v.to_array()).collect();
        WaterStepResult {
            positions: flat(&self.pos),
            velocities: flat(&self.vel),
            calm: self.calm,
            impulses: self.impulse.iter().flat_map(|(j, c)| [j.x, j.y, j.z, *c as f32]).collect(),
            contacts: self.contact,
        }
    }
}

/// The solver on a thread of its own (inline where there is none).
#[derive(Default)]
pub struct WaterPbfCpu {
    #[cfg(not(target_arch = "wasm32"))]
    job: Option<std::thread::JoinHandle<WaterStepResult>>,
    #[cfg(target_arch = "wasm32")]
    job: Option<WaterStepResult>,
}

impl WaterGpuBackend for WaterPbfCpu {
    fn is_ready(&self) -> bool {
        true
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn launch(&mut self, args: WaterStepArgs) -> Result<(), String> {
        let job = std::thread::Builder::new().name("tp-fluid".into()).spawn(move || Solver::new(args).run()).map_err(|e| e.to_string())?;
        self.job = Some(job);
        Ok(())
    }
    #[cfg(target_arch = "wasm32")]
    fn launch(&mut self, args: WaterStepArgs) -> Result<(), String> {
        self.job = Some(Solver::new(args).run());
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn poll_result(&mut self) -> Option<Result<WaterStepResult, String>> {
        if self.job.as_ref().is_some_and(std::thread::JoinHandle::is_finished) { self.wait_result() } else { None }
    }
    #[cfg(target_arch = "wasm32")]
    fn poll_result(&mut self) -> Option<Result<WaterStepResult, String>> {
        self.wait_result()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn wait_result(&mut self) -> Option<Result<WaterStepResult, String>> {
        self.job.take().map(|j| j.join().map_err(|_| "the fluid's thread stopped".to_string()))
    }
    #[cfg(target_arch = "wasm32")]
    fn wait_result(&mut self) -> Option<Result<WaterStepResult, String>> {
        self.job.take().map(Ok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::water_particles::{FluidBox, ParticleWater, WATER_STEP_DT, WATER_DEFAULT_RHO0, pack_colliders_bvh};

    /// A column of liquid let go in a box 20 cm wide levels there and keeps its volume.
    #[test]
    fn a_column_levels_in_its_box_and_keeps_its_volume() {
        let wall = |c: [f64; 3], h: [f64; 3]| FluidBox::from_obb(c, h, [0.0, 0.0, 0.0, 1.0], None);
        let boxes = [
            wall([0.0, -0.05, 0.0], [0.2, 0.05, 0.2]),
            wall([-0.11, 0.3, 0.0], [0.01, 0.4, 0.12]),
            wall([0.11, 0.3, 0.0], [0.01, 0.4, 0.12]),
            wall([0.0, 0.3, -0.11], [0.12, 0.4, 0.01]),
            wall([0.0, 0.3, 0.11], [0.12, 0.4, 0.01]),
        ];
        let mut w = ParticleWater::new();
        w.add_fill(glam::DVec3::ZERO, glam::DQuat::IDENTITY, [-0.08, 0.02, -0.08], [0.001, 0.4, 0.08], None);
        let n = w.particles.len();
        let mut positions: Vec<f32> = w.particles.iter().flat_map(|p| p.p.map(|v| v as f32)).collect();
        let (mut velocities, mut calm) = (vec![0.0f32; 3 * n], vec![1.0f32; n]);
        for step in 0..240 {
            let args = WaterStepArgs {
                positions,
                velocities,
                calm,
                dt: WATER_STEP_DT as f32,
                h: (w.spacing * 2.0) as f32,
                rho0: WATER_DEFAULT_RHO0,
                viscosity: w.viscosity as f32,
                iterations: w.iterations,
                substeps: w.substeps,
                radius: w.radius as f32,
                sleep: w.sleep as f32,
                cohesion: w.cohesion as f32,
                static_friction: w.static_friction as f32,
                kinetic_friction: w.kinetic_friction as f32,
                colliders: pack_colliders_bvh(&boxes, [0.0; 3]),
                box_count: boxes.len() as u32,
            };
            let r = Solver::new(args).run();
            (positions, velocities, calm) = (r.positions, r.velocities, r.calm);
            if step % 40 == 39 {
                let mut ys: Vec<f32> = positions.chunks(3).map(|p| p[1]).collect();
                ys.sort_by(f32::total_cmp);
                println!("step {step}: {n} particles, y {:.3} {:.3} {:.3}", ys[0], ys[n / 2], ys[n - 1]);
            }
        }
        // (the volume: each particle's 8 cm³ over the box's 20 x 20 cm)
        let full = n as f32 * 8e-6 / 0.04;
        let mean = positions.chunks(3).map(|p| p[1]).sum::<f32>() / n as f32;
        assert!((mean - full / 2.0).abs() < 0.25 * full, "mean height {mean} of a column {full} high");
        assert!(positions.chunks(3).all(|p| p[0].abs() < 0.1 && p[2].abs() < 0.1 && p[1] > 0.0), "in the box");
    }
}
