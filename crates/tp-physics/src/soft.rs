//! Deformable spring-mass voxel soft body (`soft.ts`).
//!
//! Represents an elastic/plastic voxel object as a coarse 3D node lattice attached to a rigid
//! carrier body. Impacts kick local node velocities; internal springs restore shape with
//! configurable compliance & damping ratio.

use glam::DVec3;
use rapier3d::prelude::ColliderHandle;
use tp_voxel::SparseVolume;

/// One node in a [`SoftBody`] lattice.
#[derive(Debug, Clone)]
pub struct SoftNode {
    pub grid: [i32; 3],
    pub rest: DVec3,
    pub offset: DVec3,
    pub vel: DVec3,
    pub mass: f64,
    pub min: DVec3,
    pub max: DVec3,
    pub com: DVec3,
    pub collider: Option<ColliderHandle>,
}

/// Spring link between two adjacent [`SoftNode`]s.
#[derive(Debug, Clone, Copy)]
pub struct SoftSpring {
    pub a: usize,
    pub b: usize,
    pub rest_len: f64,
}

/// Deformable voxel lattice attached to a carrier rigid body.
#[derive(Debug, Clone)]
pub struct SoftBody {
    pub cell_voxels: i32,
    pub size: DVec3,
    pub nodes: Vec<SoftNode>,
    pub springs: Vec<SoftSpring>,
    pub stiffness: f64,
    pub damping: f64,
    pub grab_node: Option<(usize, DVec3)>,
}

impl SoftBody {
    pub fn from_volume(vol: &SparseVolume, density: f64, stiffness: f64, damping: f64) -> Self {
        let cell = 16i32;
        let nx = (vol.dims.x + cell - 1) / cell;
        let ny = (vol.dims.y + cell - 1) / cell;
        let nz = (vol.dims.z + cell - 1) / cell;

        let mut nodes = Vec::new();
        let mut grid_map = vec![None::<usize>; (nx * ny * nz).max(1) as usize];

        for gz in 0..nz {
            for gy in 0..ny {
                for gx in 0..nx {
                    let mut count = 0u32;
                    let mut sum = DVec3::ZERO;
                    let mut lo = DVec3::splat(f64::INFINITY);
                    let mut hi = DVec3::splat(f64::NEG_INFINITY);
                    for vz in (gz * cell)..((gz + 1) * cell).min(vol.dims.z) {
                        for vy in (gy * cell)..((gy + 1) * cell).min(vol.dims.y) {
                            for vx in (gx * cell)..((gx + 1) * cell).min(vol.dims.x) {
                                if vol.get(vx, vy, vz) != 0 {
                                    let p = DVec3::new(
                                        (vx as f64 + 0.5) * 0.01,
                                        (vy as f64 + 0.5) * 0.01,
                                        (vz as f64 + 0.5) * 0.01,
                                    );
                                    count += 1;
                                    sum += p;
                                    lo = lo.min(p - DVec3::splat(0.005));
                                    hi = hi.max(p + DVec3::splat(0.005));
                                }
                            }
                        }
                    }
                    if count == 0 {
                        continue;
                    }
                    let mass = (count as f64) * density * 1e-6;
                    let com = sum / (count as f64);
                    let idx = nodes.len();
                    grid_map[(gx + nx * (gy + ny * gz)) as usize] = Some(idx);
                    nodes.push(SoftNode {
                        grid: [gx, gy, gz],
                        rest: com,
                        offset: DVec3::ZERO,
                        vel: DVec3::ZERO,
                        mass,
                        min: lo,
                        max: hi,
                        com,
                        collider: None,
                    });
                }
            }
        }

        let mut springs = Vec::new();
        for a in 0..nodes.len() {
            let [gx, gy, gz] = nodes[a].grid;
            for [dx, dy, dz] in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
                let bx = gx + dx;
                let by = gy + dy;
                let bz = gz + dz;
                if bx < nx && by < ny && bz < nz {
                    if let Some(b) = grid_map[(bx + nx * (by + ny * bz)) as usize] {
                        let rest_len = (nodes[b].rest - nodes[a].rest).length();
                        springs.push(SoftSpring { a, b, rest_len });
                    }
                }
            }
        }

        Self {
            cell_voxels: cell,
            size: DVec3::new(
                vol.dims.x as f64 * 0.01,
                vol.dims.y as f64 * 0.01,
                vol.dims.z as f64 * 0.01,
            ),
            nodes,
            springs,
            stiffness: stiffness.max(10.0),
            damping: damping.max(0.1),
            grab_node: None,
        }
    }

    /// Apply a local impact velocity kick around `local_pt` (metres).
    pub fn kick(&mut self, local_pt: DVec3, local_impulse: DVec3) {
        for n in &mut self.nodes {
            let d = (n.rest + n.offset - local_pt).length();
            let w = (-d * d / 0.09).exp();
            if w > 0.05 && n.mass > 1e-6 {
                n.vel += local_impulse * (w / n.mass);
            }
        }
    }

    /// Integrate internal spring restoration and damping for one step `dt`.
    pub fn step(&mut self, dt: f64) {
        if self.nodes.is_empty() || dt <= 0.0 {
            return;
        }
        let mut forces = vec![DVec3::ZERO; self.nodes.len()];
        // Shape-retention anchor springs.
        for (i, n) in self.nodes.iter().enumerate() {
            forces[i] -= n.offset * self.stiffness + n.vel * self.damping;
        }
        // Structural springs between adjacent nodes.
        for s in &self.springs {
            let pa = self.nodes[s.a].rest + self.nodes[s.a].offset;
            let pb = self.nodes[s.b].rest + self.nodes[s.b].offset;
            let d = pb - pa;
            let len = d.length();
            if len > 1e-6 {
                let f = (d / len) * ((len - s.rest_len) * self.stiffness * 0.5);
                forces[s.a] += f;
                forces[s.b] -= f;
            }
        }
        if let Some((gi, target)) = self.grab_node {
            if let Some(n) = self.nodes.get(gi) {
                forces[gi] += (target - (n.rest + n.offset)) * (self.stiffness * 2.0);
            }
        }
        for (i, n) in self.nodes.iter_mut().enumerate() {
            let inv_m = 1.0 / n.mass.max(0.05);
            n.vel += forces[i] * (inv_m * dt);
            n.offset += n.vel * dt;
            // Clamp maximum elastic stretch to 20 cm.
            let len = n.offset.length();
            if len > 0.20 {
                n.offset *= 0.20 / len;
                n.vel *= 0.5;
            }
        }
    }

    /// Clear node ringing when the carrier body goes to sleep.
    pub fn clear_velocities(&mut self) {
        for n in &mut self.nodes {
            n.vel = DVec3::ZERO;
        }
    }
}
