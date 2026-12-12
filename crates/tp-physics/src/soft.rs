//! Deformable matter on a rigid carrier (`soft.ts`), line for line.
//!
//! The object is one rigid body (exact mass and inertia) whose colliders are the boxes of a coarse 5 × 4 × 5 node lattice
//! ([`GRID`]). The deformation lives in the body frame: each node is displaced by `u` from its rest position, pulled back by a spring
//! of stiffness 1 / α (the matter's `shape_compliance` α, m/N) with damping ratio ζ, and coupled to its linked neighbours. It is
//! driven by the contact impulses of the node colliders and by the inertial force of the accelerating carrier (−m·a, gravity
//! included): a rubber block squashes on impact, foam sinks under a load, both jiggle and recover. Integration is implicit (stable
//! for any stiffness at 60 Hz).
//!
//! What the lattice reads of the physics comes in as plain inputs ([`SoftCarrier`], [`SoftContacts`]), what it writes goes out as
//! the node colliders' moves: the world binds them to its engine. Sums run in the oracle's order (Invariant #14): the cells' masses
//! in the order its volume visits them (`each`: the bricks of several matters, then the uniform ones, each in its map's order).

use glam::DVec3;
use rapier3d::prelude::ColliderHandle;
use tp_math::{hypot3, js_exp};
use tp_voxel::{BRICK_CELLS, BrickKey, SparseVolume};

/// The lattice's nodes per axis (`deform.ts`'s `GRID`).
pub const GRID: [usize; 3] = [5, 4, 5];

/// The 11 link directions of a node (3 axes, 6 face diagonals, 2 body diagonals), in the oracle's order.
const LINKS: [[i32; 3]; 11] =
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [-1, 1, 0], [1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, 1], [-1, 1, 1]];

/// One node of the lattice (body frame, metres).
#[derive(Debug, Clone)]
pub struct SoftNode {
    pub p: DVec3,
    pub prev: DVec3,
    pub rest: DVec3,
    /// Its displacement and its rate.
    pub u: DVec3,
    pub w: DVec3,
    pub mass: f64,
    pub com: DVec3,
    pub velocity: DVec3,
    /// The box of its voxels (±∞ while it has none).
    pub min: DVec3,
    pub max: DVec3,
    pub collider: Option<ColliderHandle>,
    /// The contact force smoothed over the steps (`None` until its first step).
    pub force: Option<DVec3>,
    /// Where its collider was last placed.
    pub placed: Option<DVec3>,
}

/// A link between two nodes.
#[derive(Debug, Clone, Copy)]
pub struct SoftLink {
    pub a: usize,
    pub b: usize,
    pub length: f64,
    pub broken: bool,
}

/// The nodes with matter and their linked neighbours (`live`).
#[derive(Debug, Clone, Default)]
pub struct SoftTopology {
    pub active: Vec<usize>,
    pub neighbours: Vec<Vec<usize>>,
}

/// The carrier as the step reads it: its velocity, rotation (x, y, z, w), translation, and whether it sleeps.
#[derive(Debug, Clone, Copy)]
pub struct SoftCarrier {
    pub velocity: DVec3,
    pub rotation: [f64; 4],
    pub translation: DVec3,
    pub sleeping: bool,
}

/// A contact manifold of a node collider (`contactPair`'s): its solver contacts' points (world), each contact's impulse, its normal,
/// whether the pair is flipped.
#[derive(Debug, Clone)]
pub struct SoftManifold {
    pub points: Vec<DVec3>,
    pub impulses: Vec<f64>,
    pub normal: DVec3,
    pub flipped: bool,
}

/// The contacts of the node colliders after the last rigid step (`contactPairsWith`, `contactPair`).
pub trait SoftContacts {
    /// The manifolds of node `node`'s collider, in the engine's order, each with the key of what it touches (its parent body's
    /// handle, or −1 − its collider's).
    fn each(&self, node: usize, f: &mut dyn FnMut(i64, &SoftManifold));
}

/// No contacts.
pub struct NoContacts;

impl SoftContacts for NoContacts {
    fn each(&self, _: usize, _: &mut dyn FnMut(i64, &SoftManifold)) {}
}

/// What a step gives back: the node colliders to move (node, translation in the body frame), and whether to wake the carrier.
#[derive(Debug, Clone, Default)]
pub struct SoftStep {
    pub moves: Vec<(usize, DVec3)>,
    pub wake: bool,
}

/// Deformable matter on a rigid carrier.
#[derive(Debug, Clone)]
pub struct SoftBody {
    /// The object's voxels.
    pub dims: [i32; 3],
    /// Extent (m), cell of the lattice (m).
    pub size: DVec3,
    pub cell: DVec3,
    pub nodes: Vec<SoftNode>,
    pub links: Vec<SoftLink>,
    /// The node grabbed and where it is pulled to.
    pub grab: Option<(usize, DVec3)>,
    pub stress: f64,
    pub fractures: u32,
    pub revision: u64,
    pub sleeping: bool,
    pub last_velocity: Option<DVec3>,
    /// The object's matter (its compliance and damping) and density scale.
    pub matter: u8,
    pub density_scale: f64,
    /// The object's revision its masses and colliders were made from.
    pub made_of: u64,
    live: Option<SoftTopology>,
}

/// `math.ts`'s `rotate(v, q)`, its very arithmetic.
#[inline]
pub fn rotate_js(v: DVec3, q: [f64; 4]) -> DVec3 {
    let (x, y, z) = (v.x, v.y, v.z);
    let [qx, qy, qz, qw] = q;
    let tx = 2.0 * (qy * z - qz * y);
    let ty = 2.0 * (qz * x - qx * z);
    let tz = 2.0 * (qx * y - qy * x);
    DVec3::new(x + qw * tx + qy * tz - qz * ty, y + qw * ty + qz * tx - qx * tz, z + qw * tz + qx * ty - qy * tx)
}

#[inline]
fn length(v: DVec3) -> f64 {
    hypot3(v.x, v.y, v.z)
}

impl SoftBody {
    /// The lattice of an object of `dims` voxels (`constructor`), its masses from `volume` (`update_mass`, the volume's own order).
    pub fn new(volume: &SparseVolume, matter: u8, density_scale: f64, density: &[f64; 256]) -> Self {
        let dims = [volume.dims.x, volume.dims.y, volume.dims.z];
        let size = DVec3::new(f64::from(dims[0]) * 0.01, f64::from(dims[1]) * 0.01, f64::from(dims[2]) * 0.01);
        let [nx, ny, nz] = GRID;
        let cell = DVec3::new(size.x / nx as f64, size.y / ny as f64, size.z / nz as f64);
        let mut nodes = Vec::with_capacity(nx * ny * nz);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let p = DVec3::new(
                        ((x as f64 + 0.5) / nx as f64) * size.x,
                        ((y as f64 + 0.5) / ny as f64) * size.y,
                        ((z as f64 + 0.5) / nz as f64) * size.z,
                    );
                    nodes.push(SoftNode {
                        p,
                        prev: p,
                        rest: p,
                        u: DVec3::ZERO,
                        w: DVec3::ZERO,
                        mass: 0.0,
                        com: p,
                        velocity: DVec3::ZERO,
                        min: DVec3::splat(f64::INFINITY),
                        max: DVec3::splat(f64::NEG_INFINITY),
                        collider: None,
                        force: None,
                        placed: None,
                    });
                }
            }
        }
        let idx = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
        let mut links = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    for [dx, dy, dz] in LINKS {
                        let (xx, yy, zz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
                        if xx < 0 || yy < 0 || zz < 0 || xx >= nx as i32 || yy >= ny as i32 || zz >= nz as i32 {
                            continue;
                        }
                        let (a, b) = (idx(x, y, z), idx(xx as usize, yy as usize, zz as usize));
                        links.push(SoftLink { a, b, length: length(nodes[a].rest - nodes[b].rest), broken: false });
                    }
                }
            }
        }
        let mut s = Self {
            dims,
            size,
            cell,
            nodes,
            links,
            grab: None,
            stress: 0.0,
            fractures: 0,
            revision: 0,
            sleeping: false,
            last_velocity: None,
            matter,
            density_scale,
            made_of: 0,
            live: None,
        };
        s.update_mass(volume, density);
        s
    }

    /// The nodes with matter.
    pub fn active_nodes(&self) -> impl Iterator<Item = &SoftNode> {
        self.nodes.iter().filter(|n| n.mass > 0.0)
    }

    /// The nodes' positions in `f32`, as the drawing reads them (`positions`).
    pub fn positions(&self) -> Vec<f32> {
        self.nodes.iter().flat_map(|n| [n.p.x as f32, n.p.y as f32, n.p.z as f32]).collect()
    }

    /// The node nearest `local` grabbed, pulled toward it (`beginGrab`).
    pub fn begin_grab(&mut self, local: DVec3) {
        self.sleeping = false;
        let (mut d, mut index) = (f64::INFINITY, 0);
        for (i, n) in self.nodes.iter().enumerate() {
            if n.mass <= 0.0 {
                continue;
            }
            let l = length(n.p - local);
            if l < d {
                d = l;
                index = i;
            }
        }
        self.grab = Some((index, local));
    }

    /// Links crossed by a cut stop coupling their nodes (`cut`).
    pub fn cut(&mut self, center: DVec3, radius: f64) {
        for c in &mut self.links {
            if c.broken {
                continue;
            }
            let (a, b) = (self.nodes[c.a].rest, self.nodes[c.b].rest);
            let ab = b - a;
            let along = 0.0 + ab.x * (center.x - a.x) + ab.y * (center.y - a.y) + ab.z * (center.z - a.z);
            let u = (along / (c.length * c.length)).min(1.0).max(0.0);
            if length(a + ab * u - center) < radius {
                c.broken = true;
                self.fractures += 1;
            }
        }
        self.live = None;
    }

    /// The nodes' masses, centres of mass and boxes from the volume's cells (`updateMass`), visited as the oracle's volume visits them:
    /// its bricks of several matters then its uniform bricks, each in ascending key order (the order a volume built whole keeps).
    pub fn update_mass(&mut self, volume: &SparseVolume, density: &[f64; 256]) {
        let mut bricks: Vec<u32> = volume.bricks.keys().map(|k| k.0).collect();
        bricks.sort_unstable();
        let mut uniform: Vec<u32> = volume.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, _)| k.0).collect();
        uniform.sort_unstable();
        self.update_mass_in_order(volume, density, &bricks, &uniform);
    }

    /// [`Self::update_mass`] with the order of the volume's bricks given (an edited volume's insertion order).
    pub fn update_mass_in_order(&mut self, volume: &SparseVolume, density: &[f64; 256], bricks: &[u32], uniform: &[u32]) {
        let mut sums = vec![DVec3::ZERO; self.nodes.len()];
        for n in &mut self.nodes {
            n.mass = 0.0;
            n.min = DVec3::splat(f64::INFINITY);
            n.max = DVec3::splat(f64::NEG_INFINITY);
        }
        let scale = 1e-6 * self.density_scale;
        let dims = self.dims;
        let mut add = |x: i32, y: i32, z: i32, m: u8| {
            let p = [x, y, z];
            let c: [usize; 3] = [0, 1, 2]
                .map(|a| ((f64::from(p[a]) / f64::from(dims[a])) * GRID[a] as f64).floor().min(GRID[a] as f64 - 1.0) as usize);
            let i = c[0] + GRID[0] * (c[1] + GRID[1] * c[2]);
            let n = &mut self.nodes[i];
            let w = density[m as usize] * scale;
            n.mass += w;
            for a in 0..3 {
                let pa = f64::from(p[a]);
                sums[i][a] += w * (pa + 0.5) * 0.01;
                n.min[a] = n.min[a].min(pa * 0.01);
                n.max[a] = n.max[a].max((pa + 1.0) * 0.01);
            }
        };
        // (a brick's cells with matter, whichever way the volume keeps it: a uniform brick's 4 096, as the oracle's `each`)
        for &key in bricks.iter().chain(uniform) {
            let (bx, by, bz) = (((key & 1023) * 16) as i32, (((key >> 10) & 1023) * 16) as i32, ((key >> 20) * 16) as i32);
            if let Some(b) = volume.bricks.get(&BrickKey(key)) {
                for i in 0..BRICK_CELLS {
                    let m = b.cells[i];
                    if m != 0 {
                        add(bx + (i & 15) as i32, by + ((i >> 4) & 15) as i32, bz + (i >> 8) as i32, m);
                    }
                }
                continue;
            }
            let m = volume.uniform_at(BrickKey(key));
            if m == 0 {
                continue;
            }
            for i in 0..BRICK_CELLS {
                add(bx + (i & 15) as i32, by + ((i >> 4) & 15) as i32, bz + (i >> 8) as i32, m);
            }
        }
        for (n, sum) in self.nodes.iter_mut().zip(&sums) {
            n.com = if n.mass != 0.0 { *sum / n.mass } else { n.rest };
        }
        for c in &mut self.links {
            if !c.broken && (self.nodes[c.a].mass == 0.0 || self.nodes[c.b].mass == 0.0) {
                c.broken = true;
                self.fractures += 1;
            }
        }
        self.live = None;
    }

    /// The topology to be made again (`topologyChanged`).
    pub fn topology_changed(&mut self) {
        self.live = None;
    }

    /// The nodes with matter and their neighbours over unbroken links (`refreshTopology`).
    pub fn refresh_topology(&mut self) -> &SoftTopology {
        let mut neighbours = vec![Vec::new(); self.nodes.len()];
        for c in &self.links {
            if !c.broken && self.nodes[c.a].mass != 0.0 && self.nodes[c.b].mass != 0.0 {
                neighbours[c.a].push(c.b);
                neighbours[c.b].push(c.a);
            }
        }
        let active = (0..self.nodes.len()).filter(|&i| self.nodes[i].mass > 0.0).collect();
        self.live.insert(SoftTopology { active, neighbours })
    }

    /// The box of a node relative to its rest position: its collider's offset in the body frame (`colliderOffset`).
    pub fn collider_offset(n: &SoftNode) -> DVec3 {
        (n.min + n.max) * 0.5 - n.rest
    }

    /// The deformation advanced by `dt` before the rigid step (`step`): the carrier as it is, `contacts` those of the last rigid
    /// step; `compliance` and `damping_ratio` the matter's (`shapeCompliance` 1e-3 and `dampingRatio` 0.3 by default). Gives back the
    /// colliders to move and whether to wake the carrier.
    pub fn step(&mut self, dt: f64, carrier: &SoftCarrier, contacts: &dyn SoftContacts, compliance: f64, zeta: f64) -> SoftStep {
        let mut out = SoftStep::default();
        if self.live.is_none() {
            self.refresh_topology();
        }
        let live = self.live.take().unwrap_or_default();
        let (active, neighbours) = (&live.active, &live.neighbours);
        let velocity = carrier.velocity;
        // (a dent at rest is not motion: only a deforming lattice keeps the carrier awake)
        let moving = active.iter().any(|&i| length(self.nodes[i].w) > 2e-3);
        self.sleeping = carrier.sleeping && self.grab.is_none() && !moving;
        if self.sleeping {
            self.last_velocity = Some(velocity);
            self.live = Some(live);
            return out;
        }
        // (the frame's acceleration over the last step; the nodes feel gravity minus it)
        let q = carrier.rotation;
        let inv = [-q[0], -q[1], -q[2], q[3]];
        let last = self.last_velocity.unwrap_or(velocity);
        let accel = DVec3::new((velocity.x - last.x) / dt, (velocity.y - last.y) / dt, (velocity.z - last.z) / dt);
        let inertial = rotate_js(DVec3::new(-accel.x, -9.81 - accel.y, -accel.z), inv);
        self.last_velocity = Some(velocity);
        let couple = 0.3 / compliance;
        let mut force = vec![DVec3::ZERO; active.len()];
        // (the contact impulses of the last rigid step, in the body frame, per touching body: its force spread over the nodes by
        // their distance to all its contact points, a Gaussian of one cell)
        let mut touching: Vec<(i64, DVec3, Vec<DVec3>)> = Vec::new();
        let origin = carrier.translation;
        let to_local = |p: DVec3| rotate_js(DVec3::new(p.x - origin.x, p.y - origin.y, p.z - origin.z), inv);
        for &i in active {
            if self.nodes[i].collider.is_none() {
                continue;
            }
            contacts.each(i, &mut |key, m| {
                let count = m.points.len();
                if count == 0 {
                    return;
                }
                let mut impulse = 0.0;
                for &c in &m.impulses {
                    impulse += c;
                }
                let t = match touching.iter().position(|t| t.0 == key) {
                    Some(t) => t,
                    None => {
                        touching.push((key, DVec3::ZERO, Vec::new()));
                        touching.len() - 1
                    }
                };
                let n = m.normal;
                let s = ((if m.flipped { 1.0 } else { -1.0 }) * impulse) / dt;
                let f = rotate_js(DVec3::new(n.x * s, n.y * s, n.z * s), inv);
                let t = &mut touching[t];
                t.1.x += f.x;
                t.1.y += f.y;
                t.1.z += f.z;
                for &p in &m.points {
                    t.2.push(to_local(p));
                }
            });
        }
        let cm = self.cell.x.max(self.cell.y).max(self.cell.z);
        let sigma2 = cm * cm;
        for (_, tf, points) in &touching {
            let weights: Vec<f64> = active
                .iter()
                .map(|&i| {
                    let mut w = 0.0;
                    for p in points {
                        let d = self.nodes[i].rest - *p;
                        w += js_exp(-(d.x * d.x + d.y * d.y + d.z * d.z) / sigma2);
                    }
                    w
                })
                .collect();
            let mut total = 0.0;
            for &w in &weights {
                total += w;
            }
            if total > 0.0 {
                for (k, &w) in weights.iter().enumerate() {
                    force[k].x += (tf.x * w) / total;
                    force[k].y += (tf.y * w) / total;
                    force[k].z += (tf.z * w) / total;
                }
            }
        }
        if let Some((gi, target)) = self.grab {
            if self.nodes[gi].mass != 0.0 {
                let n = &self.nodes[gi];
                let pull = target - (n.rest + n.u);
                let l = length(pull);
                let f = pull * (2000.0 * n.mass).min(400.0 / if l != 0.0 { l } else { 1.0 });
                if let Some(k) = active.iter().position(|&a| a == gi) {
                    force[k] += f;
                }
            }
        }
        let blend = if length(velocity) > 0.3 || length(accel) > 20.0 { 0.6 } else { 0.08 };
        let mut stress = 0.0f64;
        let cell = [self.cell.x, self.cell.y, self.cell.z];
        let mut next: Vec<(DVec3, DVec3)> = Vec::with_capacity(active.len());
        for (k, &i) in active.iter().enumerate() {
            let n = &self.nodes[i];
            let m = n.mass;
            // (the rest spring plus half of each neighbour coupling, all treated implicitly; the neighbours' displacements enter as
            // known forces)
            let stiffness = 1.0 / compliance + (neighbours[i].len() as f64 * couple) / 2.0;
            let c = 2.0 * zeta * (stiffness * m).sqrt();
            let mut smoothed = n.force.unwrap_or(DVec3::ZERO);
            let fk = force[k];
            smoothed.x += blend * (fk.x - smoothed.x);
            smoothed.y += blend * (fk.y - smoothed.y);
            smoothed.z += blend * (fk.z - smoothed.z);
            let mut f = [smoothed.x, smoothed.y, smoothed.z];
            for a in 0..3 {
                f[a] += m * inertial[a];
            }
            for &j in &neighbours[i] {
                for a in 0..3 {
                    f[a] += (couple * self.nodes[j].u[a]) / 2.0;
                }
            }
            let (mut w, mut u) = ([0.0f64; 3], [0.0f64; 3]);
            for a in 0..3 {
                // (implicit Euler on m ü = f − k u − c u̇)
                w[a] = (n.w[a] + (dt * (f[a] - stiffness * n.u[a])) / m) / (1.0 + (dt * c) / m + (dt * dt * stiffness) / m);
                let limit = 0.45 * cell[a];
                u[a] = (n.u[a] + dt * w[a]).min(limit).max(-limit);
                if u[a].abs() >= limit {
                    w[a] = 0.0;
                }
                stress = stress.max(u[a].abs() / cell[a]);
            }
            next.push((DVec3::from(u), DVec3::from(w)));
            self.nodes[i].force = Some(smoothed);
        }
        self.stress = stress;
        // (a quasi-static lattice on a slow carrier keeps its colliders: moving them would wake the body every step)
        let settled = length(velocity) < 0.01 && next.iter().all(|(_, w)| w.x.abs() + w.y.abs() + w.z.abs() < 0.02);
        for (k, &i) in active.iter().enumerate() {
            let n = &mut self.nodes[i];
            n.prev = n.p;
            (n.u, n.w) = next[k];
            n.p = n.rest + n.u;
            // (colliders follow the lattice, but sub-millimetre moves are not worth a contact update)
            if n.collider.is_some() && !settled && n.placed.is_none_or(|placed| length(n.p - placed) > 3e-4) {
                let t = n.p + Self::collider_offset(n);
                out.moves.push((i, t));
                n.placed = Some(n.p);
            }
        }
        out.wake = self.grab.is_some();
        self.live = Some(live);
        out
    }

    /// An impulse on the matter (`kick`): the carrier takes it, nearby nodes dent, 2 m/s at most a kick.
    pub fn kick(&mut self, local_point: DVec3, local_impulse: DVec3) {
        for n in &mut self.nodes {
            if n.mass == 0.0 {
                continue;
            }
            let weight = js_exp(-length(n.p - local_point) * 25.0);
            for a in 0..3 {
                n.w[a] += ((local_impulse[a] * weight * 0.5) / n.mass.max(1e-3)).min(2.0).max(-2.0);
            }
        }
    }
}
