//! A character's cloth as the GPU hangs it (`cloth.wgsl`), read back: its first row goes where the skin it is sewn to goes, nothing of it stays in a
//! limb, a thigh raised takes it along, and its wearer carried elsewhere at once has it there at rest. The skirt and the cape of
//! `scenes/models/dressed.vox.json.gz`.

use std::path::Path;
use std::sync::Arc;

use glam::{DQuat, DVec3};
use tp_render::cloth::{ClothFrame, ClothModel, ClothPipes, ClothWorn, Pose};
use tp_render::{GpuContext, ShaderLibrary};
use tp_scene::models::cells::pivots;
use tp_scene::models::cloth::{Capsule, rest};
use tp_scene::models::{ModelData, SceneModelSpec, read_baked};

const CELL: f64 = 0.01;

fn dressed() -> ModelData {
    let file = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes/models/dressed.vox.json.gz"));
    let mut d = read_baked(&std::fs::read(file).unwrap(), "dressed").unwrap().model;
    d.prepare(&SceneModelSpec::default()).unwrap();
    d
}

/// Its wearer: where the model's corner is, how far it turned, and how each part is turned about its joint (what it carries goes with it).
struct Wearer<'a> {
    d: &'a ModelData,
    at: DVec3,
    turn: DQuat,
    bent: Vec<(&'static str, DQuat)>,
}

impl Wearer<'_> {
    fn parts(&self) -> Vec<(Option<Pose>, [i32; 3])> {
        let heads = pivots(self.d);
        // (each part's motion in the model's box, m: p -> q p + t)
        let mut moves: Vec<(DQuat, DVec3)> = Vec::new();
        for (p, part) in self.d.parts.iter().enumerate() {
            let (q, t) = usize::try_from(part.parent).map_or((DQuat::IDENTITY, DVec3::ZERO), |k| moves[k]);
            let own = self.bent.iter().find(|b| b.0 == part.name).map_or(DQuat::IDENTITY, |b| b.1);
            let joint = heads[p].map_or(DVec3::ZERO, DVec3::from_array) * CELL;
            moves.push((q * own, t + q * (joint - own * joint)));
        }
        self.d
            .parts
            .iter()
            .zip(&moves)
            .map(|(part, (q, t))| {
                let corner = DVec3::new(part.lo[0] as f64, part.lo[1] as f64, part.lo[2] as f64) * CELL;
                (Some((self.at + self.turn * (*q * corner + *t), (self.turn * *q).normalize())), part.lo)
            })
            .collect()
    }
}

/// One cloth worn: an image of it every 60th of a second.
struct Hung<'a> {
    ctx: &'a GpuContext,
    pipes: &'a ClothPipes,
    worn: ClothWorn,
    time: f64,
}

impl Hung<'_> {
    fn image(&mut self, w: &Wearer) -> bool {
        self.time += 1.0 / 60.0;
        self.told(w, &w.parts())
    }
    fn told(&mut self, w: &Wearer, parts: &[(Option<Pose>, [i32; 3])]) -> bool {
        let group = vec![0u8; parts.len()];
        let frame = ClothFrame { eye: w.at + DVec3::new(0.0, 1.0, 4.0), time: self.time, parts, group: &group, ground: w.at.y, wind: DVec3::ZERO };
        if !self.worn.tell(&self.ctx.queue, &frame) {
            return false;
        }
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            ClothWorn::encode(&[&self.worn], self.pipes, &mut pass);
        }
        self.ctx.queue.submit([encoder.finish()]);
        true
    }
    /// Its nodes (m, in the world) and their speeds.
    fn nodes(&self, w: &Wearer) -> Vec<(DVec3, f64)> {
        let from = self.worn.nodes();
        let to = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read"),
            size: from.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(from, 0, &to, 0, from.size());
        self.ctx.queue.submit([encoder.finish()]);
        to.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data: Vec<[f32; 8]> = bytemuck::cast_slice(&to.slice(..).get_mapped_range()).to_vec();
        let origin = w.parts()[self.worn.model.pin].0.unwrap().0;
        data.iter()
            .map(|n| (origin + DVec3::new(n[0] as f64, n[1] as f64, n[2] as f64), DVec3::new(n[4] as f64, n[5] as f64, n[6] as f64).length()))
            .collect()
    }
    /// The deepest any of its nodes is in a limb, past what it may (m).
    fn sunk(&self, w: &Wearer) -> f64 {
        let (r, parts) = (&self.worn.model.rest, w.parts());
        let n = r.capsules.len();
        let mut worst = 0.0f64;
        for (k, (p, _)) in self.nodes(w).iter().enumerate().skip(r.grid[0]) {
            for (c, cap) in r.capsules.iter().enumerate() {
                let (Some((at, q)), lo) = parts[cap.part] else { continue };
                let local = (q.inverse() * (*p - at) / CELL + DVec3::new(lo[0] as f64, lo[1] as f64, lo[2] as f64)).to_array();
                let (away, radius) = cap.away(local);
                worst = worst.max((radius + r.clear[k * n + c] as f64 - away) * CELL);
            }
        }
        worst
    }
}

#[test]
fn a_cloth_hangs_from_its_pins_and_off_the_limbs() {
    let d = dressed();
    let Some(ctx) = GpuContext::for_tests() else { return };
    let pipes = ClothPipes::new(&ctx.device, &mut ShaderLibrary::new(ShaderLibrary::default_dir())).expect("cloth.wgsl");
    let entries: [u8; 256] = std::array::from_fn(|k| k as u8);
    let hang = |part: &str| {
        let g = d.garments.iter().find(|g| g.cells.name == part).unwrap();
        let model = Arc::new(ClothModel::new(&ctx.device, g, rest(&d, g, &entries, &|_| true).unwrap()));
        Hung { ctx: &ctx, pipes: &pipes, worn: ClothWorn::new(&ctx.device, &pipes, model), time: 12.0 }
    };
    // (far from the world's origin, where an `f32` has steps of centimetres: nothing of it on the GPU is told from there)
    let mut w = Wearer { d: &d, at: DVec3::new(150_000.0, 320.0, -90_000.0), turn: DQuat::from_rotation_y(0.7), bent: Vec::new() };
    let mut skirt = hang("skirt");
    let mut cape = hang("cape");

    // Standing: the first row where the model has it, the rest of it hung from there, quiet.
    for _ in 0..180 {
        assert!(skirt.image(&w) && cape.image(&w));
    }
    for (name, h) in [("skirt", &skirt), ("cape", &cape)] {
        let r = &h.worn.model.rest;
        let nu = r.grid[0];
        let nodes = h.nodes(&w);
        for i in 0..nu {
            let place = w.at + w.turn * (DVec3::from_array(r.nodes[i].at) * CELL);
            assert!(nodes[i].0.distance(place) < 1e-3, "{name}: pin {i} is {:.4} m from its place", nodes[i].0.distance(place));
        }
        for (k, (p, speed)) in nodes.iter().enumerate() {
            let (top, long) = (nodes[k % nu].0, r.nodes[k].down * CELL);
            assert!(p.is_finite() && p.distance(top) <= long * 1.04 + 1e-3, "{name}: node {k}, {:.3} m from its pin, its column {long:.3} m long", p.distance(top));
            assert!(*speed < 0.25, "{name}: node {k} at {speed:.2} m/s, its wearer still for 3 s");
        }
        let sunk = h.sunk(&w);
        assert!(sunk < 0.004, "{name}: {sunk:.4} m in a limb, standing");
    }

    // A knee raised in a third of a second, its leg folded: the skirt goes up on it, never through it.
    let foot = |h: &Hung, w: &Wearer| {
        let r = &h.worn.model.rest;
        let n = h.nodes(w);
        n[r.grid[0] * (r.grid[1] - 1)..].iter().map(|n| n.0.y).fold(f64::NEG_INFINITY, f64::max)
    };
    let before = foot(&skirt, &w);
    let mut worst = 0.0f64;
    for k in 1..=60 {
        let t = (k as f64 / 20.0).min(1.0);
        w.bent = vec![("upLegL", DQuat::from_rotation_x(-1.5 * t)), ("legL", DQuat::from_rotation_x(1.6 * t))];
        assert!(skirt.image(&w));
        worst = worst.max(skirt.sunk(&w));
    }
    assert!(worst < 0.03, "{worst:.4} m in a limb as the knee goes up");
    assert!(skirt.sunk(&w) < 0.008, "{:.4} m in a limb, the knee held up", skirt.sunk(&w));
    assert!(foot(&skirt, &w) > before + 0.15, "its foot went from {before:.2} to {:.2} m with the knee", foot(&skirt, &w));

    // The body bent: the cape's first row follows the skin of the back, between the two parts it is sewn to.
    w.bent = vec![("spine1", DQuat::from_rotation_x(0.6))];
    for _ in 0..30 {
        assert!(cape.image(&w));
    }
    let model = Arc::clone(&cape.worn.model);
    let (r, parts) = (&model.rest, w.parts());
    let (at, q) = parts[model.pin].0.unwrap();
    let lo = parts[model.pin].1;
    for (i, (p, _)) in cape.nodes(&w).iter().take(r.grid[0]).enumerate() {
        let rigid = at + q * ((DVec3::from_array(r.nodes[i].at) - DVec3::new(lo[0] as f64, lo[1] as f64, lo[2] as f64)) * CELL);
        let alone = r.sewn[i].iter().all(|s| s.0 as usize == model.pin);
        let off = p.distance(rigid);
        assert!(off < if alone { 1e-3 } else { 0.12 }, "cape: pin {i} is {off:.3} m from where its part alone has it, sewn by {:?}", r.sewn[i]);
    }

    // Carried 30 m away between two images: there at once, at rest, none of it on its way.
    w.at += DVec3::new(30.0, -4.0, 0.0);
    assert!(cape.image(&w));
    let nodes = cape.nodes(&w);
    assert!(nodes.iter().enumerate().all(|(k, n)| n.0.distance(nodes[k % r.grid[0]].0) <= r.nodes[k].down * CELL * 1.04 + 1e-3));
    assert!(nodes.iter().all(|n| n.1 == 0.0), "laid there, not thrown");

    // The part that carries it gone: nothing to draw.
    let mut parts = w.parts();
    parts[model.pin].0 = None;
    assert!(!cape.told(&w, &parts));
}

/// A wearer who crouches and stays so, its hips pitched forward, its thighs raised: the skirt hangs behind it, it does not climb to the belt.
#[test]
fn a_skirt_stays_down_behind_who_crouches() {
    let d = dressed();
    let Some(ctx) = GpuContext::for_tests() else { return };
    let pipes = ClothPipes::new(&ctx.device, &mut ShaderLibrary::new(ShaderLibrary::default_dir())).expect("cloth.wgsl");
    let entries: [u8; 256] = std::array::from_fn(|k| k as u8);
    let g = d.garments.iter().find(|g| g.cells.name == "skirt").unwrap();
    let model = Arc::new(ClothModel::new(&ctx.device, g, rest(&d, g, &entries, &|_| true).unwrap()));
    let mut skirt = Hung { ctx: &ctx, pipes: &pipes, worn: ClothWorn::new(&ctx.device, &pipes, model), time: 12.0 };
    let mut w = Wearer { d: &d, at: DVec3::new(40.0, 3.0, -7.0), turn: DQuat::from_rotation_y(0.7), bent: Vec::new() };
    let [nu, nv] = skirt.worn.model.rest.grid;
    let nodes = &skirt.worn.model.rest.nodes;
    let middle = nodes[..nu].iter().map(|n| n.at[2]).sum::<f64>() / nu as f64;
    // (the knees go up toward +Z: behind is the fifth of its columns the farthest the other way)
    let mut behind: Vec<usize> = (0..nu).filter(|&i| nodes[i].at[2] < middle).collect();
    behind.sort_by(|&a, &b| nodes[a].at[2].total_cmp(&nodes[b].at[2]));
    behind.truncate((nu / 5).max(3));
    // How far its hem is under its belt there (m), on average.
    let under = |h: &Hung, w: &Wearer| {
        let n = h.nodes(w);
        behind.iter().map(|&i| n[i].0.y - n[nu * (nv - 1) + i].0.y).sum::<f64>() / behind.len() as f64
    };
    for _ in 0..120 {
        assert!(skirt.image(&w));
    }
    let standing = under(&skirt, &w);
    let (mut crouched, mut worst) = (Vec::new(), 0.0f64);
    for k in 1..=240 {
        let t = (k as f64 / 20.0).min(1.0);
        let thigh = DQuat::from_rotation_x(-2.1 * t);
        let shin = DQuat::from_rotation_x(2.2 * t);
        w.bent = vec![("hips", DQuat::from_rotation_x(0.7 * t)), ("upLegL", thigh), ("upLegR", thigh), ("legL", shin), ("legR", shin)];
        assert!(skirt.image(&w));
        if k % 30 == 0 {
            crouched.push(under(&skirt, &w));
        }
        worst = worst.max(if k > 60 { skirt.sunk(&w) } else { 0.0 });
    }
    println!("its hem behind, under its belt: {standing:.3} m standing, {crouched:.3?} each half second crouched; {worst:.3} m in a limb at worst");
    let last = crouched[crouched.len() - 1];
    assert!(last > 0.5 * standing && last > crouched[2] - 0.02, "it climbs: {standing:.3} m standing, then {crouched:.3?}");
}

/// Shorten one strand without changing any rest position. The constraint
/// moves its free end and must not pull any of the neighbouring columns.
#[test]
fn independently_constrained_strands_follow_their_roots() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let pipes = ClothPipes::new(&ctx.device, &mut ShaderLibrary::new(ShaderLibrary::default_dir())).expect("cloth.wgsl");
    let mut d = dressed();
    let index = d.garments.iter().position(|g| g.cells.name == "cape").unwrap();
    d.garments[index].strands = true;
    d.garments[index].cloth.closed = Some(false);
    let g = &d.garments[index];
    let entries: [u8; 256] = std::array::from_fn(|k| k as u8);
    let [nu, nv] = g.cloth.grid;
    let column = nu / 2;
    let end = (nv - 1) * nu + column;
    let hang = |short: bool| {
        let mut r = rest(&d, g, &entries, &|_| true).unwrap();
        r.capsules.clear();
        r.clear.clear();
        if short {
            r.nodes[end].down *= 0.4;
        }
        let model = Arc::new(ClothModel::new(&ctx.device, g, r));
        Hung { ctx: &ctx, pipes: &pipes, worn: ClothWorn::new(&ctx.device, &pipes, model), time: 12.0 }
    };
    let mut w = Wearer { d: &d, at: DVec3::new(4000.0, 3.0, -3200.0), turn: DQuat::IDENTITY, bent: Vec::new() };
    let (mut full, mut short) = (hang(false), hang(true));
    for _ in 0..12 {
        w.at.x += 0.03;
        w.turn *= DQuat::from_rotation_y(0.02);
        assert!(full.image(&w) && short.image(&w));
    }
    let (a, b) = (full.nodes(&w), short.nodes(&w));
    let mut other = 0.0_f64;
    for (k, ((p, _), (q, _))) in a.iter().zip(&b).enumerate() {
        assert!(p.is_finite() && q.is_finite());
        if k < nu {
            let at = full.worn.model.rest.nodes[k].at;
            let root = w.at + w.turn * (DVec3::from_array(at) * CELL);
            assert!(p.distance(root) < 1e-3 && q.distance(root) < 1e-3);
        } else if k % nu != column {
            other = other.max(p.distance(*q));
        }
    }
    let movement = a[end].0.distance(b[end].0);
    println!("shortened tip moved {movement:.6} m, other columns moved at most {other:.8} m");
    assert!(movement > 0.05 && other < 1e-6);
}

/// A short fringe and a thinner, stiffer bundle. Compare the tips to
/// their own roots, with no wind or contact, following a lateral start and stop.
#[test]
fn short_strands_swing_and_return_after_translation() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let pipes = ClothPipes::new(&ctx.device, &mut ShaderLibrary::new(ShaderLibrary::default_dir())).expect("cloth.wgsl");
    let entries: [u8; 256] = std::array::from_fn(|k| k as u8);
    for (columns, length, stiffness, inertia, damping, shape) in [(8, 46.0, 0.81, 0.27, 0.19, 0.43), (3, 35.0, 0.94, 0.20, 0.23, 0.72)] {
        let mut d = dressed();
        let g = d.garments.iter_mut().find(|g| g.cells.name == "cape").unwrap();
        g.strands = true;
        g.cloth.closed = Some(false);
        g.cloth.grid = [columns, 7];
        g.cloth.stiffness = stiffness;
        g.cloth.inertia = inertia;
        g.cloth.damping = damping;
        g.cloth.shape = Some(shape);
        let g = d.garments.iter().find(|g| g.cells.name == "cape").unwrap();
        let mut r = rest(&d, g, &entries, &|_| true).unwrap();
        r.capsules.clear();
        r.clear.clear();
        for (k, n) in r.nodes.iter_mut().enumerate() {
            n.down = length * (k / columns) as f64 / 6.0;
            n.at = [25.0 + (k % columns) as f64, 150.0 - n.down, 10.0];
        }
        let model = Arc::new(ClothModel::new(&ctx.device, g, r));
        let mut h = Hung { ctx: &ctx, pipes: &pipes, worn: ClothWorn::new(&ctx.device, &pipes, model), time: 12.0 };
        let mut w = Wearer { d: &d, at: DVec3::ZERO, turn: DQuat::IDENTITY, bent: Vec::new() };
        assert!(h.image(&w));
        let mut peak = 0.0_f64;
        let mut pin_error = 0.0_f64;
        let mut offsets = Vec::new();
        for frame in 1..=84 {
            if frame <= 24 {
                w.at.x += 2.0 / 60.0;
            }
            assert!(h.image(&w));
            let nodes = h.nodes(&w);
            let mut delta = 0.0;
            for k in 0..columns {
                let root = w.at + DVec3::from_array(h.worn.model.rest.nodes[k].at) * CELL;
                pin_error = pin_error.max(nodes[k].0.distance(root));
                let tip = nodes[columns * 6 + k].0;
                assert!(tip.is_finite());
                delta += (tip.x - nodes[k].0.x) / columns as f64;
            }
            peak = peak.max(delta.abs());
            if [24, 30, 39, 54, 84].contains(&frame) {
                offsets.push(delta);
            }
        }
        println!("{columns} columns, {length} cm: peak {peak:.6} m, pin error {pin_error:.8} m, stop and 0.1/0.25/0.5/1 s {offsets:.6?} m");
        assert!(pin_error < 1e-3);
        assert!(peak > 0.002 && peak < length * CELL);
        assert!(offsets.last().unwrap().abs() < peak);
    }
}

/// A lock 25 cm deep and three nodes across that depth, hanging 2 cm before a limb of 12 cm that tips by 10 degrees and back: it leans on it and stays by its
/// shape, whichever side of the limb's axis its middle is on. Its nodes were sent through the limb and back, its sides taken for its inside.
#[test]
fn a_deep_lock_leans_on_a_limb_and_never_goes_through_it() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let pipes = ClothPipes::new(&ctx.device, &mut ShaderLibrary::new(ShaderLibrary::default_dir())).expect("cloth.wgsl");
    let entries: [u8; 256] = std::array::from_fn(|k| k as u8);
    for beside in [1.0, -1.0] {
        let mut d = dressed();
        let g = d.garments.iter_mut().find(|g| g.cells.name == "cape").unwrap();
        (g.strands, g.cloth.closed, g.cloth.grid) = (true, Some(false), [3, 9]);
        (g.cloth.stiffness, g.cloth.damping, g.cloth.shape) = (0.9, 0.5, Some(0.7));
        let g = d.garments.iter().find(|g| g.cells.name == "cape").unwrap();
        let mut r = rest(&d, g, &entries, &|_| true).unwrap();
        // (a limb the thigh carries, from its joint up; the lock before it, over 40 cm, carried by the chest)
        let (part, joint) = d.parts.iter().position(|p| p.name == "upLegL").map(|p| (p, pivots(&d)[p].unwrap())).unwrap();
        let (a, b) = (joint, [joint[0], joint[1] + 60.0, joint[2]]);
        r.capsules = vec![Capsule { part, a, b, ra: 12.0, rb: 12.0 }];
        // (on the limb itself: past it is cells over its radius, of which this one has none)
        r.clear = vec![0.0; r.nodes.len()];
        for (k, n) in r.nodes.iter_mut().enumerate() {
            let (i, j) = (k % 3, k / 3);
            n.down = 5.0 * j as f64;
            n.at = [joint[0] + beside, joint[1] + 55.0 - n.down, joint[2] + 14.0 + 12.5 * i as f64];
            n.out = [1.0, 0.0, 0.0];
        }
        let shape: Vec<DVec3> = r.nodes.iter().map(|n| DVec3::from_array(n.at) * CELL).collect();
        let model = Arc::new(ClothModel::new(&ctx.device, g, r));
        let mut h = Hung { ctx: &ctx, pipes: &pipes, worn: ClothWorn::new(&ctx.device, &pipes, model), time: 12.0 };
        let mut w = Wearer { d: &d, at: DVec3::ZERO, turn: DQuat::IDENTITY, bent: vec![("upLegL", DQuat::IDENTITY)] };
        assert!(h.image(&w));
        let mut worst = 0.0f64;
        for frame in 1..=120 {
            let tip = (std::f64::consts::PI * (frame as f64 / 60.0).min(1.0)).sin() * 10.0f64.to_radians();
            w.bent[0].1 = DQuat::from_rotation_x(tip);
            assert!(h.image(&w));
            for (k, (p, _)) in h.nodes(&w).iter().enumerate() {
                assert!(p.is_finite());
                // (what the limb itself pushes it by, its top 60 cm over its joint, apart)
                worst = worst.max(((*p - shape[k]) * DVec3::new(1.0, 1.0, 0.0)).length());
            }
        }
        println!("lock {beside:+} cm beside the axis: {worst:.3} m aside from its shape at most, {:.3} m in the limb", h.sunk(&w));
        assert!(worst < 0.06, "{worst}");
    }
}
