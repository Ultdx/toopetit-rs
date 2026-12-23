//! What a body strikes too fast to be held by it (`BrittleBreakEvent`): a pane, a board of a wall, broken where the body goes through (the oracle's
//! `breakLater`, `breakBrittle`). The contact lets the body on at that very step: the hole is made after it.

use glam::DVec3;
use rapier3d::prelude::RigidBodyHandle;
use rustc_hash::{FxHashMap, FxHashSet};
use tp_physics::{BrittleBreakEvent, ObjectId};
use tp_voxel::VOXEL;

use crate::commands::{ModifyOp, ModifyShape, UndoMode};
use crate::object::Mode;
use crate::world::VoxelWorld;

/// The steps between two breaks of one object, those for which it still gives way, and those in which a body pays once for its going through it.
const APART: u64 = 3;
const GIVES: u64 = 12;
const PAID: u64 = 60;

/// How far (m) a blow of `energy` J breaks brittle matter (`breakReach`): a stone of 2 kg at 5 m/s 17 cm, a car at 10 m/s 1.1 m; 2 m at most.
fn reach_of(energy: f64) -> f64 {
    (0.15 + 0.12 * (energy.max(0.0) / 1000.0).sqrt()).min(2.0)
}

/// The objects broken lately, the bodies that went through them, by step.
#[derive(Debug, Default)]
pub(crate) struct Struck {
    at: FxHashMap<ObjectId, u64>,
    paid: FxHashMap<(RigidBodyHandle, ObjectId), u64>,
}

impl Struck {
    /// Those that give way at step `tick`.
    pub(crate) fn now(&self, tick: u64) -> FxHashSet<ObjectId> {
        self.at.iter().filter(|(_, t)| tick.saturating_sub(**t) < GIVES).map(|(o, _)| *o).collect()
    }
}

impl VoxelWorld {
    /// The static objects struck in the last step broken where they were. Brittle matter of any of them; matter that splinters (wood) of what is built: a plant's boughs,
    /// and those of a piece lying, let the body through as they are.
    pub(crate) fn break_struck(&mut self, breaks: Vec<BrittleBreakEvent>) {
        let tick = self.tick;
        self.struck.at.retain(|_, t| tick.saturating_sub(*t) < PAID);
        self.struck.paid.retain(|_, t| tick.saturating_sub(*t) < PAID);
        for b in breaks {
            let Some(o) = self.objects.get(b.target).filter(|o| o.mode == Mode::Static) else { continue };
            if !b.brittle && (o.scatter.is_some() || o.fragment) || self.struck.at.get(&b.target).is_some_and(|t| tick - t < APART) {
                continue;
            }
            let Some(mass) = self.physics.bodies.get(b.body).map(|r| f64::from(r.mass())).filter(|m| *m > 0.0) else { continue };
            let radius_m = reach_of(0.5 * mass * b.speed * b.speed) * if b.brittle { 1.0 } else { 0.4 };
            let breaks = |m: u8| self.palette.material(m).is_some_and(|m| m.brittle == Some(true) || m.splinter.is_some());
            let kinds: Vec<u8> = (1..self.palette.len().min(256)).map(|m| m as u8).filter(|m| breaks(*m)).collect();
            // (some of its cells there, for the shards; and what they weigh, as many as those looked at tell)
            let seed = (tick as u32).wrapping_mul(2_654_435_761) ^ b.point.x.to_bits() as u32;
            let mut sample = crate::terrain_stream::CellSample::new(48, seed as i32);
            let (r, back) = ((radius_m / VOXEL).ceil() as i32, o.rotation.conjugate());
            let at = (back * (b.point - o.position) / VOXEL).floor().as_ivec3();
            let step = (r / 16).max(1) as usize;
            let (mut n, mut density) = (0u32, 0.0);
            for z in (-r..=r).step_by(step) {
                for y in (-r..=r).step_by(step) {
                    for x in (-r..=r).step_by(step) {
                        let c = at + glam::IVec3::new(x, y, z);
                        let m = if x * x + y * y + z * z <= r * r { o.volume.get(c.x, c.y, c.z) } else { 0 };
                        if m != 0 && kinds.contains(&m) {
                            n += 1;
                            density += self.palette.material(m).map_or(0.0, |m| m.density);
                            let p = o.position + o.rotation * ((c.as_dvec3() + DVec3::splat(0.5)) * VOXEL);
                            sample.offer(1, |_| (p, m));
                        }
                    }
                }
            }
            self.note_water_edit(b.point, radius_m + 0.1);
            let ball = ModifyShape::Sphere { center: b.point.to_array(), radius_m };
            let gone = self.apply_modify_volume(ball, ModifyOp::Remove, 0, Some(&kinds), UndoMode::None, None, Some(&[b.target])).cells_changed;
            if gone == 0 {
                continue;
            }
            self.struck.at.insert(b.target, tick);
            self.blast_particles(&sample, gone, b.point, b.speed * 4.0, Some(-b.normal), 1.0 / 6.0, 48, (0.8, 0.8), seed);
            // The body slowed by what it took along (a third of the glass, whose shards scatter; all of the wood), then by the work of going through.
            let kg = gone as f64 * 1e-6 * density / f64::from(n.max(1)) * if b.brittle { 0.3 } else { 1.0 };
            self.physics.apply_impulse_at_point(b.body, b.point, b.normal * (mass * kg / (mass + kg) * b.speed));
            if b.work > 0.0 && self.struck.paid.insert((b.body, b.target), tick).is_none() {
                if let Some(rb) = self.physics.bodies.get_mut(b.body) {
                    let v = rb.linvel();
                    let left = 1.0 - 2.0 * b.work / (mass * f64::from(v.length_squared()).max(1e-9));
                    rb.set_linvel(v * left.max(0.0).sqrt() as f32, true);
                }
            }
        }
    }
}
