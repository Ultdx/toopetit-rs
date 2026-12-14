//! The specks, grains and rubble taken from a model whose palette is its own (`docs/architecture/palette.md`): their matter is an entry of the
//! world's, right where they fall; in the air they keep the colour they had on it, looked up once where they left.

use glam::{DVec3, IVec3};
use tp_voxel::{OwnLook, VOXEL};

use crate::world::VoxelWorld;

/// How far from the object a speck may be found once it moved on (m): a step or two of a character running.
const NEAR: f64 = 0.12;

/// A colour as a speck carries it: 2 and up (under 2²⁴, whole in an `f32`), its square roots in 255 levels.
fn coded(c: [f64; 3]) -> u32 {
    let [r, g, b] = c.map(|v| (v.clamp(0.0, 1.0).sqrt() * 254.0).round() as u32);
    2 + r + 255 * (g + 255 * b)
}

impl VoxelWorld {
    /// What was thrown since the last step given the colour of the model it left, if it left one painted.
    pub(crate) fn tint_thrown(&mut self) {
        if self.palette.own().is_empty() {
            return;
        }
        let specks = self.debris.particles.iter_mut().filter(|p| p.tint == 0).map(|p| (p.p0.as_dvec3(), p.material, &mut p.tint));
        let grains = self.granular.grains.iter_mut().filter(|g| g.tint == 0).map(|g| (g.p0, g.material, &mut g.tint));
        let mut painted = None;
        for (p, m, tint) in specks.chain(grains) {
            *tint = 1;
            let painted = painted.get_or_insert_with(|| {
                let of = self.objects.values().filter(|o| o.volume.paint.is_some());
                of.map(|o| (o, o.world_aabb())).collect::<Vec<_>>()
            });
            let away = |b: &(DVec3, DVec3)| (p - p.clamp(b.0, b.1)).length();
            let near = painted.iter().map(|(o, b)| (away(b), o)).filter(|n| n.0 < NEAR).min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((_, o)) = near else { continue };
            let Some((paint, own)) = o.volume.paint.as_deref().zip(self.palette.own_of_volume(&o.volume)) else { continue };
            // (the colour of its cell on the model, whole or not; a little off it, the mean of those on its matter)
            let c: IVec3 = (o.rotation.conjugate() * (p - o.position) / VOXEL).floor().as_ivec3() + paint.at;
            let colour = match own.1.colour(paint.colours.colour(c)).filter(|e| e.matter == m).map(|e| &e.look) {
                Some(OwnLook::Own(l)) => Some(l.color),
                Some(OwnLook::World(l)) => self.palette.look(*l).map(|l| l.color),
                None if own.1.entries.iter().any(|e| e.matter == m) => self.palette.colour_of(Some(paint), m),
                None => None,
            };
            *tint = colour.map_or(1, coded);
        }
    }
}
