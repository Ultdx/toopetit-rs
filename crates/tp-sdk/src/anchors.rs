//! Named document anchors and pose mating (Phase 21 SDK — `anchors.ts` parity).

use rustc_hash::FxHashMap;
use tp_math::hypot3;
use tp_scene::{AnchorFrame, ObjectDocument, document_anchors as scene_doc_anchors, mate_pose as scene_mate_pose};
use tp_voxel::VOXEL;

use crate::frames::Pose;

pub use tp_scene::AnchorFrame as Anchor;

/// Reference to a named anchor on an object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorRef {
    pub object: String,
    pub anchor: String,
}

/// Pair of local and world anchor frames for a placed object.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacedAnchor {
    pub local: Anchor,
    pub world: Anchor,
}

/// Gap metrics between two world-space anchors: `(0, 180°, 0°)` when perfectly mated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorGap {
    pub distance: f64,
    pub axes: f64,
    pub ups: f64,
}

/// Resolve all declared anchors of a `voxel-object` document into metres at `scale`.
pub fn document_anchors(doc: &ObjectDocument, scale: f64) -> FxHashMap<String, Anchor> {
    scene_doc_anchors(doc, scale)
}

/// Resolve anchors of a placed object with pose `pose` and optional voxel `shift`.
pub fn placed_anchors(
    doc: &ObjectDocument,
    scale: f64,
    pose: &Pose,
    shift: [i32; 3],
) -> FxHashMap<String, PlacedAnchor> {
    let mut out = FxHashMap::default();
    for (name, a) in document_anchors(doc, scale) {
        let local = AnchorFrame {
            position: [
                a.position[0] + shift[0] as f64 * VOXEL,
                a.position[1] + shift[1] as f64 * VOXEL,
                a.position[2] + shift[2] as f64 * VOXEL,
            ],
            axis: a.axis,
            up: a.up,
        };
        let world = AnchorFrame {
            position: pose.local_to_world(local.position),
            axis: pose.direction_to_world(local.axis),
            up: pose.direction_to_world(local.up),
        };
        out.insert(name, PlacedAnchor { local, world });
    }
    out
}

/// Pose an object takes so its local anchor `mine` mates against world anchor `target`
/// (coincident points, opposite axes, aligned ups).
pub fn mate_pose(target: &Anchor, mine: &Anchor) -> Pose {
    let (position, rotation) = scene_mate_pose(target, mine);
    Pose { position, rotation }
}

/// Measure distance (m) and angular error (degrees) between two world anchors.
/// Perfectly mated anchors yield `distance = 0.0`, `axes = 180.0`, `ups = 0.0`.
pub fn attach_gap(a: &Anchor, b: &Anchor) -> AnchorGap {
    let dx = a.position[0] - b.position[0];
    let dy = a.position[1] - b.position[1];
    let dz = a.position[2] - b.position[2];
    let angle = |u: [f64; 3], v: [f64; 3]| -> f64 {
        let d = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]).clamp(-1.0, 1.0);
        d.acos().to_degrees()
    };
    AnchorGap {
        distance: hypot3(dx, dy, dz),
        axes: angle(a.axis, b.axis),
        ups: angle(a.up, b.up),
    }
}
