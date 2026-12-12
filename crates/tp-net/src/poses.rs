//! Poses on the wire (`poses.ts`, `priority.ts`): positions in millimetres from the client's origin (in deltas against the last sent),
//! rotations in "smallest three" (48 bits for a body over 4 m), velocities in mm/s and mrad/s; per client, what it was last sent
//! ([`SentPose`]) and its own guess along those velocities (dead reckoning, `reckoned`): a body is sent again only when that guess is off,
//! or old, or by its priority (an accumulator per body and client: near ones at every state, far ones less often).

use glam::{DQuat, DVec3};

use crate::codec::{Read, Reader, Writer, quantized_quat, read_quat, write_quat};

/// A body over this size (m) has its rotation on 48 bits.
pub const WIDE: f64 = 4.0;

/// Mask bits of a pose.
pub mod mask {
    pub const ABSOLUTE: u8 = 1;
    pub const VELOCITY: u8 = 2;
    pub const SLEEPING: u8 = 4;
    pub const WIDE: u8 = 8;
    pub const MODE: u8 = 16;
}

/// A body as the server has it at a state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BookPose {
    pub position: DVec3,
    pub rotation: DQuat,
    pub velocity: DVec3,
    pub angular: DVec3,
    pub sleeping: bool,
    pub mode: u8,
    /// its largest side (m)
    pub size: f64,
}

/// What one client was last sent of a body: its pose in mm (as coded), the rotation as it decoded it, the velocities as it read them,
/// the step it was sent at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SentPose {
    pub mm: [i64; 3],
    pub rotation: [f64; 4],
    pub velocity: DVec3,
    pub angular: DVec3,
    pub sleeping: bool,
    pub mode: u8,
    pub tick: u64,
}

fn mm_of(p: DVec3, origin: DVec3) -> [i64; 3] {
    let d = (p - origin) * 1000.0;
    [d.x.round() as i64, d.y.round() as i64, d.z.round() as i64]
}

/// A rotation turned by an angular velocity (world frame, rad/s) for `dt` s, exactly (`spinBy`): the client's extrapolation and the
/// server's prediction of it, the same numbers.
pub fn spin_by(q: [f64; 4], w: DVec3, dt: f64) -> [f64; 4] {
    let l = w.length();
    let a = l * dt;
    if a <= 0.0 || !a.is_finite() {
        return q;
    }
    let s = (a / 2.0).sin() / l;
    let (dx, dy, dz, dw) = (w.x * s, w.y * s, w.z * s, (a / 2.0).cos());
    let [x, y, z, qw] = q;
    [
        dw * x + dx * qw + dy * z - dz * y,
        dw * y - dx * z + dy * qw + dz * x,
        dw * z + dx * y - dy * x + dz * qw,
        dw * qw - dx * x - dy * y - dz * z,
    ]
}

fn angle_between(a: [f64; 4], b: [f64; 4]) -> f64 {
    let d = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]).abs().min(1.0);
    2.0 * d.acos()
}

/// Dead reckoning's numbers: steps a client carries a body at most, how far off (mm, rad) before it is sent again.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reckoning {
    pub steps: u64,
    pub mm: f64,
    pub angle: f64,
}

impl SentPose {
    /// Whether the client has `b` already, at the coding's precision (a body at rest is not sent again).
    pub fn same(&self, b: &BookPose, origin: DVec3) -> bool {
        self.mode == b.mode && self.sleeping == b.sleeping && self.mm == mm_of(b.position, origin) && {
            let q = b.rotation.to_array();
            let d = q[0] * self.rotation[0] + q[1] * self.rotation[1] + q[2] * self.rotation[2] + q[3] * self.rotation[3];
            d.abs() >= 1.0 - 2e-7 || quantized_quat(q, b.size > WIDE) == self.rotation
        }
    }

    /// Whether the client's own guess at `tick` (carried along what it was sent) is near enough of `b`: nothing to send.
    pub fn reckoned(&self, b: &BookPose, origin: DVec3, tick: u64, r: &Reckoning) -> bool {
        if tick < self.tick || tick - self.tick > r.steps || self.mode != b.mode || self.sleeping != b.sleeping {
            return false;
        }
        let dt = if self.sleeping { 0.0 } else { (tick - self.tick) as f64 / 60.0 };
        let base = origin + DVec3::new(self.mm[0] as f64, self.mm[1] as f64, self.mm[2] as f64) / 1000.0;
        if (base + self.velocity * dt - b.position).abs().max_element() > r.mm / 1000.0 {
            return false;
        }
        let guess = spin_by(self.rotation, self.angular, dt);
        angle_between(guess, quantized_quat(b.rotation.to_array(), b.size > WIDE)) <= r.angle
    }
}

/// Pose `b` of handle `h` written (`writePoses`' item) against what the client has (`last`), the client's new state returned.
pub fn write_pose(w: &mut Writer, h: u32, b: &BookPose, last: Option<&SentPose>, origin: DVec3, tick: u64) -> SentPose {
    let wide = b.size > WIDE;
    let moving = b.velocity != DVec3::ZERO || b.angular != DVec3::ZERO;
    let mut m = if b.sleeping { mask::SLEEPING } else { 0 } | if wide { mask::WIDE } else { 0 };
    if last.is_none() {
        m |= mask::ABSOLUTE;
    }
    if moving && !b.sleeping {
        m |= mask::VELOCITY;
    }
    if last.is_none_or(|l| l.mode != b.mode) {
        m |= mask::MODE;
    }
    w.varint(u64::from(h));
    w.u8(m);
    let mm = mm_of(b.position, origin);
    for k in 0..3 {
        w.svarint(match last {
            Some(l) => mm[k] - l.mm[k],
            None => mm[k],
        });
    }
    let q = b.rotation.to_array();
    write_quat(w, q, wide);
    let (mut velocity, mut angular) = (DVec3::ZERO, DVec3::ZERO);
    if m & mask::VELOCITY != 0 {
        let v = (b.velocity * 1000.0).round();
        let a = (b.angular * 1000.0).round();
        for c in [v.x, v.y, v.z, a.x, a.y, a.z] {
            w.svarint(c as i64);
        }
        (velocity, angular) = (v / 1000.0, a / 1000.0);
    }
    if m & mask::MODE != 0 {
        w.u8(b.mode);
    }
    SentPose { mm, rotation: quantized_quat(q, wide), velocity, angular, sleeping: b.sleeping, mode: b.mode, tick }
}

/// A pose as the client reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadPose {
    pub handle: u32,
    pub mm: [i64; 3],
    pub rotation: [f64; 4],
    pub velocity: DVec3,
    pub angular: DVec3,
    pub sleeping: bool,
    pub mode: Option<u8>,
}

/// A pose read, its position made absolute against the last one the client had of it (`last_mm`: none for a first one).
pub fn read_pose(r: &mut Reader, last_mm: &dyn Fn(u32) -> Option<[i64; 3]>) -> Read<ReadPose> {
    let handle = r.varint()? as u32;
    let m = r.u8()?;
    let mut mm = [r.svarint()?, r.svarint()?, r.svarint()?];
    if m & mask::ABSOLUTE == 0 {
        let base = last_mm(handle).unwrap_or([0; 3]);
        for k in 0..3 {
            mm[k] += base[k];
        }
    }
    let rotation = read_quat(r, m & mask::WIDE != 0)?;
    let (mut velocity, mut angular) = (DVec3::ZERO, DVec3::ZERO);
    if m & mask::VELOCITY != 0 {
        let mut c = [0.0; 6];
        for x in &mut c {
            *x = r.svarint()? as f64 / 1000.0;
        }
        velocity = DVec3::new(c[0], c[1], c[2]);
        angular = DVec3::new(c[3], c[4], c[5]);
    }
    let mode = if m & mask::MODE != 0 { Some(r.u8()?) } else { None };
    Ok(ReadPose { handle, mm, rotation, velocity, angular, sleeping: m & mask::SLEEPING != 0, mode })
}

/// The rate of a body (sends per state, 0 to 1, `poseRate`): 1 near the point of interest, its size seen from it farther, faster
/// when it moves fast; a third at least.
pub fn pose_rate(distance: f64, size: f64, speed: f64, near: f64) -> f64 {
    if distance <= near {
        return 1.0;
    }
    let seen = size.max(0.5) * near / (distance * 2.0) + speed / 40.0;
    seen.clamp(1.0 / 3.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pose_round_trips_and_reckons() {
        let origin = DVec3::new(100.0, 0.0, -50.0);
        let b = BookPose {
            position: DVec3::new(103.2351, 12.5, -48.0001),
            rotation: DQuat::from_rotation_y(0.7),
            velocity: DVec3::new(1.0, 0.0, 0.0),
            angular: DVec3::new(0.0, 0.5, 0.0),
            sleeping: false,
            mode: 1,
            size: 1.0,
        };
        let mut w = Writer::new();
        let sent = write_pose(&mut w, 7, &b, None, origin, 100);
        let p = read_pose(&mut Reader::new(&w.buf), &|_| None).unwrap();
        assert_eq!(p.handle, 7);
        assert_eq!(p.mm, [3235, 12500, 2000]);
        assert_eq!(p.rotation, sent.rotation);
        assert_eq!(p.mode, Some(1));
        // (10 steps later, moved along its velocities: the client's guess holds, nothing to send)
        let dt = 10.0 / 60.0;
        let later = BookPose {
            position: origin + DVec3::new(3.235, 12.5, 2.0) + b.velocity * dt,
            rotation: DQuat::from_array(spin_by(sent.rotation, b.angular, dt)),
            ..b
        };
        let r = Reckoning { steps: 30, mm: 1.0, angle: 0.002 };
        assert!(sent.reckoned(&later, origin, 110, &r));
        let off = BookPose { position: later.position + DVec3::new(0.0, 0.01, 0.0), ..later };
        assert!(!sent.reckoned(&off, origin, 110, &r));
        // (a delta against the last)
        let mut w = Writer::new();
        write_pose(&mut w, 7, &off, Some(&sent), origin, 110);
        let q = read_pose(&mut Reader::new(&w.buf), &|_| Some(sent.mm)).unwrap();
        assert_eq!(q.mm, mm_of(off.position, origin));
    }
}
