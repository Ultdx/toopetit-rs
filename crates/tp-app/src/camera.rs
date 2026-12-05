//! Smooth FPS free-fly camera controller for the native `tp-app` viewer.

use tp_render::Camera;
use winit::keyboard::KeyCode;

/// The pitch's bounds (rad).
const PITCH_MOST: f64 = 1.54;

/// Tracks held movement keys and mouse-look state.
#[derive(Debug, Default)]
pub struct FlyController {
    pub forward: bool,
    pub back: bool,
    pub left: bool,
    pub right: bool,
    pub up: bool,
    pub down: bool,
    pub boost: bool,
    pub slow: bool,
    pub looking: bool,
    pub speed_mps: f64,
    pub sensitivity: f64,
    /// Damped motion (Cinema Mode's "Smooth Camera", session 45): how fast the speed follows the keys (1/s); 0: at once, as before.
    move_smooth: f64,
    /// How fast the view follows the mouse (1/s); 0: at once, as before.
    look_smooth: f64,
    /// The speed now (m/s), damped toward the keys'.
    vel: [f64; 3],
    /// The mouse's turn not yet given to the camera (yaw, pitch; rad): nothing else that moves the camera is undone by it.
    look_left: [f64; 2],
}

impl FlyController {
    pub fn new() -> Self {
        Self {
            speed_mps: 12.0,
            sensitivity: 0.0025,
            ..Default::default()
        }
    }

    pub fn on_key(&mut self, code: KeyCode, pressed: bool) {
        match code {
            KeyCode::KeyW | KeyCode::ArrowUp => self.forward = pressed,
            KeyCode::KeyS | KeyCode::ArrowDown => self.back = pressed,
            KeyCode::KeyA | KeyCode::ArrowLeft => self.left = pressed,
            KeyCode::KeyD | KeyCode::ArrowRight => self.right = pressed,
            KeyCode::Space => self.up = pressed,
            KeyCode::KeyC | KeyCode::KeyQ => self.down = pressed,
            KeyCode::ShiftLeft | KeyCode::ShiftRight => self.boost = pressed,
            KeyCode::ControlLeft | KeyCode::ControlRight => self.slow = pressed,
            _ => {}
        }
    }

    /// The damping asked (1/s; 0: none), each frame: none while a character or a vehicle holds the camera, or a rail moves it. A
    /// damping turned off drops what it still had to give.
    pub fn set_smoothing(&mut self, move_smooth: f64, look_smooth: f64) {
        if move_smooth <= 0.0 {
            self.vel = [0.0; 3];
        }
        if look_smooth <= 0.0 {
            self.look_left = [0.0; 2];
        }
        self.move_smooth = move_smooth.max(0.0);
        self.look_smooth = look_smooth.max(0.0);
    }

    /// The damped speed and the turn still to give forgotten: the camera reset, a scene switched, a rail's end.
    pub fn reset(&mut self) {
        self.vel = [0.0; 3];
        self.look_left = [0.0; 2];
    }

    pub fn on_mouse_delta(&mut self, camera: &mut Camera, dx: f64, dy: f64) {
        if !self.looking {
            return;
        }
        let (yaw, pitch) = (dx * self.sensitivity, -dy * self.sensitivity);
        if self.look_smooth > 0.0 {
            self.look_left[0] += yaw;
            self.look_left[1] += pitch;
        } else {
            camera.yaw += yaw;
            camera.pitch = (camera.pitch + pitch).clamp(-PITCH_MOST, PITCH_MOST);
        }
    }

    pub fn on_scroll(&mut self, lines: f64) {
        let factor = if lines > 0.0 { 1.2 } else { 1.0 / 1.2 };
        self.speed_mps = (self.speed_mps * factor).clamp(0.5, 400.0);
    }

    /// The speed the keys ask (m/s).
    fn wanted(&self, camera: &Camera) -> [f64; 3] {
        let mut speed = self.speed_mps;
        if self.boost {
            speed *= 4.0;
        }
        if self.slow {
            speed *= 0.25;
        }
        let fwd = camera.forward();
        let right = camera.right();

        let mut mv = [0.0f64; 3];
        if self.forward {
            for a in 0..3 {
                mv[a] += fwd[a];
            }
        }
        if self.back {
            for a in 0..3 {
                mv[a] -= fwd[a];
            }
        }
        if self.right {
            for a in 0..3 {
                mv[a] += right[a];
            }
        }
        if self.left {
            for a in 0..3 {
                mv[a] -= right[a];
            }
        }
        if self.up {
            mv[1] += 1.0;
        }
        if self.down {
            mv[1] -= 1.0;
        }

        let len = (mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2]).sqrt();
        if len > 1e-6 { mv.map(|m| m * speed / len) } else { [0.0; 3] }
    }

    /// The camera moved and turned by a frame of `dt_s`. Damped, the speed goes toward the keys' as `1 - exp(-k t)` and the eye moves
    /// by its exact integral over the frame, the turn left given the same way: the same glide at 10 frames a second as at 144.
    pub fn step(&mut self, camera: &mut Camera, dt_s: f64) {
        let wanted = self.wanted(camera);
        if self.move_smooth > 0.0 {
            let k = self.move_smooth;
            let keep = (-k * dt_s).exp();
            for a in 0..3 {
                let off = self.vel[a] - wanted[a];
                camera.eye[a] += wanted[a] * dt_s + off * (1.0 - keep) / k;
                self.vel[a] = wanted[a] + off * keep;
            }
        } else {
            for a in 0..3 {
                camera.eye[a] += wanted[a] * dt_s;
            }
        }
        if self.look_smooth > 0.0 {
            let take = 1.0 - (-self.look_smooth * dt_s).exp();
            let (yaw, pitch) = (self.look_left[0] * take, self.look_left[1] * take);
            camera.yaw += yaw;
            self.look_left[0] -= yaw;
            let to = camera.pitch + pitch;
            camera.pitch = to.clamp(-PITCH_MOST, PITCH_MOST);
            // (against its bound, what was left to turn that way is dropped)
            self.look_left[1] = if to == camera.pitch { self.look_left[1] - pitch } else { 0.0 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flying(move_smooth: f64, look_smooth: f64) -> (FlyController, Camera) {
        let mut f = FlyController::new();
        f.set_smoothing(move_smooth, look_smooth);
        f.forward = true;
        f.looking = true;
        (f, Camera { eye: [0.0; 3], yaw: 0.0, pitch: 0.0, ..Default::default() })
    }

    /// Damped, the same second flown in 10 frames or in 144 ends at the same place (flying straight) and the same heading (turning
    /// in place).
    #[test]
    fn damping_is_the_same_at_any_frame_rate() {
        let mut ends = Vec::new();
        for frames in [10u32, 60, 144] {
            let (mut f, mut c) = flying(8.0, 10.0);
            for _ in 0..frames {
                f.step(&mut c, 1.0 / f64::from(frames));
            }
            let eye = c.eye;
            f.forward = false;
            f.reset();
            f.on_mouse_delta(&mut c, 400.0, -100.0);
            for _ in 0..frames {
                f.step(&mut c, 1.0 / f64::from(frames));
            }
            assert_eq!(c.eye, eye, "turning in place");
            ends.push((eye, c.yaw, c.pitch));
        }
        for e in &ends[1..] {
            for a in 0..3 {
                assert!((e.0[a] - ends[0].0[a]).abs() < 1e-9, "{ends:?}");
            }
            assert!((e.1 - ends[0].1).abs() < 1e-12 && (e.2 - ends[0].2).abs() < 1e-12, "{ends:?}");
        }
        // (and it glides: the speed not at once, the turn not at once, both nearly there in a second)
        let (mut f, mut c) = flying(8.0, 10.0);
        f.step(&mut c, 0.05);
        let moved = c.eye.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(moved > 0.0 && moved < 12.0 * 0.05 * 0.5, "{moved}");
        assert!((ends[0].1 - 1.0).abs() < 1e-3, "the turn given: {}", ends[0].1);
    }

    /// Undamped, as before: the speed and the turn at once.
    #[test]
    fn undamped_is_as_before() {
        let (mut f, mut c) = flying(0.0, 0.0);
        f.on_mouse_delta(&mut c, 400.0, 0.0);
        assert_eq!(c.yaw, 1.0);
        f.step(&mut c, 0.5);
        let moved = c.eye.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((moved - 6.0).abs() < 1e-9, "{moved}");
    }

    /// A reset or the damping turned off: nothing left to give.
    #[test]
    fn a_reset_drops_what_is_left() {
        let (mut f, mut c) = flying(8.0, 10.0);
        f.on_mouse_delta(&mut c, 400.0, 0.0);
        f.step(&mut c, 0.1);
        f.reset();
        f.forward = false;
        let before = (c.eye, c.yaw);
        f.step(&mut c, 0.1);
        assert_eq!((c.eye, c.yaw), before);
        f.on_mouse_delta(&mut c, 400.0, 0.0);
        f.set_smoothing(0.0, 0.0);
        f.step(&mut c, 0.1);
        assert_eq!(c.yaw, before.1, "the turn not yet given dropped");
    }
}
