//! Smooth FPS free-fly camera controller for the native `tp-app` viewer.

use tp_render::Camera;
use winit::keyboard::KeyCode;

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
            KeyCode::Space | KeyCode::KeyE => self.up = pressed,
            KeyCode::KeyC | KeyCode::KeyQ => self.down = pressed,
            KeyCode::ShiftLeft | KeyCode::ShiftRight => self.boost = pressed,
            KeyCode::ControlLeft | KeyCode::ControlRight => self.slow = pressed,
            _ => {}
        }
    }

    pub fn on_mouse_delta(&self, camera: &mut Camera, dx: f64, dy: f64) {
        if !self.looking {
            return;
        }
        camera.yaw += dx * self.sensitivity;
        camera.pitch = (camera.pitch - dy * self.sensitivity).clamp(-1.54, 1.54);
    }

    pub fn on_scroll(&mut self, lines: f64) {
        let factor = if lines > 0.0 { 1.2 } else { 1.0 / 1.2 };
        self.speed_mps = (self.speed_mps * factor).clamp(0.5, 400.0);
    }

    pub fn step(&self, camera: &mut Camera, dt_s: f64) {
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
        if len > 1e-6 {
            let s = speed * dt_s / len;
            for a in 0..3 {
                camera.eye[a] += mv[a] * s;
            }
        }
    }
}
