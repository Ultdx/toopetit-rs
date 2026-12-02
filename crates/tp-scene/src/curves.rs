//! 3D curves for `voxel-object` documents (`sweep` and `pathArray`), matching `curves.ts`.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tp_math::{hypot3, js_cos, js_sin};

use crate::error::SceneError;

pub const TOLERANCE: f64 = 0.25;
pub const MAX_SEGMENTS: usize = 4096;

#[derive(Debug, Clone)]
pub struct Polyline {
    pub points: Vec<f64>,
    pub closed: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CurveTransform {
    #[serde(default)]
    pub position: Option<[f64; 3]>,
    #[serde(default)]
    pub rotation: Option<[f64; 4]>,
    #[serde(default)]
    pub scale: Option<f64>,
}

const CURVE_OPS: &[&str] = &[
    "line",
    "polyline",
    "arc",
    "circle",
    "ellipse",
    "bezier",
    "catmullRom",
    "composite",
];

pub fn is_curve(v: &Value) -> bool {
    v.get("op")
        .and_then(Value::as_str)
        .is_some_and(|op| CURVE_OPS.contains(&op))
}

fn as_vec(v: &Value, n: usize) -> Option<Vec<f64>> {
    let arr = v.as_array()?;
    if arr.len() != n {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for x in arr {
        let f = x.as_f64()?;
        if !f.is_finite() {
            return None;
        }
        out.push(f);
    }
    Some(out)
}

fn as_vec3(v: &Value) -> Option<[f64; 3]> {
    let a = as_vec(v, 3)?;
    Some([a[0], a[1], a[2]])
}

fn as_finite(v: &Value) -> Option<f64> {
    let f = v.as_f64()?;
    if f.is_finite() { Some(f) } else { None }
}

/// Validate a JSON curve node, returning an English error message with JSON path on failure.
pub fn validate_curve(c: &Value, path: &str, depth: usize) -> Result<(), SceneError> {
    let op = c
        .get("op")
        .and_then(Value::as_str)
        .filter(|s| CURVE_OPS.contains(s))
        .ok_or_else(|| {
            SceneError::geometry(format!(
                "{path}: expected curve op ({})",
                CURVE_OPS.join(", ")
            ))
        })?;
    if depth > 8 {
        return Err(SceneError::geometry(format!("{path}: curve nested too deeply")));
    }
    if let Some(t) = c.get("transform") {
        if let Some(pos) = t.get("position") {
            if as_vec3(pos).is_none() {
                return Err(SceneError::geometry(format!(
                    "{path}.transform.position: expected [x, y, z]"
                )));
            }
        }
        if let Some(rot) = t.get("rotation") {
            let ok = as_vec(rot, 4).is_some_and(|q| {
                ((q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt() - 1.0).abs()
                    <= 1e-3
            });
            if !ok {
                return Err(SceneError::geometry(format!(
                    "{path}.transform.rotation: expected normalized quaternion [x, y, z, w]"
                )));
            }
        }
        if let Some(sc) = t.get("scale") {
            if !as_finite(sc).is_some_and(|v| v > 0.0) {
                return Err(SceneError::geometry(format!(
                    "{path}.transform.scale: expected positive uniform scale"
                )));
            }
        }
    }
    if let Some(center) = c.get("center") {
        if as_vec3(center).is_none() {
            return Err(SceneError::geometry(format!(
                "{path}.center: expected [x, y, z]"
            )));
        }
    }

    let check_points = |min: usize, max: usize| -> Result<(), SceneError> {
        let pts = c
            .get("points")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                SceneError::geometry(format!(
                    "{path}.points: expected {min} to {max} [x, y, z] points"
                ))
            })?;
        if pts.len() < min || pts.len() > max || !pts.iter().all(|p| as_vec3(p).is_some()) {
            return Err(SceneError::geometry(format!(
                "{path}.points: expected {min} to {max} [x, y, z] points"
            )));
        }
        Ok(())
    };
    let check_positive = |k: &str| -> Result<(), SceneError> {
        if !c.get(k).and_then(as_finite).is_some_and(|v| v > 0.0) {
            return Err(SceneError::geometry(format!(
                "{path}.{k}: expected positive number"
            )));
        }
        Ok(())
    };

    match op {
        "line" => {
            let from = c.get("from").and_then(as_vec3).ok_or_else(|| {
                SceneError::geometry(format!("{path}: expected {{ from, to }}"))
            })?;
            let to = c.get("to").and_then(as_vec3).ok_or_else(|| {
                SceneError::geometry(format!("{path}: expected {{ from, to }}"))
            })?;
            if from == to {
                return Err(SceneError::geometry(format!("{path}: zero-length segment")));
            }
        }
        "polyline" | "catmullRom" => check_points(2, 1024)?,
        "bezier" => check_points(2, 8)?,
        "arc" => {
            check_positive("radius")?;
            let start = c.get("start").and_then(as_finite);
            let end = c.get("end").and_then(as_finite);
            match (start, end) {
                (Some(s), Some(e)) if e > s && e - s <= 360.0 => {}
                _ => {
                    return Err(SceneError::geometry(format!(
                        "{path}: expected angles start < end (degrees, span <= 360)"
                    )));
                }
            }
        }
        "circle" => check_positive("radius")?,
        "ellipse" => {
            let ok = c
                .get("radii")
                .and_then(|v| as_vec(v, 2))
                .is_some_and(|r| r[0] > 0.0 && r[1] > 0.0);
            if !ok {
                return Err(SceneError::geometry(format!(
                    "{path}.radii: expected positive [rx, rz]"
                )));
            }
        }
        "composite" => {
            let curves = c.get("curves").and_then(Value::as_array).ok_or_else(|| {
                SceneError::geometry(format!("{path}.curves: expected 1 to 256 curves"))
            })?;
            if curves.is_empty() || curves.len() > 256 {
                return Err(SceneError::geometry(format!(
                    "{path}.curves: expected 1 to 256 curves"
                )));
            }
            for (i, sub) in curves.iter().enumerate() {
                validate_curve(sub, &format!("{path}.curves[{i}]"), depth + 1)?;
            }
        }
        _ => unreachable!(),
    }

    let s = sample_curve(c)?;
    if s.points.len() / 3 > MAX_SEGMENTS + 1 {
        return Err(SceneError::geometry(format!(
            "{path}: exceeds {MAX_SEGMENTS} segments"
        )));
    }
    if op == "composite" {
        let curves = c["curves"].as_array().unwrap();
        for i in 1..curves.len() {
            let a = sample_curve(&curves[i - 1])?.points;
            let b = sample_curve(&curves[i])?.points;
            let n = a.len();
            if hypot3(a[n - 3] - b[0], a[n - 2] - b[1], a[n - 1] - b[2]) > 1e-3 {
                return Err(SceneError::geometry(format!(
                    "{path}.curves[{i}]: does not start where previous curve ended"
                )));
            }
        }
    }
    let p = &s.points;
    let mut i = 3;
    while i < p.len() {
        if hypot3(p[i] - p[i - 3], p[i + 1] - p[i - 2], p[i + 2] - p[i - 1]) < 1e-6 {
            return Err(SceneError::geometry(format!(
                "{path}: two consecutive sampled points coincide"
            )));
        }
        i += 3;
    }
    Ok(())
}

fn quat_matrix(q: [f64; 4]) -> [f64; 9] {
    let [x, y, z, w] = q;
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

fn arc_segments(r: f64, angle: f64) -> usize {
    let denom = 2.0 * (1.0 - TOLERANCE / r).max(-1.0).acos();
    ((angle / denom).ceil() as usize).max(2)
}

fn bezier_subdivide(ctrl: &[f64], out: &mut Vec<f64>, depth: usize) {
    let n = ctrl.len() / 3;
    let (ax, ay, az) = (ctrl[0], ctrl[1], ctrl[2]);
    let (bx, by, bz) = (ctrl[3 * n - 3], ctrl[3 * n - 2], ctrl[3 * n - 1]);
    let (dx, dy, dz) = (bx - ax, by - ay, bz - az);
    let l2 = dx * dx + dy * dy + dz * dz;
    let mut flat = 0.0f64;
    for i in 1..(n - 1) {
        let px = ctrl[3 * i] - ax;
        let py = ctrl[3 * i + 1] - ay;
        let pz = ctrl[3 * i + 2] - az;
        let t = if l2 > 0.0 {
            ((px * dx + py * dy + pz * dz) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        flat = flat.max(hypot3(px - t * dx, py - t * dy, pz - t * dz));
    }
    if flat <= TOLERANCE || depth >= 16 {
        out.extend_from_slice(&[bx, by, bz]);
        return;
    }
    let mut left = Vec::with_capacity(ctrl.len());
    let mut right_rev = Vec::with_capacity(ctrl.len());
    let mut work = ctrl.to_vec();
    for k in 0..n {
        left.extend_from_slice(&work[0..3]);
        let r_idx = 3 * (n - 1 - k);
        right_rev.push([work[r_idx], work[r_idx + 1], work[r_idx + 2]]);
        for i in 0..(n - 1 - k) {
            for a in 0..3 {
                work[3 * i + a] = (work[3 * i + a] + work[3 * i + 3 + a]) * 0.5;
            }
        }
    }
    let mut right = Vec::with_capacity(ctrl.len());
    for pt in right_rev.into_iter().rev() {
        right.extend_from_slice(&pt);
    }
    bezier_subdivide(&left, out, depth + 1);
    bezier_subdivide(&right, out, depth + 1);
}

/// Sample a validated JSON curve into a flat polyline within `TOLERANCE`.
pub fn sample_curve(c: &Value) -> Result<Polyline, SceneError> {
    let op = c
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| SceneError::geometry("curve missing 'op'"))?;
    let center = c.get("center").and_then(as_vec3).unwrap_or([0.0, 0.0, 0.0]);
    let mut out = Vec::new();
    let mut closed = false;

    match op {
        "line" => {
            let from = as_vec3(&c["from"]).unwrap();
            let to = as_vec3(&c["to"]).unwrap();
            out.extend_from_slice(&from);
            out.extend_from_slice(&to);
        }
        "polyline" => {
            for p in c["points"].as_array().unwrap() {
                out.extend_from_slice(&as_vec3(p).unwrap());
            }
            closed = c.get("closed").and_then(Value::as_bool).unwrap_or(false);
        }
        "arc" | "circle" | "ellipse" => {
            let full = op != "arc";
            let a0 = if op == "arc" {
                c["start"].as_f64().unwrap().to_radians()
            } else {
                0.0
            };
            let a1 = if op == "arc" {
                c["end"].as_f64().unwrap().to_radians()
            } else {
                std::f64::consts::TAU
            };
            let (rx, rz) = if op == "ellipse" {
                let r = as_vec(&c["radii"], 2).unwrap();
                (r[0], r[1])
            } else {
                let r = c["radius"].as_f64().unwrap();
                (r, r)
            };
            let n = (MAX_SEGMENTS + 1).min(arc_segments(rx.max(rz), a1 - a0));
            let count = if full { n } else { n + 1 };
            for i in 0..count {
                let a = a0 + ((a1 - a0) * i as f64) / n as f64;
                out.push(center[0] + rx * js_cos(a));
                out.push(center[1]);
                out.push(center[2] + rz * js_sin(a));
            }
            closed = full;
        }
        "bezier" => {
            let pts: Vec<[f64; 3]> = c["points"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| as_vec3(p).unwrap())
                .collect();
            out.extend_from_slice(&pts[0]);
            let flat: Vec<f64> = pts.iter().flat_map(|p| p.iter().copied()).collect();
            bezier_subdivide(&flat, &mut out, 0);
        }
        "catmullRom" => {
            let pts: Vec<[f64; 3]> = c["points"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| as_vec3(p).unwrap())
                .collect();
            let n = pts.len() as i32;
            closed = c.get("closed").and_then(Value::as_bool).unwrap_or(false);
            let at = |i: i32| -> [f64; 3] {
                if closed {
                    pts[i.rem_euclid(n) as usize]
                } else {
                    pts[i.clamp(0, n - 1) as usize]
                }
            };
            out.extend_from_slice(&pts[0]);
            let segs = if closed { n } else { n - 1 };
            for i in 0..segs {
                let p0 = at(i - 1);
                let p1 = at(i);
                let p2 = at(i + 1);
                let p3 = at(i + 2);
                let ctrl = [
                    p1[0],
                    p1[1],
                    p1[2],
                    p1[0] + (p2[0] - p0[0]) / 6.0,
                    p1[1] + (p2[1] - p0[1]) / 6.0,
                    p1[2] + (p2[2] - p0[2]) / 6.0,
                    p2[0] - (p3[0] - p1[0]) / 6.0,
                    p2[1] - (p3[1] - p1[1]) / 6.0,
                    p2[2] - (p3[2] - p1[2]) / 6.0,
                    p2[0],
                    p2[1],
                    p2[2],
                ];
                bezier_subdivide(&ctrl, &mut out, 0);
            }
            if closed && out.len() >= 3 {
                out.truncate(out.len() - 3);
            }
        }
        "composite" => {
            for (i, sub) in c["curves"].as_array().unwrap().iter().enumerate() {
                let p = sample_curve(sub)?.points;
                let start = if i > 0 { 3 } else { 0 };
                out.extend_from_slice(&p[start..]);
            }
            let n = out.len();
            if n > 6 && hypot3(out[n - 3] - out[0], out[n - 2] - out[1], out[n - 1] - out[2]) < 1e-3
            {
                out.truncate(n - 3);
                closed = true;
            }
        }
        other => return Err(SceneError::geometry(format!("unknown curve op '{other}'"))),
    }

    if let Some(t) = c.get("transform") {
        let r = t
            .get("rotation")
            .and_then(|v| as_vec(v, 4))
            .map(|q| quat_matrix([q[0], q[1], q[2], q[3]]));
        let sc = t.get("scale").and_then(Value::as_f64).unwrap_or(1.0);
        let p = t.get("position").and_then(as_vec3).unwrap_or([0.0, 0.0, 0.0]);
        let mut i = 0;
        while i < out.len() {
            let mut x = out[i] * sc;
            let mut y = out[i + 1] * sc;
            let mut z = out[i + 2] * sc;
            if let Some(m) = r {
                let nx = m[0] * x + m[1] * y + m[2] * z;
                let ny = m[3] * x + m[4] * y + m[5] * z;
                let nz = m[6] * x + m[7] * y + m[8] * z;
                x = nx;
                y = ny;
                z = nz;
            }
            out[i] = x + p[0];
            out[i + 1] = y + p[1];
            out[i + 2] = z + p[2];
            i += 3;
        }
    }

    Ok(Polyline {
        points: out,
        closed,
    })
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> [f64; 3] {
    let l = hypot3(a[0], a[1], a[2]);
    [a[0] / l, a[1] / l, a[2] / l]
}

fn turn(v: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let k = cross(a, b);
    let s = hypot3(k[0], k[1], k[2]);
    let c = dot(a, b);
    if s < 1e-12 {
        return if c > 0.0 { v } else { [-v[0], -v[1], -v[2]] };
    }
    let u = [k[0] / s, k[1] / s, k[2] / s];
    let uv = cross(u, v);
    let ud = dot(u, v);
    [
        v[0] * c + uv[0] * s + u[0] * ud * (1.0 - c),
        v[1] * c + uv[1] * s + u[1] * ud * (1.0 - c),
        v[2] * c + uv[2] * s + u[2] * ud * (1.0 - c),
    ]
}

/// Rotation-minimizing frames `(T, N, U)` (9 floats per segment) transported along a polyline.
pub fn transport_frames(points: &[f64], closed: bool, up: [f64; 3]) -> Vec<f64> {
    let n = points.len() / 3;
    let segs = if closed { n } else { n - 1 };
    let tan = |i: usize| -> [f64; 3] {
        let j = (i + 1) % n;
        norm([
            points[3 * j] - points[3 * i],
            points[3 * j + 1] - points[3 * i + 1],
            points[3 * j + 2] - points[3 * i + 2],
        ])
    };
    let mut t = tan(0);
    let dt = dot(up, t);
    let mut nrm = [up[0] - dt * t[0], up[1] - dt * t[1], up[2] - dt * t[2]];
    if hypot3(nrm[0], nrm[1], nrm[2]) < 1e-6 {
        nrm = [1.0 - t[0] * t[0], -t[0] * t[1], -t[0] * t[2]];
    }
    nrm = norm(nrm);
    let mut ts = Vec::with_capacity(segs);
    let mut ns = Vec::with_capacity(segs);
    ts.push(t);
    ns.push(nrm);
    for i in 1..segs {
        let t1 = tan(i);
        nrm = norm(turn(nrm, t, t1));
        t = t1;
        ts.push(t);
        ns.push(nrm);
    }
    if closed && segs > 1 {
        let back = norm(turn(ns[segs - 1], ts[segs - 1], ts[0]));
        let phi = dot(cross(ns[0], back), ts[0]).atan2(dot(ns[0], back));
        for i in 1..segs {
            let a = (phi * i as f64) / segs as f64;
            let u = cross(ns[i], ts[i]);
            let ca = js_cos(a);
            let sa = js_sin(a);
            ns[i] = norm([
                ns[i][0] * ca + u[0] * sa,
                ns[i][1] * ca + u[1] * sa,
                ns[i][2] * ca + u[2] * sa,
            ]);
        }
    }
    let mut out = Vec::with_capacity(segs * 9);
    for i in 0..segs {
        let u = cross(ns[i], ts[i]);
        out.extend_from_slice(&ts[i]);
        out.extend_from_slice(&ns[i]);
        out.extend_from_slice(&u);
    }
    out
}
