//! 3D scalar fields for `voxel-object` documents (`threshold`, `displace`, `paintByField`),
//! matching `fields.ts` with exact value ranges `[lo, hi]` and Lipschitz slope bounds `lip`.

use std::sync::Arc;

use serde_json::Value;
use tp_math::GradientNoise3;

use crate::error::SceneError;

const NOISE_SLOPE: f64 = 6.0;

const FIELD_OPS: &[&str] = &[
    "constant",
    "position",
    "noise",
    "gradient",
    "add",
    "sub",
    "mul",
    "min",
    "max",
    "lerp",
    "distance",
];

pub fn is_field(v: &Value) -> bool {
    v.get("op")
        .and_then(Value::as_str)
        .is_some_and(|op| FIELD_OPS.contains(&op))
}

fn as_finite(v: &Value) -> Option<f64> {
    let f = v.as_f64()?;
    if f.is_finite() { Some(f) } else { None }
}

fn as_int(v: &Value) -> Option<i64> {
    if let Some(i) = v.as_i64() {
        return Some(i);
    }
    let f = v.as_f64()?;
    if f.is_finite() && f.fract() == 0.0 && f.abs() <= 9e15 {
        Some(f as i64)
    } else {
        None
    }
}

fn as_vec(v: &Value, n: usize) -> Option<Vec<f64>> {
    let arr = v.as_array()?;
    if arr.len() != n {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for x in arr {
        out.push(as_finite(x)?);
    }
    Some(out)
}

/// Validate a JSON scalar field expression.
pub fn validate_field<V>(
    f: &Value,
    path: &str,
    validate_volume: &mut V,
    depth: usize,
) -> Result<(), SceneError>
where
    V: FnMut(&Value, &str) -> Result<(), SceneError>,
{
    let op = f
        .get("op")
        .and_then(Value::as_str)
        .filter(|s| FIELD_OPS.contains(s))
        .ok_or_else(|| {
            SceneError::geometry(format!(
                "{path}: expected field op ({})",
                FIELD_OPS.join(", ")
            ))
        })?;
    if depth > 32 {
        return Err(SceneError::geometry(format!("{path}: field nested too deeply")));
    }
    match op {
        "constant" => {
            if f.get("value").and_then(as_finite).is_none() {
                return Err(SceneError::geometry(format!("{path}.value: expected number")));
            }
        }
        "position" => {
            if !matches!(f.get("axis").and_then(Value::as_str), Some("x" | "y" | "z")) {
                return Err(SceneError::geometry(format!(
                    "{path}.axis: expected 'x', 'y', or 'z'"
                )));
            }
        }
        "noise" => {
            if f.get("seed").and_then(as_int).is_none() {
                return Err(SceneError::geometry(format!(
                    "{path}.seed: expected integer seed"
                )));
            }
            if !f.get("scale").and_then(as_finite).is_some_and(|v| v >= 1.0) {
                return Err(SceneError::geometry(format!(
                    "{path}.scale: expected period >= 1 cm"
                )));
            }
            if let Some(oct) = f.get("octaves") {
                if !as_int(oct).is_some_and(|v| (1..=6).contains(&v)) {
                    return Err(SceneError::geometry(format!(
                        "{path}.octaves: expected integer from 1 to 6"
                    )));
                }
            }
            if let Some(amp) = f.get("amplitude") {
                if !as_finite(amp).is_some_and(|v| (0.0..=1000.0).contains(&v)) {
                    return Err(SceneError::geometry(format!(
                        "{path}.amplitude: expected number in 0..=1000"
                    )));
                }
            }
        }
        "gradient" => {
            let from = f.get("from").and_then(|v| as_vec(v, 3));
            let to = f.get("to").and_then(|v| as_vec(v, 3));
            match (from, to) {
                (Some(a), Some(b)) if a != b => {}
                _ => {
                    return Err(SceneError::geometry(format!(
                        "{path}: expected distinct {{ from, to }} vectors"
                    )));
                }
            }
            if let Some(vals) = f.get("values") {
                if as_vec(vals, 2).is_none() {
                    return Err(SceneError::geometry(format!(
                        "{path}.values: expected [v0, v1]"
                    )));
                }
            }
        }
        "add" | "sub" | "mul" | "min" | "max" => {
            validate_field(&f["a"], &format!("{path}.a"), validate_volume, depth + 1)?;
            validate_field(&f["b"], &format!("{path}.b"), validate_volume, depth + 1)?;
        }
        "lerp" => {
            validate_field(&f["a"], &format!("{path}.a"), validate_volume, depth + 1)?;
            validate_field(&f["b"], &format!("{path}.b"), validate_volume, depth + 1)?;
            validate_field(&f["t"], &format!("{path}.t"), validate_volume, depth + 1)?;
        }
        "distance" => {
            validate_volume(&f["of"], &format!("{path}.of"))?;
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// Thread-safe compiled scalar field with exact `[lo, hi]` value range and Lipschitz bound `lip`.
#[derive(Clone)]
pub struct CompiledField {
    pub lo: f64,
    pub hi: f64,
    pub lip: f64,
    kind: Arc<FieldExpr>,
}

pub type DistanceFn = Arc<dyn Fn(f64, f64, f64) -> f64 + Send + Sync>;

enum FieldExpr {
    Constant(f64),
    Position(usize),
    Noise {
        noise: GradientNoise3,
        octaves: usize,
        amp: f64,
        inv: f64,
        norm: f64,
    },
    Gradient {
        from: [f64; 3],
        d: [f64; 3],
        l2: f64,
        v0: f64,
        v1: f64,
    },
    Add(CompiledField, CompiledField),
    Sub(CompiledField, CompiledField),
    Mul(CompiledField, CompiledField),
    Min(CompiledField, CompiledField),
    Max(CompiledField, CompiledField),
    Lerp(CompiledField, CompiledField, CompiledField),
    Distance(DistanceFn),
}

impl std::fmt::Debug for CompiledField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledField")
            .field("lo", &self.lo)
            .field("hi", &self.hi)
            .field("lip", &self.lip)
            .finish()
    }
}

impl CompiledField {
    #[inline]
    pub fn eval(&self, x: f64, y: f64, z: f64) -> f64 {
        match &*self.kind {
            FieldExpr::Constant(v) => *v,
            FieldExpr::Position(0) => x,
            FieldExpr::Position(1) => y,
            FieldExpr::Position(_) => z,
            FieldExpr::Noise {
                noise,
                octaves,
                amp,
                inv,
                norm,
            } => {
                let mut v = 0.0;
                let mut w = 1.0;
                let mut k = *inv;
                for o in 0..*octaves {
                    let of = o as f64;
                    let s = noise
                        .sample(x * k + 17.3 * of, y * k + 31.7 * of, z * k + 7.1 * of)
                        .clamp(-1.0, 1.0);
                    v += w * s;
                    w *= 0.5;
                    k *= 2.0;
                }
                (amp * v) / norm
            }
            FieldExpr::Gradient {
                from,
                d,
                l2,
                v0,
                v1,
            } => {
                let t = (((x - from[0]) * d[0] + (y - from[1]) * d[1] + (z - from[2]) * d[2])
                    / l2)
                    .clamp(0.0, 1.0);
                v0 + (v1 - v0) * t
            }
            FieldExpr::Add(a, b) => a.eval(x, y, z) + b.eval(x, y, z),
            FieldExpr::Sub(a, b) => a.eval(x, y, z) - b.eval(x, y, z),
            FieldExpr::Mul(a, b) => a.eval(x, y, z) * b.eval(x, y, z),
            FieldExpr::Min(a, b) => a.eval(x, y, z).min(b.eval(x, y, z)),
            FieldExpr::Max(a, b) => a.eval(x, y, z).max(b.eval(x, y, z)),
            FieldExpr::Lerp(a, b, t) => {
                let k = t.eval(x, y, z).clamp(0.0, 1.0);
                let va = a.eval(x, y, z);
                va + (b.eval(x, y, z) - va) * k
            }
            FieldExpr::Distance(f) => f(x, y, z),
        }
    }
}

/// Compile a validated JSON scalar field expression.
pub fn compile_field<D, S>(
    f: &Value,
    distance: &mut D,
    mix_seed: &mut S,
) -> Result<CompiledField, SceneError>
where
    D: FnMut(&Value) -> Result<(DistanceFn, f64), SceneError>,
    S: FnMut(i32) -> i32,
{
    let op = f["op"].as_str().unwrap_or("");
    let (kind, lo, hi, lip) = match op {
        "constant" => {
            let v = f["value"].as_f64().unwrap();
            (FieldExpr::Constant(v), v, v, 0.0)
        }
        "position" => {
            let a = match f["axis"].as_str().unwrap() {
                "x" => 0,
                "y" => 1,
                _ => 2,
            };
            (FieldExpr::Position(a), f64::NEG_INFINITY, f64::INFINITY, 1.0)
        }
        "noise" => {
            let octaves = f.get("octaves").and_then(as_int).unwrap_or(1) as usize;
            let amp = f.get("amplitude").and_then(as_finite).unwrap_or(1.0);
            let seed = mix_seed(f["seed"].as_i64().unwrap_or(0) as i32);
            let scale = f["scale"].as_f64().unwrap();
            let inv = 1.0 / scale;
            let mut norm = 0.0;
            for o in 0..octaves {
                norm += 0.5_f64.powi(o as i32);
            }
            let lip = (amp * NOISE_SLOPE * inv * octaves as f64) / norm;
            (
                FieldExpr::Noise {
                    noise: GradientNoise3::new(seed),
                    octaves,
                    amp,
                    inv,
                    norm,
                },
                -amp,
                amp,
                lip,
            )
        }
        "gradient" => {
            let fa = as_vec(&f["from"], 3).unwrap();
            let ta = as_vec(&f["to"], 3).unwrap();
            let from = [fa[0], fa[1], fa[2]];
            let d = [ta[0] - fa[0], ta[1] - fa[1], ta[2] - fa[2]];
            let l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let (v0, v1) = f
                .get("values")
                .and_then(|v| as_vec(v, 2))
                .map_or((0.0, 1.0), |v| (v[0], v[1]));
            (
                FieldExpr::Gradient {
                    from,
                    d,
                    l2,
                    v0,
                    v1,
                },
                v0.min(v1),
                v0.max(v1),
                (v1 - v0).abs() / l2.sqrt(),
            )
        }
        "add" | "sub" | "mul" | "min" | "max" => {
            let a = compile_field(&f["a"], distance, mix_seed)?;
            let b = compile_field(&f["b"], distance, mix_seed)?;
            match op {
                "add" => {
                    let (lo, hi, lip) = (a.lo + b.lo, a.hi + b.hi, a.lip + b.lip);
                    (FieldExpr::Add(a, b), lo, hi, lip)
                }
                "sub" => {
                    let (lo, hi, lip) = (a.lo - b.hi, a.hi - b.lo, a.lip + b.lip);
                    (FieldExpr::Sub(a, b), lo, hi, lip)
                }
                "min" => {
                    let (lo, hi, lip) = (a.lo.min(b.lo), a.hi.min(b.hi), a.lip.max(b.lip));
                    (FieldExpr::Min(a, b), lo, hi, lip)
                }
                "max" => {
                    let (lo, hi, lip) = (a.lo.max(b.lo), a.hi.max(b.hi), a.lip.max(b.lip));
                    (FieldExpr::Max(a, b), lo, hi, lip)
                }
                _ => {
                    let p = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi];
                    let clean = |v: f64| if v.is_nan() { f64::INFINITY } else { v };
                    let lo = p.iter().copied().map(clean).fold(f64::INFINITY, f64::min);
                    let hi = p.iter().copied().map(clean).fold(f64::NEG_INFINITY, f64::max);
                    let mut lip = a.lo.abs().max(a.hi.abs()) * b.lip
                        + b.lo.abs().max(b.hi.abs()) * a.lip;
                    if lip.is_nan() {
                        lip = f64::INFINITY;
                    }
                    (FieldExpr::Mul(a, b), lo, hi, lip)
                }
            }
        }
        "lerp" => {
            let a = compile_field(&f["a"], distance, mix_seed)?;
            let b = compile_field(&f["b"], distance, mix_seed)?;
            let t = compile_field(&f["t"], distance, mix_seed)?;
            let lo = a.lo.min(b.lo);
            let hi = a.hi.max(b.hi);
            let mut lip = a.lip + b.lip + (hi - lo) * t.lip;
            if lip.is_nan() {
                lip = f64::INFINITY;
            }
            (FieldExpr::Lerp(a, b, t), lo, hi, lip)
        }
        "distance" => {
            let (df, lip) = distance(&f["of"])?;
            (FieldExpr::Distance(df), f64::NEG_INFINITY, f64::INFINITY, lip)
        }
        other => return Err(SceneError::geometry(format!("unknown field op '{other}'"))),
    };

    Ok(CompiledField {
        lo,
        hi,
        lip,
        kind: Arc::new(kind),
    })
}
