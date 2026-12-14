//! What a look has of its own when it is seen close (`docs/architecture/matters.md`): the sun through its matter, its worn edges and its hollows,
//! its relief finer than a voxel, and what it shows of the way a displaced rock is cut. Each is optional; a look without them is drawn as it was.

use serde::{Deserialize, Serialize};

use crate::materials::{Look, LookLayer};

/// How far around a point the turn of its surface is read when a look does not say (m).
pub const CURVE_REACH: f64 = 0.15;

/// Its edges paler, its hollows darker: what wear and dirt do to a rock, a step or a beam.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LookWear {
    /// How much paler an edge is, 0 (default) to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edges: Option<f64>,
    /// How much darker a hollow is, 0 (default) to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hollows: Option<f64>,
    /// How far around a point its surface is read to tell one from the other ([`CURVE_REACH`], 0.03 to 2 m): the size of the edges it finds. The
    /// look's layers' `mask.curve` read the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reach: Option<f64>,
}

/// Its relief finer than a voxel, seen within some metres and gone before it comes under the pixel.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LookGrain {
    /// The size of its grains (m), 0.002 to 0.1; half and a quarter of it with it.
    pub size: f64,
    /// How much it stands out in the light, 0 to 1 (0.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relief: Option<f64>,
    /// How much its pits are darker and its bumps paler, 0 to 1 (0.3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shade: Option<f64>,
}

/// What it shows of the way a displaced rock is cut (`generator.params.displacement`); nothing where the relief is not displaced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LookCut {
    /// How far apart the shades drawn for its blocks are, 0 (default) to 1 (a third lighter or darker).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocks: Option<f64>,
    /// How much of `color` the bottom of its fissures takes, 0 (default) to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fissures: Option<f64>,
    /// The colour deep in a fissure, linear ([`LookCut::COLOR`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<[f64; 3]>,
}

impl LookCut {
    /// Ochre: what water leaves in limestone.
    pub const COLOR: [f64; 3] = [0.42, 0.25, 0.12];
}

/// Where a layer shows by the turn of the surface: -1 the bottom of a hollow, 0 flat, 1 a sharp edge; from nothing at `from` to all of it at `to`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurveRamp {
    pub from: f64,
    pub to: f64,
}

fn check(v: Option<f64>, name: &str, lo: f64, hi: f64) -> Result<(), String> {
    match v {
        Some(v) if !(v.is_finite() && v >= lo && v <= hi) => Err(format!("{name}: expected a number from {lo} to {hi}, got {v}")),
        _ => Ok(()),
    }
}

/// Whether one of a look's layers is masked by the turn of the surface.
pub fn masked_by_curve(layers: Option<&[LookLayer]>) -> bool {
    layers.is_some_and(|l| l.iter().any(|l| l.mask.as_ref().is_some_and(|m| m.curve.is_some())))
}

/// What a look may not ask for of what is seen close.
pub fn validate_close(l: &Look) -> Result<(), String> {
    check(l.translucency, "translucency", 0.0, 1.0)?;
    if let Some(w) = l.wear {
        check(w.edges, "wear.edges", 0.0, 1.0)?;
        check(w.hollows, "wear.hollows", 0.0, 1.0)?;
        check(w.reach, "wear.reach", 0.03, 2.0)?;
    }
    if let Some(g) = l.grain {
        check(Some(g.size), "grain.size", 0.002, 0.1)?;
        check(g.relief, "grain.relief", 0.0, 1.0)?;
        check(g.shade, "grain.shade", 0.0, 1.0)?;
    }
    if let Some(c) = l.cut {
        check(c.blocks, "cut.blocks", 0.0, 1.0)?;
        check(c.fissures, "cut.fissures", 0.0, 1.0)?;
        for v in c.color.into_iter().flatten() {
            check(Some(v), "cut.color", 0.0, 1.0)?;
        }
    }
    for (i, r) in l.layers.iter().flatten().enumerate().filter_map(|(i, y)| Some((i, y.mask.as_ref()?.curve?))) {
        if !(-1.0..=1.0).contains(&r.from) || !(-1.0..=1.0).contains(&r.to) || r.from == r.to {
            return Err(format!("layers[{i}].mask.curve: distinct `from` and `to` from -1 (a hollow) to 1 (an edge) required"));
        }
    }
    if l.surface.is_some() && masked_by_curve(l.layers.as_deref()) {
        return Err("mask.curve: not in a look with a `surface`: its layers are baked in a tile, which knows no edge (use `wear`)".into());
    }
    // (their words are those of a glass's tint and of a lamp's strength)
    let any = l.translucency.is_some() || l.wear.is_some() || l.grain.is_some() || l.cut.is_some() || masked_by_curve(l.layers.as_deref());
    if any && (l.opacity.unwrap_or(1.0) < 1.0 || l.emission.is_some_and(|e| e.iter().any(|&v| v > 0.0))) {
        return Err("translucency, wear, grain, cut and mask.curve: for an opaque look without an emission".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LookDraft, LookSpec, Palette};

    fn made(look: serde_json::Value) -> Result<Look, String> {
        let mut p = Palette::new();
        let d: LookDraft = serde_json::from_value(look).map_err(|e| e.to_string())?;
        let i = p.define_look(LookSpec::Inline(d)).map_err(|e| e.to_string())?;
        Ok(p.looks()[i as usize].clone())
    }

    #[test]
    fn a_look_keeps_what_it_asks_for_and_says_nothing_of_the_rest() {
        let asked = serde_json::json!({"id": "x", "color": [0.5, 0.5, 0.5], "translucency": 0.6, "wear": {"edges": 0.5, "hollows": 0.7, "reach": 0.2},
            "grain": {"size": 0.012}, "cut": {"blocks": 0.5, "fissures": 0.6, "color": [0.4, 0.2, 0.1]}});
        let l = made(asked.clone()).unwrap();
        assert_eq!(serde_json::to_value(&l).unwrap(), asked);
        // (a save, a join: the same look on the other side)
        let mut p = Palette::new();
        p.define_look(LookSpec::Inline(serde_json::from_value(asked).unwrap())).unwrap();
        let mut q = Palette::new();
        q.apply_state(&p.state()).unwrap();
        assert_eq!(p.looks(), q.looks());
        let plain = serde_json::json!({"id": "y", "color": [0.5, 0.5, 0.5]});
        assert_eq!(serde_json::to_value(made(plain.clone()).unwrap()).unwrap(), plain, "a look that asks for nothing is written as it was");
    }

    #[test]
    fn two_looks_that_differ_by_it_alone_are_two() {
        let mut p = Palette::new();
        let mut of = |v: serde_json::Value| p.define_look(LookSpec::Inline(serde_json::from_value(v).unwrap())).unwrap();
        let a = of(serde_json::json!({"color": [0.5, 0.5, 0.5]}));
        for (k, v) in [("translucency", serde_json::json!(0.5)), ("wear", serde_json::json!({"edges": 1})), ("grain", serde_json::json!({"size": 0.01})), ("cut", serde_json::json!({"blocks": 1}))] {
            let mut l = serde_json::json!({"color": [0.5, 0.5, 0.5]});
            l[k] = v;
            assert_ne!(a, of(l), "{k}");
        }
    }

    #[test]
    fn a_wrong_value_is_refused_with_its_name() {
        let layer = |m: serde_json::Value| serde_json::json!({"color": [1, 1, 1], "layers": [{"noise": "fractal", "scale": 1, "mask": {"curve": m}}]});
        for (look, says) in [
            (serde_json::json!({"color": [1, 1, 1], "translucency": 1.5}), "translucency"),
            (serde_json::json!({"color": [1, 1, 1], "wear": {"edges": -0.1}}), "wear.edges"),
            (serde_json::json!({"color": [1, 1, 1], "wear": {"reach": 5}}), "wear.reach"),
            (serde_json::json!({"color": [1, 1, 1], "wear": {"egdes": 0.1}}), "egdes"),
            (serde_json::json!({"color": [1, 1, 1], "grain": {"size": 1}}), "grain.size"),
            (serde_json::json!({"color": [1, 1, 1], "grain": {}}), "size"),
            (serde_json::json!({"color": [1, 1, 1], "cut": {"fissures": 2}}), "cut.fissures"),
            (serde_json::json!({"color": [1, 1, 1], "cut": {"color": [2, 0, 0]}}), "cut.color"),
            (serde_json::json!({"color": [1, 1, 1], "opacity": 0.5, "wear": {"edges": 0.5}}), "opaque"),
            (serde_json::json!({"color": [1, 1, 1], "emission": [1, 0, 0], "translucency": 0.5}), "emission"),
            (layer(serde_json::json!({"from": 0.1, "to": 0.1})), "mask.curve"),
            (layer(serde_json::json!({"from": 0.1, "to": 3})), "mask.curve"),
            (serde_json::json!({"color": [1, 1, 1], "surface": {"size": 2}, "layers": [{"noise": "fractal", "scale": 1, "mask": {"curve": {"from": 0, "to": 1}}}]}), "surface"),
        ] {
            let e = made(look.clone()).expect_err(&look.to_string());
            assert!(e.contains(says), "{look}: {e}");
        }
        assert!(made(layer(serde_json::json!({"from": -0.1, "to": -0.5}))).is_ok());
    }
}
