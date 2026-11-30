//! Image styles: outlines, cel shading, pixel art, quantization, and painterly post-processing.
//!
//! Pure CPU definitions, validation, palette lookup, and OKLab/Bayer quantization matching
//! the reference engine and WGSL shaders.

use serde::{Deserialize, Serialize};

pub const PALETTE_MOST: usize = 32;

/// Full resolved image style parameters read by the renderer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageStyle {
    // Outlines
    pub outline: f64,
    pub outline_width: f64,
    pub outline_color: [f64; 3],
    pub outline_depth: f64,
    pub outline_crease: f64,
    pub outline_objects: bool,
    pub outline_materials: bool,
    pub outline_near: f64,
    pub outline_far: f64,
    // Cel shading
    pub cel: f64,
    pub cel_bands: f64,
    pub cel_ambient: f64,
    pub cel_soft: f64,
    pub cel_spec: f64,
    pub cel_rim: f64,
    pub cel_shadow_tint: [f64; 3],
    // Pixel art
    pub pixel_size: u32,
    pub palette: PaletteChoice,
    pub palette_levels: f64,
    pub dither: f64,
    pub dither_size: u32,
    // Painterly
    pub paint: f64,
    pub paint_radius: f64,
    pub paint_sharp: f64,
    pub paint_hard: f64,
    pub paint_canvas: f64,
    pub paint_streaks: f64,
    pub paint_saturation: f64,
    pub paint_scale: f64,
    pub paint_step: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PaletteChoice {
    Named(String),
    Custom(Vec<String>),
}

impl Default for PaletteChoice {
    fn default() -> Self {
        Self::Named(String::new())
    }
}

/// Partial style configuration as authored in a scene's `environment.style`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StyleOverride {
    #[serde(default)]
    pub preset: Option<String>,
    pub outline: Option<f64>,
    pub outline_width: Option<f64>,
    pub outline_color: Option<[f64; 3]>,
    pub outline_depth: Option<f64>,
    pub outline_crease: Option<f64>,
    pub outline_objects: Option<bool>,
    pub outline_materials: Option<bool>,
    pub outline_near: Option<f64>,
    pub outline_far: Option<f64>,
    pub cel: Option<f64>,
    pub cel_bands: Option<f64>,
    pub cel_ambient: Option<f64>,
    pub cel_soft: Option<f64>,
    pub cel_spec: Option<f64>,
    pub cel_rim: Option<f64>,
    pub cel_shadow_tint: Option<[f64; 3]>,
    pub pixel_size: Option<f64>,
    pub palette: Option<PaletteChoice>,
    pub palette_levels: Option<f64>,
    pub dither: Option<f64>,
    pub dither_size: Option<f64>,
    pub paint: Option<f64>,
    pub paint_radius: Option<f64>,
    pub paint_sharp: Option<f64>,
    pub paint_hard: Option<f64>,
    pub paint_canvas: Option<f64>,
    pub paint_streaks: Option<f64>,
    pub paint_saturation: Option<f64>,
    pub paint_scale: Option<f64>,
    pub paint_step: Option<f64>,
}

/// A scene's `environment.style`: either a preset name or an object of overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StyleChoice {
    Preset(String),
    Fields(Box<StyleOverride>),
}

impl Default for ImageStyle {
    fn default() -> Self {
        neutral_style()
    }
}

/// Neutral renderer defaults (every style feature off).
pub fn neutral_style() -> ImageStyle {
    ImageStyle {
        outline: 0.0,
        outline_width: 1.0,
        outline_color: [0.0, 0.0, 0.0],
        outline_depth: 0.04,
        outline_crease: 0.0,
        outline_objects: true,
        outline_materials: false,
        outline_near: 40.0,
        outline_far: 160.0,
        cel: 0.0,
        cel_bands: 2.0,
        cel_ambient: 2.0,
        cel_soft: 0.04,
        cel_spec: 0.0,
        cel_rim: 0.0,
        cel_shadow_tint: [1.0, 1.0, 1.0],
        pixel_size: 0,
        palette: PaletteChoice::Named(String::new()),
        palette_levels: 0.0,
        dither: 0.0,
        dither_size: 4,
        paint: 0.0,
        paint_radius: 5.0,
        paint_sharp: 4.0,
        paint_hard: 8.0,
        paint_canvas: 0.05,
        paint_streaks: 0.3,
        paint_saturation: 1.1,
        paint_scale: 1.0,
        paint_step: 2.0,
    }
}

/// The style presets (`STYLE_PRESETS`) and named palettes (`PALETTES`) by their English names; a scene written for the oracle
/// names them in French (`aucun`, `bd`, `gravure`, `peinture`; `encre`, `terre`), read as these.
pub const STYLE_PRESET_NAMES: [&str; 6] = ["none", "comic", "pixel", "pixel8", "engraving", "painting"];
pub const PALETTE_NAMES: [&str; 3] = ["ink", "sepia", "earth"];

/// The English name of a preset or palette a scene names (the oracle's French names mapped; any other name as it is).
pub fn english_style_name(name: &str) -> &str {
    match name {
        "aucun" => "none",
        "bd" => "comic",
        "gravure" => "engraving",
        "peinture" => "painting",
        "encre" => "ink",
        "terre" => "earth",
        other => other,
    }
}

/// Built-in named sRGB hex palettes (matched by scene JSON names).
pub fn named_palette(name: &str) -> Option<&'static [&'static str]> {
    match english_style_name(name) {
        "ink" => Some(&["#1a1820", "#f0e8d2"]),
        "sepia" => Some(&["#2b1d14", "#6b4a2f", "#b08a5a", "#eedcb5"]),
        "earth" => Some(&[
            "#14121a", "#2b2833", "#4a4652", "#6f6a75", "#9a95a0", "#c4c0c6", "#e9e6e0", "#fbf8f0",
            "#3b241b", "#5e3a26", "#8a5a3b", "#b07f52", "#c9a26b", "#dcc08c", "#ecdcb4", "#f5ead0",
            "#1c3220", "#2f5130", "#4f7a34", "#78a24a", "#a8c86a", "#1b2f4f", "#2f5a8a", "#4f8cc0",
            "#8fc3e3", "#c6e4f2", "#7a2a22", "#b8402e", "#e07a3a", "#e8b23a", "#f2d670", "#d9a184",
        ]),
        _ => None,
    }
}

/// Check whether a preset name is recognized.
pub fn is_valid_preset(name: &str) -> bool {
    STYLE_PRESET_NAMES.contains(&english_style_name(name))
}

fn apply_preset(s: &mut ImageStyle, name: &str) {
    match english_style_name(name) {
        "none" => {}
        "comic" => {
            s.outline = 1.0;
            s.outline_width = 1.0;
            s.outline_crease = 45.0;
            s.cel = 1.0;
            s.cel_bands = 2.0;
            s.cel_ambient = 2.0;
            s.cel_spec = 0.5;
            s.cel_rim = 0.25;
            s.cel_shadow_tint = [0.72, 0.78, 1.0];
        }
        "pixel" => {
            s.outline = 0.8;
            s.outline_width = 1.0;
            s.outline_far = 120.0;
            s.cel = 1.0;
            s.cel_bands = 3.0;
            s.cel_ambient = 2.0;
            s.pixel_size = 4;
            s.palette_levels = 32.0;
            s.dither = 0.15;
            s.dither_size = 4;
        }
        "pixel8" => {
            s.outline = 0.8;
            s.outline_width = 1.0;
            s.outline_far = 120.0;
            s.cel = 1.0;
            s.cel_bands = 3.0;
            s.cel_ambient = 2.0;
            s.pixel_size = 4;
            s.palette = PaletteChoice::Named("earth".into());
            s.dither = 0.35;
            s.dither_size = 4;
        }
        "engraving" => {
            s.outline = 1.0;
            s.outline_width = 1.0;
            s.outline_crease = 50.0;
            s.cel = 1.0;
            s.cel_bands = 3.0;
            s.cel_ambient = 3.0;
            s.pixel_size = 2;
            s.palette = PaletteChoice::Named("ink".into());
            s.dither = 1.0;
            s.dither_size = 8;
        }
        "painting" => {
            s.paint = 1.0;
            s.paint_saturation = 1.15;
        }
        _ => {}
    }
}

/// Resolve a scene style choice (neutral -> preset -> field overrides).
pub fn resolve_style(choice: Option<&StyleChoice>) -> ImageStyle {
    let mut s = neutral_style();
    let Some(choice) = choice else {
        return s;
    };
    match choice {
        StyleChoice::Preset(name) => {
            apply_preset(&mut s, name);
        }
        StyleChoice::Fields(o) => {
            if let Some(ref preset) = o.preset {
                apply_preset(&mut s, preset);
            }
            if let Some(v) = o.outline { s.outline = v; }
            if let Some(v) = o.outline_width { s.outline_width = v; }
            if let Some(v) = o.outline_color { s.outline_color = v; }
            if let Some(v) = o.outline_depth { s.outline_depth = v; }
            if let Some(v) = o.outline_crease { s.outline_crease = v; }
            if let Some(v) = o.outline_objects { s.outline_objects = v; }
            if let Some(v) = o.outline_materials { s.outline_materials = v; }
            if let Some(v) = o.outline_near { s.outline_near = v; }
            if let Some(v) = o.outline_far { s.outline_far = v; }
            if let Some(v) = o.cel { s.cel = v; }
            if let Some(v) = o.cel_bands { s.cel_bands = v; }
            if let Some(v) = o.cel_ambient { s.cel_ambient = v; }
            if let Some(v) = o.cel_soft { s.cel_soft = v; }
            if let Some(v) = o.cel_spec { s.cel_spec = v; }
            if let Some(v) = o.cel_rim { s.cel_rim = v; }
            if let Some(v) = o.cel_shadow_tint { s.cel_shadow_tint = v; }
            if let Some(v) = o.pixel_size { s.pixel_size = v as u32; }
            if let Some(ref v) = o.palette { s.palette = v.clone(); }
            if let Some(v) = o.palette_levels { s.palette_levels = v; }
            if let Some(v) = o.dither { s.dither = v; }
            if let Some(v) = o.dither_size { s.dither_size = v as u32; }
            if let Some(v) = o.paint { s.paint = v; }
            if let Some(v) = o.paint_radius { s.paint_radius = v; }
            if let Some(v) = o.paint_sharp { s.paint_sharp = v; }
            if let Some(v) = o.paint_hard { s.paint_hard = v; }
            if let Some(v) = o.paint_canvas { s.paint_canvas = v; }
            if let Some(v) = o.paint_streaks { s.paint_streaks = v; }
            if let Some(v) = o.paint_saturation { s.paint_saturation = v; }
            if let Some(v) = o.paint_scale { s.paint_scale = v; }
            if let Some(v) = o.paint_step { s.paint_step = v; }
        }
    }
    s
}

fn parse_hex_rgb(hex: &str) -> Option<[f64; 3]> {
    let b = hex.as_bytes();
    if b.len() != 7 || b[0] != b'#' {
        return None;
    }
    let r = u8::from_str_radix(&hex[1..3], 16).ok()?;
    let g = u8::from_str_radix(&hex[3..5], 16).ok()?;
    let bl = u8::from_str_radix(&hex[5..7], 16).ok()?;
    Some([r as f64 / 255.0, g as f64 / 255.0, bl as f64 / 255.0])
}

/// Extract sRGB `[0, 1]` colors (at most `PALETTE_MOST`) from a `PaletteChoice`.
pub fn palette_colors(choice: &PaletteChoice) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    match choice {
        PaletteChoice::Named(name) => {
            if let Some(list) = named_palette(name) {
                for hex in list.iter().take(PALETTE_MOST) {
                    if let Some(rgb) = parse_hex_rgb(hex) {
                        out.push(rgb);
                    }
                }
            }
        }
        PaletteChoice::Custom(list) => {
            for hex in list.iter().take(PALETTE_MOST) {
                if let Some(rgb) = parse_hex_rgb(hex) {
                    out.push(rgb);
                }
            }
        }
    }
    out
}

fn num_in(v: f64, lo: f64, hi: f64) -> bool {
    v.is_finite() && v >= lo && v <= hi
}

fn valid_color(c: [f64; 3]) -> bool {
    c.iter().all(|&x| num_in(x, 0.0, 64.0))
}

/// Validate a scene's `environment.style`, returning an English error message if invalid.
pub fn validate_style(choice: &StyleChoice) -> Result<(), String> {
    match choice {
        StyleChoice::Preset(name) => {
            if is_valid_preset(name) {
                Ok(())
            } else {
                Err(format!(
                    "style: unknown preset '{name}' (expected none, comic, pixel, pixel8, engraving or painting)"
                ))
            }
        }
        StyleChoice::Fields(o) => {
            if let Some(ref p) = o.preset {
                if !is_valid_preset(p) {
                    return Err(format!("style: unknown preset '{p}'"));
                }
            }
            let check = |val: Option<f64>, name: &str, lo: f64, hi: f64| -> Result<(), String> {
                if let Some(v) = val {
                    if !num_in(v, lo, hi) {
                        return Err(format!("style: {name} must be between {lo} and {hi}"));
                    }
                }
                Ok(())
            };
            check(o.outline, "outline", 0.0, 1.0)?;
            check(o.outline_width, "outlineWidth", 0.5, 8.0)?;
            check(o.outline_depth, "outlineDepth", 0.0, 1.0)?;
            check(o.outline_crease, "outlineCrease", 0.0, 180.0)?;
            check(o.outline_near, "outlineNear", 0.0, 100_000.0)?;
            check(o.outline_far, "outlineFar", 0.0, 100_000.0)?;
            if let Some(c) = o.outline_color {
                if !valid_color(c) {
                    return Err("style: outlineColor must be an [r, g, b] color".into());
                }
            }
            check(o.cel, "cel", 0.0, 1.0)?;
            check(o.cel_bands, "celBands", 1.0, 16.0)?;
            check(o.cel_ambient, "celAmbient", 1.0, 16.0)?;
            check(o.cel_soft, "celSoft", 0.0, 1.0)?;
            check(o.cel_spec, "celSpec", 0.0, 1.0)?;
            check(o.cel_rim, "celRim", 0.0, 4.0)?;
            if let Some(c) = o.cel_shadow_tint {
                if !valid_color(c) {
                    return Err("style: celShadowTint must be an [r, g, b] color".into());
                }
            }
            if let Some(v) = o.pixel_size {
                if !num_in(v, 0.0, 32.0) || v.fract() != 0.0 {
                    return Err("style: pixelSize must be an integer from 0 to 32".into());
                }
            }
            check(o.palette_levels, "paletteLevels", 0.0, 256.0)?;
            check(o.dither, "dither", 0.0, 1.0)?;
            if let Some(v) = o.dither_size {
                if v != 4.0 && v != 8.0 {
                    return Err("style: ditherSize must be 4 or 8".into());
                }
            }
            if let Some(ref p) = o.palette {
                match p {
                    PaletteChoice::Named(name) => {
                        if !name.is_empty() && named_palette(name).is_none() {
                            return Err(format!("style: unknown palette '{name}' (encre, sepia, terre)"));
                        }
                    }
                    PaletteChoice::Custom(list) => {
                        if list.len() < 2
                            || list.len() > PALETTE_MOST
                            || !list.iter().all(|c| parse_hex_rgb(c).is_some())
                        {
                            return Err(format!(
                                "style: palette must contain 2 to {PALETTE_MOST} '#rrggbb' hex colors"
                            ));
                        }
                    }
                }
            }
            check(o.paint, "paint", 0.0, 1.0)?;
            check(o.paint_radius, "paintRadius", 1.0, 12.0)?;
            check(o.paint_step, "paintStep", 1.0, 4.0)?;
            check(o.paint_sharp, "paintSharp", 1.0, 32.0)?;
            check(o.paint_hard, "paintHard", 0.0, 100.0)?;
            check(o.paint_canvas, "paintCanvas", 0.0, 1.0)?;
            check(o.paint_streaks, "paintStreaks", 0.0, 1.0)?;
            check(o.paint_saturation, "paintSaturation", 0.0, 3.0)?;
            check(o.paint_scale, "paintScale", 0.25, 1.0)?;
            Ok(())
        }
    }
}

/// Convert sRGB `[0, 1]` to Björn Ottosson's OKLab space.
pub fn oklab(c: [f64; 3]) -> [f64; 3] {
    let lin = |x: f64| {
        let x = x.clamp(0.0, 1.0);
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    };
    let r = lin(c[0]);
    let g = lin(c[1]);
    let b = lin(c[2]);
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).max(1e-9).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).max(1e-9).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).max(1e-9).cbrt();
    [
        0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
    ]
}

/// Bayer ordered dither threshold in `(0, 1)` for a `2^bits × 2^bits` matrix.
pub fn bayer(x: u32, y: u32, bits: u32) -> f64 {
    let mut v = 0u32;
    for i in 0..bits {
        let a = (x >> i) & 1;
        let b = (y >> i) & 1;
        v |= (((a ^ b) << 1) | b) << (2 * (bits - 1 - i));
    }
    (v as f64 + 0.5) / ((1u32 << (2 * bits)) as f64)
}

/// Quantize an sRGB color to a palette in OKLab or to uniform channel levels with ordered dither.
pub fn quantize(
    c: [f64; 3],
    palette: &[[f64; 3]],
    levels: f64,
    dither: f64,
    threshold: f64,
) -> [f64; 3] {
    if palette.len() >= 2 {
        let lab = oklab(c);
        let mut i1 = 0usize;
        let mut i2 = 0usize;
        let mut d1 = 1e9_f64;
        let mut d2 = 1e9_f64;
        for (i, &p) in palette.iter().enumerate() {
            let e = oklab(p);
            let d = (lab[0] - e[0]).powi(2) + (lab[1] - e[1]).powi(2) + (lab[2] - e[2]).powi(2);
            if d < d1 {
                d2 = d1;
                i2 = i1;
                d1 = d;
                i1 = i;
            } else if d < d2 {
                d2 = d;
                i2 = i;
            }
        }
        let s1 = d1.sqrt();
        let s2 = d2.sqrt();
        let t = s1 / (s1 + s2).max(1e-6);
        return palette[if threshold < t * dither { i2 } else { i1 }];
    }
    if levels >= 2.0 {
        let step = levels - 1.0;
        return [
            (c[0].clamp(0.0, 1.0) * step + 0.5 + (threshold - 0.5) * dither).floor() / step,
            (c[1].clamp(0.0, 1.0) * step + 0.5 + (threshold - 0.5) * dither).floor() / step,
            (c[2].clamp(0.0, 1.0) * step + 0.5 + (threshold - 0.5) * dither).floor() / step,
        ];
    }
    c
}

#[cfg(test)]
mod english_names {
    use super::*;

    /// The presets and palettes have English names; the oracle's French names in a scene give the same styles.
    #[test]
    fn the_oracles_french_names_read_as_the_english_ones() {
        let style = |n: &str| resolve_style(Some(&StyleChoice::Preset(n.into())));
        for (fr, en) in [("aucun", "none"), ("bd", "comic"), ("gravure", "engraving"), ("peinture", "painting")] {
            assert!(is_valid_preset(fr) && is_valid_preset(en), "{fr} / {en}");
            assert_eq!(style(fr), style(en), "{fr} against {en}");
        }
        assert_eq!(named_palette("encre"), named_palette("ink"));
        assert_eq!(named_palette("terre"), named_palette("earth"));
        assert!(style("comic").outline > 0.0 && style("painting").paint > 0.0);
        assert_eq!(style("none"), neutral_style());
        assert!(!is_valid_preset("unknown"));
    }
}
