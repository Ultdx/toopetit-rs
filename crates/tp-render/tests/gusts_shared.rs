//! The gusts are one law, written in Rust (`tp_scene::weather::gusting`, for what the world does) and in each shader that has the wind.

use tp_render::ShaderLibrary;

#[test]
fn every_shader_has_the_same_gusts_as_the_world() {
    let dir = ShaderLibrary::default_dir();
    let law = |text: &str| {
        let from = text.find("fn gustsAt(")?;
        Some(text[from..].split_once("\n}").unwrap().0.replace('\r', ""))
    };
    let mut told: Vec<(String, String)> = Vec::new();
    for file in std::fs::read_dir(&dir).unwrap() {
        let path = file.unwrap().path();
        if path.extension().is_none_or(|e| e != "wgsl") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        told.extend(law(&text).map(|l| (path.file_stem().unwrap().to_string_lossy().into_owned(), l)));
    }
    told.sort();
    let names: Vec<&str> = told.iter().map(|t| t.0.as_str()).collect();
    assert_eq!(names, ["basin", "foliage_cull", "grass", "lava", "sea", "tufts_cull", "under", "water"]);
    for (name, l) in &told {
        assert_eq!(l, &told[0].1, "{name}: not the gusts of {}", names[0]);
    }
    // (its waves are the world's: four, in their order, to the last figure written)
    let written: Vec<f64> = told[0].1.split("vec2f(").skip(1).take(4).flat_map(|v| v.split_once(')').unwrap().0.split(", ").map(|n| n.parse().unwrap()).collect::<Vec<f64>>()).collect();
    let waves: Vec<f64> = tp_scene::weather::gusts().iter().flat_map(|g| [g[0], g[1]]).collect();
    assert!(written.len() == 8 && written.iter().zip(&waves).all(|(a, b)| (a - b).abs() < 1e-7), "{written:?} for {waves:?}");
    // (and what it makes of them is the text of the world's)
    for part in ["0.45 * sin(a) + 0.35 * sin(b) + 0.3 * sin(3.0 * a + c) + 0.2 * sin(5.0 * b - e)", "1.0 + gust * (n + 0.35 * (n * n - 0.22))", "0.25 * gust * (sin(c) + sin(e))"] {
        assert!(told[0].1.contains(part), "{part}");
        assert!(include_str!("../../tp-scene/src/weather.rs").replace("js_sin", "sin").contains(part), "{part}: not the world's");
    }
}
