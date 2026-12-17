//! The obstacle course (`scenes/test-obstacles.json`), walked by a character from both sides of each obstacle, at its middle and beside it: what its
//! limits let it over it goes over, what they do not stops it, jumping or not, and nothing holds it: from what stops it, it walks back.
//!
//! What is expected comes from the rule and the measure in the obstacle's id, never from what was seen. To walk it oneself:
//! `cargo run --release -p exploration-demo -- --scene=test-obstacles`; its table: `cargo test --release -p tp-sdk --test obstacles -- --nocapture`.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, build_scene_objects, load_scene};
use tp_sdk::game::character::{CharacterController, character_state};
use tp_sdk::game::characters::{remove_character, spawn_character};
use tp_sdk::game::input::Controls;
use tp_world::{FIXED_DT, VoxelWorld};

/// The limits of a walker: the step it goes up without its hands, the steepest ground, how tall and how wide it is (m); the height it hauls itself to.
const STEP: f64 = 0.35;
const STEEP: f64 = 50.0;
const TALL: f64 = 1.7;
const WIDE: f64 = 0.44;
const HOIST: f64 = 2.2;
/// What it takes to run 2 m, go over the longest and stop (s), then to walk back.
const LONG: f64 = 9.0;
const BACK: f64 = 3.0;

/// An obstacle of the course: its measure (m, or degrees), where it is and how deep.
struct Obstacle {
    id: String,
    kind: Kind,
    middle: [f64; 2],
    deep: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    /// To be gone over, so high (its highest step), even or not.
    Over(f64),
    Rock(f64),
    Slope(f64),
    Gap(f64),
    /// One alone, so thick: gone around.
    Post(f64),
    Under(f64),
    Ditch(f64),
}

impl Kind {
    fn of(id: &str) -> Option<Self> {
        // (a low wall: its height, then how thick it is)
        let low = id.strip_prefix("wall-low-").and_then(|n| n.split('-').next()).map(|n| format!("wall-thin-{n}"));
        let (what, n) = low.as_deref().unwrap_or(id).rsplit_once('-')?;
        let n: f64 = n.parse().ok()?;
        Some(match what {
            "step" | "wall-thick" | "wall-thin" | "wall-two" | "ledges" | "pickets" => Self::Over(n / 100.0),
            "rock" | "boulder" | "scree" | "leaning" => Self::Rock(n / 100.0),
            "slope" => Self::Slope(n),
            "gap" => Self::Gap(n / 100.0),
            "post" => Self::Post(n / 100.0),
            "ceiling" => Self::Under(n / 100.0),
            "ditch" => Self::Ditch(n / 100.0),
            _ => return None,
        })
    }
    /// Whether a character goes by it, on its feet alone or hauling itself up (`None`: the rule does not tell).
    fn passes(self, hauls: bool) -> Option<bool> {
        match self {
            Self::Over(h) => Some(h <= if hauls { HOIST } else { STEP }),
            Self::Rock(h) => if hauls { Some(h <= HOIST) } else { (h > HOIST).then_some(false) },
            Self::Slope(a) => Some(a <= STEEP),
            Self::Gap(w) => Some(w > WIDE),
            Self::Post(_) => Some(true),
            Self::Under(h) => Some(h > TALL),
            // (as deep as 1.2 m: one who does not haul itself stays in it)
            Self::Ditch(_) => hauls.then_some(true),
        }
    }
}

struct Course {
    w: VoxelWorld,
    obstacles: Vec<Obstacle>,
}

impl Course {
    fn new() -> Self {
        let source = FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
        let loaded = load_scene("test-obstacles", &source).unwrap();
        build_scene_objects(&loaded).expect("every obstacle is made");
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        w.refresh_statics();
        let mut boxes: BTreeMap<String, (DVec3, DVec3)> = BTreeMap::new();
        for o in &loaded.description.objects {
            let id = o.id.split('.').next().unwrap();
            if id.starts_with("floor") {
                continue;
            }
            let dims = o.dims.unwrap_or_else(|| match &loaded.description.prefabs[o.prefab.as_ref().unwrap()] {
                tp_scene::Prefab::Document(d) => d.bounds.max.map(|v| v as i32),
                _ => panic!("{id}: no document"),
            });
            let lo = DVec3::from_array(o.position);
            let hi = lo + DVec3::from_array(dims.map(f64::from)) * 0.01;
            let b = boxes.entry(id.into()).or_insert((lo, hi));
            *b = (b.0.min(lo), b.1.max(hi));
        }
        let obstacles = boxes.into_iter().map(|(id, (lo, hi))| {
            let kind = Kind::of(&id).unwrap_or_else(|| panic!("{id}: an obstacle no rule tells of"));
            let deep = if let Kind::Ditch(w) = kind { w } else { hi.z - lo.z };
            Obstacle { id, kind, middle: [(lo.x + hi.x) / 2.0, (lo.z + hi.z) / 2.0], deep }
        });
        Self { obstacles: obstacles.collect(), w }
    }

    /// Every obstacle gone against as `way` says: what it came to for each (how long it took to be behind it; none: stopped), and what went wrong.
    fn walk(&mut self, hauls: bool, jumps: bool, from: f64, beside: f64, wrong: &mut Vec<String>) -> Vec<Option<f64>> {
        let mut by = vec![None; self.obstacles.len()];
        // (a row at a time: the characters far from the eye walk in simplified steps)
        let rows: BTreeMap<i64, Vec<usize>> = self.obstacles.iter().enumerate().fold(BTreeMap::new(), |mut m, (i, o)| {
            m.entry((o.middle[1] * 10.0).round() as i64).or_insert_with(Vec::new).push(i);
            m
        });
        for row in rows.values() {
            self.w.focus = DVec3::new(0.0, 1.0, self.obstacles[row[0]].middle[1]);
            let mut walkers: Vec<(usize, CharacterController, f64)> = Vec::new();
            for &i in row {
                let o = &self.obstacles[i];
                // (between two blocks, at its middle alone: beside it there is a wall; before a post, not beside it)
                let beside = if matches!(o.kind, Kind::Gap(_) | Kind::Post(_)) { beside * 0.1 } else { beside };
                let at = DVec3::new(o.middle[0] + beside, 0.02, o.middle[1] + from * (o.deep / 2.0 + 2.0));
                spawn_character(&mut self.w, &o.id, "human", None, at, 0.0).unwrap();
                let mut c = CharacterController::new(&o.id);
                c.hoist = hauls.then_some(HOIST);
                walkers.push((i, c, at.z));
            }
            let toward = if from > 0.0 { 0.0 } else { PI };
            for k in 0..(LONG * 60.0) as usize {
                for (i, c, _) in &mut walkers {
                    let o = &self.obstacles[*i];
                    let s = character_state(&self.w, &o.id).unwrap();
                    if by[*i].is_none() && (o.middle[1] - s.feet.z) * from > o.deep / 2.0 + 0.3 {
                        by[*i] = Some(k as f64 / 60.0);
                        if (s.feet.x - o.middle[0]).abs() > 1.9 {
                            wrong.push(format!("{}: gone by beside it, {:.1} m from its middle", o.id, s.feet.x - o.middle[0]));
                        }
                    }
                    let go = if by[*i].is_some() { 0.0 } else { 1.0 };
                    c.before_step(&mut self.w, &Controls { forward: go, yaw: toward, jump: jumps && k % 2 == 0, ..Default::default() }).unwrap();
                }
                self.w.step(FIXED_DT);
                if walkers.iter().all(|(i, _, _)| by[*i].is_some()) {
                    break;
                }
            }
            let held: Vec<f64> = walkers.iter().map(|(i, _, _)| character_state(&self.w, &self.obstacles[*i].id).unwrap().feet.y).collect();
            for _ in 0..(BACK * 60.0) as usize {
                for (i, c, start) in &mut walkers {
                    let s = character_state(&self.w, &self.obstacles[*i].id).unwrap();
                    let go = if by[*i].is_some() || (s.feet.z - *start) * from > -0.2 { 0.0 } else { 1.0 };
                    c.before_step(&mut self.w, &Controls { forward: go, yaw: toward + PI, ..Default::default() }).unwrap();
                }
                self.w.step(FIXED_DT);
            }
            for ((i, _, start), y) in walkers.iter().zip(held) {
                let o = &self.obstacles[*i];
                let s = character_state(&self.w, &o.id).unwrap();
                // (a ditch deeper than its step keeps one who does not haul itself up)
                if by[*i].is_none() && (s.feet.z - *start) * from < -0.4 && (hauls || !matches!(o.kind, Kind::Ditch(_))) {
                    wrong.push(format!("{}: held, {:.2} m up, it does not come back ({:?}, {:.2} m up, {:.2} m from where it was)", o.id, y, s.medium, s.feet.y, (s.feet.z - *start).abs()));
                }
                remove_character(&mut self.w, &o.id);
            }
        }
        by
    }
}

#[test]
fn every_obstacle_is_gone_by_or_stops_as_its_measure_tells() {
    let mut course = Course::new();
    assert!(course.obstacles.len() > 40);
    let mut wrong = Vec::new();
    for (hauls, jumps) in [(false, false), (true, false), (true, true)] {
        let how = format!("{}{}", if hauls { "hauling itself up" } else { "on its feet alone" }, if jumps { ", jumping" } else { "" });
        let mut table: Vec<Vec<Option<f64>>> = vec![Vec::new(); course.obstacles.len()];
        for from in [1.0, -1.0] {
            for beside in [0.0, -0.7, 0.7] {
                let n = wrong.len();
                for (i, t) in course.walk(hauls, jumps, from, beside, &mut wrong).into_iter().enumerate() {
                    let o = &course.obstacles[i];
                    if o.kind.passes(hauls).is_some_and(|p| p != t.is_some()) {
                        wrong.push(format!("{}: {}", o.id, t.map_or("stopped".into(), |t| format!("gone by in {t:.1} s"))));
                    }
                    table[i].push(t);
                }
                wrong[n..].iter_mut().for_each(|s| *s = format!("{s} [{how}, from {from}, {beside} m beside its middle]"));
            }
        }
        println!("\n{how}:");
        for (o, row) in course.obstacles.iter().zip(&table) {
            let told = match o.kind.passes(hauls) { Some(true) => "passes", Some(false) => "stops", None => "-" };
            let row: Vec<String> = row.iter().map(|t| t.map_or("   . ".into(), |t| format!("{t:4.1} "))).collect();
            println!("  {:16} {told:7} {}", o.id, row.concat());
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
