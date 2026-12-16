//! The zones a displacement makes for itself ([`crate::displacement`]: which way its walls face, how much of its slabs a place has) where the
//! zone of its recipe is a given relief's: made tile by tile and level by level, as they are asked, beside the map's own tiles
//! ([`crate::map_tiles`]) and read as its zones are.
//!
//! **From heights as coarse as a guide needs:** what tells a wall's way is the ground a few metres around, so the finest guides are made of the
//! level whose nodes are at most [`GUIDE_CELL`] apart, those of coarser levels of their own. The levels seen from near have the same guides then,
//! and no tile of the finest heights is made for them alone.
//!
//! **A place has one answer**, whichever tile asks: how much rock stands about it ([`Bears`]) is kept by tiles of its own, its window told by
//! the tile that has the place. Two tiles side by side have the same nodes along their border, and so have a server and its clients.
//!
//! The map alone tells them: its rivers and its curves are not counted, nor its fine noise.
//!
//! No tile is made from within another of the same table: guides ask [`Bears`] and heights, [`Bears`] ask heights. Nor is one made on several
//! threads: a thread waiting for its share would take another tile, which may wait for the one it has begun.

use std::sync::{Arc, Mutex, Weak};

use crate::displacement::{DisplacementSpecs, Facing, GUIDE_CELL, SLOPE_REACH, Thickness, floor_id, floor_left, guide_id};
use crate::heightmap::{HeightGrid, grid_at};
use crate::map_tiles::{MadeZone, MapTiles, TILE_NODES, TileAt, ZONE_SIDE, ZONE_STRIDE, each};
use crate::tile_table::{Table, held_by_threads};
use crate::zones::{GpuZoneHead, ZoneMaps, zone_weight};

/// How far the rock bears to be moved at each node of a tile ([`Thickness`]).
struct Bears([f32; (TILE_NODES * TILE_NODES) as usize]);
/// The zones made of a tile, in the order of their heads; none where its recipe's zone is not in the tile.
struct Guides(Vec<Option<MadeZone>>);

held_by_threads!(Bears);
held_by_threads!(Guides);

/// Those kept at least: 8 MB of what the rock bears, 3 of the zones.
const BEARS_KEPT: usize = 512;
const GUIDES_KEPT: usize = 2_048;

/// A recipe that moves walls.
struct Walls {
    /// Its zone among the given ones.
    zone: usize,
    facing: Facing,
    depths: f64,
    /// The coarsest level its rules are told at: beyond, no wall moves.
    top: u32,
}

/// A recipe that cracks the ground.
struct Floor {
    /// Its zone among all.
    zone: usize,
    /// Those of the recipes before it.
    before: Vec<usize>,
    top: u32,
}

/// The zones the recipes of a displacement make of the tiles of a given relief.
pub struct GuideTiles {
    map: Arc<MapTiles>,
    specs: DisplacementSpecs,
    /// The map's grid and the zones, by level.
    levels: Vec<(HeightGrid, ZoneMaps)>,
    /// The level the finest guides are made of.
    least: u32,
    walls: Option<Walls>,
    floors: Vec<Floor>,
    bears: Table<Bears>,
    made: Table<Guides>,
}

impl std::fmt::Debug for GuideTiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GuideTiles({} zones of {:?})", self.zones(), self.map)
    }
}

/// The tiles that have nodes `first` to `last` of a level, along an axis where it has `nodes`.
fn tiles_about(nodes: i32, first: i32, last: i32) -> std::ops::RangeInclusive<i32> {
    let of = |n: i32| n.clamp(0, nodes - 1).div_euclid(TILE_NODES);
    of(first)..=of(last)
}

impl GuideTiles {
    /// Those of the recipes of `specs` whose zone is the one of the given relief `grid` reads, added to `zones`; nothing where there are none.
    /// The same ones for all who read the same map by the same recipes (a world, its renderer).
    pub(crate) fn add(specs: &DisplacementSpecs, grid: &HeightGrid, zones: &mut ZoneMaps) {
        let Some(map) = &grid.tiles else { return };
        let given = |id: &str| zones.index_of(id).filter(|&z| zones.heads[z].offset < 0);
        let level = |least: i32| map.level_for(1 << (least / 4).max(1).ilog2());
        let (mut walls, mut floors, mut before, mut heads) = (None, Vec::new(), Vec::new(), Vec::new());
        for (r, spec) in specs.0.iter().enumerate() {
            if let (Some(z), Some(least)) = (given(&spec.zone), spec.walls().map(|r| r.size[0].min(r.size[1])).max()) {
                walls = Some(Walls { zone: (-1 - zones.heads[z].offset) as usize, facing: spec.facing(), depths: spec.depths(), top: level(least) });
                heads.extend([0, 1].map(|f| (guide_id(r, f), zones.heads[z])));
            }
        }
        for (r, spec) in specs.0.iter().enumerate() {
            let Some(least) = spec.slabs().map(|r| r.size[0].min(r.size[1])).max() else { continue };
            if let Some(zone) = given(&spec.zone) {
                floors.push(Floor { zone, before: before.clone(), top: level(least) });
                heads.push((floor_id(r), zones.heads[zone]));
            }
            before.extend(zones.index_of(&spec.zone));
        }
        if heads.is_empty() {
            return;
        }
        static KEPT: Mutex<Vec<Weak<GuideTiles>>> = Mutex::new(Vec::new());
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        kept.retain(|g| g.strong_count() > 0);
        let alike = |g: &GuideTiles| Arc::ptr_eq(&g.map, map) && g.specs == *specs && g.levels[0].1.ids == zones.ids && g.levels[0].1.bytes == zones.bytes;
        let guides = kept.iter().filter_map(Weak::upgrade).find(|g| alike(g)).unwrap_or_else(|| {
            let levels: Vec<_> = (0..map.levels())
                .map(|l| {
                    let g = grid.at_level(l);
                    let maps = zones.at_level_of(&g).unwrap_or_else(|| zones.clone());
                    (g, maps)
                })
                .collect();
            let least = (0..map.levels()).take_while(|&l| levels[l as usize].0.step <= GUIDE_CELL).last().unwrap_or(0);
            let made = Arc::new(GuideTiles { map: Arc::clone(map), specs: specs.clone(), levels, least, walls, floors, bears: Table::new(BEARS_KEPT), made: Table::new(GUIDES_KEPT) });
            kept.push(Arc::downgrade(&made));
            made
        });
        for (k, (id, head)) in heads.into_iter().enumerate() {
            zones.ids.push(id);
            zones.heads.push(GpuZoneHead { offset: -1 - (map.zones() + k) as i32, dither_step: 0, ..head });
        }
        zones.guides = Some(guides);
    }

    /// How many zones it makes of a tile.
    pub fn zones(&self) -> usize {
        self.of_walls() + self.floors.len()
    }

    fn of_walls(&self) -> usize {
        if self.walls.is_some() { 2 } else { 0 }
    }

    /// The zone among the given ones that zone `k` is made for.
    fn zone_of(&self, k: usize) -> usize {
        match &self.walls {
            Some(w) if k < 2 => w.zone,
            _ => self.given(self.floors[k - self.of_walls()].zone),
        }
    }

    fn given(&self, zone: usize) -> usize {
        (-1 - self.levels[0].1.heads[zone].offset) as usize
    }

    /// The level whose heights tell the guides of `level`.
    fn source(&self, level: u32) -> u32 {
        level.max(self.least)
    }

    /// How far the rock bears to be moved, the least of it within `r` voxels of a place on both axes.
    fn bears(&self, source: u32, depths: f64, [x, z]: [i32; 2], r: i32) -> f64 {
        let g = &self.levels[source as usize].0;
        let span = |v: i32, first: i32, n: usize| {
            let end = |v: i32| v.div_euclid(g.step).clamp(0, n as i32 - 1);
            end(v - r - first + g.step - 1)..=end(v + r - first)
        };
        let mut least = 1.0f32;
        for j in span(z, g.z0, g.nz) {
            for i in span(x, g.x0, g.nx) {
                let t = TileAt { level: source as u8, x: i.div_euclid(TILE_NODES), z: j.div_euclid(TILE_NODES) };
                let k = (i.rem_euclid(TILE_NODES) + TILE_NODES * j.rem_euclid(TILE_NODES)) as usize;
                least = least.min(self.bears.with(t, || self.make_bears(depths, t), |of| of.0[k]));
            }
        }
        least as f64
    }

    #[cold]
    fn make_bears(&self, depths: f64, at: TileAt) -> Bears {
        let g = &self.levels[at.level as usize].0;
        let more = Thickness::margin(depths, g.step);
        let first = [g.x0 + (at.x * TILE_NODES - more) * g.step, g.z0 + (at.z * TILE_NODES - more) * g.step];
        let n = TILE_NODES + 2 * more;
        let heights = (0..n * n).map(|k| grid_at(g, (first[0] + k % n * g.step) as f64, (first[1] + k / n * g.step) as f64) as f32).collect();
        let t = Thickness::new(first, [n as usize; 2], g.step, depths, heights);
        let mut own = Bears([0.0; (TILE_NODES * TILE_NODES) as usize]);
        for (k, v) in own.0.iter_mut().enumerate() {
            let k = k as i32;
            *v = t.bears[(k % TILE_NODES + more + n * (k / TILE_NODES + more)) as usize];
        }
        own
    }

    #[cold]
    fn make(&self, at: TileAt) -> Guides {
        let level = at.level as u32;
        let source = self.source(level);
        let (own, maps) = &self.levels[level as usize];
        let heights = &self.levels[source as usize].0;
        let height = |x: f64, z: f64| grid_at(heights, x, z);
        let cell = ZONE_STRIDE * own.step;
        let side = ZONE_SIDE as i32;
        let place = |k: i32| [own.x0 + (at.x * (side - 1) + k % side) * cell, own.z0 + (at.z * (side - 1) + k / side) * cell];
        // (what a finer level says is not told by this one)
        let zone = |nodes: &[u8]| if level == 0 { MadeZone::new(nodes) } else { MadeZone::new(nodes).unbound() };
        let mut made = Vec::with_capacity(self.zones());
        if let Some(w) = &self.walls {
            if !self.map.zone_in(at, w.zone) {
                made.extend([None, None]);
            } else {
                let told: Vec<[u8; 2]> = (0..side * side)
                    .map(|k| {
                        if level > w.top {
                            return [128; 2];
                        }
                        let [x, z] = place(k);
                        w.facing.at(&height, [x as f64, z as f64], self.bears(source, w.depths, [x, z], cell))
                    })
                    .collect();
                made.extend([0, 1].map(|f| Some(zone(&told.iter().map(|v| v[f]).collect::<Vec<u8>>()))));
            }
        }
        let far = SLOPE_REACH.max(heights.step as f64);
        for f in &self.floors {
            made.push(self.map.zone_in(at, self.given(f.zone)).then(|| {
                let told = (0..side * side).map(|k| {
                    if level > f.top {
                        return 0;
                    }
                    let at = place(k).map(|v| v as f64);
                    let weight = |z: usize| zone_weight(maps, z, at[0], at[1]) as i32;
                    let left = f.before.iter().fold(255, |left, &q| left - weight(q).min(left));
                    floor_left(&height, at, far, weight(f.zone).min(left))
                });
                zone(&told.collect::<Vec<u8>>())
            }));
        }
        Guides(made)
    }

    #[inline]
    fn of<R>(&self, at: TileAt, read: impl FnOnce(&[Option<MadeZone>]) -> R) -> R {
        self.made.with(at, || self.make(at), |of| read(&of.0))
    }

    /// Whether what is made of tile `at` is there, hence read without a wait.
    pub fn ready(&self, at: TileAt) -> bool {
        self.made.there(at)
    }

    /// What is made of tile `at` made here if it was not.
    pub fn prepare(&self, at: TileAt) {
        self.of(at, |_| ());
    }

    /// What is made of those tiles made now where it was not, on every thread: the heights it is made of first, then what the rock bears.
    pub fn prepare_all(&self, tiles: impl Iterator<Item = TileAt>) {
        let late: Vec<TileAt> = tiles.filter(|&t| !self.ready(t)).collect();
        if let Some(w) = &self.walls {
            let about = |level: u32, x: [i32; 2], z: [i32; 2]| {
                let nodes = self.map.nodes_at(level);
                tiles_about(nodes[1], z[0], z[1]).flat_map(move |z| tiles_about(nodes[0], x[0], x[1]).map(move |x| TileAt { level: level as u8, x, z }))
            };
            let only = |mut of: Vec<TileAt>| {
                of.sort_unstable_by_key(|t| (t.level, t.z, t.x));
                of.dedup();
                of
            };
            let mut bears = Vec::new();
            for t in late.iter().filter(|t| t.level as u32 <= w.top && self.map.zone_in(**t, w.zone)) {
                let source = self.source(t.level as u32);
                let up = source - t.level as u32;
                // (about its last node, the next tile's, as far as its cell)
                let more = ((ZONE_STRIDE << t.level) >> source) + 1;
                let nodes = |v: i32| [((v * TILE_NODES) >> up) - more, (((v + 1) * TILE_NODES) >> up) + more];
                bears.extend(about(source, nodes(t.x), nodes(t.z)));
            }
            bears = only(bears);
            bears.retain(|&t| !self.bears.there(t));
            let mut heights = Vec::new();
            for t in &bears {
                let more = Thickness::margin(w.depths, self.levels[t.level as usize].0.step) + 1;
                let nodes = |v: i32| [v * TILE_NODES - more, (v + 1) * TILE_NODES + more];
                heights.extend(about(t.level as u32, nodes(t.x), nodes(t.z)));
            }
            self.map.prepare_all(only(heights).into_iter());
            each(bears, |t| {
                self.bears.with(t, || self.make_bears(w.depths, t), |_| ());
            });
        }
        each(late, |t| self.prepare(t));
    }

    /// Zone `k`'s weights at the corners of cell `(i, j)` of a level (`MapTiles::zone_cell`).
    #[inline]
    pub(crate) fn zone_cell(&self, level: u32, k: usize, i: i32, j: i32) -> [u8; 4] {
        let side = ZONE_SIDE as i32 - 1;
        let at = TileAt { level: level as u8, x: i.div_euclid(side), z: j.div_euclid(side) };
        self.of(at, |of| of[k].as_ref().map_or([0; 4], |z| z.cell(i, j)))
    }

    /// Zone `k`'s least and most over block `(i, j)` of `2^up` of its nodes a side of a level (`MapTiles::zone_block`): told by the finest
    /// alone, elsewhere anything where the zone it is made for is.
    pub(crate) fn zone_block(&self, level: u32, k: usize, up: u32, i: i32, j: i32) -> [i32; 2] {
        let bits = (ZONE_SIDE as u32 - 1).ilog2();
        let at = if up > bits { TileAt { level: (level + up - bits) as u8, x: i, z: j } } else { TileAt { level: level as u8, x: i >> (bits - up), z: j >> (bits - up) } };
        if level > 0 || up > bits {
            return if self.map.zone_in(at, self.zone_of(k)) { [0, 255] } else { [0, 0] };
        }
        self.of(at, |of| of[k].as_ref().map_or([0; 2], |z| z.block(up, i, j).map(|v| v as i32)))
    }

    /// What is made of tile `at` as the card reads it, after the map's own zones (`MapTiles::words`).
    pub fn words(&self, at: TileAt, zones: &mut Vec<u8>) {
        self.of(at, |of| of.iter().for_each(|z| MadeZone::send(z.as_ref(), zones)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::displacement::{build_displacements, make_guides};
    use crate::heightmap::{HeightmapSpec, build_height_grid};
    use crate::map_tiles::{Given, GivenRelief, ReliefTile, TILE_BORDER, TILE_SIDE};
    use serde_json::json;

    /// Walls, needles and flats; rock everywhere but on one side.
    struct Land([String; 2]);

    impl Land {
        fn height(x: f64, z: f64) -> f64 {
            let needle = [(1_000.0, 900.0), (3_050.0, 3_100.0)].iter().map(|(a, b)| 3_000.0 - 14.0 * (x - a).hypot(z - b)).fold(0.0, f64::max);
            (2_000.0 + 1_800.0 * (x / 900.0).sin() * (z / 1_300.0).cos()).max(needle)
        }
    }

    impl GivenRelief for Land {
        fn print(&self) -> u64 {
            3
        }
        fn step(&self) -> i32 {
            12
        }
        fn extent(&self) -> [[i32; 2]; 2] {
            [[0; 2], [12 * 1_000; 2]]
        }
        fn zones(&self) -> &[String] {
            &self.0
        }
        fn tile(&self, at: TileAt, out: &mut ReliefTile) {
            let step = 12 << at.level;
            let place = |t: i32, n: i32| ((t * TILE_NODES + n) * step) as f64;
            let n = TILE_SIDE as i32;
            out.heights = (0..n * n).map(|k| Self::height(place(at.x, k % n - TILE_BORDER), place(at.z, k / n - TILE_BORDER)) as f32).collect();
            out.slack = [4_000.0; 2];
            let n = ZONE_SIDE as i32;
            let rock: Vec<u8> = (0..n * n).map(|k| (place(at.x, k % n * ZONE_STRIDE) - 1_500.0).clamp(0.0, 255.0) as u8).collect();
            if rock.iter().any(|&v| v > 0) {
                out.zones = vec![(0, rock), (1, vec![255; (n * n) as usize])];
            }
        }
    }

    fn zones(specs: serde_json::Value) -> Result<(ZoneMaps, DisplacementSpecs), crate::SceneError> {
        let specs: DisplacementSpecs = serde_json::from_value(specs).unwrap();
        let map: HeightmapSpec = serde_json::from_value(json!({ "origin": [0, 0], "step": 12, "size": [1_001, 1_001], "mode": "replace" })).unwrap();
        let land = Arc::new(Land(["rock".into(), "flats".into()]));
        let grid = build_height_grid(Some(&HeightmapSpec { given: Some(Given(land)), ..map })).unwrap().unwrap();
        let mut zones = ZoneMaps::empty();
        zones.give(&grid).unwrap();
        build_displacements(Some(&specs), &Arc::new(zones.clone()))?;
        make_guides(&specs, &mut zones, Some(&grid), |_, _| unreachable!("the map held whole is asked"))?;
        Ok((zones, specs))
    }

    fn walls(zone: &str) -> serde_json::Value {
        json!({ "zone": zone, "turn": 30, "rules": [{ "shape": "ridged", "size": [200, 300], "depth": 120 }, { "shape": "blocks", "size": [60, 80], "depth": 20 }] })
    }

    fn slabs() -> serde_json::Value {
        json!({ "zone": "flats", "rules": [{ "shape": "slabs", "size": [120, 210], "depth": 7 }] })
    }

    #[test]
    fn tiles_side_by_side_have_the_same_border_whoever_is_asked_first() {
        let [(a, specs), (b, _)] = [0, 1].map(|_| zones(json!([walls("rock"), slabs()])).unwrap());
        let recipes = build_displacements(Some(&specs), &Arc::new(a.clone())).unwrap().unwrap();
        assert_eq!(recipes.movers().count(), 1);
        let (a, b) = (a.guides.unwrap(), b.guides.unwrap());
        assert_eq!(a.zones(), 3);
        let (mut told, mut floors) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
        for level in 0..a.map.levels() {
            let n = (a.levels[level as usize].0.nx as i32 + TILE_NODES - 1) / TILE_NODES;
            let tiles: Vec<TileAt> = (0..n * n).map(|k| TileAt { level: level as u8, x: k % n, z: k / n }).collect();
            // (one made at once, the other as it is asked, from its last)
            a.prepare_all(tiles.iter().copied());
            assert!(tiles.iter().all(|&t| a.ready(t) && !b.ready(t)));
            for &t in tiles.iter().rev() {
                let [mut x, mut y] = [Vec::new(), Vec::new()];
                (a.words(t, &mut x), b.words(t, &mut y));
                assert!(x == y, "tile {t:?}");
                for k in 0..3 {
                    for j in 0..16 {
                        let [first, i] = [t.x * 16, t.z * 16 + j];
                        // (where the zone is not, nothing is made nor read)
                        if t.x > 0 && a.map.zone_in(TileAt { x: t.x - 1, ..t }, a.zone_of(k)) {
                            let (here, before) = (a.zone_cell(level, k, first, i), a.zone_cell(level, k, first - 1, i));
                            assert_eq!((here[0], here[2]), (before[1], before[3]), "zone {k} of level {level}, tile {t:?} and the one before it, row {j}");
                        }
                        let v = a.zone_cell(level, k, first + j, i)[0];
                        if k < 2 { told.insert((level, v)) } else { floors.insert((level, v)) };
                    }
                }
            }
        }
        // (which way walls face, of every way, as far as their largest rule is told; then none)
        let ways = |level: u32| told.iter().filter(|t| t.0 == level).count();
        assert!((0..=2).all(|l| ways(l) > 60), "{:?}", [0, 1, 2].map(ways));
        assert!(told.iter().filter(|t| t.0 > 2).all(|t| [0, 128].contains(&t.1)), "{told:?}");
        assert!(floors.contains(&(0, 0)) && floors.contains(&(0, 255)));
    }

    #[test]
    fn two_rocks_that_meet_on_a_given_zone_are_refused() {
        let e = zones(json!([walls("rock"), walls("flats")])).unwrap_err().to_string();
        assert!(e.contains("one recipe at most"), "{e}");
    }
}
