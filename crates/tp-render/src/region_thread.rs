//! The scatter's regions placed on a thread of their own, for the terrain tree's batches (`instances_for_batch`): a region of a forest takes a
//! tenth to half a millisecond to place, and the frame that met a hundred of them waited for them.
//!
//! The thread keeps its own job of the same terrain, as the column threads do (the same draws place the same objects); what it placed is
//! handed to the renderer's job, where the batches and the fronds read it.
//!
//! (Session 39) Its regions are placed on threads of their own, not the background pool, where a turn's batches of regions waited behind
//! the trees' variants (100 to 400 ms each).
//!
//! (Session 64) Those that wait are placed by lots, each given back as soon as it is there, what is waited for first ([`Need`]), the nearest to the eye as it is then. All
//! in one batch, the ground of a land seen for the first time waited for the last of two thousand regions.

use std::collections::VecDeque;
use std::collections::hash_map::Entry;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

/// The most regions given to the job a call (`take`): a batch of thousands taken at once cost the frame 8 to 22 ms (Session 39).
const TAKE_MOST: usize = 2048;

use rustc_hash::{FxHashMap, FxHashSet};
use tp_scene::TerrainChunkJob;
use tp_scene::scatter::{PlacedRegions, RegionAsks};

use crate::tree_lod::Need;

/// The time a lot of regions is to take: those of a forest by a cliff take a hundred times those of a meadow, so their number follows it.
const LOT_TIME: std::time::Duration = std::time::Duration::from_millis(25);
const LOT_LEAST: usize = 16;
const LOT_MOST: usize = 1024;

/// A region asked for: its place, and its least dimension with the rules it is asked for (none: whole).
type Region = (i32, i32, Option<(i32, Vec<bool>)>);
/// Its place and its least dimension (-1: whole).
type Key = (i32, i32, i32);

fn key(r: &Region) -> Key {
    (r.0, r.1, r.2.as_ref().map_or(-1, |(dim, _)| *dim))
}

/// What the renderer tells the thread.
struct Asked {
    regions: RegionAsks,
    need: Need,
    /// Those asked for before, that something more pressing waits for now.
    pressed: Vec<Key>,
    /// The region the eye is over.
    eye: [i32; 2],
}

/// The regions that wait for their turn, a line for each [`Need`]. In one line, the nearest first, those a far land seen in blocks waited for came after all that was asked ahead
/// about the eye: its last nodes stayed coarse for 17 s, the card free. With one line for all that is seen too coarse, those of a cliff 200 m away seen in blocks came after the ground
/// before it that was coarse by a step: in blocks for 30 s and more.
#[derive(Default)]
struct Waiting {
    lines: [Vec<Region>; 4],
    eye: [i32; 2],
}

impl Waiting {
    fn is_empty(&self) -> bool {
        self.lines.iter().all(Vec::is_empty)
    }

    fn add(&mut self, asked: Asked) {
        self.eye = asked.eye;
        let to = asked.need as usize;
        if !asked.pressed.is_empty() {
            // (one being placed or placed already is in no line)
            let pressed: FxHashSet<Key> = asked.pressed.into_iter().collect();
            let (before, behind) = self.lines.split_at_mut(to + 1);
            for line in behind {
                let (up, stay) = std::mem::take(line).into_iter().partition(|r| pressed.contains(&key(r)));
                *line = stay;
                before[to].extend::<Vec<Region>>(up);
            }
        }
        self.lines[to].extend(asked.regions.full.into_iter().map(|(x, z)| (x, z, None)));
        self.lines[to].extend(asked.regions.lod.into_iter().map(|(x, z, dim, rules)| (x, z, Some((dim, rules)))));
    }

    /// The next `n`, taken out: the most pressing first and the nearest to the eye of each line, a quarter kept for the lines behind (else the ground about the eye waits for all
    /// of a far land).
    fn next(&mut self, n: usize) -> RegionAsks {
        let mut lot = RegionAsks::default();
        let (mut left, mut first) = (n, true);
        for line in 0..self.lines.len() {
            let (there, behind) = (self.lines[line].len(), self.lines[line + 1..].iter().map(Vec::len).sum::<usize>());
            let most = if first && there > 0 { left - behind.min(left / 4) } else { left };
            first &= there == 0;
            left -= there.min(most);
            self.nearest(line, there.min(most), &mut lot);
        }
        lot
    }

    fn nearest(&mut self, line: usize, n: usize, lot: &mut RegionAsks) {
        let ([x, z], line) = (self.eye, &mut self.lines[line]);
        let far = |r: &Region| (i64::from(r.0 - x)).pow(2) + (i64::from(r.1 - z)).pow(2);
        let from = line.len().saturating_sub(n);
        if n == 0 || line.is_empty() {
            return;
        }
        if from > 0 {
            line.select_nth_unstable_by_key(from, |r| std::cmp::Reverse(far(r)));
        }
        for (x, z, part) in line.drain(from..) {
            match part {
                None => lot.full.push((x, z)),
                Some((dim, rules)) => lot.lod.push((x, z, dim, rules)),
            }
        }
    }
}

pub struct RegionThread {
    to: Sender<Asked>,
    from: Receiver<PlacedRegions>,
    /// The regions asked of it and not back yet, and what waits for them.
    asked: FxHashMap<Key, Need>,
    /// Whether some came back since the last `arrived`.
    came: bool,
    /// What came back and is not given to the job yet, and whether the thread is gone.
    held: VecDeque<PlacedRegions>,
    gone: bool,
}

impl RegionThread {
    /// Started for `job`'s terrain, once its own relief is made (`warm_probe`).
    pub fn start(job: &TerrainChunkJob) -> Option<Self> {
        if job.spec.scatter.as_deref().is_none_or(|s| s.is_empty()) {
            return None;
        }
        let (to, asks) = channel::<Asked>();
        let (reply, from) = channel::<PlacedRegions>();
        let (spec, seed, prefabs, palette) = (job.spec.clone(), job.seed, job.prefabs.clone(), job.palette.clone());
        // (the scene's volumes: its trees made once for every job, 20 to 40 MB a variant of a tree of 15 m)
        let volumes = job.volumes.clone();
        let (exclusions, parts) = (job.exclusions.clone(), job.relief_parts());
        // (half of the machine's threads, two to eight: a quarter left a land of eighty rules of plants coarse for ten seconds)
        let n = std::thread::available_parallelism().map_or(4, |n| n.get());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads((n / 2).clamp(2, 8))
            .thread_name(|i| format!("tp-regions-{i}"))
            .build()
            .ok()?;
        std::thread::Builder::new()
            .name("tp-regions".into())
            .spawn(move || {
                let mut job = TerrainChunkJob::new(spec, seed, prefabs, palette);
                job.volumes = volumes;
                job.set_relief_parts(parts);
                job.exclusions = exclusions;
                let mut waiting = Waiting::default();
                let mut lot = LOT_LEAST;
                loop {
                    if waiting.is_empty() {
                        let Ok(more) = asks.recv() else { break };
                        waiting.add(more);
                    }
                    while let Ok(more) = asks.try_recv() {
                        waiting.add(more);
                    }
                    let these = waiting.next(lot);
                    let whole = these.full.len() + these.lod.len() == lot;
                    let began = std::time::Instant::now();
                    let placed = pool.install(|| job.place_regions(&these));
                    if reply.send(placed).is_err() {
                        break;
                    }
                    let took = began.elapsed();
                    if took > 2 * LOT_TIME {
                        lot = (lot / 2).max(LOT_LEAST);
                    } else if whole && 2 * took < LOT_TIME {
                        lot = (2 * lot).min(LOT_MOST);
                    }
                }
            })
            .ok()?;
        Some(Self { to, from, asked: FxHashMap::default(), came: false, held: VecDeque::new(), gone: false })
    }

    /// What it placed given to `job`, `TAKE_MOST` regions a call at most, the rest at the next. False when the thread is gone: the regions
    /// are then placed by the one who asks.
    pub fn take(&mut self, job: &mut TerrainChunkJob) -> bool {
        loop {
            match self.from.try_recv() {
                Ok(placed) => self.held.push_back(placed),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.gone = true;
                    break;
                }
            }
        }
        let mut room = TAKE_MOST;
        while room > 0 {
            let Some(front) = self.held.front_mut() else { break };
            let part = front.take_part(room);
            if front.is_empty() {
                self.held.pop_front();
            }
            if part.is_empty() {
                continue;
            }
            room -= part.len();
            for k in part.keys() {
                self.asked.remove(&k);
            }
            job.take_regions(part);
            self.came = true;
        }
        !(self.gone && self.held.is_empty())
    }

    /// Whether regions came back since the last call (`take`).
    pub fn arrived(&mut self) -> bool {
        std::mem::take(&mut self.came)
    }

    /// How many regions asked of it are not given to the job yet.
    pub fn waiting(&self) -> usize {
        self.asked.len()
    }

    /// Ask it for those regions, `need` waiting for them; of those it has been asked for already, only the ones more pressing now are told. `eye`: the region the eye is over.
    pub fn ask(&mut self, mut regions: RegionAsks, eye: [i32; 2], need: Need) {
        let mut pressed = Vec::new();
        let mut new = |k: Key| match self.asked.entry(k) {
            Entry::Vacant(e) => {
                e.insert(need);
                true
            }
            Entry::Occupied(mut e) => {
                if need < *e.get() {
                    e.insert(need);
                    pressed.push(k);
                }
                false
            }
        };
        regions.full.retain(|k| new((k.0, k.1, -1)));
        regions.lod.retain(|k| new((k.0, k.1, k.2)));
        if !regions.is_empty() || !pressed.is_empty() {
            let _ = self.to.send(Asked { regions, need, pressed, eye });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tp_scene::{FsAssetSource, load_scene};

    fn asked(x: std::ops::Range<i32>, need: Need) -> Asked {
        Asked { regions: RegionAsks { full: x.map(|x| (x, 0)).collect(), lod: Vec::new() }, need, pressed: Vec::new(), eye: [0, 0] }
    }

    /// A far region asked ahead, behind thousands of nearer ones, then waited for by what the eye sees in blocks: of the next lot. What is about the eye goes on being placed meanwhile.
    #[test]
    fn what_is_waited_for_passes_what_was_asked_ahead() {
        let mut waiting = Waiting::default();
        waiting.add(asked(0..5_000, Need::Ahead));
        waiting.add(asked(9_000..9_100, Need::Ahead));
        assert_eq!(waiting.next(16).full.iter().filter(|r| r.0 < 16).count(), 16, "the nearest first");
        // (one of them being placed: in no line, nothing to move)
        let pressed = (9_000..9_100).chain([3]).map(|x| (x, 0, -1)).collect();
        waiting.add(Asked { pressed, ..asked(0..0, Need::Now) });
        let lot = waiting.next(64).full;
        assert_eq!((lot.iter().filter(|r| r.0 >= 9_000).count(), lot.iter().filter(|r| r.0 < 32).count()), (48, 16), "{lot:?}");
        // (what is seen in blocks far away, before what is a step too coarse close by)
        waiting.add(asked(20_000..20_100, Need::Next));
        waiting.add(asked(30_000..30_010, Need::Now));
        waiting.add(asked(20_100..20_110, Need::Soon));
        let next = waiting.next(200).full;
        let from = |a: i32, b: i32| next.iter().filter(|r| (a..b).contains(&r.0)).count();
        assert_eq!((from(30_000, 30_010), from(9_000, 9_100), from(20_000, 20_100), from(20_100, 20_110)), (10, 52, 100, 10), "{next:?}");
        // (nothing lost nor placed twice)
        let mut all: Vec<i32> = lot.iter().chain(&next).map(|r| r.0).collect();
        while !waiting.is_empty() {
            all.extend(waiting.next(500).full.iter().map(|r| r.0));
        }
        all.sort_unstable();
        assert_eq!(all, (16..5_000).chain(9_000..9_100).chain(20_000..20_110).chain(30_000..30_010).collect::<Vec<_>>());
    }

    /// The eye gone elsewhere while hundreds of regions wait: those about it are not behind them.
    #[test]
    fn the_regions_about_the_eye_come_first() {
        let scenes = FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
        let Ok(loaded) = load_scene("test-forest", &scenes) else { return };
        let d = &loaded.description;
        let mut job = TerrainChunkJob::new(d.terrain.clone().unwrap(), d.seed, d.prefabs.clone(), loaded.palette.clone());
        let mut thread = RegionThread::start(&job).expect("a forest");
        let square = |x: i32, z: i32, r: i32| RegionAsks { full: (-r..=r).flat_map(|i| (-r..=r).map(move |j| (x + i, z + j))).collect(), lod: Vec::new() };
        thread.ask(square(20, 20, 12), [20, 20], Need::Ahead);
        thread.ask(square(-20, 0, 2), [-20, 0], Need::Ahead);
        let about = |k: &(i32, i32, i32)| (k.0 + 20).abs() <= 2 && k.1.abs() <= 2;
        let began = std::time::Instant::now();
        let mut before = None;
        while !thread.asked.is_empty() {
            assert!(began.elapsed().as_secs() < 120, "{} regions never back", thread.asked.len());
            assert!(thread.take(&mut job));
            if before.is_none() && !thread.asked.keys().any(about) {
                before = Some(625 - thread.asked.len());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        println!("{} of the 625 others back with the 25 about the eye, all of them in {:.0} ms", before.unwrap(), began.elapsed().as_secs_f64() * 1e3);
        assert!(before.unwrap() < 400);
        let mid = [-19.5 * 1024.0, 0.0, 512.0];
        assert!(job.regions_missing(&[(mid, mid, 0)]).is_empty(), "given to the job");
    }
}
