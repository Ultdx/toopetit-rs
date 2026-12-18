//! The scatter's regions placed on a thread of their own, for the terrain tree's batches (`instances_for_batch`): a region of a forest takes a
//! tenth to half a millisecond to place, and the frame that met a hundred of them waited for them.
//!
//! The thread keeps its own job of the same terrain, as the column threads do (the same draws place the same objects); what it placed is
//! handed to the renderer's job, where the batches and the fronds read it.
//!
//! (Session 39) Its regions are placed on threads of their own, not the background pool, where a turn's batches of regions waited behind
//! the trees' variants (100 to 400 ms each).
//!
//! (Session 64) Those that wait are placed by lots, each given back as soon as it is there, the nearest to the eye first as it is then. All
//! in one batch, the ground of a land seen for the first time waited for the last of two thousand regions.

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

/// The most regions given to the job a call (`take`): a batch of thousands taken at once cost the frame 8 to 22 ms (Session 39).
const TAKE_MOST: usize = 2048;

use rustc_hash::FxHashSet;
use tp_scene::TerrainChunkJob;
use tp_scene::scatter::{PlacedRegions, RegionAsks};

/// The time a lot of regions is to take: those of a forest by a cliff take a hundred times those of a meadow, so their number follows it.
const LOT_TIME: std::time::Duration = std::time::Duration::from_millis(25);
const LOT_LEAST: usize = 16;
const LOT_MOST: usize = 1024;

/// The regions that wait for their turn.
#[derive(Default)]
struct Waiting {
    regions: Vec<(i32, i32, Option<(i32, Vec<bool>)>)>,
    /// The region the eye is over.
    eye: [i32; 2],
}

impl Waiting {
    fn add(&mut self, (asks, eye): (RegionAsks, [i32; 2])) {
        self.eye = eye;
        self.regions.extend(asks.full.into_iter().map(|(x, z)| (x, z, None)));
        self.regions.extend(asks.lod.into_iter().map(|(x, z, key, rules)| (x, z, Some((key, rules)))));
    }

    /// The `n` nearest to the eye, taken out.
    fn nearest(&mut self, n: usize) -> RegionAsks {
        let [x, z] = self.eye;
        let far = |r: &(i32, i32, Option<(i32, Vec<bool>)>)| (i64::from(r.0 - x)).pow(2) + (i64::from(r.1 - z)).pow(2);
        let from = self.regions.len().saturating_sub(n);
        if from > 0 {
            self.regions.select_nth_unstable_by_key(from, |r| std::cmp::Reverse(far(r)));
        }
        let mut lot = RegionAsks::default();
        for (x, z, key) in self.regions.drain(from..) {
            match key {
                None => lot.full.push((x, z)),
                Some((key, rules)) => lot.lod.push((x, z, key, rules)),
            }
        }
        lot
    }
}

pub struct RegionThread {
    to: Sender<(RegionAsks, [i32; 2])>,
    from: Receiver<PlacedRegions>,
    /// The regions asked of it and not back yet (the third: their least dimension, -1 whole).
    asked: FxHashSet<(i32, i32, i32)>,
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
        let (to, asks) = channel::<(RegionAsks, [i32; 2])>();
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
                    if waiting.regions.is_empty() {
                        let Ok(more) = asks.recv() else { break };
                        waiting.add(more);
                    }
                    while let Ok(more) = asks.try_recv() {
                        waiting.add(more);
                    }
                    let these = waiting.nearest(lot);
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
        Some(Self { to, from, asked: FxHashSet::default(), came: false, held: VecDeque::new(), gone: false })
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

    /// Ask it for those regions, but the ones it has been asked for already. `eye`: the region the eye is over.
    pub fn ask(&mut self, mut asks: RegionAsks, eye: [i32; 2]) {
        asks.full.retain(|k| self.asked.insert((k.0, k.1, -1)));
        asks.lod.retain(|k| self.asked.insert((k.0, k.1, k.2)));
        if !asks.is_empty() {
            let _ = self.to.send((asks, eye));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tp_scene::{FsAssetSource, load_scene};

    /// The eye gone elsewhere while hundreds of regions wait: those about it are not behind them.
    #[test]
    fn the_regions_about_the_eye_come_first() {
        let scenes = FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
        let Ok(loaded) = load_scene("test-forest", &scenes) else { return };
        let d = &loaded.description;
        let mut job = TerrainChunkJob::new(d.terrain.clone().unwrap(), d.seed, d.prefabs.clone(), loaded.palette.clone());
        let mut thread = RegionThread::start(&job).expect("a forest");
        let square = |x: i32, z: i32, r: i32| RegionAsks { full: (-r..=r).flat_map(|i| (-r..=r).map(move |j| (x + i, z + j))).collect(), lod: Vec::new() };
        thread.ask(square(20, 20, 12), [20, 20]);
        thread.ask(square(-20, 0, 2), [-20, 0]);
        let about = |k: &(i32, i32, i32)| (k.0 + 20).abs() <= 2 && k.1.abs() <= 2;
        let began = std::time::Instant::now();
        let mut before = None;
        while !thread.asked.is_empty() {
            assert!(began.elapsed().as_secs() < 120, "{} regions never back", thread.asked.len());
            assert!(thread.take(&mut job));
            if before.is_none() && !thread.asked.iter().any(about) {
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
