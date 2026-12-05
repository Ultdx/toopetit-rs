//! The scatter's regions placed on a thread of their own, for the terrain tree's batches (`instances_for_batch`): a region of a forest takes a
//! tenth to half a millisecond to place, and the frame that met a hundred of them waited for them.
//!
//! The thread keeps its own job of the same terrain, as the column threads do (the same draws place the same objects); what it placed is
//! handed to the renderer's job, where the batches and the fronds read it.
//!
//! (Session 39) Its regions are placed on threads of their own, not the background pool, where a turn's batches of regions waited behind
//! the trees' variants (100 to 400 ms each); the asks that came while it placed are placed together.

use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

use rustc_hash::FxHashSet;
use tp_scene::TerrainChunkJob;
use tp_scene::scatter::{PlacedRegions, RegionAsks};

pub struct RegionThread {
    to: Sender<RegionAsks>,
    from: Receiver<PlacedRegions>,
    /// The regions asked of it and not back yet (the third: their least dimension, -1 whole).
    asked: FxHashSet<(i32, i32, i32)>,
    /// Whether some came back since the last `arrived`.
    came: bool,
}

impl RegionThread {
    /// Started for `job`'s terrain, once its own relief is made (`warm_probe`).
    pub fn start(job: &TerrainChunkJob) -> Option<Self> {
        if job.spec.scatter.as_deref().is_none_or(|s| s.is_empty()) {
            return None;
        }
        let (to, asks) = channel::<RegionAsks>();
        let (reply, from) = channel::<PlacedRegions>();
        let (spec, seed, prefabs, palette) = (job.spec.clone(), job.seed, job.prefabs.clone(), job.palette.clone());
        let (exclusions, parts) = (job.exclusions.clone(), job.relief_parts());
        // (a quarter of the machine's threads, two to four)
        let n = std::thread::available_parallelism().map_or(4, |n| n.get());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads((n / 4).clamp(2, 4))
            .thread_name(|i| format!("tp-regions-{i}"))
            .build()
            .ok()?;
        std::thread::Builder::new()
            .name("tp-regions".into())
            .spawn(move || {
                let mut job = TerrainChunkJob::new(spec, seed, prefabs, palette);
                job.set_relief_parts(parts);
                job.exclusions = exclusions;
                while let Ok(mut all) = asks.recv() {
                    while let Ok(more) = asks.try_recv() {
                        all.full.extend(more.full);
                        all.lod.extend(more.lod);
                    }
                    let placed = pool.install(|| job.place_regions(&all));
                    if reply.send(placed).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self { to, from, asked: FxHashSet::default(), came: false })
    }

    /// What it placed given to `job`. False when the thread is gone: the regions are then placed by the one who asks.
    pub fn take(&mut self, job: &mut TerrainChunkJob) -> bool {
        loop {
            match self.from.try_recv() {
                Ok(placed) => {
                    for (k, _) in &placed.full {
                        self.asked.remove(&(k.0, k.1, -1));
                    }
                    for (k, _) in &placed.lod {
                        self.asked.remove(k);
                    }
                    job.take_regions(placed);
                    self.came = true;
                }
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => return false,
            }
        }
    }

    /// Whether regions came back since the last call (`take`).
    pub fn arrived(&mut self) -> bool {
        std::mem::take(&mut self.came)
    }

    /// Ask it for those regions, but the ones it is placing already.
    pub fn ask(&mut self, mut asks: RegionAsks) {
        asks.full.retain(|k| self.asked.insert((k.0, k.1, -1)));
        asks.lod.retain(|k| self.asked.insert((k.0, k.1, k.2)));
        if !asks.is_empty() {
            let _ = self.to.send(asks);
        }
    }
}
