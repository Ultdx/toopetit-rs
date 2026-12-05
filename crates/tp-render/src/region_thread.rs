//! The scatter's regions placed on a thread of their own, for the terrain tree's batches (`instances_for_batch`): a region of a forest takes a
//! tenth to half a millisecond to place, and the frame that met a hundred of them waited for them.
//!
//! The thread keeps its own job of the same terrain, as the column threads do (the same draws place the same objects); what it placed is
//! handed to the renderer's job, where the batches and the fronds read it.

use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

use rustc_hash::FxHashSet;
use tp_scene::TerrainChunkJob;
use tp_scene::scatter::{PlacedRegions, RegionAsks};

pub struct RegionThread {
    to: Sender<RegionAsks>,
    from: Receiver<PlacedRegions>,
    /// The regions asked of it and not back yet (the third: their least dimension, -1 whole).
    asked: FxHashSet<(i32, i32, i32)>,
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
        std::thread::Builder::new()
            .name("tp-regions".into())
            .spawn(move || {
                let mut job = TerrainChunkJob::new(spec, seed, prefabs, palette);
                job.set_relief_parts(parts);
                job.exclusions = exclusions;
                while let Ok(asks) = asks.recv() {
                    let placed = tp_scene::background::background().install(|| job.place_regions(&asks));
                    if reply.send(placed).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self { to, from, asked: FxHashSet::default() })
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
                }
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => return false,
            }
        }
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
