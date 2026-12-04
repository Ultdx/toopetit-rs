//! A regional object's render tree (`object-trees.ts`, G5): no pyramid built up front; its nodes sampled from its document where the
//! selection wants them (`sampleNode`, level 0 `regionalBrick`) by sampler threads (the oracle's generation workers: `ObjectTrees.ask`,
//! `receive`, `ASKED` requests in flight an object, the nearest first), a node waiting for its 8 children as the terrain's; its edited
//! bricks (the world's truth) reduced up through their ancestors (`markEdited`, `compute`, `withDesign`), the design of an edited node
//! kept from before its first edit.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};

use rustc_hash::{FxHashMap, FxHashSet};
use tp_math::IVec3;
use tp_voxel::{
    BRICK_CELLS, BrickKey, NODE_CELLS, NODE_NONE, NodeCellsRef, NodeContent, RegionalBrick, SampledNode, THIN_REACH,
    VoxelGenerator, reduce_children, regional_brick, sample_node, thin_at,
};

/// `ASKED`: requests of an object's nodes in flight at most (8 nodes each).
pub const ASKED: usize = 48;
/// The level-0 bricks a regional tree knows past which it gives back those far from the eye (`ObjectTrees.update`: `rv.known.size > 4096`).
pub const EVICT_KNOWN: usize = 4096;

/// A list of nodes `(k, key)` of one object to sample, the nearest first (`priority`: its distance, voxels).
struct Job {
    priority: f64,
    serial: u64,
    generator: Arc<dyn VoxelGenerator + Send + Sync>,
    dims: IVec3,
    list: Vec<(u8, BrickKey)>,
    reply: Sender<Reply>,
}

impl PartialEq for Job {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority
    }
}
impl Eq for Job {}
impl PartialOrd for Job {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Job {
    // (a max-heap: the smallest priority first)
    fn cmp(&self, other: &Self) -> Ordering {
        other.priority.total_cmp(&self.priority)
    }
}

/// Nodes sampled for the object of `serial`.
pub struct Reply {
    pub serial: u64,
    pub nodes: Vec<(u8, BrickKey, SampledNode)>,
}

struct Shared {
    queue: Mutex<BinaryHeap<Job>>,
    ready: Condvar,
    stop: AtomicBool,
}

/// The sampler threads (`ChunkPool.regional`): jobs served by priority, replies on one channel.
pub struct SamplerPool {
    shared: Arc<Shared>,
    tx: Sender<Reply>,
    rx: Receiver<Reply>,
}

impl SamplerPool {
    /// Half the machine's threads (2 to 8); `None` where no thread can be started (the nodes then sampled where they are wanted).
    pub fn new() -> Option<Self> {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).div_ceil(2).clamp(2, 8);
        let shared = Arc::new(Shared { queue: Mutex::new(BinaryHeap::new()), ready: Condvar::new(), stop: AtomicBool::new(false) });
        let mut started = 0;
        for i in 0..threads {
            let s = Arc::clone(&shared);
            if std::thread::Builder::new().name(format!("tp-regional-{i}")).spawn(move || work(&s)).is_ok() {
                started += 1;
            }
        }
        if started == 0 {
            return None;
        }
        let (tx, rx) = channel();
        Some(Self { shared, tx, rx })
    }

    /// Nodes `list` of the object of `serial` (its generator, dims) sampled, at `priority` (lowest first).
    pub fn ask(
        &self,
        serial: u64,
        generator: &Arc<dyn VoxelGenerator + Send + Sync>,
        dims: IVec3,
        list: Vec<(u8, BrickKey)>,
        priority: f64,
    ) {
        let job = Job { priority, serial, generator: Arc::clone(generator), dims, list, reply: self.tx.clone() };
        self.shared.queue.lock().unwrap().push(job);
        self.shared.ready.notify_one();
    }

    /// The replies come back since the last call.
    pub fn replies(&self) -> Vec<Reply> {
        self.rx.try_iter().collect()
    }

    /// Jobs not started yet.
    pub fn queued(&self) -> usize {
        self.shared.queue.lock().unwrap().len()
    }
}

impl Drop for SamplerPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, AtomicOrdering::Relaxed);
        self.shared.ready.notify_all();
    }
}

fn work(s: &Shared) {
    loop {
        let job = {
            let mut q = s.queue.lock().unwrap();
            loop {
                if s.stop.load(AtomicOrdering::Relaxed) {
                    return;
                }
                if let Some(j) = q.pop() {
                    break j;
                }
                q = s.ready.wait(q).unwrap();
            }
        };
        let nodes = job
            .list
            .iter()
            .map(|&(k, key)| (k, key, sample(job.generator.as_ref(), job.dims, k, key)))
            .collect();
        let _ = job.reply.send(Reply { serial: job.serial, nodes });
    }
}

/// Node `(k, key)` of a regional object as the workers sample it (`chunk-worker.ts`, type 'regional'): `sampleNode`, level 0 its brick.
pub fn sample(g: &dyn VoxelGenerator, dims: IVec3, k: u8, key: BrickKey) -> SampledNode {
    if k > 0 {
        return sample_node(g, dims, k, key, THIN_REACH);
    }
    match regional_brick(g, dims, key, false) {
        RegionalBrick::Empty => SampledNode { kind: NODE_NONE, mixed: false, cells: None },
        RegionalBrick::Uniform(m) => SampledNode { kind: m as i16, mixed: false, cells: None },
        RegionalBrick::Cells(c) => SampledNode { kind: NODE_CELLS, mixed: false, cells: Some(c) },
    }
}

/// What makes an object tree regional (`ObjectTree.edited`, `asked`, `design`): its generator, the nodes known at each level (sampled,
/// reduced or edited), the edited ones (level 0: the world's edited bricks; above, their ancestors, reduced from their children), the
/// design of an edited node from before its first edit, the requests in flight.
pub struct RegionalEntry {
    pub generator: Arc<dyn VoxelGenerator + Send + Sync>,
    /// Its replies' tag (a tree made again for the same object has another).
    pub serial: u64,
    pub known: Vec<FxHashSet<BrickKey>>,
    pub edited: Vec<FxHashSet<BrickKey>>,
    pub design: Vec<FxHashMap<BrickKey, NodeContent>>,
    pub asked: FxHashSet<(u8, BrickKey)>,
    pub inflight: usize,
    /// A selection pass again at the next frame (`short`: children waited for, or replies came).
    pub short: bool,
    /// Nodes placed from the samplers' replies since it was made (a count, for the benches).
    pub received: u64,
    /// Children made in its tree since the last look (its sun shadows to make again).
    pub grew: bool,
    /// Its document's overrides, as the level-0 bricks they make, drawn as edited ones once its root is made.
    pub overrides: Vec<(BrickKey, NodeContent)>,
    /// Edited level-0 bricks given back (far from the eye), as their runs (`RegionalVolume.stored`).
    pub stored: FxHashMap<BrickKey, Vec<u8>>,
    /// Level-0 bricks given back since it was made (a count, for the benches).
    pub evicted: u64,
    /// Whether samplers answer for it (`rv.remote`): the designs its edits lack are then asked of them, never sampled on the render thread.
    pub remote: bool,
    /// The designs asked and not here yet, those to ask at the next [`RegionalEntry::ask_designs`], and the edited bricks waiting for the
    /// designs of their path (`designAsked`, `designWant`, `redo`).
    pub design_asked: FxHashSet<(u8, BrickKey)>,
    pub design_want: Vec<(u8, BrickKey)>,
    pub redo: FxHashSet<BrickKey>,
}

/// Designs asked a request (each request a job of the samplers: several, shared by their threads).
const DESIGNS: usize = 16;

impl RegionalEntry {
    pub fn new(generator: Arc<dyn VoxelGenerator + Send + Sync>, serial: u64, r_level: u8) -> Self {
        let n = r_level as usize + 1;
        Self {
            generator,
            serial,
            known: vec![FxHashSet::default(); n],
            edited: vec![FxHashSet::default(); n],
            design: vec![FxHashMap::default(); n],
            asked: FxHashSet::default(),
            inflight: 0,
            short: false,
            received: 0,
            grew: false,
            overrides: Vec::new(),
            stored: FxHashMap::default(),
            evicted: 0,
            remote: false,
            design_asked: FxHashSet::default(),
            design_want: Vec::new(),
            redo: FxHashSet::default(),
        }
    }

    /// Whether the design of edited node `(k, key)` is here (`designReady`): else asked of the samplers at the next
    /// [`Self::ask_designs`], the node as it was until then. Always without samplers (sampled where it is needed).
    pub fn design_ready(&mut self, k: u8, key: BrickKey) -> bool {
        if !self.remote || self.design[k as usize].contains_key(&key) {
            return true;
        }
        if self.design_asked.insert((k, key)) {
            self.design_want.push((k, key));
        }
        false
    }

    /// The designs wanted asked of the samplers, before the trees' nodes (an edit is a hole the player waits for).
    pub fn ask_designs(&mut self, dims: IVec3, pool: &SamplerPool) {
        for list in std::mem::take(&mut self.design_want).chunks(DESIGNS) {
            self.inflight += 1;
            pool.ask(self.serial, &self.generator, dims, list.to_vec(), -1.0);
        }
    }

    /// Whether node `(k, key)` has its content here (known or edited).
    #[inline]
    pub fn has(&self, k: u8, key: BrickKey) -> bool {
        self.known[k as usize].contains(&key) || self.edited[k as usize].contains(&key)
    }
}

/// The content of a sampled node, and whether it is mixed: `None` for nothing at all (`BRICK_NONE`).
pub fn content_of(node: SampledNode) -> Option<(NodeContent, bool)> {
    match node.kind {
        NODE_NONE => None,
        NODE_CELLS => Some((NodeContent::Detailed(node.cells.unwrap()), node.mixed)),
        0 => Some((NodeContent::Empty, node.mixed)),
        m => Some((NodeContent::Uniform(m as u8), node.mixed)),
    }
}

/// (session 87) Does octant `o` (x + 2y + 4z) of a node's content hold matter?
pub fn octant_holds(c: &NodeContent, o: usize) -> bool {
    match c {
        NodeContent::Empty => false,
        NodeContent::Uniform(m) => *m != 0,
        NodeContent::Detailed(b) => {
            let (ox, oy, oz) = ((o & 1) * 8, ((o >> 1) & 1) * 8, (o >> 2) * 8);
            (0..8).any(|z| (0..8).any(|y| (0..8).any(|x| b[ox + x + 16 * (oy + y) + 256 * (oz + z)] != 0)))
        }
    }
}

/// (session 87) Content `r` with the octants of `kept` (bits) taken from `pre` (`withOctants`).
pub fn with_octants(r: &NodeContent, pre: &NodeContent, kept: u8) -> NodeContent {
    let mut out: Box<[u8; BRICK_CELLS]> = match r {
        NodeContent::Detailed(b) => b.clone(),
        NodeContent::Uniform(m) => Box::new([*m; BRICK_CELLS]),
        NodeContent::Empty => Box::new([0; BRICK_CELLS]),
    };
    for o in 0..8 {
        if kept & (1 << o) == 0 {
            continue;
        }
        let (ox, oy, oz) = ((o & 1) * 8, ((o >> 1) & 1) * 8, (o >> 2) * 8);
        for z in 0..8 {
            for y in 0..8 {
                let at = ox + 16 * (oy + y) + 256 * (oz + z);
                match pre {
                    NodeContent::Detailed(p) => out[at..at + 8].copy_from_slice(&p[at..at + 8]),
                    NodeContent::Uniform(m) => out[at..at + 8].fill(*m),
                    NodeContent::Empty => out[at..at + 8].fill(0),
                }
            }
        }
    }
    uniform_of_cells(out)
}

/// `uniformOf`: one matter (or none) when all its cells are the same.
pub fn uniform_of_cells(b: Box<[u8; BRICK_CELLS]>) -> NodeContent {
    let m = b[0];
    if b.iter().all(|&c| c == m) {
        if m == 0 { NodeContent::Empty } else { NodeContent::Uniform(m) }
    } else {
        NodeContent::Detailed(b)
    }
}

/// (session 86) A regional node edited below as its design `d` shows it, less what the edit emptied (`withDesign`): its design's cell
/// wherever the children still hold matter under it, none where they hold none; where the design has none, the children's matter only
/// when it fills most of the cell.
pub fn with_design(d: &NodeContent, r: &NodeContent, kids: &[NodeContent; 8]) -> NodeContent {
    if matches!(d, NodeContent::Empty) {
        return r.clone();
    }
    let mut out = Box::new([0u8; BRICK_CELLS]);
    for (i, cell) in out.iter_mut().enumerate() {
        let (x, y, z) = (i & 15, (i >> 4) & 15, i >> 8);
        let under = match &kids[(x >> 3) | ((y >> 3) << 1) | ((z >> 3) << 2)] {
            NodeContent::Empty => 0,
            NodeContent::Uniform(m) => {
                if *m != 0 {
                    8
                } else {
                    0
                }
            }
            NodeContent::Detailed(c) => {
                let j = ((x & 7) << 1) + (((y & 7) << 1) << 4) + (((z & 7) << 1) << 8);
                [0, 1, 16, 17, 256, 257, 272, 273].iter().filter(|&&o| c[j + o] != 0).count()
            }
        };
        if under == 0 {
            continue;
        }
        let m = match d {
            NodeContent::Detailed(b) => b[i],
            NodeContent::Uniform(m) => *m,
            NodeContent::Empty => 0,
        };
        *cell = if m != 0 {
            m
        } else if under >= 4 {
            match r {
                NodeContent::Detailed(b) => b[i],
                NodeContent::Uniform(m) => *m,
                NodeContent::Empty => 0,
            }
        } else {
            0
        };
    }
    uniform_of_cells(out)
}

/// `reduceChildren` over owned contents.
pub fn reduce(kids: &[NodeContent; 8], k: u8) -> NodeContent {
    let refs: [NodeCellsRef<'_>; 8] = std::array::from_fn(|o| kids[o].as_ref());
    reduce_children(&refs, thin_at(k))
}
