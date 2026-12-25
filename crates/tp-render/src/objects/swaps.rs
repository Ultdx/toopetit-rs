//! An object cut, as it is drawn: what is left of it and its pieces take its place in one image, none of them in cells much larger than those the eye wants.
//!
//! Meanwhile the image shows it as it was: in the terrain's tree at its first cut ([`Leaving`]), by its own bricks after that ([`Held`]). The trees are made on
//! threads beside the frames, refined first to [`LOOSE`] times the cells wanted, then all the way once they are seen.

use super::*;

/// How long the image keeps what it shows of an object that is cut, at the most (seconds). Counted in images, a tree cut stood whole for 3 s where a blow had brought
/// them down to ten a second; and with a third of a second, three such images, its pieces were shown in cells of 64 cm for the four seconds after.
#[derive(Debug, Clone, Copy)]
pub struct SwapWaits {
    /// Until what takes its place is fine enough (an atlas without rows never has its bricks). It is shown as it is then.
    pub most_s: f32,
    /// What takes its place, until it is gone from the terrain's tree.
    pub place_s: f32,
}

impl Default for SwapWaits {
    fn default() -> Self {
        Self { most_s: 1.5, place_s: 3.0 }
    }
}

/// The cells of what is not seen yet, as many times those the eye wants: a quarter of the bricks, seen one image or two before the rest of them.
pub(super) const LOOSE: f64 = 2.0;
/// The threads that make trees.
const THREADS: usize = 4;
/// An object that loses more cells than that at once is held for two images: the pieces they are may come a step later.
const LOST: u64 = 4096;
/// Between the name of an object and the number of a piece of it (`tp_world::object::piece_name`).
const ROOT: char = '#';

/// The object a piece is of, its name before the pieces' own numbers.
fn root_of(id: &str) -> &str {
    id.split(ROOT).next().unwrap_or(id)
}

/// A tree being made on a thread.
struct Coming {
    made: Arc<Mutex<Option<Option<ObjectTreeEntry>>>>,
    built: Arc<SparseVolume>,
    /// Its volume and pose now (it may be cut again, or fall, while its tree is made).
    volume: Arc<SparseVolume>,
    position: [f64; 3],
    rotation: [f64; 4],
    since: Instant,
}

/// What a thread has of a tree.
enum Reply {
    Made(Box<ObjectTreeEntry>),
    /// Emptied, or its thread lost.
    None,
    NotYet,
}

impl Coming {
    fn take(&self) -> Reply {
        match self.made.lock().map(|mut r| r.take()).unwrap_or_else(|mut e| e.get_mut().take()) {
            Some(Some(e)) => Reply::Made(Box::new(e)),
            Some(None) => Reply::None,
            None if Arc::strong_count(&self.made) == 1 => Reply::None,
            None => Reply::NotYet,
        }
    }

    fn now(&mut self, volume: &Arc<SparseVolume>, position: [f64; 3], rotation: [f64; 4]) {
        self.volume = Arc::clone(volume);
        (self.position, self.rotation) = (position, rotation);
    }
}

/// A scattered object at its first change: its tree made on a thread of its own, the terrain's tree showing it meanwhile.
struct Leaving {
    stamped: Stamped,
    tree: Coming,
    /// Its tree is among the entries.
    drawn: bool,
}

/// An object told to be drawn for the first time, since the last image.
struct Fresh {
    id: String,
    volume: Arc<SparseVolume>,
    position: [f64; 3],
    rotation: [f64; 4],
}

/// An object cut, drawn as it was until its pieces are fine enough.
pub(super) struct Held {
    since: Instant,
    images: u32,
}

type Job = Box<dyn FnOnce() + Send>;

/// What [`SceneObjectsGpu`] keeps of the cuts under way.
#[derive(Default)]
pub(super) struct Swaps {
    /// The scattered objects at their first change, by id, their own trees not drawn yet.
    leaving: FxHashMap<String, Leaving>,
    /// Those told to leave the terrain's tree, and those still in it ([`SceneObjectsGpu::have_left`]).
    left: Vec<Stamped>,
    on_their_way: Vec<Stamped>,
    fresh: Vec<Fresh>,
    /// Pieces, their trees being made.
    coming: FxHashMap<String, Coming>,
    /// The trees to make, by the object they are of and how far it is: begun at the next image.
    jobs: Vec<(String, f64, Job)>,
    /// When the last image was asked for.
    imaged: Option<Instant>,
}

impl Swaps {
    pub(super) fn leaves(&self, id: &str) -> bool {
        self.leaving.contains_key(id) || self.left.iter().chain(&self.on_their_way).any(|o| o.id == id)
    }

    /// The trees asked for since the last image begun on their threads: the nearest object's first, one object's together.
    fn begin(&mut self) {
        let mut jobs = std::mem::take(&mut self.jobs);
        let mut near: FxHashMap<String, f64> = FxHashMap::default();
        for (of, d, _) in &jobs {
            let n = near.entry(of.clone()).or_insert(f64::INFINITY);
            *n = n.min(*d);
        }
        jobs.sort_by(|a, b| near[&a.0].total_cmp(&near[&b.0]).then_with(|| a.0.cmp(&b.0)));
        #[cfg(target_arch = "wasm32")]
        jobs.into_iter().for_each(|j| (j.2)());
        #[cfg(not(target_arch = "wasm32"))]
        {
            let n = jobs.len().min(THREADS);
            let queue = Arc::new(Mutex::new(VecDeque::from(jobs)));
            for _ in 0..n {
                let queue = Arc::clone(&queue);
                std::thread::spawn(move || {
                    loop {
                        let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
                        let Some((.., job)) = next else { break };
                        job();
                    }
                });
            }
        }
    }
}

impl ObjectTreeEntry {
    /// The entry drawn as `volume` is now, by the bricks that changed. False when it has to be made again whole: smaller, larger than its root covers, or of another palette.
    pub(super) fn follow(&mut self, volume: &SparseVolume, store: &mut BrickTree, palette: &Palette) -> bool {
        // (what is laid on it grows its box, from the same corner. Made again whole for that, it was drawn by its coarsest cells until an image had the time to refine it)
        let (dims, side) = (volume.dims.to_array(), 16i32 << self.r_level);
        if (0..3).any(|a| dims[a] < self.dims[a] || dims[a] > side.max(self.dims[a])) || volume.solid_count == 0 {
            return false;
        }
        let painted = tp_voxel::painted(volume, palette);
        if painted.as_ref().map(|p| p.0) != self.own {
            return false;
        }
        if dims != self.dims {
            (self.dims, self.volume.dims, self.slots_dirty) = (dims, volume.dims, true);
        }
        let edits = brick_edits(&self.volume, painted.as_ref().map_or(volume, |p| &p.1));
        if !edits.is_empty() {
            self.edit_bricks(edits, store, palette);
        }
        true
    }
}

impl SceneObjectsGpu {
    /// The tree of `volume` made on a thread, its normals too for the levels the eye wants, and one finer.
    fn make_aside(&mut self, id: &str, volume: &Arc<SparseVolume>, position: [f64; 3], rotation: [f64; 4], crowns: [Option<u8>; 2], palette: &Palette) -> Coming {
        let made = Arc::new(Mutex::new(None));
        let (reply, vol, colours, name) = (Arc::clone(&made), Arc::clone(volume), palette.clone(), id.to_string());
        let (eye, detail, reach) = self.seen;
        let q = DQuat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]).normalize();
        let local = (q.inverse() * (DVec3::from_array(eye) - DVec3::from_array(position))) * 100.0;
        let far = box_distance(local.to_array(), [0.0; 3], [vol.dims.x as f64, vol.dims.y as f64, vol.dims.z as f64]);
        let job = move || {
            let entry = ObjectTreeEntry::prepare(name, (*vol).clone(), position, q, None, &colours).map(|mut e| {
                [e.crown, e.crown_alias] = crowns;
                let finest = ((far - reach).max(1.0) * detail).log2().floor() - 1.0;
                e.make_normals(finest.clamp(0.0, e.r_level as f64) as u8, &colours);
                e
            });
            if let Ok(mut r) = reply.lock() {
                *r = Some(entry);
            }
        };
        self.swaps.jobs.push((root_of(id).to_string(), far, Box::new(job)));
        Coming { made, built: Arc::clone(volume), volume: Arc::clone(volume), position, rotation, since: Instant::now() }
    }

    /// Scattered object `o` of the world changed (its volume and pose now): its own tree is made on a thread, the terrain's tree showing it until this one and
    /// its pieces are fine enough. False once it is drawn as an object ([`Self::sync_volume`], [`Self::sync_pose`] then).
    pub fn leave(&mut self, o: &Stamped, volume: &Arc<SparseVolume>, position: [f64; 3], rotation: [f64; 4], palette: &Palette) -> bool {
        if let Some(l) = self.swaps.leaving.get_mut(&o.id) {
            l.tree.now(volume, position, rotation);
            return true;
        }
        if self.entries.iter().any(|e| e.id == o.id) {
            return false;
        }
        let crowns = [&self.crowns, &self.crown_aliases].map(|c| c.get(o.rule).copied().flatten());
        let tree = self.make_aside(&o.id, volume, position, rotation, crowns, palette);
        self.swaps.leaving.insert(o.id.clone(), Leaving { stamped: o.clone(), tree, drawn: false });
        true
    }

    /// The world's object `id` drawn as `volume` is now, at this pose, from the next image on; or from the one where the pieces cut off it are fine enough. False
    /// when it is not drawn from a volume, or for want of room.
    pub fn sync_volume(&mut self, id: &str, volume: &Arc<SparseVolume>, position: [f64; 3], rotation: [f64; 4]) -> bool {
        if let Some(c) = self.swaps.coming.get_mut(id) {
            c.now(volume, position, rotation);
            return true;
        }
        if let Some(f) = self.swaps.fresh.iter_mut().find(|f| f.id == id) {
            (f.volume, f.position, f.rotation) = (Arc::clone(volume), position, rotation);
            return true;
        }
        if let Some(e) = self.entries.iter_mut().find(|e| e.id == id) {
            if e.regional.is_some() {
                return false;
            }
            (e.position, e.rotation, e.next) = (position, rotation, Some(Arc::clone(volume)));
            return true;
        }
        if self.entries.len() + self.swaps.coming.len() + self.swaps.fresh.len() >= MAX_OBJECTS - 1 {
            return false;
        }
        self.swaps.fresh.push(Fresh { id: id.to_string(), volume: Arc::clone(volume), position, rotation });
        true
    }

    /// The pose of an object whose tree is not among the entries yet.
    pub(super) fn sync_coming_pose(&mut self, id: &str, position: [f64; 3], rotation: [f64; 4]) -> bool {
        if let Some(c) = self.swaps.coming.get_mut(id) {
            (c.position, c.rotation) = (position, rotation);
            return true;
        }
        if let Some(f) = self.swaps.fresh.iter_mut().find(|f| f.id == id) {
            (f.position, f.rotation) = (position, rotation);
            return true;
        }
        false
    }

    /// Object `id` gone from the world, wherever its tree was.
    pub(super) fn forget_swap(&mut self, id: &str) {
        if let Some(l) = self.swaps.leaving.remove(id) {
            self.swaps.left.push(l.stamped);
        }
        self.swaps.coming.remove(id);
        self.swaps.fresh.retain(|f| f.id != id);
    }

    /// Whether what takes the place of object `of` may be seen: every piece of it among the entries, its bricks in the atlas.
    fn pieces_whole(&self, of: &str, store: &BrickTree) -> bool {
        !self.swaps.coming.keys().any(|id| root_of(id) == of) && self.entries.iter().filter(|e| e.in_place_of.as_ref().is_some_and(|o| o.0 == of) && e.id != of).all(|e| e.whole(store))
    }

    /// What the world told since the last image: the objects to draw put among the entries, or made on threads where an object cut is held for them; those held no
    /// more drawn as they are now, with their pieces.
    pub(super) fn settle_swaps(&mut self, store: &mut BrickTree, palette: &Palette) {
        let now = Instant::now();
        let long = |since: Instant, most: f32| since.elapsed().as_secs_f32() >= most;
        // 1. The objects drawn already.
        let fresh = std::mem::take(&mut self.swaps.fresh);
        let cut: FxHashSet<&str> = fresh.iter().filter(|f| f.id.contains(ROOT)).map(|f| root_of(&f.id)).collect();
        for e in &mut self.entries {
            if let Some(h) = &mut e.held {
                h.images += 1;
                continue;
            }
            let Some(next) = &e.next else { continue };
            // (or about to be: the terrain's tree told to lose it, a piece cut off it since)
            if !e.hidden && !self.swaps.leaving.contains_key(&e.id) && (cut.contains(root_of(&e.id)) || next.solid_count + LOST < e.volume.solid_count) {
                e.held = Some(Held { since: now, images: 0 });
            }
        }
        // 2. The pieces whose trees their threads have made.
        let ids: Vec<String> = self.swaps.coming.keys().cloned().collect();
        for id in ids {
            let mut e = match self.swaps.coming[&id].take() {
                Reply::Made(e) => *e,
                Reply::None => {
                    self.swaps.coming.remove(&id);
                    continue;
                }
                Reply::NotYet => continue,
            };
            let c = self.swaps.coming.remove(&id).unwrap();
            (e.position, e.rotation) = (c.position, c.rotation);
            e.install(store, palette);
            if !Arc::ptr_eq(&c.built, &c.volume) {
                e.next = Some(c.volume);
            }
            // (what it is of gone from the image already, past its time: seen once it is fine enough itself)
            let of = root_of(&id);
            if self.swaps.leaves(of) || self.entries.iter().any(|e| e.held.is_some() && root_of(&e.id) == of) {
                e.in_place_of = Some((of.to_string(), c.since));
            } else {
                (e.hidden, e.since) = (true, now);
            }
            self.entries.push(e);
            self.slots_layout_dirty = true;
        }
        // 3. Those told for the first time.
        for f in fresh {
            let of = root_of(&f.id);
            let waits = f.id != of && (self.swaps.leaves(of) || self.entries.iter().any(|e| e.held.is_some() && root_of(&e.id) == of));
            if waits {
                let tree = self.make_aside(&f.id, &f.volume, f.position, f.rotation, [None; 2], palette);
                self.swaps.coming.insert(f.id, tree);
            } else {
                self.upsert_volume(f.id, (*f.volume).clone(), f.position, f.rotation, None, store, palette);
            }
        }
        // 4. The objects cut, once their pieces may be seen: both in this image.
        let ready: FxHashSet<String> = self
            .entries
            .iter()
            .filter(|e| e.held.as_ref().is_some_and(|h| long(h.since, self.waits.most_s) || (h.images >= 2 && self.pieces_whole(root_of(&e.id), store))))
            .map(|e| root_of(&e.id).to_string())
            .collect();
        let mut again = Vec::new();
        for e in &mut self.entries {
            let of = root_of(&e.id);
            if ready.contains(of) {
                e.held = None;
                if e.id != of && !self.swaps.leaving.contains_key(of) {
                    e.in_place_of = None;
                }
            }
            e.hidden &= !long(e.since, self.waits.most_s);
            if e.held.is_none() {
                if let Some(next) = e.next.take() {
                    if !e.follow(&next, store, palette) {
                        again.push((e.id.clone(), next, e.position, e.rotation));
                    }
                }
            }
        }
        for (id, next, position, rotation) in again {
            self.upsert_volume(id, (*next).clone(), position, rotation, None, store, palette);
        }
        self.install_left(store, palette);
        self.swaps.begin();
    }

    /// The trees of scattered objects put among the entries, hidden until they are fine enough.
    fn install_left(&mut self, store: &mut BrickTree, palette: &Palette) {
        let most_s = self.waits.most_s;
        let mut gone = Vec::new();
        for (id, l) in &mut self.swaps.leaving {
            let c = &mut l.tree;
            if l.drawn {
                let Some(e) = self.entries.iter_mut().find(|e| e.id == *id) else {
                    gone.push(id.clone());
                    continue;
                };
                (e.position, e.rotation) = (c.position, c.rotation);
                e.hidden &= c.since.elapsed().as_secs_f32() < most_s;
                if !Arc::ptr_eq(&c.built, &c.volume) {
                    e.follow(&c.volume, store, palette);
                    c.built = Arc::clone(&c.volume);
                }
                continue;
            }
            match c.take() {
                Reply::Made(mut e) if self.entries.len() < MAX_OBJECTS - 1 => {
                    (e.position, e.rotation) = (c.position, c.rotation);
                    (e.hidden, e.since) = (true, c.since);
                    e.in_place_of = Some((id.clone(), Instant::now()));
                    e.install(store, palette);
                    self.entries.push(*e);
                    self.slots_layout_dirty = true;
                    l.drawn = true;
                }
                // (emptied, or no room for it: out of the terrain's tree, as it is out of the world)
                Reply::Made(_) | Reply::None => gone.push(id.clone()),
                Reply::NotYet => {}
            }
        }
        for id in gone {
            if let Some(l) = self.swaps.leaving.remove(&id) {
                self.swaps.left.push(l.stamped);
            }
        }
    }

    /// After the selection: the scattered objects whose own trees and pieces are fine enough, told to leave the terrain's tree.
    pub(super) fn leave_whole(&mut self, store: &BrickTree) {
        let whole = |id: &str, l: &Leaving| {
            self.entries.iter().any(|e| e.id == id && !e.hidden) && (l.tree.since.elapsed().as_secs_f32() >= self.waits.most_s || self.pieces_whole(id, store))
        };
        let drawn: Vec<String> = self.swaps.leaving.iter().filter(|(id, l)| l.drawn && whole(id, l)).map(|(id, _)| id.clone()).collect();
        for id in drawn {
            if let Some(l) = self.swaps.leaving.remove(&id) {
                self.swaps.left.push(l.stamped);
            }
        }
    }

    /// Before an image: what takes the place of the scattered objects the terrain's tree shows no more is drawn from this one on. `stands`: whether it still
    /// shows one. (Asked after the image's table was written, it left an image with neither.)
    pub(crate) fn take_place(&mut self, stands: impl Fn(&str) -> bool) {
        self.swaps.on_their_way.retain(|o| stands(&o.id));
        let held: FxHashSet<String> = self.entries.iter().filter(|e| e.held.is_some()).map(|e| root_of(&e.id).to_string()).collect();
        for e in &mut self.entries {
            let Some((id, since)) = &e.in_place_of else { continue };
            if (since.elapsed().as_secs_f32() > self.waits.place_s && !self.swaps.leaving.contains_key(id)) || !(self.swaps.leaves(id) || (e.held.is_none() && held.contains(id))) {
                e.in_place_of = None;
            }
        }
    }

    /// Whether anything is drawn in the place of scattered object `id`, or about to be: itself, a piece of it.
    pub(crate) fn takes_place_of(&self, id: &str) -> bool {
        self.entries.iter().any(|e| e.id == id || root_of(&e.id) == id) || self.swaps.coming.keys().any(|c| root_of(c) == id)
    }

    /// The scattered objects that leave the terrain's tree, for it to be told.
    pub(crate) fn have_left(&mut self) -> Vec<Stamped> {
        let left = std::mem::take(&mut self.swaps.left);
        self.swaps.on_their_way.extend(left.iter().cloned());
        left
    }

    /// Whether some object cut waits for what takes its place, or that is not whole yet.
    pub(crate) fn swapping(&self) -> bool {
        !self.swaps.leaving.is_empty() || !self.swaps.coming.is_empty() || self.entries.iter().any(|e| e.held.is_some() || e.rough || !e.drawn())
    }

    /// How many times the usual time for its trees an image has while some object cut waits: as many as it is longer than one at 60 a second, eight at the most.
    pub(crate) fn swap_share(&mut self) -> f64 {
        let now = Instant::now();
        let last = self.swaps.imaged.replace(now);
        if !self.swapping() {
            return 1.0;
        }
        last.map_or(1.0, |l| ((now - l).as_secs_f64() * 60.0).clamp(1.0, 8.0))
    }

    /// Whether scattered object `id` is on its way out of the terrain's tree.
    pub(crate) fn leaves(&self, id: &str) -> bool {
        self.swaps.leaves(id)
    }

    /// Scattered objects whose own trees are not drawn yet.
    pub fn leaving(&self) -> usize {
        self.swaps.leaving.len()
    }

    pub(super) fn clear_swaps(&mut self) {
        self.swaps = Swaps::default();
    }

    /// The largest cells the image shows of the objects named `id` and after it (what is left of it, its pieces), as many times those the eye wants there.
    pub fn coarsest_shown(&self, id: &str, store: &BrickTree) -> f64 {
        let (eye, detail, reach) = self.seen;
        let shown = self.entries.iter().filter(|e| e.imaged && root_of(&e.id) == id);
        shown.map(|e| e.coarsest(store, e.local(eye), detail, reach)).fold(0.0, f64::max)
    }
}
