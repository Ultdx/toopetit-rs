//! What is made of the tiles of a map ([`crate::map_tiles`], [`crate::guides`]): each made once by who asks for it first, the others waiting for
//! that one, and let go when no one has read it for a while.
//!
//! **A reading takes no lock:** a thread holds the few tiles it read last ([`HELD`] of them) and asks the table for the others alone. What it
//! holds is read even when the table has let it go: no reader ever waits for what is forgotten, nor finds it gone.
//!
//! **What is let go** is counted in tiles made, never timed: a turn lasts as long as an eighth of `least` tiles take to be made; at the end of
//! one, the tiles asked longest ago go, down to as many as the table keeps: `least`, or more where that is too few for what is read at once. A
//! tile asked again soon after it was let go makes room for one more (up to [`GROWN`] times `least`), room given back little by little while
//! others are made. A tile asked again is made again, the same.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::LocalKey;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::map_tiles::TileAt;

/// Tiles of a kind a thread holds (4 by 4 of a level).
pub(crate) const HELD: usize = 16;
const SHARDS: usize = 16;
/// How many times its least a table may keep.
const GROWN: usize = 8;

/// A tile a thread holds: of which table, and the turn it was last asked of it.
pub(crate) struct Held<T> {
    table: u32,
    at: TileAt,
    turn: u32,
    tile: Arc<T>,
}

pub(crate) type HeldTiles<T> = RefCell<[Option<Held<T>>; HELD]>;

/// What is made of a tile, and where a thread holds those it read last.
pub(crate) trait Made: Sized + 'static {
    fn held() -> &'static LocalKey<HeldTiles<Self>>;
}

/// `impl Made` for a type.
macro_rules! held_by_threads {
    ($t:ty) => {
        impl $crate::tile_table::Made for $t {
            fn held() -> &'static std::thread::LocalKey<$crate::tile_table::HeldTiles<Self>> {
                thread_local!(static HELD: $crate::tile_table::HeldTiles<$t> = const { std::cell::RefCell::new([const { None }; $crate::tile_table::HELD]) });
                &HELD
            }
        }
    };
}
pub(crate) use held_by_threads;

/// A tile being made or made, and the last turn it was asked in.
struct Slot<T> {
    tile: Arc<OnceLock<Arc<T>>>,
    asked: u32,
}

type Shard<T> = FxHashMap<TileAt, Slot<T>>;

pub(crate) struct Table<T> {
    /// What tells its tiles from another's in what threads hold.
    id: u32,
    shards: [Mutex<Shard<T>>; SHARDS],
    /// How many tiles it keeps at least, and now.
    least: usize,
    most: AtomicUsize,
    count: AtomicUsize,
    /// How many came in, ever.
    entered: AtomicUsize,
    turn: AtomicU32,
    /// Those let go last.
    gone: Mutex<FxHashSet<TileAt>>,
}

fn lock<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(|e| e.into_inner())
}

impl<T: Made> Table<T> {
    pub(crate) fn new(least: usize) -> Self {
        static IDS: AtomicU32 = AtomicU32::new(0);
        Self {
            id: IDS.fetch_add(1, Ordering::Relaxed),
            shards: std::array::from_fn(|_| Mutex::default()),
            least,
            most: AtomicUsize::new(least),
            count: AtomicUsize::new(0),
            entered: AtomicUsize::new(0),
            turn: AtomicU32::new(1),
            gone: Mutex::default(),
        }
    }

    /// How many tiles it has.
    pub(crate) fn count(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }

    #[inline]
    fn place(at: TileAt) -> usize {
        ((at.x & 3) | (at.z & 3) << 2) as usize ^ (at.level as usize * 5) % HELD
    }

    fn shard(&self, at: TileAt) -> MutexGuard<'_, Shard<T>> {
        let h = (at.x as u32).wrapping_mul(0x9e37_79b1) ^ (at.z as u32).wrapping_mul(0x85eb_ca77) ^ (at.level as u32).wrapping_mul(0xc2b2_ae3d);
        lock(&self.shards[(h >> 16) as usize % SHARDS])
    }

    /// `read` of what is made of tile `at`, made here by `make` if it was not. Neither asks another of this table's kind: `read` is given what
    /// the thread holds, and `make` may be waited for by who makes the other.
    #[inline]
    pub(crate) fn with<R>(&self, at: TileAt, make: impl FnOnce() -> T, read: impl FnOnce(&T) -> R) -> R {
        let (place, turn) = (Self::place(at), self.turn.load(Ordering::Relaxed));
        T::held().with(|held| {
            if let Some(h) = &held.borrow()[place] {
                if h.at == at && h.table == self.id && h.turn == turn {
                    return read(&h.tile);
                }
            }
            read(&self.ask(held, place, at, make))
        })
    }

    #[cold]
    fn ask(&self, held: &HeldTiles<T>, place: usize, at: TileAt, make: impl FnOnce() -> T) -> Arc<T> {
        let turn = self.turn.load(Ordering::Relaxed);
        let mut enters = false;
        let slot = {
            let mut shard = self.shard(at);
            let slot = shard.entry(at).or_insert_with(|| {
                enters = true;
                Slot { tile: Arc::default(), asked: turn }
            });
            slot.asked = turn;
            Arc::clone(&slot.tile)
        };
        if enters {
            self.count.fetch_add(1, Ordering::Relaxed);
        }
        // (let go by the table while this thread holds it: the same one)
        let own = held.borrow()[place].as_ref().filter(|h| h.at == at && h.table == self.id).map(|h| Arc::clone(&h.tile));
        let tile = Arc::clone(slot.get_or_init(|| own.unwrap_or_else(|| Arc::new(make()))));
        let last = held.borrow_mut()[place].replace(Held { table: self.id, at, turn, tile: Arc::clone(&tile) });
        drop(last);
        if enters {
            self.entered(at);
        }
        tile
    }

    /// Whether what is made of tile `at` is there, hence read without a wait; kept as if it were read.
    pub(crate) fn there(&self, at: TileAt) -> bool {
        match self.shard(at).get_mut(&at) {
            Some(slot) if slot.tile.get().is_some() => {
                slot.asked = self.turn.load(Ordering::Relaxed);
                true
            }
            _ => false,
        }
    }

    /// Tile `at` is one more; at the end of a turn, the tiles too many are let go.
    fn entered(&self, at: TileAt) {
        let mut gone = lock(&self.gone);
        let mut most = self.most.load(Ordering::Relaxed);
        if gone.remove(&at) {
            most = (most + 1).min(GROWN * self.least);
            self.most.store(most, Ordering::Relaxed);
        }
        if (self.entered.fetch_add(1, Ordering::Relaxed) + 1) % (self.least / 8).max(1) != 0 {
            return;
        }
        let turn = self.turn.fetch_add(1, Ordering::Relaxed);
        let many = self.count().saturating_sub(most);
        self.most.store(self.least.max(most - most / 64), Ordering::Relaxed);
        if many == 0 {
            return;
        }
        // (never one asked in the turn that ends)
        let mut old: Vec<(u32, TileAt)> = Vec::new();
        for shard in &self.shards {
            old.extend(lock(shard).iter().filter(|(_, s)| s.asked < turn).map(|(&at, s)| (s.asked, at)));
        }
        old.sort_unstable_by_key(|o| o.0);
        old.truncate(many);
        if gone.len() > 2 * GROWN * self.least {
            gone.clear();
        }
        for (asked, at) in old {
            let mut shard = self.shard(at);
            if shard.get(&at).is_some_and(|s| s.asked == asked) {
                let last = shard.remove(&at);
                drop(shard);
                drop(last);
                self.count.fetch_sub(1, Ordering::Relaxed);
                gone.insert(at);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct One(TileAt, Arc<AtomicUsize>);

    impl One {
        fn new(at: TileAt, alive: &Arc<AtomicUsize>) -> Self {
            alive.fetch_add(1, Ordering::Relaxed);
            Self(at, Arc::clone(alive))
        }
    }

    impl Drop for One {
        fn drop(&mut self) {
            self.1.fetch_sub(1, Ordering::Relaxed);
        }
    }

    held_by_threads!(One);

    fn at(k: usize) -> TileAt {
        TileAt { level: (k % 3) as u8, x: (k / 3 % 1_000) as i32, z: (k / 3_000) as i32 }
    }

    #[test]
    fn what_nobody_reads_is_let_go_what_is_read_stays() {
        let (table, alive, made) = (Table::new(64), Arc::new(AtomicUsize::new(0)), AtomicUsize::new(0));
        let read = |k: usize| {
            let t = at(k);
            table.with(t, || { made.fetch_add(1, Ordering::Relaxed); One::new(t, &alive) }, |one| assert_eq!(one.0, t));
        };
        // (a walk over ever other tiles, ten read all along)
        let mut most = 0;
        for k in 0..5_000 {
            read(1_000 + k);
            read(k % 10);
            most = most.max(alive.load(Ordering::Relaxed));
        }
        assert_eq!(made.load(Ordering::Relaxed), 5_010, "none of those in use made twice");
        assert!((64..=64 + 8 + HELD).contains(&most), "{most} tiles at once");
        // (what is read together is kept, were it more than the table is to have: after some rounds, none is made again)
        (0..4).for_each(|_| (0..200).for_each(read));
        let before = made.load(Ordering::Relaxed);
        assert!(before < 5_010 + 3 * 200, "{before}");
        (0..20).for_each(|_| (0..200).for_each(read));
        assert!(made.load(Ordering::Relaxed) == before && (200..300).contains(&table.count()), "{} tiles", table.count());
        // (asked whether it is there, it is wanted; let go, it is made again)
        assert!(table.there(at(150)) && !table.there(at(1_000)));
        read(1_000);
        assert!(table.there(at(1_000)));
        // (the room it took is given back as others are read)
        (0..8_000).for_each(|k| read(10_000 + k));
        assert!(table.count() <= 64 + 8, "{} tiles", table.count());
    }

    #[test]
    fn each_tile_is_made_once_whoever_asks() {
        let (table, alive) = (Table::new(1_000), Arc::new(AtomicUsize::new(0)));
        std::thread::scope(|s| {
            for n in 0..8 {
                let (table, alive) = (&table, &alive);
                s.spawn(move || {
                    for k in 0..40_000 {
                        let t = at((k * (2 * n + 1) * 7) % 900);
                        table.with(t, || One::new(t, alive), |one| assert_eq!(one.0, t));
                    }
                });
            }
        });
        assert_eq!((alive.load(Ordering::Relaxed), table.count()), (900, 900));
        // (over its turns, from every thread: what is read is always the tile asked)
        let table = Table::new(40);
        std::thread::scope(|s| {
            for n in 0..8 {
                let (table, alive) = (&table, &alive);
                s.spawn(move || {
                    for k in 0..40_000 {
                        let t = at((k * (2 * n + 1) * 7) % 900);
                        table.with(t, || One::new(t, alive), |one| assert_eq!(one.0, t));
                    }
                });
            }
        });
        assert!(table.count() <= 8 * 40 + 8 + 8, "{} tiles", table.count());
    }
}
