//! Persistent storage of a world's regional objects by 64³ block (`storage.ts`, G5): records `obj:<id>:<block>` → the edited bricks
//! of that block as their runs (`ChunkRecord`), written for the blocks edited since the last save (a large construction is never written
//! whole), read back into their objects, kept compressed until a brick is read (`saveRegional`, `loadRegional`). Behind a [`ChunkStore`]
//! (the oracle's `Store`, its chunk records): an in-memory one here ([`MemoryStore`], the oracle's for Node and tests); a disk or
//! browser store, and the world's own record (`getWorld`, `putWorld`: its snapshot), are not ported (the port has no saves yet).

use std::collections::BTreeMap;

use tp_voxel::{BrickKey, ChunkKey, Regional, SparseVolume};

use crate::world::VoxelWorld;

/// A record of chunks: the edited bricks of one 64³ block, each as its runs (`Map(brick key → runs)`), by key.
pub type ChunkRecord = Vec<(BrickKey, Vec<u8>)>;

/// A world's persistent store, its chunk records per scene (the oracle's `Store`, synchronous: none of its own does any I/O here).
pub trait ChunkStore {
    /// The keys of scene `scene`'s records.
    fn chunk_keys(&self, scene: &str) -> Vec<String>;
    fn get_chunk(&self, scene: &str, key: &str) -> Option<&ChunkRecord>;
    /// Record `key` of `scene` written (`None`: taken away).
    fn put_chunk(&mut self, scene: &str, key: &str, record: Option<ChunkRecord>);
    /// Every record of `scene` taken away.
    fn clear(&mut self, scene: &str);
}

/// Records kept in memory (`MemoryStore`), by `scene|key`.
#[derive(Clone, Debug, Default)]
pub struct MemoryStore {
    pub chunks: BTreeMap<String, ChunkRecord>,
}

impl ChunkStore for MemoryStore {
    fn chunk_keys(&self, scene: &str) -> Vec<String> {
        let prefix = format!("{scene}|");
        self.chunks.keys().filter_map(|k| k.strip_prefix(&prefix).map(String::from)).collect()
    }
    fn get_chunk(&self, scene: &str, key: &str) -> Option<&ChunkRecord> {
        self.chunks.get(&format!("{scene}|{key}"))
    }
    fn put_chunk(&mut self, scene: &str, key: &str, record: Option<ChunkRecord>) {
        let k = format!("{scene}|{key}");
        match record {
            Some(r) => {
                self.chunks.insert(k, r);
            }
            None => {
                self.chunks.remove(&k);
            }
        }
    }
    fn clear(&mut self, scene: &str) {
        let prefix = format!("{scene}|");
        self.chunks.retain(|k, _| !k.starts_with(&prefix));
    }
}

/// The key of object `id`'s record of block `block` (`obj:<id>:<block>`, the block's key as a number).
pub fn regional_key(id: &str, block: ChunkKey) -> String {
    format!("obj:{id}:{}", block.0)
}

/// A regional volume's blocks edited since its last save written (`saveRegional` for one object): each block's edited bricks as one
/// record (none when it has none), its blocks clean after. Returns the records written.
pub fn save_regional_volume(store: &mut dyn ChunkStore, scene: &str, id: &str, regional: &mut Regional, volume: &SparseVolume) -> usize {
    let mut blocks: Vec<ChunkKey> = regional.dirty_blocks.drain().collect();
    blocks.sort_unstable_by_key(|b| b.0);
    for &block in &blocks {
        let record = regional.edited_bricks(volume, Some(block));
        store.put_chunk(scene, &regional_key(id, block), (!record.is_empty()).then_some(record));
    }
    blocks.len()
}

/// Object `id`'s records of `store` under `scene` read back into its regional volume (`loadRegional` for one object): their bricks
/// edited, the truth, stored as their runs until read; a brick generated before its record came replaced (`load_bricks`), its block not
/// dirty for that (as the oracle's: only its page's `dirty`). Returns the records read and the bricks they held.
pub fn load_regional_volume(
    store: &dyn ChunkStore,
    scene: &str,
    id: &str,
    regional: &mut Regional,
    volume: &mut SparseVolume,
) -> (usize, Vec<BrickKey>) {
    let (mut n, mut keys) = (0, Vec::new());
    for key in store.chunk_keys(scene) {
        let Some(rest) = key.strip_prefix("obj:") else { continue };
        if rest.rfind(':').is_none_or(|cut| &rest[..cut] != id) {
            continue;
        }
        let Some(record) = store.get_chunk(scene, &key) else { continue };
        regional.load_bricks(volume, record.iter().cloned());
        for (k, _) in record {
            volume.dirty.remove(k);
            keys.push(*k);
        }
        n += 1;
    }
    (n, keys)
}

impl VoxelWorld {
    /// `saveRegional`: every regional object's blocks edited since its last save written into `store` under `scene` (their edits
    /// written since the last look noted first). Returns the records written.
    pub fn save_regional(&mut self, store: &mut dyn ChunkStore, scene: &str) -> usize {
        let ids = self.regional_ids();
        self.regional_after();
        let mut n = 0;
        for oid in ids {
            let o = &mut self.objects[oid];
            let Some(part) = o.regional.as_deref_mut() else { continue };
            if part.regional.dirty_blocks.is_empty() {
                continue;
            }
            n += save_regional_volume(store, scene, &o.name, &mut part.regional, &o.volume);
        }
        n
    }

    /// `loadRegional`: the records of `store` under `scene` read back into their regional objects (by id): their bricks edited, the
    /// truth, kept compressed until read (`load_bricks`), to be drawn ([`VoxelWorld::take_regional_edits`]). Returns the records read.
    pub fn load_regional(&mut self, store: &dyn ChunkStore, scene: &str) -> usize {
        let mut ids: Vec<String> = Vec::new();
        for key in store.chunk_keys(scene) {
            if let Some(cut) = key.strip_prefix("obj:").and_then(|rest| rest.rfind(':').map(|c| rest[..c].to_string())) {
                if !ids.contains(&cut) {
                    ids.push(cut);
                }
            }
        }
        let mut n = 0;
        for id in ids {
            let Some(oid) = self.objects.iter().find(|(_, o)| o.name == id && o.regional.is_some()).map(|(oid, _)| oid) else {
                continue;
            };
            if !self.static_matter.objects.is_empty() {
                self.static_matter.set_objects(Vec::new());
            }
            self.static_objects_dirty = true;
            let o = &mut self.objects[oid];
            let part = o.regional.as_deref_mut().unwrap();
            let v = std::sync::Arc::make_mut(&mut o.volume);
            let (read, keys) = load_regional_volume(store, scene, &id, &mut part.regional, v);
            // (drawn as they are: the renderer takes them as edits)
            part.drawn.extend(keys);
            n += read;
        }
        n
    }
}
