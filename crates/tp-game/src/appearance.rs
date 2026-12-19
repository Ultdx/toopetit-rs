//! A frame's visual overrides. No mutable access to the world, even during restoration.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use tp_physics::ObjectId;
use tp_voxel::SparseVolume;
use tp_world::VoxelWorld;

/// One solid centimetre cell as drawn for this frame. Air stays empty.
/// On a painted part, use a different world entry from its base material and avoid
/// indices reserved by its own palette. The other cells keep their model colours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellAppearance {
    /// A rigid volume (including a skinned part), or None for detailed terrain.
    /// Regional objects, intact terrain scatter, soft lattices and cloth have no such volume.
    pub object: Option<ObjectId>,
    /// From the object's local corner, or from the terrain origin. Negative terrain cells are valid.
    pub cell: [i32; 3],
    /// Existing world palette entry to draw, or zero to hide the cell.
    pub entry: u8,
}

type Entries = BTreeMap<[i32; 3], u8>;

struct Drawn {
    revision: u64,
    cells: Entries,
    volume: Option<Arc<SparseVolume>>,
}

#[derive(Default)]
pub(crate) struct Appearance {
    previous: Vec<CellAppearance>,
    requested: Vec<CellAppearance>,
    palette: u64,
    objects: HashMap<ObjectId, Drawn>,
    changed: HashSet<ObjectId>,
    terrain: Entries,
}

impl Appearance {
    pub fn changed(&self, id: ObjectId) -> bool {
        !self.changed.is_empty() && self.changed.contains(&id)
    }

    pub fn volume<'a>(&'a self, id: ObjectId, source: &'a Arc<SparseVolume>) -> &'a Arc<SparseVolume> {
        self.objects.get(&id).and_then(|d| d.volume.as_ref()).unwrap_or(source)
    }

    /// The common case (an unchanged frame) compares two flat buffers and checks
    /// revisions only for marked objects. No volume copy, grouping or upload there.
    pub fn update(&mut self, world: &VoxelWorld, draw: impl FnOnce(&mut Vec<CellAppearance>)) -> Option<Entries> {
        self.changed.clear();
        self.requested.clear();
        draw(&mut self.requested);
        if self.requested == self.previous && self.palette == world.palette.version()
            && self.objects.iter().all(|(&id, d)| world.objects.get(id).is_some_and(|o| o.revision == d.revision))
        {
            return None;
        }
        self.palette = world.palette.version();
        std::mem::swap(&mut self.requested, &mut self.previous);

        let mut terrain = Entries::new();
        let mut objects = HashMap::<ObjectId, Entries>::new();
        for &CellAppearance { object, cell, entry } in &self.previous {
            if entry != 0 && world.palette.material(entry).is_none() {
                continue;
            }
            if let Some(id) = object {
                objects.entry(id).or_default().insert(cell, entry);
            } else {
                terrain.insert(cell, entry);
            }
        }
        self.objects.retain(|&id, _| {
            let keep = objects.contains_key(&id) && world.objects.contains_key(id);
            if !keep {
                self.changed.insert(id);
            }
            keep
        });
        for (id, cells) in objects {
            let Some(o) = world.objects.get(id) else { continue };
            if o.regional.is_some() || o.soft.is_some() || o.scatter.is_some_and(|s| s.intact(o)) {
                continue;
            }
            if self.objects.get(&id).is_some_and(|d| d.cells == cells && d.revision == o.revision) {
                continue;
            }
            let volume = drawn_volume(&o.volume, &cells);
            self.objects.insert(id, Drawn { revision: o.revision, cells, volume });
            self.changed.insert(id);
        }
        if self.terrain == terrain {
            None
        } else {
            self.terrain.clone_from(&terrain);
            Some(terrain)
        }
    }
}

/// A copy only on the first effective edit. The column directory can be shared
/// across threads and bumped by set(), so detach it before any writes.
fn drawn_volume(source: &SparseVolume, cells: &Entries) -> Option<Arc<SparseVolume>> {
    let mut changed = None;
    for (&[x, y, z], &entry) in cells {
        let old = source.get(x, y, z);
        if old != 0 && old != entry {
            let v = changed.get_or_insert_with(|| {
                let mut v = source.clone();
                v.dir = None;
                v
            });
            v.set(x, y, z, entry);
        }
    }
    changed.map(Arc::new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{DQuat, DVec3, IVec3};
    use tp_voxel::{ColourVolume, OwnPalette, Paint, Palette};
    use tp_world::Mode;

    #[test]
    fn appearance_keeps_local_cells_on_motion_and_restores_the_live_source() {
        let mut world = VoxelWorld::new_empty(Palette::new());
        let mut v = SparseVolume::new(IVec3::splat(4));
        for x in 0..3 {
            v.set(x, 0, 0, 1);
        }
        let id = world.add_object("block", Mode::Static, v, DVec3::ZERO, DQuat::IDENTITY);
        let source = Arc::clone(&world.objects[id].volume);
        let original_revision = world.objects[id].revision;
        let mut a = Appearance::default();
        let mark = |x, entry| CellAppearance { object: Some(id), cell: [x, 0, 0], entry };
        let draw = |out: &mut Vec<_>| out.extend([mark(0, 2), mark(1, 0), mark(0, 3), mark(3, 5), mark(-1, 5)]);
        assert!(a.update(&world, draw).is_none());
        let drawn = Arc::clone(a.volume(id, &source));
        assert!(a.changed(id));
        assert_eq!((drawn.get(0, 0, 0), drawn.get(1, 0, 0), drawn.get(3, 0, 0)), (3, 0, 0));
        assert_eq!(drawn.solid_count, 2);
        assert!(Arc::ptr_eq(&source, &world.objects[id].volume));
        assert_eq!(world.objects[id].revision, original_revision);
        assert_eq!((source.solid_count, source.get(0, 0, 0)), (3, 1));

        world.objects[id].position += DVec3::X;
        a.update(&world, draw);
        assert!(!a.changed(id));
        assert!(Arc::ptr_eq(&drawn, a.volume(id, &source)));
        // A real change under a mark takes precedence when the mark is dropped.
        let o = &mut world.objects[id];
        Arc::make_mut(&mut o.volume).set(1, 0, 0, 4);
        o.revision += 1;
        a.update(&world, draw);
        assert!(a.changed(id));
        assert_eq!(a.volume(id, &world.objects[id].volume).get(1, 0, 0), 0);
        a.update(&world, |_| {});
        let live = &world.objects[id].volume;
        assert!(a.changed(id));
        assert!(Arc::ptr_eq(a.volume(id, live), live));
        assert_eq!(live.get(1, 0, 0), 4);
        a.update(&world, |_| {});
        assert!(!a.changed(id));
        assert!(world.take_terrain_edits().is_empty());
    }

    #[test]
    fn appearance_keeps_model_colours_outside_marks() {
        let mut palette = Palette::new();
        let own = OwnPalette::new("sample", vec![palette.entry_as_own(1)]);
        let rank = palette.put_own(own).unwrap();
        let mut source = SparseVolume::new(IVec3::splat(4));
        for x in 0..3 {
            source.set(x, 0, 0, 1);
        }
        let colours = Arc::new(ColourVolume { palette: "sample".into(), colours: source.clone() });
        source.paint = Some(Arc::new(Paint { colours, at: IVec3::ZERO }));
        let staged = drawn_volume(&source, &Entries::from([([0; 3], 2), ([1, 0, 0], 0)])).unwrap();
        let (k, image) = tp_voxel::painted(&staged, &palette).unwrap();
        assert_eq!(k, rank);
        assert_eq!((image.get(0, 0, 0), image.get(1, 0, 0)), (2, 0));
        let original = palette.own()[rank].cell(1);
        assert_eq!(image.get(2, 0, 0), original);
        let (_, image) = tp_voxel::painted(&source, &palette).unwrap();
        assert!((0..3).all(|x| image.get(x, 0, 0) == original));
    }

    #[test]
    fn appearance_reuses_object_copies_across_terrain_changes() {
        let mut world = VoxelWorld::new_empty(Palette::new());
        let mut v = SparseVolume::new(IVec3::splat(16));
        for x in 0..16 {
            v.set(x, 0, 0, 1);
        }
        let id = world.add_object("row", Mode::Static, v, DVec3::ZERO, DQuat::IDENTITY);
        let mut a = Appearance::default();
        let mark = CellAppearance { object: Some(id), cell: [0; 3], entry: 2 };
        let patch = CellAppearance { object: None, cell: [-1, 0, 0], entry: 3 };
        let update = a.update(&world, |out| out.extend([mark, patch])).unwrap();
        assert_eq!(update.get(&patch.cell), Some(&3));
        let drawn = Arc::clone(a.volume(id, &world.objects[id].volume));
        assert!(a.update(&world, |out| out.push(mark)).unwrap().is_empty());
        assert!(!a.changed(id));
        assert!(Arc::ptr_eq(&drawn, a.volume(id, &world.objects[id].volume)));
        world.remove_object(id);
        a.update(&world, |out| out.push(mark));
        assert!(a.objects.is_empty());
    }
}
