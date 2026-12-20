//! A frame's visual overrides. No mutable access to the world, even during restoration.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use tp_physics::ObjectId;
use tp_voxel::SparseVolume;
use tp_world::VoxelWorld;

/// One solid centimetre cell as drawn for this frame. Air stays empty.
/// The entry refers to the world even on painted parts and regional terrain.
/// Check `Palette::can_tint` before submitting a tint. If no equivalent entry
/// is available the original cell stays visible and the host warns once.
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
    warned: HashSet<u8>,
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
        let palette_changed = self.palette != world.palette.version();
        self.palette = world.palette.version();
        std::mem::swap(&mut self.requested, &mut self.previous);

        let mut terrain = Entries::new();
        let mut objects = HashMap::<ObjectId, Entries>::new();
        for &CellAppearance { object, cell, entry } in &self.previous {
            if let Some(id) = object {
                objects.entry(id).or_default().insert(cell, entry);
            } else {
                terrain.insert(cell, entry);
            }
        }
        resolve_entries(&world.palette, None, &mut terrain, &mut self.warned);
        self.objects.retain(|&id, _| {
            let keep = objects.contains_key(&id) && world.objects.contains_key(id);
            if !keep {
                self.changed.insert(id);
            }
            keep
        });
        for (id, mut cells) in objects {
            let Some(o) = world.objects.get(id) else { continue };
            if o.regional.is_some() || o.soft.is_some() || o.scatter.is_some_and(|s| s.intact(o)) {
                continue;
            }
            resolve_entries(&world.palette, Some(&o.volume), &mut cells, &mut self.warned);
            if !palette_changed && self.objects.get(&id).is_some_and(|d| d.cells == cells && d.revision == o.revision) {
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

/// Resolve once per target and distinct colour, after the last request at each cell wins.
fn resolve_entries(palette: &tp_voxel::Palette, target: Option<&SparseVolume>, cells: &mut Entries, warned: &mut HashSet<u8>) {
    if cells.is_empty() {
        return;
    }
    let mut resolved = [None; 256];
    cells.retain(|_, entry| {
        if *entry == 0 {
            return true;
        }
        let Some(row) = *resolved[*entry as usize].get_or_insert_with(|| palette.tint_entry(target, *entry)) else {
            if warned.insert(*entry) {
                eprintln!("CellAppearance: no exact row for world tint {}, leaving the cell unchanged", *entry);
            }
            return false;
        };
        *entry = row;
        true
    });
}

/// Hide the paint only at marked cells, even when the tint uses the paint's underlying matter.
/// The original source and its offset stay intact. The renderer asks for colours a brick at a time.
struct Unpainted {
    original: Arc<tp_voxel::Paint>,
    marks: HashMap<[i32; 3], Vec<usize>>,
}

impl tp_voxel::PaintColours for Unpainted {
    fn palette(&self) -> &str {
        self.original.colours.palette()
    }

    fn part(&self) -> Option<usize> {
        self.original.colours.part()
    }

    fn colour(&self, at: glam::IVec3) -> u8 {
        let (lo, k) = mark_index(at);
        if self.marks.get(&lo).is_some_and(|v| v.contains(&k)) {
            0
        } else {
            self.original.colours.colour(at + self.original.at)
        }
    }

    fn colours(&self, lo: glam::IVec3, out: &mut [u8; tp_voxel::BRICK_CELLS]) {
        self.original.colours.colours(lo + self.original.at, out);
        if (lo & 15) == glam::IVec3::ZERO {
            if let Some(indices) = self.marks.get(&lo.to_array()) {
                for &k in indices {
                    out[k] = 0;
                }
            }
        } else {
            for (k, c) in out.iter_mut().enumerate() {
                *c = self.colour(lo + glam::IVec3::new(k as i32 & 15, k as i32 >> 4 & 15, k as i32 >> 8));
            }
        }
    }
}

fn mark_index(at: glam::IVec3) -> ([i32; 3], usize) {
    let v = at & 15;
    ((at - v).to_array(), (v.x + 16 * v.y + 256 * v.z) as usize)
}

/// A copy only on the first effective edit. The column directory can be shared
/// across threads and bumped by set(), so detach it before any writes.
fn drawn_volume(source: &SparseVolume, cells: &Entries) -> Option<Arc<SparseVolume>> {
    let mut changed = None;
    let mut marks = HashMap::<_, Vec<usize>>::new();
    for (&[x, y, z], &entry) in cells {
        let old = source.get(x, y, z);
        let unpaint = source.paint.is_some() && entry != 0;
        if old != 0 && (old != entry || unpaint) {
            let v = changed.get_or_insert_with(|| {
                let mut v = source.clone();
                v.dir = None;
                v
            });
            if unpaint {
                let (lo, k) = mark_index(glam::IVec3::new(x, y, z));
                marks.entry(lo).or_default().push(k);
            }
            if old != entry {
                v.set(x, y, z, entry);
            }
        }
    }
    if !marks.is_empty() && let (Some(v), Some(p)) = (&mut changed, &source.paint) {
        let colours = Arc::new(Unpainted { original: Arc::clone(p), marks });
        v.paint = Some(Arc::new(tp_voxel::Paint { colours, at: glam::IVec3::ZERO }));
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
    fn appearance_masks_offset_paint_and_restores_it_after_a_palette_change() {
        use tp_voxel::{LookDraft, LookSpec, MaterialRef};
        let mut p = Palette::new();
        let base = p.world_entry("cloth").unwrap();
        let paint = p.own_entry("shade", MaterialRef::Index(base), LookDraft::color([0.3, 0.1, 0.1]).into()).unwrap();
        let duplicate = p.define_paint(MaterialRef::Index(base), LookSpec::Index(p.look_of(base)), Some("other-cloth")).unwrap();
        let mut model = OwnPalette::new("sample", vec![paint]);
        model.cells = vec![duplicate];
        p.put_own(model).unwrap();
        let mut v = SparseVolume::new(IVec3::new(18, 3, 4));
        let mut source = SparseVolume::new(IVec3::new(22, 4, 6));
        let at = IVec3::new(2, 1, 1);
        for x in 14..18 {
            v.set(x, 2, 3, base);
            source.set(x + 2, 3, 4, 1);
        }
        let colours = Arc::new(ColourVolume { palette: "sample".into(), colours: source });
        v.paint = Some(Arc::new(Paint { colours, at }));
        assert_eq!(p.tint_entry(Some(&v), duplicate), Some(base));
        let mut w = VoxelWorld::new_empty(p);
        let id = w.add_object("cloth", Mode::Static, v, DVec3::ZERO, DQuat::IDENTITY);
        let revision = w.objects[id].revision;
        let live = Arc::clone(&w.objects[id].volume);
        let mut a = Appearance::default();
        let set = |x, entry| CellAppearance { object: Some(id), cell: [x, 2, 3], entry };
        let draw = |out: &mut Vec<_>| out.extend([set(15, base), set(16, duplicate)]);
        a.update(&w, draw);
        let image = |a: &Appearance, w: &VoxelWorld| {
            let (_, image) = tp_voxel::painted(a.volume(id, &live), &w.palette).unwrap();
            [14, 15, 16, 17].map(|x| image.get(x, 2, 3))
        };
        assert_eq!(image(&a, &w), [duplicate, base, base, duplicate]);
        assert_eq!(w.palette.look_at(a.volume(id, &live), IVec3::new(15, 2, 3)), w.palette.look(w.palette.look_of(base)));
        let p = Arc::make_mut(&mut w.palette);
        p.define_paint(MaterialRef::Index(base), LookSpec::Index(p.look_of(base)), Some("added")).unwrap();
        a.update(&w, draw);
        assert!(a.changed(id));
        assert_eq!(image(&a, &w), [duplicate, base, base, duplicate]);
        a.update(&w, |_| {});
        assert_eq!(w.objects[id].revision, revision);
        assert!(Arc::ptr_eq(a.volume(id, &live), &live));
        assert_eq!(image(&a, &w), [duplicate; 4]);
    }

    #[test]
    fn appearance_maps_regional_tints_and_rejects_a_missing_row() {
        let mut p = Palette::new();
        let region = serde_json::from_value(serde_json::json!({
            "zone": "steppe", "entries": [{"id": "pale", "matter": "stone", "look": {"color": [0.8, 0.7, 0.5]}}]
        })).unwrap();
        let bytes = [("stone~0".to_owned(), 250)].into_iter().collect();
        tp_scene::models::own::apply_regions(&[region], Some(&bytes), &mut p).unwrap();
        let base = p.world_entry("stone").unwrap();
        assert_eq!(p.tint_entry(None, 250), Some(base));
        let mut a = Appearance::default();
        let world = VoxelWorld::new_empty(p);
        let mark = |x, entry| CellAppearance { cell: [x, 0, 0], entry, object: None };
        let rows = a.update(&world, |out| out.extend([mark(-1, 250), mark(1, base), mark(1, 255), mark(2, 0)])).unwrap();
        assert_eq!(rows, Entries::from([([-1, 0, 0], base), ([2, 0, 0], 0)]));
        assert!(a.warned.contains(&255));
        assert!(a.update(&world, |_| {}).unwrap().is_empty());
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
