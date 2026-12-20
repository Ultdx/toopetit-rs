//! A model's own palette (`docs/architecture/palette.md`): which models have one, what it holds, and the paint of the volumes made of them
//! ([`ModelPaint`]). A scene whose entries and models' fit its palette together keeps them there, as it was; a model that asks for
//! its own (`palette`), and each of one that does not fit, costs the scene's palette nothing.

use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use tp_math::IVec3;
use tp_voxel::{BRICK_CELLS, MaterialRef, OwnPalette, Paint, PaintColours, PackedCells, Palette, PaletteError};

use super::{ModelData, ModelPartData, brick_key};
use crate::error::SceneError;
use crate::format::{Prefab, ScenePaintEntry, ScenePaletteItem, SceneDescription};

/// The entries of a scene's palette at most, its models' that have none of their own with them.
pub const SCENE_ENTRIES: usize = 200;

/// Whether a scene's entries hold in `base` (what a game's setup made), all together.
pub fn palette_holds(base: &Palette, items: &[ScenePaletteItem]) -> bool {
    if items.len() > SCENE_ENTRIES {
        return false;
    }
    fits_beside(base, items)
}

/// Whether `base` has room for `items` (a world's that runs: no number of them but what a byte tells).
pub fn fits_beside(base: &Palette, items: &[ScenePaletteItem]) -> bool {
    let mut p = base.clone();
    // (an entry refused for another reason is told as the palette is made)
    !items.iter().any(|i| {
        let ScenePaletteItem::Inline(e) = i else { return false };
        matches!(
            p.define_paint(MaterialRef::Id(&e.matter), e.look.as_look_spec(), Some(&e.id)),
            Err(PaletteError::PaletteFull | PaletteError::LooksFull | PaletteError::EntryConflict(_)
                | PaletteError::LookConflict(_) | PaletteError::IncompatibleState(_))
        )
    })
}

/// The models of a scene whose cells the terrain's bricks hold (scattered, or made by a prefab): their colours are the terrain's.
pub fn stamped_models(desc: &SceneDescription) -> FxHashSet<String> {
    let of = |g: &crate::format::GeneratorSpec| (g.kind == "model").then(|| g.params.get("model")?.as_str().map(String::from)).flatten();
    let scattered = desc.terrain.iter().flat_map(|t| t.scatter.iter().flatten()).filter_map(|r| r.generator.as_ref().and_then(of));
    let prefabs = desc.prefabs.values().filter_map(|p| match p {
        Prefab::Generator(g) => of(&g.generator),
        _ => None,
    });
    scattered.chain(prefabs).collect()
}

/// The own palette of model `id` made beside `world`, its colours in their order: an entry of the scene's where it names one (`Ref`), or one
/// painted on its matter, its look its alone.
pub fn own_palette(id: &str, colours: &[ScenePaletteItem], world: &Palette) -> Result<OwnPalette, SceneError> {
    if id.starts_with(REGION) {
        return Err(SceneError::validation(format!("reserved model palette prefix in {id}")));
    }
    let no = |e: PaletteError| SceneError::validation(format!("model {id}: palette: {e}"));
    let entries = colours.iter().map(|c| match c {
        ScenePaletteItem::Ref(e) => Ok(world.entry_as_own(world.world_entry(e).ok_or_else(|| no(PaletteError::UnknownMaterial(e.clone())))?)),
        ScenePaletteItem::Inline(e) => world.own_entry(&e.id, MaterialRef::Id(&e.matter), e.look.as_look_spec()).map_err(no),
    });
    Ok(OwnPalette::new(id, entries.collect::<Result<_, _>>()?))
}

/// The prefix of a region's palette among the own ones (`region:forest`).
pub const REGION: &str = OwnPalette::REGION_PREFIX;

/// The regions' palettes of a terrain (`docs/architecture/palette.md`, step 2). Their entries take bytes of their own, shared by all regions
/// and kept for a matter and what light does at it: the k-th of `stone` in any region is the world's entry `stone~k`, of that matter. So a byte is
/// one matter everywhere, the physics' and the saves', and each region gives it its look (a palette of its own, its cells those bytes).
pub fn apply_regions(
    regions: &[crate::format::RegionPaletteSpec],
    pinned: Option<&std::collections::BTreeMap<String, u8>>,
    world: &mut Palette,
) -> Result<(), SceneError> {
    let no = |zone: &str, e: PaletteError| SceneError::validation(format!("terrain.palettes, zone {zone}: {e}"));
    // (each entry made: what it is painted on, and what light does at it)
    let mut made: Vec<Vec<(tp_voxel::OwnEntry, (u8, u32))>> = Vec::with_capacity(regions.len());
    for r in regions {
        let mut entries = Vec::with_capacity(r.entries.len());
        for e in &r.entries {
            let own = world.own_entry(&e.id, MaterialRef::Id(&e.matter), e.look.as_look_spec()).map_err(|x| no(&r.zone, x))?;
            let matter_id = world.material(own.matter).map_or("", |m| m.id.as_str());
            let light = match &own.look {
                tp_voxel::OwnLook::Own(l) => l.light(matter_id),
                tp_voxel::OwnLook::World(l) => world.look(*l).map_or(0, |l| l.light(matter_id)),
            };
            let key = (own.matter, light);
            entries.push((own, key));
        }
        made.push(entries);
    }
    // (the bytes each kind needs: the most any one region has of it, in the order they came)
    let mut kinds: Vec<((u8, u32), usize)> = Vec::new();
    for entries in &made {
        let mut count: FxHashMap<(u8, u32), usize> = FxHashMap::default();
        for (_, key) in entries {
            let n = count.entry(*key).or_default();
            *n += 1;
            match kinds.iter_mut().find(|k| k.0 == *key) {
                Some(k) => k.1 = k.1.max(*n),
                None => kinds.push((*key, *n)),
            }
        }
    }
    // (each byte: its name, its matter, its look where light goes through it or it glows)
    let mut slots: Vec<(String, (u8, u32), Option<tp_voxel::Look>)> = Vec::new();
    for &(key, n) in &kinds {
        let (matter, light) = key;
        let base = world.material(matter).map_or_else(String::new, |m| m.id.clone());
        let kind = match light {
            0 => "",
            1 => "-clear",
            2 => "-glowing",
            _ => "-clear-glowing",
        };
        for k in 0..n {
            // (its look in the world its matter's, where no region is; but one that light goes through or that glows has the first region's at
            // that rank, for what a ray asks of a byte is the same everywhere: those are few)
            let first = made.iter().flat_map(|e| e.iter().filter(|(_, x)| *x == key).nth(k)).next().map(|(o, _)| o.clone()).unwrap();
            let look = match first.look {
                _ if light == 0 => None,
                tp_voxel::OwnLook::World(l) => world.look(l).cloned(),
                tp_voxel::OwnLook::Own(l) => Some(l),
            };
            slots.push((format!("{base}{kind}~{k}"), key, look));
        }
    }
    let make = |world: &mut Palette, matter: u8, look: Option<tp_voxel::Look>, id: &str| match look {
        Some(l) => world.define_paint_look(MaterialRef::Index(matter), l, id),
        None => world.define_paint(MaterialRef::Index(matter), tp_voxel::LookSpec::Index(world.look_of(matter)), Some(id)),
    };
    let full = |world: &Palette, e: PaletteError| match e {
        PaletteError::PaletteFull => SceneError::validation(format!(
            "terrain.palettes: {} bytes of regions needed, {} left beside the scene's entries",
            slots.len(),
            256usize.saturating_sub(world.len())
        )),
        e => no("", e),
    };
    let mut bytes: FxHashMap<(u8, u32), Vec<u8>> = FxHashMap::default();
    match pinned {
        None => {
            for (id, key, look) in &slots {
                let byte = make(world, key.0, look.clone(), id).map_err(|e| full(world, e))?;
                bytes.entry(*key).or_default().push(byte);
            }
        }
        Some(pinned) => {
            // (each at the byte the scene gives it: those it gives that no region needs any more keep their matter, for a save may hold them)
            let missing: Vec<&str> = slots.iter().filter(|s| !pinned.contains_key(&s.0)).map(|s| s.0.as_str()).collect();
            if !missing.is_empty() {
                let past = pinned.values().max().map_or(world.len(), |b| usize::from(*b) + 1);
                return Err(SceneError::validation(format!(
                    "terrain.regionBytes: no byte for {}: give each one no other has (the next: {past})",
                    missing.join(", ")
                )));
            }
            let mut order: Vec<(u8, &String)> = pinned.iter().map(|(id, b)| (*b, id)).collect();
            order.sort();
            if let Some(w) = order.windows(2).find(|w| w[0].0 == w[1].0) {
                return Err(SceneError::validation(format!("terrain.regionBytes: {} and {} both at byte {}", w[0].1, w[1].1, w[0].0)));
            }
            if let Some(&(b, id)) = order.first().filter(|(b, _)| usize::from(*b) < world.len()) {
                return Err(SceneError::validation(format!(
                    "terrain.regionBytes: {id} at byte {b}, the scene's entries reaching byte {}: the regions' bytes are past them",
                    world.len() - 1
                )));
            }
            for (b, id) in order {
                let (matter, look) = match slots.iter().find(|s| s.0 == *id) {
                    Some(s) => (s.1.0, s.2.clone()),
                    None => {
                        let base = id.rsplit_once('~').map_or(id.as_str(), |(m, _)| m);
                        let base = ["-clear-glowing", "-clear", "-glowing"].iter().find_map(|k| base.strip_suffix(k)).unwrap_or(base);
                        let m = world
                            .material_index(base)
                            .map_err(|_| SceneError::validation(format!("terrain.regionBytes: {id}: no matter {base}")))?;
                        (world.matter_of(m), None)
                    }
                };
                // (the bytes between the scene's entries and the regions' kept, each its own name)
                while world.len() < usize::from(b) {
                    let gap = format!("gap~{}", world.len());
                    make(world, matter, None, &gap).map_err(|e| full(world, e))?;
                }
                let made = make(world, matter, look, id).map_err(|e| full(world, e))?;
                if made != b {
                    return Err(SceneError::validation(format!("terrain.regionBytes: {id} made at byte {made}, not {b}")));
                }
            }
            for (id, key, _) in &slots {
                bytes.entry(*key).or_default().push(pinned[id]);
            }
        }
    }
    for (r, entries) in regions.iter().zip(made) {
        let mut taken: FxHashMap<(u8, u32), usize> = FxHashMap::default();
        let mut own = Vec::with_capacity(entries.len());
        let mut cells = Vec::with_capacity(entries.len());
        for (mut e, key) in entries {
            let k = taken.entry(key).or_default();
            let byte = bytes[&key][*k];
            *k += 1;
            // (its cells in the world are that byte)
            e.matter = byte;
            own.push(e);
            cells.push(byte);
        }
        let mut palette = OwnPalette::new(format!("{REGION}{}", r.zone), own);
        palette.cells = cells;
        world.put_own(palette).map_err(|e| no(&r.zone, e))?;
    }
    Ok(())
}

/// A repeated override must agree with the first definition of that colour.
pub(super) fn check_colours(id: &str, data: &ModelData, asked: &[ScenePaintEntry]) -> Result<(), SceneError> {
    let mut seen = FxHashMap::default();
    for e in asked {
        if !data.palette.contains(&e.id) {
            let some = data.palette.iter().take(4).cloned().collect::<Vec<_>>().join(", ");
            return Err(SceneError::validation(format!("model {id}: palette: it has no colour '{}' ({some}…)", e.id)));
        }
        if seen.insert(e.id.as_str(), e).is_some_and(|first| first != e) {
            return Err(SceneError::validation(format!("model {id}: palette: '{}' defined differently twice", e.id)));
        }
    }
    Ok(())
}

/// The colours of a model's part, of the whole of it or of one of its cloths, read in its data.
pub struct ModelPaint {
    data: Arc<ModelData>,
    part: Option<usize>,
    /// A cloth's cells: out of its model's parts, decoded for it.
    cloth: Option<FxHashMap<u32, PackedCells>>,
}

impl ModelData {
    /// The paint of what is made of this model (`part`, or the whole of it) where its palette is its own, its corner the part's.
    pub fn paint(self: &Arc<Self>, part: Option<usize>, palette: &Palette) -> Option<Arc<Paint>> {
        palette.own_of(&self.id)?;
        Some(Arc::new(Paint { colours: Arc::new(ModelPaint { data: Arc::clone(self), part, cloth: None }), at: IVec3::ZERO }))
    }

    /// The paint of its cloth `k`, in its own box.
    pub fn garment_paint(self: &Arc<Self>, k: usize, palette: &Palette) -> Option<Arc<Paint>> {
        palette.own_of(&self.id)?;
        let cloth = Some(bricks_of(&self.garments.get(k)?.cells));
        Some(Arc::new(Paint { colours: Arc::new(ModelPaint { data: Arc::clone(self), part: None, cloth }), at: IVec3::ZERO }))
    }

    /// The cell of the world for each of its colours (colour `c` at `c`): an entry of its palette, what its own palette paints it on.
    pub fn world_cells(&self, palette: &Palette) -> [u8; 256] {
        let mut out = [0u8; 256];
        let own = palette.own_of(&self.id);
        for (k, id) in self.palette.iter().enumerate().take(255) {
            out[k + 1] = own.and_then(|o| o.entries.get(k)).map_or_else(|| palette.material_index(id.as_str()).unwrap_or(0), |e| e.matter);
        }
        out
    }

    /// The cell a picture has for each of its colours (colour `c` at `c`): of its own palette, else the world's entry of that id.
    pub fn drawn_cells(&self, palette: &Palette) -> [u8; 256] {
        let mut out = [0u8; 256];
        let own = palette.own_of(&self.id);
        for (k, id) in self.palette.iter().enumerate().take(255) {
            out[k + 1] = own.map_or_else(|| palette.material_index(id.as_str()).unwrap_or(0), |o| o.cell(k as u8 + 1));
        }
        out
    }
}

fn bricks_of(part: &ModelPartData) -> FxHashMap<u32, PackedCells> {
    part.bricks
        .iter()
        .map(|(key, runs)| {
            let mut cells = Box::new([0u8; BRICK_CELLS]);
            tp_voxel::decode_brick_rle(&super::base64(runs), &mut cells);
            (*key, PackedCells::of(&cells))
        })
        .collect()
}

impl ModelPaint {
    fn bricks(&self) -> &FxHashMap<u32, PackedCells> {
        self.cloth.as_ref().unwrap_or_else(|| self.data.bricks(self.part))
    }
}

impl PaintColours for ModelPaint {
    fn palette(&self) -> &str {
        &self.data.id
    }

    fn part(&self) -> Option<usize> {
        self.part
    }

    fn colours(&self, lo: IVec3, out: &mut [u8; BRICK_CELLS]) {
        out.fill(0);
        let bricks = self.bricks();
        // (up to eight of its bricks under these cells, where the corner is not on one of theirs)
        let (b0, b1): (IVec3, IVec3) = (lo >> 4, (lo + 15) >> 4);
        for bz in b0.z.max(0)..=b1.z {
            for by in b0.y.max(0)..=b1.y {
                for bx in b0.x.max(0)..=b1.x {
                    let Some(b) = bricks.get(&brick_key(bx, by, bz)) else { continue };
                    let cells = b.cells();
                    let corner = IVec3::new(bx, by, bz) * 16;
                    let (from, to) = ((corner - lo).max(IVec3::ZERO), (corner + 16 - lo).min(IVec3::splat(16)));
                    let n = (to.x - from.x) as usize;
                    for z in from.z..to.z {
                        for y in from.y..to.y {
                            let c = IVec3::new(from.x, y, z) + lo - corner;
                            let (at, its) = ((from.x + 16 * (y + 16 * z)) as usize, (c.x + 16 * (c.y + 16 * c.z)) as usize);
                            out[at..at + n].copy_from_slice(&cells[its..its + n]);
                        }
                    }
                }
            }
        }
    }

    fn colour(&self, at: IVec3) -> u8 {
        if at.min_element() < 0 {
            return 0;
        }
        let (key, i) = (brick_key(at.x >> 4, at.y >> 4, at.z >> 4), (at.x & 15) + 16 * ((at.y & 15) + 16 * (at.z & 15)));
        self.bricks().get(&key).map_or(0, |b| b[i as usize])
    }
}
