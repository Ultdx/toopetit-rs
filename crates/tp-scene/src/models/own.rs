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
            Err(PaletteError::PaletteFull | PaletteError::LooksFull)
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
    let no = |e: PaletteError| SceneError::validation(format!("model {id}: palette: {e}"));
    let entries = colours.iter().map(|c| match c {
        ScenePaletteItem::Ref(e) => Ok(world.entry_as_own(world.material_index(e.as_str()).map_err(no)?)),
        ScenePaletteItem::Inline(e) => world.own_entry(&e.id, MaterialRef::Id(&e.matter), e.look.as_look_spec()).map_err(no),
    });
    Ok(OwnPalette { id: id.to_string(), entries: entries.collect::<Result<_, _>>()? })
}

/// A model's colours as its scene writes them over its file's (`palette`): each names one of them, once.
pub(super) fn check_colours(id: &str, data: &ModelData, asked: &[ScenePaintEntry]) -> Result<(), SceneError> {
    let mut seen = FxHashSet::default();
    for e in asked {
        if !data.palette.contains(&e.id) {
            let some = data.palette.iter().take(4).cloned().collect::<Vec<_>>().join(", ");
            return Err(SceneError::validation(format!("model {id}: palette: it has no colour '{}' ({some}…)", e.id)));
        }
        if !seen.insert(e.id.as_str()) {
            return Err(SceneError::validation(format!("model {id}: palette: '{}' twice", e.id)));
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
        let own = palette.own_of(&self.id).is_some();
        for (k, id) in self.palette.iter().enumerate().take(255) {
            out[k + 1] = if own { OwnPalette::cell(k as u8 + 1) } else { palette.material_index(id.as_str()).unwrap_or(0) };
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
