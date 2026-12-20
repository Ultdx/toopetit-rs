//! The models' own palettes as the shaders read them (`docs/architecture/palette.md`): at the head of the objects' entry slots
//! (`objectSlots`), a buffer every pass that meets an object has already: eight storage buffers and sixteen textures are all a browser gives, and the
//! rays take them. First their looks, numbered on from the 256 of `P.looks`; then, for each palette, the look of each of its 256 cells; then their
//! looks' pattern layers. A scene without own palettes has none of it.

use tp_voxel::{LAYER_MOST, Look, OwnLook, Palette};

use crate::params::{PALETTE_LOOKS, layer_words, look_rows};

/// Words of a look: its four rows, its first layer's word and how many it has, its tile's layer + 1 and 1 over its size.
pub const OWN_LOOK_WORDS: usize = 20;

/// The tables of a palette's own ones.
#[derive(Default)]
pub struct OwnTables {
    pub words: Vec<i32>,
    /// By rank, the first word of its 256.
    pub at: Vec<u32>,
    /// The map of the terrain's regions after them: its head's word, and where it lies.
    pub regions: Option<(usize, RegionLayout)>,
}

/// A map of the terrain's regions (`docs/architecture/palette.md`, step 2): `n` cells of `cell` m from world `lo` (m), along x then z. In the
/// objects' slots after the tables: a head of `REGION_HEAD` words (the cell's size, where the map starts from the eye (written at each frame),
/// its cells along x and z, how many regions), the first word of each region's table, then a byte a cell, four a word.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegionLayout {
    pub lo: [f64; 2],
    pub cell: f64,
    pub n: [usize; 2],
}

pub const REGION_HEAD: usize = 8;

impl RegionLayout {
    /// A map of a terrain's extent, its cells as fine as `most` a side allows and never under `least` m.
    pub fn over(lo: [f64; 2], hi: [f64; 2], most: usize, least: f64) -> Self {
        let side = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1.0);
        let cell = (side / most as f64).max(least);
        Self { lo, cell, n: [0, 1].map(|a| (((hi[a] - lo[a]) / cell).ceil() as usize).max(1)) }
    }
}

/// The looks of the own palettes, in their order: look `256 + k` of the shaders.
pub fn own_looks(palette: &Palette) -> impl Iterator<Item = &Look> {
    palette.own().iter().flat_map(|o| &o.entries).filter_map(|e| match &e.look {
        OwnLook::Own(l) => Some(l),
        OwnLook::World(_) => None,
    })
}

/// The tables of `palette`; `first_tile`: how many tiles its world's looks have (theirs come after).
/// `aliases`: the bytes that show another's look (the crowns' near the eye and far off), in every table; `regions`: the map of the terrain's.
pub fn own_tables(palette: &Palette, first_tile: usize, aliases: &[(u8, u8)], regions: Option<RegionLayout>) -> OwnTables {
    if palette.own().is_empty() {
        return OwnTables::default();
    }
    let looks: Vec<&Look> = own_looks(palette).collect();
    let first = looks.len() * OWN_LOOK_WORDS;
    let mut words = vec![0i32; first + palette.own().len() * 256];
    let mut tile = first_tile;
    for (k, l) in looks.iter().enumerate() {
        let row = k * OWN_LOOK_WORDS;
        for (w, v) in words[row..row + 16].iter_mut().zip(look_rows(l).as_flattened()) {
            *w = v.to_bits() as i32;
        }
        let layers = l.layers.as_deref().unwrap_or_default();
        let layers = &layers[..layers.len().min(LAYER_MOST)];
        (words[row + 16], words[row + 17]) = (words.len() as i32, layers.len() as i32);
        for y in layers {
            words.extend(layer_words(l, y).0.map(|w| w as i32));
        }
        if let Some(s) = l.surface {
            tile += 1;
            words[row + 18] = (tile as f32).to_bits() as i32;
            words[row + 19] = ((1.0 / s.size) as f32).to_bits() as i32;
        }
    }
    let mut next = PALETTE_LOOKS as i32;
    let mut at = Vec::with_capacity(palette.own().len());
    for (rank, own) in palette.own().iter().enumerate() {
        let table = first + rank * 256;
        // (the world's entries at their own index, then the colours over those whose place they take)
        for m in 0..palette.len().min(256) {
            words[table + m] = i32::from(palette.look_of(m as u8));
        }
        for (&cell, e) in own.cells.iter().zip(&own.entries) {
            words[table + usize::from(cell)] = match &e.look {
                OwnLook::Own(_) => {
                    next += 1;
                    next - 1
                }
                OwnLook::World(l) => i32::from(*l),
            };
        }
        // A model can join a running world after the terrain picked its aliases.
        for &(orig, alias) in aliases {
            if palette.material(alias).is_none() && !own.cells.contains(&alias) {
                words[table + usize::from(alias)] = words[table + usize::from(orig)];
            }
        }
        at.push(table as u32);
    }
    // (the regions' palettes in their order, then their map, none of it known yet: no region)
    let regions = regions.map(|r| {
        let tables: Vec<u32> = palette.own().iter().zip(&at).filter(|(o, _)| o.is_region()).map(|(_, &a)| a).collect();
        let head = words.len();
        words.extend([(r.cell as f32).to_bits() as i32, 0, 0, r.n[0] as i32, r.n[1] as i32, tables.len() as i32, 0, 0]);
        words.extend(tables.iter().map(|&a| a as i32));
        words.resize(words.len() + (r.n[0] * r.n[1]).div_ceil(4), 0);
        (head, r)
    });
    OwnTables { words, at, regions }
}

/// The map's bytes (`RegionLayout`'s cells, a region each from 1, 0 none) written in `t`'s words.
pub fn write_region_map(t: &mut OwnTables, cells: &[u8]) {
    let Some((head, r)) = t.regions else { return };
    let first = head + REGION_HEAD + t.words[head + 5] as usize;
    for (k, chunk) in cells.chunks(4).enumerate().take((r.n[0] * r.n[1]).div_ceil(4)) {
        t.words[first + k] = chunk.iter().enumerate().fold(0u32, |w, (i, &b)| w | u32::from(b) << (8 * i)) as i32;
    }
}

/// Crown aliases need an unused row of `P.entries`. Leave model colours alone and prefer rows below those
/// that tell light what is clear and what glows. With no spare row the renderer keeps the original leaf entry.
pub fn alias_slots(palette: &Palette) -> Vec<u8> {
    let mut held = [false; 256];
    palette.own().iter().flat_map(|o| &o.cells).for_each(|&c| held[usize::from(c)] = true);
    let mut slots: Vec<u8> = (palette.len()..255).rev().filter(|&m| !held[m]).map(|m| m as u8).collect();
    slots.sort_by_key(|&m| m >= 248 || palette.light_of(m) != 0);
    slots
}

#[cfg(test)]
mod tests {
    use super::*;
    use tp_voxel::{LookDraft, LookSpec, MaterialRef, OwnPalette};

    #[test]
    fn crowns_keep_their_source_when_a_region_fills_the_palette() {
        for pinned in [254, 255] {
            let mut p = Palette::new();
            let region = serde_json::from_value(serde_json::json!({
                "zone": "ridge", "entries": [{"id": "rock", "matter": "stone", "look": {"color": [0.7, 0.6, 0.5]}}]
            })).unwrap();
            let bytes = [("stone~0".to_owned(), pinned)].into_iter().collect();
            tp_scene::models::own::apply_regions(&[region], Some(&bytes), &mut p).unwrap();
            assert_eq!(p.len(), usize::from(pinned) + 1);
            let colours = [[0.08, 0.04, 0.01], [0.5, 0.2, 0.1]].into_iter().enumerate()
                .map(|(i, rgb)| p.own_entry(&format!("paint{i}"), MaterialRef::Id("cloth"), LookSpec::Inline(LookDraft::color(rgb))).unwrap())
                .collect();
            let model = p.put_own(OwnPalette::new("coat", colours)).unwrap();
            assert_eq!(p.own()[model].cells, [pinned, pinned - 1]);
            assert_eq!(p.own()[0].cells, [pinned]);

            let leaf = p.material_index("foliage").unwrap();
            let slot = alias_slots(&p).into_iter().next().unwrap_or(leaf);
            let layout = Some(RegionLayout::over([0.; 2], [4.; 2], 2, 2.));
            let original = own_tables(&p, 0, &[], layout);
            let actual = own_tables(&p, 0, &[(leaf, slot)], layout);
            assert_eq!(actual.words[actual.at[model] as usize + 254], original.words[original.at[model] as usize + 254]);
            assert_eq!(actual.words, original.words, "both the regional look and the model's colours survive");
            assert_eq!(slot, leaf, "the crown still refers to the source foliage");
            assert_eq!(actual.words[actual.at[0] as usize + usize::from(slot)], i32::from(p.look_of(leaf)));
        }
    }

    #[test]
    fn a_crowns_alias_keeps_off_the_models_colours() {
        let mut p = Palette::new();
        let first = p.len() as u8;
        assert_eq!(alias_slots(&p).len(), 255 - usize::from(first));
        assert_eq!(alias_slots(&p)[0], 247, "under those that tell light");
        let entries = (0..40u8)
            .map(|k| p.own_entry(&format!("c{k}"), MaterialRef::Id("cloth"), LookSpec::Inline(LookDraft::color([0.02 * f64::from(k), 0.1, 0.2]))).unwrap())
            .collect();
        p.put_own(OwnPalette::new("who", entries)).unwrap();
        let (slots, cells) = (alias_slots(&p), &p.own()[0].cells);
        assert_eq!(slots.len(), 255 - usize::from(first) - 40);
        assert!(slots.iter().all(|m| !cells.contains(m)));
        assert!(slots[slots.len() - 7..].iter().all(|&m| m >= 248));

        // The terrain may already hold byte 247 if the model arrived later.
        let leaf = p.material_index("foliage").unwrap();
        let original = own_tables(&p, 0, &[], None);
        let actual = own_tables(&p, 0, &[(leaf, 247), (leaf, slots[0])], None);
        let table = actual.at[0] as usize;
        assert!(cells.contains(&247));
        assert_eq!(actual.words[table + 247], original.words[table + 247]);
        assert_eq!(actual.words[table + usize::from(slots[0])], i32::from(p.look_of(leaf)));
    }
}
