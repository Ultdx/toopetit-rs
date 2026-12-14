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
}

/// The looks of the own palettes, in their order: look `256 + k` of the shaders.
pub fn own_looks(palette: &Palette) -> impl Iterator<Item = &Look> {
    palette.own().iter().flat_map(|o| &o.entries).filter_map(|e| match &e.look {
        OwnLook::Own(l) => Some(l),
        OwnLook::World(_) => None,
    })
}

/// The tables of `palette`; `first_tile`: how many tiles its world's looks have (theirs come after).
pub fn own_tables(palette: &Palette, first_tile: usize) -> OwnTables {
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
        at.push(table as u32);
    }
    OwnTables { words, at }
}

/// The bytes for the crowns' aliases (a row of `P.entries` each, the leaf's own flagged), in the order they are taken: from the last one over the
/// world's entries, those of no model's colour first (the leaf's row would be read for that colour), the last eight, which tell light what is
/// clear and what glows (`Palette::light_of`), at the end.
pub fn alias_slots(palette: &Palette) -> Vec<u8> {
    let mut held = [false; 256];
    palette.own().iter().flat_map(|o| &o.cells).for_each(|&c| held[usize::from(c)] = true);
    let mut slots: Vec<u8> = (palette.len().min(254) as u8..=254).rev().collect();
    slots.sort_by_key(|&m| if palette.light_of(m) != 0 || m >= 248 { 2 } else { u8::from(held[usize::from(m)]) });
    slots
}

#[cfg(test)]
mod tests {
    use super::*;
    use tp_voxel::{LookDraft, LookSpec, MaterialRef, OwnPalette};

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
        let off = slots.iter().take_while(|m| !cells.contains(m)).count();
        assert_eq!(off, 248 - usize::from(first) - 40, "every byte of no colour first");
        assert!(slots[off..off + 40].iter().all(|m| cells.contains(m)));
        assert!(slots[slots.len() - 7..].iter().all(|&m| m >= 248));
    }
}
