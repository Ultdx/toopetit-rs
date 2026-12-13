//! The models' own palettes as the shaders read them (`docs/architecture/palette.md`): at the head of the objects' entry slots
//! (`objectSlots`), a buffer every pass that meets an object has already: eight storage buffers and sixteen textures are all a browser gives, and the
//! rays take them. First their looks, numbered on from the 256 of `P.looks`; then, for each palette, a word for each of its 256 cells; then their
//! looks' pattern layers. A scene without own palettes has none of it.

use tp_voxel::{LAYER_MOST, Look, OwnLook, OwnPalette, Palette};

use crate::params::{LAYER_STRIDE, PALETTE_LOOKS, layer_words, look_flags, look_rows};

/// Words of a look: its four rows, its first layer's word and how many it has, its tile's layer + 1 and 1 over its size.
pub const OWN_LOOK_WORDS: usize = 20;
/// The flag of a cell that is a colour of the palette's own (its low bits are `P.entries[m].w`'s).
pub const OWN_COLOUR: u32 = 8;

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
    debug_assert_eq!(words.len() % LAYER_STRIDE, (first + palette.own().len() * 256) % LAYER_STRIDE);
    let name = |m: u8| palette.material(palette.matter_of(m)).map_or("", |x| x.id.as_str());
    let word = |look: usize, flags: u32, matter: u8| (look as u32 | u32::from(matter) << 16 | flags << 24) as i32;
    let mut next = PALETTE_LOOKS;
    let mut at = Vec::with_capacity(palette.own().len());
    for (rank, own) in palette.own().iter().enumerate() {
        let table = first + rank * 256;
        // (the world's entries at their own index, then the colours over the last ones)
        for m in 0..palette.len().min(256) {
            let (look, matter) = (palette.look_of(m as u8), palette.matter_of(m as u8));
            let flags = palette.look(look).map_or(0, |l| look_flags(l, name(m as u8)));
            words[table + m] = word(usize::from(look), flags, matter);
        }
        for (k, e) in own.entries.iter().enumerate() {
            let (look, flags) = match &e.look {
                OwnLook::Own(l) => {
                    next += 1;
                    (next - 1, look_flags(l, name(e.matter)))
                }
                OwnLook::World(l) => (usize::from(*l), palette.look(*l).map_or(0, |l| look_flags(l, name(e.matter)))),
            };
            words[table + usize::from(OwnPalette::cell(k as u8 + 1))] = word(look, flags | OWN_COLOUR, palette.matter_of(e.matter));
        }
        at.push(table as u32);
    }
    OwnTables { words, at }
}
