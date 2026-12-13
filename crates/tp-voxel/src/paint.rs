//! A palette of a model's own ([`OwnPalette`]) and the paint of the volumes made of it ([`Paint`]): how a world whose cells are bytes shows
//! more matters than its palette holds (`docs/architecture/palette.md`).
//!
//! **In the world** a cell of a model's own colour is the entry it is painted on (`cloth`, `plastic`): always right in the world's palette, for
//! the physics, for who reads a cell, on the ground where it falls. The volume carries its paint: where its colours are read, and which of
//! them its corner is. **In the picture** ([`painted`]) the colours stand in the cells, counted down from 255: a cell `256 - c` is colour `c`
//! of the object's own palette, any other is the world's entry of that index (snow on a shoulder, ash; the built-in water, mirror and
//! light keep theirs in every object).
//!
//! Paint holds where the cell is still of the matter its colour was made on: what is laid, burnt or built there shows as what it is.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tp_math::IVec3;

use crate::brick::{BRICK_CELLS, Brick, BrickKey, uniform_material_of};
use crate::materials::Look;
use crate::palette::Palette;
use crate::volume::SparseVolume;

/// What a colour of a model shows: one of the world's looks, or one of its own.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OwnLook {
    World(u8),
    Own(Look),
}

/// A colour of an [`OwnPalette`]: its id (a scene's entry would have it), the world's entry its cells are, what it shows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OwnEntry {
    pub id: String,
    pub matter: u8,
    pub look: OwnLook,
}

/// A model's own palette: its colours in their order (colour `c`, from 1, is `entries[c - 1]`). It takes no entry and no look of the world's.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OwnPalette {
    /// Its model's id.
    pub id: String,
    pub entries: Vec<OwnEntry>,
}

impl OwnPalette {
    /// Colour `c` (from 1).
    pub fn colour(&self, c: u8) -> Option<&OwnEntry> {
        self.entries.get(usize::from(c).checked_sub(1)?)
    }

    /// The cell a picture has for colour `c` (0: none).
    pub fn cell(c: u8) -> u8 {
        0u8.wrapping_sub(c)
    }

    /// The colour a picture's cell is of, `None` for an entry of the world's.
    pub fn of_cell(&self, cell: u8) -> Option<&OwnEntry> {
        self.colour(Self::cell(cell))
    }

    /// What shows where a world's cell is the entry of each index, unpainted: itself, or its matter where the colours take its place.
    fn kept(&self, world: &Palette) -> [u8; 256] {
        let first = 256 - self.entries.len();
        std::array::from_fn(|m| if m < first { m as u8 } else { world.matter_of(m as u8) })
    }
}

/// Where the colours of a model are read, cell by cell: what a [`Paint`] shows of it.
pub trait PaintColours: Send + Sync {
    /// The palette they are of ([`Palette::own_of`]): the model's id.
    fn palette(&self) -> &str;
    /// Which part of the model, `None` for the whole of it (how a save and a server name this paint).
    fn part(&self) -> Option<usize>;
    /// The colours of the 16³ cells from `lo` (cells of the part, anywhere: 0 where it has none), in a brick's order.
    fn colours(&self, lo: IVec3, out: &mut [u8; BRICK_CELLS]);
    fn colour(&self, at: IVec3) -> u8;
}

/// Colours in a volume of their own, cell for cell of what they paint: matter drawn elsewhere than where its model has it (a soft body deformed).
pub struct ColourVolume {
    pub palette: String,
    pub colours: SparseVolume,
}

impl PaintColours for ColourVolume {
    fn palette(&self) -> &str {
        &self.palette
    }

    fn part(&self) -> Option<usize> {
        None
    }

    fn colours(&self, lo: IVec3, out: &mut [u8; BRICK_CELLS]) {
        if lo.min_element() >= 0 && (lo & 15) == IVec3::ZERO {
            return *out = *self.colours.brick_data(BrickKey::from_voxel(lo.x, lo.y, lo.z));
        }
        for (i, c) in out.iter_mut().enumerate() {
            *c = self.colour(lo + IVec3::new(i as i32 & 15, i as i32 >> 4 & 15, i as i32 >> 8));
        }
    }

    fn colour(&self, at: IVec3) -> u8 {
        self.colours.get(at.x, at.y, at.z)
    }
}

/// The paint of a volume: the colours it was made with, and which of their cells its corner is.
#[derive(Clone)]
pub struct Paint {
    pub colours: Arc<dyn PaintColours>,
    pub at: IVec3,
}

impl std::fmt::Debug for Paint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Paint({} {:?} {})", self.colours.palette(), self.colours.part(), self.at)
    }
}

impl Paint {
    /// The paint of a piece cut out of this volume, its corner at cell `lo` of it: whoever makes a volume from another's cells gives it.
    pub fn moved(&self, lo: IVec3) -> Arc<Self> {
        Arc::new(Self { colours: Arc::clone(&self.colours), at: self.at + lo })
    }
}

impl SparseVolume {
    /// The paint of a piece made of this volume's cells from `lo` on ([`Paint::moved`]).
    pub fn paint_from(&self, lo: IVec3) -> Option<Arc<Paint>> {
        self.paint.as_ref().map(|p| if lo == IVec3::ZERO { Arc::clone(p) } else { p.moved(lo) })
    }

    /// This volume with paint `paint`.
    pub fn painted_as(mut self, paint: Option<Arc<Paint>>) -> Self {
        self.paint = paint;
        self
    }
}

impl Palette {
    /// The own palette volume `v` is painted with, its rank among [`Palette::own`].
    pub fn own_of_volume(&self, v: &SparseVolume) -> Option<(usize, &OwnPalette)> {
        let id = v.paint.as_ref()?.colours.palette();
        self.own().iter().enumerate().find(|(_, o)| o.id == id).map(|(k, o)| (k, o.as_ref()))
    }

    /// What cell `c` of volume `v` shows: its paint where it has one, else its entry's look. `None`: no matter there.
    pub fn look_at(&self, v: &SparseVolume, c: IVec3) -> Option<&Look> {
        let m = v.get(c.x, c.y, c.z);
        if m == 0 {
            return None;
        }
        if let (Some((_, own)), Some(p)) = (self.own_of_volume(v), &v.paint) {
            match own.colour(p.colours.colour(c + p.at)).filter(|e| e.matter == m).map(|e| &e.look) {
                Some(OwnLook::Own(l)) => return Some(l),
                Some(OwnLook::World(l)) => return self.look(*l),
                None => {}
            }
        }
        self.look(self.look_of(m))
    }

    /// The colour of matter `m` painted with `paint`, taken as a whole (its dust): its entry's, or the mean of the colours painted on it.
    pub fn colour_of(&self, paint: Option<&Paint>, m: u8) -> Option<[f64; 3]> {
        let mut sum = ([0.0; 3], 0.0);
        let own = paint.and_then(|p| self.own_of(p.colours.palette()));
        for e in own.iter().flat_map(|o| &o.entries).filter(|e| e.matter == m) {
            let look = match &e.look {
                OwnLook::Own(l) => Some(l),
                OwnLook::World(l) => self.look(*l),
            };
            for (s, c) in sum.0.iter_mut().zip(look?.color) {
                *s += c;
            }
            sum.1 += 1.0;
        }
        if sum.1 > 0.0 { Some(sum.0.map(|s| s / sum.1)) } else { self.look(self.look_of(m)).map(|l| l.color) }
    }
}

/// Volume `v` as a picture has it, its colours in its cells, and the rank of its palette; `None` when it is not painted: as it is.
pub fn painted(v: &SparseVolume, world: &Palette) -> Option<(usize, SparseVolume)> {
    let (rank, own) = world.own_of_volume(v)?;
    let paint = v.paint.as_ref()?;
    let kept = own.kept(world);
    let mut matters = [0u8; 256];
    for (k, e) in own.entries.iter().enumerate() {
        matters[k + 1] = e.matter;
    }
    // (the same cells full: only what they show is written)
    let mut out = SparseVolume::new(v.dims);
    (out.counts, out.solid_count, out.revision) = (v.counts.clone(), v.solid_count, v.revision);
    let mut colours = Box::new([0u8; BRICK_CELLS]);
    let mut paint_brick = |key: BrickKey, cells: &mut [u8; BRICK_CELLS]| {
        let [x, y, z] = key.coords();
        paint.colours.colours(paint.at + IVec3::new(x as i32, y as i32, z as i32) * 16, &mut colours);
        for (m, &c) in cells.iter_mut().zip(colours.iter()) {
            *m = if c != 0 && matters[c as usize] == *m && *m != 0 { OwnPalette::cell(c) } else { kept[*m as usize] };
        }
    };
    for (&key, b) in &v.bricks {
        let mut cells = b.cells.clone();
        paint_brick(key, &mut cells);
        out.bricks.insert(key, Brick::from_box(cells));
    }
    for (&key, &m) in v.uniform.iter().filter(|u| *u.1 != 0) {
        let mut cells = Box::new([m; BRICK_CELLS]);
        paint_brick(key, &mut cells);
        match uniform_material_of(&cells) {
            Some(u) => {
                out.uniform.insert(key, u);
            }
            None => {
                out.bricks.insert(key, Brick::from_box(cells));
            }
        }
    }
    Some((rank, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materials::BUILT_IN;
    use crate::palette::{LookDraft, LookSpec, MaterialRef, PaletteError, PaletteState};

    /// Colours by place: 1 or 2, by steps of three cells, none past x = 20.
    struct Steps;
    impl PaintColours for Steps {
        fn palette(&self) -> &str {
            "steps"
        }
        fn part(&self) -> Option<usize> {
            None
        }
        fn colour(&self, c: IVec3) -> u8 {
            if c.min_element() < 0 || c.x >= 20 { 0 } else { (c.x / 3 % 2) as u8 + 1 }
        }
        fn colours(&self, lo: IVec3, out: &mut [u8; BRICK_CELLS]) {
            for (i, o) in out.iter_mut().enumerate() {
                let i = i as i32;
                *o = self.colour(lo + IVec3::new(i & 15, i >> 4 & 15, i >> 8));
            }
        }
    }

    fn red() -> LookDraft {
        LookDraft { color: [0.9, 0.0, 0.0], opacity: Some(0.5), ..Default::default() }
    }

    /// A palette filled to its last entry but one, then an own one of two colours, on cloth and on entry 250.
    fn full() -> (Palette, u8, u8) {
        let mut p = Palette::new();
        for k in p.len()..255 {
            p.define_paint(MaterialRef::Id("stone"), LookSpec::Inline(LookDraft::color([0.001 * k as f64, 0.5, 0.5])), Some(&format!("s-{k}"))).unwrap();
        }
        let cloth = p.material_index("cloth").unwrap();
        let first = p.own_entry("steps-c0", MaterialRef::Id("cloth"), LookSpec::Inline(red())).unwrap();
        let second = OwnEntry { id: "steps-c1".into(), ..p.entry_as_own(250) };
        p.put_own(OwnPalette { id: "steps".into(), entries: vec![first, second] }).unwrap();
        (p, cloth, 250)
    }

    #[test]
    fn an_own_palette_takes_nothing_of_the_worlds_and_answers_for_its_names() {
        let (p, cloth, _) = full();
        assert_eq!((p.len(), p.looks().len()), (255, 255));
        // (its colours' names: the entry they are painted on, always one of the world's)
        assert_eq!(p.material_index("steps-c0").unwrap(), cloth);
        assert_eq!(p.material_index("steps:steps-c1").unwrap(), 250);
        assert!(p.material_index("other:steps-c1").is_err());
        assert_eq!(p.own_most(), 256 - BUILT_IN);
        // (the state a server sends, a save keeps: without own palettes what it was)
        let text = serde_json::to_string(&p.state()).unwrap();
        let mut q = Palette::new();
        q.apply_state(&serde_json::from_str::<PaletteState>(&text).unwrap()).unwrap();
        assert_eq!(q.own(), p.own());
        assert!(!serde_json::to_string(&Palette::new().state()).unwrap().contains("own"));
        // (defined again as it is, known; otherwise, refused; too many, or on air, refused)
        let mut q = p.clone();
        assert_eq!(q.put_own(OwnPalette::clone(&p.own()[0])).unwrap(), 0);
        let mut other = OwnPalette::clone(&p.own()[0]);
        other.entries.pop();
        assert_eq!(q.put_own(other.clone()), Err(PaletteError::OwnConflict("steps".into())));
        other.id = "many".into();
        other.entries = vec![other.entries[0].clone(); 256 - BUILT_IN + 1];
        assert!(matches!(q.put_own(other), Err(PaletteError::OwnFull { .. })));
        assert_eq!(q.own_entry("a", MaterialRef::Index(0), LookSpec::Inline(red())).map(|e| e.matter), Ok(0));
        let air = q.own_entry("a", MaterialRef::Index(0), LookSpec::Inline(red())).unwrap();
        assert_eq!(q.put_own(OwnPalette { id: "air".into(), entries: vec![air] }), Err(PaletteError::PaintOnAir));
    }

    #[test]
    fn a_picture_has_the_colours_and_the_world_its_entries() {
        let (p, cloth, other) = full();
        let snow = p.material_index("snow").unwrap();
        let mut v = SparseVolume::new(IVec3::new(40, 20, 16)).painted_as(Some(Arc::new(Paint { colours: Arc::new(Steps), at: IVec3::ZERO })));
        for c in (0..40 * 20 * 16).map(|i| IVec3::new(i % 40, i / 40 % 20, i / 800)) {
            v.set(c.x, c.y, c.z, if c.x / 3 % 2 == 0 { cloth } else { other });
        }
        // (laid on it since: no colour of the model's, and one whose index the colours take in a picture)
        v.set(0, 0, 0, snow);
        v.set(1, 0, 0, 254);
        v.set(3, 0, 0, cloth);
        let (rank, drawn) = painted(&v, &p).unwrap();
        assert_eq!((rank, drawn.solid_count, drawn.paint.is_none()), (0, v.solid_count, true));
        assert_eq!(drawn.get(2, 0, 0), 255, "the first colour");
        assert_eq!(drawn.get(3, 1, 0), 254, "the second");
        assert_eq!(drawn.get(0, 0, 0), snow);
        assert_eq!(drawn.get(1, 0, 0), p.material_index("stone").unwrap(), "its matter's look: entry 254 is a colour's place here");
        assert_eq!(drawn.get(3, 0, 0), cloth, "cloth laid where the model is of another matter");
        assert_eq!(drawn.get(25, 0, 0), cloth, "past the model");
        v.each(|x, y, z, _| {
            let own = p.own()[0].of_cell(drawn.get(x, y, z));
            let shown = p.look_at(&v, IVec3::new(x, y, z)).unwrap();
            match own.map(|e| &e.look) {
                Some(OwnLook::Own(l)) => assert_eq!(l, shown),
                Some(OwnLook::World(l)) => assert_eq!(p.look(*l).unwrap(), shown),
                None => assert!(x >= 20 || (y, z) == (0, 0)),
            }
        });
        assert_eq!(p.look_at(&v, IVec3::new(2, 3, 3)).unwrap().color, [0.9, 0.0, 0.0]);

        // A piece from cell (5, 7, 3) on: painted as it was there.
        let lo = IVec3::new(5, 7, 3);
        let mut piece = SparseVolume::new(IVec3::new(18, 9, 9)).painted_as(v.paint_from(lo));
        piece.paint = piece.paint_from(IVec3::ZERO);
        for c in (0..18 * 9 * 9).map(|i| IVec3::new(i % 18, i / 18 % 9, i / 162)) {
            piece.set(c.x, c.y, c.z, v.get(c.x + 5, c.y + 7, c.z + 3));
        }
        let (_, drawn_piece) = painted(&piece, &p).unwrap();
        piece.each(|x, y, z, _| assert_eq!(drawn_piece.get(x, y, z), drawn.get(x + 5, y + 7, z + 3)));

        // Its dust: the colours painted on that matter; unpainted, or of no palette known, as it is.
        assert_eq!(p.colour_of(v.paint.as_deref(), cloth), Some([0.9, 0.0, 0.0]));
        assert_eq!(p.colour_of(None, cloth), p.look(p.look_of(cloth)).map(|l| l.color));
        v.paint = None;
        assert!(painted(&v, &p).is_none());
    }
}
