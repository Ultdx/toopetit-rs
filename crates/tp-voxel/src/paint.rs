//! A palette of a model's own ([`OwnPalette`]) and the paint of the volumes made of it ([`Paint`]): how a world whose cells are bytes shows
//! more matters than its palette holds (`docs/architecture/palette.md`).
//!
//! **In the world** a cell of a model's own colour is the entry it is painted on (`cloth`, `plastic`): always right in the world's palette, for
//! the physics, for who reads a cell, on the ground where it falls. The volume carries its paint: where its colours are read, and which of
//! them its corner is. **In the picture** ([`painted`]) the colours stand in the cells, at the bytes [`OwnPalette::cells`] gives them: any other
//! is the world's entry of that index (snow on a shoulder, ash; the built-in water, mirror and light keep theirs in every object).
//!
//! Those bytes are chosen so that a ray of light, which only asks whether it goes through a cell and whether it glows, asks the world's table
//! for every object alike: a colour takes the place of an entry that does as it does. That test is made at each cell a ray meets; one more
//! there, for who has a palette of its own, cost every scene 2 to 3 % of its image.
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

impl Look {
    /// What a ray of light asks of an entry of this look on matter `matter`: 1 it goes through it, 2 it glows.
    pub fn light(&self, matter: &str) -> u32 {
        let clear = self.opacity.unwrap_or(1.0) < 1.0 && matter != "water";
        u32::from(clear) | u32::from(self.emission.is_some_and(|e| e.iter().any(|&v| v > 0.0))) << 1
    }
}

/// The last bytes, where the world has no entry: in a picture, the colours light goes through, and those that glow. A model has as many of
/// each that light knows for what they are; those after cast a shadow.
const CLEAR: std::ops::RangeInclusive<usize> = 252..=255;
const GLOWING: std::ops::RangeInclusive<usize> = 248..=251;
/// The free bytes over the world's entries left to those it may still take (a vehicle's of another scene).
const ROOM: usize = 32;

/// A model's own palette: its colours in their order (colour `c`, from 1, is `entries[c - 1]`). It takes no entry and no look of the world's.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OwnPalette {
    /// Its model's id.
    pub id: String,
    pub entries: Vec<OwnEntry>,
    /// The cell a picture has for each of them, given when a [`Palette`] takes it and kept as that one grows.
    #[serde(default)]
    pub cells: Vec<u8>,
}

impl OwnPalette {
    pub fn new(id: impl Into<String>, entries: Vec<OwnEntry>) -> Self {
        Self { id: id.into(), entries, cells: Vec::new() }
    }

    pub const REGION_PREFIX: &'static str = "region:";

    pub fn is_region(&self) -> bool {
        self.id.starts_with(Self::REGION_PREFIX)
    }

    /// Colour `c` (from 1).
    pub fn colour(&self, c: u8) -> Option<&OwnEntry> {
        self.entries.get(usize::from(c).checked_sub(1)?)
    }

    /// The cell a picture has for colour `c` (0: none).
    pub fn cell(&self, c: u8) -> u8 {
        usize::from(c).checked_sub(1).and_then(|k| self.cells.get(k)).copied().unwrap_or(0)
    }

    /// The colour each cell of a picture is of, `None` for an entry of the world's.
    pub fn by_cell(&self) -> [Option<&OwnEntry>; 256] {
        let mut out = [None; 256];
        for (&c, e) in self.cells.iter().zip(&self.entries) {
            out[usize::from(c)] = Some(e);
        }
        out
    }

    /// What shows where a world's cell is the entry of each index, unpainted: itself, or its matter where a colour takes its place.
    fn kept(&self, world: &Palette) -> [u8; 256] {
        let mut out: [u8; 256] = std::array::from_fn(|m| m as u8);
        for &c in &self.cells {
            out[usize::from(c)] = world.matter_of(c);
        }
        out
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
    /// What a ray of light does at cell `m` of any picture ([`Look::light`]): the table's word the shaders ask.
    pub fn light_of(&self, m: u8) -> u32 {
        match self.material(m) {
            Some(e) => self.light(e.look, e.matter),
            None if self.own().is_empty() => 0,
            None => u32::from(CLEAR.contains(&usize::from(m))) | u32::from(GLOWING.contains(&usize::from(m))) << 1,
        }
    }

    fn light(&self, look: u8, matter: u8) -> u32 {
        self.look(look).map_or(0, |l| l.light(self.material(matter).map_or("", |m| m.id.as_str())))
    }

    /// The cells of a picture for `entries`, each where light does as at that colour: of the bytes no entry has, from the last one, a little
    /// over the world's entries (which grow); else in the place of an entry that does as it does, from the last one, never a matter's.
    pub(crate) fn cells_for(&self, entries: &[OwnEntry]) -> Vec<u8> {
        let len = self.len();
        let light: Vec<u32> = (0..=255u8)
            .map(|m| if usize::from(m) < len { self.light_of(m) } else { u32::from(CLEAR.contains(&usize::from(m))) | u32::from(GLOWING.contains(&usize::from(m))) << 1 })
            .collect();
        let free = ((len + ROOM).min(256)..256).rev();
        // A live terrain material can sit between paints. Only actual matter rows are unavailable.
        let paints = (crate::materials::BUILT_IN..len).rev().filter(|&i| self.materials()[i].matter as usize != i);
        let order: Vec<usize> = free.chain(paints).chain((len..(len + ROOM).min(256)).rev()).collect();
        let mut taken = [false; 256];
        entries
            .iter()
            .map(|e| {
                let does = match &e.look {
                    OwnLook::Own(l) => l.light(self.material(self.matter_of(e.matter)).map_or("", |m| m.id.as_str())),
                    OwnLook::World(l) => self.light(*l, self.matter_of(e.matter)),
                };
                // (one that glows and is clear: light goes through it)
                let does = if does & 1 != 0 { 1 } else { does };
                let find = |does: Option<u32>| order.iter().copied().find(|&m| !taken[m] && does.is_none_or(|d| light[m] == d));
                let m = find(Some(does)).or_else(|| find(Some(0))).or_else(|| find(None)).unwrap_or(0);
                taken[m] = true;
                m as u8
            })
            .collect()
    }

    /// The own palette volume `v` is painted with, its rank among [`Palette::own`].
    pub fn own_of_volume(&self, v: &SparseVolume) -> Option<(usize, &OwnPalette)> {
        let id = v.paint.as_ref()?.colours.palette();
        self.own().iter().enumerate().find(|(_, o)| o.id == id).map(|(k, o)| (k, o.as_ref()))
    }

    /// Whether a non-air world entry can be shown exactly on a volume, or on all terrain regions for `None`.
    /// Check once per target and colour. Zero is a cutout, never a tint.
    pub fn can_tint(&self, volume: Option<&SparseVolume>, tint: u8) -> bool {
        self.tint_entry(volume, tint).is_some()
    }

    /// Resolve a visual override without taking a local colour's place. An occupied row can only be
    /// substituted by a free world row with identical matter and appearance, including light response.
    pub fn tint_entry(&self, volume: Option<&SparseVolume>, tint: u8) -> Option<u8> {
        if tint == 0 {
            return None;
        }
        let source = self.material(tint)?;
        let model = match volume.and_then(|v| v.paint.as_deref()) {
            Some(p) => Some(self.own_of(p.colours.palette())?),
            None => None,
        };
        let free = |cell: u8| match volume {
            Some(_) => !model.is_some_and(|o| o.cells.contains(&cell)),
            None => !self.own().iter().any(|o| o.is_region() && o.cells.contains(&cell)),
        };
        if free(tint) {
            return Some(tint);
        }
        let look = self.look(source.look)?;
        self.materials().iter().enumerate().skip(1).find_map(|(i, m)| {
            (m.matter == source.matter && free(i as u8)
                && (m.look == source.look || self.look(m.look)?.same_appearance(look))).then_some(i as u8)
        })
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
            *m = if c != 0 && matters[c as usize] == *m && *m != 0 { own.cell(c) } else { kept[*m as usize] };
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
        p.put_own(OwnPalette::new("steps", vec![first, second])).unwrap();
        (p, cloth, 250)
    }

    #[test]
    fn restoring_reserved_paint_handles_both_matter_orders_and_rejects_bad_targets() {
        for pinned in [254, 255] {
            let mut p = Palette::new();
            let base = p.world_entry("stone").unwrap();
            while p.len() < pinned {
                p.reserve_terrain_gap(base).unwrap();
            }
            p.define_paint(MaterialRef::Index(base), LookSpec::Index(2), Some("cap")).unwrap();
            let mut receiver = p.clone();
            let matter = p.define_terrain_material(crate::MaterialDraft {
                id: "marl".into(), base: Some("stone".into()), color: Some([0.63, 0.48, 0.33]),
                density: Some(1730.0), ..Default::default()
            }).unwrap();
            let paint = p.define_terrain_paint(MaterialRef::Index(matter), LookSpec::Index(1), "ochre").unwrap();
            assert_eq!(matter > paint, pinned == 254);
            for target in [0, paint, pinned as u8] {
                let mut bad = p.state();
                bad.entries.iter_mut().find(|e| e.0 == paint as usize).unwrap().2 = target;
                let before = (receiver.state(), receiver.version());
                assert!(receiver.apply_state(&bad).is_err());
                assert_eq!((receiver.state(), receiver.version()), before);
            }
            receiver.apply_state(&p.state()).unwrap();
            assert_eq!(receiver.state(), p.state());
            assert_eq!(receiver.matter_of(paint), matter);
            assert_eq!(receiver.material(paint).unwrap().density, 1730.0);
        }
    }

    #[test]
    fn resetting_same_size_tables_releases_only_later_terrain_rows() {
        let mut p = Palette::new();
        let base = p.world_entry("stone").unwrap();
        while p.len() < 256 {
            p.reserve_terrain_gap(base).unwrap();
        }
        let empty = (p.mark(), p.state());
        let add = |p: &mut Palette, id| p.define_terrain_paint(MaterialRef::Index(base), LookSpec::Index(2), id).unwrap();
        add(&mut p, "first");
        let first = (p.mark(), p.state());
        let slot = add(&mut p, "second");
        assert_eq!((p.len(), p.looks().len()), (first.0.entries, first.0.looks));
        p.reset(first.0);
        assert_eq!(p.state(), first.1);
        assert_eq!(add(&mut p, "replacement"), slot);
        p.reset(empty.0);
        assert_eq!(p.state(), empty.1);
    }

    #[test]
    fn only_reserved_unowned_rows_can_be_filled_at_capacity() {
        let mut p = Palette::new();
        let base = p.world_entry("stone").unwrap();
        let name = format!("gap~{}", p.len());
        let ordinary = p.define_paint(MaterialRef::Index(base), LookSpec::Index(2), Some(&name)).unwrap();
        let occupied = p.reserve_terrain_gap(base).unwrap();
        let free = p.reserve_terrain_gap(base).unwrap();
        let mut owner = OwnPalette::new("plate", vec![p.entry_as_own(base)]);
        owner.cells = vec![occupied];
        p.put_own(owner).unwrap();
        for row in p.len()..256 {
            p.define_paint(MaterialRef::Index(base), LookSpec::Index(1), Some(&format!("row-{row}"))).unwrap();
        }
        let mut receiver = p.clone();
        let add = |p: &mut Palette| p.define_terrain_paint(MaterialRef::Index(base), LookSpec::Inline(red()), "stripe");
        assert_eq!(add(&mut p).unwrap(), free);
        assert_eq!(add(&mut p).unwrap(), free);
        assert_eq!(p.world_entry(&name), Some(ordinary));
        assert_eq!(p.own()[0].cells, [occupied]);
        assert_eq!(p.light_of(free), 1);
        let mut bad = p.state();
        bad.entries.last_mut().unwrap().1 = "collision".to_owned();
        let original = receiver.state();
        assert!(receiver.apply_state(&bad).is_err());
        assert_eq!(receiver.state(), original);
        receiver.apply_state(&p.state()).unwrap();
        assert_eq!(receiver.state(), p.state());
        let before = (p.state(), p.version());
        let extra = LookSpec::Inline(LookDraft::color([0.11, 0.21, 0.31]));
        assert_eq!(p.define_terrain_paint(MaterialRef::Index(base), extra, "extra"), Err(PaletteError::PaletteFull));
        assert_eq!((p.state(), p.version()), before);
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
        assert_eq!(q.put_own(OwnPalette::new("air", vec![air])), Err(PaletteError::PaintOnAir));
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
        let cells = p.own()[0].cells.clone();
        v.set(1, 0, 0, cells[1]);
        v.set(3, 0, 0, cloth);
        let (rank, drawn) = painted(&v, &p).unwrap();
        assert_eq!((rank, drawn.solid_count, drawn.paint.is_none()), (0, v.solid_count, true));
        assert_eq!(drawn.get(2, 0, 0), cells[0], "the first colour");
        assert_eq!(drawn.get(3, 1, 0), cells[1], "the second");
        assert_eq!(drawn.get(0, 0, 0), snow);
        assert_eq!(drawn.get(1, 0, 0), p.material_index("stone").unwrap(), "its matter's look: that entry's place is a colour's here");
        assert_eq!(drawn.get(3, 0, 0), cloth, "cloth laid where the model is of another matter");
        assert_eq!(drawn.get(25, 0, 0), cloth, "past the model");
        v.each(|x, y, z, _| {
            let own = p.own()[0].by_cell()[usize::from(drawn.get(x, y, z))];
            let shown = p.look_at(&v, IVec3::new(x, y, z)).unwrap();
            match own.map(|e| &e.look) {
                Some(OwnLook::Own(l)) => assert_eq!(l, shown),
                Some(OwnLook::World(l)) => assert_eq!(p.look(*l).unwrap(), shown),
                None => assert!(x >= 20 || (y, z) == (0, 0)),
            }
        });
        assert_eq!(p.look_at(&v, IVec3::new(2, 3, 3)).unwrap().color, [0.9, 0.0, 0.0]);

        // (its clear colour where light goes through, its other where it does not; nothing of the world's table changed for them)
        assert_eq!((p.light_of(cells[0]), p.light_of(cells[1])), (1, 0));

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

    #[test]
    fn imported_rows_must_be_complete_distinct_and_stable() {
        let mut p = Palette::new();
        let colours = vec![p.entry_as_own(1), p.entry_as_own(2)];
        for bad in [vec![0, 40], vec![40, 40], vec![40], vec![40, 41, 42], vec![1, 42]] {
            let mut model = OwnPalette::new("sample", colours.clone());
            model.cells = bad;
            assert!(p.put_own(model).is_err());
            assert!(p.own().is_empty());
        }
        let mut repeated = p.clone();
        let same = vec![colours[0].clone(), colours[1].clone(), colours[0].clone()];
        repeated.put_own(OwnPalette::new("repeat", same.clone())).unwrap();
        let names = same.iter().map(|e| e.id.clone()).collect::<Vec<_>>();
        let rows = repeated.model_entries("repeat", &names).unwrap();
        assert_eq!(&rows[1..4], &[1, 2, 1]);
        assert_ne!(repeated.own()[0].cell(1), repeated.own()[0].cell(3));
        let mut conflict = same;
        conflict[2].matter = 2;
        assert!(p.put_own(OwnPalette::new("repeat", conflict)).is_err());
        let mut model = OwnPalette::new("sample", colours);
        model.cells = vec![100, 101];
        assert_eq!(p.put_own(model.clone()).unwrap(), 0);
        model.cells.reverse();
        assert!(p.put_own(model).is_err());
        assert_eq!(p.own()[0].cells, [100, 101]);
        let mut no_map = p.state();
        no_map.own[0].cells.clear();
        p.apply_state(&no_map).unwrap();
        assert_eq!(p.own()[0].cells, [100, 101]);
    }

    #[test]
    fn a_bad_palette_tail_never_installs_a_prefix() {
        let mut p = Palette::new();
        p.define_paint(MaterialRef::Id("stone"), LookSpec::Inline(red()), Some("red-finish")).unwrap();
        p.put_own(OwnPalette::new("sample", vec![p.entry_as_own(1)])).unwrap();
        let valid = p.state();
        for change in 0..7 {
            let mut bad = valid.clone();
            match change {
                0 => bad.looks[0].1.color[0] = 0.123,
                1 => bad.entries[0].2 = 1,
                2 => bad.entries[0].3 = 1,
                3 => bad.own[0].cells[0] = 0,
                4 => bad.own.push(bad.own[0].clone()),
                5 => bad.entries.push(bad.entries[0].clone()),
                _ => bad.looks.push(bad.looks[0].clone()),
            }
            let mut dst = if change < 3 { p.clone() } else { Palette::new() };
            let (before, rev) = (dst.state(), dst.version());
            assert!(dst.apply_state(&bad).is_err(), "change {change}");
            assert_eq!(dst.state(), before);
            assert_eq!(dst.version(), rev);
        }
    }

    #[test]
    fn growth_never_changes_the_light_of_a_private_row() {
        let mut p = Palette::new();
        let mut model = OwnPalette::new("coat", vec![p.entry_as_own(1)]);
        let row = p.len() as u8;
        model.cells = vec![row];
        p.put_own(model).unwrap();
        let before = p.state();
        assert!(p.define_paint(MaterialRef::Id("stone"), LookSpec::Inline(red()), Some("clear")).is_err());
        assert_eq!(p.state(), before);
        assert_eq!(p.define_paint(MaterialRef::Id("stone"), LookSpec::Index(1), Some("plain")).unwrap(), row);
        assert_eq!(p.light_of(row), 0);
    }

    #[test]
    fn tints_need_an_exact_unoccupied_world_entry() {
        let (p, _, _) = full();
        let v = SparseVolume::new(IVec3::ONE).painted_as(Some(Arc::new(Paint { colours: Arc::new(Steps), at: IVec3::ZERO })));
        assert!(p.world_entry("steps-c0").is_none());
        assert!(p.world_entry("steps:steps-c0").is_none());
        assert_eq!(p.world_entry("s-254"), Some(254));
        assert!(p.can_tint(None, 254));
        assert!(!p.can_tint(Some(&v), 254));
        assert!(!p.can_tint(None, 0));
        assert!(!p.can_tint(None, 255));
    }

    #[test]
    fn each_colour_takes_a_place_where_light_does_as_at_it() {
        let glass = || LookDraft { color: [0.5; 3], opacity: Some(0.4), ..Default::default() };
        let lamp = || LookDraft { color: [0.5; 3], emission: Some([1.0, 0.8, 0.2]), ..Default::default() };
        let of = |p: &Palette| {
            let one = |k: usize, l: LookDraft| p.own_entry(&format!("c{k}"), MaterialRef::Id("plastic"), LookSpec::Inline(l)).unwrap();
            (0..30).map(|k| one(k, match k { 3 | 9 | 10 => glass(), 4 | 5 => lamp(), _ => LookDraft::color([0.03 * k as f64; 3]) })).collect::<Vec<_>>()
        };
        for n in [0, 60, 200, 218] {
            // (a scene of n entries, its last ones a glass, a lamp and plain ones in turn: what would show through a character)
            let mut p = Palette::new();
            for k in 0..n {
                let mut look = if k % 3 == 0 { glass() } else if k % 3 == 1 { lamp() } else { LookDraft::default() };
                look.color = [0.004 * k as f64, 0.1, 0.9];
                p.define_paint(MaterialRef::Id("stone"), LookSpec::Inline(look), Some(&format!("s-{k}"))).unwrap();
            }
            let entries = of(&p);
            p.put_own(OwnPalette::new("who", entries)).unwrap();
            let own = p.own()[0].clone();
            let mut seen = own.cells.clone();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), 30, "{n}: each its own");
            assert!(seen[0] >= BUILT_IN as u8, "{n}: never a matter's");
            for (k, &c) in own.cells.iter().enumerate() {
                let want = match k { 3 | 9 | 10 => 1, 4 | 5 => 2, _ => 0 };
                assert_eq!(p.light_of(c), want, "{n} entries, colour {k} at {c}");
            }
            // (more entries taken since, a vehicle's: the places kept, and what light does there)
            let more = p.len().min(250)..250.min(p.len() + 20);
            for k in more {
                p.define_paint(MaterialRef::Id("stone"), LookSpec::Inline(LookDraft { color: [0.001 * k as f64, 0.7, 0.2], ..glass() }), Some(&format!("v-{k}"))).unwrap();
            }
            assert_eq!(p.own()[0], own);
            if n != 218 {
                assert!(own.cells.iter().enumerate().all(|(k, &c)| (p.light_of(c) == 1) == matches!(k, 3 | 9 | 10)), "{n}, grown");
            }
        }
    }
}
