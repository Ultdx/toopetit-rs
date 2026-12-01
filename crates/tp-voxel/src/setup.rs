//! A game's setup (`setup.ts`, phases 37.4 and 38): what it defines on the palette before its scene, its matters (`defineMaterial`),
//! looks (`defineLook`) and paints (`definePaint`), in its own order: the palette's indices follow that order, so a setup must be the same
//! in every world a game makes (a server's, its pages', its tools': `tp-bake --setup`). A game in Rust runs its own code on the palette
//! ([`Setup::run`]); this data form is the same list, read from JSON for the tools (`serde_json::from_str::<Setup>`).

use serde::{Deserialize, Serialize};

use crate::palette::{LookDraft, LookSpec, MaterialDraft, MaterialRef, Palette, PaletteError};

/// One definition of a setup, in its order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SetupItem {
    /// `defineMaterial`: a physical matter (from a `base` when it names one).
    Material(MaterialDraft),
    /// `defineLook`: an appearance.
    Look(LookDraft),
    /// `definePaint`: an entry of a matter with a look (an inline one, or a look's id), optionally named.
    Paint {
        matter: String,
        look: PaintLook,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
}

/// A paint's look: a look's id, or one defined there.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PaintLook {
    Id(String),
    Inline(LookDraft),
}

/// A game's setup as data (`{ "items": [{ "material": {…} }, { "paint": { "matter": …, "look": … } }, …] }`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Setup {
    pub items: Vec<SetupItem>,
}

impl Setup {
    /// Its definitions made on `palette`, in their order (each its entry's index).
    pub fn run(&self, palette: &mut Palette) -> Result<Vec<u8>, PaletteError> {
        let mut out = Vec::with_capacity(self.items.len());
        for item in &self.items {
            out.push(match item {
                SetupItem::Material(m) => palette.define_material(m.clone())?,
                SetupItem::Look(l) => palette.define_look(LookSpec::Inline(l.clone()))?,
                SetupItem::Paint { matter, look, id } => {
                    let look = match look {
                        PaintLook::Id(s) => LookSpec::Id(s),
                        PaintLook::Inline(d) => LookSpec::Inline(d.clone()),
                    };
                    palette.define_paint(MaterialRef::from(matter.as_str()), look, id.as_deref())?
                }
            });
        }
        Ok(out)
    }

    /// The built-in palette with this setup made on it: the palette a game's scenes start from.
    pub fn palette(&self) -> Result<Palette, PaletteError> {
        let mut p = Palette::new();
        self.run(&mut p)?;
        Ok(p)
    }
}
