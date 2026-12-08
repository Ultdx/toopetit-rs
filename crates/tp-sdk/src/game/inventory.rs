//! Player inventory, item catalog, and 9-slot hotbar (`demo-game-toopetitcraft`'s `items.ts` & `inventory.ts`):
//! pure OS-agnostic, zero-GUI data so games and servers share the exact same item definitions and slot rules.

use super::held::HeldKind;
use super::tools::{BLAST_RADIUS, DIG_RADIUS, Tool};
use super::torches::TorchLook;

/// Number of quick-access hotbar slots (`1..=9`).
pub const HOTBAR_SLOTS: usize = 9;

/// Standard building materials available in the block catalog (English IDs matching the engine palette).
pub const BUILD_MATERIALS: &[(&str, &str, [u8; 3])] = &[
    ("stone", "Stone", [132, 132, 136]),
    ("wood", "Wood", [148, 102, 62]),
    ("brick", "Brick", [168, 76, 58]),
    ("concrete", "Concrete", [166, 166, 162]),
    ("limestone", "Limestone", [204, 194, 168]),
    ("glass", "Glass", [146, 206, 224]),
    ("sand", "Sand", [214, 194, 138]),
    ("soil", "Soil", [112, 82, 54]),
    ("grass", "Grass", [88, 152, 72]),
    ("snow", "Snow", [234, 240, 248]),
    ("steel", "Steel", [110, 118, 128]),
];

/// Category of an item in the catalog / inventory UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItemCategory {
    Tool,
    Weapon,
    Block,
}

/// One item stored in a hotbar or catalog slot.
#[derive(Debug, Clone, PartialEq)]
pub struct InventorySlot {
    /// Stable identifier (e.g. `"pickaxe"`, `"rifle"`, `"block:stone"`).
    pub id: String,
    /// Short display name for HUD and inventory grid.
    pub name: String,
    /// Compact 2–5 character badge shown on hotbar cards.
    pub badge: String,
    pub category: ItemCategory,
    /// Underlying engine tool executed when left-clicking.
    pub tool: Tool,
    /// Held 3D voxel model carried in the character's right hand (or 1st-person view).
    pub held: HeldKind,
    /// Optional building material ID (used by `HeldKind::Block` and `Tool::Build`).
    pub material: Option<String>,
    /// Representative sRGB swatch color for UI tiles.
    pub swatch: [u8; 3],
}

impl InventorySlot {
    pub fn pickaxe(radius: f64) -> Self {
        Self {
            id: "pickaxe".into(),
            name: "Pickaxe".into(),
            badge: "PICK".into(),
            category: ItemCategory::Tool,
            tool: Tool::Dig { radius: DIG_RADIUS.clamp(radius) },
            held: HeldKind::Pickaxe,
            material: None,
            swatch: [152, 160, 172],
        }
    }

    pub fn shovel(radius: f64) -> Self {
        Self {
            id: "shovel".into(),
            name: "Shovel".into(),
            badge: "SHVL".into(),
            category: ItemCategory::Tool,
            tool: Tool::Dig { radius: DIG_RADIUS.clamp(radius) },
            held: HeldKind::Shovel,
            material: None,
            swatch: [176, 146, 98],
        }
    }

    pub fn axe() -> Self {
        Self {
            id: "axe".into(),
            name: "Axe".into(),
            badge: "AXE".into(),
            category: ItemCategory::Tool,
            tool: Tool::Slice,
            held: HeldKind::Axe,
            material: None,
            swatch: [168, 134, 96],
        }
    }

    pub fn rifle() -> Self {
        Self {
            id: "rifle".into(),
            name: "Rifle".into(),
            badge: "GUN".into(),
            category: ItemCategory::Weapon,
            tool: Tool::Shoot { radius: 0.10, energy: 4.5, impulse: 35.0 },
            held: HeldKind::Rifle,
            material: None,
            swatch: [88, 94, 102],
        }
    }

    pub fn grenade(radius: f64) -> Self {
        Self {
            id: "grenade".into(),
            name: "Grenade".into(),
            badge: "EXP".into(),
            category: ItemCategory::Weapon,
            tool: Tool::Explode { radius: BLAST_RADIUS.clamp(radius), force: 1600.0 },
            held: HeldKind::Grenade,
            material: None,
            swatch: [96, 148, 84],
        }
    }

    pub fn flamethrower() -> Self {
        Self {
            id: "flamethrower".into(),
            name: "Flamethrower".into(),
            badge: "FIRE".into(),
            category: ItemCategory::Weapon,
            tool: Tool::Ignite { radius: 0.55 },
            held: HeldKind::Flamethrower,
            material: None,
            swatch: [212, 92, 46],
        }
    }

    pub fn water_hose() -> Self {
        Self {
            id: "water-hose".into(),
            name: "Water Hose".into(),
            badge: "H2O".into(),
            category: ItemCategory::Tool,
            tool: Tool::Water { litres: 600.0 },
            held: HeldKind::WaterHose,
            material: None,
            swatch: [74, 148, 212],
        }
    }

    pub fn torch(look: TorchLook) -> Self {
        Self {
            id: "torch".into(),
            name: "Torch".into(),
            badge: "TORCH".into(),
            category: ItemCategory::Tool,
            tool: Tool::Torch(look),
            held: HeldKind::Torch,
            material: None,
            swatch: [238, 168, 66],
        }
    }

    pub fn block(material: &str, label: &str, swatch: [u8; 3]) -> Self {
        Self {
            id: format!("block:{material}"),
            name: format!("{label} Block"),
            badge: "BLK".into(),
            category: ItemCategory::Block,
            tool: Tool::Build { material: material.into(), radius: 0.2 },
            held: HeldKind::Block,
            material: Some(material.into()),
            swatch,
        }
    }

    /// Short size or material subtitle shown beneath the slot name.
    pub fn subtitle(&self) -> String {
        match &self.tool {
            Tool::Dig { radius } | Tool::Explode { radius, .. } => format!("{radius:.2} m"),
            Tool::Build { material, .. } => material.clone(),
            Tool::Torch(l) => format!("{:.0} m", l.radius_m),
            _ => String::new(),
        }
    }
}

/// Complete player inventory: a 9-slot hotbar plus the full catalog of tools, weapons, and building blocks.
#[derive(Debug, Clone)]
pub struct Inventory {
    pub hotbar: [Option<InventorySlot>; HOTBAR_SLOTS],
    pub selected: usize,
    pub catalog: Vec<InventorySlot>,
    /// Building block edge size (m) when placing into a construction.
    pub block_size_m: f64,
    /// Shared torch look settings for placed and held torches.
    pub torch_look: TorchLook,
}

impl Default for Inventory {
    fn default() -> Self {
        Self::starting()
    }
}

impl Inventory {
    /// Standard exploration-demo loadout matching the TypeScript demo's tools & blocks.
    pub fn starting() -> Self {
        let torch_look = TorchLook::default();
        let mut catalog = vec![
            InventorySlot::pickaxe(DIG_RADIUS.default),
            InventorySlot::axe(),
            InventorySlot::shovel(0.36),
            InventorySlot::rifle(),
            InventorySlot::grenade(BLAST_RADIUS.default),
            InventorySlot::flamethrower(),
            InventorySlot::water_hose(),
            InventorySlot::torch(torch_look),
        ];
        for &(id, label, swatch) in BUILD_MATERIALS {
            catalog.push(InventorySlot::block(id, label, swatch));
        }
        let hotbar = [
            Some(InventorySlot::pickaxe(DIG_RADIUS.default)),
            Some(InventorySlot::block("stone", "Stone", [132, 132, 136])),
            Some(InventorySlot::grenade(BLAST_RADIUS.default)),
            Some(InventorySlot::rifle()),
            Some(InventorySlot::axe()),
            Some(InventorySlot::flamethrower()),
            Some(InventorySlot::water_hose()),
            Some(InventorySlot::torch(torch_look)),
            Some(InventorySlot::shovel(0.36)),
        ];
        Self { hotbar, selected: 0, catalog, block_size_m: 0.20, torch_look }
    }

    /// Select hotbar slot `index` (`0..9`). Returns `true` if the active slot changed.
    pub fn select(&mut self, index: usize) -> bool {
        if index < HOTBAR_SLOTS && index != self.selected {
            self.selected = index;
            true
        } else {
            false
        }
    }

    /// Step the selected hotbar slot by `delta` (`+1` next, `-1` previous, wrapping around 9 slots).
    pub fn scroll(&mut self, delta: isize) -> usize {
        if delta != 0 {
            let n = HOTBAR_SLOTS as isize;
            self.selected = (self.selected as isize + delta).rem_euclid(n) as usize;
        }
        self.selected
    }

    /// Currently active hotbar slot.
    pub fn active(&self) -> Option<&InventorySlot> {
        self.hotbar.get(self.selected).and_then(|s| s.as_ref())
    }

    /// Mutable reference to the currently active hotbar slot.
    pub fn active_mut(&mut self) -> Option<&mut InventorySlot> {
        self.hotbar.get_mut(self.selected).and_then(|s| s.as_mut())
    }

    /// Active tool, if the selected hotbar slot is occupied.
    pub fn active_tool(&self) -> Option<&Tool> {
        self.active().map(|s| &s.tool)
    }

    /// Active held voxel model and optional material override.
    pub fn active_held(&self) -> Option<(HeldKind, Option<&str>)> {
        self.active().map(|s| (s.held, s.material.as_deref()))
    }

    /// Assign a catalog item (`catalog_index`) into hotbar slot `hotbar_index`.
    pub fn equip_from_catalog(&mut self, catalog_index: usize, hotbar_index: usize) -> bool {
        let Some(mut item) = self.catalog.get(catalog_index).cloned() else {
            return false;
        };
        if hotbar_index >= HOTBAR_SLOTS {
            return false;
        }
        if let Tool::Torch(ref mut look) = item.tool {
            *look = self.torch_look;
        }
        self.hotbar[hotbar_index] = Some(item);
        self.selected = hotbar_index;
        true
    }

    /// Swap two hotbar slots (`a` and `b`).
    pub fn swap_hotbar(&mut self, a: usize, b: usize) {
        if a < HOTBAR_SLOTS && b < HOTBAR_SLOTS && a != b {
            self.hotbar.swap(a, b);
        }
    }

    /// Scale the active tool's radius (dig or explode) by `factor`, clamped to its safe limits.
    pub fn scale_active_size(&mut self, factor: f64) -> Option<f64> {
        let slot = self.active_mut()?;
        let r = slot.tool.size()?;
        slot.tool.set_size(r * factor)
    }

    /// Apply current `torch_look` to any torch slot in the hotbar.
    pub fn sync_torch_look(&mut self) {
        for slot in self.hotbar.iter_mut().flatten() {
            if let Tool::Torch(ref mut look) = slot.tool {
                *look = self.torch_look;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starting_inventory_has_nine_tools_and_catalog_equips_blocks() {
        let mut inv = Inventory::starting();
        assert_eq!(inv.hotbar.iter().filter(|s| s.is_some()).count(), 9);
        assert_eq!(inv.active().unwrap().id, "pickaxe");
        inv.scroll(-1);
        assert_eq!(inv.selected, 8);
        assert_eq!(inv.active().unwrap().id, "shovel");
        let brick_idx = inv.catalog.iter().position(|s| s.id == "block:brick").expect("brick in catalog");
        assert!(inv.equip_from_catalog(brick_idx, 1));
        assert_eq!(inv.selected, 1);
        assert_eq!(inv.active().unwrap().material.as_deref(), Some("brick"));
        assert_eq!(inv.active_held(), Some((HeldKind::Block, Some("brick"))));
    }
}
