//! Core volumetric data structures for `toopetit-rs`:
//! - `16³` voxel bricks (`VOXEL = 0.01 m`, `BRICK = 16`, `CHUNK = 64`), uniform bricks, `CellList`
//! - Thread-safe recycling `BrickSlabPool` & lock-free `ColumnDirectory`
//! - `4³` sub-block occupancy masks (`u64`) and separable `3×3×3` `clear_around`
//! - Octahedral `2³`-block normals (`1024 B/brick`), `brick_normals`, `changed_blocks`
//! - RLE brick codec (`encode_brick_rle`, `decode_brick_rle`, `runs_solid`, `same_runs`)
//! - `SparseVolume`, lazy generator-backed `RegionalVolume`, `vertical_hull`
//! - `BrickTree`, majority/thin/coverage reductions, conservative `occupancy` propagation
//! - Contact box builders (`greedy_boxes`, `exact_boxes`, `chunk_shapes`, `merge_shapes`, `layer_shapes`)
//! - Owned `Palette` & all 37 built-in physical/visual materials (`0..37`)

pub mod brick;
pub mod close;
pub mod hull_foot;
pub mod islands;
pub mod materials;
pub mod normals;
pub mod paint;
pub mod palette;
pub mod regional;
pub mod rle;
pub mod setup;
pub mod shapes;
pub mod slab;
pub mod tree;
pub mod volume;

pub use brick::{
    Cells,
    BRICK, BRICK_CELLS, Brick, BrickKey, CHUNK, CellList, ChunkKey, RevisionClock, SharedBrick,
    VOXEL, VOXEL_F32, clear_around, clear_around_u64, count_solid_cells, subblock_mask,
    subblock_mask_u64, uniform_material_of,
};
pub use close::{CURVE_REACH, CurveRamp, LookCut, LookGrain, LookWear, masked_by_curve, validate_close};
pub use materials::{
    BUILT_IN, BlendMode, BurnSpec, CrumbleSpec, EntryRef, FacingRamp, FlawCracksSpec,
    FlawLeanSpec, FlawPitsSpec, FlawSettings, FlawStainsSpec, FlawWornSpec, FractureSpec,
    GranularSpec, HeightRamp, ImprintSpec, LAYER_MOST, LAYER_OCTAVES, LayerBasis, LayerMask,
    LayerNoise, LayerRefRamp, LayerScale, Look, LookLayer, LookSurface, MAX_ENTRIES, MAX_LOOKS,
    Material, ORACLE_FRICTION, Ramp, ScalarOrRange, builtin_materials_and_looks, default_friction, validate_layers,
    validate_surface,
};
pub use normals::{
    BrickBefore, NORMAL_BYTES, SURFACE_NORMAL_BYTES, brick_normals, changed_blocks, decode_normal,
    encode_normal,
};
pub use paint::{ColourVolume, OwnEntry, OwnLook, OwnPalette, Paint, PaintColours, painted};
pub use palette::{
    LookDraft, LookRef, LookSpec, MaterialDraft, MaterialRef, Palette, PaletteError, PaletteMark,
    PaletteState,
};
pub use rle::{
    RleError, decode_brick_rle, decode_brick_rle_checked, encode_brick_rle, encode_brick_vec,
    runs_matter, runs_solid, same_runs, uniform_runs,
};
pub use shapes::{
    CellBox, ChunkGeometry, GreedyBox, Shape, chunk_box_sparse, chunk_shapes, chunk_shapes_sparse,
    exact_boxes, greedy_boxes, greedy_grid, layer_shapes, merge_shapes,
};
pub use hull_foot::hull_foot;
pub use islands::{IslandReader, Islands, RegionalReader, detached_islands_limited};
pub use slab::{BrickSlabPool, ColumnDirectory, PoolStats, PooledBrick, SharedPooledBrick};
pub use tree::{
    BrickTree, COVER_FULL, GeneratedNode, HalvedGrid, KnownSummary, LevelStats, NODE_INTS,
    NodeCellsRef, NodeContent, NodeSource, PackedCells, THIN_LEVEL, THIN_SHELL, THIN_SINGLE, TREE_DETAIL,
    ThinMode, TreePart, TreeStats, cover_at, halve_brick, halve_grid, halve_volume, keeps_thin,
    majority, occupancy, pack_cover, raise_occupancy, reduce_children, reduce_cover, reduce_octant, thin_around,
    thin_at, uniform_of,
};
pub use regional::{NODE_CELLS, NODE_NONE, SampledNode, THIN_REACH, sample_node};
pub use volume::{
    EmptyGenerator, FnGenerator, GeneratorView, Regional, RegionalBrick, RegionalVolume, SparseVolume, VerticalHull,
    VoxelGenerator, VoxelReader, regional_brick, vertical_hull,
};

#[cfg(test)]
mod tests {
    use super::*;
    use rustc_hash::FxHashMap;
    use tp_math::{DVec3, IVec3};

    fn fnv1a_bytes(data: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in data {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    fn oracle_test_brick() -> [u8; BRICK_CELLS] {
        let mut brick = [0u8; BRICK_CELLS];
        let mut s = 42u32;
        let mut rnd = || -> f64 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s as f64) / 4_294_967_296.0
        };
        for z in 0..16usize {
            for y in 0..16usize {
                for x in 0..16usize {
                    let i = x + 16 * y + 256 * z;
                    let dx = x as i32 - 8;
                    let dy = y as i32 - 9;
                    let dz = z as i32 - 8;
                    if y < 4 || (dx * dx + dy * dy + dz * dz < 25) {
                        brick[i] = if y < 4 { 19 } else { 3 };
                    } else if x == 14 && z == 14 {
                        brick[i] = 1;
                    } else if rnd() < 0.05 {
                        brick[i] = 16;
                    }
                }
            }
        }
        brick
    }

    #[test]
    fn rle_roundtrip_and_helpers() {
        let mut b = Brick::new_zeroed();
        for z in 0..16 {
            for y in 0..16 {
                for x in 0..16 {
                    b.set(x, y, z, if y < 5 { 3 } else if x == z { 7 } else { 0 });
                }
            }
        }
        let enc = encode_brick_vec(&b.cells);
        assert!(same_runs(&enc, &b.cells));
        assert_eq!(runs_solid(&enc), b.count_solid());
        assert_eq!(runs_matter(&enc), None);

        let mut dec = [0u8; BRICK_CELLS];
        decode_brick_rle_checked(&enc, &mut dec).unwrap();
        assert_eq!(*b.cells, dec);

        let u = uniform_runs(19);
        assert_eq!(runs_matter(&u), Some(19));
        assert_eq!(runs_solid(&u), 4096);
    }

    #[test]
    fn occupancy_mask_and_clear_around() {
        let mut b = Brick::new_zeroed();
        assert_eq!(b.occupancy_mask_4x4x4(), 0);
        assert_eq!(clear_around_u64(0), u64::MAX);
        b.set(0, 0, 0, 1);
        b.set(15, 15, 15, 2);
        b.set(4, 8, 12, 5);
        let expected = (1u64 << 0) | (1u64 << 63) | (1u64 << (1 + 4 * 2 + 16 * 3));
        assert_eq!(b.occupancy_mask_4x4x4(), expected);

        // Single occupied corner (0,0,0) dilates to 2×2×2 sub-blocks [0..2]^3 = 8 bits cleared from clear_around.
        let c0 = clear_around_u64(1u64 << 0);
        assert_eq!(c0.count_ones(), 64 - 8);
    }

    #[test]
    fn octahedral_normal_roundtrip() {
        for v in [
            [0.0_f32, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.57735, 0.57735, 0.57735],
            [-0.4, -0.7, 0.5916],
        ] {
            let [a, b] = encode_normal(v[0], v[1], v[2]);
            let d = decode_normal(a, b);
            let dot = v[0] * d[0] + v[1] * d[1] + v[2] * d[2];
            assert!(dot > 0.999, "normal roundtrip dot={dot} for {v:?} -> {d:?}");
        }
    }

    #[test]
    fn brick_tree_oracle_parity_bit_for_bit() {
        // Golden vectors from test-voxel-engine (phase1-oracle.mjs).
        let brick = oracle_test_brick();

        assert_eq!(subblock_mask(&brick), [4_294_967_279, 4_294_967_295]);
        let m = subblock_mask(&brick);
        assert_eq!(clear_around(m[0], m[1]), [0, 0]);

        let nrm = brick_normals(&brick, |_x, y, _z| y < 0, 0xff, None, None, None);
        assert_eq!(fnv1a_bytes(&nrm), 0x36bf_5390_6b79_e266);
        assert_eq!(
            &nrm[..16],
            &[74, 74, 128, 20, 128, 20, 128, 20, 128, 20, 128, 20, 128, 20, 182, 74]
        );

        let mut after = brick;
        after[5 + 16 * 5 + 256 * 5] = 0;
        after[14 + 16 * 10 + 256 * 14] = 0;
        let cb = changed_blocks(BrickBefore::Cells(&brick), &after, 512).unwrap();
        assert_eq!(
            cb,
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12_632_256, 0, 12_632_256]
        );

        let mut cover = [0u8; 256];
        cover[16] = 1;
        let hg = halve_grid(&brick, [16, 16, 16], thin_at(1), Some(&cover), 1, None, true);
        assert_eq!(fnv1a_bytes(&hg.cells), 0x2de4_116e_014b_d117);
        assert_eq!(fnv1a_bytes(hg.coverage.as_ref().unwrap()), 0x7b6c_cfe4_0feb_162b);
    }

    #[test]
    fn rod_coverage_halves_with_each_level() {
        let dims = [64, 16, 16];
        let mut cells = vec![0u8; 64 * 16 * 16];
        for x in 0..64 {
            cells[x] = 1;
        }
        for z in 8..16 {
            for y in 8..16 {
                for x in 0..8 {
                    cells[x + 64 * (y + 16 * z)] = 2;
                }
            }
        }
        let mut g = HalvedGrid {
            dims,
            cells,
            coverage: None,
        };
        let mut seen = Vec::new();
        for k in 1..=3 {
            g = halve_grid(&g.cells, g.dims, thin_at(k), None, k as i32, g.coverage.as_deref(), true);
            let cov = g.coverage.as_ref().unwrap();
            seen.push((g.cells[0], cov[0]));
            let block_idx = (8usize >> k) * g.dims[0] * (g.dims[1] + 1);
            assert_eq!(cov[block_idx], COVER_FULL);
        }
        assert_eq!(seen, vec![(1, 64), (1, 16), (1, 4)]);
    }

    #[test]
    fn pack_cover_and_cover_at_match_ts() {
        let mut cells = [0u8; BRICK_CELLS];
        let mut cov = [0u8; BRICK_CELLS];
        cells[0] = 1;
        cells[1] = 1;
        cov[0] = 16;
        cov[1] = 16;
        for i in [2, 3, 18, 19, 258, 259, 274, 275] {
            cells[i] = 2;
            cov[i] = COVER_FULL;
        }
        let last = 14 + 16 * 14 + 256 * 14;
        cells[last] = 1;
        cov[last] = 128;
        let p = pack_cover(&cells, &cov);
        assert_eq!(p[0] & 15, 1);
        assert_eq!(p[0] >> 4, 0);
        assert_eq!(p[1], 0);
        assert_eq!(p[255] >> 4, 8);
        assert_eq!(p.iter().filter(|&&v| v != 0).count(), 2);
        assert_eq!(cover_at(Some(&p), 0), 16);
        assert_eq!(cover_at(Some(&p), 2), COVER_FULL);
        assert_eq!(cover_at(Some(&p), last), 128);
    }

    #[test]
    fn brick_tree_build_merge_graft_and_occupancy() {
        struct Sphere {
            c: DVec3,
            r: f64,
            m: u8,
        }
        impl NodeSource for Sphere {
            fn structure(&self, k: u8, bx: i32, by: i32, bz: i32) -> i32 {
                let size = (16u64 << k) as f64;
                let lo = DVec3::new(bx as f64 * size, by as f64 * size, bz as f64 * size);
                let near = DVec3::new(
                    (lo.x - self.c.x).max(0.0).max(self.c.x - lo.x - size),
                    (lo.y - self.c.y).max(0.0).max(self.c.y - lo.y - size),
                    (lo.z - self.c.z).max(0.0).max(self.c.z - lo.z - size),
                )
                .length();
                let far = DVec3::new(
                    (lo.x - self.c.x).abs().max((lo.x + size - self.c.x).abs()),
                    (lo.y - self.c.y).abs().max((lo.y + size - self.c.y).abs()),
                    (lo.z - self.c.z).abs().max((lo.z + size - self.c.z).abs()),
                )
                .length();
                if near >= self.r {
                    0
                } else if far < self.r {
                    self.m as i32
                } else {
                    -1
                }
            }

            fn content(&self, k: u8, bx: i32, by: i32, bz: i32) -> GeneratedNode {
                let s = (1u64 << k) as f64;
                let mut b = Box::new([0u8; BRICK_CELLS]);
                let mut n = 0usize;
                for i in 0..BRICK_CELLS {
                    let x = ((bx * 16 + (i & 15) as i32) as f64 + 0.5) * s;
                    let y = ((by * 16 + ((i >> 4) & 15) as i32) as f64 + 0.5) * s;
                    let z = ((bz * 16 + (i >> 8) as i32) as f64 + 0.5) * s;
                    if (DVec3::new(x, y, z) - self.c).length() < self.r {
                        b[i] = self.m;
                        n += 1;
                    }
                }
                let content = if n == 0 {
                    NodeContent::Empty
                } else if n == BRICK_CELLS {
                    NodeContent::Uniform(self.m)
                } else {
                    NodeContent::Detailed(b)
                };
                GeneratedNode {
                    content,
                    normals: None,
                }
            }
        }

        let src = Sphere {
            c: DVec3::new(700.0, 300.0, 400.0),
            r: 350.0,
            m: 5,
        };
        let eyes = [DVec3::new(600.0, 700.0, 300.0)];
        let mut whole = BrickTree::new(6, IVec3::new(3, 1, 2), IVec3::ZERO);
        whole.build(&src, &eyes, 0.004, None, None);

        // Merge disjoint root halves.
        let mut merged = BrickTree::new(6, IVec3::new(3, 1, 2), IVec3::ZERO);
        for subset in [&[0usize, 2, 4][..], &[1, 3, 5][..]] {
            let mut part = BrickTree::new(6, IVec3::new(3, 1, 2), IVec3::ZERO);
            part.build(&src, &eyes, 0.004, Some(subset), None);
            merged.merge(part.export());
        }
        assert_eq!(merged.count, whole.count);
        assert_eq!(merged.bricks.len(), whole.bricks.len());

        // Cut at level 3 and graft.
        let mut top = BrickTree::new(6, IVec3::new(3, 1, 2), IVec3::ZERO);
        top.build(&src, &eyes, 0.004, None, Some(3));
        assert!(!top.tasks.is_empty());
        let tasks = top.tasks.clone();
        for (id, k, bx, by, bz) in tasks {
            let mut sub = BrickTree::new(6, IVec3::new(3, 1, 2), IVec3::ZERO);
            sub.build_node(&src, &eyes, 0.004, k, bx, by, bz);
            top.graft(id, sub.export());
        }
        assert_eq!(top.count, whole.count);
        for i in 0..200 {
            let x = (i * 37) % 3072;
            let y = (i * 53) % 1024;
            let z = (i * 71) % 2048;
            assert_eq!(merged.get(x, y, z), whole.get(x, y, z));
            assert_eq!(top.get(x, y, z), whole.get(x, y, z));
        }

        // Conservative occupancy & pack.
        let mut mask = vec![0u32; whole.capacity() * 2];
        let mut own = vec![0u32; whole.capacity() * 2];
        occupancy(&whole, 1..whole.count, &mut mask, &mut own, None);
        let root0 = whole.roots[0] as usize;
        assert_ne!(mask[2 * root0] | mask[2 * root0 + 1], 0);
        let packed = whole.pack(&FxHashMap::default());
        assert_eq!(packed.len(), whole.count * NODE_INTS);
    }

    #[test]
    fn chunk_shapes_merge_and_vertical_hull_match_oracle() {
        let pal = Palette::new();
        let mut vol = SparseVolume::new(IVec3::new(32, 24, 32));
        for z in 2..30 {
            for y in 0..18 {
                for x in 2..30 {
                    if y == 0
                        || (y < 14 && (x == 2 || x == 29 || z == 2 || z == 29))
                        || (x == y && z == 15)
                    {
                        vol.set(x, y, z, if y == 0 { 19 } else { 3 });
                    }
                }
            }
        }
        let mass_of = |m: u8| pal.material(m).unwrap().density * 1e-6;
        let mut cg = chunk_shapes(&vol, IVec3::ZERO, IVec3::new(32, 24, 32), 12, mass_of, 0);
        let exact_len = cg.exact_or_compute(&vol, IVec3::ZERO, IVec3::new(32, 24, 32)).len();
        let tot_mass: f64 = cg.shapes.iter().map(|s| s.mass).sum();
        let com: DVec3 = cg.shapes.iter().map(|s| s.com * s.mass).sum::<DVec3>() / tot_mass;
        let merged = merge_shapes(&cg.shapes);

        // Golden values from test-voxel-engine (phase1-oracle.mjs).
        assert_eq!(cg.cell, 2);
        assert_eq!(exact_len, 20);
        assert_eq!(cg.shapes.len(), 12);
        assert_eq!(merged.len(), 12);
        assert!((tot_mass - 2.96075).abs() < 1e-9);
        assert!((com.x - 0.15981888035126252).abs() < 1e-12);
        assert!((com.y - 0.02690559824368837).abs() < 1e-12);
        assert!((com.z - 0.15998353457738815).abs() < 1e-12);

        // Merging two abutting identical-cross-section boxes combines them into one with exact inertia.
        let s1 = Shape {
            min: IVec3::new(0, 0, 0),
            max: IVec3::new(64, 4, 64),
            mass: 1.0,
            com: DVec3::new(0.32, 0.02, 0.32),
            inertia: DVec3::new(0.05, 0.1, 0.05),
        };
        let s2 = Shape {
            min: IVec3::new(64, 0, 0),
            max: IVec3::new(128, 4, 64),
            mass: 1.0,
            com: DVec3::new(0.96, 0.02, 0.32),
            inertia: DVec3::new(0.05, 0.1, 0.05),
        };
        let m2 = merge_shapes(&[s1, s2]);
        assert_eq!(m2.len(), 1);
        assert_eq!(m2[0].min, IVec3::new(0, 0, 0));
        assert_eq!(m2[0].max, IVec3::new(128, 4, 64));
        assert!((m2[0].mass - 2.0).abs() < 1e-12);
        assert!((m2[0].com.x - 0.64).abs() < 1e-12);

        // Vertical hull golden parity.
        let hull = vertical_hull(&vol);
        let mut inside_count = 0usize;
        let mut sum_lo = 0i64;
        let mut sum_hi = 0i64;
        for i in 0..hull.lo.len() {
            if hull.lo[i] >= 0 {
                inside_count += 1;
                sum_lo += hull.lo[i] as i64;
                sum_hi += hull.hi[i] as i64;
            }
        }
        assert_eq!(inside_count, 784);
        assert_eq!(sum_lo, 0);
        assert_eq!(sum_hi, 10_986);
        assert_eq!(hull.lo[15 + 32 * 15], 0);
        assert_eq!(hull.hi[15 + 32 * 15], 16);
    }

    #[test]
    fn regional_volume_lazy_edit_evict_restore() {
        let generator = FnGenerator(|x, y, z| if y < 20 && x < 32 && z < 32 { 19 } else { 0 });
        let mut rv = RegionalVolume::new(IVec3::new(32, 32, 32), std::sync::Arc::new(generator), [(5, 5, 5, 3)]);
        assert_eq!(rv.regional.known.len(), 0);
        assert_eq!(rv.peek(20, 10, 20), 19);
        assert_eq!(rv.regional.known.len(), 0, "peek must not materialize unedited bricks");
        assert_eq!(rv.get(5, 5, 5), 3, "pending override applied on first access");
        rv.set(5, 5, 5, 1);
        assert_eq!(rv.evict(|_| false), 1);
        assert_eq!(rv.regional.known.len(), 0);
        assert_eq!(rv.regional.stored.len(), 1);
        assert_eq!(rv.get(5, 5, 5), 1, "edited brick restored from RLE after eviction");
        assert_eq!(rv.get(20, 10, 20), 19, "unedited brick regenerated on demand");
    }

    #[test]
    fn slab_pool_recycles_and_cow_splits() {
        let pool = BrickSlabPool::new(16, true);
        let b1 = pool.take_filled(7);
        assert_eq!(pool.stats().fresh, 1);
        assert_eq!(pool.stats().live, 1);
        let mut s1 = pool.take_shared(b1.cells(), 1);
        drop(b1);
        assert_eq!(pool.stats().cached, 1);
        let s2 = s1.clone();
        // Mutating a shared handle copies on write from the recycled buffer!
        s1.make_mut(&pool, 2)[0] = 9;
        assert_eq!(s1[0], 9);
        assert_eq!(s2[0], 7);
        assert_eq!(pool.stats().recycled, 1);

        let dir = ColumnDirectory::new(8);
        let k = BrickKey::new(2, 3, 1);
        assert_eq!(dir.counter(k), 0);
        dir.bump(k);
        assert_eq!(dir.counter(k), 1);
        dir.set_edited(k, true);
        assert!(dir.is_edited(k));
        assert_eq!(dir.counter(k), 2);
    }

    #[test]
    fn palette_builtins_paints_layers_and_state_roundtrip() {
        let mut p = Palette::new();
        assert_eq!(p.materials().len(), BUILT_IN);
        assert_eq!(p.looks().len(), BUILT_IN);

        // Pin exact built-in ID sequence matching TS oracle (0..37).
        let ids: Vec<&str> = p.materials().iter().map(|m| m.id.as_str()).collect();
        assert_eq!(
            ids.join(","),
            "air,steel,plastic,wood,pcb,rubber,copper,foam,aluminium,porcelain,water,mirror,concrete,light,terracotta,soil,foliage,stem,sand,stone,snow,grass,limestone,petal,cactus,cloth,paint-white,paint-black,paint-red,paint-yellow,paint-green,paint-blue,gravel,packed-snow,glass,ash,brick"
        );
        let pw = p.material_index("paint-white").unwrap();
        for i in 0..BUILT_IN as u8 {
            assert_eq!(p.look_of(i), i);
            let expected_matter = if p.material(i).unwrap().id.starts_with("paint-") {
                pw
            } else {
                i
            };
            assert_eq!(p.matter_of(i), expected_matter);
        }

        // define_paint deduplicates and keeps physical matter.
        let red = p
            .define_paint(MaterialRef::Id("wood"), LookSpec::Inline(LookDraft::color([0.6, 0.05, 0.03])), None)
            .unwrap();
        let red_again = p
            .define_paint(MaterialRef::Id("wood"), LookSpec::Inline(LookDraft::color([0.6, 0.05, 0.03])), None)
            .unwrap();
        assert_eq!(red, red_again);
        assert_eq!(p.matter_of(red), p.material_index("wood").unwrap());
        assert_eq!(
            p.material(red).unwrap().density,
            p.material(p.material_index("wood").unwrap()).unwrap().density
        );
        assert!(matches!(
            p.define_paint(MaterialRef::Id("air"), LookSpec::Inline(LookDraft::color([1.0, 1.0, 1.0])), None),
            Err(PaletteError::PaintOnAir)
        ));

        // Layer & surface validation checks (including Phase 42.1 & 42.2 fields).
        assert!(validate_layers(&[LookLayer {
            noise: LayerNoise::Fractal,
            basis: Some(LayerBasis::Gradient),
            scale: LayerScale::Uniform(0.2),
            octaves: None,
            warp: None,
            color: Some([0.3, 0.25, 0.2]),
            amount: Some(0.6),
            low: Some([0.1, 0.08, 0.06]),
            low_amount: Some(0.4),
            edge: None,
            edge_shade: None,
            edge_warp: None,
            edge_vary: None,
            crevice: Some(0.5),
            roughness: None,
            seed: None,
            bump: None,
            mask: None,
        }])
        .is_ok());
        // `basis` invalid for Cells; `edge_warp` valid for Cells.
        assert!(validate_layers(&[LookLayer {
            noise: LayerNoise::Cells,
            basis: Some(LayerBasis::Gradient),
            scale: LayerScale::Uniform(0.5),
            octaves: None,
            warp: None,
            color: None,
            amount: None,
            low: None,
            low_amount: None,
            edge: Some(0.1),
            edge_shade: Some(0.5),
            edge_warp: Some(0.2),
            edge_vary: Some(0.3),
            crevice: Some(0.4),
            roughness: None,
            seed: None,
            bump: None,
            mask: None,
        }])
        .is_err());
        assert!(validate_layers(&[LookLayer {
            noise: LayerNoise::Cells,
            basis: None,
            scale: LayerScale::Uniform(0.5),
            octaves: None,
            warp: None,
            color: None,
            amount: None,
            low: None,
            low_amount: None,
            edge: Some(0.1),
            edge_shade: Some(0.5),
            edge_warp: Some(0.2),
            edge_vary: Some(0.3),
            crevice: Some(0.4),
            roughness: None,
            seed: None,
            bump: None,
            mask: None,
        }])
        .is_ok());
        // `lowAmount` without `low` is invalid; `edgeWarp` on Fractal is invalid.
        assert!(validate_layers(&[LookLayer {
            noise: LayerNoise::Fractal,
            basis: None,
            scale: LayerScale::Uniform(0.5),
            octaves: None,
            warp: None,
            color: None,
            amount: None,
            low: None,
            low_amount: Some(0.5),
            edge: None,
            edge_shade: None,
            edge_warp: None,
            edge_vary: None,
            crevice: None,
            roughness: None,
            seed: None,
            bump: None,
            mask: None,
        }])
        .is_err());
        assert!(validate_layers(&[LookLayer {
            noise: LayerNoise::Cells,
            basis: None,
            scale: LayerScale::Uniform(0.0),
            octaves: None,
            warp: None,
            color: None,
            amount: None,
            low: None,
            low_amount: None,
            edge: None,
            edge_shade: None,
            edge_warp: None,
            edge_vary: None,
            crevice: None,
            roughness: None,
            seed: None,
            bump: None,
            mask: None,
        }])
        .is_err());
        assert!(validate_surface(&LookSurface { size: 4.0 }).is_ok());
        assert!(validate_surface(&LookSurface { size: 0.1 }).is_err());
        assert!(validate_surface(&LookSurface { size: 65.0 }).is_err());

        // Custom material inheriting from `snow` + state sync into a fresh Palette.
        let custom = p
            .define_material(MaterialDraft {
                id: "custom-snow".into(),
                base: Some("snow".into()),
                density: Some(500.0),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(p.matter_of(custom), custom);
        let state = p.state();
        let json = serde_json::to_string(&state).unwrap();
        let parsed: PaletteState = serde_json::from_str(&json).unwrap();
        let mut p2 = Palette::new();
        p2.apply_state(&parsed).unwrap();
        assert_eq!(p2.material_index("custom-snow").unwrap(), custom);
        assert_eq!(p2.material(red).unwrap().color, [0.6, 0.05, 0.03]);

        // Reset back to built-in mark.
        p.reset(PaletteMark::default());
        assert!(!p.has_grown());
        assert_eq!(p.materials().len(), BUILT_IN);
    }
}
pub use setup::{PaintLook, Setup, SetupItem};
