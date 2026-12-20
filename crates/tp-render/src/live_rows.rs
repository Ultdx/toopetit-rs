//! Two interpretations of one byte, including an old batch completing after the extension.
use super::gpu_parent;
use crate::{params::GpuParams, terrain_edits::EditStore};
use tp_voxel::{BRICK_CELLS, LookSpec, MaterialDraft, MaterialRef, Palette};

const B: [i32; 3] = [2, -1, 0];
const OTHER: [i32; 3] = [3, -1, 0];

/// Leave the very next world entry to an alias, then install a transparent physical matter there.
fn overlap() -> (Palette, u8, u8) {
    let mut p = Palette::new();
    let leaf = p.world_entry("foliage").unwrap();
    let alias = crate::own::alias_slots(&p)[0];
    for i in p.len()..usize::from(alias) {
        p.define_paint(MaterialRef::Id("stone"), LookSpec::Index(1), Some(&format!("row-{i}"))).unwrap();
    }
    assert_eq!(crate::own::alias_slots(&p)[0], alias);
    assert!(p.len() < 255);
    (p, leaf, alias)
}

fn claim(p: &mut Palette, alias: u8) {
    let row = p.define_terrain_material(MaterialDraft {
        id: "blue-crystal".into(), base: Some("stone".into()), color: Some([0.06, 0.1, 0.81]),
        opacity: Some(0.35), ..Default::default()
    }).unwrap();
    assert_eq!(row, alias);
    assert_eq!(p.light_of(row), 1);
}

#[test]
fn live_crown_collision_survives_old_parents_late_batches_and_second_reduction() {
    let (mut p, leaf, alias) = overlap();
    let mut edits = EditStore::default();
    let (near, far) = ([(leaf, alias)], [(leaf, 254)]);
    edits.extend_palette(p.len(), &near, &far);
    assert!(!edits.has_live_rows());
    // An edited coarse sibling and a generator job both predate the change.
    let pending = Box::new([alias; BRICK_CELLS]);
    edits.set(2, OTHER, pending.clone());
    claim(&mut p, alias);
    edits.extend_palette(p.len(), &near, &far);
    assert!(edits.has_live_rows());
    let mut gpu = GpuParams::default();
    gpu.write_palette(&p);
    gpu.map_crowns(&near, &far);
    assert_eq!(gpu.entries[alias as usize][3] as u32 & 3, 1);
    assert_eq!(gpu.crown_rows[alias as usize] & 7, 4);
    assert_eq!(gpu.crown_rows[254] & 67, 64);
    assert_eq!(gpu.crown_source(alias), leaf);
    assert!(!edits.native(2, OTHER));
    assert_eq!(edits.get(2, OTHER).unwrap(), &*pending);
    let mut fine = pending.clone();
    edits.generated_for_edit(1, &mut fine);
    assert_eq!(fine, pending);
    edits.set(1, B, fine);

    // One whole octant of the new matter written into a crown in flight. Compare
    // the old single-dictionary path and the live merge at the same positions.
    let mut old = pending.clone();
    edits.reduce_child(&mut old, 0, 1, B);
    let mut mixed = pending.clone();
    edits.generated_for_edit(2, &mut mixed);
    edits.reduce_child(&mut mixed, 0, 1, B);
    edits.set(2, B, mixed.clone());
    assert!(edits.native(2, B));
    assert!(!edits.native(1, B));
    let errors = |native: bool, cells: &[u8; BRICK_CELLS]| cells.iter().enumerate().filter(|&(i, &m)| {
        let expected = if i & 0x888 == 0 { alias } else { leaf };
        let observed = if native { m } else { gpu.crown_source(m) };
        observed != expected
    }).count();
    let before = errors(false, &old);
    let after = errors(true, &mixed);
    assert_eq!((before, after), (512, 0));
    eprintln!("coarse cells={BRICK_CELLS} incorrect_before={before} incorrect_after={after}");

    // A regenerated parent must translate only its old sibling, never the new cells.
    let mut parent = Box::new([254; BRICK_CELLS]);
    edits.generated_for_edit(3, &mut parent);
    edits.reduce_child(&mut parent, 0, 2, B);
    edits.reduce_child(&mut parent, 1, 2, OTHER);
    assert_eq!(parent.iter().filter(|&&m| m == alias).count(), 64);
    assert!(parent.iter().all(|&m| m == leaf || m == alias));
    edits.extend_palette(256, &near, &far);
    assert!(edits.native(2, B));
    assert_eq!(edits.get(2, B).unwrap(), &*mixed);
    assert_eq!(edits.get(2, OTHER).unwrap(), &*pending);
    // A scene with no free byte uses the source entry. This is not a collision.
    let mut full = EditStore::default();
    full.extend_palette(256, &[(leaf, leaf)], &[]);
    assert!(!full.has_live_rows());
}

#[test]
fn live_crown_node_reuse_preserves_parent_and_frond_masks() {
    use crate::crowns::CrownMasks;
    use tp_voxel::BrickTree;
    use glam::IVec3;
    let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
    let id = store.alloc(1);
    store.level[id] = 2;
    store.parent[id] = -1;
    store.kind[id] = 247;
    let mut masks = CrownMasks::default();
    masks.set(&[Some(247)]);
    let mut nodes = vec![0; 4 * (id + 1)];
    let own = vec![u32::MAX; 2 * (id + 1)];
    for native in [false, true, false, true] {
        nodes[id * 4 + 2] = gpu_parent(-1, native);
        masks.update(&store, &[id], &own, Some(&nodes));
        assert_eq!(masks.stops(id), !native);
        assert_eq!(nodes[id * 4 + 2] < -1, native);
        for p in [1, 291, 0x07ff_ffff] {
            let code = gpu_parent(p, native);
            assert_eq!(code & i32::MAX, p);
            assert_eq!(code < -1, native);
        }
    }
}

#[test]
#[ignore = "CPU cost of initial and steady edit reductions"]
fn live_crown_cost() {
    use std::{hint::black_box, time::Instant};
    let (mut p, leaf, alias) = overlap();
    claim(&mut p, alias);
    let near = [(leaf, alias)];
    let mut report = vec![];
    for live in [false, true, false, true] {
        let activate = |e: &mut EditStore| {
            if live { e.extend_palette(p.len(), &near, &[]); }
        };
        let start = Instant::now();
        for _ in 0..4096 {
            let mut e = EditStore::default();
            activate(&mut e);
            black_box(e);
        }
        let init = start.elapsed().as_secs_f64() * 1e9 / 4096.;
        let mut edits = EditStore::default();
        for x in 0..256 {
            edits.set(1, [x, 0, 0], Box::new([alias; BRICK_CELLS]));
        }
        activate(&mut edits);
        let mut times = Vec::new();
        for round in 0..64 {
            let start = Instant::now();
            for x in 0..256 {
                let key = [x, 0, 0];
                let mut row = if round == 0 {
                    let mut row = Box::new([alias; BRICK_CELLS]);
                    edits.generated_for_edit(2, &mut row);
                    row
                } else {
                    assert_eq!(edits.native(2, key), live);
                    Box::new(*edits.get(2, key).unwrap())
                };
                edits.reduce_child(&mut row, round % 8, 1, key);
                edits.set(2, key, black_box(row));
            }
            times.push(start.elapsed().as_secs_f64() * 1e6);
        }
        let first = times.remove(0);
        times.sort_by(f64::total_cmp);
        report.push((live, init, first, times[31], times[59]));
    }
    for (live, init, first, p50, p95) in report {
        eprintln!("live={live} prepare_ns={init:.1} parents=256 first_us={first:.1} steady_p50_us={p50:.1} steady_p95_us={p95:.1}");
    }
}

/// Run the actual view and light row selection on the GPU. First a generator leaf
/// at byte 247. Then the same byte as an edit. Then a decoded leaf beside the edit.
#[test]
fn live_crown_gpu_resolution() {
    use wgpu::util::DeviceExt;
    use crate::{GpuContext, ShaderLibrary};
    let (mut p, leaf, alias) = overlap();
    claim(&mut p, alias);
    let mut gpu = GpuParams::default();
    gpu.write_palette(&p);
    gpu.map_crowns(&[(leaf, alias)], &[]);
    let code = include_str!("../../../shaders/beam.wgsl");
    let line = |key| code.lines().find(|line| line.trim_start().starts_with(key)).unwrap();
    let params = &code[..code.find("// The palette (phase 20)").unwrap()];
    let rules = &code[code.find("fn crownRow(").unwrap()..code.find("// The far plants' crowns").unwrap()];
    let tree = line("struct TreeView");
    let select = line("let coarseCrown =");
    let resolve = line("if (m > 0 && coarseCrown)");
    let source = format!(r#"
        {params}
        {tree}
        @group(0) @binding(0) var<uniform> P: Params;
        @group(0) @binding(1) var<storage, read_write> rows: array<vec4i>;
        {rules}
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {{
            let n = rows[g.x];
            var m = n.x;
            let level = n.y;
            var view: TreeView;
            view.crowns = true;
            {select}
            let clear = skipThrough(m, -2, coarseCrown);
            let behind = skipEntry(m, n.w, coarseCrown);
            {resolve}
            rows[g.x] = vec4i(m, i32(P.entries[m].x), i32(clear), i32(behind));
        }}"#);
    ShaderLibrary::validate_wgsl("crown-rows", &source).unwrap();
    let Some(ctx) = GpuContext::for_tests() else { return };
    let module = ShaderLibrary::compile_inline(&ctx.device, "crown-rows", &source).unwrap();
    let pipe = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &module, entry_point: Some("main"),
        compilation_options: Default::default(), cache: None,
    });
    let cases: Vec<[i32; 4]> = (0..256).map(|i| {
        let c = i % 4;
        let parent = gpu_parent(if i < 128 { -1 } else { 57 }, c == 1 || c == 2);
        [i32::from(if c == 2 { leaf } else { alias }), if c == 3 { 1 } else { 8 }, parent, i32::from(alias)]
    }).collect();
    let input = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::bytes_of(&gpu), usage: wgpu::BufferUsages::UNIFORM,
    });
    let output = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::cast_slice(&cases), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
        ],
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(4, 1, 1);
    }
    ctx.queue.submit([enc.finish()]);
    let bytes = ctx.read_buffer_sync(&output, 0, output.size()).unwrap();
    for (i, row) in bytes.chunks_exact(16).enumerate() {
        let m = if i % 2 == 0 { leaf } else { alias };
        let clear = i32::from(m == alias);
        assert_eq!(bytemuck::pod_read_unaligned::<[i32; 4]>(row),
            [i32::from(m), i32::from(p.look_of(m)), clear, clear], "sample {i}");
    }
    eprintln!("checked {} GPU material, look, light and continuation samples", cases.len());
}
