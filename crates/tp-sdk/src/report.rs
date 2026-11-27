//! Structured diagnostic reports (`voxel-report/1`, Phase 21.2 SDK — `report.ts` parity).
//!
//! All diagnostics and suggested fixes are in English and OS-agnostic (`wasm32`-ready, no `Instant`).

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tp_math::{DQuat, DVec3, IVec3};
use tp_scene::{
    BuiltObject, ObjectDocument, ObjectMode, Prefab, SceneDescription, compile_geometry,
    geometry_size, validate_geometry,
};
use tp_voxel::{BRICK_CELLS, Palette, VOXEL, VoxelGenerator};

use crate::anchors::document_anchors;
use crate::bounds::{CellBox, PartFilter, generator_bounds, occupied_bounds};
use crate::frames::Pose;
use crate::source::{GeneratorSource, Matter, VolumeSource, VoxelSource, matter_of, matter_of_volume};

pub const REPORT_FORMAT: &str = "voxel-report/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warning,
    Info,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IssueKind {
    Invalid,
    Empty,
    Overflow,
    Margin,
    Detached,
    Thin,
    Anchor,
    Overlap,
    Floating,
    Cost,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FixSet {
    pub path: String,
    pub value: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Fix {
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub move_by: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub set: Option<FixSet>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WorldBox {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Issue {
    pub kind: IssueKind,
    pub severity: Severity,
    pub subject: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cells: Option<CellBox>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub world: Option<WorldBox>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub amount: Option<f64>,
    #[serde(rename = "with", skip_serializing_if = "Option::is_none")]
    pub other: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix: Option<Fix>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeverityCounts {
    pub error: usize,
    pub warning: usize,
    pub info: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Report {
    pub format: String,
    pub subject: String,
    pub ok: bool,
    pub counts: SeverityCounts,
    pub issues: Vec<Issue>,
    pub partial: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ReportOptions {
    pub name: String,
    pub scale: f64,
    pub thin: usize,
    pub tolerance: f64,
    pub budget: usize,
    pub cost: bool,
    pub cells: usize,
    pub max_issues: usize,
}

impl Default for ReportOptions {
    fn default() -> Self {
        Self {
            name: "document".into(),
            scale: 1.0,
            thin: 2,
            tolerance: 0.5,
            budget: 32_768,
            cost: true,
            cells: 4 << 20,
            max_issues: 16,
        }
    }
}

const AXES: [char; 3] = ['x', 'y', 'z'];
const STRIDE: [usize; 3] = [1, 16, 256];

fn fmt_num(v: f64) -> String {
    let r = (v * 10.0).round() / 10.0;
    if (r - r.round()).abs() < 1e-9 {
        format!("{}", r.round() as i64)
    } else {
        format!("{r:.1}")
    }
}

fn fmt_signed(v: f64) -> String {
    let sign = if v > 0.0 {
        "+"
    } else if v < 0.0 {
        "-"
    } else {
        ""
    };
    format!("{sign}{}", fmt_num(v.abs()))
}

fn move_text(cm: [f64; 3]) -> String {
    let parts: Vec<String> = (0..3)
        .filter(|&a| cm[a].abs() >= 0.05)
        .map(|a| format!("{} cm on {}", fmt_signed(cm[a]), AXES[a]))
        .collect();
    match parts.len() {
        0 => "by 0 cm".into(),
        1 => format!("by {}", parts[0]),
        _ => format!(
            "by {} and {}",
            parts[..parts.len() - 1].join(", "),
            parts[parts.len() - 1]
        ),
    }
}

fn box_text(b: CellBox) -> String {
    format!(
        "[{}, {}, {}] -> [{}, {}, {}]",
        b.lo[0], b.lo[1], b.lo[2], b.hi[0], b.hi[1], b.hi[2]
    )
}

#[inline]
fn round3(v: f64) -> f64 {
    let r = (v * 1000.0).round() / 1000.0;
    if r == 0.0 { 0.0 } else { r }
}

struct Collector {
    subject: String,
    opts: ReportOptions,
    issues: Vec<Issue>,
    partial: Vec<String>,
}

impl Collector {
    fn new(subject: impl Into<String>, opts: ReportOptions) -> Self {
        Self {
            subject: subject.into(),
            opts,
            issues: Vec::new(),
            partial: Vec::new(),
        }
    }

    fn add(&mut self, issue: Issue) {
        self.issues.push(issue);
    }

    fn capped<F>(&mut self, mut list: Vec<Issue>, rest: F)
    where
        F: FnOnce(usize, f64) -> Issue,
    {
        list.sort_by(|a, b| {
            b.amount
                .unwrap_or(0.0)
                .total_cmp(&a.amount.unwrap_or(0.0))
        });
        let cap = self.opts.max_issues;
        for issue in list.iter().take(cap) {
            self.issues.push(issue.clone());
        }
        if list.len() > cap {
            let left = &list[cap..];
            let sum: f64 = left.iter().map(|i| i.amount.unwrap_or(0.0)).sum();
            self.issues.push(rest(left.len(), sum));
        }
    }

    fn finish(mut self) -> Report {
        self.issues.sort_by_key(|i| i.severity);
        let mut counts = SeverityCounts::default();
        for i in &self.issues {
            match i.severity {
                Severity::Error => counts.error += 1,
                Severity::Warning => counts.warning += 1,
                Severity::Info => counts.info += 1,
            }
        }
        Report {
            format: REPORT_FORMAT.into(),
            subject: self.subject,
            ok: counts.error == 0 && counts.warning == 0,
            counts,
            issues: self.issues,
            partial: self.partial,
        }
    }
}

// ============================================================================
// Connected parts & detached check
// ============================================================================

struct Part {
    count: usize,
    lo: [i32; 3],
    hi: [i32; 3],
    nodes: Vec<usize>,
}

fn label_brick<F>(
    cells: &[u8; BRICK_CELLS],
    labels: &mut [u16; BRICK_CELLS],
    stack: &mut Vec<usize>,
    mut found: F,
) -> u16
where
    F: FnMut(usize, [i32; 3], [i32; 3]),
{
    labels.fill(0);
    let mut k = 0u16;
    for c in 0..BRICK_CELLS {
        if cells[c] == 0 || labels[c] != 0 {
            continue;
        }
        k += 1;
        labels[c] = k;
        stack.clear();
        stack.push(c);
        let mut n = 0usize;
        let (mut x0, mut y0, mut z0) = (15i32, 15i32, 15i32);
        let (mut x1, mut y1, mut z1) = (0i32, 0i32, 0i32);
        while let Some(j) = stack.pop() {
            let x = (j & 15) as i32;
            let y = ((j >> 4) & 15) as i32;
            let z = (j >> 8) as i32;
            n += 1;
            x0 = x0.min(x);
            y0 = y0.min(y);
            z0 = z0.min(z);
            x1 = x1.max(x);
            y1 = y1.max(y);
            z1 = z1.max(z);
            if x > 0 && cells[j - 1] != 0 && labels[j - 1] == 0 {
                labels[j - 1] = k;
                stack.push(j - 1);
            }
            if x < 15 && cells[j + 1] != 0 && labels[j + 1] == 0 {
                labels[j + 1] = k;
                stack.push(j + 1);
            }
            if y > 0 && cells[j - 16] != 0 && labels[j - 16] == 0 {
                labels[j - 16] = k;
                stack.push(j - 16);
            }
            if y < 15 && cells[j + 16] != 0 && labels[j + 16] == 0 {
                labels[j + 16] = k;
                stack.push(j + 16);
            }
            if z > 0 && cells[j - 256] != 0 && labels[j - 256] == 0 {
                labels[j - 256] = k;
                stack.push(j - 256);
            }
            if z < 15 && cells[j + 256] != 0 && labels[j + 256] == 0 {
                labels[j + 256] = k;
                stack.push(j + 256);
            }
        }
        found(n, [x0, y0, z0], [x1 + 1, y1 + 1, z1 + 1]);
    }
    k
}

fn find_root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn union_roots(parent: &mut [usize], a: usize, b: usize) {
    let ra = find_root(parent, a);
    let rb = find_root(parent, b);
    if ra != rb {
        parent[ra.max(rb)] = ra.min(rb);
    }
}

fn parts_of(m: &Matter) -> (Vec<Part>, Vec<i32>, Vec<u16>) {
    let mut parent: Vec<usize> = Vec::new();
    let mut count: Vec<usize> = Vec::new();
    let mut box_lo: Vec<[i32; 3]> = Vec::new();
    let mut box_hi: Vec<[i32; 3]> = Vec::new();
    let mut brick_of: Vec<i32> = Vec::new();
    let mut label_of: Vec<u16> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn push_node(
        parent: &mut Vec<usize>,
        count: &mut Vec<usize>,
        box_lo: &mut Vec<[i32; 3]>,
        box_hi: &mut Vec<[i32; 3]>,
        brick_of: &mut Vec<i32>,
        label_of: &mut Vec<u16>,
        c: usize,
        lo: [i32; 3],
        hi: [i32; 3],
        brick: i32,
        label: u16,
    ) {
        let id = parent.len();
        parent.push(id);
        count.push(c);
        box_lo.push(lo);
        box_hi.push(hi);
        brick_of.push(brick);
        label_of.push(label);
    }

    let [n0, n1, _] = m.n;
    let dims = [m.dims.x, m.dims.y, m.dims.z];
    let nb = m.boxes.len();
    for b in &m.boxes {
        let lo = [b[0] * 16, b[1] * 16, b[2] * 16];
        let hi = [
            dims[0].min(b[3] * 16),
            dims[1].min(b[4] * 16),
            dims[2].min(b[5] * 16),
        ];
        let vol = ((hi[0] - lo[0]) as usize) * ((hi[1] - lo[1]) as usize) * ((hi[2] - lo[2]) as usize);
        push_node(
            &mut parent,
            &mut count,
            &mut box_lo,
            &mut box_hi,
            &mut brick_of,
            &mut label_of,
            vol,
            lo,
            hi,
            -1,
            0,
        );
    }
    for (b_idx, b) in m.boxes.iter().enumerate() {
        for a in 0..3usize {
            let at = b[3 + a] as usize;
            if at >= m.n[a] {
                continue;
            }
            let u = (a + 1) % 3;
            let w = (a + 2) % 3;
            let mut c = [0usize; 3];
            c[a] = at;
            for cu in (b[u] as usize)..(b[3 + u] as usize) {
                c[u] = cu;
                for cw in (b[w] as usize)..(b[3 + w] as usize) {
                    c[w] = cw;
                    let o = m.owner[c[0] + n0 * (c[1] + n1 * c[2])];
                    if o > 0 && (o - 1) as usize != b_idx {
                        union_roots(&mut parent, b_idx, (o - 1) as usize);
                    }
                }
            }
        }
    }

    let mut labels = [0u16; BRICK_CELLS];
    let mut stack = Vec::with_capacity(BRICK_CELLS);
    let mut faces: FxHashMap<usize, (usize, [u16; 256])> = FxHashMap::default();
    let mut order: Vec<usize> = (0..m.mixed.len()).collect();
    order.sort_by_key(|&i| m.mixed[i]);

    for i in order {
        let bi = m.mixed[i];
        let bc = [bi % n0, (bi / n0) % n1, bi / (n0 * n1)];
        let base = parent.len();
        let origin = [(bc[0] * 16) as i32, (bc[1] * 16) as i32, (bc[2] * 16) as i32];
        label_brick(&m.cells[i], &mut labels, &mut stack, |cnt, lo, hi| {
            let lbl = (parent.len() - base + 1) as u16;
            push_node(
                &mut parent,
                &mut count,
                &mut box_lo,
                &mut box_hi,
                &mut brick_of,
                &mut label_of,
                cnt,
                [lo[0] + origin[0], lo[1] + origin[1], lo[2] + origin[2]],
                [hi[0] + origin[0], hi[1] + origin[1], hi[2] + origin[2]],
                i as i32,
                lbl,
            );
        });
        for a in 0..3usize {
            for side in [-1isize, 1isize] {
                let nc = bc[a] as isize + side;
                if nc < 0 || nc >= m.n[a] as isize {
                    continue;
                }
                let mut c = bc;
                c[a] = nc as usize;
                let o = m.owner[c[0] + n0 * (c[1] + n1 * c[2])];
                if o == 0 {
                    continue;
                }
                let ua = (a + 1) % 3;
                let wa = (a + 2) % 3;
                let layer = (if side < 0 { 0 } else { 15 }) * STRIDE[a];
                if o > 0 {
                    for w in 0..16 {
                        for u in 0..16 {
                            let l = labels[layer + u * STRIDE[ua] + w * STRIDE[wa]];
                            if l != 0 {
                                union_roots(&mut parent, base + l as usize - 1, (o - 1) as usize);
                            }
                        }
                    }
                } else if side < 0 {
                    let key = ((-o - 1) as usize) * 3 + a;
                    if let Some((f_base, f_labels)) = faces.remove(&key) {
                        for w in 0..16 {
                            for u in 0..16 {
                                let l = labels[layer + u * STRIDE[ua] + w * STRIDE[wa]];
                                let fm = f_labels[u + 16 * w];
                                if l != 0 && fm != 0 {
                                    union_roots(
                                        &mut parent,
                                        base + l as usize - 1,
                                        f_base + fm as usize - 1,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    let mut f_labels = [0u16; 256];
                    for w in 0..16 {
                        for u in 0..16 {
                            f_labels[u + 16 * w] = labels[layer + u * STRIDE[ua] + w * STRIDE[wa]];
                        }
                    }
                    faces.insert(i * 3 + a, (base, f_labels));
                }
            }
        }
    }

    let _ = nb;
    let mut by_root: FxHashMap<usize, Part> = FxHashMap::default();
    for i in 0..parent.len() {
        let r = find_root(&mut parent, i);
        let p = by_root.entry(r).or_insert_with(|| Part {
            count: 0,
            lo: [i32::MAX; 3],
            hi: [i32::MIN; 3],
            nodes: Vec::new(),
        });
        p.count += count[i];
        for a in 0..3 {
            p.lo[a] = p.lo[a].min(box_lo[i][a]);
            p.hi[a] = p.hi[a].max(box_hi[i][a]);
        }
        p.nodes.push(i);
    }
    let mut parts: Vec<Part> = by_root.into_values().collect();
    parts.sort_by(|a, b| b.count.cmp(&a.count));
    (parts, brick_of, label_of)
}

fn gap_under(m: &Matter, part: &Part, brick_of: &[i32], label_of: &[u16]) -> Option<i32> {
    let mut low: FxHashMap<(i32, i32), i32> = FxHashMap::default();
    let mut put = |x: i32, y: i32, z: i32| {
        low.entry((x, z))
            .and_modify(|v| {
                if y < *v {
                    *v = y;
                }
            })
            .or_insert(y);
    };
    let mut brick_labels: FxHashMap<usize, [u16; BRICK_CELLS]> = FxHashMap::default();
    let mut stack = Vec::with_capacity(BRICK_CELLS);

    for &id in &part.nodes {
        let bi = brick_of[id];
        if bi < 0 {
            let b = m.boxes[id];
            for z in (b[2] * 16)..m.dims.z.min(b[5] * 16) {
                for x in (b[0] * 16)..m.dims.x.min(b[3] * 16) {
                    put(x, b[1] * 16, z);
                }
            }
            continue;
        }
        let ui = bi as usize;
        let l = brick_labels.entry(ui).or_insert_with(|| {
            let mut arr = [0u16; BRICK_CELLS];
            label_brick(&m.cells[ui], &mut arr, &mut stack, |_, _, _| {});
            arr
        });
        let raw = m.mixed[ui];
        let ox = ((raw % m.n[0]) * 16) as i32;
        let oy = (((raw / m.n[0]) % m.n[1]) * 16) as i32;
        let oz = ((raw / (m.n[0] * m.n[1])) * 16) as i32;
        let target_lbl = label_of[id];
        for (c, &lbl) in l.iter().enumerate() {
            if lbl == target_lbl {
                put(ox + (c & 15) as i32, oy + ((c >> 4) & 15) as i32, oz + (c >> 8) as i32);
            }
        }
    }

    let mut gap: Option<i32> = None;
    for (&(x, z), &y0) in &low {
        let mut y = y0 - 1;
        while y >= 0 && gap.is_none_or(|g| y0 - y - 1 < g) {
            let bx = (x >> 4) as usize;
            let by = (y >> 4) as usize;
            let bz = (z >> 4) as usize;
            if m.owner[bx + m.n[0] * (by + m.n[1] * bz)] == 0 {
                y = (y & !15) - 1;
                continue;
            }
            if m.cell_at(x, y, z) != 0 {
                gap = Some(y0 - y - 1);
                break;
            }
            y -= 1;
        }
    }
    gap
}

fn check_detached(c: &mut Collector, m: &Matter, scale: f64, unit: &str) {
    let (parts, brick_of, label_of) = parts_of(m);
    if parts.len() < 2 {
        return;
    }
    let main_box = CellBox {
        lo: parts[0].lo,
        hi: parts[0].hi,
    };
    let mut list = Vec::new();
    for p in &parts[1..] {
        let cells = CellBox { lo: p.lo, hi: p.hi };
        let mut issue = Issue {
            kind: IssueKind::Detached,
            severity: Severity::Warning,
            subject: c.subject.clone(),
            message: String::new(),
            cells: Some(cells),
            world: None,
            amount: Some(p.count as f64),
            other: None,
            fix: None,
        };
        if list.len() < c.opts.max_issues {
            if let Some(gap) = gap_under(m, p, &brick_of, &label_of) {
                let gap_f = gap as f64;
                issue.message = format!(
                    "Detached part ({} cells, {}), {} cm above solid matter: rest it on the support",
                    p.count,
                    box_text(cells),
                    fmt_num(gap_f)
                );
                let move_by = if unit == "m" {
                    [0.0, -gap_f * VOXEL, 0.0]
                } else {
                    [0.0, round3(-gap_f / scale), 0.0]
                };
                issue.fix = Some(Fix {
                    message: format!("shift detached part {}", move_text([0.0, -gap_f, 0.0])),
                    move_by: Some(move_by),
                    unit: Some(unit.into()),
                    set: None,
                });
            } else {
                issue.message = format!(
                    "Detached part ({} cells, {}), nothing below: connect it to main part ({})",
                    p.count,
                    box_text(cells),
                    box_text(main_box)
                );
            }
        }
        list.push(issue);
    }
    let subj = c.subject.clone();
    c.capped(list, |n, amount| Issue {
        kind: IssueKind::Detached,
        severity: Severity::Warning,
        subject: subj,
        message: format!("{n} more detached parts ({amount} cells)"),
        cells: None,
        world: None,
        amount: Some(amount),
        other: None,
        fix: None,
    });
}

// ============================================================================
// Thin-cell detection
// ============================================================================

fn check_thin(c: &mut Collector, m: &Matter, n: usize) {
    let [n0, n1, n2] = m.n;
    let dims = [m.dims.x, m.dims.y, m.dims.z];
    let mut candidates: FxHashSet<usize> = m.mixed.iter().copied().collect();
    for b in &m.boxes {
        for a in 0..3usize {
            let rest = (dims[a] as usize) % 16;
            if rest == 0 || rest >= n || b[3 + a] as usize != m.n[a] {
                continue;
            }
            let mut lo = [b[0] as usize, b[1] as usize, b[2] as usize];
            let hi = [b[3] as usize, b[4] as usize, b[5] as usize];
            lo[a] = hi[a] - 1;
            for z in lo[2]..hi[2] {
                for y in lo[1]..hi[1] {
                    for x in lo[0]..hi[0] {
                        candidates.insert(x + n0 * (y + n1 * z));
                    }
                }
            }
        }
    }

    let r = n - 1;
    let s = 16 + 2 * r;
    let mut rows = vec![0u32; s * s];
    let mut x_run = vec![0u32; s * s];
    let mut y_run = vec![0u32; s * s];
    let mut a_run = vec![0u32; s * s];
    let mut cz = vec![0u32; s * s];
    let mut cy = vec![0u32; s * s];
    let core = 0xffffu32 << r;
    let mut found: FxHashMap<usize, (usize, [i32; 3], [i32; 3])> = FxHashMap::default();

    for &bi in &candidates {
        let bc = [(bi % n0) as i32, ((bi / n0) % n1) as i32, (bi / (n0 * n1)) as i32];
        let o = [bc[0] * 16 - r as i32, bc[1] * 16 - r as i32, bc[2] * 16 - r as i32];
        rows.fill(0);
        let bz0 = 0.max(o[2] >> 4);
        let bz1 = (n2 as i32 - 1).min((o[2] + s as i32 - 1) >> 4);
        let by0 = 0.max(o[1] >> 4);
        let by1 = (n1 as i32 - 1).min((o[1] + s as i32 - 1) >> 4);
        let bx0 = 0.max(o[0] >> 4);
        let bx1 = (n0 as i32 - 1).min((o[0] + s as i32 - 1) >> 4);
        for bz in bz0..=bz1 {
            for by in by0..=by1 {
                for bx in bx0..=bx1 {
                    let own = m.owner[bx as usize + n0 * (by as usize + n1 * bz as usize)];
                    if own == 0 {
                        continue;
                    }
                    let lo = [
                        (bx * 16).max(o[0]),
                        (by * 16).max(o[1]),
                        (bz * 16).max(o[2]),
                    ];
                    let hi = [
                        (bx * 16 + 16).min(o[0] + s as i32).min(dims[0]),
                        (by * 16 + 16).min(o[1] + s as i32).min(dims[1]),
                        (bz * 16 + 16).min(o[2] + s as i32).min(dims[2]),
                    ];
                    if own > 0 {
                        let w = (hi[0] - lo[0]) as u32;
                        let mask = ((1u64 << w) - 1) << ((lo[0] - o[0]) as u32);
                        let mask32 = mask as u32;
                        for z in lo[2]..hi[2] {
                            for y in lo[1]..hi[1] {
                                rows[(y - o[1]) as usize + s * (z - o[2]) as usize] |= mask32;
                            }
                        }
                    } else {
                        let cells = &m.cells[(-own - 1) as usize];
                        for z in lo[2]..hi[2] {
                            for y in lo[1]..hi[1] {
                                let mut bits = 0u32;
                                let mut i = (lo[0] & 15) as usize
                                    + 16 * ((y & 15) as usize + 16 * (z & 15) as usize);
                                for x in lo[0]..hi[0] {
                                    if cells[i] != 0 {
                                        bits |= 1u32 << (x - o[0]);
                                    }
                                    i += 1;
                                }
                                rows[(y - o[1]) as usize + s * (z - o[2]) as usize] |= bits;
                            }
                        }
                    }
                }
            }
        }

        for i in 0..(s * s) {
            let mut v = rows[i];
            for k in 1..n {
                v &= rows[i] >> k;
            }
            x_run[i] = v;
        }
        for z in 0..s {
            for y in 0..s {
                let mut v = if y <= s - n { x_run[y + s * z] } else { 0 };
                for k in 1..n {
                    if v == 0 {
                        break;
                    }
                    v &= x_run[y + k + s * z];
                }
                y_run[y + s * z] = v;
            }
        }
        for z in 0..s {
            for y in 0..s {
                let mut v = if z <= s - n { y_run[y + s * z] } else { 0 };
                for k in 1..n {
                    if v == 0 {
                        break;
                    }
                    v &= y_run[y + s * (z + k)];
                }
                a_run[y + s * z] = v;
            }
        }
        for z in 0..s {
            for y in 0..s {
                let mut v = 0u32;
                for k in 0..n {
                    if k > z {
                        break;
                    }
                    v |= a_run[y + s * (z - k)];
                }
                cz[y + s * z] = v;
            }
        }
        for z in 0..s {
            for y in 0..s {
                let mut v = 0u32;
                for k in 0..n {
                    if k > y {
                        break;
                    }
                    v |= cz[y - k + s * z];
                }
                cy[y + s * z] = v;
            }
        }
        let mut total = 0usize;
        let mut lo = [i32::MAX; 3];
        let mut hi = [i32::MIN; 3];
        for z in r..(r + 16) {
            for y in r..(r + 16) {
                let mut cover = 0u32;
                let v = cy[y + s * z];
                for k in 0..n {
                    cover |= v << k;
                }
                let mut t = rows[y + s * z] & !cover & core;
                if t == 0 {
                    continue;
                }
                let wy = o[1] + y as i32;
                let wz = o[2] + z as i32;
                while t != 0 {
                    let x = t.trailing_zeros() as i32;
                    t &= t - 1;
                    total += 1;
                    let wx = o[0] + x;
                    lo[0] = lo[0].min(wx);
                    lo[1] = lo[1].min(wy);
                    lo[2] = lo[2].min(wz);
                    hi[0] = hi[0].max(wx + 1);
                    hi[1] = hi[1].max(wy + 1);
                    hi[2] = hi[2].max(wz + 1);
                }
            }
        }
        if total > 0 {
            found.insert(bi, (total, lo, hi));
        }
    }

    if found.is_empty() {
        return;
    }
    let keys: Vec<usize> = found.keys().copied().collect();
    let index: FxHashMap<usize, usize> = keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let mut parent: Vec<usize> = (0..keys.len()).collect();
    for (i, &k) in keys.iter().enumerate() {
        let x = (k % n0) as isize;
        let y = ((k / n0) % n1) as isize;
        let z = (k / (n0 * n1)) as isize;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nx_i = x + dx;
                    let ny_i = y + dy;
                    let nz_i = z + dz;
                    if nx_i < 0
                        || nx_i >= n0 as isize
                        || ny_i < 0
                        || ny_i >= n1 as isize
                        || nz_i < 0
                        || nz_i >= n2 as isize
                    {
                        continue;
                    }
                    let nk = nx_i as usize + n0 * (ny_i as usize + n1 * nz_i as usize);
                    if let Some(&j) = index.get(&nk) {
                        union_roots(&mut parent, i, j);
                    }
                }
            }
        }
    }

    let mut regions: FxHashMap<usize, (usize, [i32; 3], [i32; 3])> = FxHashMap::default();
    for (i, &k) in keys.iter().enumerate() {
        let (cnt, lo, hi) = found[&k];
        let r_id = find_root(&mut parent, i);
        regions
            .entry(r_id)
            .and_modify(|g| {
                g.0 += cnt;
                for a in 0..3 {
                    g.1[a] = g.1[a].min(lo[a]);
                    g.2[a] = g.2[a].max(hi[a]);
                }
            })
            .or_insert((cnt, lo, hi));
    }
    let subj = c.subject.clone();
    let list: Vec<Issue> = regions
        .into_values()
        .map(|(cnt, lo, hi)| {
            let cells = CellBox { lo, hi };
            Issue {
                kind: IssueKind::Thin,
                severity: Severity::Warning,
                subject: subj.clone(),
                message: format!("Part thinner than {n} cm ({cnt} cells, {})", box_text(cells)),
                cells: Some(cells),
                world: None,
                amount: Some(cnt as f64),
                other: None,
                fix: Some(Fix {
                    message: format!("thicken to at least {n} cm"),
                    move_by: None,
                    unit: None,
                    set: None,
                }),
            }
        })
        .collect();
    c.capped(list, |k, amount| Issue {
        kind: IssueKind::Thin,
        severity: Severity::Warning,
        subject: subj,
        message: format!("{k} more parts thinner than {n} cm ({amount} cells)"),
        cells: None,
        world: None,
        amount: Some(amount),
        other: None,
        fix: None,
    });
}

// ============================================================================
// Anchor raymarch check
// ============================================================================

fn read_source_cell(src: &mut dyn VoxelSource, x: i32, y: i32, z: i32) -> u8 {
    let d = src.dims();
    if x < 0 || y < 0 || z < 0 || x >= d.x || y >= d.y || z >= d.z {
        return 0;
    }
    src.brick(x >> 4, y >> 4, z >> 4)
        [(x & 15) as usize + 16 * ((y & 15) as usize + 16 * (z & 15) as usize)]
}

fn march_source(
    src: &mut dyn VoxelSource,
    p: [f64; 3],
    d: [f64; 3],
    max_t: f64,
    want_matter: bool,
) -> Option<f64> {
    let q = [p[0] + d[0] * 1e-6, p[1] + d[1] * 1e-6, p[2] + d[2] * 1e-6];
    let mut cell = [q[0].floor() as i32, q[1].floor() as i32, q[2].floor() as i32];
    let step = [
        if d[0] > 0.0 { 1 } else if d[0] < 0.0 { -1 } else { 0 },
        if d[1] > 0.0 { 1 } else if d[1] < 0.0 { -1 } else { 0 },
        if d[2] > 0.0 { 1 } else if d[2] < 0.0 { -1 } else { 0 },
    ];
    let delta = [
        if d[0] != 0.0 { (1.0 / d[0]).abs() } else { f64::INFINITY },
        if d[1] != 0.0 { (1.0 / d[1]).abs() } else { f64::INFINITY },
        if d[2] != 0.0 { (1.0 / d[2]).abs() } else { f64::INFINITY },
    ];
    let mut next = [0.0f64; 3];
    for a in 0..3 {
        next[a] = if d[a] > 0.0 {
            (cell[a] as f64 + 1.0 - q[a]) / d[a]
        } else if d[a] < 0.0 {
            (q[a] - cell[a] as f64) / -d[a]
        } else {
            f64::INFINITY
        };
    }
    let mut t = 0.0;
    let limit = (4.0 * max_t) as usize + 8;
    for _ in 0..limit {
        let solid = read_source_cell(src, cell[0], cell[1], cell[2]) != 0;
        if solid == want_matter {
            return Some(t);
        }
        let a = if next[0] <= next[1] && next[0] <= next[2] {
            0
        } else if next[1] <= next[2] {
            1
        } else {
            2
        };
        t = next[a];
        if t > max_t {
            return None;
        }
        cell[a] += step[a];
        next[a] += delta[a];
    }
    None
}

fn check_anchors<F>(
    c: &mut Collector,
    src: &mut dyn VoxelSource,
    points: &[(String, [f64; 3], [f64; 3])],
    to_doc: F,
    prefix: &str,
) where
    F: Fn([f64; 3]) -> [f64; 3],
{
    let tol = c.opts.tolerance;
    let max_t = 512.0;
    for (name, p, d) in points {
        let path = format!("{prefix}anchors.{name}.position");
        let at_doc = |t: f64| -> Value {
            let shifted = to_doc([p[0] + d[0] * t, p[1] + d[1] * t, p[2] + d[2] * t]);
            serde_json::json!([round3(shifted[0]), round3(shifted[1]), round3(shifted[2])])
        };
        let cx = (p[0] + d[0] * 1e-6).floor() as i32;
        let cy = (p[1] + d[1] * 1e-6).floor() as i32;
        let cz = (p[2] + d[2] * 1e-6).floor() as i32;
        if read_source_cell(src, cx, cy, cz) != 0 {
            match march_source(src, *p, *d, max_t, false) {
                None => {
                    c.add(Issue {
                        kind: IssueKind::Anchor,
                        severity: Severity::Warning,
                        subject: c.subject.clone(),
                        message: format!(
                            "Anchor '{name}' is buried deeper than {max_t} cm inside matter"
                        ),
                        cells: None,
                        world: None,
                        amount: Some(max_t),
                        other: None,
                        fix: None,
                    });
                }
                Some(t) if t > tol => {
                    c.add(Issue {
                        kind: IssueKind::Anchor,
                        severity: Severity::Warning,
                        subject: c.subject.clone(),
                        message: format!(
                            "Anchor '{name}' is buried {} cm inside matter along its axis",
                            fmt_num(t)
                        ),
                        cells: None,
                        world: None,
                        amount: Some(round3(t)),
                        other: None,
                        fix: Some(Fix {
                            message: format!(
                                "move anchor '{name}' {}",
                                move_text([d[0] * t, d[1] * t, d[2] * t])
                            ),
                            move_by: None,
                            unit: None,
                            set: Some(FixSet {
                                path,
                                value: at_doc(t),
                            }),
                        }),
                    });
                }
                _ => {}
            }
            continue;
        }
        let neg_d = [-d[0], -d[1], -d[2]];
        match march_source(src, *p, neg_d, max_t, true) {
            None => {
                c.add(Issue {
                    kind: IssueKind::Anchor,
                    severity: Severity::Warning,
                    subject: c.subject.clone(),
                    message: format!(
                        "No solid matter behind anchor '{name}' along its axis (within {max_t} cm)"
                    ),
                    cells: None,
                    world: None,
                    amount: None,
                    other: None,
                    fix: None,
                });
            }
            Some(t) if t > tol => {
                c.add(Issue {
                    kind: IssueKind::Anchor,
                    severity: Severity::Warning,
                    subject: c.subject.clone(),
                    message: format!(
                        "Anchor '{name}' is {} cm away from matter behind its axis",
                        fmt_num(t)
                    ),
                    cells: None,
                    world: None,
                    amount: Some(round3(t)),
                    other: None,
                    fix: Some(Fix {
                        message: format!(
                            "move anchor '{name}' {}",
                            move_text([-d[0] * t, -d[1] * t, -d[2] * t])
                        ),
                        move_by: None,
                        unit: None,
                        set: Some(FixSet {
                            path,
                            value: at_doc(-t),
                        }),
                    }),
                });
            }
            _ => {}
        }
    }
}

// ============================================================================
// Public report API
// ============================================================================

/// Run full diagnostic checks on a `voxel-object` document (`reportDocument` parity).
pub fn report_document(
    doc: &ObjectDocument,
    palette: &Palette,
    options: ReportOptions,
) -> Report {
    let scale = options.scale;
    let name = options.name.clone();
    let thin_n = options.thin.min(8);
    let mut c = Collector::new(name.clone(), options);

    if let Err(e) = validate_geometry(doc, &name, Some(palette)) {
        c.add(Issue {
            kind: IssueKind::Invalid,
            severity: Severity::Error,
            subject: name,
            message: e.to_string(),
            cells: None,
            world: None,
            amount: None,
            other: None,
            fix: None,
        });
        return c.finish();
    }

    let steel = palette.material_index("steel").unwrap_or(1);
    let compiled = match compile_geometry(doc, palette, steel, scale, 1, false) {
        Ok(g) => g,
        Err(e) => {
            c.add(Issue {
                kind: IssueKind::Invalid,
                severity: Severity::Error,
                subject: name,
                message: e.to_string(),
                cells: None,
                world: None,
                amount: None,
                other: None,
                fix: None,
            });
            return c.finish();
        }
    };
    let dims = geometry_size(doc, scale);

    if c.opts.cost {
        let nb = [
            ((dims[0] + 15) >> 4) as usize,
            ((dims[1] + 15) >> 4) as usize,
            ((dims[2] + 15) >> 4) as usize,
        ];
        let total = nb[0] * nb[1] * nb[2];
        let mut detailed = 0usize;
        let mut over = 0usize;
        if total <= c.opts.budget {
            let mut b = [0u8; BRICK_CELLS];
            let mut seen = [0u8; 256];
            let mut bz = 0;
            while bz < dims[2] {
                let mut by = 0;
                while by < dims[1] {
                    let mut bx = 0;
                    while bx < dims[0] {
                        let lo = IVec3::new(bx, by, bz);
                        let hi = IVec3::new(
                            dims[0].min(bx + 16),
                            dims[1].min(by + 16),
                            dims[2].min(bz + 16),
                        );
                        if compiled.classify(lo, hi) == -1 {
                            b.fill(0);
                            compiled.fill(lo, hi, &mut b);
                            seen.fill(0);
                            let mut vals = 0usize;
                            for &v in &b {
                                if seen[v as usize] == 0 {
                                    seen[v as usize] = 1;
                                    vals += 1;
                                }
                            }
                            if vals > 1 {
                                detailed += 1;
                            }
                            if vals > 4 {
                                over += 1;
                            }
                        }
                        bx += 16;
                    }
                    by += 16;
                }
                bz += 16;
            }
        } else {
            c.partial.push(format!(
                "cost: {total} bricks exceeds budget ({})",
                c.opts.budget
            ));
        }
        let measured = if total <= c.opts.budget {
            format!(
                "; {detailed} detailed bricks of {total}, {over} with >4 values (8 atlas units instead of 2)"
            )
        } else {
            String::new()
        };
        let seed_note = if compiled.reads_seed {
            ""
        } else {
            "; does not read seed (single variant suffices for scatter)"
        };
        c.add(Issue {
            kind: IssueKind::Cost,
            severity: Severity::Info,
            subject: name.clone(),
            message: format!("{} nodes{measured}{seed_note}", compiled.nodes),
            cells: None,
            world: None,
            amount: Some(detailed as f64),
            other: None,
            fix: None,
        });
    }

    let search_lo = [
        ((compiled.extent[0][0] * scale).floor() as i32).clamp(-4096, 0) & !15,
        ((compiled.extent[0][1] * scale).floor() as i32).clamp(-4096, 0) & !15,
        ((compiled.extent[0][2] * scale).floor() as i32).clamp(-4096, 0) & !15,
    ];
    let search_hi = [
        ((compiled.extent[1][0] * scale).ceil() as i32)
            .max(dims[0])
            .min(dims[0] + 4096),
        ((compiled.extent[1][1] * scale).ceil() as i32)
            .max(dims[1])
            .min(dims[1] + 4096),
        ((compiled.extent[1][2] * scale).ceil() as i32)
            .max(dims[2])
            .min(dims[2] + 4096),
    ];
    let search_dims = IVec3::new(
        search_hi[0] - search_lo[0],
        search_hi[1] - search_lo[1],
        search_hi[2] - search_lo[2],
    );
    let Some(occ) = generator_bounds(
        &compiled,
        search_dims,
        PartFilter::All,
        IVec3::from_array(search_lo),
    ) else {
        c.add(Issue {
            kind: IssueKind::Empty,
            severity: Severity::Error,
            subject: name,
            message: "Document contains no solid matter".into(),
            cells: None,
            world: None,
            amount: None,
            other: None,
            fix: None,
        });
        return c.finish();
    };

    let below = [(-occ.lo[0]).max(0), (-occ.lo[1]).max(0), (-occ.lo[2]).max(0)];
    let above = [
        (occ.hi[0] - dims[0]).max(0),
        (occ.hi[1] - dims[1]).max(0),
        (occ.hi[2] - dims[2]).max(0),
    ];
    let size = [
        occ.hi[0] - occ.lo[0],
        occ.hi[1] - occ.lo[1],
        occ.hi[2] - occ.lo[2],
    ];
    let root_pos = doc
        .root
        .get("transform")
        .and_then(|t| t.get("position"))
        .and_then(Value::as_array)
        .filter(|a| a.len() == 3)
        .map_or([0.0, 0.0, 0.0], |a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            ]
        });

    if below.iter().any(|&v| v > 0) || above.iter().any(|&v| v > 0) {
        let mut faces = Vec::new();
        for a in 0..3 {
            if below[a] > 0 {
                faces.push(format!("{} cm on -{}", fmt_num(below[a] as f64), AXES[a]));
            }
            if above[a] > 0 {
                faces.push(format!("{} cm on +{}", fmt_num(above[a] as f64), AXES[a]));
            }
        }
        let max_over = below.into_iter().chain(above).max().unwrap_or(0) as f64;
        let fix = if (0..3).all(|a| size[a] <= dims[a]) {
            let mv = [
                (below[0] - above[0]) as f64,
                (below[1] - above[1]) as f64,
                (below[2] - above[2]) as f64,
            ];
            let mv_cells = [round3(mv[0] / scale), round3(mv[1] / scale), round3(mv[2] / scale)];
            let set = if doc.edits.is_empty() {
                Some(FixSet {
                    path: "root.transform.position".into(),
                    value: serde_json::json!([
                        round3(root_pos[0] + mv_cells[0]),
                        round3(root_pos[1] + mv_cells[1]),
                        round3(root_pos[2] + mv_cells[2]),
                    ]),
                })
            } else {
                None
            };
            Fix {
                message: format!("shift geometry {}", move_text(mv)),
                move_by: Some(mv_cells),
                unit: Some("cells".into()),
                set,
            }
        } else {
            let new_max = [
                ((dims[0].max(occ.hi[0] + below[0])) as f64 / scale).ceil() as i32,
                ((dims[1].max(occ.hi[1] + below[1])) as f64 / scale).ceil() as i32,
                ((dims[2].max(occ.hi[2] + below[2])) as f64 / scale).ceil() as i32,
            ];
            let has_below = below.iter().any(|&v| v > 0);
            let mv = [below[0] as f64, below[1] as f64, below[2] as f64];
            let mv_cells = [round3(mv[0] / scale), round3(mv[1] / scale), round3(mv[2] / scale)];
            let extra = if has_below {
                format!(" and shift geometry {}", move_text(mv))
            } else {
                String::new()
            };
            Fix {
                message: format!("enlarge bounds.max to {:?}{extra}", new_max),
                move_by: if has_below { Some(mv_cells) } else { None },
                unit: if has_below { Some("cells".into()) } else { None },
                set: Some(FixSet {
                    path: "bounds.max".into(),
                    value: serde_json::json!(new_max),
                }),
            }
        };
        c.add(Issue {
            kind: IssueKind::Overflow,
            severity: Severity::Error,
            subject: name.clone(),
            message: format!(
                "Matter overflows declared bounds [0, 0, 0] -> {:?}: {} (occupied {})",
                dims,
                faces.join(", "),
                box_text(occ)
            ),
            cells: Some(occ),
            world: None,
            amount: Some(max_over),
            other: None,
            fix: Some(fix),
        });
    } else if occ.lo.iter().any(|&v| v > 0) || (0..3).any(|a| occ.hi[a] < dims[a]) {
        let mut faces = Vec::new();
        for a in 0..3 {
            if occ.lo[a] > 0 {
                faces.push(format!("{} cm on -{}", fmt_num(occ.lo[a] as f64), AXES[a]));
            }
            if occ.hi[a] < dims[a] {
                faces.push(format!(
                    "{} cm on +{}",
                    fmt_num((dims[a] - occ.hi[a]) as f64),
                    AXES[a]
                ));
            }
        }
        let tight_max = [
            (size[0] as f64 / scale).ceil() as i32,
            (size[1] as f64 / scale).ceil() as i32,
            (size[2] as f64 / scale).ceil() as i32,
        ];
        let mv = [-occ.lo[0] as f64, -occ.lo[1] as f64, -occ.lo[2] as f64];
        let shifted = occ.lo.iter().any(|&v| v != 0);
        let mv_cells = [round3(mv[0] / scale), round3(mv[1] / scale), round3(mv[2] / scale)];
        let extra = if shifted {
            format!(" and shift geometry {}", move_text(mv))
        } else {
            String::new()
        };
        let wasted = (dims[0] as i64 * dims[1] as i64 * dims[2] as i64)
            - (size[0] as i64 * size[1] as i64 * size[2] as i64);
        c.add(Issue {
            kind: IssueKind::Margin,
            severity: Severity::Info,
            subject: name.clone(),
            message: format!(
                "Declared bounds larger than occupied matter: {} empty",
                faces.join(", ")
            ),
            cells: Some(occ),
            world: None,
            amount: Some(wasted as f64),
            other: None,
            fix: Some(Fix {
                message: format!("shrink bounds.max to {:?}{extra}", tight_max),
                move_by: if shifted { Some(mv_cells) } else { None },
                unit: if shifted { Some("cells".into()) } else { None },
                set: Some(FixSet {
                    path: "bounds.max".into(),
                    value: serde_json::json!(tight_max),
                }),
            }),
        });
    }

    let is_surface = doc
        .fill
        .as_ref()
        .and_then(|f| f.get("mode"))
        .and_then(Value::as_str)
        == Some("surface");
    let mut src = GeneratorSource::new(&compiled, IVec3::from_array(dims), IVec3::ZERO);
    if is_surface {
        c.partial
            .push("parts and thinness: surface-mode document (1-cell shell)".into());
    } else {
        match matter_of(&mut src, c.opts.budget) {
            Err(reason) => c.partial.push(format!("parts and thinness: {reason}")),
            Ok(m) => {
                check_detached(&mut c, &m, scale, "cells");
                if thin_n > 1 {
                    check_thin(&mut c, &m, thin_n);
                }
            }
        }
    }

    let anchors: Vec<(String, [f64; 3], [f64; 3])> = document_anchors(doc, scale)
        .into_iter()
        .map(|(k, a)| {
            (
                k,
                [
                    a.position[0] / VOXEL,
                    a.position[1] / VOXEL,
                    a.position[2] / VOXEL,
                ],
                a.axis,
            )
        })
        .collect();
    check_anchors(
        &mut c,
        &mut src,
        &anchors,
        |p| [p[0] / scale, p[1] / scale, p[2] / scale],
        "",
    );

    c.finish()
}

fn object_checks(
    c: &mut Collector,
    obj: &mut BuiltObject,
    desc: Option<&SceneDescription>,
) {
    let thin_n = c.opts.thin.min(8);
    let subj = c.subject.clone();
    let vol = obj.materialize().clone();
    match matter_of_volume(&vol, c.opts.budget) {
        Err(reason) => c
            .partial
            .push(format!("{subj}: parts and thinness: {reason}")),
        Ok(m) => {
            if m.boxes.is_empty() && m.mixed.is_empty() {
                c.add(Issue {
                    kind: IssueKind::Empty,
                    severity: Severity::Warning,
                    subject: subj,
                    message: format!("Object '{}' contains no solid matter", c.subject),
                    cells: None,
                    world: None,
                    amount: None,
                    other: None,
                    fix: None,
                });
                return;
            }
            check_detached(c, &m, 1.0, "m");
            if thin_n > 1 {
                check_thin(c, &m, thin_n);
            }
        }
    }

    if let (Some(pf_name), Some(d)) = (obj.prefab.as_deref(), desc) {
        if let Some(Prefab::Document(doc)) = d.prefabs.get(pf_name) {
            let scale = obj.scale;
            let anchors: Vec<(String, [f64; 3], [f64; 3])> = document_anchors(doc, scale)
                .into_iter()
                .map(|(k, a)| {
                    (
                        k,
                        [
                            a.position[0] / VOXEL,
                            a.position[1] / VOXEL,
                            a.position[2] / VOXEL,
                        ],
                        a.axis,
                    )
                })
                .collect();
            let mut src = VolumeSource::new(&vol);
            check_anchors(
                c,
                &mut src,
                &anchors,
                |p| [p[0] / scale, p[1] / scale, p[2] / scale],
                &format!("prefabs.{pf_name}."),
            );
        }
    }
}

/// Run diagnostic checks on a single materialized [`BuiltObject`] (`reportObject` parity).
pub fn report_object(
    obj: &mut BuiltObject,
    desc: Option<&SceneDescription>,
    mut options: ReportOptions,
) -> Report {
    if options.name == "document" {
        options.name = obj.id.clone();
    }
    let mut c = Collector::new(obj.id.clone(), options);
    object_checks(&mut c, obj, desc);
    c.finish()
}

// ============================================================================
// World / multi-object overlap and floating checks (`reportWorld` parity)
// ============================================================================

struct BodyInfo {
    idx: usize,
    id: String,
    mode: ObjectMode,
    rests_on: Option<String>,
    pos: [f64; 3],
    rot: DQuat,
    dims: [i32; 3],
    cells: CellBox,
    min: [f64; 3],
    max: [f64; 3],
    r_mat: [f64; 9],
}

fn rot_matrix(q: DQuat) -> [f64; 9] {
    let cx = q * DVec3::X;
    let cy = q * DVec3::Y;
    let cz = q * DVec3::Z;
    [cx.x, cy.x, cz.x, cx.y, cy.y, cz.y, cx.z, cy.z, cz.z]
}

fn around_solid(v: &tp_voxel::SparseVolume, x: i32, y: i32, z: i32) -> bool {
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if v.get(x + dx, y + dy, z + dz) != 0 {
                    return true;
                }
            }
        }
    }
    false
}

struct OverlapResult {
    n: usize,
    min: [f64; 3],
    max: [f64; 3],
}

fn overlap_of(
    a: &BodyInfo,
    va: &tp_voxel::SparseVolume,
    b: &BodyInfo,
    vb: &tp_voxel::SparseVolume,
    shift: [f64; 3],
    margin: bool,
    budget_left: &mut isize,
) -> Option<OverlapResult> {
    let m = if margin { VOXEL } else { 0.0 };
    let lo = [
        (a.min[0] + shift[0]).max(b.min[0] - m),
        (a.min[1] + shift[1]).max(b.min[1] - m),
        (a.min[2] + shift[2]).max(b.min[2] - m),
    ];
    let hi = [
        (a.max[0] + shift[0]).min(b.max[0] + m),
        (a.max[1] + shift[1]).min(b.max[1] + m),
        (a.max[2] + shift[2]).min(b.max[2] + m),
    ];
    let mut out = OverlapResult {
        n: 0,
        min: [f64::INFINITY; 3],
        max: [f64::NEG_INFINITY; 3],
    };
    if lo[0] >= hi[0] || lo[1] >= hi[1] || lo[2] >= hi[2] {
        return Some(out);
    }
    let ra = &a.r_mat;
    let rb = &b.r_mat;
    let mut clo = [f64::INFINITY; 3];
    let mut chi = [f64::NEG_INFINITY; 3];
    for k in 0..8 {
        let wx = (if k & 1 != 0 { hi[0] } else { lo[0] }) - shift[0] - a.pos[0];
        let wy = (if k & 2 != 0 { hi[1] } else { lo[1] }) - shift[1] - a.pos[1];
        let wz = (if k & 4 != 0 { hi[2] } else { lo[2] }) - shift[2] - a.pos[2];
        for r in 0..3 {
            let l = (ra[r] * wx + ra[3 + r] * wy + ra[6 + r] * wz) / VOXEL;
            clo[r] = clo[r].min(l);
            chi[r] = chi[r].max(l);
        }
    }
    let c0 = [
        a.cells.lo[0].max(clo[0].floor() as i32 - 1),
        a.cells.lo[1].max(clo[1].floor() as i32 - 1),
        a.cells.lo[2].max(clo[2].floor() as i32 - 1),
    ];
    let c1 = [
        a.cells.hi[0].min(chi[0].ceil() as i32 + 1),
        a.cells.hi[1].min(chi[1].ceil() as i32 + 1),
        a.cells.hi[2].min(chi[2].ceil() as i32 + 1),
    ];
    let mut mat_m = [0.0f64; 9];
    for r in 0..3 {
        for k in 0..3 {
            mat_m[3 * r + k] = rb[r] * ra[k] + rb[3 + r] * ra[3 + k] + rb[6 + r] * ra[6 + k];
        }
    }
    let d = [
        a.pos[0] + shift[0] - b.pos[0],
        a.pos[1] + shift[1] - b.pos[1],
        a.pos[2] + shift[2] - b.pos[2],
    ];
    let t = [
        rb[0] * d[0] + rb[3] * d[1] + rb[6] * d[2],
        rb[1] * d[0] + rb[4] * d[1] + rb[7] * d[2],
        rb[2] * d[0] + rb[5] * d[1] + rb[8] * d[2],
    ];

    for bz in (c0[2] >> 4)..=((c1[2] - 1) >> 4) {
        for by in (c0[1] >> 4)..=((c1[1] - 1) >> 4) {
            for bx in (c0[0] >> 4)..=((c1[0] - 1) >> 4) {
                let bk = tp_voxel::BrickKey::new(bx as u32, by as u32, bz as u32);
                let detailed = va.bricks.get(&bk);
                let uniform = if detailed.is_none() {
                    va.uniform_at(bk)
                } else {
                    0
                };
                if detailed.is_none() && uniform == 0 {
                    continue;
                }
                let x0 = c0[0].max(bx * 16);
                let x1 = c1[0].min((bx * 16 + 16).min(a.dims[0]));
                let y0 = c0[1].max(by * 16);
                let y1 = c1[1].min((by * 16 + 16).min(a.dims[1]));
                let z0 = c0[2].max(bz * 16);
                let z1 = c1[2].min((bz * 16 + 16).min(a.dims[2]));
                for z in z0..z1 {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            if let Some(br) = detailed {
                                if br.cells[(x & 15) as usize
                                    + 16 * ((y & 15) as usize + 16 * (z & 15) as usize)]
                                    == 0
                                {
                                    continue;
                                }
                            }
                            *budget_left -= 1;
                            if *budget_left < 0 {
                                return None;
                            }
                            let px = (x as f64 + 0.5) * VOXEL;
                            let py = (y as f64 + 0.5) * VOXEL;
                            let pz = (z as f64 + 0.5) * VOXEL;
                            let ix = ((mat_m[0] * px + mat_m[1] * py + mat_m[2] * pz + t[0])
                                / VOXEL)
                                .floor() as i32;
                            let iy = ((mat_m[3] * px + mat_m[4] * py + mat_m[5] * pz + t[1])
                                / VOXEL)
                                .floor() as i32;
                            let iz = ((mat_m[6] * px + mat_m[7] * py + mat_m[8] * pz + t[2])
                                / VOXEL)
                                .floor() as i32;
                            let hit = vb.get(ix, iy, iz) != 0
                                || (margin && around_solid(vb, ix, iy, iz));
                            if !hit {
                                continue;
                            }
                            out.n += 1;
                            for r in 0..3 {
                                let w = a.pos[r]
                                    + ra[3 * r] * px
                                    + ra[3 * r + 1] * py
                                    + ra[3 * r + 2] * pz;
                                out.min[r] = out.min[r].min(w - VOXEL * 0.5);
                                out.max[r] = out.max[r].max(w + VOXEL * 0.5);
                            }
                        }
                    }
                }
            }
        }
    }
    Some(out)
}

fn separation(
    a: &BodyInfo,
    va: &tp_voxel::SparseVolume,
    b: &BodyInfo,
    vb: &tp_voxel::SparseVolume,
    first: &OverlapResult,
    budget_left: &mut isize,
) -> Option<[f64; 3]> {
    let mut best: Option<[f64; 3]> = None;
    let mut best_len = f64::INFINITY;
    for &(axis, sign) in &[(1usize, 1.0f64), (1, -1.0), (0, 1.0), (0, -1.0), (2, 1.0), (2, -1.0)] {
        let apart = if sign > 0.0 {
            b.max[axis] - a.min[axis]
        } else {
            a.max[axis] - b.min[axis]
        };
        let mut s = first.max[axis] - first.min[axis];
        for _ in 0..6 {
            if s >= apart {
                break;
            }
            let mut shift = [0.0; 3];
            shift[axis] = sign * ((s / VOXEL - 1e-9).ceil()) * VOXEL;
            let Some(ov) = overlap_of(a, va, b, vb, shift, false, budget_left) else {
                return best;
            };
            if ov.n == 0 {
                break;
            }
            s += ov.max[axis] - ov.min[axis];
        }
        let len = ((s.min(apart) / VOXEL - 1e-9).ceil()) * VOXEL;
        if len < best_len - 1e-9 {
            best_len = len;
            let mut mv = [0.0; 3];
            mv[axis] = sign * len;
            best = Some(mv);
        }
    }
    best
}

/// Run full world-level diagnostics across all built objects (`reportWorld` parity).
pub fn report_scene_objects<F>(
    objects: &mut [BuiltObject],
    desc: Option<&SceneDescription>,
    mut terrain_height: Option<F>,
    mut options: ReportOptions,
) -> Report
where
    F: FnMut(f64, f64) -> Option<f64>,
{
    if options.name == "document" {
        options.name = "world".into();
    }
    let tol = options.tolerance;
    let mut budget_left = options.cells as isize;
    let mut c = Collector::new(options.name.clone(), options.clone());
    let mut bodies: Vec<BodyInfo> = Vec::new();

    for (idx, obj) in objects.iter_mut().enumerate() {
        let mut own = Collector::new(obj.id.clone(), options.clone());
        object_checks(&mut own, obj, desc);
        c.issues.extend(own.issues);
        c.partial.extend(own.partial);
        let pose = Pose::new(obj.position, obj.rotation);
        let vol = obj.materialize();
        if let Some(b) = occupied_bounds(vol, &pose, PartFilter::All) {
            bodies.push(BodyInfo {
                idx,
                id: obj.id.clone(),
                mode: obj.mode,
                rests_on: obj.rests_on.clone(),
                pos: obj.position,
                rot: obj.rotation,
                dims: obj.dims,
                cells: b.cells,
                min: b.world_min,
                max: b.world_max,
                r_mat: rot_matrix(obj.rotation),
            });
        }
    }

    let volume_of = |b: &BodyInfo| {
        (b.max[0] - b.min[0]) * (b.max[1] - b.min[1]) * (b.max[2] - b.min[2])
    };
    let near = |a: &BodyInfo, b: &BodyInfo, m: f64| {
        (0..3).all(|k| a.min[k] < b.max[k] + m && b.min[k] < a.max[k] + m)
    };
    let mut touching: FxHashSet<usize> = FxHashSet::default();

    for i in 0..bodies.len() {
        for j in (i + 1)..bodies.len() {
            let (mut a_i, mut b_i) = (i, j);
            if !near(&bodies[a_i], &bodies[b_i], VOXEL) {
                continue;
            }
            if bodies[b_i].rests_on.as_deref() == Some(bodies[a_i].id.as_str())
                || (bodies[a_i].rests_on.as_deref() != Some(bodies[b_i].id.as_str())
                    && volume_of(&bodies[b_i]) < volume_of(&bodies[a_i]))
            {
                std::mem::swap(&mut a_i, &mut b_i);
            }
            let a = &bodies[a_i];
            let b = &bodies[b_i];
            let va = objects[a.idx].volume.as_ref().unwrap();
            let vb = objects[b.idx].volume.as_ref().unwrap();
            let Some(ov) = overlap_of(a, va, b, vb, [0.0; 3], false, &mut budget_left) else {
                c.partial.push(format!(
                    "overlaps: cell budget ({}) reached ({}, {})",
                    options.cells, a.id, b.id
                ));
                continue;
            };
            if ov.n == 0 {
                continue;
            }
            touching.insert(a_i);
            touching.insert(b_i);
            let mv = separation(a, va, b, vb, &ov, &mut budget_left);
            let severity = if a.mode == ObjectMode::Static && b.mode == ObjectMode::Static {
                Severity::Warning
            } else {
                Severity::Error
            };
            let wmin = [round3(ov.min[0]), round3(ov.min[1]), round3(ov.min[2])];
            let wmax = [round3(ov.max[0]), round3(ov.max[1]), round3(ov.max[2])];
            c.add(Issue {
                kind: IssueKind::Overlap,
                severity,
                subject: a.id.clone(),
                other: Some(b.id.clone()),
                message: format!(
                    "{} and {} overlap ({} cells, {:?} -> {:?} m)",
                    a.id, b.id, ov.n, wmin, wmax
                ),
                cells: None,
                world: Some(WorldBox {
                    min: wmin,
                    max: wmax,
                }),
                amount: Some(ov.n as f64),
                fix: mv.map(|m| Fix {
                    message: format!(
                        "shift {} {}",
                        a.id,
                        move_text([m[0] / VOXEL, m[1] / VOXEL, m[2] / VOXEL])
                    ),
                    move_by: Some([round3(m[0]), round3(m[1]), round3(m[2])]),
                    unit: Some("m".into()),
                    set: None,
                }),
            });
        }
    }

    let jointed: FxHashSet<String> = desc
        .and_then(|d| d.joints.as_ref())
        .map(|list| {
            list.iter()
                .flat_map(|j| {
                    [
                        j.get("a").and_then(Value::as_str).map(String::from),
                        j.get("b").and_then(Value::as_str).map(String::from),
                    ]
                    .into_iter()
                    .flatten()
                })
                .collect()
        })
        .unwrap_or_default();

    for (a_i, a) in bodies.iter().enumerate() {
        if a.mode != ObjectMode::Static || touching.contains(&a_i) || jointed.contains(&a.id) {
            continue;
        }
        let up = a.rot * DVec3::Y;
        if (up.y - 1.0).abs() > 1e-3 {
            c.partial
                .push(format!("{}: tilted object, support check skipped", a.id));
            continue;
        }
        let va = objects[a.idx].volume.as_ref().unwrap();
        let mut touches = false;
        for (b_i, b) in bodies.iter().enumerate() {
            if b_i == a_i || !near(a, b, VOXEL) {
                continue;
            }
            let vb = objects[b.idx].volume.as_ref().unwrap();
            match overlap_of(a, va, b, vb, [0.0; 3], true, &mut budget_left) {
                None => {
                    touches = true;
                    break;
                }
                Some(ov) if ov.n > 0 => {
                    touches = true;
                    break;
                }
                _ => {}
            }
        }
        if touches {
            continue;
        }
        // Sample lowest cells per brick column to measure vertical gap to terrain or objects below.
        let mut points: Vec<[f64; 3]> = Vec::new();
        let cols_x = ((a.cells.hi[0] - a.cells.lo[0] + 15) >> 4).max(1) as usize;
        let cols_z = ((a.cells.hi[2] - a.cells.lo[2] + 15) >> 4).max(1) as usize;
        let stride = (((cols_x * cols_z) as f64 / 1024.0).sqrt().ceil() as i32).max(1);
        let mut bz = a.cells.lo[2] >> 4;
        while bz <= (a.cells.hi[2] - 1) >> 4 {
            let mut bx = a.cells.lo[0] >> 4;
            while bx <= (a.cells.hi[0] - 1) >> 4 {
                for by in (a.cells.lo[1] >> 4)..=((a.cells.hi[1] - 1) >> 4) {
                    let bk = tp_voxel::BrickKey::new(bx as u32, by as u32, bz as u32);
                    if va.uniform_at(bk) != 0 {
                        let bx0 = (bx * 16) as f64;
                        let bx1 = a.dims[0].min(bx * 16 + 16) as f64;
                        let bz0 = (bz * 16) as f64;
                        let bz1 = a.dims[2].min(bz * 16 + 16) as f64;
                        points.push([(bx0 + bx1) * 0.5, (by * 16) as f64, (bz0 + bz1) * 0.5]);
                        break;
                    }
                    if let Some(br) = va.bricks.get(&bk) {
                        'brick_low: for y in 0..16 {
                            for z in 0..16 {
                                for x in 0..16 {
                                    if br.cells[x + 16 * y + 256 * z] != 0 {
                                        points.push([
                                            (bx * 16 + x as i32) as f64 + 0.5,
                                            (by * 16 + y as i32) as f64,
                                            (bz * 16 + z as i32) as f64 + 0.5,
                                        ]);
                                        break 'brick_low;
                                    }
                                }
                            }
                        }
                        break;
                    }
                }
                bx += stride;
            }
            bz += stride;
        }

        let pose_a = Pose::new(a.pos, a.rot);
        let mut gap = f64::INFINITY;
        let mut under = String::new();
        for p in &points {
            let w = pose_a.local_to_world([p[0] * VOXEL, p[1] * VOXEL, p[2] * VOXEL]);
            if let Some(ref mut th) = terrain_height {
                if let Some(g) = th(w[0], w[2]) {
                    if g - w[1] > -tol * VOXEL {
                        gap = 0.0;
                        break;
                    }
                    if w[1] - g < gap {
                        gap = w[1] - g;
                        under = "terrain".into();
                    }
                }
            }
            // Raycast downward up to 30 m against other bodies' volumes.
            for (b_i, b) in bodies.iter().enumerate() {
                if b_i == a_i {
                    continue;
                }
                if w[0] < b.min[0] || w[0] > b.max[0] || w[2] < b.min[2] || w[2] > b.max[2] {
                    continue;
                }
                if b.max[1] > w[1] + 1e-4 || w[1] - b.max[1] > 30.0 {
                    continue;
                }
                let pose_b = Pose::new(b.pos, b.rot);
                let lb = pose_b.world_to_local([w[0], b.max[1], w[2]]);
                let lx = (lb[0] / VOXEL).floor() as i32;
                let lz = (lb[2] / VOXEL).floor() as i32;
                let vb = objects[b.idx].volume.as_ref().unwrap();
                if lx >= 0 && lz >= 0 && lx < b.dims[0] && lz < b.dims[2] {
                    let top_y = vb.column_top(lx, lz, None);
                    if top_y > 0 {
                        let hit_y = pose_b.local_to_world([lb[0], top_y as f64 * VOXEL, lb[2]])[1];
                        let dist = w[1] - hit_y;
                        if dist >= -tol * VOXEL && dist < gap {
                            gap = dist.max(0.0);
                            under = b.id.clone();
                        }
                    }
                }
            }
        }
        if gap <= tol * VOXEL {
            continue;
        }
        let down = round3(gap);
        if gap.is_finite() {
            c.add(Issue {
                kind: IssueKind::Floating,
                severity: Severity::Warning,
                subject: a.id.clone(),
                other: Some(under.clone()),
                message: format!(
                    "{} is floating {} cm above {}, touching nothing",
                    a.id,
                    fmt_num(gap / VOXEL),
                    under
                ),
                cells: None,
                world: Some(WorldBox {
                    min: [round3(a.min[0]), round3(a.min[1]), round3(a.min[2])],
                    max: [round3(a.max[0]), round3(a.max[1]), round3(a.max[2])],
                }),
                amount: Some(round3(gap / VOXEL)),
                fix: Some(Fix {
                    message: format!("shift {} {}", a.id, move_text([0.0, -down / VOXEL, 0.0])),
                    move_by: Some([0.0, round3(-down), 0.0]),
                    unit: Some("m".into()),
                    set: None,
                }),
            });
        } else {
            c.add(Issue {
                kind: IssueKind::Floating,
                severity: Severity::Info,
                subject: a.id.clone(),
                other: None,
                message: format!(
                    "{} touches nothing and has nothing within 30 m below it (world ground?)",
                    a.id
                ),
                cells: None,
                world: None,
                amount: None,
                fix: None,
            });
        }
    }

    c.finish()
}
