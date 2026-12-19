
struct Relief {
  base: f32, amplitude: f32, wavelength: f32, cosd: f32,
  sind: f32, warp: f32, roughness: f32, lee: f32,
  phase: f32, ripples: f32, rippleLength: f32, mountains: f32,
  mountainScale: f32, surfaceDepth: f32, soilDepth: f32, steepSlope: f32,
  octaves: i32, mountainOctaves: i32, seedNoise: i32, seedRidges: i32,
  seedBends: i32, surface: i32, under: i32, soil: i32,
  steepSurface: i32, strataCount: i32, count: i32, caves: i32,
  strataUpTo: vec4f, strataSurface: vec4i,
  // Caves: roof, depth, fade, K; chambers threshold and scales; tunnels width and scales; entrances.
  roof: f32, depth: f32, fade: f32, K: f32,
  chOn: i32, chThreshold: f32, cx: f32, cy: f32,
  tuOn: i32, tuWidth: f32, tx: f32, ty: f32,
  enOn: i32, enThreshold: f32, enScale: f32, enRamp: f32,
  enSeed: i32, extentOn: i32, extentMin: vec2i,
  // (craterRec: offset of the craters' records in the batch, phase 14)
  extentMax: vec2i, outside: i32, craterRec: u32,
  // Offsets (words) in the batch buffer: per-node info, instances, carves; in the static buffer: the
  // variants' descriptors.
  infoOff: u32, instOff: u32, carveOff: u32, descOff: u32,
  // The pyramid (procedural.js, pyramidAt): x, z, half side, apex height; top, step, base altitude.
  pyr: vec4f, pyr2: vec4f,
  // (craterOff: offset of the nodes' lists of craters in the batch, phase 14)
  pyrOn: i32, pyrSeed: i32, pyrMat: i32, craterOff: u32,
  // The rivers' beds (procedural.js, riverSegments): four vec4 per segment (x0, z0 in whole voxels, y0, half width; x1 - x0, z1 - z0, y1,
  // bank; directions of its neighbours at its ends; levee, crest, bed matter, the parts of x0 and z0 in 16 bits each), MAX_RIVER_SEGMENTS at most (phase 41.7: its size from the constant; written
  // 512 by hand when it was 128, raising it shifted everything after the rivers, the GPU read the heightmap's offsets wrong and a dispatch
  // never ended: every device lost, the screen black for seconds).
  riverN: i32, undulation: f32, undulationScale: f32, mounds: f32,
  moundScale: f32, snow: f32, snowFloor: f32, snowMatter: i32,
  snowSlope: f32, coverOn: u32, ruleCount: i32, zoneCount: i32,
  river: array<vec4f, 2048>,
  // (phase 39.8) The rules of a column's top, soil and under (procedural.ts, surfaceRuleWords): 4 vec4 each.
  rules: array<vec4i, 384>,
  // (the zones' grids (zones.ts): x0, z0, nx, nz; cell, offset of its bytes, dither step, offset of its pyramid; the scene's, then those
  // its displacement reads)
  zoneHead: array<vec4i, 224>,
  // (the relief given by data, heightmap.ts: its grid's first node x0, z0 and nodes nx, nz; its step, its mode (0 none, 1 added, 2 in
  // place of the noises), the offsets in `heights` of its pyramid and of its nodes' differences; read by tiles (TILED), where the batch tells
  // its nodes' tiles and where the bytes of their zones begin)
  hm: vec4i,
  hm2: vec4i,
  // (the relief's curves, relief-curves.ts: their count; per curve its points' count and its zone (-1: none); their periods; their
  // points, two to a vec4)
  cv: vec4i,
  curveHead: array<vec4i, 4>,
  curvePeriod: vec4f,
  curvePts: array<vec4f, 32>,
  // (the overhangs, procedural.ts: on, their zone, top, depth (voxels); across, up (voxels), the threshold in the noise's range, the seed;
  // the largest cell that carves, the octaves)
  ov: vec4i,
  ov2: vec4i,
  ov3: vec4i,
  // (phase 41: the scatter's band per level, voxels: lowest and highest base, deepest sink, tallest variant; none when x >= y. Levels 0 to
  // 10, of the rules each leaves out (41.2, ChunkJob.scatterDrops, scatterBand); 11, of every rule for the nodes coarser than the
  // stamping, ChunkJob.farBand)
  far: array<vec4f, 12>,
  // (the far canopy, the port's own (Session 39): its rules' count, the first level it draws, the first whose plants too small for the stamping
  // colour the ground; per rule three vec4: its crowns a square
  // metre, its lowest and highest base (voxels over the origin), its sink; its crown's mean bottom and top over its base, its zone (-1
  // none, its index, 256 more: kept out of it), its crown's entry; its crown's widest, its largest dimension (voxels))
  canopy: vec4i,
  canopyRule: array<vec4f, 288>,
  // (per rule: the entries of the ground it grows on, four a word, none: any; the least and the most its ground rises a cell)
  canopyOn: array<vec4u, 96>,
  // (the relief displaced in volume, displacement.rs: its recipes' count, how far they move the surface across; then per recipe its frame,
  // five vec4: its zone, the one it keeps out of, the two that tell which way its walls face; its turn's cosine and sine, its beds' dips; its
  // fissures' bends, how long and how far; its seed, its first rule, how many of its walls, the largest of their smallest sizes; the zone of
  // its slabs (-1: none), how many rules of them after the others, how far down they cut the ground and how far over it they stand)
  dsp: vec4i,
  dspFrame: array<vec4i, 60>,
  // (per rule four vec4: its shape, its sizes, its depth; how irregular, its tilt, its fissures' width and depth; its wear, its octaves, its
  // seed, its smallest size; how it leans, how much of the wall it leaves)
  dspRule: array<vec4i, 256>,
  // (the map's shape between its nodes: 0 its spline, 1 straight, 2 two triangles a cell; whether it has a border, its height and how far
  // out it is reached; the fine noise over a map in place of the noises; hm3.z: the zones of each tile of a given relief)
  hm3: vec4i,
  hm4: vec4f,
  // (far from the origin, farTimes: the relief's scales, each in three parts, 11 bits, 11 more and the rest of the processor's f64: the
  // noises' 1/48; the dunes' cos and sin over their wavelength, 1 and 2.3 over it; the swells' f/2, f, 2.1 f, 4.3 f; the mounds' 1 over
  // their scale; the ripples' cos and sin over their length; the mountains' octaves, 12 at most; the caves' entrances', the snow's; the
  // chambers' four octaves, the tunnels' 3.2 and 0.5 across)
  scales: array<vec4f, 32>,
  // (sinTurn: the sine and cosine of each 64th of a turn, two to a vec4)
  turn: array<vec4f, 32>,
  // (altitudeIn: per rule the dip of its beds along x and z, over its period if it has one, in three parts as the scales)
  dips: array<vec4f, 128>,
  // (phase 40, the inclusions: on, the offset of their spheres in the batch, the largest cell that shows them, their count; per inclusion
  // its matter, its rim's, whether it outcrops; its hosts, 256 bits each; the hosts of them all)
  inc: vec4i,
  incHead: array<vec4i, 8>,
  incHosts: array<vec4u, 16>,
  incAll: array<vec4u, 2>,
  // (per inclusion its entries, 8 at most: a sphere's core takes the one it drew)
  incMat: array<vec4i, 16>,
};
@group(0) @binding(0) var<uniform> R: Relief;
// The batch: nodes (k, bx, by, bz), then per node its info (first instance, instances, carve, flags; first of its craters in
// the lists, their number, 2 unused), the instances, the carves, the lists of craters, the craters (R.infoOff, R.instOff,
// R.carveOff, R.craterOff, R.craterRec).
@group(0) @binding(1) var<storage, read> batch: array<u32>;
// Per node 1 280 words: its cells (1 024, four per word), then its normals (256, two per word).
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
// Static data: the permutations of the 8 gradient noises (512 each: chambers' 4 octaves, tunnels a, b,
// wiggle, width), then the variants of the scattered objects (R.descOff).
@group(0) @binding(3) var<storage, read> statics: array<u32>;
// Four fields of the control points of each node of 1 to 4 cm (up to 10³ per node).
@group(0) @binding(4) var<storage, read_write> corners: array<f32>;
// (phase 39.8: the zones' grids, a byte a node, four a word)
@group(0) @binding(5) var<storage, read> zones: array<u32>;
// (phase 39.8: the grid of heights given by data, its nodes then its pyramid of min and max)
@group(0) @binding(6) var<storage, read> heights: array<f32>;
const PI = 3.141592653589793;
// Node i of the batch: level k, bx, by, bz.
fn nodeAt(i: u32) -> vec4i { return vec4i(bitcast<i32>(batch[4u * i]), bitcast<i32>(batch[4u * i + 1u]), bitcast<i32>(batch[4u * i + 2u]), bitcast<i32>(batch[4u * i + 3u])); }
const CAVE_STEP = 8.0;
const OCT = array<f32, 4>(1.0, 0.5, 0.25, 0.12);
const FREQ = array<f32, 4>(1.0, 2.1, 4.4, 9.3);
var<private> GX: array<f32, 16> = array<f32, 16>(1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0);
var<private> GY: array<f32, 16> = array<f32, 16>(1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1);
var<private> GZ: array<f32, 16> = array<f32, 16>(0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1);
var<workgroup> H: array<f32, 324>;
// Columns of the pyramid (it rises above the relief there): 1, else 0.
var<workgroup> BU: array<u32, 324>;
var<workgroup> builtCount: atomic<u32>;
var<workgroup> packed: array<atomic<u32>, 1024>;
// (phase 34.1) The cells' coverage in sixteenths (4 bits a cell, 0 whole), and the node's per block of 2³ cells.
var<workgroup> coverCells: array<atomic<u32>, 512>;
var<workgroup> coverWords: array<atomic<u32>, 64>;
// Craters (phase 14, craters.ts): a record of CRATER_WORDS words each, its centre (terrain voxels), the lowest voxel it removes,
// 4 × its largest reach², 4 × its bound², a shaped crater's form (phase 31.2: ux, uz, wa, wb, wy, rough, sectors, seed; wa 0: a sphere),
// 2 unused, then 4 × its reach² per matter (-1: none).
const CRATER_WORDS = 288u;
// A shaped crater's rim: the hash of a lattice corner (craters.ts, rimHash).
fn rimHash(i: i32, j: i32, seed: u32) -> i32 {
  var k = (bitcast<u32>(i) * 0x27d4eb2du) ^ (bitcast<u32>(j) * 0x165667b1u) ^ seed;
  k = (k ^ (k >> 15u)) * 0x2c1b3c6du;
  return i32((k ^ (k >> 12u)) & 31u);
}
// (a crater record's integer vector at word o: one of its form's axes, craters.ts F_U to F_Q)
fn craterAxis(o: u32) -> vec3i { return vec3i(bitcast<i32>(batch[o]), bitcast<i32>(batch[o + 1u]), bitcast<i32>(batch[o + 2u])); }
// A shaped crater's rim at (dx, dz) of its rim's plane: its diamond angle, k sectors a quadrant (craters.ts, rimOf).
fn rimAt(dx: i32, dz: i32, k: i32, seed: u32, rough: i32) -> i32 {
  if (rough == 0 || (dx == 0 && dz == 0)) { return 32; }
  var q = 3;
  var num = dx;
  var den = dx - dz;
  if (dx > 0 && dz >= 0) { q = 0; num = dz; den = dx + dz; }
  else if (dx <= 0 && dz > 0) { q = 1; num = -dx; den = dz - dx; }
  else if (dx < 0 && dz <= 0) { q = 2; num = -dz; den = -dx - dz; }
  let t = k * num;
  let i = t / den;
  let fr = t - i * den;
  let s0 = q * k + i;
  let v = (rimHash(s0, 0, seed) * (den - fr) + rimHash((s0 + 1) % (4 * k), 0, seed) * fr) / den;
  return 32 + (((2 * v - 31) * rough) >> 5u);
}
// Is the cell of si voxels whose lowest corner is terrain voxel lo, of matter m (255: whatever its matter, the largest reach),
// removed by one of the node's craters (cf, cn: its list)? The cell centre doubled: integers, as on the CPU (inForm, rimOf).
fn craterAt(cf: u32, cn: u32, lo: vec3i, si: i32, m: u32) -> bool {
  for (var c = 0u; c < cn; c++) {
    let o = R.craterRec + batch[R.craterOff + cf + c] * CRATER_WORDS;
    if (lo.y < bitcast<i32>(batch[o + 3u])) { continue; }
    let d = 2 * lo + vec3i(si) - 2 * vec3i(bitcast<i32>(batch[o]), bitcast<i32>(batch[o + 1u]), bitcast<i32>(batch[o + 2u]));
    if (any(abs(d) > vec3i(26000))) { continue; }
    let r = bitcast<i32>(batch[o + select(32u + m, 4u, m == 255u)]);
    let q = d.x * d.x + d.y * d.y + d.z * d.z;
    // (its form from word 6, craters.ts's general one: axes u, v, n, its rim's p, q, then wa (0: a sphere), wb, wn, roughness, sectors,
    // seed; a crater of 31.2 upright, every integer of its test the same: phase 39.9)
    let wa = bitcast<i32>(batch[o + 21u]);
    if (wa == 0) {
      if (q < r) { return true; }
      continue;
    }
    if (q >= bitcast<i32>(batch[o + 5u]) || r < 0) { continue; }
    let a = dot(craterAxis(o + 6u), d) >> 6u;
    let b = dot(craterAxis(o + 9u), d) >> 6u;
    let n = dot(craterAxis(o + 12u), d) >> 6u;
    let H = wa * a * a + bitcast<i32>(batch[o + 22u]) * b * b;
    let V = bitcast<i32>(batch[o + 23u]) * n * n;
    if (V >= 16 * r || H > 24 * r) { continue; }
    let f = rimAt(dot(craterAxis(o + 15u), d) >> 6u, dot(craterAxis(o + 18u), d) >> 6u, bitcast<i32>(batch[o + 25u]), batch[o + 26u], bitcast<i32>(batch[o + 24u]));
    if (32 * H < f * (16 * r - V)) { return true; }
  }
  return false;
}
// The relief's matter at apron cell (x, y, z) of node nd (-1 … 16): the layers at this column's height, the surface matter of the
// nearest column of the node (as the cells' loop decides a cell's; the CPU's apron takes the nearest column's cell).
fn apronMatter(x: i32, y: i32, z: i32, nd: vec4i, s: f32) -> u32 {
  let ci = x + 1 + 18 * (z + 1); let rel = H[ci] - f32(nd.z * 16); let fy = f32(y);
  // (its layers, 39.8 2b: top, soil and under packed in TOPS, the depth of its upper layers in SOILD)
  let k = u32(clamp(x, 0, 15) + 16 * clamp(z, 0, 15));
  let t = TOPS[k]; let top = i32(t & 255u); let sl = i32((t >> 8u) & 255u);
  let sd = max(1.0, R.surfaceDepth / s);
  var m = i32((t >> 16u) & 255u);
  if (fy >= rel - sd) { m = top; } else if (sl > 0 && fy >= rel - SOILD[k]) { m = sl; }
  else if ((t >> 24u) != 0u) {
    // (an under by its cells, 39.8: at the nearest column, as its top)
    let cx = clamp(x, 0, 15); let cz = clamp(z, 0, 15);
    m = cellUnder(t >> 24u, (f32(nd.z * 16 + y) + 0.5) * s, (f32(nd.y * 16 + cx) + 0.5) * s - 0.5, (f32(nd.w * 16 + cz) + 0.5) * s - 0.5, m);
  }
  // (over the relief, matter the displacement adds: its surface for two voxels, then the rock under its layers)
  if (DISPLACED && fy >= rel && fy < rel + 2.0 / s) { m = top; }
  else if (DISPLACED && fy >= rel) {
    m = i32((t >> 16u) & 255u);
    // (what its slab is made of)
//#if cracked
    if (CRACKED && dOn) { if (dspColumnAt(clamp(x, 0, 15), clamp(z, 0, 15)).a.slot < 0) { m = top; } }
//#end
  }
  if (BU[ci] != 0u) { m = R.pyrMat; }
  return u32(m);
}
// (phase 39.8) procedural.ts's ruleHash and surfaceRuleHolds: rule j at a column (its height h in voxels, as the strata read it, its slope,
// its centre); the noise in integers, the same as there.
fn ruleHash(x: i32, z: i32, seed: i32) -> u32 {
  var h = (bitcast<u32>(x) * 0x9e3779b1u) ^ (bitcast<u32>(z) * 0x85ebca77u) ^ (bitcast<u32>(seed) * 0xc2b2ae3du);
  h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
  h = (h ^ (h >> 12u)) * 0x297a2d39u;
  return h ^ (h >> 15u);
}
fn ruleCell(p: i32, g: i32) -> i32 { var c = p / g; if (p < 0 && c * g != p) { c -= 1; } return c; }
// (zones.ts, inZone: the grid's corners interpolated in integers, a dither, half of the range)
fn zoneAt(o: i32, nx: i32, nz: i32, i: i32, j: i32) -> i32 {
  if (i < 0 || j < 0 || i >= nx || j >= nz) { return 0; }
  let k = u32(o + i + nx * j);
  return i32((zones[k >> 2u] >> ((k & 3u) * 8u)) & 255u);
}
fn inZone(k: i32, wx: f32, wz: f32) -> bool {
  let a = R.zoneHead[2 * k]; let b = R.zoneHead[2 * k + 1]; let c = b.x;
  if (TILED) { if (b.y < 0) {
    let x = i32(floor(wx)); let z = i32(floor(wz));
    return tiledZone(k, x, z) + (i32(ruleHash(x, z, 0x2f6b + k) & 255u) - 128) * b.z >= 128 * c * c;
  } }
  let ix = i32(floor(wx)); let iz = i32(floor(wz)); let rx = ix - a.x; let rz = iz - a.y;
  let gx = ruleCell(rx, c); let gz = ruleCell(rz, c); let fx = rx - gx * c; let fz = rz - gz * c;
  let aa = zoneAt(b.y, a.z, a.w, gx, gz) * (c - fx) + zoneAt(b.y, a.z, a.w, gx + 1, gz) * fx;
  let bb = zoneAt(b.y, a.z, a.w, gx, gz + 1) * (c - fx) + zoneAt(b.y, a.z, a.w, gx + 1, gz + 1) * fx;
  let v = aa * (c - fz) + bb * fz;
  let d = i32(ruleHash(ix, iz, 0x2f6b + k) & 255u) - 128;
  return v + d * b.z >= 128 * c * c;
}
// (39.8, 2b) zones.ts's zoneBound: whether zone k holds over voxel columns [X0, X1] x [Z0, Z1], 2 surely, 0 surely not, 1 unknown; from the
// tiles of its pyramid (2 x 2 at most) over the nodes inZone may read there, a node outside its grid 0, the dither's whole range.
fn zoneByte(k: i32) -> i32 { let u = u32(k); return i32((zones[u >> 2u] >> ((u & 3u) * 8u)) & 255u); }
fn zoneBound(k: i32, X0: i32, X1: i32, Z0: i32, Z1: i32) -> i32 {
  let sp = zoneSpan(k, f32(X0), f32(X1), f32(Z0), f32(Z1)); let b = R.zoneHead[2 * k + 1]; let cc = b.x * b.x;
  if (sp.x * cc - 128 * b.z >= 128 * cc) { return 2; }
  if (sp.y * cc + 127 * b.z < 128 * cc) { return 0; }
  return 1;
}
// (zones.ts's zoneSpan: the min and max of zone k's nodes over voxel columns [X0, X1] x [Z0, Z1], in integers once floored)
fn zoneSpan(k: i32, X0: f32, X1: f32, Z0: f32, Z1: f32) -> vec2i {
  let a = R.zoneHead[2 * k]; let b = R.zoneHead[2 * k + 1]; let c = b.x;
  if (TILED) { if (b.y < 0) { return tiledSpan(k, X0, X1, Z0, Z1); } }
  let i0 = ruleCell(i32(floor(X0)) - a.x, c); let i1 = ruleCell(i32(floor(X1)) - a.x, c) + 1;
  let j0 = ruleCell(i32(floor(Z0)) - a.y, c); let j1 = ruleCell(i32(floor(Z1)) - a.y, c) + 1;
  let a0 = max(i0, 0); let a1 = min(i1, a.z - 1); let b0 = max(j0, 0); let b1 = min(j1, a.w - 1);
  var mn = 0; var mx = 0;
  if (a0 <= a1 && b0 <= b1) {
    var L = 0u;
    while ((a1 >> L) - (a0 >> L) > 1 || (b1 >> L) - (b0 >> L) > 1) { L++; }
    var at = b.y; var w = a.z; var d = a.w; var n = 0;
    if (L > 0u) {
      at = b.w;
      for (var l = 1u; l <= L; l++) { w = (w + 1) >> 1u; d = (d + 1) >> 1u; if (l < L) { at += 2 * w * d; } }
      n = w * d;
    }
    mn = 255;
    for (var j = b0 >> L; j <= b1 >> L; j++) {
      for (var i = a0 >> L; i <= a1 >> L; i++) { mn = min(mn, zoneByte(at + i + w * j)); mx = max(mx, zoneByte(at + n + i + w * j)); }
    }
    if (a0 > i0 || a1 < i1 || b0 > j0 || b1 < j1) { mn = 0; }
  }
  return vec2i(mn, mx);
}
// (zones.ts's zoneValue: zone k's value at a column, 0 to 1, its nodes interpolated as inZone without the dither)
fn zoneValue(k: i32, wx: f32, wz: f32) -> f32 {
  let a = R.zoneHead[2 * k]; let b = R.zoneHead[2 * k + 1]; let c = b.x;
  if (TILED) { if (b.y < 0) { return f32(tiledZone(k, i32(floor(wx)), i32(floor(wz)))) / f32(255 * c * c); } }
  let rx = i32(floor(wx)) - a.x; let rz = i32(floor(wz)) - a.y;
  let gx = ruleCell(rx, c); let gz = ruleCell(rz, c); let fx = rx - gx * c; let fz = rz - gz * c;
  let aa = zoneAt(b.y, a.z, a.w, gx, gz) * (c - fx) + zoneAt(b.y, a.z, a.w, gx + 1, gz) * fx;
  let bb = zoneAt(b.y, a.z, a.w, gx, gz + 1) * (c - fx) + zoneAt(b.y, a.z, a.w, gx + 1, gz + 1) * fx;
  return f32(aa * (c - fz) + bb * fz) / f32(255 * c * c);
}
// (39.8) zones.ts's zoneWeight: zone k's weight at a column, 0 to 255, in integers.
fn zoneWeight(k: i32, wx: f32, wz: f32) -> i32 {
  let a = R.zoneHead[2 * k]; let b = R.zoneHead[2 * k + 1]; let c = b.x;
  if (TILED) { if (b.y < 0) { return tiledZone(k, i32(floor(wx)), i32(floor(wz))) / (c * c); } }
  let rx = i32(floor(wx)) - a.x; let rz = i32(floor(wz)) - a.y;
  let gx = ruleCell(rx, c); let gz = ruleCell(rz, c); let fx = rx - gx * c; let fz = rz - gz * c;
  let aa = zoneAt(b.y, a.z, a.w, gx, gz) * (c - fx) + zoneAt(b.y, a.z, a.w, gx + 1, gz) * fx;
  let bb = zoneAt(b.y, a.z, a.w, gx, gz + 1) * (c - fx) + zoneAt(b.y, a.z, a.w, gx + 1, gz + 1) * fx;
  return (aa * (c - fz) + bb * fz) / (c * c);
}
// (the far canopy, the port's own (Session 39): from level R.canopy.y on, the scatter's crowned rules drawn as their forest, which the
// nodes coarser than the stamping never read. A rule covers a column with the chance its crowns cover the ground there, 1 - e^-(its
// crowns a square metre by its zone's weight), its columns grouped in blocks about a crown wide; between its bases' bounds; a rule
// smaller than half a cell, which the stamping leaves out, colours the ground it covers, from level R.canopy.z on. Its rule's index + 1 and how
// tall the block's tree is (0.8 to 1), in one number: the index its whole part, 0 for none; under 0, the index + 1 of one that colours the ground.)
// (top, slope: the ground's entry there and how it rises, where they are known: what grows on it alone; -1: the node's surroundings, crowns alone)
fn canopyGrows(j: i32, top: i32, slope: f32) -> bool {
  let g = R.canopyOn[j]; let rise = bitcast<vec2f>(g.zw);
  if (slope < rise.x || slope > rise.y) { return false; }
  if (g.x == 0u) { return true; }
  for (var w = 0u; w < 8u; w++) { if (((g[w >> 2u] >> (8u * (w & 3u))) & 255u) == u32(top)) { return true; } }
  return false;
}
// Stratify a projected stand in 2 by 2 blocks. An integer rotation of
// the four ranks per block keeps even sparse stands from clumping into
// large patches of bare ground. Each threshold is uniform on [0, 1).
fn canopySample(x: i32, z: i32, seed: i32) -> f32 {
  let bits = ruleHash(x >> 1u, z >> 1u, seed);
  let rank = (u32((x & 1) + 2 * ((x ^ z) & 1)) + (bits & 3u)) & 3u;
  return (f32(rank) + f32(bits >> 10u) / 4194304.0) * 0.25;
}
fn canopyAt(k: i32, gx: i32, gz: i32, hv: f32, top: i32, slope: f32) -> f32 {
  let s = f32(1 << u32(k));
  let wx = (f32(gx) + 0.5) * s - 0.5; let wz = (f32(gz) + 0.5) * s - 0.5;
  var low = 0.0;
  let projected = R.canopy.z < 0 && k >= R.canopy.y;
  // (a quarter of the zone's node under the land's fresh water: no plant there but those that grow in it)
  var wet = false;
  if (R.canopy.w > 0) { wet = zoneWeight(R.canopy.w - 1, wx, wz) >= 64; }
  for (var j = 0; j < min(R.canopy.x, 96); j++) {
    let a = R.canopyRule[3 * j]; let b = R.canopyRule[3 * j + 1]; let c = R.canopyRule[3 * j + 2];
    let tall = b.y - a.w >= 0.75 * f32(1 << u32(R.canopy.y));
    let small = select(c.y < 0.5 * s, !tall || c.y < s || c.x < 0.5 * s, projected);
    if (select(k < R.canopy.y, low < 0.0 || top < 0, small)) { continue; }
    if (wet && ((u32(b.w) >> 8u) & 1u) == 0u) { continue; }
    if (top >= 0 && !canopyGrows(j, top, slope)) { continue; }
    let base = hv - a.w;
    if (base < a.y || base > a.z) { continue; }
    var p = 1.0;
    if (b.z >= 0.0) {
      let w = f32(zoneWeight(i32(b.z) & 255, wx, wz)) / 255.0;
      p = select(w, 1.0 - w, b.z >= 256.0);
    }
    // (a second zone, that it keeps out of; one whose weight scales its density: its index, the shares where its weight is nothing and whole)
    if (c.z > 0.0) { p *= 1.0 - f32(zoneWeight(i32(c.z) - 1, wx, wz)) / 255.0; }
    if (c.w > 0.0) {
      let e = u32(c.w) - 1u;
      p *= mix(f32((e >> 8u) & 255u), f32(e >> 16u), f32(zoneWeight(i32(e & 255u), wx, wz)) / 255.0) / 255.0;
    }
    if (projected && tall) {
      // The same analytic profile serves all cells of a crown. A broad
      // crown keeps a high centre and lower shoulders. A sub-cell one
      // contributes only to the surface, even on the coarsest level.
      let g = select(max(1, i32(round(c.x / s))), 1, small);
      let bx = ruleCell(gx, g); let bz = ruleCell(gz, g);
      if (canopySample(bx, bz, j * 7919 + 17) >= 1.0 - exp(-a.x * p)) { continue; }
      if (small) { return -f32(j + 1); }
      let local = (vec2f(vec2i(gx - g * bx, gz - g * bz)) + 0.5) * (2.0 / f32(g)) - 1.0;
      let jitter = f32(ruleHash(bx, bz, j * 7919 + 18) >> 8u) / 16777216.0;
      let shape = clamp(1.0 - 0.46 * dot(local, local), 0.0, 1.0);
      return f32(j + 1) + 0.999 * jitter * shape;
    }
    let g = select(max(1, i32(round(c.x / s))), 1, small);
    let bx = ruleCell(gx, g); let bz = ruleCell(gz, g);
    let u = f32(ruleHash(bx, bz, k * 131 + j * 7919 + 17) >> 8u) / 16777216.0;
    if (u >= 1.0 - exp(-a.x * p)) { continue; }
    // (a crown over it is seen first)
    if (small) { low = -f32(j + 1); continue; }
    let v = f32(ruleHash(bx, bz, k * 131 + j * 7919 + 18) >> 8u) / 16777216.0;
    return f32(j + 1) + 0.999 * v;
  }
  return low;
}
// A distant stand has no separate trunks. Fill the space down to the
// first free cell, keeping the old top and the coverage test on the crown.
fn canopyOverlap(hv: f32, lo: f32, hi: f32, c0: f32, s: f32) -> f32 {
  return min(c0 + s, hi) - max(c0, min(lo, ceil(hv / s) * s));
}
// (whether the canopy's column `v` (canopyAt) over relief `hv` fills cell `ay` of level k (its cells of `s` voxels): over half the crown's
// height in it, or half the cell. Its crown's entry, 0 for none)
fn canopyCell(v: f32, hv: f32, ay: i32, s: f32) -> u32 {
  if (v < 1.0) { return 0u; }
  let j = i32(floor(v)) - 1; let sc = 0.8 + 0.2 * fract(v);
  let a = R.canopyRule[3 * j]; let b = R.canopyRule[3 * j + 1];
  let lo = hv - a.w + b.x * sc; let hi = hv - a.w + b.y * sc;
  let c0 = f32(ay) * s;
  let over = canopyOverlap(hv, lo, hi, c0, s);
  if (over <= 0.5 * min(s, hi - lo)) { return 0u; }
  return u32(b.w) & 255u;
}
// (39.8) procedural.ts's overhangs: one octave of their noise (overhangLattice), the octaves (overhangNoise), whether a cell d cells under
// its column's top cell is carved (overhangCarves); in integers, the same as there.
fn ovLattice(G: i32, V: i32, seed: i32, ix: i32, iy: i32, iz: i32) -> i32 {
  let cx = ruleCell(ix, G); let cy = ruleCell(iy, V); let cz = ruleCell(iz, G);
  let fx = ((ix - cx * G) * 128) / G; let fy = ((iy - cy * V) * 128) / V; let fz = ((iz - cz * G) * 128) / G;
  let s0 = seed ^ (cy * 0x27d4eb2f); let s1 = seed ^ ((cy + 1) * 0x27d4eb2f);
  let x0 = 128 - fx; let z0 = 128 - fz;
  let a = i32(ruleHash(cx, cz, s0) & 127u) * x0 * z0 + i32(ruleHash(cx + 1, cz, s0) & 127u) * fx * z0 + i32(ruleHash(cx, cz + 1, s0) & 127u) * x0 * fz + i32(ruleHash(cx + 1, cz + 1, s0) & 127u) * fx * fz;
  let b = i32(ruleHash(cx, cz, s1) & 127u) * x0 * z0 + i32(ruleHash(cx + 1, cz, s1) & 127u) * fx * z0 + i32(ruleHash(cx, cz + 1, s1) & 127u) * x0 * fz + i32(ruleHash(cx + 1, cz + 1, s1) & 127u) * fx * fz;
  return (a * (128 - fy) + b * fy) / 2097152;
}
fn ovNoise(ix: i32, iy: i32, iz: i32) -> i32 {
  var v = 0; var w = 0;
  for (var k = 0; k < R.ov3.y; k++) {
    let g = 1 << u32(R.ov3.y - 1 - k);
    v += g * ovLattice(max(1, R.ov2.x >> u32(k)), max(1, R.ov2.y >> u32(k)), R.ov2.w ^ ((k + 1) * 0x165667b1), ix, iy, iz);
    w += g;
  }
  return v / w;
}
fn ovCarves(w8: i32, d: i32, si: i32, ix: i32, iy: i32, iz: i32) -> bool {
  let t = d * si;
  if (w8 <= 0 || t < R.ov.z || t > R.ov.w) { return false; }
  let tq = R.ov2.z;
  return ovNoise(ix, iy, iz) * 255 > tq * 255 + (255 - w8) * (127 - tq);
}
// (39.8) Whether node cell (x, y, z) (its apron's too) is carved by the overhangs (none in cells over their largest).
fn ovCell(nd: vec4i, si: i32, x: i32, y: i32, z: i32) -> bool {
  if (R.ov.x == 0 || si > R.ov3.x) { return false; }
  let s = f32(si);
  let w = zoneWeight(R.ov.y, (f32(nd.y * 16 + x) + 0.5) * s - 0.5, (f32(nd.w * 16 + z) + 0.5) * s - 0.5);
  if (w <= 0) { return false; }
  let half = (si - 1) >> 1u;
  let ay = nd.z * 16 + y;
  return ovCarves(w, i32(ceil(H[x + 1 + 18 * (z + 1)])) - 1 - ay, si, (nd.y * 16 + x) * si + half, ay * si + half, (nd.w * 16 + z) * si + half);
}
// (39.8) procedural.ts's overReach: whether the overhangs may carve a cell of the node's rows below y1 (cells), the relief at least floorH:
// within their depth of it and their zone not surely nothing over its columns; at every scale (a node is sure at every finer one).
fn ovReach(nd: vec4i, si: i32, y1: f32, floorH: f32) -> bool {
  if (R.ov.x == 0) { return false; }
  if (!(y1 > floorH - f32(R.ov.w) / f32(si) - 2.0)) { return false; }
  let X0 = nd.y * 16 * si; let Z0 = nd.w * 16 * si;
  return zoneSpan(R.ov.y, f32(X0), f32(X0 + 16 * si - 1), f32(Z0), f32(Z0 + 16 * si - 1)).y > 0;
}
// (relief-curves.ts: curve c at height h, the identity shifted beyond its ends, repeated by its period, a flat segment exact)
fn curvePt(c: i32, k: i32) -> vec2f { let v = R.curvePts[c * 8 + k / 2]; return select(v.xy, v.zw, (k & 1) == 1); }
fn curveAt(c: i32, h: f32) -> f32 {
  let n = R.curveHead[c].x; let P = R.curvePeriod[c]; let p0 = curvePt(c, 0); let pn = curvePt(c, n - 1);
  var x = h; var shift = 0.0;
  if (P > 0.0) { let k = floor((h - p0.x) / P); x = h - k * P; shift = k * P; }
  if (x <= p0.x) { return x + (p0.y - p0.x) + shift; }
  if (x >= pn.x) { return x + (pn.y - pn.x) + shift; }
  var i = 1;
  loop { if (i >= n - 1 || curvePt(c, i).x >= x) { break; } i++; }
  let a = curvePt(c, i - 1); let b = curvePt(c, i);
  if (b.y == a.y) { return b.y + shift; }
  return a.y + (x - a.x) * (b.y - a.y) / (b.x - a.x) + shift;
}
fn curvesAt(h0: f32, wx: f32, wz: f32) -> f32 {
  var h = h0;
  for (var c = 0; c < R.cv.x; c++) {
    let z = R.curveHead[c].y;
    if (z < 0) { h = curveAt(c, h); continue; }
    let t = zoneValue(z, wx, wz);
    if (t > 0.0) { let f = curveAt(c, h); if (f != h) { h = h * (1.0 - t) + f * t; } }
  }
  return h;
}
// (relief-curves.ts's curvesBound: an interval of the relief before the curves, through them; a zone's by its span over the box)
fn curvesBound(a0: f32, b0: f32, X0: f32, X1: f32, Z0: f32, Z1: f32) -> vec2f {
  var a = a0; var b = b0;
  for (var c = 0; c < R.cv.x; c++) {
    let fa = curveAt(c, a); let fb = curveAt(c, b); let z = R.curveHead[c].y;
    if (z < 0) { a = fa; b = fb; continue; }
    let sp = zoneSpan(z, X0, X1, Z0, Z1);
    if (sp.x == 255) { a = fa; b = fb; } else if (sp.y > 0) { a = min(a, fa); b = max(b, fb); }
  }
  return vec2f(a, b);
}
// (a float's order as an unsigned integer, for atomicMin and atomicMax over values of either sign)
fn ordOf(f: f32) -> u32 { let u = bitcast<u32>(f); return select(u | 0x80000000u, ~u, (u & 0x80000000u) != 0u); }
fn ordTo(u: u32) -> f32 { return bitcast<f32>(select(~u, u & 0x7fffffffu, (u & 0x80000000u) != 0u)); }
// (procedural.ts's ruleBound: rule j over a box, its relief within [hLo, hHi] voxels; the altitude and the zones bounded, not the slope
// nor the noise)
fn ruleBound(j: i32, hLo: f32, hHi: f32, X0: i32, X1: i32, Z0: i32, Z1: i32, aLo: f32, aHi: f32) -> i32 {
  let a = R.rules[6 * j]; let c = R.rules[6 * j + 2]; let v = R.rules[6 * j + 4]; let ir = R.rules[6 * j + 5];
  var b = 2;
  // (a rule of the under by its cells: the box's own altitudes)
  let cells = (a.x & 2048) != 0;
  var lo = select(hLo, aLo, cells); var hi = select(hHi, aHi, cells);
  if ((a.x & 128) != 0) { lo -= bitcast<f32>(v.y); hi += bitcast<f32>(v.y); }
  if ((a.x & 1024) != 0) {
    let dx = bitcast<f32>(ir.z); let dz = bitcast<f32>(ir.w); let fX0 = f32(X0); let fX1 = f32(X1); let fZ0 = f32(Z0); let fZ1 = f32(Z1);
    // (far from the origin these are large: what f32 rounds of them, on both sides)
    let e = 5e-7 * (max(abs(dx * fX0), abs(dx * fX1)) + max(abs(dz * fZ0), abs(dz * fZ1)));
    lo += min(dx * fX0, dx * fX1) + min(dz * fZ0, dz * fZ1) - e; hi += max(dx * fX0, dx * fX1) + max(dz * fZ0, dz * fZ1) + e;
  }
  if ((a.x & 3) != 0 && (a.x & 256) != 0) { b = 1; }
  else {
    if ((a.x & 1) != 0) { if (hi < bitcast<f32>(a.z)) { return 0; } if (!(lo >= bitcast<f32>(a.z))) { b = 1; } }
    if ((a.x & 2) != 0) { if (lo >= bitcast<f32>(a.w)) { return 0; } if (!(hi < bitcast<f32>(a.w))) { b = 1; } }
  }
  if ((a.x & 28) != 0) { b = 1; }
  if ((a.x & 96) != 0) {
    let z = zoneBound(c.z, X0, X1, Z0, Z1);
    if (z == select(2, 0, (a.x & 32) != 0)) { return 0; }
    if (z == 1) { b = 1; }
  }
  return b;
}
// (procedural.ts's underBound: the matter under a box's upper layers, sure at every finer scale, -1 where two are possible)
fn underBound(hLo: f32, hHi: f32, X0: i32, X1: i32, Z0: i32, Z1: i32, aLo: f32, aHi: f32) -> i32 {
  var one = -1;
  for (var j = 0; j < R.ruleCount; j++) {
    let u = R.rules[6 * j + 3].y;
    if (u == 0) { continue; }
    let b = ruleBound(j, hLo, hHi, X0, X1, Z0, Z1, aLo, aHi);
    if (b == 0) { continue; }
    if (one < 0) { one = u; } else if (one != u) { return -1; }
    if (b == 2) { return one; }
  }
  if (one < 0 || one == R.under) { return R.under; }
  return -1;
}
// (procedural.ts's waveField: −1 to 1 over cells of g voxels, its corners' hashes interpolated in integers)
fn latticeShift(g: i32) -> u32 { var k = 0u; while ((g >> k) > 1024) { k++; } return k; }
fn waveField(g0: i32, s: i32, wx: f32, wz: f32) -> f32 {
  let k = latticeShift(g0); let g = g0 >> k;
  let ix = i32(floor(wx)) >> k; let iz = i32(floor(wz)) >> k;
  let cx = ruleCell(ix, g); let cz = ruleCell(iz, g); let fx = ix - cx * g; let fz = iz - cz * g;
  let w = (i32(ruleHash(cx, cz, s) & 255u) * (g - fx) + i32(ruleHash(cx + 1, cz, s) & 255u) * fx) * (g - fz)
    + (i32(ruleHash(cx, cz + 1, s) & 255u) * (g - fx) + i32(ruleHash(cx + 1, cz + 1, s) & 255u) * fx) * fz;
  return f32(w) / (127.5 * f32(g) * f32(g)) - 1.0;
}
// (whether a rule's beds dip)
override DIPS: bool = true;
// (procedural.ts's altitudeShift and altitudeIn: whether an altitude, shifted by its rule's wave and dip at a column, is in its band, the
// one reading for a column's top and for a cell of the under. The dip far from the origin is a large number: its whole periods, or voxels
// where the rule has none, are counted apart, farTimes)
fn altitudeIn(j: i32, a0: f32, wx: f32, wz: f32) -> bool {
  let a = R.rules[6 * j]; let v = R.rules[6 * j + 4]; let ir = R.rules[6 * j + 5];
  var al = a0; var past = 0; let banded = (a.x & 256) != 0; let P = select(1.0, bitcast<f32>(v.w), banded);
  if ((a.x & 128) != 0) { al += bitcast<f32>(v.y) * waveField(v.x, v.z ^ 0x27d4eb2f, wx, wz); }
  if (DIPS) { if ((a.x & 1024) != 0) {
    let w = floor(vec2f(wx, wz)); let dx = farTimes(i32(w.x), wx - w.x, R.dips[2 * j]); let dz = farTimes(i32(w.y), wz - w.y, R.dips[2 * j + 1]);
    past = bitcast<i32>(dx.x) + bitcast<i32>(dz.x); al += (farFraction(dx.y) + farFraction(dz.y)) * P;
  } }
  var lo = bitcast<f32>(a.z); var hi = bitcast<f32>(a.w);
  if (banded) {
    let k = floor(al / P); al -= P * k;
    if ((a.x & 512) != 0) {
      let s = v.z ^ 0x165667b1; let ki = i32(k) + past; let irr = bitcast<f32>(ir.x);
      let u = f32(ruleHash(ki, 17, s) & 1023u) / 1023.0 - 0.5; let t = f32(ruleHash(ki, 29, s) & 1023u) / 1023.0 - 0.5;
      let th = hi - lo;
      let l = irr * th * waveField(ir.y, s ^ (ki * 0x2c1b3c6d), wx, wz) / 2.0;
      lo += u * irr * P;
      hi = lo + th * (1.0 + 2.0 * t * irr) - l;
      lo += l;
    }
  } else { lo -= f32(past); hi -= f32(past); }
  if ((a.x & 1) != 0 && !(al >= lo)) { return false; }
  if ((a.x & 2) != 0 && !(al < hi)) { return false; }
  return true;
}
// (the under of a column's cell by the rules of its cells: the first whose bit the column has and whose altitude holds at the cell's
// centre alt, else def; procedural.ts's cellUnder)
fn cellUnder(mask: u32, alt: f32, wx: f32, wz: f32, def: i32) -> i32 {
  var ci = 0u;
  for (var j = 0; j < R.ruleCount; j++) {
    let a = R.rules[6 * j];
    if ((a.x & 2048) == 0) { continue; }
    if (((mask >> ci) & 1u) != 0u && altitudeIn(j, alt, wx, wz)) { return R.rules[6 * j + 3].y; }
    ci++;
  }
  return def;
}
// (a lattice of g voxels, its corners' bytes interpolated in integers: 0 to 255 times its cell's area)
fn latticeAt(ix: i32, iz: i32, g: i32, seed: i32) -> i32 {
  let cx = ruleCell(ix, g); let cz = ruleCell(iz, g); let fx = ix - cx * g; let fz = iz - cz * g;
  let aa = i32(ruleHash(cx, cz, seed) & 255u) * (g - fx) + i32(ruleHash(cx + 1, cz, seed) & 255u) * fx;
  let bb = i32(ruleHash(cx, cz + 1, seed) & 255u) * (g - fx) + i32(ruleHash(cx + 1, cz + 1, seed) & 255u) * fx;
  return aa * (g - fz) + bb * fz;
}
// (`alt` false: its conditions per column only, a rule of the under by its cells)
fn ruleHolds(j: i32, h: f32, slope: f32, wx: f32, wz: f32, alt: bool) -> bool {
  let a = R.rules[6 * j]; let b = R.rules[6 * j + 1]; let c = R.rules[6 * j + 2];
  if ((a.x & 4) != 0 && !(slope > bitcast<f32>(b.x))) { return false; }
  if ((a.x & 8) != 0 && !(slope <= bitcast<f32>(b.y))) { return false; }
  if ((a.x & 3) != 0 && alt && !altitudeIn(j, h, wx, wz)) { return false; }
  if ((a.x & 16) != 0) {
    let k = latticeShift(b.z); let ix = i32(floor(wx)); let iz = i32(floor(wz));
    var x = ix; var z = iz;
    // (its place moved by two noises of half its size: procedural.rs, rule_noise)
    if (c.w != 0) {
      let g = max(b.z >> (k + 1u), 1);
      x += ((latticeAt(ix >> k, iz >> k, g, c.y ^ 0x3c6ef372) / (g * g) - 128) * c.w) >> 7u;
      z += ((latticeAt(ix >> k, iz >> k, g, c.y ^ 0x5be0cd19) / (g * g) - 128) * c.w) >> 7u;
    }
    let v = latticeAt(x >> k, z >> k, b.z >> k, c.y);
    let d = i32(ruleHash(ix, iz, c.y ^ 0x5bd1e995) & 255u) - 128;
    if (!(v + d * c.x >= b.w)) { return false; }
  }
  if ((a.x & 96) != 0) {
    let inside = inZone(c.z, wx, wz);
    if (select(inside, !inside, (a.x & 32) != 0)) { return false; }
  }
  return true;
}
// (map_tiles.rs) A relief the game gives, read by tiles: those the batch's nodes read are in `heights` and after the scene's zones, a place
// each (TILE_WORDS words, then 460 bytes a zone: its nodes, the least and the most of its blocks, whether it is there at all). The batch
// tells which: from R.hm2.z, per node where its list is; a list its level, its first tile, how many along x and z, the map's nodes at this
// level, then the places of its tiles. Places are counted in whole voxels from the map's first node: exact however far it is.
override TILED: bool = false;
var<private> tileLevel: u32;
var<private> tileAt: vec4i;
var<private> tileNodes: vec2i;
var<private> tileList: u32;
const TILE_WORDS = 7356;
const TILE_ROW = 68;
// (a tile the node was not told: a height no one misses)
const TILE_LOST = 1.0e6;
fn tilesOf(ni: u32) {
  let o = batch[u32(R.hm2.z) + ni];
  tileLevel = batch[o];
  tileAt = vec4i(bitcast<i32>(batch[o + 1u]), bitcast<i32>(batch[o + 2u]), i32(batch[o + 3u]), i32(batch[o + 4u]));
  tileNodes = vec2i(i32(batch[o + 5u]), i32(batch[o + 6u]));
  tileList = o + 7u;
}
fn tilePlace(t: vec2i) -> i32 {
  let p = t - tileAt.xy;
  if (any(p < vec2i(0)) || any(p >= tileAt.zw)) { return -1; }
  return i32(batch[tileList + u32(p.x + tileAt.z * p.y)]);
}
// (where node n of the map is in `heights`, its neighbours about it, TILE_ROW to a row)
fn tileNode(n: vec2i) -> i32 {
  let p = tilePlace(n >> vec2u(6u));
  if (p < 0) { return -1; }
  return p * TILE_WORDS + (n.x & 63) + 2 + TILE_ROW * ((n.y & 63) + 2);
}
fn tileNearest(o: i32, step: i32) -> i32 { return ruleCell(2 * o + step, 2 * step); }
// (heightmap.rs: grid_at, before its border; o + p voxels from the map's first node, o whole)
fn tiledAt(o: vec2i, p: vec2f) -> f32 {
  let step = R.hm2.x << tileLevel;
  var n: vec2i;
  if (R.hm3.x == 0) { let q = 2 * o + vec2i(floor(2.0 * p)) + vec2i(step); n = vec2i(ruleCell(q.x, 2 * step), ruleCell(q.y, 2 * step)); }
  else { let q = o + vec2i(floor(p)); n = vec2i(ruleCell(q.x, step), ruleCell(q.y, step)); }
  let f = (vec2f(o - n * step) + p) / f32(step);
  let at = tileNode(clamp(n, vec2i(0), tileNodes - vec2i(1)));
  if (at < 0) { return TILE_LOST; }
  // (past the map's edge its last nodes go on)
  let x = select(0, 1, n.x >= 0 && n.x < tileNodes.x); let z = select(0, TILE_ROW, n.y >= 0 && n.y < tileNodes.y);
  let c = heights[at];
  if (R.hm3.x == 0) {
    let a = 0.5 * (vec2f(0.5) - f) * (vec2f(0.5) - f); let b = vec2f(0.75) - f * f; let d = 0.5 * (vec2f(0.5) + f) * (vec2f(0.5) + f);
    return c + a.y * (a.x * (heights[at - x - z] - c) + b.x * (heights[at - z] - c) + d.x * (heights[at + x - z] - c))
      + b.y * (a.x * (heights[at - x] - c) + d.x * (heights[at + x] - c))
      + d.y * (a.x * (heights[at - x + z] - c) + b.x * (heights[at + z] - c) + d.x * (heights[at + x + z] - c));
  }
  return straightIn(c, heights[at + x], heights[at + z], heights[at + x + z], n, f);
}
// (map_tiles.rs: range, over the node's own tiles)
fn tiledRange(X0: f32, X1: f32, Z0: f32, Z1: f32) -> vec3f {
  let step = R.hm2.x << tileLevel;
  let last = tileNodes - vec2i(1);
  let a = clamp(vec2i(tileNearest(i32(floor(X0)) - R.hm.x, step), tileNearest(i32(floor(Z0)) - R.hm.y, step)) - vec2i(1), vec2i(0), last);
  let b = clamp(vec2i(tileNearest(i32(ceil(X1)) - R.hm.x, step), tileNearest(i32(ceil(Z1)) - R.hm.y, step)) + vec2i(1), vec2i(0), last);
  var up = 0u;
  while (up < 6u && any((b >> vec2u(up)) - (a >> vec2u(up)) > vec2i(1))) { up++; }
  let sh = 6u - up; let mask = vec2i((1 << sh) - 1); let blocks = 4624 + (4096 - (1 << (2u * (7u - up)))) / 3;
  var mn = 3.0e38; var mx = -3.0e38; var slack = vec2f(0.0);
  for (var j = a.y >> up; j <= b.y >> up; j++) {
    for (var i = a.x >> up; i <= b.x >> up; i++) {
      let p = tilePlace(vec2i(i, j) >> vec2u(sh));
      if (p < 0) { return vec3f(-TILE_LOST, TILE_LOST, 0.0); }
      let at = p * TILE_WORDS; let q = vec2i(i, j) & mask;
      slack = max(slack, vec2f(heights[at + 7354], heights[at + 7355]));
      if (up == 0u) { let h = heights[at + q.x + 2 + TILE_ROW * (q.y + 2)]; mn = min(mn, h); mx = max(mx, h); }
      else { let o = at + blocks + q.x + (q.y << sh); mn = min(mn, heights[o]); mx = max(mx, heights[o + 1365]); }
    }
  }
  mn -= slack.x; mx += slack.y;
  if (R.hm3.y != 0 && (X0 < f32(R.hm.x) || Z0 < f32(R.hm.y) || X1 > f32(R.hm.x + (R.hm.z - 1) * R.hm2.x) || Z1 > f32(R.hm.y + (R.hm.w - 1) * R.hm2.x))) {
    mn = min(mn, R.hm4.x); mx = max(mx, R.hm4.x);
  }
  return vec3f(mn, mx + R.hm4.z, 0.0);
}
// (zones.rs: the zones of a given relief, theirs the heads whose bytes are told before the first one)
fn tiledZoneAt(p: i32, z: i32) -> i32 { return R.hm2.w + (p * R.hm3.z + z) * 460; }
fn tiledZoneNode(z: i32, n: vec2i) -> i32 {
  if (any(n < vec2i(0)) || any(n > (tileNodes - vec2i(1)) / 4)) { return 0; }
  let p = tilePlace(n >> vec2u(4u));
  if (p < 0) { return 0; }
  return zoneByte(tiledZoneAt(p, z) + (n.x & 15) + 17 * (n.y & 15));
}
// (its nodes about a column interpolated: 255 times its cell's area at most)
fn tiledZone(k: i32, ix: i32, iz: i32) -> i32 {
  let a = R.zoneHead[2 * k]; let b = R.zoneHead[2 * k + 1]; let c = b.x; let z = -1 - b.y;
  let r = (vec2i(ix, iz) - a.xy) >> vec2u(tileLevel);
  let g = vec2i(ruleCell(r.x, c), ruleCell(r.y, c)); let f = r - g * c;
  var n: vec4i;
  if (all(g >= vec2i(0)) && all(g < (tileNodes - vec2i(1)) / 4)) {
    let p = tilePlace(g >> vec2u(4u));
    if (p < 0) { return 0; }
    let at = tiledZoneAt(p, z) + (g.x & 15) + 17 * (g.y & 15);
    n = vec4i(zoneByte(at), zoneByte(at + 1), zoneByte(at + 17), zoneByte(at + 18));
  } else {
    n = vec4i(tiledZoneNode(z, g), tiledZoneNode(z, g + vec2i(1, 0)), tiledZoneNode(z, g + vec2i(0, 1)), tiledZoneNode(z, g + vec2i(1)));
  }
  return (n.x * (c - f.x) + n.y * f.x) * (c - f.y) + (n.z * (c - f.x) + n.w * f.x) * f.y;
}
fn tiledSpan(k: i32, X0: f32, X1: f32, Z0: f32, Z1: f32) -> vec2i {
  let a = R.zoneHead[2 * k]; let b = R.zoneHead[2 * k + 1]; let c = b.x; let z = -1 - b.y;
  let r0 = (vec2i(i32(floor(X0)), i32(floor(Z0))) - a.xy) >> vec2u(tileLevel); let r1 = (vec2i(i32(floor(X1)), i32(floor(Z1))) - a.xy) >> vec2u(tileLevel);
  let g0 = vec2i(ruleCell(r0.x, c), ruleCell(r0.y, c)); let g1 = vec2i(ruleCell(r1.x, c), ruleCell(r1.y, c)) + vec2i(1);
  let n0 = max(g0, vec2i(0)); let n1 = min(g1, (tileNodes - vec2i(1)) / 4);
  if (any(n0 > n1)) { return vec2i(0); }
  var up = 0u;
  while (up < 4u && any((n1 >> vec2u(up)) - (n0 >> vec2u(up)) > vec2i(1))) { up++; }
  let sh = 4u - up; let mask = vec2i((1 << sh) - 1); let blocks = 289 + (256 - (1 << (2u * (5u - up)))) / 3;
  // (what a finer level may say: map_tiles.rs, ZONE_SLACK)
  let slack = select(32, 0, tileLevel == 0u);
  var mn = 255; var mx = 0;
  for (var j = n0.y >> up; j <= n1.y >> up; j++) {
    for (var i = n0.x >> up; i <= n1.x >> up; i++) {
      let p = tilePlace(vec2i(i, j) >> vec2u(sh));
      if (p < 0) { return vec2i(0, 255); }
      let at = tiledZoneAt(p, z); let q = vec2i(i, j) & mask;
      if (zoneByte(at + 459) == 0) { mn = 0; continue; }
      var v = vec2i(zoneByte(at + q.x + 17 * q.y));
      if (up > 0u) { let o = at + blocks + q.x + (q.y << sh); v = vec2i(zoneByte(o), zoneByte(o + 85)); }
      mn = min(mn, v.x - slack); mx = max(mx, v.y + slack);
    }
  }
  if (any(n0 > g0) || any(n1 < g1)) { mn = 0; }
  return clamp(vec2i(mn, mx), vec2i(0), vec2i(255));
}
// (39.8, heightmap.ts) Node i, j of the grid of heights: beyond it, 0 when added, its edge's in place of the noises.
fn hmNode(i: i32, j: i32) -> f32 {
  var a = i; var b = j;
  if (a < 0 || b < 0 || a >= R.hm.z || b >= R.hm.w) {
    if (R.hm2.y != 2) { return 0.0; }
    a = clamp(a, 0, R.hm.z - 1); b = clamp(b, 0, R.hm.w - 1);
  }
  return heights[u32(a + R.hm.z * b)];
}
// (gridAt: its quadratic B-spline at the place w + p, w whole voxels; the grid's origin taken off in integers before the part)
fn gridAt(w: vec2i, p: vec2f) -> f32 {
  let o = vec2f(w - R.hm.xy) + p;
  var h: f32;
  if (TILED) { h = tiledAt(w - R.hm.xy, p); } else if (R.hm3.x == 0) { h = splineAt(o / f32(R.hm2.x)); } else { h = straightAt(o / f32(R.hm2.x)); }
  if (R.hm3.y != 0) {
    // (beyond its edge, its border's height)
    let d = max(max(-o, o - vec2f((R.hm.zw - vec2i(1)) * R.hm2.x)), vec2f(0.0));
    if (any(d > vec2f(0.0))) { let t = min(length(d) / R.hm4.y, 1.0); h = h + (R.hm4.x - h) * (t * t * (3.0 - 2.0 * t)); }
  }
  return h;
}
// (straight between its nodes: along its axes, or over two flat triangles a cell; heightmap.rs: straight_at)
fn straightAt(u: vec2f) -> f32 {
  let ux = u.x; let uz = u.y;
  let i = i32(floor(ux)); let j = i32(floor(uz)); let fx = ux - f32(i); let fz = uz - f32(j);
  return straightIn(hmNode(i, j), hmNode(i + 1, j), hmNode(i, j + 1), hmNode(i + 1, j + 1), vec2i(i, j), vec2f(fx, fz));
}
// (cell n of the map, f in it, its nodes at its corners: b along x, c along z)
fn straightIn(a: f32, b: f32, c: f32, d: f32, n: vec2i, f: vec2f) -> f32 {
  let i = n.x; let j = n.y; let fx = f.x; let fz = f.y;
  if (R.hm3.x == 1) { let p = a + (b - a) * fx; let q = c + (d - c) * fx; return p + (q - p) * fz; }
  if (((i + j) & 1) == 0) {
    if (fx + fz <= 1.0) { return a + (b - a) * fx + (c - a) * fz; }
    return d + (c - d) * (1.0 - fx) + (b - d) * (1.0 - fz);
  }
  if (fx >= fz) { return a + (b - a) * fx + (d - b) * fz; }
  return a + (d - c) * fx + (c - a) * fz;
}
fn splineAt(u: vec2f) -> f32 {
  let ux = u.x; let uz = u.y;
  let i = i32(floor(ux + 0.5)); let j = i32(floor(uz + 0.5));
  if (R.hm2.y != 2 && (i + 1 < 0 || j + 1 < 0 || i - 1 >= R.hm.z || j - 1 >= R.hm.w)) { return 0.0; }
  let dx = ux - f32(i); let dz = uz - f32(j);
  let ax = 0.5 * (0.5 - dx) * (0.5 - dx); let bx = 0.75 - dx * dx; let cx = 0.5 * (0.5 + dx) * (0.5 + dx);
  let az = 0.5 * (0.5 - dz) * (0.5 - dz); let bz = 0.75 - dz * dz; let cz = 0.5 * (0.5 + dz) * (0.5 + dz);
  // (around the nearest node, as heightmap.ts: a flat region exactly its height)
  let c = hmNode(i, j);
  return c + az * (ax * (hmNode(i - 1, j - 1) - c) + bx * (hmNode(i, j - 1) - c) + cx * (hmNode(i + 1, j - 1) - c))
    + bz * (ax * (hmNode(i - 1, j) - c) + cx * (hmNode(i + 1, j) - c))
    + cz * (ax * (hmNode(i - 1, j + 1) - c) + bx * (hmNode(i, j + 1) - c) + cx * (hmNode(i + 1, j + 1) - c));
}
// (gridRange: the min and max of its heights over voxel columns [X0, X1] x [Z0, Z1], from the tiles of its pyramid over the nodes the
// spline may read there, added 0 too where they go beyond the grid; and its largest slope there, voxels per voxel)
fn hmNearest(w: i32, w0: i32) -> i32 { return ruleCell(2 * (w - w0) + R.hm2.x, 2 * R.hm2.x); }
fn gridRange(X0: f32, X1: f32, Z0: f32, Z1: f32) -> vec3f {
  if (TILED) { return tiledRange(X0, X1, Z0, Z1); }
  let r0 = hmNearest(i32(floor(X0)), R.hm.x) - 1; let r1 = hmNearest(i32(ceil(X1)), R.hm.x) + 1;
  let q0 = hmNearest(i32(floor(Z0)), R.hm.y) - 1; let q1 = hmNearest(i32(ceil(Z1)), R.hm.y) + 1;
  let added = R.hm2.y != 2;
  if (added && (r1 < 0 || q1 < 0 || r0 >= R.hm.z || q0 >= R.hm.w)) { return vec3f(0.0); }
  let a0 = clamp(r0, 0, R.hm.z - 1); let a1 = clamp(r1, 0, R.hm.z - 1); let b0 = clamp(q0, 0, R.hm.w - 1); let b1 = clamp(q1, 0, R.hm.w - 1);
  var L = 0u;
  while ((a1 >> L) - (a0 >> L) > 1 || (b1 >> L) - (b0 >> L) > 1) { L++; }
  var at = 0; var sl = R.hm2.w; var w = R.hm.z; var d = R.hm.w; var n = 0;
  if (L > 0u) {
    at = R.hm2.z; sl += R.hm.z * R.hm.w;
    for (var l = 1u; l <= L; l++) { w = (w + 1) >> 1u; d = (d + 1) >> 1u; if (l < L) { at += 2 * w * d; sl += w * d; } }
    n = w * d;
  }
  var mn = 3.0e38; var mx = -3.0e38; var dm = 0.0;
  for (var j = b0 >> L; j <= b1 >> L; j++) {
    for (var i = a0 >> L; i <= a1 >> L; i++) {
      mn = min(mn, heights[u32(at + i + w * j)]); mx = max(mx, heights[u32(at + n + i + w * j)]); dm = max(dm, heights[u32(sl + i + w * j)]);
    }
  }
  if (added && (r0 < 0 || q0 < 0 || r1 >= R.hm.z || q1 >= R.hm.w)) { mn = min(mn, 0.0); mx = max(mx, 0.0); }
  if (R.hm3.y != 0 && (X0 < f32(R.hm.x) || Z0 < f32(R.hm.y) || X1 > f32(R.hm.x + (R.hm.z - 1) * R.hm2.x) || Z1 > f32(R.hm.y + (R.hm.w - 1) * R.hm2.x))) {
    mn = min(mn, R.hm4.x); mx = max(mx, R.hm4.x);
  }
  return vec3f(mn, mx + R.hm4.z, dm / f32(R.hm2.x));
}
// Value noise of procedural.js (valueNoise): the same integer hash; its lattice's node and the fraction past it given apart (farTimes).
fn hash2(x: i32, z: i32, seed: i32) -> f32 {
  let h = bitcast<u32>(x * 374761393 + z * 668265263 + seed * 2147483647);
  let m = (h ^ (h >> 13u)) * 1274126177u;
  return f32(m ^ (m >> 16u)) / 4294967296.0;
}
fn vnoiseAt(ix: i32, iz: i32, fx: f32, fz: f32, seed: i32) -> f32 {
  let sx = fx * fx * (3.0 - 2.0 * fx); let sz = fz * fz * (3.0 - 2.0 * fz);
  let a = hash2(ix, iz, seed) + (hash2(ix + 1, iz, seed) - hash2(ix, iz, seed)) * sx;
  let b = hash2(ix, iz + 1, seed) + (hash2(ix + 1, iz + 1, seed) - hash2(ix, iz + 1, seed)) * sx;
  return a + (b - a) * sz;
}
// A place far from the origin times a scale, as exact as the processor's f64: the place whole voxels and a part, the scale in three parts
// (R.scales). Products of 23 bits at most are exact in f32 (places to 2^24 voxels, 168 km); their fractions are summed in 2^-32, where a
// sum in f32 lost 3e-7 (f32(x) * s lost 0.002 of a noise's cell 11 km away). Its whole number (bits of an i32) and its fraction, in 2^-32.
fn farTimes(whole: i32, part: f32, s: vec4f) -> vec2u {
  let hi = f32(whole >> 12u) * 4096.0; let lo = f32(whole & 4095);
  let p = vec4f(hi * s.x, lo * s.x, hi * s.y, lo * s.y); let r = f32(whole) * s.z + part * (s.x + s.y + s.z);
  let fp = floor(p); let fr = floor(r);
  let g = (p - fp) * 4294967296.0; let q0 = u32(g.x); let q1 = u32(g.y); let q2 = u32(g.z); let q3 = u32(g.w); let qr = u32((r - fr) * 4294967296.0);
  var f = q0 + q1; var c = select(0, 1, f < q1);
  f += q2; c += select(0, 1, f < q2);
  f += q3; c += select(0, 1, f < q3);
  f += qr; c += select(0, 1, f < qr);
  return vec2u(bitcast<u32>(i32(fp.x) + i32(fp.y) + i32(fp.z) + i32(fp.w) + i32(fr) + c), f);
}
// (that place at twice the scale: its bits moved by one)
fn farTwice(x: vec2u) -> vec2u { return vec2u((x.x << 1u) | (x.y >> 31u), x.y << 1u); }
fn farFraction(f: u32) -> f32 { return f32(f) * (1.0 / 4294967296.0); }
fn farNoise(w: vec2i, p: vec2f, s: vec4f, seed: i32) -> f32 {
  let x = farTimes(w.x, p.x, s); let z = farTimes(w.y, p.y, s);
  return vnoiseAt(bitcast<i32>(x.x), bitcast<i32>(z.x), farFraction(x.y), farFraction(z.y), seed);
}
// sin(2 pi t + c), t a turn in 2^-32: its first 64th by a table, what is left small (the dunes' phase: their slopes are steep, an error of
// 1e-7 of a wavelength moves 42 m dunes by a millimetre)
fn sinTurn(t: u32, c: f32) -> f32 {
  let k = t >> 26u; let v = R.turn[k >> 1u]; let a = select(v.xy, v.zw, (k & 1u) == 1u);
  let b = f32(t & 0x3ffffffu) * (2.0 * PI / 4294967296.0) + c;
  return a.x * cos(b) + a.y * sin(b);
}
// Gradient noise of procedural.js (gradientNoise3), permutation table t; its place across from farTimes.
fn gnoise(t: u32, x: vec2u, y: f32, z: vec2u) -> f32 {
  let Y = floor(y);
  let fx = farFraction(x.y); let fy = y - Y; let fz = farFraction(z.y);
  let xi = x.x & 255u; let yi = u32(i32(Y) & 255); let zi = z.x & 255u;
  let u = fx * fx * (3.0 - 2.0 * fx); let v = fy * fy * (3.0 - 2.0 * fy); let w = fz * fz * (3.0 - 2.0 * fz);
  let o = t * 512u;
  let A = statics[o + xi] + yi; let AA = statics[o + A] + zi; let AB = statics[o + A + 1u] + zi;
  let B = statics[o + xi + 1u] + yi; let BA = statics[o + B] + zi; let BB = statics[o + B + 1u] + zi;
  var h = statics[o + AA] & 15u; let g000 = GX[h] * fx + GY[h] * fy + GZ[h] * fz;
  h = statics[o + BA] & 15u; let g100 = GX[h] * (fx - 1.0) + GY[h] * fy + GZ[h] * fz;
  h = statics[o + AB] & 15u; let g010 = GX[h] * fx + GY[h] * (fy - 1.0) + GZ[h] * fz;
  h = statics[o + BB] & 15u; let g110 = GX[h] * (fx - 1.0) + GY[h] * (fy - 1.0) + GZ[h] * fz;
  h = statics[o + AA + 1u] & 15u; let g001 = GX[h] * fx + GY[h] * fy + GZ[h] * (fz - 1.0);
  h = statics[o + BA + 1u] & 15u; let g101 = GX[h] * (fx - 1.0) + GY[h] * fy + GZ[h] * (fz - 1.0);
  h = statics[o + AB + 1u] & 15u; let g011 = GX[h] * fx + GY[h] * (fy - 1.0) + GZ[h] * (fz - 1.0);
  h = statics[o + BB + 1u] & 15u; let g111 = GX[h] * (fx - 1.0) + GY[h] * (fy - 1.0) + GZ[h] * (fz - 1.0);
  let a0 = g000 + (g100 - g000) * u; let a1 = g010 + (g110 - g010) * u;
  let a2 = g001 + (g101 - g001) * u; let a3 = g011 + (g111 - g011) * u;
  let b0 = a0 + (a1 - a0) * v; let b1 = a2 + (a3 - a2) * v;
  return b0 + (b1 - b0) * w;
}
// The four cave fields at a world point (the generator's sample).
fn caveSample(x: f32, y: f32, z: f32) -> vec4f {
  var r = vec4f(0.0); let w = floor(vec2f(x, z)); let wi = vec2i(w); let p = vec2f(x, z) - w;
  if (R.chOn > 0) {
    var v = 0.0;
    for (var i = 0; i < 4; i++) { let s = R.scales[26 + i]; v += OCT[i] * gnoise(u32(i), farTimes(wi.x, p.x, s), y * R.cy * FREQ[i], farTimes(wi.y, p.y, s)); }
    r.x = v;
  }
  if (R.tuOn > 0) {
    let halfX = farTimes(wi.x, p.x, R.scales[31]); let halfZ = farTimes(wi.y, p.y, R.scales[31]); let X = farTwice(halfX); let Z = farTwice(halfZ);
    let wig = 0.25 * gnoise(6u, farTimes(wi.x, p.x, R.scales[30]), y * R.ty * 3.2, farTimes(wi.y, p.y, R.scales[30]));
    r.y = gnoise(4u, X, y * R.ty, Z) + wig;
    r.z = gnoise(5u, X, y * R.ty, Z) - wig;
    r.w = R.tuWidth * (0.55 + 0.9 * min(1.0, max(0.0, 0.5 + 0.6 * gnoise(7u, halfX, y * R.ty * 0.5, halfZ))));
  }
  return r;
}
// Cave decision from the four fields with the lift l.
fn caveOf(f: vec4f, l: f32) -> bool {
  if (R.chOn > 0 && f.x - l > R.chThreshold) { return true; }
  if (R.tuOn == 0 || l >= 1.0) { return false; }
  let wd = f.w * (1.0 - l);
  return f.y > -wd && f.y < wd && f.z > -wd && f.z < wd;
}
fn lift(t: f32, f: f32) -> f32 {
  var top = 0.0; if (t < R.roof) { let a = 1.0 - t / R.roof; top = a * a; }
  var bottom = 0.0; if (t > R.depth - R.fade) { let a = (t - R.depth + R.fade) / R.fade; bottom = a * a; }
  return R.K * (f * top + bottom);
}
fn bspline(t: f32) -> vec3f { return vec3f(0.5 * (1.0 - t) * (1.0 - t), 0.5 + t * (1.0 - t), 0.5 * t * t); }
// Relief height (voxels) at world voxel column (wx, wz): heightAt of the terrain generator.
// The stepped pyramid over the relief (procedural.js, pyramidAt), or -1e30 outside it.
fn pyramidAt(wx: f32, wz: f32) -> f32 {
  if (R.pyrOn == 0) { return -1e30; }
  let d = max(abs(wx - R.pyr.x), abs(wz - R.pyr.y));
  if (d >= R.pyr.z) { return -1e30; }
  var c = i32(floor((R.pyr.w * (1.0 - d / R.pyr.z)) / R.pyr2.y));
  if (c > 0 && hash2(i32(floor(wx / 130.0)) + 7919 * c, i32(floor(wz / 130.0)), R.pyrSeed) < 0.12) { c -= 1; }
  return R.pyr2.z + min(R.pyr2.x, f32(c) * R.pyr2.y);
}
// Segment k at the place w + p, w whole voxels (procedural.js, riverPlace): x its position along it, y the distance to its bed's edge, z 0
// where it gives way to its neighbour (beyond a joint, on the neighbouring segment's side). All from its first point: far from the origin
// a sum of places has no room for its part.
fn riverPlace(k: i32, w: vec2f, p: vec2f) -> vec3f {
  let a = R.river[4 * k]; let b = R.river[4 * k + 1]; let n = R.river[4 * k + 2]; let part = bitcast<u32>(R.river[4 * k + 3].w);
  let r = (w - a.xy) + (p - vec2f(f32(part & 0xffffu), f32(part >> 16u)) / 65536.0);
  let d = b.xy; let l2 = dot(d, d);
  var t = 0.0;
  if (l2 > 0.0) { t = dot(r, d) / l2; }
  if (t < 0.0) {
    if (dot(r, n.xy) < 0.0) { return vec3f(0.0); }
    t = 0.0;
  } else if (t > 1.0) {
    if (dot(r - d, n.zw) > 0.0) { return vec3f(0.0); }
    t = 1.0;
  }
  return vec3f(t, length(r - t * d) - a.w, 1.0);
}
// The relief h with the rivers (procedural.js, riverRelief): min(C, max(h, E)), C the lowest bed plus its banks, E the dykes.
fn riverRelief(h: f32, w: vec2f, part: vec2f) -> f32 {
  var C = 1e30; var E = -1e30;
  for (var k = 0; k < R.riverN; k++) {
    let a = R.river[4 * k]; let b = R.river[4 * k + 1]; let m = R.river[4 * k + 3];
    let p = riverPlace(k, w, part);
    if (p.z == 0.0) { continue; }
    let y = a.z + p.x * (b.z - a.z);
    C = min(C, y + max(0.0, p.y) * b.w);
    if (m.x != 0.0) {
      var e = y;
      if (p.y > 0.0) { e = y + m.x - max(0.0, p.y - m.x / max(b.w, 1e-3) - m.y) * b.w; }
      E = max(E, e);
    }
  }
  return min(C, max(h, E));
}
// The bed's matter at (wx, wz) (procedural.js, riverMatter): the nearest bed's, 0 out of every bed.
fn riverMatter(wx: f32, wz: f32) -> i32 {
  var best = 1e30; var m = 0; let w = floor(vec2f(wx, wz));
  for (var k = 0; k < R.riverN; k++) {
    let p = riverPlace(k, w, vec2f(wx, wz) - w);
    if (p.z != 0.0 && p.y <= 0.0 && p.y < best) { best = p.y; m = max(i32(R.river[4 * k + 3].z), 1); }
  }
  return m;
}
// The lowest bed whose banks may reach box [x0, x1] x [z0, z1] under a relief of at most top (procedural.js, riverLow).
fn riverLow(x0: f32, z0: f32, x1: f32, z1: f32, top: f32) -> f32 {
  var low = 1e30;
  for (var k = 0; k < R.riverN; k++) {
    let a = R.river[4 * k]; let b = R.river[4 * k + 1];
    let y = min(a.z, b.z); let reach = a.w + max(0.0, top - y) / max(b.w, 1e-3);
    if (a.x + min(b.x, 0.0) - reach <= x1 && a.x + max(b.x, 0.0) + reach + 1.0 >= x0 && a.y + min(b.y, 0.0) - reach <= z1 && a.y + max(b.y, 0.0) + reach + 1.0 >= z0) { low = min(low, y); }
  }
  return low;
}
// The highest dyke that may rise above bottom in box [x0, x1] x [z0, z1] (procedural.js, riverHigh).
fn riverHigh(x0: f32, z0: f32, x1: f32, z1: f32, bottom: f32) -> f32 {
  var high = -1e30;
  for (var k = 0; k < R.riverN; k++) {
    let a = R.river[4 * k]; let b = R.river[4 * k + 1]; let m = R.river[4 * k + 3];
    if (m.x == 0.0) { continue; }
    let bank = max(b.w, 1e-3); let y = max(a.z, b.z) + m.x;
    if (y <= bottom) { continue; }
    let reach = a.w + m.x / bank + m.y + (y - bottom) / bank;
    if (a.x + min(b.x, 0.0) - reach <= x1 && a.x + max(b.x, 0.0) + reach + 1.0 >= x0 && a.y + min(b.y, 0.0) - reach <= z1 && a.y + max(b.y, 0.0) + reach + 1.0 >= z0) { high = max(high, y); }
  }
  return high;
}
// (the relief of the noises and of a grid, before the curves and the rivers, procedural.ts's baseAt; at the place w + p, w whole voxels:
// far from the origin a place in f32 has no room left for its part)
fn reliefBase(w: vec2i, p: vec2f) -> f32 {
  // (a grid of heights in place of the noises, 39.8)
  // (what a scene leaves off is told in the text, prune.rs: each of these conditions alone, for its branch to go whole)
  if (R.hm2.y == 2) { if (R.hm4.z == 0.0) { return gridAt(w, p); } }
  // (each octave twice the one before)
  var fbm = 0.0; var weight = 0.5; var x = farTimes(w.x, p.x, R.scales[0]); var z = farTimes(w.y, p.y, R.scales[0]);
  for (var o = 0; o < R.octaves; o++) {
    fbm += vnoiseAt(bitcast<i32>(x.x), bitcast<i32>(z.x), farFraction(x.y), farFraction(z.y), R.seedNoise) * weight; weight *= 0.5;
    x = farTwice(x); z = farTwice(z);
  }
  if (R.hm2.y == 2) { return gridAt(w, p) + R.hm4.z * fbm; }
  // (along the dunes' direction, in wavelengths: its fraction alone)
  let u = farTimes(w.x, p.x, R.scales[1]).y + farTimes(w.y, p.y, R.scales[2]).y;
  var dune: f32;
  if (R.lee > 0.0) {
    let bend = farNoise(w, p, R.scales[3], R.seedBends) + 0.5 * farNoise(w, p, R.scales[4], R.seedBends);
    let t = fract(farFraction(u) + bend * R.warp * 0.25 + R.phase);
    let s = select(0.0, t / (1.0 - R.lee), t < 1.0 - R.lee);
    dune = select(1.0 - (t - (1.0 - R.lee)) / R.lee, s * s * (3.0 - 2.0 * s), t < 1.0 - R.lee);
  } else {
    let d = 0.5 + 0.5 * sinTurn(u, fbm * R.warp * PI);
    dune = d * d;
  }
  var h = R.base + R.amplitude * dune + R.roughness * fbm;
  // (the medium scale, phase 32.9; the same in procedural.js)
  if (R.undulation != 0.0) {
    let warped = farNoise(w, p, R.scales[5], R.seedBends + 101) * R.undulationScale * 0.8;
    let q = p + vec2f(warped, -warped);
    h += R.undulation * (farNoise(w, q, R.scales[6], R.seedBends + 101) * 0.57 + farNoise(w, q, R.scales[7], R.seedBends + 101) * 0.29 + farNoise(w, q, R.scales[8], R.seedBends + 101) * 0.14);
  }
  if (R.mounds != 0.0) {
    let mx = farTimes(w.x, p.x, R.scales[9]); let mz = farTimes(w.y, p.y, R.scales[9]);
    let n = vnoiseAt(bitcast<i32>(mx.x) + 37, bitcast<i32>(mz.x) + 11, farFraction(mx.y), farFraction(mz.y), R.seedBends + 101);
    h += R.mounds * (smoothstep(0.6, 0.85, n) - (1.0 - smoothstep(0.15, 0.4, n)) * 0.6);
  }
  if (R.ripples != 0.0) {
    h += R.ripples * (0.5 + 0.5 * sinTurn(farTimes(w.x, p.x, R.scales[10]).y + farTimes(w.y, p.y, R.scales[11]).y, fbm * 9.0));
  }
  if (R.mountains != 0.0) {
    var r = 0.0; var k = 0.6;
    for (var o = 0; o < R.mountainOctaves; o++) {
      var f = R.scales[12 + min(o, 11)];
      if (o > 11) { f *= pow(2.1, f32(o - 11)); }
      let q = 1.0 - abs(2.0 * farNoise(w, p, f, R.seedRidges) - 1.0); r += q * q * k; k *= 0.45;
    }
    h += R.mountains * r * r;
  }
  if (R.hm2.y == 1) { h += gridAt(w, p); }
  return h;
}
// (then through the curves and the rivers; the curves' zones read a column, its whole voxels: p is in [0, 1))
fn reliefFinish(b: f32, w: vec2i, p: vec2f) -> f32 {
  var h = b;
  if (R.cv.x > 0) { h = curvesAt(h, f32(w.x), f32(w.y)); }
  if (R.riverN > 0) { h = riverRelief(h, vec2f(w), p); }
  return h;
}
fn reliefIn(w: vec2i, p: vec2f) -> f32 { return reliefFinish(reliefBase(w, p), w, p); }
fn reliefAt(wx: f32, wz: f32) -> f32 { let w = floor(vec2f(wx, wz)); return reliefIn(vec2i(w), vec2f(wx, wz) - w); }
// ---- The relief displaced in volume (displacement.rs: the same integers). The map is read beside a point, into the rock or out of it, by
// what the rules make of its place along the wall and up it, for each of the two families of joints. R.dspFrame: the recipes' frames, five
// vec4 each (Recipe::words); R.dspRule: the rules of them all, four each (Displacement::words).
// (false where the terrain has no such rule: its pipeline is made without this code)
override DISPLACED: bool = true;
// (What a displaced terrain does not need, a constant turns off; what it is also between a line `#if`, with one of `cracked`, `one` and
// `several`, and a line `#end`, terrain_gen.rs takes out of the text first: the driver goes through all a constant turns off before it drops
// it, twenty seconds more for such a scene's first load.)
// (false where no recipe has slabs)
override CRACKED: bool = true;
// (the recipes a node may read at once: 1 where no other moves walls, the program then what it is for one)
override DSP_SIDES: i32 = 4;
// (where one alone moves walls, which of the terrain's recipes it is; -1: told by node)
override DSP_ONLY: i32 = -1;
// (what the rules make of the places along the walls a node's cells are at, by recipe, by family, by lane and up them: told once for all of
// them; 1 word where nothing is moved across)
override DSP_TAB: u32 = 1u;
const DSP_LANES = 44;
const DSP_ROWS = 30;
var<workgroup> dspTab: array<u32, DSP_TAB>;
// (the node's columns and their border, -1 to 17 each way, for the recipe that moves them most, then, 361 further on, for the next one:
// their lanes and their beds' height about the node's middle, a byte each, whether there is one, which of the node's; how much each family
// moves them)
override DSP_COLS: u32 = 1u;
var<workgroup> dspCols: array<vec2u, DSP_COLS>;
// (how far down their ground is cut, 1/16 of a voxel)
override DSP_CUTS: u32 = 1u;
var<workgroup> dspCut: array<i32, DSP_CUTS>;
// (the lowest and the highest of those three, by recipe of the node)
var<workgroup> dspLo: array<atomic<u32>, 12>;
var<workgroup> dspHi: array<atomic<u32>, 12>;
// (per recipe of the terrain, whether it may move walls over the node (1), cut its ground (2))
var<workgroup> dspOn: array<u32, 12>;
// (the same together, two bits each; the node's recipes that move walls: how many, which; for each, the node's middle: its lanes, its beds'
// height; the table's first lane of each family, its first row; its lanes, its rows, its first place; how many places in all)
var<private> dMask: u32;
var<private> dN: i32;
var<private> dWho: array<i32, 4>;
var<private> dMid: array<vec3i, 4>;
var<private> dFirst: array<vec3i, 4>;
var<private> dSize: array<vec3i, 4>;
var<private> dPlaces: i32;
const DSP_FAMILY = 0x3c6ef35f;
fn dspNoise(x: i32, y: i32, size: vec2i, seed: i32) -> i32 {
  let cx = ruleCell(x, size.x); let cy = ruleCell(y, size.y);
  let tx = (x - cx * size.x) * 4096 / size.x; let ty = (y - cy * size.y) * 4096 / size.y;
  let fx = (((tx * tx) >> 12u) * (3 * 4096 - 2 * tx)) >> 12u; let fy = (((ty * ty) >> 12u) * (3 * 4096 - 2 * ty)) >> 12u;
  let a = i32(ruleHash(cx, cy, seed) & 32767u); let b = i32(ruleHash(cx + 1, cy, seed) & 32767u);
  let c = i32(ruleHash(cx, cy + 1, seed) & 32767u); let d = i32(ruleHash(cx + 1, cy + 1, seed) & 32767u);
  let p = a + (((b - a) * fx) >> 12u); let q = c + (((d - c) * fx) >> 12u);
  return p + (((q - p) * fy) >> 12u) - 16384;
}
// A place between the fissures of one axis: the block, its middle, the nearer fissure and how far it is (1/16 of a voxel).
fn dspFissure(i: i32, other: i32, seed: i32) -> u32 { return ruleHash(i, other, seed); }
fn dspLine(i: i32, l: i32, irr: i32, other: i32, seed: i32) -> i32 { return i * l + (((i32(dspFissure(i, other, seed) & 1023u) - 512) * irr * (l >> 6u)) >> 12u); }
fn dspBetween(p: i32, l: i32, irr: i32, other: i32, seed: i32) -> vec4i {
  let i = ruleCell(p, l);
  let a = dspLine(i, l, irr, other, seed); let b = dspLine(i + 1, l, irr, other, seed);
  var block = i; var lo = a; var hi = b;
  if (p < a) { block = i - 1; lo = dspLine(i - 1, l, irr, other, seed); hi = a; } else if (p >= b) { block = i + 1; lo = b; hi = dspLine(i + 2, l, irr, other, seed); }
  if (p - lo < hi - p) { return vec4i(block, (lo + hi) >> 1u, block, p - lo); }
  return vec4i(block, (lo + hi) >> 1u, block + 1, hi - p);
}
// How open a fissure is at its most (0 to 254), then along its way (0 to 256).
fn dspStrength(hash: u32) -> i32 { let v = i32((hash >> 10u) & 255u); return (v * v) >> 8u; }
fn dspOpenAlong(edge: i32, along: i32, l: i32, seed: i32) -> i32 {
  let c = ruleCell(along, l); let t = (along - c * l) * 256 / l; let f = (((t * t) >> 8u) * (3 * 256 - 2 * t)) >> 8u;
  let a = i32(ruleHash(c, edge, seed) & 1023u); let b = i32(ruleHash(c + 1, edge, seed) & 1023u);
  return clamp((a * (256 - f) + b * f) / 512 - 224, 0, 256);
}
// The whole part of a square root, exact.
fn dspRoot(v: i32) -> i32 { var r = i32(sqrt(f32(v))); while (r * r > v) { r--; } while ((r + 1) * (r + 1) <= v) { r++; } return r; }
// How far a place t from its nearer fissure is hollowed: by the fissure, then by the edge worn round.
fn dspWorn(t: i32, r: vec4i, f: i32, stands: i32, part: i32, s: i32) -> i32 {
  var out = 0;
  if (r.x >= s && f > 0) {
    let w = (r.x * (64 + ((f * 3) >> 2u))) >> 4u;
    if (t < w) { out += ((r.y * f) >> 4u) / part * (w - t) / w; }
  }
  if (2 * r.z >= s && r.z > 0) {
    let e = 32 * r.z;
    if (t < e) { let q = e - t; out += ((16 * r.z * (q * q / e) / e) * max(f, stands)) >> 8u; }
  }
  return out;
}
// A block's face: how far it stands out at a place (from its middle), how much of its rule's depth that is (0 to 256).
fn dspFace(h: u32, depth: i32, tilt: i32, off: vec2i) -> vec2i {
  let u = i32(h & 1023u) * 2 - 1023; let v = (((u * u) >> 10u) * u) >> 10u;
  var d = v * (16 * depth) / 1023;
  if (tilt > 0) {
    d += (((((i32((h >> 10u) & 1023u) - 512) * tilt) >> 5u) * (off.x >> 4u)) >> 8u) + (((((i32((h >> 20u) & 1023u) - 512) * tilt) >> 5u) * (off.y >> 4u)) >> 8u);
  }
  return vec2i(d, clamp(v >> 2u, 0, 256));
}
// What a rule of blocks adds at a place.
fn dspBlockAt(a: vec4i, b: vec4i, r: vec4i, p: vec2i, seed: i32, s: i32) -> i32 {
  let l = 16 * a.yz; let c = vec2i(ruleCell(p.x, l.x), ruleCell(p.y, l.y));
  var best = 0x7fffffff; var next = 0x7fffffff; var h = 0u; var hn = 0u; var off = vec2i(0);
  for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
    let at = c + vec2i(i, j); let g = ruleHash(at.x, at.y, seed);
    let f = p - (at * l + l / 2 + (((vec2i(i32(g & 1023u), i32((g >> 10u) & 1023u)) - 512) * b.x * (l >> vec2u(6u))) >> vec2u(12u)));
    let e = f * 4096 / l; let d = e.x * e.x + e.y * e.y;
    if (d < best) { next = best; hn = h; best = d; h = g; off = f; } else if (d < next) { next = d; hn = g; }
  } }
  let far = ((dspRoot(next) - dspRoot(best)) * (min(l.x, l.y) >> 4u)) >> 9u;
  let o = dspFace((h * 0x9e3779b1u) ^ (h >> 7u), a.w, b.y, off);
  let edge = (h + hn) * 0x85ebca6bu;
  return o.x - dspWorn(far, r, dspStrength(edge ^ (edge >> 15u)), o.y, 1, s);
}
// What rule k adds at a place along the wall and up it, in 1/16 of a voxel.
fn dspRuleAt(k: i32, p0: vec2i, bent0: vec2i, fam: i32, s: i32) -> i32 {
  let a = R.dspRule[4 * k]; let b = R.dspRule[4 * k + 1]; let c = R.dspRule[4 * k + 2]; let g = R.dspRule[4 * k + 3];
  let seed = c.z ^ (fam * DSP_FAMILY);
  // (its part of the wall, then askew)
  var portion = 256;
  if (g.y > 0) { portion = 256 - ((g.y * clamp(128 - dspNoise(p0.x, p0.y, 4 * a.yz, seed ^ 0x3ad7) / 48, 0, 256)) >> 8u); }
  let lean = g.x * (1 - 2 * fam);
  var p = p0; var bent = bent0;
  if (a.x == 1) { p.y += (lean * p0.x) >> 8u; bent.y += (lean * bent0.x) >> 8u; } else { p.x += (lean * p0.y) >> 8u; bent.x += (lean * bent0.y) >> 8u; }
  if (a.x == 4) { return (dspBlockAt(a, b, vec4i(b.zw, c.x, 0), bent, seed, s) * portion) >> 8u; }
  if (a.x >= 2) {
    var v = 0; var sum = 0;
    for (var o = 0; o < c.y; o++) {
      let g = 1 << u32(c.y - 1 - o);
      sum += g;
      if (o > 0 && (c.w >> u32(o)) < 2 * s) { continue; }
      let n = dspNoise(p.x, p.y, max(a.yz >> vec2u(u32(o)), vec2i(2)), seed ^ ((o + 1) * 0x165667b1));
      v += g * select(n, 16384 - 2 * abs(n), a.x == 2);
    }
    return (((a.w * (v / sum)) >> 10u) * portion) >> 8u;
  }
  // (its fissures that run through, then those of the block between them)
  let l = 16 * a.yz; let up = a.x == 1;
  let pm = select(bent.x, bent.y, up); let po = select(bent.y, bent.x, up); let lo = select(l.y, l.x, up);
  let m = dspBetween(pm, select(l.x, l.y, up), b.x, 17, seed);
  let own = seed ^ 0x51ed270b;
  let o = dspBetween(po, lo, b.x, m.x, own);
  let h = ruleHash(m.x, o.x, seed ^ 0x2c1b3c6d);
  let d = dspFace(h, a.w, b.y, vec2i(pm - m.y, po - o.y));
  let r = vec4i(b.zw, c.x, 0);
  let open = dspOpenAlong(m.z, po, (lo * 3) >> 2u, seed ^ 0x0b5f);
  let depth = d.x - dspWorn(m.w, r, (dspStrength(dspFissure(m.z, 17, seed)) * open) >> 8u, d.y, 1, s) - dspWorn(o.w, r, dspStrength(dspFissure(o.z, m.x, own)), d.y, 2, s);
  return (depth * portion) >> 8u;
}
// What recipe q's rules make of a place along a family's walls and up them.
fn dspDepth(q: i32, fam: i32, p: i32, y: i32, s: i32) -> i32 {
  let bend = R.dspFrame[5 * q + 2]; let f = R.dspFrame[5 * q + 3]; let seed = f.x ^ (fam * DSP_FAMILY);
  var bent = vec2i(16 * p, 16 * y);
  if (any(bend.zw != vec2i(0))) {
    let small = max(bend.xy / 3, vec2i(2)); let fine = max(bend.xy / 9, vec2i(2));
    let s0 = seed ^ 0x2545; let s1 = seed ^ (0x2545 + 0x6c8e);
    bent.x += bend.z * ((4 * dspNoise(p, y, bend.xy, s0) + 2 * dspNoise(p, y, small, s0 ^ 0x1357) + dspNoise(p, y, fine, s0 ^ 0x2468)) / 7) / 1024;
    bent.y += bend.w * ((4 * dspNoise(p, y, bend.xy, s1) + 2 * dspNoise(p, y, small, s1 ^ 0x1357) + dspNoise(p, y, fine, s1 ^ 0x2468)) / 7) / 1024;
  }
  var d = 0;
  for (var k = f.y; k < f.y + f.z; k++) { if (4 * s <= R.dspRule[4 * k + 2].w) { d += dspRuleAt(k, vec2i(p, y), bent, fam, s); } }
  return clamp(d, -32000, 32000);
}
// (which of the node's recipes: always its first where it can have no other)
fn dspSlot(j: i32) -> i32 { if (DSP_SIDES == 1) { return 0; } return j; }
// (which of the terrain's: told with the program where one alone moves walls)
fn dspWhich(j: i32) -> i32 { if (DSP_ONLY >= 0) { return DSP_ONLY; } return dWho[j]; }
// The same for place `row` of lane `lane` of the node's recipe j, every second voxel (cells of a voxel) or in cells of s: from the node's
// table, which holds all its cells are at (what the rules make of a place is worked out there alone: copied into each of its readers, the
// program took minutes to compile).
fn dspPlaced(j: i32, fam: i32, lane: i32, row: i32, s: i32) -> i32 {
  let first = dFirst[j]; let size = dSize[j];
  let l = clamp(lane - first[fam], 0, size.x - 1); let r = clamp(row - first.z, 0, size.y - 1);
  let i = u32(size.z + r + size.y * (l + size.x * fam)); let w = dspTab[i >> 1u];
  return i32(select(w << 16u, w, (i & 1u) != 0u)) >> 16u;
}
// For a cell of s voxels: those of a voxel between the places told every second one.
fn dspCellDepth(j: i32, fam: i32, lane: i32, row: i32, s: i32) -> i32 {
  if (s > 1) { return dspPlaced(j, fam, lane, row, s); }
  let a = lane >> 1u; let b = (lane + 1) >> 1u; let c = row >> 1u; let d = (row + 1) >> 1u;
  return (dspPlaced(j, fam, a, c, 1) + dspPlaced(j, fam, b, c, 1) + dspPlaced(j, fam, a, d, 1) + dspPlaced(j, fam, b, d, 1) + 2) >> 2u;
}
// Two of the table's entries, its i'th word.
fn dspTell(i: u32, s: i32) -> u32 {
  // (every second place in cells of a voxel: half as many hold the node)
  let by = select(s, 2, s == 1); let half = select((s - 1) >> 1u, 0, s == 1); var out = 0u;
  for (var k = 0u; k < 2u; k++) {
    let n = i32(2u * i + k);
    if (n >= dPlaces) { continue; }
    var j = 0;
//#if several
    if (DSP_SIDES > 1) { for (var o = 1; o < dN; o++) { if (n >= dSize[o].z) { j = o; } } }
//#end
    let size = dSize[j]; let first = dFirst[j];
    let fam = (n - size.z) / (size.x * size.y); let m = (n - size.z) % (size.x * size.y);
    // (a family that moves none of the node's columns)
    if (atomicLoad(&dspHi[3 * j + min(fam, 1)]) == 0u || fam > 1) { continue; }
    let d = dspDepth(dspWhich(j), fam, (first[fam] + m / size.y) * by + half, (first.z + m % size.y) * by + half, s);
    out |= (u32(d) & 0xffffu) << (16u * k);
  }
  return out;
}
// What one of the node's recipes does to a column (its slot, -1: none): its lane along each family's walls and its beds' height about the
// node's middle (in cells), how much each family moves it.
struct DspSide { lane: vec2i, share: vec2i, up: i32, slot: i32 };
// A column where the rules act: the two recipes that move it across most, how far down its ground is cut (1/16 of a voxel), whether any of
// it is (0: the relief there is the map's).
struct DspColumn { a: DspSide, b: DspSide, cut: i32, most: i32 };
fn dspGuide(k: i32, x: i32, z: i32, most: i32) -> i32 {
  let a = R.zoneHead[2 * k]; let b = R.zoneHead[2 * k + 1]; let c = b.x;
  if (TILED) { if (b.y < 0) { return ((tiledZone(k, x, z) * 8 / (c * c) - 1024) * most) >> 8u; } }
  let rx = x - a.x; let rz = z - a.y;
  let gx = ruleCell(rx, c); let gz = ruleCell(rz, c); let fx = rx - gx * c; let fz = rz - gz * c;
  let aa = zoneAt(b.y, a.z, a.w, gx, gz) * (c - fx) + zoneAt(b.y, a.z, a.w, gx + 1, gz) * fx;
  let bb = zoneAt(b.y, a.z, a.w, gx, gz + 1) * (c - fx) + zoneAt(b.y, a.z, a.w, gx + 1, gz + 1) * fx;
  return (((aa * (c - fz) + bb * fz) * 8 / (c * c) - 1024) * most) >> 8u;
}
fn dspWander(q: i32, p: i32, along: i32, seed: i32) -> i32 {
  let bend = R.dspFrame[5 * q + 2];
  if (bend.z == 0) { return p; }
  return p + bend.z * dspNoise(along, p, vec2i(2 * bend.x, 8 * bend.x), R.dspFrame[5 * q + 3].x ^ seed) / 16384;
}
// (recipe q: its place along each family's walls, its beds' height)
fn dspPlace(q: i32, x: i32, z: i32) -> vec3i {
  let t = R.dspFrame[5 * q + 1];
  let a = (x * t.x + z * t.y) >> 9u; let b = (z * t.x - x * t.y) >> 9u;
  return vec3i(dspWander(q, b, a, 0x7a3d), dspWander(q, a, b, 0x19e5), (t.z * a + t.w * b) >> 8u);
}
// (what zone k gives of 256 at a column, the zone `out` taken out of it)
fn dspWeight(k: i32, out: i32, x: i32, z: i32) -> i32 {
  var v = zoneWeight(k, f32(x), f32(z));
  if (out >= 0 && v > 0) { v = v * (255 - zoneWeight(out, f32(x), f32(z))) / 255; }
  return v + (v >> 7u);
}
//#if cracked
// What rule k, of slabs, cuts down of the ground at a place seen from above (displacement.rs: slab_at).
fn dspSlab(k: i32, p: vec2i, bent: vec2i, frame: i32, s: i32) -> i32 {
  let a = R.dspRule[4 * k]; let b = R.dspRule[4 * k + 1]; let c = R.dspRule[4 * k + 2]; let g = R.dspRule[4 * k + 3];
  let seed = frame ^ c.z;
  var portion = 256;
  if (g.y > 0) { portion = 256 - ((g.y * clamp(128 - dspNoise(p.x, p.y, 4 * a.yz, seed ^ 0x3ad7) / 48, 0, 256)) >> 8u); }
  if (portion == 0) { return 0; }
  let l = 16 * a.yz; let q = vec2i(bent.x + ((g.x * bent.y) >> 8u), bent.y);
  let least = min(a.y, a.z); let way = dspNoise(p.x, p.y, max(a.yz >> vec2u(1u), vec2i(8)), seed ^ 0x6e1b);
  // (the slab it is on, then the line to each of those about it)
  var cell = vec2i(ruleCell(q.x, l.x), ruleCell(q.y, l.y)); let first = cell;
  var best = 0x7fffffff; var h = 0u; var e = vec2i(0); var off = vec2i(0);
  var gap = 0; var deep = 0; var worn = 0;
  let gaps = b.z > 0 && 2 * b.z >= s; let edges = c.x > 0 && 2 * c.x >= s;
  for (var n = 0; n < 18; n++) {
    if (n == 9 && !(gaps || edges)) { break; }
    let at = select(cell, first, n < 9) + vec2i(n % 3 - 1, (n / 3) % 3 - 1);
    if (n >= 9 && n % 9 == 4) { continue; }
    let o = ruleHash(at.x, at.y, seed);
    let f = q - (at * l + l / 2 + vec2i(((at.y & 1) * 2 - 1) * (l.x / 4), 0) + (((vec2i(i32(o & 1023u), i32((o >> 10u) & 1023u)) - 512) * b.x * (l >> vec2u(6u))) >> vec2u(12u)));
    let v = f * 4096 / l; let d = v.x * v.x + v.y * v.y - i32((o >> 20u) & 1023u) * b.x * 16;
    if (n < 9) {
      if (d < best) { best = d; h = o; e = v; off = f; cell = at; }
      continue;
    }
    let w = (v - e) * least / a.yz;
    let t = (min(max(d - best, 0) / (2 * max(dspRoot(w.x * w.x + w.y * w.y), 1)), 32767) * least) >> 8u;
    let edge = (h + o) * 0x85ebca6bu;
    let open = (clamp(((i32(((edge ^ (edge >> 15u)) >> 10u) & 255u) * 5) >> 2u) - 64, 0, 256) * clamp(176 + way / 80, 0, 256)) >> 8u;
    let wide = (b.z * open) >> 4u;
    if (gaps && t < wide) {
      let u = (wide - t) * 256 / wide; let down = 256 - (((256 - u) * (256 - u)) >> 8u);
      if (down > gap) { gap = down; deep = (b.w * (128 + (open >> 1u))) >> 4u; }
    }
    let r = 32 * c.x;
    if (edges && t < r) { let u = r - t; worn = max(worn, 16 * c.x * (u * u / r) / r); }
  }
  let o = (h * 0x9e3779b1u) ^ (h >> 7u);
  let u = i32(o & 1023u) * 2 - 1023; let v = (u + ((((u * u) >> 10u) * u) >> 10u)) >> 1u;
  var top = -(v * (16 * a.w) / 1023);
  top -= (((((i32((o >> 10u) & 1023u) - 512) * b.y) >> 5u) * (off.x >> 4u)) >> 8u) + (((((i32((o >> 20u) & 1023u) - 512) * b.y) >> 5u) * (off.y >> 4u)) >> 8u);
  top += worn;
  if (deep > top) { top += ((deep - top) * gap) >> 8u; }
  return (top * portion) >> 8u;
}
// How far down the slabs of the node's recipes cut the ground at a column.
fn dspCutAt(x: i32, z: i32, s: i32) -> i32 {
  var cut = 0;
  for (var q = 0; q < R.dsp.x; q++) {
    if (((dMask >> u32(2 * q)) & 2u) == 0u) { continue; }
    let t = R.dspFrame[5 * q + 1]; let bend = R.dspFrame[5 * q + 2]; let f = R.dspFrame[5 * q + 3]; let g = R.dspFrame[5 * q + 4];
    let most = dspWeight(g.x, R.dspFrame[5 * q].y, x, z);
    if (most == 0) { continue; }
    let at = vec2i((x * t.x + z * t.y) >> 5u, (z * t.x - x * t.y) >> 5u); let p = at >> vec2u(4u);
    var bent = at;
    if (bend.z != 0) {
      for (var k = 0; k < 2; k++) {
        let seed = f.x ^ (0x71c3 + 0x6c8e * k);
        var v = 0;
        for (var o = 0; o < 3; o++) {
          let l = select(select(bend.x / 9, bend.x / 3, o == 1), bend.x, o == 0);
          v += (4 >> u32(o)) * dspNoise(p.x, p.y, vec2i(max(l, 2)), seed ^ select(select(0x2468, 0x1357, o == 1), 0, o == 0));
        }
        bent[k] += bend.z * (v / 7) / 1024;
      }
    }
    var d = 0;
    for (var k = f.y + f.z; k < f.y + f.z + g.y; k++) { if (4 * s <= R.dspRule[4 * k + 2].w) { d += dspSlab(k, p, bent, f.x, s); } }
    cut += (d * most) >> 8u;
  }
  return cut;
}
//#end
// How much the node's recipe j moves a column: which, by family, the most of the two (-1: it does not act there).
fn dspMoved(j: i32, x: i32, z: i32) -> vec4i {
  let f = R.dspFrame[5 * dspWhich(j)];
  let most = dspWeight(f.x, f.y, x, z);
  if (most == 0) { return vec4i(-1, 0, 0, 0); }
  let share = vec2i(dspGuide(f.z, x, z, most), dspGuide(f.w, x, z, most));
  return vec4i(j, share, max(abs(share.x), abs(share.y)));
}
// That kept at `to`, less the third's where three recipes meet, which goes out without a step.
fn dspPut(to: u32, own: vec4i, third: i32, x: i32, z: i32, s: i32) {
  let j = dspSlot(own.x); var share = own.yz;
  if (third > 0) { share = share * (own.w - third) / own.w; }
  let p = dspPlace(dspWhich(j), x, z);
  let a = clamp(vec3i(ruleCell(p.x, s), ruleCell(p.y, s), ruleCell(p.z, s)) - dMid[j] + vec3i(128), vec3i(1), vec3i(255));
  dspCols[to] = vec2u(u32(a.x | (a.y << 8u) | (a.z << 16u)) | (1u << 24u) | (u32(j) << 25u), u32(share.x + 2048) | (u32(share.y + 2048) << 16u));
  if (share.x != 0) { atomicMin(&dspLo[3 * j], u32(a.x)); atomicMax(&dspHi[3 * j], u32(a.x)); }
  if (share.y != 0) { atomicMin(&dspLo[3 * j + 1], u32(a.y)); atomicMax(&dspHi[3 * j + 1], u32(a.y)); }
  atomicMin(&dspLo[3 * j + 2], u32(a.z)); atomicMax(&dspHi[3 * j + 2], u32(a.z));
}
// Column i of the node and its border, kept for all that reads it (after dMid).
fn dspKeep(i: u32, nd: vec4i, s: i32) {
  let half = (s - 1) >> 1u;
  let x = (nd.y * 16 + i32(i % 19u) - 1) * s + half; let z = (nd.w * 16 + i32(i / 19u) - 1) * s + half;
//#if one
  if (DSP_SIDES == 1) {
    dspCols[i] = vec2u(0u);
    if (dN > 0) { let own = dspMoved(0, x, z); if (own.x >= 0) { dspPut(i, own, 0, x, z, s); } }
  }
//#end
//#if several
  if (DSP_SIDES > 1) {
  // (the two that move it most: which, how much; how much the third would)
  var one = vec4i(-1, 0, 0, 0); var two = one; var third = 0; var n = 0;
  for (var j = 0; j < dN; j++) {
    let own = dspMoved(j, x, z);
    if (own.x < 0) { continue; }
    n++;
    if (n == 1 || own.w > one.w) { third = two.w; two = one; one = own; }
    else if (n == 2 || own.w > two.w) { third = two.w; two = own; }
    else { third = max(third, own.w); }
  }
  for (var k = 0; k < 2; k++) {
    var own = one;
    if (k == 1) { own = two; }
    let to = i + 361u * u32(k);
    if (own.x < 0) { dspCols[to] = vec2u(0u); continue; }
    dspPut(to, own, third, x, z, s);
  }
  }
//#end
//#if cracked
  if (CRACKED) { dspCut[i] = dspCutAt(x, z, s); }
//#end
}
fn dspSide(a: vec2u) -> DspSide {
  let v = vec3i((a.xxx >> vec3u(0u, 8u, 16u)) & vec3u(255u)) - vec3i(128);
  return DspSide(v.xy, vec2i((a.yy >> vec2u(0u, 16u)) & vec2u(0xffffu)) - vec2i(2048), v.z, select(-1, i32((a.x >> 25u) & 3u), (a.x >> 24u) != 0u));
}
// Column (x, z) of the node (-1 to 17).
fn dspColumnAt(x: i32, z: i32) -> DspColumn {
  let i = x + 1 + 19 * (z + 1);
  var w: DspColumn;
  w.a = dspSide(dspCols[i]); w.b.slot = -1;
//#if several
  if (DSP_SIDES > 1) { w.b = dspSide(dspCols[i + 361]); }
//#end
  if (CRACKED) { w.cut = dspCut[i]; }
  w.most = select(0, 1, w.a.slot >= 0 || w.cut != 0);
  return w;
}
// The table's places and size, once the node's columns are kept: for each of its recipes the lanes they are at, the rows of the node's cells,
// of those around them and of those under them that may carry its snow.
fn dspFrames(nd: vec4i, s: i32) {
  let under = select(1, 1 + i32(ceil(R.snow * 1.45 / f32(s))), R.snow > 0.0);
  dPlaces = 0;
  for (var j = 0; j < min(dN, DSP_SIDES); j++) {
    let lo = vec3i(i32(atomicLoad(&dspLo[3 * j])), i32(atomicLoad(&dspLo[3 * j + 1])), i32(atomicLoad(&dspLo[3 * j + 2]))) - vec3i(128);
    let hi = vec3i(i32(atomicLoad(&dspHi[3 * j])), i32(atomicLoad(&dspHi[3 * j + 1])), i32(atomicLoad(&dspHi[3 * j + 2]))) - vec3i(128);
    // (none of its columns)
    if (hi.z < lo.z) { dSize[j] = vec3i(1, 1, dPlaces); continue; }
    var a = dMid[j] + lo + vec3i(0, 0, nd.z * 16 - under); var b = dMid[j] + hi + vec3i(0, 0, nd.z * 16 + 17);
    if (s == 1) { a = a >> vec3u(1u); b = (b + vec3i(1)) >> vec3u(1u); }
    let rows = clamp(b.z - a.z + 1, 1, DSP_ROWS);
    // (as many as are left to it: three recipes in a node of cells of a metre)
    let lanes = clamp(max(b.x - a.x, b.y - a.y) + 1, 1, min(DSP_LANES, max((2 * i32(DSP_TAB) - dPlaces) / (2 * rows), 1)));
    dSize[j] = vec3i(lanes, rows, dPlaces); dPlaces += 2 * lanes * rows;
    dFirst[j] = vec3i(a.xy, b.z - rows + 1);
  }
  dPlaces = min(dPlaces, 2 * i32(DSP_TAB));
}
// How far aside one of its recipes has the relief read for a point of a column, in 1/16 of a voxel.
fn dspAside(q: DspSide, y: i32, s: i32) -> vec2i {
  let j = dspSlot(q.slot);
  let row = ruleCell(y, s) + q.up + dMid[j].z; let t = R.dspFrame[5 * dspWhich(j) + 1];
  var d = vec2i(0);
  if (q.share.x != 0) { d.x = (dspCellDepth(j, 0, q.lane.x + dMid[j].x, row, s) * q.share.x) >> 10u; }
  if (q.share.y != 0) { d.y = (dspCellDepth(j, 1, q.lane.y + dMid[j].y, row, s) * q.share.y) >> 10u; }
  return vec2i((d.x * t.x - d.y * t.y) >> 9u, (d.x * t.y + d.y * t.x) >> 9u);
}
// Where the relief is read for a point of the column, in 1/16 of a voxel.
fn dspReadAt(p: vec3i, w: DspColumn, s: i32) -> vec2i {
  var at = 16 * p.xz;
  if (w.a.slot >= 0) { at += dspAside(w.a, p.y, s); }
//#if several
  if (DSP_SIDES > 1) { if (w.b.slot >= 0) { at += dspAside(w.b, p.y, s); } }
//#end
  return at;
}
// The relief there, its ground cut. (On cut ground a column's cells all read it at one place: the last one read is kept. Elsewhere it is not,
// and the line that keeps it is left out: a condition in front of the relief alone, the driver compiles it in half the time it takes when
// it is also kept, 13 s against 25.)
var<private> dLastAt: vec2i = vec2i(-2147483647, 0);
var<private> dLast: f32;
fn dspRelief(q: vec2i, cut: i32) -> f32 {
  var h = dLast;
  if (!CRACKED || any(q != dLastAt)) { h = max(0.0, reliefIn(q >> vec2u(4u), vec2f(q & vec2i(15)) / 16.0)); }
//#if cracked
  if (CRACKED) { dLastAt = q; dLast = h; h = max(0.0, h - f32(cut) / 16.0); }
//#end
  return h;
}
// Whether the cell of s voxels centred on p is matter (displacement.rs: filled).
fn dspFilled(p: vec3i, s: i32, w: DspColumn) -> bool { return f32(p.y - ((s - 1) >> 1u)) < dspRelief(dspReadAt(p, w, s), w.cut); }
// How far over the displaced surface the middle of cell c of the node is, up; the surface's normal near it, and how far the cell's lower corner is
// along it (displacement.rs: normal).
fn dspOver(c: vec3i, nd: vec4i, s: i32) -> f32 {
  let w = dspColumnAt(c.x, c.z); let p = (nd.yzw * 16 + c) * s + vec3i((s - 1) >> 1u);
  return f32(p.y) - dspRelief(dspReadAt(p, w, s), w.cut);
}
fn dspNormal(c: vec3i, nd: vec4i, s: i32) -> vec4f {
  let e = select(1, 2, s == 1);
  var g = vec3f(0.0); var own = 0.0;
  for (var k = 0; k < 7; k++) {
    var q = c; let a = k / 2; let way = select(e, -e, (k & 1) != 0);
    if (k < 6) { q[a] += way; }
    let v = dspOver(q, nd, s);
    if (k < 6) { g[a] += v * f32(sign(way)); } else { own = v; }
  }
  g /= 2.0 * f32(e * s);
  let l = length(g);
  if (l < 1e-6) { return vec4f(0.0); }
  // (from the middle of its voxel to the cell's lower corner)
  return vec4f(g / l, (own - (f32((s - 1) >> 1u) + 0.5) * (g.x + g.y + g.z)) / l);
}
//#if cracked
// The same about a block (its first cell b0) whose ground alone is cut, from its columns' heights two cells around; its distance in cells, 9
// where they stand apart (procedural.rs: level_normal).
fn dspTop(x: i32, z: i32, s: i32) -> f32 {
  let i = clamp(x, -1, 16); let j = clamp(z, -1, 16);
  return H[i + 1 + 18 * (j + 1)] - f32(dspCut[i + 1 + 19 * (j + 1)]) / f32(16 * s);
}
fn dspLevel(b0: vec3i, nd: vec4i, s: i32) -> vec4f {
  let y = f32(nd.z * 16 + b0.y + 1);
  var g = vec3f(0.0);
  for (var n = 0; n < 9; n++) {
    if (n == 4) { continue; }
    let i = n % 3 - 1; let j = n / 3 - 1;
    let v = clamp(y - dspTop(b0.x + 1 + 2 * i, b0.z + 1 + 2 * j, s), -6.0, 6.0);
    g.x += f32(i) * select(0.25, 0.5, j == 0) * v; g.z += f32(j) * select(0.25, 0.5, i == 0) * v;
  }
  g.y = 4.0 * clamp(1.0 - (dspTop(b0.x + 1, b0.z + 1, s) - y - 1.0) / 8.0, 0.15, 1.0);
  let way = normalize(g);
  let t = vec4f(dspTop(b0.x, b0.z, s), dspTop(b0.x + 1, b0.z, s), dspTop(b0.x, b0.z + 1, s), dspTop(b0.x + 1, b0.z + 1, s));
  let apart = max(max(t.x, t.y), max(t.z, t.w)) - min(min(t.x, t.y), min(t.z, t.w));
  return vec4f(way, select(9.0, way.y * (y - 0.25 * (t.x + t.y + t.z + t.w) - 0.5), apart <= 2.0));
}
//#end
// Whether recipe q may move walls over the voxel columns of node nd and its apron (1), cut their ground (2).
fn dspActs(q: i32, nd: vec4i, si: i32) -> u32 {
  let x0 = f32((nd.y * 16 - 1) * si); let x1 = f32((nd.y * 16 + 17) * si); let z0 = f32((nd.w * 16 - 1) * si); let z1 = f32((nd.w * 16 + 17) * si);
  let f = R.dspFrame[5 * q]; let g = R.dspFrame[5 * q + 4].x;
  var on = 0u;
  for (var k = 0; k < 3; k++) {
    let zone = select(select(g, f.x, k == 1), f.y, k == 0);
    if (zone < 0 || (k == 1 && f.z < 0)) { continue; }
    let span = zoneSpan(zone, x0, x1, z0, z1);
    if (k == 0) { if (span.x == 255) { return 0u; } } else if (span.y > 0) { on |= u32(k); }
  }
  return on;
}
// What may act over the node, told apart: after the first barrier, which keeps dspOn.
fn dspStart(si: i32) {
  dMask = 0u; dN = 0;
  for (var q = 0; q < R.dsp.x; q++) {
    dMask |= dspOn[q] << u32(2 * q);
    if ((dspOn[q] & 1u) != 0u && dN < DSP_SIDES && f32(4 * si) <= f32(R.dspFrame[5 * q + 3].w)) { dWho[dN] = q; dN++; }
  }
}
// Bounds of the relief given by data over a box of voxel columns, its curves and rivers counted (procedural.rs: bounds).
fn dspMapRange(x0: f32, x1: f32, z0: f32, z1: f32) -> vec2f {
  let g = gridRange(x0, x1, z0, z1);
  var b = g.xy;
  if (R.cv.x > 0) { b = curvesBound(g.x, g.y, x0, x1, z0, z1); }
  if (R.riverN > 0) { let top = b.y; b = vec2f(min(b.x, riverLow(x0, z0, x1, z1, top)), max(b.y, riverHigh(x0, z0, x1, z1, top))); }
  return max(b, vec2f(0.0));
}
// Control points of the nodes of 1 to 4 cm: (2 s + 4)³ per node, from two lattice cells before the
// node's first to two after its last (its one-cell apron is read for the normals).
const CORNERS = 1728u;
@compute @workgroup_size(64)
fn cornersMain(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let ni = i32(wg.x + wg.y * 65535u);
  if (ni >= R.count || R.caves == 0) { return; }
  if (TILED) { tilesOf(u32(ni)); }
  let nd = nodeAt(u32(ni));
  let s = 1 << u32(nd.x);
  if (s > 4) { return; }
  let m = 2 * s + 4; let n = u32(m * m * m);
  let i0 = vec3i(nd.y, nd.z, nd.w) * 2 * s - vec3i(2);
  for (var c = li; c < n; c += 64u) {
    let p = i0 + vec3i(i32(c) % m, (i32(c) / m) % m, i32(c) / (m * m));
    let f = caveSample(f32(p.x) * CAVE_STEP, f32(p.y) * CAVE_STEP, f32(p.z) * CAVE_STEP);
    let o = (u32(ni) * CORNERS + c) * 4u;
    corners[o] = f.x; corners[o + 1u] = f.y; corners[o + 2u] = f.z; corners[o + 3u] = f.w;
  }
}
// Cave at world voxel (x, y, z), cell of s voxels of node ni, with lift l.
fn caveAt(ni: u32, nd: vec4i, s: i32, x: f32, y: f32, z: f32, l: f32) -> bool {
  if (s >= 8) { return caveOf(caveSample(x, y, z), l); }
  let fx = x / CAVE_STEP; let fy = y / CAVE_STEP; let fz = z / CAVE_STEP;
  let i = floor(fx); let j = floor(fy); let k = floor(fz);
  let wx = bspline(fx - i); let wy = bspline(fy - j); let wz = bspline(fz - k);
  let m = 2 * s + 4;
  // Control point i - 1 + d of the node's table (from its first lattice cell - 2).
  let c0 = vec3i(i32(i), i32(j), i32(k)) - vec3i(nd.y, nd.z, nd.w) * 2 * s + vec3i(1);
  var f = vec4f(0.0);
  for (var dz = 0; dz < 3; dz++) {
    for (var dy = 0; dy < 3; dy++) {
      for (var dx = 0; dx < 3; dx++) {
        let a = wx[dx] * wy[dy] * wz[dz];
        let c = c0 + vec3i(dx, dy, dz);
        let o = (ni * CORNERS + u32(c.x + m * (c.y + m * c.z))) * 4u;
        f += a * vec4f(corners[o], corners[o + 1u], corners[o + 2u], corners[o + 3u]);
      }
    }
  }
  return caveOf(f, l);
}
// Roof fraction of the caves over a column (1 away from the entrances).
fn roofAt(wx: f32, wz: f32) -> f32 {
  if (R.enOn == 0) { return 1.0; }
  let w = floor(vec2f(wx, wz));
  return min(1.0, max(0.0, (R.enThreshold - farNoise(vec2i(w), vec2f(wx, wz) - w, R.scales[24], R.enSeed)) / R.enRamp));
}
// Matter of the relief (caves included, no carve, no object) at node cell (x, y, z), x and z in
// -1 … 16 (the heights' border): the generator's solidAt.
// The share of the snow at a place (phase 32.4, procedural.js: snowShare), and in cells over a column of the node.
fn snowShare(wx: f32, wz: f32) -> f32 { let w = floor(vec2f(wx, wz)); return 0.55 + 0.9 * farNoise(vec2i(w), vec2f(wx, wz) - w, R.scales[25], R.seedBends + 202); }
// (whether the displacement reaches the node: its columns are then read one by one)
var<private> dOn: bool;
fn reliefSolid(ni: u32, nd: vec4i, si: i32, x: i32, y: i32, z: i32) -> bool {
  let s = f32(si);
  let rel = H[x + 1 + 18 * (z + 1)] - f32(nd.z * 16);
  let fy = f32(y);
  if (DISPLACED && dOn && BU[x + 1 + 18 * (z + 1)] == 0u) {
    let col = dspColumnAt(x, z);
    if (col.most > 0) {
      if (!dspFilled((nd.yzw * 16 + vec3i(x, y, z)) * si + vec3i((si - 1) >> 1u), si, col)) { return false; }
      if (fy >= rel) { return true; }
    }
  }
  if (fy >= rel) {
    if (R.snow <= 0.0) { return false; }
    return fy < rel + R.snow * snowShare((f32(nd.y * 16 + x) + 0.5) * s - 0.5, (f32(nd.w * 16 + z) + 0.5) * s - 0.5) / s;
  }
  if (ovCell(nd, si, x, y, z)) { return false; }
  if (R.caves == 0 || si > 16) { return true; }
  let wx = (f32(nd.y * 16 + x) + 0.5) * s - 0.5; let wz = (f32(nd.w * 16 + z) + 0.5) * s - 0.5;
  let frac = roofAt(wx, wz);
  if (si > 1 && frac >= 1.0 && R.outside > 0) { return true; }
  let t = (rel - fy) * s;
  if (t <= 0.0 || t > R.depth) { return true; }
  return !caveAt(ni, nd, si, wx, (f32(nd.z * 16 + y) + 0.5) * s - 0.5, wz, lift(t, frac));
}
// Matter of node cell (x, y, z); occupancy there or in its one-cell apron (the relief alone).
fn cellAt(x: i32, y: i32, z: i32) -> u32 {
  let i = u32(x + 16 * y + 256 * z);
  return (atomicLoad(&packed[i >> 2u]) >> ((i & 3u) * 8u)) & 255u;
}
fn occ(x: i32, y: i32, z: i32) -> bool {
  if (all(vec3i(x, y, z) >= vec3i(0)) && all(vec3i(x, y, z) < vec3i(16))) { return cellAt(x, y, z) != 0u; }
  let a = u32(x + 1 + 18 * (y + 1 + 18 * (z + 1)));
  return ((atomicLoad(&apron[a >> 5u]) >> (a & 31u)) & 1u) != 0u;
}
// Two octahedral bytes of a normal (encodeNormal of brick-tree.js; 0: none).
fn encodeN(n: vec3f) -> u32 {
  let l = abs(n.x) + abs(n.y) + abs(n.z);
  if (l < 1e-6) { return 0u; }
  var u = n.x / l; var v = n.z / l;
  if (n.y < 0.0) {
    let a = (1.0 - abs(v)) * select(1.0, -1.0, u < 0.0);
    v = (1.0 - abs(u)) * select(1.0, -1.0, v < 0.0);
    u = a;
  }
  return u32(1.0 + floor((u * 0.5 + 0.5) * 254.0 + 0.5)) | (u32(1.0 + floor((v * 0.5 + 0.5) * 254.0 + 0.5)) << 8u);
}
var<workgroup> apron: array<atomic<u32>, 183>;
var<workgroup> normalWords: array<atomic<u32>, 256>;
// Smooth surface (phase 15): a byte per block of 2³ cells, 0 unknown, else the distance of its centre to the relief.
var<workgroup> surfaceWords: array<atomic<u32>, 128>;
var<workgroup> present: array<atomic<u32>, 8>;
var<workgroup> subMask: array<atomic<u32>, 2>;
var<workgroup> palette: u32;
var<workgroup> matters: u32;
var<workgroup> stampedOctants: atomic<u32>;
// The surface matter of each column of the node (the cells' loop): the matter of the apron's cells a crater may remove.
var<workgroup> TOPS: array<u32, 256>;
// (39.8, 2b: TOPS packs each column's top, soil (<< 8) and under (<< 16); SOILD the depth of its upper layers, cells)
var<workgroup> SOILD: array<f32, 256>;
// Structure (12.2): lowest and highest relief, largest step (non-negative floats as bits), the cave
// fields at the 27 lattice points around the node's centre, the candidates touching it, the decision.
var<workgroup> hMinBits: atomic<u32>;
var<workgroup> hMaxBits: atomic<u32>;
var<workgroup> stepBits: atomic<u32>;
// (39.8: with curves, the samples' relief before them, cells, and its min, max (ordOf) and step)
var<workgroup> RAW: array<f32, 324>;
var<workgroup> rawMinBits: atomic<u32>;
var<workgroup> rawMaxBits: atomic<u32>;
var<workgroup> rawStepBits: atomic<u32>;
// (the relief its displacement may read around the node: lowest, highest, largest step of its samples)
var<workgroup> wideMin: atomic<u32>;
var<workgroup> wideMax: atomic<u32>;
var<workgroup> wideStep: atomic<u32>;
var<workgroup> boundCorners: array<vec4f, 27>;
var<workgroup> touch: array<atomic<u32>, 32>;
var<workgroup> decided: i32;
const GRADIENT_SLOPE = 3.0;
const CLOSED_MARGIN = 2000.0;
fn topLift(t: f32) -> f32 { if (t >= R.roof) { return 0.0; } let a = 1.0 - t / R.roof; return a * a; }
fn bottomLift(t: f32) -> f32 { if (t <= R.depth - R.fade) { return 0.0; } let a = (t - R.depth + R.fade) / R.fade; return a * a; }
// Bound of the caves over a box (centre c, half size h, voxels) with a lift in [lo, hi], from the
// B-spline at its centre and the noises' slope (the generator's cave.bound): no cave (0), only cave (1),
// both (-1). The 27 lattice points around the centre are in boundCorners.
fn caveBound(c: vec3f, h: vec3f, lo: f32, hi: f32) -> i32 {
  let fx = c / CAVE_STEP; let i = floor(fx);
  let wx = bspline(fx.x - i.x); let wy = bspline(fx.y - i.y); let wz = bspline(fx.z - i.z);
  var m = vec4f(0.0);
  for (var n = 0; n < 27; n++) { m += wx[n % 3] * wy[(n / 3) % 3] * wz[n / 9] * boundCorners[n]; }
  var some = false;
  if (R.chOn > 0) {
    let slopeC = 1.0 * 1.0 + 0.5 * 2.1 + 0.25 * 4.4 + 0.12 * 9.3;
    let d = GRADIENT_SLOPE * slopeC * ((h.x + h.z) * R.cx + h.y * R.cy);
    if (m.x - d - hi > R.chThreshold) { return 1; }
    if (m.x + d - lo > R.chThreshold) { some = true; }
  }
  if (R.tuOn > 0 && lo < 1.0) {
    let span = (h.x + h.z) * R.tx + h.y * R.ty;
    let d = GRADIENT_SLOPE * 1.8 * span; let dw = R.tuWidth * 0.54 * GRADIENT_SLOPE * 0.5 * span;
    let wmax = (m.w + dw) * (1.0 - lo); let wmin = max(0.0, (m.w - dw) * (1.0 - hi));
    let a = abs(m.y); let b = abs(m.z);
    if (a + d < wmin && b + d < wmin) { return 1; }
    if (a - d < wmax && b - d < wmax) { some = true; }
  }
  return select(0, -1, some);
}
// No cave entrance over voxel columns [x0, x1] × [z0, z1] (the generator's closedOver: the lattice
// values bound the noise).
fn closedOver(x0: f32, z0: f32, x1: f32, z1: f32) -> bool {
  if (R.enOn == 0) { return true; }
  var m = 0.0;
  for (var z = i32(floor(z0 / R.enScale)); z <= i32(floor(z1 / R.enScale)) + 1; z++) {
    for (var x = i32(floor(x0 / R.enScale)); x <= i32(floor(x1 / R.enScale)) + 1; x++) { m = max(m, hash2(x, z, R.enSeed)); }
  }
  return m <= R.enThreshold - R.enRamp;
}
// (a scatter rule's `align`) Whether plants of this scene lean with the ground: where none does, nothing of what follows is compiled.
override LEANING: bool = true;
// The direction the upright of a plant points to, from its record's last word `w`: x and z in 2048ths, 12 bits each and their sign, over
// the 8 bits of its threshold (tp_scene::scatter::Turn; 0: upright).
fn leanOf(w: u32) -> vec3f {
  let x = f32(bitcast<i32>(w << 12u) >> 20u) / 2048.0; let z = f32(bitcast<i32>(w) >> 20u) / 2048.0;
  return vec3f(x, sqrt(max(0.0, 1.0 - x * x - z * z)), z);
}
// A way d of the terrain as the plant that leans to n has it before its yaw, and back.
fn unlean(n: vec3f, d: vec3f) -> vec3f {
  let k = 1.0 / (1.0 + n.y);
  return vec3f((1.0 - n.x * n.x * k) * d.x - n.x * d.y - n.x * n.z * k * d.z, dot(n, d), -n.x * n.z * k * d.x - n.z * d.y + (1.0 - n.z * n.z * k) * d.z);
}
fn lean(n: vec3f, d: vec3f) -> vec3f {
  let k = 1.0 / (1.0 + n.y);
  return vec3f((1.0 - n.x * n.x * k) * d.x + n.x * d.y - n.x * n.z * k * d.z, -n.x * d.x + n.y * d.y - n.z * d.z, -n.x * n.z * k * d.x + n.z * d.y + (1.0 - n.z * n.z * k) * d.z);
}
// The cell, kk voxels wide, of the leaning plant whose record is at b where the middle of cell (x, y, z) of node nd is.
fn leanCell(b: u32, nd: vec4i, si: i32, x: i32, y: i32, z: i32, kk: f32) -> vec3i {
  let pi = vec3i(bitcast<i32>(batch[b]), bitcast<i32>(batch[b + 1u]), bitcast<i32>(batch[b + 2u]));
  let pf = vec3f(bitcast<f32>(batch[b + 3u]), bitcast<f32>(batch[b + 4u]), bitcast<f32>(batch[b + 5u]));
  let cs = bitcast<f32>(batch[b + 6u]); let sn = bitcast<f32>(batch[b + 7u]);
  let d = unlean(leanOf(batch[b + 15u]), vec3f((nd.yzw * 16 + vec3i(x, y, z)) * si - pi) + (vec3f(0.5 * f32(si)) - pf));
  return vec3i(floor(vec3f(cs * d.x - sn * d.z, d.y, sn * d.x + cs * d.z) / kk));
}
// Candidate q (an instance whose box meets the node's) has matter in the node: the node's box, in the
// variant's frame, meets an occupied brick of it (the generator's instanceTouches).
// Is cell (x, y, z) of node nd (its apron included: -1 … 16) inside a scattered object stamped there? The
// same reading as the stamping below, for one cell (the normals of a stamped object read the cells across
// the node's border: from the relief alone, matter there counted as air and dark bands ran along the borders).
fn stampedAt(infoX: u32, infoY: u32, nd: vec4i, si: i32, x: i32, y: i32, z: i32) -> bool {
  if (nd.x > 10) { return false; }
  let s = f32(si); let lo0i = vec3i(nd.y, nd.z, nd.w) * 16 * si;
  for (var q = 0u; q < min(infoY, 1024u); q++) {
    if (((atomicLoad(&touch[q >> 5u]) >> (q & 31u)) & 1u) == 0u) { continue; }
    let b = R.instOff + 16u * (infoX + q);
    let pi = vec3i(bitcast<i32>(batch[b]), bitcast<i32>(batch[b + 1u]), bitcast<i32>(batch[b + 2u]));
    let pf = vec3f(bitcast<f32>(batch[b + 3u]), bitcast<f32>(batch[b + 4u]), bitcast<f32>(batch[b + 5u]));
    let cs = bitcast<f32>(batch[b + 6u]); let sn = bitcast<f32>(batch[b + 7u]);
    let slot = batch[b + 14u];
    let fine = si < 4;
    let kk = select(s, 1.0, fine);
    let desc = R.descOff + 40u * slot + select(4u + 4u * u32(nd.x - 2), 0u, fine);
    let d = vec3i(i32(statics[desc]), i32(statics[desc + 1u]), i32(statics[desc + 2u]));
    let off = statics[desc + 3u];
    let ddx = f32((nd.y * 16 + x) * si - pi.x) + (0.5 * s - pf.x); let ddz = f32((nd.w * 16 + z) * si - pi.z) + (0.5 * s - pf.z);
    var vx = i32(floor((cs * ddx - sn * ddz) / kk)); var vz = i32(floor((sn * ddx + cs * ddz) / kk));
    let ay = f32((nd.z * 16 + y) * si - pi.y) + 0.5 * s;
    let qy = floor(ay / kk);
    var vy = i32(qy) - select(0, 1, ay - qy * kk < pf.y);
    if (LEANING && (batch[b + 15u] >> 8u) != 0u) { let v = leanCell(b, nd, si, x, y, z, kk); vx = v.x; vy = v.y; vz = v.z; }
    if (vx < 0 || vz < 0 || vx >= d.x || vz >= d.z) { continue; }
    if (vy < 0 || vy >= d.y) { continue; }
    var m = 0u;
    if (fine) {
      let n0 = (d.x + 15) / 16; let n1 = (d.y + 15) / 16;
      let e = statics[off + u32((vx >> 4u) + n0 * ((vy >> 4u) + n1 * (vz >> 4u)))];
      if (e == 0u) { continue; }
      if ((e & 0x80000000u) != 0u) { m = e & 255u; }
      else { let vi = u32((vx & 15) + 16 * (vy & 15) + 256 * (vz & 15)); m = (statics[e + (vi >> 2u)] >> ((vi & 3u) * 8u)) & 255u; }
    } else {
      let vi = u32(vx + d.x * (vy + d.y * vz));
      m = (statics[(off & 0x7fffffffu) + (vi >> 2u)] >> ((vi & 3u) * 8u)) & 255u;
      if (m != 0u && off >= 0x80000000u && chanceAt(off, d, vi) <= (batch[b + 15u] & 255u)) { continue; }
    }
    if (m != 0u) { return true; }
  }
  return false;
}
// (phase 41.4) The chance of cell vi of a variant's reduced level (its words at off, bit 31: it has chances), after its cells and their
// coverage: an instance stamps the cell when its threshold (the low byte of word 15 of its record) is below it.
fn chanceAt(off: u32, d: vec3i, vi: u32) -> u32 {
  let n = u32(d.x * d.y * d.z);
  let at = (off & 0x7fffffffu) + (n + 3u) / 4u + select(0u, (n + 7u) / 8u, R.coverOn != 0u);
  return (statics[at + (vi >> 2u)] >> ((vi & 3u) * 8u)) & 255u;
}
// The unit vector of two octahedral bytes (decodeNormal of brick-tree.js).
fn decodeN(a: u32, b: u32) -> vec3f {
  let u = (f32(a) - 1.0) / 127.0 - 1.0; let v = (f32(b) - 1.0) / 127.0 - 1.0;
  var nn = vec3f(u, 1.0 - abs(u) - abs(v), v);
  let w = max(-nn.y, 0.0);
  nn.x += select(w, -w, nn.x >= 0.0); nn.z += select(w, -w, nn.z >= 0.0);
  return normalize(nn);
}
// The normal of the scattered object that has matter at cell (x, y, z) of node nd (cells of 1 and 2 cm): its variant's at that
// place (16 bits a block of 2³ cells after the brick's cells), turned by the instance's yaw; w 0: none (the generator's
// stampedNormal). The instances read as stampedAt reads them.
fn stampNormal(infoX: u32, infoY: u32, nd: vec4i, si: i32, x: i32, y: i32, z: i32) -> vec4f {
  if (si >= 4) { return vec4f(0.0); }
  let s = f32(si);
  for (var q = 0u; q < min(infoY, 1024u); q++) {
    if (((atomicLoad(&touch[q >> 5u]) >> (q & 31u)) & 1u) == 0u) { continue; }
    let b = R.instOff + 16u * (infoX + q);
    let pi = vec3i(bitcast<i32>(batch[b]), bitcast<i32>(batch[b + 1u]), bitcast<i32>(batch[b + 2u]));
    let pf = vec3f(bitcast<f32>(batch[b + 3u]), bitcast<f32>(batch[b + 4u]), bitcast<f32>(batch[b + 5u]));
    let cs = bitcast<f32>(batch[b + 6u]); let sn = bitcast<f32>(batch[b + 7u]);
    let desc = R.descOff + 40u * batch[b + 14u];
    let d = vec3i(i32(statics[desc]), i32(statics[desc + 1u]), i32(statics[desc + 2u]));
    let off = statics[desc + 3u];
    let ddx = f32((nd.y * 16 + x) * si - pi.x) + (0.5 * s - pf.x); let ddz = f32((nd.w * 16 + z) * si - pi.z) + (0.5 * s - pf.z);
    var vx = i32(floor(cs * ddx - sn * ddz)); var vz = i32(floor(sn * ddx + cs * ddz));
    let ay = f32((nd.z * 16 + y) * si - pi.y) + 0.5 * s;
    let qy = floor(ay);
    var vy = i32(qy) - select(0, 1, ay - qy < pf.y);
    let leaning = LEANING && (batch[b + 15u] >> 8u) != 0u;
    if (leaning) { let v = leanCell(b, nd, si, x, y, z, 1.0); vx = v.x; vy = v.y; vz = v.z; }
    if (vx < 0 || vz < 0 || vx >= d.x || vz >= d.z) { continue; }
    if (vy < 0 || vy >= d.y) { continue; }
    let n0 = (d.x + 15) / 16; let n1 = (d.y + 15) / 16;
    let e = statics[off + u32((vx >> 4u) + n0 * ((vy >> 4u) + n1 * (vz >> 4u)))];
    if (e == 0u) { continue; }
    // (a brick of one matter has no normals of its own)
    if ((e & 0x80000000u) != 0u) { if ((e & 255u) != 0u) { return vec4f(0.0); } continue; }
    let vi = u32((vx & 15) + 16 * (vy & 15) + 256 * (vz & 15));
    if (((statics[e + (vi >> 2u)] >> ((vi & 3u) * 8u)) & 255u) == 0u) { continue; }
    let j = u32(((vx & 15) >> 1u) + 8 * ((vy & 15) >> 1u) + 64 * ((vz & 15) >> 1u));
    let w = (statics[e + 1024u + (j >> 1u)] >> ((j & 1u) * 16u)) & 0xffffu;
    if ((w & 255u) == 0u) { return vec4f(0.0); }
    let n = decodeN(w & 255u, w >> 8u);
    let m = vec3f(cs * n.x + sn * n.z, n.y, -sn * n.x + cs * n.z);
    if (leaning) { return vec4f(lean(leanOf(batch[b + 15u]), m), 1.0); }
    return vec4f(m, 1.0);
  }
  return vec4f(0.0);
}
fn touches(q: u32, nd: vec4i, si: i32) -> bool {
  let b = R.instOff + 16u * q;
  let pi = vec3i(bitcast<i32>(batch[b]), bitcast<i32>(batch[b + 1u]), bitcast<i32>(batch[b + 2u]));
  let pf = vec3f(bitcast<f32>(batch[b + 3u]), bitcast<f32>(batch[b + 4u]), bitcast<f32>(batch[b + 5u]));
  let cs = bitcast<f32>(batch[b + 6u]); let sn = bitcast<f32>(batch[b + 7u]);
  let desc = R.descOff + 40u * batch[b + 14u];
  let d = vec3i(i32(statics[desc]), i32(statics[desc + 1u]), i32(statics[desc + 2u]));
  let grid = statics[desc + 3u];
  let n = (d + vec3i(15)) / 16;
  let lo = vec3i(nd.y, nd.z, nd.w) * 16 * si; let hi = lo + vec3i(16 * si);
  var mn = vec2f(1e30); var mx = vec2f(-1e30);
  for (var c = 0; c < 4; c++) {
    let x = select(lo.x, hi.x, (c & 1) != 0); let z = select(lo.z, hi.z, (c & 2) != 0);
    let dx = f32(x - pi.x) - pf.x; let dz = f32(z - pi.z) - pf.z;
    let v = vec2f(cs * dx - sn * dz, sn * dx + cs * dz);
    mn = min(mn, v); mx = max(mx, v);
  }
  var b0 = vec3i(max(0, i32(floor(mn.x / 16.0))), max(0, i32(floor((f32(lo.y - pi.y) - pf.y) / 16.0))), max(0, i32(floor(mn.y / 16.0))));
  var b1 = vec3i(min(n.x - 1, i32(floor(mx.x / 16.0))), min(n.y - 1, i32(floor((f32(hi.y - pi.y) - pf.y) / 16.0))), min(n.z - 1, i32(floor(mx.y / 16.0))));
  if (LEANING && (batch[b + 15u] >> 8u) != 0u) {
    let to = leanOf(batch[b + 15u]);
    var least = vec3f(1e30); var most = vec3f(-1e30);
    for (var c = 0u; c < 8u; c++) {
      let w = select(lo, hi, (vec3u(c) & vec3u(1u, 2u, 4u)) != vec3u(0u));
      let d = unlean(to, vec3f(w - pi) - pf);
      let v = vec3f(cs * d.x - sn * d.z, d.y, sn * d.x + cs * d.z);
      least = min(least, v); most = max(most, v);
    }
    b0 = max(vec3i(0), vec3i(floor(least / 16.0))); b1 = min(n - vec3i(1), vec3i(floor(most / 16.0)));
  }
  for (var z = b0.z; z <= b1.z; z++) {
    for (var y = b0.y; y <= b1.y; y++) {
      for (var x = b0.x; x <= b1.x; x++) { if (statics[grid + u32(x + n.x * (y + n.y * z))] != 0u) { return true; } }
    }
  }
  return false;
}
// (phase 40) Whether entry m is a host of inclusion j, of one of them; the entry of a cell of matter m0, its centre doubled p (2 × its
// lowest voxel + its size), below its column's top layer or not, against the node's spheres ip … ip + ic: the first inclusion that holds
// it, its core before its rim (inclusions.ts: inclusionAt).
fn incHost(j: i32, m: u32) -> bool { let w = R.incHosts[2 * j + i32(m >> 7u)]; return ((w[(m >> 5u) & 3u] >> (m & 31u)) & 1u) != 0u; }
fn incAny(m: u32) -> bool { let w = R.incAll[m >> 7u]; return ((w[(m >> 5u) & 3u] >> (m & 31u)) & 1u) != 0u; }
fn incCell(m0: u32, below: bool, p: vec3i, ip: u32, ic: u32) -> u32 {
  if (!incAny(m0)) { return m0; }
  var best = -1;
  for (var t = 0u; t < ic; t++) {
    let o = u32(R.inc.y) + 4u * (ip + t);
    let w = batch[o + 3u];
    let j = i32((w >> 26u) & 7u);
    if (best >= 0 && j != best) { break; }
    let h = R.incHead[j];
    if ((!below && h.z == 0) || !incHost(j, m0)) { continue; }
    let rr = i32((w >> 13u) & 8191u);
    let d = p - vec3i(bitcast<i32>(batch[o]), bitcast<i32>(batch[o + 1u]), bitcast<i32>(batch[o + 2u]));
    if (any(abs(d) >= vec3i(rr))) { continue; }
    let q = d.x * d.x + d.y * d.y + d.z * d.z;
    let r = i32(w & 8191u);
    if (q < r * r) { let v = w >> 29u; return u32(R.incMat[2 * j + i32(v >> 2u)][v & 3u]); }
    if (q < rr * rr) { best = j; }
  }
  if (best >= 0) { return u32(R.incHead[best].y); }
  return m0;
}
// (an apron cell's matter, as apronMatter decided it: the inclusions at the nearest column of the node, as the CPU's apron reads it)
fn incApron(m: u32, x: i32, y: i32, z: i32, nd: vec4i, si: i32, ip: u32, ic: u32) -> u32 {
  if (ic == 0u || m == 0u) { return m; }
  let rel = H[x + 1 + 18 * (z + 1)] - f32(nd.z * 16);
  let below = f32(y) < rel - max(1.0, R.surfaceDepth / f32(si));
  return incCell(m, below, 2 * vec3i(nd.y * 16 + clamp(x, 0, 15), nd.z * 16 + y, nd.w * 16 + clamp(z, 0, 15)) * si + vec3i(si), ip, ic);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32, @builtin(local_invocation_id) l: vec3u) {
  let ni = i32(wg.x + wg.y * 65535u);
  if (ni >= R.count) { return; }
  if (TILED) { tilesOf(u32(ni)); }
  let nd = nodeAt(u32(ni));
  let si = 1 << u32(nd.x);
  let s = f32(si);
  for (var i = li; i < 324u; i += 256u) {
    let cx = i32(i % 18u) - 1; let cz = i32(i / 18u) - 1;
    let wx = (f32(nd.y * 16 + cx) + 0.5) * s - 0.5; let wz = (f32(nd.w * 16 + cz) + 0.5) * s - 0.5;
    // (the same place in whole voxels and a part: a cell of s voxels is centred on a voxel's corner when s is even)
    let cw = vec2i(nd.y * 16 + cx, nd.w * 16 + cz) * si + vec2i((si - 1) >> 1u); let cp = vec2f(select(0.0, 0.5, si > 1));
    let rb = reliefBase(cw, cp); let r = reliefFinish(rb, cw, cp); let q = pyramidAt(wx, wz);
    H[i] = max(0.0, max(r, q) / s);
    RAW[i] = rb / s;
    BU[i] = select(0u, 1u, q >= r);
  }
  for (var i = li; i < 1024u; i += 256u) { atomicStore(&packed[i], 0u); }
  for (var i = li; i < 512u; i += 256u) { atomicStore(&coverCells[i], 0u); }
  if (li < 64u) { atomicStore(&coverWords[li], 0u); }
  atomicStore(&normalWords[li], 0u);
  if (li < 128u) { atomicStore(&surfaceWords[li], 0u); }
  if (li < 183u) { atomicStore(&apron[li], 0u); }
  if (li < 32u) { atomicStore(&touch[li], 0u); }
  if (li == 0u) { atomicStore(&stampedOctants, 0u); atomicStore(&hMinBits, 0x7f7fffffu); atomicStore(&hMaxBits, 0u); atomicStore(&stepBits, 0u); atomicStore(&builtCount, 0u); atomicStore(&rawMinBits, 0xffffffffu); atomicStore(&rawMaxBits, 0u); atomicStore(&rawStepBits, 0u); atomicStore(&wideMin, 0x7f7fffffu); atomicStore(&wideMax, 0u); atomicStore(&wideStep, 0u);
    for (var k = 0; k < 12; k++) { atomicStore(&dspLo[k], 255u); atomicStore(&dspHi[k], 0u); } }
  if (DISPLACED && i32(li) < R.dsp.x) { dspOn[li] = dspActs(i32(li), nd, si); }
  workgroupBarrier();
  // Structure (12.2, the generator's surely and ChunkJob.nodeStructure): from the relief over the node's
  // columns and their border, the caves' bound, the closed caves seen from outside, the extent, the
  // carves and the candidates that touch the node.
  let info = vec4u(batch[R.infoOff + 8u * u32(ni)], batch[R.infoOff + 8u * u32(ni) + 1u], batch[R.infoOff + 8u * u32(ni) + 2u], batch[R.infoOff + 8u * u32(ni) + 3u]);
  // Its craters (phase 14): first in the lists, how many.
  let cf = batch[R.infoOff + 8u * u32(ni) + 4u]; let cn = batch[R.infoOff + 8u * u32(ni) + 5u];
  // (phase 40: its inclusions' spheres, the first and how many)
  let ip = batch[R.infoOff + 8u * u32(ni) + 6u]; let ic = batch[R.infoOff + 8u * u32(ni) + 7u];
  for (var i = li; i < 324u; i += 256u) {
    if (R.cv.x > 0) {
      atomicMin(&rawMinBits, ordOf(RAW[i])); atomicMax(&rawMaxBits, ordOf(RAW[i]));
      if (i % 18u < 17u) { atomicMax(&rawStepBits, bitcast<u32>(abs(RAW[i + 1u] - RAW[i]))); }
      if (i / 18u < 17u) { atomicMax(&rawStepBits, bitcast<u32>(abs(RAW[i + 18u] - RAW[i]))); }
    }
    let hb = bitcast<u32>(H[i]);
    atomicMin(&hMinBits, hb); atomicMax(&hMaxBits, hb);
    if (BU[i] != 0u) { atomicAdd(&builtCount, 1u); }
    if (i % 18u < 17u) { atomicMax(&stepBits, bitcast<u32>(abs(H[i + 1u] - H[i]))); }
    if (i / 18u < 17u) { atomicMax(&stepBits, bitcast<u32>(abs(H[i + 18u] - H[i]))); }
  }
  if (DISPLACED) { dspStart(si); dOn = dMask != 0u; }
  if (DISPLACED && dOn && R.hm2.y != 2) {
    // (its samples over the box it may read, 18 on each side)
    let e = f32(R.dsp.y) + 1.5 * s; let g = (16.0 * s + 2.0 * e) / 17.0;
    let x0 = f32(nd.y * 16) * s - 0.5 - e; let z0 = f32(nd.w * 16) * s - 0.5 - e;
    for (var i = li; i < 324u; i += 256u) {
      let wx = x0 + f32(i % 18u) * g; let wz = z0 + f32(i / 18u) * g;
      let a = max(0.0, reliefAt(wx, wz));
      atomicMin(&wideMin, bitcast<u32>(a)); atomicMax(&wideMax, bitcast<u32>(a));
      atomicMax(&wideStep, bitcast<u32>(max(abs(reliefAt(wx + g, wz) - a), abs(reliefAt(wx, wz + g) - a))));
    }
  }
  let centre = (vec3f(f32(nd.y * 16 + 8), f32(nd.z * 16 + 8), f32(nd.w * 16 + 8))) * s - vec3f(0.5);
  if (R.caves > 0 && li < 27u) {
    let p = floor(centre / CAVE_STEP) - vec3f(1.0) + vec3f(f32(li % 3u), f32((li / 3u) % 3u), f32(li / 9u));
    boundCorners[li] = caveSample(p.x * CAVE_STEP, p.y * CAVE_STEP, p.z * CAVE_STEP);
  }
  for (var q = li; q < min(info.y, 1024u); q += 256u) { if (touches(info.x + q, nd, si)) { atomicOr(&touch[q >> 5u], 1u << (q & 31u)); } }
  workgroupBarrier();
  if (li == 0u) {
    var hMin = bitcast<f32>(atomicLoad(&hMinBits)); var hMax = bitcast<f32>(atomicLoad(&hMaxBits));
    // (the relief given by data between the samples, 39.8: procedural.ts's surely, over the box of the samples and half a cell more;
    // with curves, over the relief before them, then through them)
    let curved = R.cv.x > 0;
    var rMin = 0.0; var rMax = 0.0;
    if (curved) { rMin = ordTo(atomicLoad(&rawMinBits)); rMax = ordTo(atomicLoad(&rawMaxBits)); }
    let X0 = (f32(nd.y * 16) - 1.5) * s - 0.5; let X1 = (f32(nd.y * 16) + 17.5) * s - 0.5;
    let Z0 = (f32(nd.w * 16) - 1.5) * s - 0.5; let Z1 = (f32(nd.w * 16) + 17.5) * s - 0.5;
    if (R.hm2.y != 0) {
      let g = gridRange(X0, X1, Z0, Z1);
      let w = 2.0 * min((g.y - g.x) / s, g.z);
      if (curved) {
        if (R.hm2.y == 2) { rMin = min(rMin, g.x / s); rMax = max(rMax, g.y / s); } else { rMin -= w; rMax += w; }
      } else if (R.hm2.y == 2) { hMin = min(hMin, g.x / s); hMax = max(hMax, g.y / s); }
      else { hMin -= w; hMax += w; }
    }
    if (curved) {
      let pre = bitcast<f32>(atomicLoad(&rawStepBits)) + select(R.roughness + R.ripples + R.undulation + R.mounds, 0.0, R.hm2.y == 2) / s;
      let cb = curvesBound((rMin - pre) * s, (rMax + pre) * s, X0, X1, Z0, Z1);
      hMin = min(hMin, cb.x / s); hMax = max(hMax, cb.y / s);
    }
    // (a river's bed between the samples: never surely full over it)
    if (R.riverN > 0) {
      let bx = f32(nd.y * 16) * s - 0.5; let bz = f32(nd.w * 16) * s - 0.5;
      // (a box over the CPU's: never sure where it is not)
      let hTop = hMax;
      hMin = min(hMin, riverLow(bx - 2.0 * s, bz - 2.0 * s, bx + 18.0 * s, bz + 18.0 * s, hTop * s) / s);
      // (nor surely empty under a dyke between the samples)
      hMax = max(hMax, riverHigh(bx - 2.0 * s, bz - 2.0 * s, bx + 18.0 * s, bz + 18.0 * s, hTop * s) / s);
    }
    // (the relief it may be drawn from, its reach around, at every scale: displacement.rs)
    if (DISPLACED && dOn) {
      let e = f32(R.dsp.y);
      var b: vec2f;
      if (R.hm2.y == 2) { b = dspMapRange(X0 - e, X1 + e, Z0 - e, Z1 + e); }
      else {
        var steep = 1.0;
        for (var c = 0; c < R.cv.x; c++) {
          var most = 1.0;
          for (var k = 1; k < R.curveHead[c].x; k++) { let p = curvePt(c, k - 1); let q = curvePt(c, k); most = max(most, (q.y - p.y) / (q.x - p.x)); }
          steep *= most;
        }
        let more = 2.0 * bitcast<f32>(atomicLoad(&wideStep)) + (R.roughness + R.ripples + R.undulation + R.mounds) * steep + 2.0;
        b = vec2f(bitcast<f32>(atomicLoad(&wideMin)) - more, bitcast<f32>(atomicLoad(&wideMax)) + more);
      }
      var cuts = vec2i(0);
      if (CRACKED) { for (var q = 0; q < R.dsp.x; q++) { if (((dMask >> u32(2 * q)) & 2u) != 0u) { cuts += R.dspFrame[5 * q + 4].zw; } } }
      hMin = min(hMin, (b.x - f32(cuts.x) - 1.0) / s); hMax = max(hMax, (b.y + f32(cuts.y) + 1.0) / s);
    }
    let pad = select(bitcast<f32>(atomicLoad(&stepBits)), 0.0, curved && R.pyrOn == 0) + (select(R.roughness + R.ripples + R.undulation + R.mounds, 0.0, R.hm2.y == 2 || curved) + 2.0) / s + 1.0 + select(0.0, R.snow * 1.45 / s + 1.0, R.snow > 0.0);
    let y0 = f32(nd.z * 16); let y1 = y0 + 16.0;
    let sd = max(1.0, R.surfaceDepth / s);
    var soilD = sd;
    if (R.soil > 0) { soilD = max(sd, R.soilDepth / s); }
    // (2b: the deepest soil a rule gives; whether a rule gives an under)
    var unders = false;
    for (var j = 0; j < R.ruleCount; j++) {
      let e = R.rules[6 * j + 3];
      if (e.x > 0) { soilD = max(soilD, bitcast<f32>(e.z) / s); }
      if (e.y > 0) { unders = true; }
    }
    var st = 0;
    // Deep: under (its rules' over the box, 2b), the pyramid's material under its columns, unknown under both.
    let bn = atomicLoad(&builtCount);
    var deep = R.under;
    if (bn == 324u) { deep = R.pyrMat; } else if (bn > 0u) { deep = -1; }
    else if (unders) {
      let X0 = nd.y * 16 * si; let Z0 = nd.w * 16 * si;
      deep = underBound((hMin - pad) * s, (hMax + pad) * s, X0, X0 + 16 * si - 1, Z0, Z0 + 16 * si - 1, y0 * s, y1 * s);
    }
    // (two unders possible: never seen unless the ground is opened, as the soil's layers: -3 where one under would be sure)
    let mixed = bn == 0u && deep < 0;
    var sure = deep;
    if (mixed) { sure = select(-1, -3, true); }
    if (y0 >= hMax + pad) { st = 0; }
    else if (y1 > hMin - pad - soilD) {
      st = -1;
      // (all under the relief, in its soil, out of any cave's reach: -3, the generator's surely)
      if (true && y1 <= hMin - pad && bn == 0u && !ovReach(nd, si, y1, hMin - pad)) {
        if (R.caves == 0) { st = -3; }
        else {
          let t0 = (hMin - pad - y1) * s; let t1 = (hMax + pad - y0) * s;
          if (t0 > R.depth) { st = -3; }
          else {
            let lo = R.K * bottomLift(max(0.0, t0)); let hi = R.K * (topLift(max(0.0, t0)) + bottomLift(min(t1, R.depth)));
            if (caveBound(centre, vec3f(8.0 * s), lo, hi) == 0) { st = -3; }
          }
        }
      }
    }
    else if (ovReach(nd, si, y1, hMin - pad)) { st = -1; }
    else if (R.caves == 0 || (deep < 0 && !mixed)) { st = sure; }
    else {
      let t0 = (hMin - pad - y1) * s; let t1 = (hMax + pad - y0) * s;
      if (t0 > R.depth) { st = sure; }
      else {
        let lo = R.K * bottomLift(max(0.0, t0)); let hi = R.K * (topLift(max(0.0, t0)) + bottomLift(min(t1, R.depth)));
        if (caveBound(centre, vec3f(8.0 * s), lo, hi) == 0) { st = sure; }
        else if (R.outside > 0 && closedOver(f32(nd.y * 16) * s - CLOSED_MARGIN, f32(nd.w * 16) * s - CLOSED_MARGIN, f32(nd.y * 16 + 16) * s + CLOSED_MARGIN, f32(nd.w * 16 + 16) * s + CLOSED_MARGIN)) { st = sure; }
        else { st = -2; }
      }
    }
    // (phase 40: one matter an inclusion that may set a cell of it at some scale replaces (bits 8 to 15 of its flags, an inclusion
    // each): never uniform, -3 as the soil's layers)
    if (st > 0 && (info.w >> 8u) != 0u) {
      var hit = false;
      for (var j = 0; j < 8; j++) { if (((info.w >> (8u + u32(j))) & 1u) != 0u && incHost(j, u32(st))) { hit = true; } }
      if (hit) { st = select(-1, -3, true); }
    }
    // The extent (whole level-0 columns): outside nothing, across it unknown.
    if (R.extentOn > 0) {
      let size = 16 * si; let x0 = nd.y * size; let z0 = nd.w * size;
      let e0 = R.extentMin * 64; let e1 = R.extentMax * 64;
      if (x0 >= e1.x || z0 >= e1.y || x0 + size <= e0.x || z0 + size <= e0.y) { st = 0; }
      else if ((st > 0 || st == -3) && !(x0 >= e0.x && z0 >= e0.y && x0 + size <= e1.x && z0 + size <= e1.y)) { st = -1; }
    }
    // A crater (phase 14): all of it inside one, empty (its scattered objects aside, below); across one, unknown (not buried).
    if ((info.w & 2u) != 0u) { st = 0; }
    else {
      if ((st >= 0 || st == -3) && (info.w & 1u) != 0u) { st = -1; }
      if (st != 0 && cn > 0u) { st = -1; }
    }
    if ((st >= 0 || st == -3) && info.y > 1024u) { st = -1; }
    // (phase 41: a node coarser than the stamping reads no instance, a finer one none of the rules its level leaves out (41.2): unknown
    // wherever one may meet it, ChunkJob.farMaybe's bound)
    let fb = R.far[min(u32(nd.x), 11u)];
    if ((st >= 0 || st == -3) && fb.x < fb.y) {
      let flo = max((hMin - pad) * s - fb.z, fb.x); let fhi = min((hMax + pad) * s + 1.0, fb.y) + fb.w;
      if (flo < fhi && y1 * s > flo && y0 * s < fhi) { st = -1; }
    }
    var touched = 0u;
    for (var w = 0u; w < 32u; w++) { touched |= atomicLoad(&touch[w]); }
    if ((st >= 0 || st == -3) && touched != 0u) { st = -1; }
    decided = st;
  }
  let st = workgroupUniformLoad(&decided);
  out[u32(ni) * 1732u] = bitcast<u32>(st);
  if (st >= 0) { return; }
  // (all of it under the relief, as far as the displacement reads it: nothing to move)
  if (DISPLACED && st == -3) { dOn = false; }
  if (DISPLACED) {
    // (its columns, then the table of the places they are at)
    if (dOn) {
      for (var j = 0; j < min(dN, DSP_SIDES); j++) {
        let p = dspPlace(dspWhich(j), (nd.y * 16 + 8) * si, (nd.w * 16 + 8) * si);
        dMid[j] = vec3i(ruleCell(p.x, si), ruleCell(p.y, si), ruleCell(p.z, si));
      }
      for (var i = li; i < 361u; i += 256u) { dspKeep(i, nd, si); }
    }
    workgroupBarrier();
    if (dOn) {
      dspFrames(nd, si);
      for (var i = li; i < u32(dPlaces + 1) / 2u; i += 256u) { dspTab[i] = dspTell(i, si); }
    }
    workgroupBarrier();
  }
  // (the far canopy's columns, the node's and its apron's, where the relief's own were read: RAW is free once the structure is decided;
  // none on the pyramid nor in a river's bed)
  let canopied = R.canopy.x > 0 && nd.x >= min(R.canopy.y, abs(R.canopy.z));
  if (canopied) {
    for (var i = li; i < 324u; i += 256u) {
      let gx = nd.y * 16 + i32(i % 18u) - 1; let gz = nd.w * 16 + i32(i / 18u) - 1;
      var v = 0.0;
      // (its own columns: once their ground is known, under)
      let about = i % 18u == 0u || i % 18u == 17u || i < 18u || i >= 306u;
      if (about && BU[i] == 0u && (R.riverN == 0 || riverMatter((f32(gx) + 0.5) * s - 0.5, (f32(gz) + 0.5) * s - 0.5) <= 0)) { v = canopyAt(nd.x, gx, gz, H[i] * s, -1, 0.0); }
      RAW[i] = v;
    }
    workgroupBarrier();
  }
  let x = i32(l.x); let z = i32(l.y); let ci = x + 1 + 18 * (z + 1);
  let h = H[ci];
  // Surface of the column: its rules (phase 39.8), else altitude strata, bare rock where it is steep; its soil and its under too (2b):
  // the first rule that holds and gives a layer gives it.
  var top = R.surface;
  let slope = max(abs(H[ci + 1] - H[ci - 1]), abs(H[ci + 18] - H[ci - 18])) / 2.0;
  var ruled = false; var lsoil = 0; var ldepth = 0.0; var lunder = 0; var cmask = 0u; var cr = 0u;
  for (var j = 0; j < R.ruleCount; j++) {
    let a = R.rules[6 * j]; let e = R.rules[6 * j + 3];
    // (a rule of the under by its cells: its bit where its column's conditions hold, the under still wanted from the next ones)
    if ((a.x & 2048) != 0) {
      if (lunder == 0 && ruleHolds(j, h * s, slope, (f32(nd.y * 16 + x) + 0.5) * s - 0.5, (f32(nd.w * 16 + z) + 0.5) * s - 0.5, false)) { cmask |= 1u << cr; }
      cr++;
      continue;
    }
    let gTop = !ruled && a.y > 0; let gSoil = lsoil == 0 && e.x > 0; let gUnder = lunder == 0 && e.y > 0;
    if (!(gTop || gSoil || gUnder)) { continue; }
    if (ruleHolds(j, h * s, slope, (f32(nd.y * 16 + x) + 0.5) * s - 0.5, (f32(nd.w * 16 + z) + 0.5) * s - 0.5, true)) {
      if (gTop) { top = a.y; ruled = true; }
      if (gSoil) { lsoil = e.x; ldepth = bitcast<f32>(e.z); }
      if (gUnder) { lunder = e.y; }
    }
  }
  if (!ruled) {
    for (var j = 0; j < R.strataCount; j++) { if (h * s < R.strataUpTo[j]) { top = R.strataSurface[j]; break; } }
    if (R.steepSurface > 0 && slope > R.steepSlope) { top = R.steepSurface; }
  }
  if (R.riverN > 0) {
    let bed = riverMatter((f32(nd.y * 16 + x) + 0.5) * s - 0.5, (f32(nd.w * 16 + z) + 0.5) * s - 0.5);
    if (bed > 0) { top = bed; }
  }
  let surfaceDepth = max(1.0, R.surfaceDepth / s);
  // (its soil: a rule's, else the terrain's where its top is the default one; the depth of its upper layers; its under)
  var soilM = lsoil; var soilDepth = surfaceDepth;
  if (lsoil > 0) { soilDepth = max(surfaceDepth, ldepth / s); }
  else if (R.soil > 0 && top == R.surface) { soilM = R.soil; soilDepth = max(surfaceDepth, R.soilDepth / s); }
  let underM = select(R.under, lunder, lunder > 0);
//#if cracked
  // (where the ground alone is cut, a slab two voxels over it or more is bare rock; one cut below the surface's layer shows what lies there:
  // procedural.rs, bare_slabs)
  if (CRACKED && dOn) {
    let w = dspColumnAt(x, z); let cut = f32(w.cut) / 16.0;
    if (w.most > 0 && w.a.slot < 0 && (cut < -2.0 || cut > max(R.surfaceDepth, 1.0) - 1.0)) {
      if (cut > 0.0 && soilM > 0 && cut / s < soilDepth) { top = soilM; }
      else { top = cellUnder(cmask, (floor(h) + 0.5) * s, (f32(nd.y * 16 + x) + 0.5) * s - 0.5, (f32(nd.w * 16 + z) + 0.5) * s - 0.5, underM); }
    }
  }
//#end
  // (the plants too small to be seen there: their colour on the ground they cover)
  if (canopied) {
    var v = 0.0;
    if (BU[ci] == 0u && (R.riverN == 0 || riverMatter((f32(nd.y * 16 + x) + 0.5) * s - 0.5, (f32(nd.w * 16 + z) + 0.5) * s - 0.5) <= 0)) { v = canopyAt(nd.x, nd.y * 16 + x, nd.w * 16 + z, h * s, top, slope); }
    RAW[ci] = v;
  }
  // A coarse cell can hide the entire volume above it. The ground keeps
  // its projected footprint while the first ray awaits finer children.
  if (canopied && (RAW[ci] <= -1.0 || (R.canopy.z < 0 && RAW[ci] >= 1.0))) {
    top = (i32(R.canopyRule[3 * (i32(abs(RAW[ci])) - 1) + 1].w) >> 9) & 255;
  }
  TOPS[x + 16 * z] = u32(top) | (u32(soilM) << 8u) | (u32(underM) << 16u) | (cmask << 24u);
  SOILD[x + 16 * z] = soilDepth;
  // Caves in cells of 16 voxels or less; closed ones (roof fraction 1) only at 1 cm, but for an eye inside the caves
  // (R.outside 0: seen from a cavity, at every scale too).
  let wx = (f32(nd.y * 16 + x) + 0.5) * s - 0.5; let wz = (f32(nd.w * 16 + z) + 0.5) * s - 0.5;
  let frac = roofAt(wx, wz);
  let caving = R.caves > 0 && si <= 16 && (si == 1 || frac < 1.0 || R.outside == 0);
  // Placements "replace" (a cabin floor): cells [lo, hi) of the column (from the terrain origin) empty.
  var clo = 0; var chi = 0;
  if (info.z != 0xffffffffu) {
    let cw = R.carveOff + 512u * info.z + 2u * u32(x + 16 * z);
    clo = bitcast<i32>(batch[cw]); chi = bitcast<i32>(batch[cw + 1u]);
  }
  // The column from the node's bottom cell (cells of the node from y = 0).
  let rel = h - f32(nd.z * 16);
  // (what the displacement does to it)
  var col: DspColumn;
  let dHalf = vec3i((si - 1) >> 1u);
  if (DISPLACED && dOn && BU[ci] == 0u) { col = dspColumnAt(x, z); }
  let most = col.most;
  // (39.8: the overhangs' zone weight at this column, its top cell, a cell's centre voxel)
  var ovW = 0;
  if (R.ov.x != 0 && si <= R.ov3.x) { ovW = zoneWeight(R.ov.y, wx, wz); }
  let ovTop = i32(ceil(h)) - 1; let ovHalf = (si - 1) >> 1u;
  // (snow thinner than a cell at this scale: the relief's top cell is snow; procedural.ts: fn)
  var snowCells = 0.0; var thinTop = -1;
  if (R.snow > 0.0 && (!DISPLACED || most == 0) && h * s >= R.snowFloor && !(R.steepSurface > 0 && max(abs(H[ci + 1] - H[ci - 1]), abs(H[ci + 18] - H[ci - 18])) / 2.0 > R.snowSlope)) {
    // (none over a hole: the relief's top cell in a cave, procedural.ts: holed)
    let topCell = ceil(h) - 1.0; let tt = (h - topCell) * s;
    if (!(caving && tt > 0.0 && tt <= R.depth && caveOf(caveSample(wx, (topCell + 0.5) * s - 0.5, wz), lift(tt, frac))) && !ovCell(nd, si, x, i32(topCell) - nd.z * 16, z)) {
      snowCells = R.snow * snowShare(wx, wz) / s;
      if (ceil(rel + snowCells) == ceil(rel)) { thinTop = i32(ceil(rel)) - 1; }
    }
  }
  var full = 0u;
  for (var y = 0; y < 16; y++) {
    let fy = f32(y);
    let over = fy >= rel;
    if (over && (!DISPLACED || most == 0)) { break; }
    let ay = nd.z * 16 + y;
    if (DISPLACED && most > 0) {
      if (!dspFilled(vec3i(nd.y * 16 + x, ay, nd.w * 16 + z) * si + dHalf, si, col)) { continue; }
      full |= 1u << u32(y);
    }
    if (ay >= clo && ay < chi) { continue; }
    if (caving && !over) {
      let t = (rel - fy) * s;
      if (t > 0.0 && t <= R.depth && caveAt(u32(ni), nd, si, wx, (f32(nd.z * 16 + y) + 0.5) * s - 0.5, wz, lift(t, frac))) { continue; }
    }
    if (ovW > 0 && !over && ovCarves(ovW, ovTop - ay, si, (nd.y * 16 + x) * si + ovHalf, ay * si + ovHalf, (nd.w * 16 + z) * si + ovHalf)) { continue; }
    var m = underM;
    // (what the displacement adds over the relief: its surface still for two voxels, or each column it lifts by one drew a line of rock on gentle ground)
    if (DISPLACED && over && (fy < rel + 2.0 / s || (CRACKED && col.a.slot < 0))) { m = top; }
    else if (DISPLACED && over) { if (cmask != 0u) { m = cellUnder(cmask, (f32(ay) + 0.5) * s, wx, wz, underM); } }
    else if (fy >= rel - surfaceDepth) { m = top; } else if (soilM > 0 && fy >= rel - soilDepth) { m = soilM; }
    else if (cmask != 0u) { m = cellUnder(cmask, (f32(ay) + 0.5) * s, wx, wz, underM); }
    if (BU[ci] != 0u) { m = R.pyrMat; }
    if (ic > 0u) { m = i32(incCell(u32(m), fy < rel - surfaceDepth, 2 * vec3i(nd.y * 16 + x, ay, nd.w * 16 + z) * si + vec3i(si), ip, ic)); }
    if (y == thinTop) { m = R.snowMatter; }
    if (cn > 0u && craterAt(cf, cn, vec3i(nd.y * 16 + x, ay, nd.w * 16 + z) * si, si, u32(m))) { continue; }
    let i = u32(x + 16 * y + 256 * z);
    atomicOr(&packed[i >> 2u], u32(m) << ((i & 3u) * 8u));
  }
  // The snow lying over the relief (phase 32.4): none where the rock is bare, under the sea; carved as the rest.
  if (snowCells > 0.0) {
    let y0 = max(0, i32(ceil(rel))); let y1 = min(16, i32(ceil(rel + snowCells)));
    for (var y = y0; y < y1; y++) {
      let ay = nd.z * 16 + y;
      if (ay >= clo && ay < chi) { continue; }
      if (cn > 0u && craterAt(cf, cn, vec3i(nd.y * 16 + x, ay, nd.w * 16 + z) * si, si, u32(R.snowMatter))) { continue; }
      let i = u32(x + 16 * y + 256 * z);
      atomicOr(&packed[i >> 2u], u32(R.snowMatter) << ((i & 3u) * 8u));
    }
  }
  // (on the displaced relief: over each of its ledges)
  if (DISPLACED && R.snow > 0.0 && most > 0 && h * s >= R.snowFloor && !(R.steepSurface > 0 && slope > R.snowSlope)) {
    let t = i32(ceil(R.snow * snowShare(wx, wz) / s));
    var up = t + 1;
    for (var k = 1; k <= t; k++) {
      if (dspFilled(vec3i(nd.y * 16 + x, nd.z * 16 - k, nd.w * 16 + z) * si + dHalf, si, col)) { up = k; break; }
    }
    for (var y = 0; y < 16; y++) {
      if ((full & (1u << u32(y))) != 0u) { up = 1; continue; }
      let ay = nd.z * 16 + y;
      if (up <= t && !(ay >= clo && ay < chi) && !(cn > 0u && craterAt(cf, cn, vec3i(nd.y * 16 + x, ay, nd.w * 16 + z) * si, si, u32(R.snowMatter)))) {
        let i = u32(x + 16 * y + 256 * z);
        atomicOr(&packed[i >> 2u], u32(R.snowMatter) << ((i & 3u) * 8u));
      }
      up++;
    }
  }
  // The far canopy (the port's own, Session 39): its column's crown in the cells the relief leaves empty, its octants' normals taken from
  // their neighbourhoods as an object's.
  if (canopied && RAW[ci] >= 1.0) {
    for (var y = 0; y < 16; y++) {
      let m = canopyCell(RAW[ci], h * s, nd.z * 16 + y, s);
      if (m == 0u) { continue; }
      let i = u32(x + 16 * y + 256 * z); let sh = (i & 3u) * 8u;
      if (((atomicLoad(&packed[i >> 2u]) >> sh) & 255u) != 0u) { continue; }
      atomicOr(&packed[i >> 2u], m << sh);
      atomicOr(&stampedOctants, 1u << u32((x >> 3u) + 2 * (y >> 3u) + 4 * (z >> 3u)));
    }
  }
  // Scattered objects stamped (12.3), in order, the last one wins: every cell of the column in an
  // instance's box reads the variant at its centre (inverse yaw), its 1 cm volume under 4 cm (bricks),
  // its cells reduced by majority above (the generator's stampNode).
  // (positions as an integer and a fraction: node and instance tens of thousands of voxels from the
  // origin, their difference in f32 was 0.01 voxel off, a variant's edge moved by a cell: ~1 000 cells
  // per 3 300 nodes of the caves)
  let lo0i = vec3i(nd.y, nd.z, nd.w) * 16 * si;
  for (var q = 0u; q < min(info.y, 1024u); q++) {
    if (((atomicLoad(&touch[q >> 5u]) >> (q & 31u)) & 1u) == 0u) { continue; }
    let b = R.instOff + 16u * (info.x + q);
    let pi = vec3i(bitcast<i32>(batch[b]), bitcast<i32>(batch[b + 1u]), bitcast<i32>(batch[b + 2u]));
    let pf = vec3f(bitcast<f32>(batch[b + 3u]), bitcast<f32>(batch[b + 4u]), bitcast<f32>(batch[b + 5u]));
    let cs = bitcast<f32>(batch[b + 6u]); let sn = bitcast<f32>(batch[b + 7u]);
    // Box of the instance from its integer position.
    let ilo = vec3f(bitcast<f32>(batch[b + 8u]), bitcast<f32>(batch[b + 9u]), bitcast<f32>(batch[b + 10u]));
    let ihi = vec3f(bitcast<f32>(batch[b + 11u]), bitcast<f32>(batch[b + 12u]), bitcast<f32>(batch[b + 13u]));
    let slot = batch[b + 14u];
    let rel = vec3f(pi - lo0i);
    // (one cell wider: a cell outside the variant reads nothing anyway)
    let c0 = max(vec3i(0), vec3i(floor((rel + ilo) / s)) - vec3i(1));
    let c1 = min(vec3i(16), vec3i(ceil((rel + ihi) / s)) + vec3i(1));
    if (x < c0.x || x >= c1.x || z < c0.z || z >= c1.z) { continue; }
    if (nd.x > 10) { continue; }
    let fine = si < 4;
    let kk = select(s, 1.0, fine);
    let desc = R.descOff + 40u * slot + select(4u + 4u * u32(nd.x - 2), 0u, fine);
    let d = vec3i(i32(statics[desc]), i32(statics[desc + 1u]), i32(statics[desc + 2u]));
    let off = statics[desc + 3u];
    let ddx = f32((nd.y * 16 + x) * si - pi.x) + (0.5 * s - pf.x); let ddz = f32((nd.w * 16 + z) * si - pi.z) + (0.5 * s - pf.z);
    var vx = i32(floor((cs * ddx - sn * ddz) / kk)); var vz = i32(floor((sn * ddx + cs * ddz) / kk));
    let leaning = LEANING && (batch[b + 15u] >> 8u) != 0u;
    if (!leaning && (vx < 0 || vz < 0 || vx >= d.x || vz >= d.z)) { continue; }
    for (var y = c0.y; y < c1.y; y++) {
      // floor((A - fraction) / kk), A exact (an integer and half a cell): objects stand on whole
      // heights, the cell centres fall on the variant's cell edges, and the generator's position is a
      // hair off its integer (1626.0000000000002): its side of the edge decides.
      let ay = f32((nd.z * 16 + y) * si - pi.y) + 0.5 * s;
      let qy = floor(ay / kk);
      var vy = i32(qy) - select(0, 1, ay - qy * kk < pf.y);
      if (leaning) {
        let v = leanCell(b, nd, si, x, y, z, kk); vx = v.x; vy = v.y; vz = v.z;
        if (vx < 0 || vz < 0 || vx >= d.x || vz >= d.z) { continue; }
      }
      if (vy < 0 || vy >= d.y) { continue; }
      var m = 0u;
      if (fine) {
        let n0 = (d.x + 15) / 16; let n1 = (d.y + 15) / 16;
        let e = statics[off + u32((vx >> 4u) + n0 * ((vy >> 4u) + n1 * (vz >> 4u)))];
        if (e == 0u) { continue; }
        if ((e & 0x80000000u) != 0u) { m = e & 255u; }
        else { let vi = u32((vx & 15) + 16 * (vy & 15) + 256 * (vz & 15)); m = (statics[e + (vi >> 2u)] >> ((vi & 3u) * 8u)) & 255u; }
      } else {
        let vi = u32(vx + d.x * (vy + d.y * vz));
        m = (statics[(off & 0x7fffffffu) + (vi >> 2u)] >> ((vi & 3u) * 8u)) & 255u;
        // (phase 41.4: a cell with a chance, stamped when the instance's threshold is below it)
        if (m != 0u && off >= 0x80000000u && chanceAt(off, d, vi) <= (batch[b + 15u] & 255u)) { continue; }
      }
      if (m == 0u) { continue; }
      let i = u32(x + 16 * y + 256 * z); let sh = (i & 3u) * 8u;
      atomicAnd(&packed[i >> 2u], ~(255u << sh));
      atomicOr(&packed[i >> 2u], m << sh);
      // (phase 34.1: its coverage, the variant's cell's sixteenths after its cells; a cell of 1 or 2 cm whole)
      if (R.coverOn != 0u) {
        var cq = 0u;
        if (!fine) { let nw = (u32(d.x * d.y * d.z) + 3u) / 4u; let vc = u32(vx + d.x * (vy + d.y * vz)); cq = (statics[(off & 0x7fffffffu) + nw + (vc >> 3u)] >> ((vc & 7u) * 4u)) & 15u; }
        let c4 = (i & 7u) * 4u;
        atomicAnd(&coverCells[i >> 3u], ~(15u << c4));
        atomicOr(&coverCells[i >> 3u], cq << c4);
      }
      atomicOr(&stampedOctants, 1u << u32((x >> 3u) + 2 * (y >> 3u) + 4 * (z >> 3u)));
    }
  }
  // The one-cell apron around the node: the relief alone (as the generator's solidAt).
  workgroupBarrier();
  for (var i = li; i < 5832u; i += 256u) {
    let ax = i32(i % 18u) - 1; let ay = i32((i / 18u) % 18u) - 1; let az = i32(i / 324u) - 1;
    if (all(vec3i(ax, ay, az) >= vec3i(0)) && all(vec3i(ax, ay, az) < vec3i(16))) { continue; }
    // (a crater's cells removed as their matter decides: at the largest reach, a stone wall's apron was empty a cell or two
    // too far and every node border on it looked exposed, a grid of lines)
    let solid = reliefSolid(u32(ni), nd, si, ax, ay, az) && !(cn > 0u && craterAt(cf, cn, (vec3i(nd.y, nd.z, nd.w) * 16 + vec3i(ax, ay, az)) * si, si, incApron(apronMatter(ax, ay, az, nd, s), ax, ay, az, nd, si, ip, ic)));
    let crowned = canopied && canopyCell(RAW[u32(ax + 1 + 18 * (az + 1))], H[u32(ax + 1 + 18 * (az + 1))] * s, nd.z * 16 + ay, s) != 0u;
    if (solid || crowned || (atomicLoad(&stampedOctants) != 0u && stampedAt(info.x, info.y, nd, si, ax, ay, az))) { atomicOr(&apron[i >> 5u], 1u << (i & 31u)); }
  }
  workgroupBarrier();
  // Normals, one per block of 2³ cells (the generator's): exposed cells only; on the relief the
  // gradient of the heights, on a cave wall (an exposed side under the relief) or in an octant where an
  // object was stamped the 3 × 3 × 3 neighbourhood.
  // (a crater's walls too, under the relief: phase 14)
  let cavesHere = (R.caves > 0 && si <= 16) || cn > 0u || (R.ov.x != 0 && si <= R.ov3.x) || (DISPLACED && dOn);
  let stamped = atomicLoad(&stampedOctants);
  for (var jb = li; jb < 512u; jb += 256u) {
    let b0 = vec3i(i32(jb & 7u), i32((jb >> 3u) & 7u), i32(jb >> 6u)) * 2;
    let inStamp = ((stamped >> u32((b0.x >> 3u) + 2 * (b0.y >> 3u) + 4 * (b0.z >> 3u))) & 1u) != 0u;
    var sum = vec3f(0.0); var relief = 0; var other = false;
    // (the displaced surface's plane about the block, where the rules act: read once, at its first open cell)
    var facets = 0; var facet = vec4f(0.0);
    let drawn = DISPLACED && dOn && !inStamp && dspColumnAt(b0.x + 1, b0.z + 1).most > 0 && !(cn > 0u && craterAt(cf, cn, (nd.yzw * 16 + b0) * si + si, si, 255u));
    for (var c = 0; c < 8; c++) {
      let p = b0 + vec3i(c & 1, (c >> 1u) & 1, c >> 2u);
      if (cellAt(p.x, p.y, p.z) == 0u) { continue; }
      let ex = !occ(p.x + 1, p.y, p.z); let wx2 = !occ(p.x - 1, p.y, p.z);
      let up = !occ(p.x, p.y + 1, p.z); let dn = !occ(p.x, p.y - 1, p.z);
      let nz = !occ(p.x, p.y, p.z + 1); let sz = !occ(p.x, p.y, p.z - 1);
      if (!(ex || wx2 || up || dn || nz || sz)) { continue; }
      let Hc = H[p.x + 1 + 18 * (p.z + 1)]; let yy = f32(nd.z * 16 + p.y);
      var hollow = false;
      if (cavesHere) {
        hollow = (DISPLACED && dOn && yy >= Hc) || (ex && yy < H[p.x + 2 + 18 * (p.z + 1)]) || (wx2 && yy < H[p.x + 18 * (p.z + 1)]) || (up && yy + 1.0 < Hc) || (dn && yy - 1.0 < Hc)
          || (nz && yy < H[p.x + 1 + 18 * (p.z + 2)]) || (sz && yy < H[p.x + 1 + 18 * p.z]);
      }
      var g = vec3f(0.0);
      if (!inStamp && !hollow && !drawn) { relief += 1; } else if (!(DISPLACED && dOn) || inStamp) { other = true; }
      // (a scattered object's cell: its variant's normal, as the object it becomes at its first change)
      var own = vec4f(0.0);
      if (inStamp && si < 4) { own = stampNormal(info.x, info.y, nd, si, p.x, p.y, p.z); }
      if (own.w > 0.0) { sum += own.xyz; continue; }
      if (!inStamp && !hollow && !drawn) {
        g = vec3f(-(H[p.x + 2 + 18 * (p.z + 1)] - H[p.x + 18 * (p.z + 1)]) / 2.0, 1.0, -(H[p.x + 1 + 18 * (p.z + 2)] - H[p.x + 1 + 18 * p.z]) / 2.0);
      } else {
        var told = false;
        if (drawn) {
          // (no variable to tell one from the other: `var level = false; if (!level)`, left where no ground is cut, cost a fifth of the whole node)
          if (facets == 0) {
//#if cracked
            if (CRACKED && dspColumnAt(b0.x + 1, b0.z + 1).a.slot < 0) { facet = dspLevel(b0, nd, si); } else
//#end
            { facet = dspNormal(b0 + vec3i(1), nd, si); facet.w /= s; }
          }
          // (a cell of it may be open to a side that plane does not face: a fissure's far wall)
          let open = vec3f(f32(ex) - f32(wx2), f32(up) - f32(dn), f32(nz) - f32(sz));
          if (any(facet.xyz != vec3f(0.0)) && (dot(facet.xyz, open) > 0.0 || all(open == vec3f(0.0)))) { g = facet.xyz; told = true; facets += 1; }
        }
        if (!told) { other = true; }
        for (var dz = -1; dz <= 1 && !told; dz++) {
          for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
              if ((dx == 0 && dy == 0 && dz == 0) || !occ(p.x + dx, p.y + dy, p.z + dz)) { continue; }
              let d = f32(dx * dx + dy * dy + dz * dz);
              g -= vec3f(f32(dx), f32(dy), f32(dz)) / d;
            }
          }
        }
      }
      let lg = length(g);
      if (lg < 1e-6) { continue; }
      sum += g / lg;
    }
    let e = encodeN(sum);
    if (e != 0u) { atomicOr(&normalWords[jb >> 1u], e << ((jb & 1u) * 16u)); }
    // Smooth surface (phase 15): every visible cell of the block on the relief (no cave wall, no stamped object, no crater
    // wall), its four columns without a step (a pyramid's terraces): the distance of the block's centre to the relief along its
    // normal, in cells; the relief's surface is half a cell above the heights (a cell is full when y < H). The others stay
    // unknown (0), fitted on their cells by the renderer.
    if (DISPLACED && facets > 0) {
      if (relief == 0 && !other && e != 0u && R.snow <= 0.0 && abs(facet.w) < 2.6) {
        atomicOr(&surfaceWords[jb >> 2u], u32(clamp(round(128.0 + 48.0 * facet.w), 2.0, 255.0)) << ((jb & 3u) * 8u));
      }
    } else if (relief > 0 && !other && e != 0u && R.snow <= 0.0) {
      let i00 = b0.x + 1 + 18 * (b0.z + 1);
      let h00 = H[i00]; let h10 = H[i00 + 1]; let h01 = H[i00 + 18]; let h11 = H[i00 + 19];
      if (max(max(h00, h10), max(h01, h11)) - min(min(h00, h10), min(h01, h11)) <= 2.0 && (BU[i00] | BU[i00 + 1] | BU[i00 + 18] | BU[i00 + 19]) == 0u) {
        let nn = normalize(sum);
        let dist = nn.y * (f32(b0.y) + 1.0 - (0.25 * (h00 + h10 + h01 + h11) - f32(nd.z * 16) + 0.5));
        atomicOr(&surfaceWords[jb >> 2u], u32(clamp(round(128.0 + 48.0 * dist), 2.0, 255.0)) << ((jb & 3u) * 8u));
      }
    }
  }
  workgroupBarrier();
  // Beyond the terrain's extent (whole columns of 64 voxels): nothing.
  if (R.extentOn > 0) {
    let col = vec2i(i32(floor((f32(nd.y * 16 + x) + 0.5) * s / 64.0)), i32(floor((f32(nd.w * 16 + z) + 0.5) * s / 64.0)));
    if (any(col < R.extentMin) || any(col >= R.extentMax)) {
      for (var y = 0; y < 16; y++) { let i = u32(x + 16 * y + 256 * z); atomicAnd(&packed[i >> 2u], ~(255u << ((i & 3u) * 8u))); }
    }
  }
  workgroupBarrier();
  // Summary (header words 1 to 3): the sub-blocks with matter (64 bits), the matters (up to 4 in increasing order, the last
  // repeated; all ones: more than 4). The page reads them instead of the cells (uniform node, atlas format, masks).
  for (var i = li; i < 1024u; i += 256u) {
    let w = atomicLoad(&packed[i]);
    for (var b = 0u; b < 4u; b++) {
      let m = (w >> (b * 8u)) & 255u; let c = i * 4u + b;
      atomicOr(&present[m >> 5u], 1u << (m & 31u));
      if (m != 0u) { let bit = ((c & 15u) >> 2u) | ((((c >> 4u) & 15u) >> 2u) << 2u) | ((c >> 10u) << 4u); atomicOr(&subMask[bit >> 5u], 1u << (bit & 31u)); }
    }
  }
  workgroupBarrier();
  if (li == 0u) {
    var pal = 0u; var count = 0u; var last = 0u;
    for (var m = 0u; m < 256u; m++) {
      if ((atomicLoad(&present[m >> 5u]) & (1u << (m & 31u))) != 0u) { if (count < 4u) { pal |= m << (count * 8u); } last = m; count++; }
    }
    for (var k = count; k < 4u; k++) { pal |= last << (k * 8u); }
    out[u32(ni) * 1732u + 1u] = atomicLoad(&subMask[0]);
    out[u32(ni) * 1732u + 2u] = atomicLoad(&subMask[1]);
    out[u32(ni) * 1732u + 3u] = select(pal, 0xffffffffu, count > 4u);
    palette = pal; matters = count;
  }
  workgroupBarrier();
  // The cells packed for the atlas as the page would (words 1284 on): an index into the matters, one bit each for 2 of them,
  // two bits for 3 or 4 (stage: no packing on the CPU).
  if (matters >= 2u && matters <= 4u) {
    let bits = select(2u, 1u, matters <= 2u); let per = 32u / bits; let words = 4096u / per;
    if (li < words) {
      var word = 0u;
      for (var b = 0u; b < per; b++) {
        let c = li * per + b; let m = (atomicLoad(&packed[c >> 2u]) >> ((c & 3u) * 8u)) & 255u;
        var k = 0u;
        for (var q = 1u; q < matters; q++) { if (m == ((palette >> (q * 8u)) & 255u)) { k = q; } }
        word |= k << (b * bits);
      }
      out[u32(ni) * 1732u + 1284u + li] = word;
    }
  }
  for (var i = li; i < 1024u; i += 256u) { out[u32(ni) * 1732u + 4u + i] = atomicLoad(&packed[i]); }
  out[u32(ni) * 1732u + 1028u + li] = atomicLoad(&normalWords[li]);
  if (li < 128u) { out[u32(ni) * 1732u + 1540u + li] = atomicLoad(&surfaceWords[li]); }
  // (phase 34.1) Its coverage (words 1668 on), cells of 4 cm and more: per block of 2³ cells the mean of its cells with matter in
  // sixteenths (a cell not stamped, the relief's, whole: 16), rounded half up, 0 whole or empty; two blocks a byte (packCover's layout,
  // ChunkJob.coverOf on the CPU: the same integers).
  if (R.coverOn != 0u && nd.x >= 2) {
    for (var jb = li; jb < 512u; jb += 256u) {
      let b0 = vec3u(jb & 7u, (jb >> 3u) & 7u, jb >> 6u) * 2u;
      var sum = 0u; var n = 0u;
      for (var c = 0u; c < 8u; c++) {
        let p = b0 + vec3u(c & 1u, (c >> 1u) & 1u, c >> 2u); let i = p.x + 16u * p.y + 256u * p.z;
        if (((atomicLoad(&packed[i >> 2u]) >> ((i & 3u) * 8u)) & 255u) == 0u) { continue; }
        let q = (atomicLoad(&coverCells[i >> 3u]) >> ((i & 7u) * 4u)) & 15u;
        sum += select(q, 16u, q == 0u); n++;
      }
      if (n == 0u) { continue; }
      let q = (2u * sum + n) / (2u * n);
      if (q < 16u) { atomicOr(&coverWords[jb >> 3u], max(1u, q) << ((jb & 7u) * 4u)); }
    }
  }
  workgroupBarrier();
  if (li < 64u) { out[u32(ni) * 1732u + 1668u + li] = atomicLoad(&coverWords[li]); }
}