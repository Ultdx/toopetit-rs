struct Sel { eye: vec4f, fwd: vec4f, misc: vec4f, count: vec4i };
@group(0) @binding(0) var<uniform> S: Sel;
@group(0) @binding(1) var<storage, read> nodes: array<vec4i>;
@group(0) @binding(2) var<storage, read> coords: array<vec4i>;
@group(0) @binding(3) var<storage, read_write> sel: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> asked: array<u32>;
@compute @workgroup_size(64) fn choose(@builtin(global_invocation_id) g: vec3u) {
  let id = g.x;
  if (id >= u32(S.count.x)) { return; }
  let c = coords[id];
  if (c.w < 0) { return; }
  let n = nodes[id];
  let k = c.w & 63; let soil = (c.w & 64) != 0; let cell = f32(1u << u32(k)); let size = 16.0 * cell;
  let lo = vec3f(c.xyz) * size;
  let d = max(max(lo - S.eye.xyz, S.eye.xyz - lo - vec3f(size)), vec3f(0.0));
  let d2 = max(dot(d, d), 1e-6);
  let buried = (n.w & (1 << 29u)) != 0;
  let f = select(1.0, min(S.misc.x, max(1.0, sqrt(d2) / 800.0)), buried);
  let lod = max(sqrt(d2) - S.misc.y, 1e-3);
  let r2 = cell * cell / (lod * lod) / (f * f);
  if (n.y != 0) {
    if (r2 < S.fwd.w) { let i = atomicAdd(&sel[1], 1u); if (i < 16384u) { atomicStore(&sel[2u + 65536u + i], id); } }
    return;
  }
  if ((n.w & (1 << 30u)) == 0 || k == 0 || r2 <= S.eye.w) { return; }
  let far = soil || (n.x < 0 && (S.count.w & 2) != 0) || d2 > select(S.misc.z, S.misc.w, buried);
  if (far && (S.count.w & 1) != 0 && ((asked[id >> 5u] >> (id & 31u)) & 1u) == 0u) { return; }
  let apparent = cell / sqrt(d2) / f; let detail = sqrt(S.eye.w);
  let gross = apparent > 4.0 * detail;
  var score = select(4096.0 / (64.0 + sqrt(d2)), 1024.0 * apparent / detail, gross);
  if (!gross && (S.count.w & 5) == 5 && ((asked[id >> 5u] >> (id & 31u)) & 1u) == 0u) { score = score / 256.0; }
  let cc = lo + vec3f(size * 0.5) - S.eye.xyz;
  if (S.count.y != 0 && dot(cc, S.fwd.xyz) / max(length(cc), 1.0) < 0.3 && d2 > size * size) { score = score / 4.0; }
  atomicAdd(&sel[81922u + u32(clamp(i32(floor(4.0 * log2(score))) + 56, 0, 95))], 1u);
  if (score < bitcast<f32>(S.count.z)) { return; }
  let i = atomicAdd(&sel[0], 1u);
  if (i < 32768u) { atomicStore(&sel[2u + 2u * i], id | select(0u, 0x80000000u, far)); atomicStore(&sel[3u + 2u * i], bitcast<u32>(score)); }
}
