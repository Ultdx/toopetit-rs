struct BouncePass { lo: vec4i, dims: vec4i, prev: vec4i, fine: vec4i, fineDims: vec4i, fineWrap: vec4i, keep: vec4f };
@group(0) @binding(0) var fine: texture_3d<f32>;
@group(0) @binding(1) var fineSampler: sampler;
@group(0) @binding(2) var<storage, read> seeds: array<u32>;
@group(0) @binding(3) var bounceSrc: texture_3d<f32>;
@group(0) @binding(4) var bounceDst: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(5) var<uniform> B: BouncePass;
fn bmod(a: vec3i, n: vec3i) -> vec3i {
  let r = a - (a / n) * n;
  return select(r, r + n, r < vec3i(0));
}
// The texel of cell h: toroidal in absolute cells, as the fine grid's (h + half its wrap), the light kept when the tree's window moves.
fn bounceTexel(h: vec3i) -> vec3i { return bmod(h + (B.fineWrap.xyz >> vec3u(1u)), B.dims.xyz); }
fn seedAt(t: vec3i) -> u32 { let d = B.dims.xyz; return seeds[t.x + d.x * (t.y + d.y * t.z)]; }
var<workgroup> bk: array<u32, 1000>;
var<workgroup> bv: array<u32, 1000>;
fn bnext(i: i32, k: i32) -> i32 { return i + select(select(select(select(select(100, -100, k == 4), 10, k == 3), -10, k == 2), 1, k == 1), -1, k == 0); }
fn bounceRound(i: i32, seed: vec3f) -> u32 {
  if (bk[i] != 1u) { return bv[i]; }
  var v = seed;
  for (var k = 0; k < 6; k++) { let n = bnext(i, k); if (bk[n] == 1u) { v = max(v, unpack4x8unorm(bv[n]).rgb * B.keep.x - vec3f(0.5 / 255.0)); } }
  return pack4x8unorm(vec4f(v, 0.0));
}
fn bounceOut(i: i32) -> vec3f {
  if (bk[i] != 2u) { return unpack4x8unorm(bv[i]).rgb; }
  var v = vec3f(0.0);
  for (var k = 0; k < 6; k++) { let n = bnext(i, k); if (bk[n] == 1u) { v = max(v, unpack4x8unorm(bv[n]).rgb); } }
  return v;
}
@compute @workgroup_size(8, 8, 4) fn bounce(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32, @builtin(local_invocation_id) lid: vec3u) {
  let dims = B.dims.xyz; let lo = B.lo.xyz; let cb = lo + vec3i(wg) * 8;
  for (var i = i32(li); i < 1000; i += 256) {
    let h = cb + vec3i(i % 10, (i / 10) % 10, i / 100) - vec3i(1);
    var kind = 0u; var v = 0u;
    if (all(h >= lo) && all(h < lo + dims)) {
      let f = 2 * h; let t = bounceTexel(h);
      let covered = all(f >= B.fine.xyz) && all(f + vec3i(1) < B.fine.xyz + B.fineDims.xyz);
      let a = select(1.0, textureSampleLevel(fine, fineSampler, (vec3f(bmod(f + B.fineWrap.xyz, B.fineDims.xyz)) + 1.0) / vec3f(B.fineDims.xyz), 0.0).a, covered);
      kind = select(2u, 1u, covered && (a < 0.5 || seedAt(t) != 0u));
      if (B.prev.w != 0 && all(h >= B.prev.xyz) && all(h < B.prev.xyz + dims)) { v = pack4x8unorm(vec4f(textureLoad(bounceSrc, t, 0).rgb, 0.0)); }
    }
    bk[i] = kind; bv[i] = v;
  }
  workgroupBarrier();
  let l0 = vec3i(lid) + vec3i(1); let i0 = l0.x + 10 * (l0.y + 10 * l0.z); let i1 = i0 + 400;
  let t0 = bounceTexel(cb + vec3i(lid)); let t1 = bounceTexel(cb + vec3i(lid) + vec3i(0, 0, 4));
  let s0 = unpack4x8unorm(seedAt(t0)).rgb * B.keep.z; let s1 = unpack4x8unorm(seedAt(t1)).rgb * B.keep.z;
  for (var r = 0; r < i32(B.keep.y); r++) {
    let n0 = bounceRound(i0, s0); let n1 = bounceRound(i1, s1);
    workgroupBarrier();
    bv[i0] = n0; bv[i1] = n1;
    workgroupBarrier();
  }
  textureStore(bounceDst, t0, vec4f(bounceOut(i0), 0.0));
  textureStore(bounceDst, t1, vec4f(bounceOut(i1), 0.0));
}
