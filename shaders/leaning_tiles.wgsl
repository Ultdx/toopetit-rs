// Where the wind brings the leaves that the view's rays went through (`leaning.rs`, `plants.md`): from the slices of its way each pixel's ray met some in (`leafSpans`), those
// in which each tile of 8 x 8 pixels may see some now. The walk along the bent rays (`viewLeaning`) goes there alone: over the whole image it cost three times more.
struct Params {
  eye: vec4f, forward: vec4f, right: vec4f, up: vec4f, sky: vec4f, fogColor: vec4f, cursor: vec4f,
  resolution: vec2f, fov: f32, time: f32, fogDensity: f32, farDistance: f32, depthNear: f32, depthFar: f32,
  daylight: f32, treeSize: i32, selected: i32, view: i32, bulletCount: i32, smoothOn: i32, subblockOn: i32, lightCount: i32,
  highlightOn: i32, beamDetail: f32, fogStart: f32, fogEnd: f32,
  lightPos: array<vec4f, 16>, lightColor: array<vec4f, 16>,
  bulletA: array<vec4f, 16>, bulletB: array<vec4f, 16>,
  treeCorner: vec4f, treeGrid: vec4i, treeWrap: vec4i, treeDetail: f32, treeSmooth: i32, treeFrame: i32, treeFlags: i32, treeEye: vec4i, treeEyeFrac: vec4f,
  sunDir: vec4f, sunColor: vec4f, skyLight: vec4f, lighting: vec4f, jitter: vec4f, horizon: vec4f, sun: vec4f, extra: vec4f,
  prevEye: vec4f, prevForward: vec4f, prevRight: vec4f, prevUp: vec4f,
  movers: array<vec4f, 8>, moverInfo: vec4f, bake: vec4f, image: vec4f, skyGridLo: vec4f, skyGridInfo: vec4f, skyGridWrap: vec4f, sunMapO: vec4f, sunMapU: vec4f, sunMapV: vec4f, sunMapL: vec4f, coarseLo: vec4f, coarseInfo: vec4f, coarseWrap: vec4f, sunFarO: vec4f, sunFarU: vec4f, sunFarV: vec4f, sunFarL: vec4f,
  looksOn: vec4f, atmosphere: vec4f, scattering: vec4f, extras: vec4f, grids: vec4f, sunBoxU: vec4f, sunBoxV: vec4f, sunBoxes: array<vec4f, 8>,
  clouds: vec4f, cloudDrift: vec4f, wind: vec4f, windPhase: vec4f, seaWind: vec4f, cloudGridAt: vec4f, cloudShape: vec4f, cloudTower: vec4f, cirrus: vec4f, front: vec4f, frontAt: vec4f, frontTo: vec4f, flash: vec4f, flashColor: vec4f, wet: vec4f, precipSky: vec4f, snowCover: vec4f, rainbow: vec4f, frontShape: vec4f, frontExtra: vec4f, frontRain: vec4f, frontCell: vec4f, frontTint: vec4f, towers: vec4f, cloudGrid: array<vec4f, 1024>,
  entries: array<vec4f, 256>, looks: array<vec4f, 1024>, crownRows: array<vec4u, 64>, partings: array<vec4f, 17>, lean: vec4f, leanAt: vec4f, leanBeat: vec4f, leanWas: vec4f, leanSwings: vec4f, leanGround: array<vec4f, 256>,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var leafSpans: texture_2d<u32>;
// (a bit for each 32nd of the way they lean to; two words a tile, those that sway the more, the others)
@group(0) @binding(2) var<storage, read_write> leafTiles: array<atomic<u32>>;
// Where the wind moves the leaves.
fn leanGroundAt(q: vec2f) -> f32 {
  let c = floor(q); let f = q - c; let i = vec2i(c); var g: array<f32, 4>;
  for (var k = 0; k < 4; k++) { let o = (i + vec2i(k & 1, k >> 1u)) & vec2i(31); let w = o.x + 32 * o.y; g[k] = P.leanGround[w >> 2u][w & 3]; }
  return mix(mix(g[0], g[1], f.x), mix(g[2], g[3], f.x), f.y);
}
// How far the wind has moved what is seen at p (m from the eye), of a plant that sways as much as the most does, its waves at `beat`. Nothing at the foot, half of it 14 cm over the ground,
// then a little more and more: blades of grass go as far as the leaves of a bush. Less from half the reach on, nothing at its end. The gusts are the water's and the grass's
// (`rippleStrength`), a shorter front six times in each: it lays the plants down one after the other, they rise behind it, and swing.
fn leanOf(p: vec3f, beat: vec4f) -> vec3f {
  let up = max(P.leanAt.y + p.y - leanGroundAt(P.leanAt.xz + p.xz) - 0.02, 0.0); let u2 = up * up;
  let s = P.lean.z * (1.0 - smoothstep(0.5 * P.lean.w, P.lean.w, length(p))) * u2 / (u2 + 0.02) * (1.0 + 0.07 * min(up, 10.0));
  let d = P.lean.xy; let a = dot(p.xz, d); let c = p.z * d.x - p.x * d.y;
  let g = dot(p.xz, vec2f(-0.0487174, -0.0232669)) + beat.z; let h = dot(p.xz, vec2f(-0.0335107, -0.0077273)) + beat.w;
  let front = smoothstep(-0.5, 1.0, sin(6.0 * g + sin(2.0 * h))) * (0.75 + 0.125 * (sin(g) + sin(h)));
  let along = 0.35 + P.leanAt.w * front + (0.1 + 0.12 * front) * sin(2.0 * a + 1.1 * c - beat.x);
  let across = 0.14 * sin(0.6 * a + 1.7 * c - beat.y);
  return s * vec3f(d.x * along - d.y * across, -0.2 * along * min(up, 1.0), d.y * along + d.x * across);
}
// (the end of the field)
@compute @workgroup_size(8, 8) fn leanTiles(@builtin(global_invocation_id) g: vec3u) {
  let size = vec2u(P.resolution); let across = (size + 7u) >> vec2u(3u);
  if (any(g.xy >= across)) { return; }
  var met = vec2u(0u);
  for (var i = 0u; i < 64u; i++) { met |= textureLoad(leafSpans, g.xy * 8u + vec2u(i & 7u, i >> 3u), 0).xy; }
  if ((met.x | met.y) == 0u) { return; }
  let px = vec2f(g.xy * 8u) + 4.0; let wide = P.resolution.x / P.resolution.y;
  let at = (px + P.jitter.xy) / P.resolution; let p = vec2f(2.0 * at.x - 1.0, 1.0 - 2.0 * at.y) * vec2f(wide, 1.0);
  let rd = normalize(P.forward.xyz + P.fov * (p.x * P.right.xyz + p.y * P.up.xyz));
  let slice = P.lean.w / 32.0;
  for (var who = 0u; who < 2u; who++) {
  for (var left = met[who]; left != 0u; left &= left - 1u) {
    let k = countTrailingZeros(left); let stood = (f32(k) + 0.5) * slice * rd; let now = stood + P.leanSwings[who] * leanOf(stood, P.leanBeat);
    let z = max(dot(now, P.forward.xyz), P.depthNear); let q = vec2f(dot(now, P.right.xyz), dot(now, P.up.xyz)) / (z * P.fov * vec2f(wide, 1.0));
    let to = vec2f(0.5 + 0.5 * q.x, 0.5 - 0.5 * q.y) * P.resolution - P.jitter.xy - px;
    // (its slice and those beside it: what the wind brings nearer or farther)
    let told = (7u << k) >> 1u;
    // (all along its way: what was hidden, or out of the image, comes in beside what was not)
    let turns = clamp(i32(length(to) / 8.0) + 1, 1, 16); var last = vec2i(-1);
    for (var j = 0; j <= turns; j++) {
      let c = px + to * (f32(j) / f32(turns));
      let lo = max(vec2i(floor((c - 7.0) / 8.0)), vec2i(0)); let hi = min(vec2i(floor((c + 7.0) / 8.0)), vec2i(across) - 1);
      if (all(lo == last)) { continue; }
      last = lo;
      for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
          atomicOr(&leafTiles[2 * (x + y * i32(across.x)) + i32(who)], told);
        }
      }
    }
  }
  }
}
