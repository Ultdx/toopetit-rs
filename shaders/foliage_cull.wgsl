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
  entries: array<vec4f, 256>, looks: array<vec4f, 1024>,
};
// The palette (phase 20): an entry's look and matter, a look's colour.
fn entryLook(m: i32) -> i32 { return i32(P.entries[m].x); }
fn entryMatter(m: i32) -> i32 { return i32(P.entries[m].z); }
fn lookColor(l: i32) -> vec3f { return P.looks[4 * l].xyz; }
// The fog's colour seen along rd (phase 26.2): with the scene's scattering, lit toward the light (sun or moon) by the phase of
// Henyey-Greenstein (scattering.x its share, scattering.y its anisotropy), so lighter and tinted toward a low sun.
fn fogLight(rd: vec3f) -> vec3f {
  if (P.scattering.x <= 0.0) { return P.fogColor.xyz; }
  let g = P.scattering.y;
  return P.fogColor.xyz + P.sunColor.xyz * P.scattering.x * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * dot(rd, P.sunDir.xyz), 1.5);
}
// Atmosphere (phase 26.2), for every pass that draws the scene (rays, water, lava, grains): c seen at t m along rd from the eye
// (t < 0: the sky, no distance fog) through the fog of the view distance (linear from fogStart to fogEnd) or the indoor one
// (exponential), and the scene's height fog: density atmosphere.z at atmosphere.x m, falling by exp(-atmosphere.y) per metre up,
// its integral along the ray exact (to the end of the sky for t < 0). A scene without them: the fog of before.
fn atmosphere(c: vec3f, rd: vec3f, t: f32) -> vec3f {
  var amount = 0.0;
  if (t >= 0.0) { amount = select(1.0 - exp(-t * P.fogDensity), smoothstep(P.fogStart, P.fogEnd, t), P.fogEnd > 0.0); }
  let b = P.atmosphere.y;
  if (b > 0.0) {
    // (the density at the eye minus at the end, over b rd.y; the exponents bounded: a ray far down into the fog is all fog)
    let s = select(t, 1e5, t < 0.0);
    let e0 = exp(clamp(-b * (P.eye.y - P.atmosphere.x), -80.0, 80.0));
    let e1 = exp(clamp(-b * (P.eye.y + rd.y * s - P.atmosphere.x), -80.0, 80.0));
    let along = select((e0 - e1) / (b * rd.y), e0 * s, abs(b * rd.y * s) < 1e-4);
    // (the sky: only toward its horizon, as skyColor mixes in the fog's colour; higher up its colour is already the atmosphere's,
    // and the whole sky turned pale through a fog 50 m thick)
    let haze = (1.0 - exp(-P.atmosphere.z * along)) * select(1.0, 1.0 - smoothstep(-0.02, 0.4, rd.y), t < 0.0);
    amount = 1.0 - (1.0 - amount) * (1.0 - haze);
  }
  return mix(c, fogLight(rd), amount);
}
// The clouds' edge in their field for a cover of 0 to 1 (its values gather around 0.5), and the share of the front at a point (phase 32).
fn cloudEdge(cover: f32) -> f32 { return mix(0.7, 0.24, cover); }
// (how far behind the line of the front p is, m, its bend included; weather.ts: frontShare. P.frontShape: its length's middle, half its length (0: without
// end), the fade at its ends, its bend; frontExtra.x the bend's wave number)
fn frontLine(p: vec2f) -> f32 {
  let across = dot(vec2f(-P.front.y, P.front.x), p);
  let a = across * P.frontExtra.x;
  return P.front.z - dot(P.front.xy, p) + P.frontShape.w * (sin(a) + 0.5 * sin(a * 2.3 + 1.7)) / 1.5;
}
// Where the ground holds water once it has rained long enough (0 to 1): a low noise of the place, the same for the ground and for the grass, which does not grow in it.
fn puddleAt(p: vec2f) -> f32 {
  let q = p * P.snowCover.z; // (the noise's period is about 10 m)
  let low = 0.5 + 0.5 * sin(q.x * 0.61 + sin(q.y * 0.43) * 2.1) * sin(q.y * 0.53 + sin(q.x * 0.37) * 2.3) + 0.12 * sin(q.x * 2.7 + q.y * 1.9);
  let c = P.snowCover.w; // (how much of the flat ground: 1, about a tenth)
  return smoothstep(1.0 - 0.24 * c, 1.08 - 0.24 * c, low) * smoothstep(0.45, 0.9, P.wet.x) * min(c * 8.0, 1.0);
}
// What a lightning flash adds to a water's mirror at p along the reflected ray rv (P.frontExtra.w its gain, options.lightningWater): a wide glitter under it,
// wherever it stands, seen in the image or not; weaker with the distance, as it lights the clouds.
fn flashMirror(p: vec3f, rv: vec3f) -> vec3f {
  if (P.flash.w <= 0.0 || P.clouds.w <= 0.0 || P.frontExtra.w <= 0.0) { return vec3f(0.0); }
  let v = P.flash.xyz - p; let L = length(v);
  return P.flashColor.xyz * (P.flash.w * P.frontExtra.w * exp(-L / P.flashColor.w) * pow(max(dot(rv, v / L), 0.0), 24.0));
}
// A front's storm cells at p: 1 in a core, 0 between two (P.frontCell.x their spacing; the same in JS, frontCell).
fn frontCellAt(p: vec2f) -> f32 {
  if (P.frontCell.x <= 0.0) { return 1.0; }
  let a = dot(vec2f(-P.front.y, P.front.x), p) * 6.2831853 / P.frontCell.x; let b = frontLine(p) * 6.2831853 / P.frontCell.x;
  return smoothstep(-0.3, 0.5, 0.6 * sin(a + 1.4 * sin(a * 0.37 + 1.1) + b * 0.3) + 0.4 * sin(a * 1.9 + 2.2 - b * 0.45));
}
fn cloudFront(p: vec2f) -> f32 {
  if (P.front.w <= 0.0) { return 0.0; }
  let d = frontLine(p);
  var w = smoothstep(-P.frontAt.x, 0.0, d) * (1.0 - smoothstep(P.frontAt.y, P.frontAt.y + P.frontAt.z, d)) * P.front.w;
  if (P.frontShape.y > 0.0) { w *= 1.0 - smoothstep(P.frontShape.y - P.frontShape.z, P.frontShape.y, abs(dot(vec2f(-P.front.y, P.front.x), p) - P.frontShape.x)); }
  return w;
}
struct Foliage { head: array<vec4f, 4>, shapes: array<vec4f, 16> };
// (a frond that passed: its foot and size; its way along and its atlas layer; its way across and its planes; its light and the sun through
// it; its sway at its tip, whether it moves (no history for the TAA))
struct Rec { foot: vec4f, along: vec4f, across: vec4f, light: vec4f, lean: vec4f };
struct Args { vertices: u32, count: atomic<u32>, first: u32, firstInstance: u32 };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> F: Foliage;
@group(0) @binding(2) var<storage, read> insts: array<vec4f>;
@group(0) @binding(3) var<storage, read> anchors: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> recs: array<Rec>;
@group(0) @binding(5) var<storage, read_write> args: Args;
@group(0) @binding(6) var sunMap: texture_2d<f32>;
@group(0) @binding(7) var skyGrid: texture_3d<f32>;
@group(0) @binding(8) var coarseGrid: texture_3d<f32>;
@group(0) @binding(9) var skySampler: sampler;
@group(0) @binding(10) var<storage, read> masks: array<u32>;

// What the gusts make of the wind at p, `gust` its gustiness: how many times its speed (x), and how far its heading turns (y, radians), as `tp_scene::weather::gusting` has it.
fn gustsAt(p: vec2f, gust: f32) -> vec2f {
  let a = dot(p, vec2f(-0.0487174, -0.0232669)) + P.windPhase.x; let b = dot(p, vec2f(-0.0335107, -0.0077273)) + P.windPhase.y;
  let c = dot(p, vec2f(0.0190941, -0.0290014)) + P.windPhase.z; let e = dot(p, vec2f(-0.0431115, -0.0414326)) + P.windPhase.w;
  let n = 0.45 * sin(a) + 0.35 * sin(b) + 0.3 * sin(3.0 * a + c) + 0.2 * sin(5.0 * b - e);
  return vec2f(max(1.0 + gust * (n + 0.35 * (n * n - 0.22)), 0.1), 0.25 * gust * (sin(c) + sin(e)));
}
fn windAt(p: vec2f) -> vec2f {
  let m = P.wind.xy;
  let g = gustsAt(p, P.wind.z); let c = cos(g.y); let s = sin(g.y);
  return g.x * vec2f(m.x * c - m.y * s, m.y * c + m.x * s);
}
// (four random numbers of a cell and a key: an integer hash)
fn hash4(x: i32, z: i32, k: u32) -> vec4f {
  var h = (u32(x) * 1597334677u) ^ (u32(z) * 3812015801u) ^ (k * 2246822519u); h = (h ^ (h >> 15u)) * 2246822519u; let a = h;
  h = (h ^ (h >> 13u)) * 3266489917u; let b = h; h = (h ^ (h >> 16u)) * 668265263u; let c = h; h = (h ^ (h >> 15u)) * 2246822519u;
  return vec4f(f32(a >> 8u), f32(b >> 8u), f32(c >> 8u), f32(h >> 8u)) / 16777216.0;
}
// The colour of the light grid's torches: the lights' in it (P.rainbow.w, a byte each from 0 to 2), or a fire's.
fn torchTint() -> vec3f {
  if (P.rainbow.w <= 0.0) { return vec3f(1.6, 1.1, 0.55); }
  let c = u32(P.rainbow.w); return vec3f(f32(c & 255u), f32((c >> 8u) & 255u), f32(c >> 16u)) * (2.0 / 255.0);
}
// A light grid at p, no normal: its sky, torches and how far inside its window (the volumetric light's).
fn volGrid(t: texture_3d<f32>, p: vec3f, lo: vec4f, info: vec4f, wrap: vec4f) -> vec3f {
  let q = (vec3f(P.treeEye.xyz) + P.treeEyeFrac.xyz + (p - P.eye.xyz) * 100.0) / info.w; let rel = q - lo.xyz;
  let edge = clamp((min(min(rel.x, rel.y), min(rel.z, min(min(info.x - rel.x, info.y - rel.y), info.z - rel.z))) - 2.0) / 6.0, 0.0, 1.0);
  if (edge <= 0.0) { return vec3f(0.0); }
  let g = textureSampleLevel(t, skySampler, (q + wrap.xyz) / info.xyz, 0.0);
  return vec3f(g.r, g.g, edge);
}
// (a vector of the variant turned by its instance's rotation: a scattered tree's yaw, an object's pose)
fn turn(v: vec3f, q: vec4f) -> vec3f { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
@compute @workgroup_size(64) fn cull(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let H0 = F.head[0]; let H1 = F.head[1]; let H2 = F.head[2]; let H3 = F.head[3];
  let k = wg.x + wg.y * 65535u;
  if (k >= u32(H1.w)) { return; }
  let I0 = insts[3u * k]; let rot = insts[3u * k + 1u]; let I2 = insts[3u * k + 2u];
  let shape = i32(I2.y);
  let S0 = F.shapes[shape * 2]; let S1 = F.shapes[shape * 2 + 1];
  // (an anchor's fronds: its shape's count, H3.x times more where a crown's volume is matched (Session 39))
  let base = u32(I0.w); let count = u32(I2.x); let per = u32(round(S0.z * max(H3.x, 1.0))); let maskAt = i32(I2.z);
  let R = H0.z; let fadeAt = H0.w;
  let aspect = P.resolution.x / P.resolution.y;
  // (its seed: of its column and index, the same once it is an object that moves; whether it moves, its lowest bit)
  let seed = u32(I2.w); let moving = f32(seed & 1u); let key = i32(seed >> 1u);
  for (var a = li; a < count; a += 64u) {
    let o = (base + a) * 4u;
    // (an anchor masked: its wood cell or its cluster's centre gone from its object, cut, blown or burnt)
    if (maskAt >= 0 && ((masks[u32(maskAt) + a / 32u] >> (a & 31u)) & 1u) == 1u) { continue; }
    let A0 = anchors[o]; let A1 = anchors[o + 1u]; let A2 = anchors[o + 2u]; let A3 = anchors[o + 3u];
    let dirW = normalize(turn(A1.xyz, rot) + vec3f(0.0, 1e-4, 0.0)); let wayW = turn(A2.xyz, rot);
    for (var f = 0u; f < per; f++) {
      let r = hash4(key, i32(a) * 131 + i32(f) * 977, 11u);
      let r2 = hash4(key, i32(a) * 71 + i32(f) * 311, 23u);
      // (its spot: the first frond at the anchor, the others in its sphere)
      // (H2.w: how wide the others spread, the oracle's 1.1 of its sphere's radius; wider, they fill its satellite clusters as the voxels do)
      let lc = A0.xyz + (r.xyz - 0.5) * A0.w * select(select(1.1, H2.w, H2.w > 0.0), 0.3, f == 0u);
      let p = I0.xyz + turn(lc, rot) * 0.01;
      let m0 = p - P.eye.xyz; let d = length(m0);
      var size = A0.w * 0.01 * S0.x * (0.8 + 0.4 * r.w) * (1.0 - smoothstep(fadeAt, R, d));
      // (far, fewer and larger (the port's own, Session 39): from H2.y to H2.z metres, an anchor's fronds after its first left out one by
      // one, those kept grown to cover as much)
      if (H2.z > H2.y && per > 1u) {
        let thin = clamp((d - H2.y) / (H2.z - H2.y), 0.0, 1.0);
        if (f > 0u && hash4(key, i32(a) * 53 + i32(f) * 199, 37u).x < thin) { continue; }
        size *= sqrt(f32(per) / (1.0 + f32(per - 1u) * (1.0 - thin)));
      }
      // (right before the eye, as the plants' cells in the view's pass: plantAir)
      let plants = u32(P.looksOn.w);
      if (d * 100.0 < mix(f32(plants & 511u), f32((plants >> 9u) & 511u), r2.y)) { continue; }
      // (beyond the range, too small, fewer in the degraded mode, out of the view)
      if (d > R || size < 0.01 || r2.x >= H0.y) { continue; }
      let z0 = dot(m0, P.forward.xyz);
      if (z0 < -size) { continue; }
      let zc = max(z0, 0.05);
      if (abs(dot(m0, P.right.xyz)) > P.fov * aspect * zc + size || abs(dot(m0, P.up.xyz)) > P.fov * zc + size) { continue; }
      // Its way along and across: a cluster's from its branch and out of its crown, up a little; a pad's lying flat out of the crown
      let j = normalize(r2.yzw * 2.0 - 1.0 + vec3f(1e-3, 0.0, 0.0));
      var along: vec3f; var across: vec3f;
      if (A1.w < 0.5) {
        along = normalize(dirW * 0.55 + wayW * 0.6 + j * 0.55 + vec3f(0.0, 0.2, 0.0));
        across = normalize(cross(along, normalize(j.zxy + vec3f(0.2, 0.6, 0.1))));
      } else {
        along = normalize(normalize(vec3f(wayW.x + 0.5 * j.x, 0.0, wayW.z + 0.5 * j.z) + vec3f(1e-4, 0.0, 0.0)) + vec3f(0.0, 0.3 * j.y - 0.12, 0.0));
        across = normalize(normalize(cross(vec3f(0.0, 1.0, 0.0), along)) + vec3f(0.0, (r2.y - 0.5) * 0.5, 0.0));
      }
      // Its light, read just past its crown's surface along its way out (inside, the crown's own cells of the grids and the map of the sun
      // made the outer fronds black, and a bush's inner ones): the sky and the torches by the light grids, the sun by the near map of the sun
      // (the sky the brighter of two points, the second farther out and up: a point fallen in another tree's cells was black)
      let lp = p + wayW * (A2.w * 0.01 + 0.2);
      var sky = 1.0; var torch = 0.0;
      if (P.skyGridLo.w > 0.0) {
        let g = volGrid(skyGrid, lp, vec4f(P.skyGridLo.xyz, 1.0), vec4f(P.skyGridInfo.xyz, 16.0), P.skyGridWrap);
        let g2 = volGrid(skyGrid, lp + wayW * 0.6 + vec3f(0.0, 0.3, 0.0), vec4f(P.skyGridLo.xyz, 1.0), vec4f(P.skyGridInfo.xyz, 16.0), P.skyGridWrap);
        // (the coarse grid where the fine one does not cover, and half its sky at least: its cells of 1.28 m see a bush or a crown in part,
        // where a frond's light point fallen in it was black)
        var floor = 0.0;
        if (P.coarseLo.w > 0.0) { let c = volGrid(coarseGrid, lp, P.coarseLo, P.coarseInfo, P.coarseWrap); floor = 0.5 * c.x * c.z; if (g.z < 1.0) { sky = mix(sky, c.x, c.z); torch = c.y * c.z; } }
        sky = max(mix(sky, max(g.x, g2.x * g2.z + g.x * (1.0 - g2.z)), g.z), floor); torch = mix(torch, g.y, g.z) * P.skyGridLo.w / 4.0;
      }
      var lit = select(0.0, 1.0, sky > 0.0);
      if (P.sunMapV.w > 0.0) {
        let q = lp + P.sunDir.xyz * 0.05 - P.sunMapO.xyz; let ms = P.sunMapU.w;
        let mm = vec2f(dot(q, P.sunMapU.xyz), dot(q, P.sunMapV.xyz)) / P.sunMapO.w + ms * 0.5;
        if (all(mm >= vec2f(0.0)) && all(mm < vec2f(ms))) { lit = select(0.0, 1.0, -dot(q, P.sunMapL.xyz) - P.sunMapO.w <= textureLoad(sunMap, vec2i(mm), 0).r); }
      }
      // (its inner shade: by its depth under the crown's surface, the most a metre and a half in)
      let inner = 1.0 - H1.z * smoothstep(0.0, 150.0, A2.w);
      let sunL = P.sunColor.xyz * lit * (0.3 + 0.7 * max(dot(wayW, P.sunDir.xyz), 0.0));
      let skyL = P.skyLight.xyz * sky * (0.65 + 0.35 * max(wayW.y, 0.0));
      let light = (sunL + skyL + torchTint() * torch * torch) * inner * (0.9 + 0.2 * r.z) * (0.92 + 0.16 * A3.w);
      let into = max(dot(m0 / max(d, 1e-3), P.sunDir.xyz), 0.0);
      let back = select(0.0, S0.w * 0.8 * lit * into * into * into, P.sunDir.y > 0.0);
      // (the wind at its tip, a frond's own flutter over the gusts: its frequency a whole number of turns in the 1 000 s its time wraps at)
      var wind = windAt(p.xz) + vec2f(H1.y, 0.0);
      wind *= 1.0 + 0.4 * sin(H0.x * round((1.3 + r2.w) * 159.15494) * 0.006283185 + r2.w * 40.0 + p.x * 0.9 + p.z * 1.1);
      var lean = wind * H1.x * size * (1.0 - S1.x);
      let ll = length(lean); if (ll > 0.6 * size) { lean *= 0.6 * size / ll; }
      let i = atomicAdd(&args.count, 1u);
      if (i >= arrayLength(&recs)) { continue; }
      recs[i] = Rec(vec4f(p - along * size * 0.5, size), vec4f(along, S1.y), vec4f(across, S0.y), vec4f(light, back), vec4f(lean, moving, 0.0));
    }
  }
}