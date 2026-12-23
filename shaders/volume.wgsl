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
struct Volume { size: vec4f, medium: vec4f };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var sceneDepth: texture_depth_2d;
@group(0) @binding(2) var sunMap: texture_2d<f32>;
@group(0) @binding(3) var skyGrid: texture_3d<f32>;
@group(0) @binding(4) var coarseGrid: texture_3d<f32>;
@group(0) @binding(5) var skySampler: sampler;
@group(0) @binding(6) var volOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var<uniform> V: Volume;
@group(0) @binding(8) var vol: texture_2d<f32>;
fn ign(q: vec2f) -> f32 { return fract(52.9829189 * fract(dot(q, vec2f(0.06711056, 0.00583715)))); }
// (the depth of pixel q back to the view's z, the particle pass's projection: 1e5 for the sky)
fn viewZ(q: vec2i) -> f32 {
  let d = textureLoad(sceneDepth, q, 0);
  return select(P.depthFar * P.depthNear / (P.depthFar - d * (P.depthFar - P.depthNear)), 1e5, d >= 1.0);
}
// The colour of the light grid's torches: the lights' in it (P.rainbow.w, a byte each from 0 to 2), or a fire's.
fn torchTint() -> vec3f {
  if (P.rainbow.w <= 0.0) { return vec3f(1.6, 1.1, 0.55); }
  let c = u32(P.rainbow.w); return vec3f(f32(c & 255u), f32((c >> 8u) & 255u), f32(c >> 16u)) * (2.0 / 255.0);
}
// A light grid at p, no normal: its sky, torches and how far inside its window (gridAt of the view without the cubic read).
fn volGrid(t: texture_3d<f32>, p: vec3f, lo: vec4f, info: vec4f, wrap: vec4f) -> vec3f {
  let q = (vec3f(P.treeEye.xyz) + P.treeEyeFrac.xyz + (p - P.eye.xyz) * 100.0) / info.w; let rel = q - lo.xyz;
  let edge = clamp((min(min(rel.x, rel.y), min(rel.z, min(min(info.x - rel.x, info.y - rel.y), info.z - rel.z))) - 2.0) / 6.0, 0.0, 1.0);
  if (edge <= 0.0) { return vec3f(0.0); }
  let g = textureSampleLevel(t, skySampler, (q + wrap.xyz) / info.xyz, 0.0);
  return vec3f(g.r, g.g, edge);
}
@compute @workgroup_size(8, 8) fn volume(@builtin(global_invocation_id) id: vec3u) {
  let h = vec2i(id.xy);
  if (any(h >= vec2i(V.size.xy))) { return; }
  let q = min(2 * h, vec2i(textureDimensions(sceneDepth)) - 1);
  let at = vec2f(q) + 0.5;
  let uv = vec2f(at.x / P.resolution.x, 1.0 - at.y / P.resolution.y);
  let s2 = (uv * 2.0 - 1.0) * vec2f(P.resolution.x / P.resolution.y, 1.0);
  let rd = normalize(P.forward.xyz + P.fov * (s2.x * P.right.xyz + s2.y * P.up.xyz));
  let reach = min(viewZ(q) / max(dot(rd, P.forward.xyz), 1e-3), V.medium.x);
  let n = i32(V.size.w); let ds = reach / f32(n);
  let j = select(0.5, ign(vec2f(h) + P.jitter.z * 5.588238), P.jitter.w > 0.0);
  // (the sun's phase, as the atmosphere's: Henyey-Greenstein, P.scattering.y; its share in the height fog P.scattering.x, 1 in the haze)
  let g = P.scattering.y;
  let sun = P.sunColor.xyz * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * dot(rd, P.sunDir.xyz), 1.5);
  let fogL = fogLight(rd); let haze = P.scattering.z;
  var T = 1.0; var sum = vec3f(0.0);
  for (var i = 0; i < n; i++) {
    let p = P.eye.xyz + rd * ((f32(i) + j) * ds);
    var fog = select(0.0, P.fogDensity, P.fogEnd <= 0.0);
    if (P.atmosphere.y > 0.0) { fog += P.atmosphere.z * exp(clamp(-P.atmosphere.y * (p.y - P.atmosphere.x), -80.0, 80.0)); }
    let sigma = fog + haze;
    if (sigma <= 0.0) { continue; }
    // (the grids as the view's gridLight: the coarse one where the fine one does not cover, open sky beyond both)
    var sky = 1.0; var torch = 0.0;
    if (P.skyGridLo.w > 0.0) {
      let f = volGrid(skyGrid, p, vec4f(P.skyGridLo.xyz, 1.0), vec4f(P.skyGridInfo.xyz, 16.0), P.skyGridWrap);
      if (P.coarseLo.w > 0.0 && f.z < 1.0) { let c = volGrid(coarseGrid, p, P.coarseLo, P.coarseInfo, P.coarseWrap); sky = mix(sky, c.x, c.z); torch = c.y * c.z; }
      sky = mix(sky, f.x, f.z); torch = mix(torch, f.y, f.z) * P.skyGridLo.w / 4.0;
      // (a few hundredths of sky leak into closed caves through the grid's cells: in the fog of a whole cave, that lifted every black
      // pixel a level or two, and the exposure with them)
      sky *= smoothstep(0.02, 0.08, sky);
    }
    // (the sun: lit where the near map's texel reaches beyond the point; out of it, wherever the sky reaches)
    var lit = select(0.0, 1.0, sky > 0.0);
    if (P.sunMapV.w > 0.0) {
      let d = p - P.sunMapO.xyz; let size = P.sunMapU.w;
      let m = vec2f(dot(d, P.sunMapU.xyz), dot(d, P.sunMapV.xyz)) / P.sunMapO.w + size * 0.5;
      if (all(m >= vec2f(0.0)) && all(m < vec2f(size))) { lit = select(0.0, 1.0, -dot(d, P.sunMapL.xyz) - P.sunMapO.w <= textureLoad(sunMap, vec2i(m), 0).r); }
    }
    let base = P.fogColor.xyz * sky + torchTint() * torch * torch;
    // (the share of the segment's light that reaches the eye, its own fog in front of it counted)
    let k = T * (1.0 - exp(-sigma * ds)) / sigma;
    sum += k * (fog * (base + sun * (lit * P.scattering.x) - fogL) + haze * (base + sun * lit));
    T *= exp(-sigma * ds);
  }
  textureStore(volOut, h, vec4f(sum, exp(-haze * reach)));
}
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn apply(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let q = vec2i(pos.xy); let z = viewZ(q); let c = q >> vec2u(1u); let last = vec2i(textureDimensions(vol)) - 1;
  let full = vec2i(textureDimensions(sceneDepth)) - 1;
  var sum = vec4f(0.0); var weight = 0.0;
  for (var k = 0; k < 9; k++) {
    let o = vec2i(k % 3 - 1, k / 3 - 1); let t = clamp(c + o, vec2i(0), last);
    let w = f32((2 - abs(o.x)) * (2 - abs(o.y))) * exp(-abs(viewZ(min(2 * t, full)) - z) / (0.03 * z + 0.05));
    sum += w * textureLoad(vol, t, 0); weight += w;
  }
  return select(textureLoad(vol, clamp(c, vec2i(0), last), 0), sum / weight, weight > 1e-4);
}