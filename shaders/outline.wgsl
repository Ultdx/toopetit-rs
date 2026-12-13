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
struct Outline { a: vec4f, b: vec4f, c: vec4f };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> U: Outline;
@group(0) @binding(2) var viewA: texture_2d<f32>;
@group(0) @binding(3) var viewB: texture_2d<i32>;
@group(0) @binding(4) var depth: texture_depth_2d;
@group(0) @binding(5) var objects: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> objectSlots: array<i32>;
// The outline's weight of matter m of object id: its entry's look's, or its own palette's when the object has one (lookAt, lookPart in the rays).
fn outlineOf(m: i32, id: i32) -> f32 {
  var l = entryLook(m);
  if (id >= 0 && id != 2047) { let at = i32(textureLoad(objects, vec2i(1, id), 0).w); if (at > 0) { l = objectSlots[at - 1 + m] & 0xffff; } }
  if (l < 256) { return P.looks[4 * l + 2].w; }
  return bitcast<f32>(objectSlots[20 * (l - 256) + 11]);
}
// (a texel's ray, as the view's pass traced it: its centre and this frame's jitter)
fn rayAt(q: vec2i) -> vec3f {
  let at = vec2f(q) + 0.5 + P.jitter.xy;
  let uv = vec2f(at.x / P.resolution.x, 1.0 - at.y / P.resolution.y);
  let p = (uv * 2.0 - 1.0) * vec2f(P.resolution.x / P.resolution.y, 1.0);
  return normalize(P.forward.xyz + P.fov * (p.x * P.right.xyz + p.y * P.up.xyz));
}
// (the object's slot + 1 of a hit: 0 the sky)
// (the view pass's target: its object's slot + 1 in the 10 bits above the voxel's x and y, its matter in the 8 above z: renderer.ts, viewHit)
fn whoOf(b: vec4i) -> i32 { let u = vec4u(b); return i32((u.x >> 22u) | ((u.y >> 22u) << 10u)); }
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let q = vec2i(position.xy);
  let size = vec2i(textureDimensions(viewA));
  let a = textureLoad(viewA, q, 0); let b = textureLoad(viewB, q, 0);
  let who = whoOf(b);
  let untouched = vec4f(0.0, 0.0, 0.0, 1.0);
  if (who == 0) { return untouched; }
  let t = a.w; let n = a.xyz; let rd = rayAt(q);
  // (a grain drawn over the hit: its depth nearer)
  let dz = textureLoad(depth, q, 0);
  let zv = P.depthFar * P.depthNear / max(P.depthFar - dz * (P.depthFar - P.depthNear), 1e-6);
  if (zv / max(dot(rd, P.forward.xyz), 1e-3) < t * 0.98 - 0.02) { return untouched; }
  // (the look's weight; the fade with the distance)
  let m = i32(vec4u(b).z >> 24u);
  let weight = U.a.x * outlineOf(m, who - 1) * (1.0 - smoothstep(U.c.x, max(U.c.y, U.c.x + 1e-3), t));
  if (weight <= 0.0) { return untouched; }
  // (the size of the hit's cell in pixels: creases and matters only on cells of a few pixels)
  let level = (b.w >> 24u) & 15;
  let cellPx = f32(1 << u32(level)) * 0.01 / max(t * 2.0 * P.fov / P.resolution.y, 1e-6);
  let fine = smoothstep(1.5, 4.0, cellPx);
  var edge = 0.0;
  let w = max(1, i32(round(U.a.y)));
  for (var k = 0; k < 8; k++) {
    let dir = array<vec2i, 8>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1), vec2i(1, 1), vec2i(-1, 1), vec2i(1, -1), vec2i(-1, -1))[k];
    let o = clamp(q + dir * w, vec2i(0), size - 1);
    // (the diagonals count less: a line as wide along them)
    let share = select(1.0, 0.7, k >= 4);
    let ka = textureLoad(viewA, o, 0); let kb = textureLoad(viewB, o, 0);
    let kwho = whoOf(kb);
    if (kwho == 0) { edge = max(edge, share); continue; }
    let tk = ka.w;
    // (behind the pixel's plane, measured along its normal: a step of the levels of detail seen grazing is a jump of metres along the
    // ray, a few centimetres from the plane)
    if (-dot(n, rayAt(o) * tk - rd * t) > U.a.z * t) { edge = max(edge, share); continue; }
    let nearer = t <= tk;
    if (U.b.w > 0.5 && kwho != who && nearer) { edge = max(edge, share); continue; }
    if (kwho == who && nearer) {
      if (dot(n, ka.xyz) < U.a.w) { edge = max(edge, share * fine); }
      if (U.c.z > 0.5 && i32(vec4u(kb).z >> 24u) != m) { edge = max(edge, share * fine); }
    }
  }
  let k = edge * weight;
  return vec4f(U.b.xyz * k, 1.0 - k);
}