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
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var sceneDepth: texture_depth_2d;
@group(0) @binding(2) var cloud: texture_2d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var veil: texture_2d<f32>;
struct Cloud { size: vec4f, camera: vec4f };
@group(0) @binding(5) var<uniform> C: Cloud;
// (the flashes kept apart, P.rainbow.z 1: what this frame's flash makes of the clouds, clouds_1.wgsl's flashOut; the veil above is then the
// curtains already lit by it)
@group(0) @binding(6) var flashed: texture_2d<f32>;
// The light this frame's flashes add to the clouds (kept apart, session 44): the sky's light they add, by what each texel gives back of it, and
// the flash's glow at the layer's distance by its share (the march's exp(-L / r) around the flash, at the mean of its distances).
fn flashLight(f: vec4f, pos: vec2f) -> vec3f {
  let k = P.rainbow.y * FLASH_SKY;
  var c = mix(vec3f(dot(k, vec3f(0.3, 0.6, 0.1))), k, 0.15) * f.z;
  if (P.flash.w > 0.0 && f.x > 1e-4) {
    let uv = pos / P.resolution;
    let s2 = (vec2f(uv.x, 1.0 - uv.y) * 2.0 - 1.0) * vec2f(P.resolution.x / P.resolution.y, 1.0);
    let rd = normalize(P.forward.xyz + P.fov * (s2.x * P.right.xyz + s2.y * P.up.xyz));
    let p = P.eye.xyz + rd * (f.y / f.x * 1000.0);
    c += P.flashColor.xyz * (P.flash.w * f.x * exp(-length(p - P.flash.xyz) / P.flashColor.w));
  }
  return c;
}
const FLASH_SKY = vec3f(0.9, 0.95, 1.2);
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0); }
// A rainbow (phase 32): around the point opposite the sun, violet at 40.5°, red at 42.5°, the second one at 50 to 53.5° fainter and reversed, the sky
// a little darker between them; light added, as strong as P.rainbow.x says (weather.ts: asked, or when the sun shines through rain).
fn spectrum(x: f32) -> vec3f {
  let r = (x - 0.82) / 0.25; let g = (x - 0.5) / 0.2; let b = (x - 0.17) / 0.2;
  return vec3f(exp(-r * r), exp(-g * g), exp(-b * b));
}
fn bow(pos: vec2f) -> vec3f {
  let uv = pos / P.resolution;
  let s2 = (vec2f(uv.x, 1.0 - uv.y) * 2.0 - 1.0) * vec2f(P.resolution.x / P.resolution.y, 1.0);
  let rd = normalize(P.forward.xyz + P.fov * (s2.x * P.right.xyz + s2.y * P.up.xyz));
  let angle = acos(clamp(dot(rd, -P.sun.xyz), -1.0, 1.0)) * 57.29578;
  if (angle < 38.0 || angle > 56.0) { return vec3f(0.0); }
  let one = (angle - 40.3) / 2.4; let two = 1.0 - (angle - 50.0) / 3.6;
  var c = vec3f(0.0);
  if (one > -0.3 && one < 1.3) { c += spectrum(one); }
  if (two > -0.3 && two < 1.3) { c += spectrum(two) * 0.32; }
  // (toward the ground it fades: rain ends there)
  return c * P.skyLight.xyz * P.rainbow.x * smoothstep(-0.12, 0.02, rd.y);
}
// rgb: the light, alpha: the share of the image left. The clouds on the sky alone, the curtains before them and over the terrain; the first tens
// of metres without them (their texels are large: a halo around what is near, and so little rain in front of it).
@fragment fn apply(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let d = textureLoad(sceneDepth, vec2i(pos.xy), 0);
  let uv = pos.xy / vec2f(textureDimensions(sceneDepth));
  let v = textureSampleLevel(veil, lin, uv, 0.0);
  let arc = select(vec3f(0.0), bow(pos.xy), P.rainbow.x > 0.0);
  if (d < 1.0) {
    let z = P.depthFar * P.depthNear / (P.depthFar - d * (P.depthFar - P.depthNear));
    return mix(vec4f(0.0, 0.0, 0.0, 1.0), v + vec4f(arc, 0.0), smoothstep(30.0, 150.0, z));
  }
  // (five reads: what is left of the rays' jitter at the clouds' edges, seen on a dark sky)
  let o = C.camera.z / vec2f(textureDimensions(cloud));
  var c = (textureSampleLevel(cloud, lin, uv, 0.0) * 2.0 + textureSampleLevel(cloud, lin, uv + o, 0.0) + textureSampleLevel(cloud, lin, uv - o, 0.0) + textureSampleLevel(cloud, lin, uv + vec2f(o.x, -o.y), 0.0) + textureSampleLevel(cloud, lin, uv + vec2f(-o.x, o.y), 0.0)) / 6.0;
  if (P.rainbow.z > 0.5 && (P.rainbow.y > 0.0 || P.flash.w > 0.0)) {
    let f = (textureSampleLevel(flashed, lin, uv, 0.0) * 2.0 + textureSampleLevel(flashed, lin, uv + o, 0.0) + textureSampleLevel(flashed, lin, uv - o, 0.0) + textureSampleLevel(flashed, lin, uv + vec2f(o.x, -o.y), 0.0) + textureSampleLevel(flashed, lin, uv + vec2f(-o.x, o.y), 0.0)) / 6.0;
    c = vec4f(c.rgb + flashLight(f, pos.xy), c.a);
  }
  return vec4f(v.rgb + v.a * c.rgb + arc, v.a * min(c.a, 1.0));
}