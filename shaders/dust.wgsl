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
struct Dust { info: vec4f };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> U: Dust;
@group(0) @binding(2) var<storage, read> clouds: array<vec4f>;
@group(0) @binding(3) var fine: texture_3d<f32>;
@group(0) @binding(4) var coarse: texture_3d<f32>;
@group(0) @binding(5) var lin: sampler;
struct Out { @builtin(position) position: vec4f, @location(0) uv: vec2f, @location(1) color: vec4f };
fn hash(n: u32) -> vec3f {
  var h = n * 2654435761u; h = (h ^ (h >> 15u)) * 2246822519u; let a = h;
  h = (h ^ (h >> 13u)) * 3266489917u; let b = h;
  h = (h ^ (h >> 16u)) * 668265263u;
  return vec3f(f32(a >> 16u), f32(b >> 16u), f32(h >> 16u)) / 65535.0;
}
// The sky a grid sees at p (its window: -1 outside), as the rain's.
fn gridSky(t: texture_3d<f32>, p: vec3f, lo: vec4f, info: vec4f, wrap: vec4f) -> f32 {
  let q = (vec3f(P.treeEye.xyz) + P.treeEyeFrac.xyz + (p - P.eye.xyz) * 100.0) / info.w; let rel = q - lo.xyz;
  if (min(min(rel.x, rel.y), min(rel.z, min(min(info.x - rel.x, info.y - rel.y), info.z - rel.z))) < 2.0) { return -1.0; }
  return textureSampleLevel(t, lin, (q + wrap.xyz) / info.xyz, 0.0).r;
}
fn open(p: vec3f) -> f32 {
  if (P.skyGridLo.w <= 0.0) { return 1.0; }
  let a = gridSky(fine, p, P.skyGridLo, P.skyGridInfo, P.skyGridWrap);
  if (a >= 0.0) { return a; }
  let b = gridSky(coarse, p, P.coarseLo, P.coarseInfo, P.coarseWrap);
  return select(1.0, b, b >= 0.0);
}
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> Out {
  let c = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0))[i];
  var o: Out; o.uv = c; o.position = vec4f(2.0, 2.0, 2.0, 1.0); o.color = vec4f(0.0);
  let per = u32(U.info.x); let e = n / per; let k = n % per;
  // (a cloud: its centre and its age (s), its width, strength, length of life and number; its colour)
  let a = clouds[3u * e]; let b = clouds[3u * e + 1u]; let col = clouds[3u * e + 2u];
  let life = a.w / b.z;
  if (life <= 0.0 || life >= 1.0) { return o; }
  let s = hash(u32(b.w) * 977u + k * 131u + 7u); let s2 = hash(u32(b.w) * 613u + k * 59u + 3u);
  // (spread over a flattened ball of its width, near the ground first, out and up as it ages)
  let ang = s.x * 6.2832; let rad = b.x * sqrt(s.y) * (0.55 + 0.6 * sqrt(life));
  let t = a.w; let wind = P.wind.xy;
  let p = a.xyz + vec3f(cos(ang) * rad + wind.x * t * 0.35, (s.z * 0.6 - 0.1) * b.x + t * (0.12 + 0.25 * s2.x), sin(ang) * rad + wind.y * t * 0.35);
  let v = p - P.eye.xyz; let z = dot(v, P.forward.xyz);
  if (z < 0.3) { return o; }
  let aspect = P.resolution.x / P.resolution.y;
  let size = b.x * (0.45 + 0.9 * sqrt(life)) * (0.6 + 0.6 * s2.y);
  let scr = vec2f(dot(v, P.right.xyz) / (P.fov * aspect), dot(v, P.up.xyz) / P.fov) + c * vec2f(size / (P.fov * aspect), size / P.fov);
  o.position = vec4f(scr / z, min(P.depthFar * (z - P.depthNear) / ((P.depthFar - P.depthNear) * z), 0.99999), 1.0);
  // (lit: the sky its grids see there, the sun as much; a little of both in the shade)
  let sky = open(p);
  let light = P.skyLight.xyz * (0.08 + 0.92 * sky) + P.sunColor.xyz * max(P.sunDir.y, 0.0) * 0.55 * sky;
  // (dust of the matter, lighter: its finest part; thick at first, thinning out; faded close to the eye. A third of the way to the pale
  // one, the oracle's half and more made every collapse's dust white)
  let dust = mix(col.rgb, vec3f(0.72, 0.69, 0.63), 0.3);
  let share = b.y * U.info.y * smoothstep(0.0, 0.05, life) * pow(1.0 - life, 1.6) * smoothstep(0.4, 2.0, z) * (0.7 + 0.6 * s2.z);
  o.color = vec4f(dust * light * share, share);
  return o;
}
// Over the image by its share, its alpha kept.
@fragment fn fs(i: Out) -> @location(0) vec4f {
  let r = dot(i.uv, i.uv);
  if (r >= 1.0) { discard; }
  let k = 1.0 - r; let soft = k * k * (3.0 - 2.0 * k);
  return i.color * soft;
}