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
struct Precip { box: vec4f, kind: vec4f };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> U: Precip;
@group(0) @binding(2) var fine: texture_3d<f32>;
@group(0) @binding(3) var coarse: texture_3d<f32>;
@group(0) @binding(4) var lin: sampler;
struct Drop { @builtin(position) position: vec4f, @location(0) uv: vec2f, @location(1) alpha: f32, @location(2) dist: f32 };
fn hash(n: u32) -> vec3f {
  var h = n * 2654435761u; h = (h ^ (h >> 15u)) * 2246822519u; let a = h;
  h = (h ^ (h >> 13u)) * 3266489917u; let b = h;
  h = (h ^ (h >> 16u)) * 668265263u;
  return vec3f(f32(a >> 16u), f32(b >> 16u), f32(h >> 16u)) / 65535.0;
}
// The sky a grid sees at p (its window: -1 outside, as the view's gridAt without the cubic read).
fn gridSky(t: texture_3d<f32>, p: vec3f, lo: vec4f, info: vec4f, wrap: vec4f) -> f32 {
  let q = (vec3f(P.treeEye.xyz) + P.treeEyeFrac.xyz + (p - P.eye.xyz) * 100.0) / info.w; let rel = q - lo.xyz;
  if (min(min(rel.x, rel.y), min(rel.z, min(min(info.x - rel.x, info.y - rel.y), info.z - rel.z))) < 2.0) { return -1.0; }
  return textureSampleLevel(t, lin, (q + wrap.xyz) / info.xyz, 0.0).r;
}
fn open(p: vec3f) -> f32 {
  if (P.skyGridLo.w <= 0.0) { return 1.0; }
  let a = gridSky(fine, p, P.skyGridLo, P.skyGridInfo, P.skyGridWrap);
  if (a >= 0.0) { return smoothstep(0.2, 0.5, a); }
  let b = gridSky(coarse, p, P.coarseLo, P.coarseInfo, P.coarseWrap);
  return select(1.0, smoothstep(0.2, 0.5, b), b >= 0.0);
}
fn project(p: vec3f) -> vec3f {
  let v = p - P.eye.xyz; let z = max(dot(v, P.forward.xyz), 0.05); let aspect = P.resolution.x / P.resolution.y;
  return vec3f(dot(v, P.right.xyz) / (P.fov * aspect * z), dot(v, P.up.xyz) / (P.fov * z), min(P.depthFar * (z - P.depthNear) / ((P.depthFar - P.depthNear) * z), 0.99999));
}
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> Drop {
  let c = array<vec2f, 6>(vec2f(-1.0, 0.0), vec2f(1.0, 0.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0))[i];
  let s = hash(n); let snow = U.kind.x > 0.5; let R = U.box.x; let H = U.box.y; let L = vec3f(2.0 * R, H, 2.0 * R);
  let wind = P.wind.xy;
  // (the speed of each: rain 7 to 10 m/s, snow 0.8 to 1.6 m/s, swaying; the wind carries snow nearly at its speed)
  let fall = select(7.0 + 3.0 * s.y, 0.8 + 0.8 * s.x, snow);
  let carried = select(wind * 0.9, wind * 0.7, snow);
  let vel = vec3f(carried.x, -fall, carried.y);
  // (session 70: each its own time, U.box.z (wrapped every 1 000 s) moved by its own share: it wraps at its own moment, faded there; all
  // of them moved at once every 16.7 min)
  let t = fract(U.box.z / 1000.0 + fract(s.x * 7.31 + s.z * 3.17)) * 1000.0;
  var place = s * L + vel * t;
  if (snow) { place += vec3f(sin(t * 0.9 + s.z * 40.0), 0.0, cos(t * 0.7 + s.x * 40.0)) * 0.35; }
  let rel = fract((place - P.eye.xyz) / L) * L - L * 0.5;
  let p = P.eye.xyz + rel;
  let d = length(rel);
  var o: Drop;
  // (faded toward the box's sides, so that no wrap is seen, and close to the eye)
  // (and none about to pass the eye's plane: one end of its streak behind it, a line across the whole image)
  let share = (1.0 - smoothstep(R * 0.7, R, d)) * smoothstep(1.2, 3.5, d) * smoothstep(0.6, 1.6, dot(rel, P.forward.xyz)) * open(p) * smoothstep(0.0, 0.6, t) * (1.0 - smoothstep(999.4, 1000.0, t));
  // (U.box.w: how much of a downpour the rain is drawn as, session 44, not the oracle's: brighter, longer and wider streaks)
  let heavy = U.box.w;
  o.alpha = share * U.kind.y * (1.0 + 0.6 * heavy);
  o.dist = d;
  if (share <= 0.0) { o.position = vec4f(2.0, 2.0, 2.0, 1.0); o.uv = vec2f(0.0); return o; }
  // (a streak of its way in 1/30 s for rain; round flake or wind-swept blizzard streak for snow)
  let dir = select(vel * (0.033 * (1.0 + 0.8 * heavy)), vec3f(0.0, 0.024 + 0.016 * heavy, 0.0) + vel * (0.010 * heavy), snow);
  let a = project(p); let b = project(p + dir);
  var scr = (b.xy - a.xy) * P.resolution; let len = max(length(scr), 1e-3);
  let side = vec2f(-scr.y, scr.x) / len;
  let wide = select(0.008, 0.016 + 0.012 * heavy, snow) * P.resolution.y / (2.0 * P.fov * max(dot(rel, P.forward.xyz), 0.1));
  let at = mix(a, b, c.y);
  o.position = vec4f(at.xy + side * c.x * clamp(wide * (1.0 + 0.4 * heavy), select(0.8, 1.35, snow), select(3.0 + heavy, 4.8 + 1.5 * heavy, snow)) * 2.0 / P.resolution, at.z, 1.0);
  o.uv = c;
  return o;
}
@fragment fn fs(i: Drop) -> @location(0) vec4f {
  // (a streak along its way; a flake round)
  var across = 1.0 - i.uv.x * i.uv.x;
  if (U.kind.x > 0.5) { let r = vec2f(i.uv.x, i.uv.y * 2.0 - 1.0); across = max(0.0, 1.0 - dot(r, r)); }
  let light = P.skyLight.xyz * U.kind.z + P.sunColor.xyz * max(P.sunDir.y, 0.0) * U.kind.w;
  let a = i.alpha * across;
  if (a < 0.02) { discard; }
  // (the blend on the colour alone below; alpha: a negative distance, as a grain: small and moving, the TAA takes it as it is, a history would
  // leave nothing of it)
  return vec4f(light * a, -max(i.dist, 0.1));
}