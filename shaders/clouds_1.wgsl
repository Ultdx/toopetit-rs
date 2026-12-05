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
struct Cloud { size: vec4f, camera: vec4f, sea: vec4f };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var sceneDepth: texture_depth_2d;
@group(0) @binding(2) var cloudMap: texture_2d<f32>;
@group(0) @binding(3) var billows: texture_3d<f32>;
@group(0) @binding(4) var tile: sampler;
@group(0) @binding(5) var cloudOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<uniform> C: Cloud;
@group(0) @binding(7) var last: texture_2d<f32>;
@group(0) @binding(8) var curtainOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var curtainLast: texture_2d<f32>;
// (the last frames read clamped: through the repeating one the maps need, a read at an edge took the opposite edge's: the blue sky in dashes, lines as the camera turned)
@group(0) @binding(10) var edge: sampler;
// The flashes kept apart (session 44, P.rainbow.z 1; not the oracle's): the layers and curtains marched without the flashes' light, into their
// histories, and with them what the light of a flash this frame makes of them (`clouds_2.wgsl` lays it): x the layer's share seen through the
// far fog, y the same times its distance (km), z its light given back for a grey unit of the sky's light, w the curtains' share times their
// distance (km); its history beside it. A flash of 0.45 s marched into a history of 0.9, half the texels a frame, lit the clouds over a second
// and left squares behind it. The curtains lit by this frame's flash for the passes that lay them, here and over the water.
@group(0) @binding(11) var flashOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var flashLast: texture_2d<f32>;
@group(0) @binding(13) var curtainLitOut: texture_storage_2d<rgba16float, write>;
// (what the flashes add to the sky's light for each unit of P.rainbow.y, weather_frame::FLASH_SKY)
const FLASH_SKY = vec3f(0.9, 0.95, 1.2);
// The sky's light the clouds are marched with: without the flashes' when they are kept apart.
var<private> skyLit: vec3f;
// (the curtains' share times their distance, km, summed by curtains())
var<private> veilAt: f32;
// A history read by a Catmull-Rom of five reads, as the TAA's: read bilinearly at each frame of a turn, it blurred the clouds as long as the camera moved.
// (`worst`: the highest alpha of its reads, 2 where one is a texel without sky: such a history is not taken, session 71; mixed in, up to ~57 %
// of it was black, the shape of what stood there darker in the clouds)
var<private> worst: f32;
fn historyAt(t: texture_2d<f32>, q: vec2f) -> vec4f {
  let n = vec2f(textureDimensions(t)); let at = q * n - 0.5; let c = floor(at); let f = at - c;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f); let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2; let p0 = (c - 0.5) / n; let p12 = (c + 0.5 + w2 / w12) / n; let p3 = (c + 2.5) / n;
  let a = textureSampleLevel(t, edge, vec2f(p12.x, p0.y), 0.0); let b = textureSampleLevel(t, edge, vec2f(p0.x, p12.y), 0.0); let m = textureSampleLevel(t, edge, p12, 0.0);
  let d = textureSampleLevel(t, edge, vec2f(p3.x, p12.y), 0.0); let e = textureSampleLevel(t, edge, vec2f(p12.x, p3.y), 0.0);
  worst = max(max(max(a.a, b.a), max(m.a, d.a)), e.a);
  let v = a * w12.x * w0.y + b * w0.x * w12.y + m * w12.x * w12.y + d * w3.x * w12.y + e * w12.x * w3.y;
  return v / (w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y);
}
fn ign(q: vec2f) -> f32 { return fract(52.9829189 * fract(dot(q, vec2f(0.06711056, 0.00583715)))); }
// (P.cloudShape: bottom, thickness, cells per metre, density; P.cloudTower: tower top, anvil, detail per metre, erosion)
// The billows at p, perM per metre, no finer than foot metres (their mips: finer, they alias into a confusion of specks), from 0 to about 1.
fn billowAt(p: vec3f, perM: f32, drift: vec2f, foot: f32, least: f32) -> f32 {
  let lod = clamp(log2(max(foot * perM * 64.0 / C.camera.y, 1.0)), least, 5.0);
  return smoothstep(0.12, 0.72, textureSampleLevel(billows, tile, vec3f(p.x * perM + drift.x, p.y * perM * 1.2, p.z * perM + drift.y), lod).r);
}
// The gust front: the shelf cloud along a front's line, the roll of cold air under the storm's edge. u: metres behind its leading edge (bowed out ahead at a cell's core,
// wandering with the field). Under it, hanging P.frontCell.z under the clouds' bottom a little behind its nose, rising back to their bottom further behind (the whale's mouth);
// over it, its top climbing back to the deck in P.frontCell.w steps: the stacked plates seen from ahead.
fn shelfEdge(q: vec2f) -> f32 { return frontLine(q) + P.frontAt.w * (0.35 + 0.45 * frontCellAt(q)); }
fn shelfUnder(u: f32) -> f32 {
  let A = P.frontAt.w; let drop = P.frontCell.z;
  return -drop * mix(0.35, 1.0, smoothstep(0.0, 0.35 * A, u)) * (1.0 - smoothstep(0.5 * A, 1.8 * A, u));
}
// x: how much of it at (u, h over the clouds' bottom), y: its own shade, 0 under it to 1 on its top.
fn shelfAt(u: f32, h: f32) -> vec2f {
  let A = P.frontAt.w; let T = P.cloudShape.y; let drop = P.frontCell.z;
  if (u <= 0.0 || h < -drop) { return vec2f(0.0); }
  let under = shelfUnder(u);
  let s = clamp(u / (1.4 * A), 0.0, 1.0) * max(P.frontCell.w, 1.0);
  let stair = (floor(s) + smoothstep(0.25, 0.75, fract(s))) / max(P.frontCell.w, 1.0);
  let top = -drop * 0.35 + (T * 0.5 + drop * 0.35) * pow(stair, 0.7);
  let soft = max(drop * 0.1, 30.0);
  return vec2f(smoothstep(under, under + soft, h) * (1.0 - smoothstep(top - soft, top, h)) * smoothstep(0.0, 0.05 * A, u), clamp((h - under) / max(top - under, 1.0), 0.0, 1.0));
}
// The big tower of q's place: x, y where it stands from q (across a front and behind its line, or on a grid), z its radius, w its height's share of the tropopause (0: no tower
// in this place). P.towers: the largest radius, the places' spacing, the share of them that hold one, the draw. Along a front a single row, behind its shelf; without one a grid fixed on the ground.
fn towerRandom(c: vec2f, s: f32) -> f32 { return fract(sin(dot(c, vec2f(12.9898 + s, 78.233 - s)) + P.towers.w) * 43758.5453); }
fn towerAt(q: vec2f) -> vec4f {
  let S = P.towers.y;
  if (P.front.w > 0.0) {
    let along = dot(vec2f(-P.front.y, P.front.x), q);
    if (P.frontShape.y > 0.0 && abs(along - P.frontShape.x) > P.frontShape.y) { return vec4f(0.0); }
    let c = vec2f(floor(along / S), 0.0);
    if (towerRandom(c, 3.0) > P.towers.z) { return vec4f(0.0); }
    let R = P.towers.x * (0.55 + 0.45 * towerRandom(c, 0.0));
    return vec4f(along - (c.x + 0.5 + (towerRandom(c, 1.0) - 0.5) * 0.5) * S, frontLine(q) - (P.frontAt.w + R * (1.3 + 1.5 * towerRandom(c, 2.0))), R, 0.55 + 0.45 * towerRandom(c, 4.0));
  }
  let c = floor(q / S);
  if (towerRandom(c, 3.0) > P.towers.z) { return vec4f(0.0); }
  let R = P.towers.x * (0.55 + 0.45 * towerRandom(c, 0.0));
  return vec4f(q - (c + 0.5 + (vec2f(towerRandom(c, 1.0), towerRandom(c, 2.0)) - 0.5) * 0.5) * S, R, 0.55 + 0.45 * towerRandom(c, 4.0));
}
// Density at p; foot: the metres between two samples there. level 0: the masses alone, never 0 where the finer levels are not (the walk through the air, the far
// light); 1: cut by the large billows, the rounded masses (the near light); 2: their edges eaten by the small ones (the view).
fn density(p: vec3f, foot: f32, level: i32) -> f32 {
  let w = cloudFront(p.xz); let storm = max(P.clouds.z, P.frontTo.y * w);
  let lod = clamp(log2(max(foot * 8.0 * P.cloudShape.z, 1.0)), 0.0, 6.0);
  // (a storm's towers lean along its way, the more the higher: P.frontExtra.z at their top)
  let lean = P.front.xy * (P.frontExtra.z * storm * clamp((p.y - P.cloudShape.x) / max(P.cloudTower.x, P.cloudShape.y), 0.0, 1.0));
  let m = textureSampleLevel(cloudMap, tile, ((p.xz - lean) * P.cloudShape.z + P.cloudDrift.xy) / 64.0, lod);
  let e = cloudEdge(mix(P.clouds.x, P.frontTo.x, w)); let raw = m.r - e + (m.b - 0.5) * 0.06;
  let c = clamp(raw / 0.24, 0.0, 1.0);
  let h = p.y - P.cloudShape.x; let T = P.cloudShape.y; let high = max(P.cloudTower.x, T);
  // The masses: each column's top from the field, a flat bottom (a storm's hangs in lobes), rounded toward the top: a dome, no column cut flat.
  let bottom = T * (m.b - 0.5) * (0.06 + 0.3 * storm);
  let top = T * (0.3 + 0.7 * clamp(raw / 0.5, 0.0, 1.0)) * select(1.0, 1.15, level == 0);
  var cover = 0.0;
  if (c > 0.0 && h > bottom && h < top) {
    let f = (h - bottom) / (top - bottom);
    cover = c * smoothstep(0.0, 0.05, f) * (1.0 - smoothstep(0.35, 1.0, f));
  }
  // Under a front that closes the sky (it brings clouds of 0.7 or more), a deck without a gap once well under it: in the billows' hollows and between the columns, the blue
  // sky showed through the dark in holes.
  var deck = smoothstep(0.01, 0.2, w) * smoothstep(0.7, 1.0, P.frontTo.x);
  // (from a little ahead of the shelf: starting kilometres ahead of it, its lit face was a white band over the shelf; from the shelf itself, the holes of the low layer ahead of it showed the bright towers in dots)
  if (deck > 0.0 && P.frontAt.w > 0.0) { deck *= smoothstep(-2.0 * P.frontAt.w, -0.6 * P.frontAt.w, shelfEdge(p.xz)); }
  if (deck > 0.0) { deck *= smoothstep(0.0, 0.05 * T, h - bottom) * (1.0 - smoothstep(0.4 * T, 0.75 * T, h)); cover = max(cover, deck); }
  // A storm's big towers, placed one by one (towerAt): each column's top a dome over its centre, up to the tropopause, its sides bulging at every height; never a bar on a field:
  // pillars, cliffs, and a whole row of them along the storm.
  let up = clamp(h / high, 0.0, 1.0);
  var tower = 0.0;
  let strength = max(storm, P.frontTo.y * P.front.w);
  if (strength > 0.0 && P.towers.y > 0.0 && P.towers.x > 0.0) {
    // (leaning along its way, the more the higher: P.frontExtra.z at its top)
    let at = towerAt(p.xz - P.front.xy * (P.frontExtra.z * strength * up));
    if (at.w > 0.0) {
      // (level 0 by the most they bulge: never 0 where the finer levels are not)
      var bulge = 0.12;
      if (level > 0 && h > 0.0) { bulge = (billowAt(p, P.cloudTower.z * 0.1, P.cloudDrift.xy * 0.03125, foot, 1.0) - 0.5) * 0.24; }
      let r = length(at.xy) / at.z + (m.g - 0.5) * 0.3 - bulge;
      if (r < 1.0) {
        // (a full body up to a rounded head: a half sphere under its anvil made a mushroom's stem)
        let edge = max(r, 0.0);
        let towerTop = high * sqrt(1.0 - edge * edge * edge) * at.w;
        if (h > bottom && h < towerTop) { tower = strength * (1.0 - smoothstep(0.82, 1.0, h / towerTop)); cover = max(cover, tower * smoothstep(0.0, 0.04 * T, h - bottom)); }
      }
      // Its anvil: at its top, stopped by the tropopause, the head spreads, wider toward the top, and ahead of the storm on the high wind (P.frontTint.w m); flat on top, thick
      // over its tower, thinning out toward its edge; a plate of one thickness hung in the air as a slab. Within its place on the grid: no edge cut straight. Only for a tower that
      // reaches it: a younger one stands without.
      if (P.cloudTower.y > 0.0 && up > 0.6 && at.w > 0.75) {
        let spread = smoothstep(0.62, 0.92, up);
        let ax = min(at.z * 1.5, 0.25 * P.towers.y);
        // (each its own reach: the same anvil on every tower gave them away)
        let reach = select(0.0, P.frontTint.w * mix(0.4, 1.3, fract(at.w * 17.0)), P.front.w > 0.0);
        let ra = length(vec2f(at.x / ax, (at.y + reach * 0.5) / max(at.z * 1.3 + reach * 0.5, ax * 0.5))) / mix(0.6, 1.0, spread) + (m.g - 0.5) * 0.3 + (m.b - 0.5) * 0.1;
        let k = clamp((1.0 - ra) * 1.5, 0.0, 1.0);
        if (k > 0.0) { let lo = mix(0.97, 0.62, k); cover = max(cover, smoothstep(lo, lo + 0.03, up) * (1.0 - smoothstep(0.95, 0.985, up)) * strength * min(P.cloudTower.y, 1.0) * smoothstep(0.75, 0.85, at.w)); }
      }
    }
  }
  var d = cover;
  var big = 0.5;
  if (level > 0 && cover > 0.0) {
    // (no finer than two mips: the finest of the large billows, between their cells, were rows of little holes where the cover is thin, the sky in dots)
    big = billowAt(p, P.cloudTower.z * 0.2, P.cloudDrift.xy * 0.078125, foot, 2.0);
    // (an anvil is smoother, its ice spread by the high wind; flat, a smooth plate unlike the clouds around it)
    big = mix(big, 0.45 + 0.5 * big, smoothstep(0.55, 0.72, up));
    // (thin: only the billows' heads stand out of it, puffs; thick: all of it, a little less dense in their hollows)
    // (under a front, none cut through: the low layer ahead of its shelf was full of small holes, the bright towers behind them in dots on its dark)
    let keep = min(cover * 1.45 + smoothstep(0.0, 0.2, w), 1.0);
    d = clamp((max(big, 0.35) - (1.0 - keep)) / max(keep, 0.05), 0.0, 1.0) * cover;
    // (no faint veil around them: a ray through it took a little of it or none, the sky in specks of blue through a white cloud)
    d *= smoothstep(0.03, 0.14, d);
  }
  // (the deck itself is never cut by them: a thin one in billows was full of holes; it thins out softly toward its edge)
  d = max(d, deck * 0.6) * (1.0 + 2.0 * tower);
  // (the shelf at the front's edge, ahead of the rain; P.frontAt.w its size in m; its edge wanders along the front, never a straight line)
  if (w > 0.0 && P.frontAt.w > 0.0 && P.frontTo.y > 0.0 && h < T * 0.6) {
    let u = shelfEdge(p.xz) + (m.g - 0.5) * P.frontAt.w * 0.25 + (m.b - 0.5) * P.frontAt.w * 0.2;
    let s = shelfAt(u, h).x;
    // (solid, soft only at its edge: thresholded by the billows, only spots of its light flank stood out of the dark, dots)
    if (s > 0.0) { d = max(d, s * 2.0 * select(0.5 + big, 1.5, level == 0)); }
  }
  if (d <= 0.0 || level < 2) { return d; }
  // (the small billows thin the edges of the masses, never inside them, and never down to nothing where the cover is thin: taken away, only their heads stayed, a stipple
  // of dots on the sky)
  let n = billowAt(p, P.cloudTower.z, P.cloudDrift.xy * 0.375, foot, 0.0);
  return d * max(1.0 - (1.0 - n) * P.cloudTower.w * 1.2 * (1.0 - clamp(max(d, cover), 0.0, 1.0)), 0.0);
}
// A curtain of rain or snow seen along rd up to limit m (phase 32.3): under the clouds' bottom, where they are thick and it falls there, its
// columns slanted by the wind, streaked by the billows stretched along the height. Over the terrain too: the plain seen through it from a mountain.
fn curtains(rd: vec3f, limit: f32, jit: f32) -> vec4f {
  let base = P.cloudShape.x; var t0 = 0.0; var t1 = min(limit, P.cirrus.z * 0.7);
  if (P.eye.y > base) { if (rd.y >= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); } t0 = (base - P.eye.y) / rd.y; }
  else if (rd.y > 0.0) { t1 = min(t1, (base - P.eye.y) / rd.y); }
  if (t1 <= t0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  var sum = vec3f(0.0); var T = 1.0;
  let span = t1 - t0; let n = 16; let speed = 8.0;
  let tall = P.cloudTower.z * 0.3;
  for (var i = 0; i < n; i++) {
    let f0 = f32(i) / f32(n); let f1 = f32(i + 1) / f32(n); let a0 = f0 * f0; let a1 = f1 * f1; let ds = (a1 - a0) * span;
    let along = t0 + span * mix(a0, a1, jit);
    let p = P.eye.xyz + rd * along;
    // (slanted by the wind: the place it left the clouds)
    let on = p.xz - P.wind.xy * ((base - p.y) / speed);
    // A front's rain: a wall behind its line, a clean edge, not a fade over its whole width.
    var w = 0.0; var fill = 1.0; var cell = 1.0; var shaft = 0.0;
    let m = textureSampleLevel(cloudMap, tile, (on * P.cloudShape.z + P.cloudDrift.xy) / 64.0, 3.0);
    if (P.front.w > 0.0) {
      // (what lies behind the shelf, seen over its lip, is hidden by it: the rain was drawn over the shelf in front of it)
      if (P.frontAt.w > 0.0 && P.frontCell.z > 0.0) { let u = shelfEdge(p.xz); if (u > 0.0 && p.y - base > shelfUnder(u)) { break; } }
      let d = frontLine(on);
      // (its rain grows behind its line, weather.ts: frontFall; from its cells' cores, a good deal less between two: rain in shafts, the far side seen between them)
      if (P.frontRain.x > 0.0) { fill = mix(P.frontRain.y, 1.0, clamp(d / P.frontRain.x, 0.0, 1.0)); }
      cell = frontCellAt(on);
      fill *= mix(P.frontCell.y, 1.0, cell);
      // (a wide edge, wandering: over a quarter of the shelf and straight, it was a thin line drawn on the sky)
      let e = d + (m.r - 0.5) * P.frontAt.w * 0.5;
      w = smoothstep(P.frontAt.w * 0.1, P.frontAt.w * 0.6, e) * (1.0 - smoothstep(P.frontAt.y, P.frontAt.y + P.frontAt.z * 0.25, d)) * P.front.w;
      if (P.frontShape.y > 0.0) { w *= 1.0 - smoothstep(P.frontShape.y - P.frontShape.z, P.frontShape.y, abs(dot(vec2f(-P.front.y, P.front.x), on) - P.frontShape.x)); }
    }
    let rain = mix(P.precipSky.x, P.frontTo.z * fill, w); let snow = mix(P.precipSky.y, P.frontTo.w * fill, w); let amount = max(rain, snow);
    if (amount <= 0.0) { continue; }
    let raw = m.r - cloudEdge(mix(P.clouds.x, P.frontTo.x, w));
    // (its colour dark from its very edge: a ray along a fold of the front stays long in the edge, where a colour following w drew a line of light)
    let storm = max(P.clouds.z, P.frontTo.y * min(w * 5.0, 1.0));
    // (a front's wall has no hole: thin gaps of the cover drew bands of light in it)
    let mask = max(smoothstep(-0.02, 0.1, raw), w);
    if (mask <= 0.0) { continue; }
    // (the sheet's own relief, faint and broad: rain is no column of light. Its folds fall and drift, whole turns of their texture over the clock's 1000 s: hardly seen, a
    // curtain is not painted on the sky)
    let streak = P.frontRain.z * 2.0 * (textureSampleLevel(billows, tile, vec3f(on.x * tall + fract(P.precipSky.w * 0.003), p.y * tall * 0.2 + fract(P.precipSky.w * 0.002), on.y * tall), 1.0).r - 0.45);
    let sheet = streak + 0.3 * P.frontRain.z * 2.0 * (textureSampleLevel(billows, tile, vec3f(on.x * tall * 2.3 - fract(P.precipSky.w * 0.007), p.y * tall * 0.5 + fract(P.precipSky.w * 0.005), on.y * tall * 2.3), 1.0).r - 0.45);
    // (and in shafts, kilometres wide: a ray crosses tens of km of rain, what shows is the first of it)
    if (w > 0.0) { shaft = (textureSampleLevel(billows, tile, vec3f(on.x * tall * 0.25, 0.37, on.y * tall * 0.25), 2.0).r - 0.5) * w; }
    let sigma = pow(amount, 2.2) * P.precipSky.z * mask * (1.0 + sheet) * (1.0 + 1.8 * shaft);
    let a = 1.0 - exp(-sigma * ds);
    // (its colour: the light under the clouds, dark under a storm; snow lighter; a flash lights it)
    let share = snow / max(amount, 1e-3);
    // (and its sheets: darker high up, a little lighter toward the ground, its folds)
    let low = clamp(p.y / base, 0.0, 1.0);
    var lit = (skyLit * 0.62 + P.sunColor.xyz * max(P.sunDir.y, 0.0) * 0.05 * P.daylight) * mix(1.0 - 0.72 * storm, 1.5, share) * mix(1.5, 0.7, low * low) * (1.0 + sheet) * mix(vec3f(1.0), P.frontTint.xyz, storm) * (1.0 - 1.4 * shaft) * mix(1.7, 0.8, cell);
    if (P.flash.w > 0.0 && P.rainbow.z < 0.5) { lit += P.flashColor.xyz * P.flash.w * 0.3 * exp(-length(p - P.flash.xyz) / P.flashColor.w); }
    veilAt += T * a * along * 0.001;
    sum += T * a * lit; T *= 1.0 - a;
  }
  return vec4f(sum, T);
}
// The curtains v lit by this frame's flashes (kept apart): the sky's light they add, in the share of what the curtains show (their light is the
// sky's and the sun's times their own colours: exact), and the flash's glow at their distance, `at` the share times it (km) along rd.
fn curtainLit(v: vec4f, at: f32, rd: vec3f) -> vec4f {
  var c = v.rgb;
  if (P.rainbow.y > 0.0) {
    let base = skyLit * 0.62 + P.sunColor.xyz * max(P.sunDir.y, 0.0) * 0.05 * P.daylight;
    c += v.rgb * FLASH_SKY * (P.rainbow.y * 0.62) / max(base, vec3f(1e-4));
  }
  let seen = 1.0 - v.a;
  if (P.flash.w > 0.0 && seen > 1e-4) {
    let p = P.eye.xyz + rd * (at / seen * 1000.0);
    c += P.flashColor.xyz * (P.flash.w * 0.3 * seen * exp(-length(p - P.flash.xyz) / P.flashColor.w));
  }
  return vec4f(c, v.a);
}
@compute @workgroup_size(8, 8) fn march(@builtin(global_invocation_id) id: vec3u) {
  let h = vec2i(id.xy); let size = C.size.xy;
  if (any(vec2f(h) >= size)) { return; }
  let full = vec2i(textureDimensions(sceneDepth)) - 1; let s = vec2f(full + 1) / size;
  // (only where this texel shows sky)
  let lo = vec2i(vec2f(h) * s); let hi = min(vec2i((vec2f(h) + 1.0) * s), full);
  // (and two texels around it: the image reads them through a filter of its own five reads; left empty next to the sky, the terrain's edge took a line of the sky without its clouds, bright under a storm)
  let far0 = max(vec2i((vec2f(h) - 2.0) * s), vec2i(0)); let far1 = min(vec2i((vec2f(h) + 3.0) * s), full);
  let sky = max(max(max(textureLoad(sceneDepth, far0, 0), textureLoad(sceneDepth, vec2i(far1.x, far0.y), 0)), max(textureLoad(sceneDepth, vec2i(far0.x, far1.y), 0), textureLoad(sceneDepth, far1, 0))), max(max(textureLoad(sceneDepth, lo, 0), textureLoad(sceneDepth, vec2i(hi.x, lo.y), 0)), max(textureLoad(sceneDepth, vec2i(lo.x, hi.y), 0), textureLoad(sceneDepth, hi, 0))));
  let at = (vec2f(h) + 0.5) / size;
  let s2 = (vec2f(at.x, 1.0 - at.y) * 2.0 - 1.0) * vec2f(P.resolution.x / P.resolution.y, 1.0);
  let rd = normalize(P.forward.xyz + P.fov * (s2.x * P.right.xyz + s2.y * P.up.xyz));
  // Where this direction was in the last frame: its history; the texels of the other half of the checkerboard take it and stop there.
  let z0 = dot(rd, P.prevForward.xyz);
  let u0 = vec2f(dot(rd, P.prevRight.xyz) / max(z0, 1e-4) / (P.fov * P.resolution.x / P.resolution.y), dot(rd, P.prevUp.xyz) / max(z0, 1e-4) / P.fov) * 0.5 + 0.5;
  let q0 = vec2f(u0.x, 1.0 - u0.y);
  // (and not at its very edge: a texel read there is half what stands beyond the image)
  let margin = 1.5 / size;
  let known = z0 > 0.0 && C.camera.x > 0.0 && all(q0 >= margin) && all(q0 <= vec2f(1.0) - margin);
  // (by tiles of a workgroup: a pixel in two, the GPU's waves mix both and it costs nearly as much, 1.75 to 1.60 ms)
  let rest = known && C.camera.w >= 0.0 && f32(((h.x >> 3u) + (h.y >> 3u)) & 1) != C.camera.w;
  // (the flashes kept apart: their light out of what is marched, flashOut beside it)
  let apart = P.rainbow.z > 0.5;
  skyLit = P.skyLight.xyz - select(vec3f(0.0), FLASH_SKY * P.rainbow.y, apart);
  // The curtains, over everything up to what the texel shows.
  var veil = vec4f(0.0, 0.0, 0.0, 1.0); var veilFar = 0.0;
  if (rest) { veil = textureSampleLevel(curtainLast, edge, q0, 0.0); if (apart) { veilFar = textureSampleLevel(flashLast, edge, q0, 0.0).w; } }
  else if (max(P.precipSky.x, P.precipSky.y) + max(P.frontTo.z, P.frontTo.w) * P.front.w > 0.0 && P.precipSky.z > 0.0) {
    let centre = textureLoad(sceneDepth, min((lo + hi) / 2, full), 0);
    let z = P.depthFar * P.depthNear / (P.depthFar - centre * (P.depthFar - P.depthNear));
    var limit = select(z / max(dot(rd, P.forward.xyz), 1e-3), 1e7, centre >= 1.0 || z < 30.0);
    // (a ray that goes under the sea before what it meets sees the sea's surface there, drawn after this pass: its curtains end at it, C.sea (x its
    // level, y 1 with a sea), session 94; the floor under it, or the sky past the floor, gave the sea the curtains of hundreds of metres more)
    if (C.sea.y > 0.0 && rd.y < 0.0 && P.eye.y > C.sea.x) { limit = min(limit, (P.eye.y - C.sea.x) / -rd.y); }
    veilAt = 0.0;
    veil = curtains(rd, limit, ign(vec2f(h) + 37.0 + P.jitter.z * 5.588238));
    veilFar = veilAt;
    if (known) {
      veil = mix(veil, textureSampleLevel(curtainLast, edge, q0, 0.0), C.camera.x);
      if (apart) { veilFar = mix(veilFar, textureSampleLevel(flashLast, edge, q0, 0.0).w, C.camera.x); }
    }
  }
  textureStore(curtainOut, h, veil);
  if (apart) { textureStore(curtainLitOut, h, curtainLit(veil, veilFar, rd)); }
  // (no sky here: nothing known of the clouds, 2 in alpha. Read as « no cloud », a hill's edge going by left the clear sky behind it in the storm, a blue trail)
  if (sky < 1.0) {
    textureStore(cloudOut, h, vec4f(0.0, 0.0, 0.0, 2.0));
    if (apart) { textureStore(flashOut, h, vec4f(0.0, 0.0, 0.0, veilFar)); }
    return;
  }
  var past = vec4f(0.0); var usable = known; var pastFlash = vec3f(0.0);
  if (known) { past = max(historyAt(last, q0), vec4f(0.0)); usable = worst < 1.15; }
  if (known && apart) { pastFlash = max(textureSampleLevel(flashLast, edge, q0, 0.0).xyz, vec3f(0.0)); }
  if (rest && usable) {
    textureStore(cloudOut, h, past);
    if (apart) { textureStore(flashOut, h, vec4f(pastFlash, veilFar)); }
    return;
  }
  var sum = vec3f(0.0); var T = 1.0; var high = vec4f(0.0, 0.0, 0.0, 1.0);
  // (the flashes kept apart: the layer's share seen through the far fog, the same times its distance (km), its light for a grey unit of the
  // sky's: flashOut's x, y and z)
  var glow = vec3f(0.0);
  // The high layer first, far behind: one read.
  if (P.clouds.y > 0.0 && rd.y > 0.0) {
    let den = rd.y + 0.08;
    let q = (P.eye.xz + rd.xz / den * (P.cirrus.x - P.eye.y)) * P.cirrus.y * vec2f(1.0, 0.3) + P.cloudDrift.zw;
    let e = cloudEdge(P.clouds.y); let m = textureSampleLevel(cloudMap, tile, q / 64.0, 0.0);
    let a = smoothstep(e, e + 0.3, m.r * 0.8 + m.b * 0.2) * 0.6 * smoothstep(0.01, 0.16, rd.y);
    high = vec4f((skyLit * 1.2 + P.sunColor.xyz * 0.25) * a, 1.0 - a);
  }
  // Through the layer, up to the towers' top when a front holds.
  let top = P.cloudShape.x + select(P.cloudShape.y, max(P.cloudTower.x, P.cloudShape.y), P.front.w > 0.0 || P.clouds.z > 0.0);
  let dy = select(rd.y, 1e-4, abs(rd.y) < 1e-4);
  let a0 = (P.cloudShape.x - P.eye.y) / dy; let a1 = (top - P.eye.y) / dy;
  var t0 = max(min(a0, a1), 0.0); var t1 = min(max(a0, a1), P.cirrus.z);
  if (P.eye.y > top && rd.y >= 0.0) { t1 = -1.0; }
  if (t1 > t0 && P.clouds.x + P.front.w > 0.0) {
    // In two gaits: long steps through the air, growing with the distance (a pixel covers more there), and on meeting a cloud one step back and
    // steps three times finer through it. Evenly spaced steps drew rings on the far towers.
    let n = i32(C.size.z); let span = t1;
    var t = t0 + clamp(t0 * 0.05 + 150.0, 150.0, 3000.0) * ign(vec2f(h) + P.jitter.z * 5.588238);
    let mu = dot(rd, P.sunDir.xyz); let g = 0.55;
    let phase = mix(0.25, (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * mu, 1.5) * 0.25, 0.7);
    let sigma = P.cloudShape.w;
    let flash = P.flash.w > 0.0 && !apart;
    var inside = false; var miss = 0; var left = -1e9;
    for (var i = 0; i < n && t < span; i++) {
      let coarse = clamp(t * 0.05 + 150.0, 150.0, 3000.0);
      let p = P.eye.xyz + rd * t;
      if (!inside) {
        // (one step back, and part of a fine one by the pixel: from the same place at each ray, the fine steps drew layers across a flat mass)
        // (at the level of the rounded masses: at the first level a thin cover with nothing in it stopped every ray, each stop a few steps of its budget; rays out of steps
        // short of a tower ended it in a flat cut)
        if (density(p, coarse, 1) > 0.001) {
          inside = true; miss = 0;
          // (no step back just after leaving: seen at this step's coarse level but empty at the finer one, a thin cover held the ray there, back and forth until its steps
          // were spent, short of what stood behind: the holes in a storm's sky, the rows of dots)
          if (t - left > coarse * 2.0) { t = max(t - coarse * (0.7 + 0.33 * ign(vec2f(h) + 11.0 + P.jitter.z * 3.14159)), t0); }
        }
        else { t += coarse; }
        continue;
      }
      let ds = coarse / 3.0;
      // (the far end fades out: no line where the rays stop)
      let d = density(p, ds, 2) * (1.0 - smoothstep(0.4, 1.0, t / P.cirrus.z));
      if (d > 0.001) {
        miss = 0;
        // Toward the sun, a few samples further and further: the first ones through the rounded masses, what makes each of them shade itself. Their step follows the
        // view's: a billow seen from afar is lit as a whole.
        var od = 0.0; var stride = max(ds * 0.6, 70.0); var near = d;
        for (var l = 0; l < i32(C.size.w); l++) {
          let at = density(p + P.sunDir.xyz * stride, stride * 0.6, select(0, 1, l < 2));
          if (l == 0) { near = at; }
          od += at * stride; stride *= 2.4;
        }
        // (the light straight through, and what several scatterings carry deeper: without it a cloud's shaded side is black)
        let sun = exp(-od * sigma * 0.35) + 0.4 * exp(-od * sigma * 0.06); let powder = 1.0 - exp(-d * 6.0);
        // (the side of a billow toward the sun is the side thinner in its direction: its relief, from afar too, where the samples are too long for a shadow)
        // (at most 1: a tower's density goes to 3, and those of two samples apart were noise on a storm's belly, patches of dots)
        let relief = clamp(0.5 + (min(d, 1.0) - min(near, 1.0)) * 0.9, 0.0, 1.0);
        // (and the sky reaches less far under a mass: the top bright, the belly dim)
        let over = density(p + vec3f(0.0, max(ds, 220.0), 0.0), max(ds, 220.0), 0);
        // (the belly of a storm in lobes of light and dark, seen from under it: a flat grey otherwise)
        let lobes = billowAt(p, P.cloudTower.z * 0.35, P.cloudDrift.xy * 0.125, ds, 1.0);
        // (dark from the deck's first reach: following the front's share, it came ahead of the storm as a white band over its shelf)
        let storm = max(P.clouds.z, P.frontTo.y * min(cloudFront(p.xz) * 3.0, 1.0));
        let up = clamp((p.y - P.cloudShape.x) / P.cloudShape.y, 0.0, 1.0);
        // (at night the moon only silvers them; the dense parts darker than the thin ones: the billows' relief, the sun's samples too coarse for it)
        let thick = clamp(d * 1.4, 0.0, 1.0);
        // (the sky's light nearly grey: all blue, what the sun does not reach in a cloud looked like the sky through a hole)
        // (unit: what the sky's light gives back here for a grey unit of it, through the same factors as lit, for flashOut)
        var unit = mix(0.6, 1.2, up) * mix(1.0, 0.65, clamp(over, 0.0, 1.0));
        var lit = P.sunColor.xyz * sun * phase * mix(1.0, powder, 0.5) * mix(0.6, 1.4, relief) * 3.6 * mix(0.22, 1.0, P.daylight) + mix(vec3f(dot(skyLit, vec3f(0.3, 0.6, 0.1))), skyLit, 0.15) * unit;
        // (night: dark, a flash stands out on them)
        let dim = mix(1.2, 1.0, thick) * mix(0.42, 1.0, P.daylight);
        lit *= dim; unit *= dim;
        // (a storm: dark under it, where the light does not get in: low down and under cloud, its belly; grey at least low down. Higher, its towers are lit as any cloud: dark by the
        // height alone, all of the front was, another cloud next to the others; dark wherever cloud stands over the point, a tower's whole body was. The lobes there too: over its
        // towers, they were a golf ball's dimples)
        var belly = 0.0;
        let low = 1.0 - smoothstep(0.3, 1.6, (p.y - P.cloudShape.x) / P.cloudShape.y);
        if (storm > 0.0 && low > 0.0) { belly = storm * low * max(clamp(max(over, density(p + vec3f(0.0, 1200.0, 0.0), 1200.0, 0)) * 1.5, 0.0, 1.0), 0.45); }
        let shade = (1.0 - belly * P.cirrus.w) * mix(1.0, mix(0.6, 1.5, relief) * (0.6 + 0.8 * lobes), belly);
        lit *= shade; unit *= shade;
        // (the shelf by its own shape: its flank and top in the sky's light, its plates apart, dark under it; lit as the rest it was a black band, its form gone)
        if (storm > 0.0 && P.frontAt.w > 0.0 && p.y < P.cloudShape.x + P.cloudShape.y * 0.6) {
          let hm = textureSampleLevel(cloudMap, tile, (p.xz * P.cloudShape.z + P.cloudDrift.xy) / 64.0, 2.0);
          let su = shelfEdge(p.xz) + (hm.g - 0.5) * P.frontAt.w * 0.25 + (hm.b - 0.5) * P.frontAt.w * 0.2;
          let sa = shelfAt(su, p.y - P.cloudShape.x);
          if (sa.x > 0.0) {
            let plate = 0.8 + 0.2 * cos(clamp(su / (1.4 * P.frontAt.w), 0.0, 1.0) * max(P.frontCell.w, 1.0) * 6.2831853);
            let flank = mix(0.14, 0.85, sa.y * sa.y) * plate * (0.7 + 0.6 * lobes) * mix(0.42, 1.0, P.daylight);
            lit = mix(lit, vec3f(dot(skyLit, vec3f(0.3, 0.6, 0.1))) * flank, min(sa.x * 1.5, 1.0));
            unit = mix(unit, flank, min(sa.x * 1.5, 1.0));
          }
        }
        // (a storm's shade takes a colour; what the light reaches is white as any cloud)
        let tint = mix(vec3f(1.0), P.frontTint.xyz, belly);
        lit *= tint; unit *= dot(tint, vec3f(0.3, 0.6, 0.1));
        // (a flash lights the clouds around it from inside)
        if (flash) { let L = length(p - P.flash.xyz); lit += P.flashColor.xyz * P.flash.w * exp(-L / P.flashColor.w); }
        // (far: toward the fog's colour)
        let fog = smoothstep(0.2, 1.0, t / P.cirrus.z) * 0.6 * (1.0 - 0.85 * belly);
        lit = mix(lit, fogLight(rd), fog);
        let a = 1.0 - exp(-d * sigma * ds);
        let seen = T * a * (1.0 - fog);
        glow += vec3f(seen, seen * t * 0.001, seen * unit);
        sum += T * a * lit; T *= 1.0 - a;
        if (T < 0.015) { break; }
      } else {
        miss++;
        if (miss > 2) { inside = false; left = t; }
      }
      t += ds;
    }
  }
  var out = vec4f(sum + T * high.rgb, T * high.a);
  // (the high layer's light given back too, behind what is left of the view through the low one)
  glow.z += T * (1.0 - high.a) * 1.2;
  // The last frames through the camera.
  if (usable) { out = mix(out, past, C.camera.x); glow = mix(glow, pastFlash, C.camera.x); }
  textureStore(cloudOut, h, out);
  if (apart) { textureStore(flashOut, h, vec4f(glow, veilFar)); }
}