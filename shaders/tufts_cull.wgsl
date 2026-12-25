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
struct Tufts { head: array<vec4f, 8>, species: array<vec4f, 16>, profiles: array<vec4f, 56>, entries: array<vec4u, 64> };
// (a tuft that passed: its foot and height; its width, its turn, its atlas layer, its planes; its light and the sun through it; the ground's
// albedo and its fade; its lean at the top and how much it is pressed)
struct Rec { foot: vec4f, shape: vec4f, light: vec4f, under: vec4f, lean: vec4f };
struct Args { vertices: u32, count: atomic<u32>, first: u32, firstInstance: u32 };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> U: Tufts;
@group(0) @binding(2) var tuftMap: texture_2d<f32>;
@group(0) @binding(3) var ground: texture_2d<f32>;
@group(0) @binding(4) var splatTex: texture_2d<u32>;
@group(0) @binding(5) var<storage, read> SO: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> recs: array<Rec>;
@group(0) @binding(7) var<storage, read_write> args: Args;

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
// (a value noise of p, its cells of 1: smooth, 0 to 1)
fn vnoise(p: vec2f, k: u32) -> f32 {
  let i = vec2i(floor(p)); let f = p - floor(p); let u = f * f * (3.0 - 2.0 * f);
  let a = hash4(i.x, i.y, k).x; let b = hash4(i.x + 1, i.y, k).x; let c = hash4(i.x, i.y + 1, k).x; let d = hash4(i.x + 1, i.y + 1, k).x;
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn emod2(a: vec2i, n: i32) -> vec2i {
  let r = a - (a / n) * n;
  return select(r, r + n, r < vec2i(0));
}
fn mapAt(x: i32, z: i32) -> vec2f {
  let n = i32(U.head[0].z);
  return textureLoad(tuftMap, emod2(vec2i(x, z), n), 0).rg;
}
fn profileOf(e: i32) -> i32 { if (e <= 0 || e > 255) { return -1; } return i32(U.entries[e >> 2u][e & 3]) - 1; }
// (a species drawn by r among the eight weights a, b: their running sum)
fn pick8(a: vec4f, b: vec4f, r: f32) -> i32 {
  var acc = a.x; if (r < acc) { return 0; }
  acc += a.y; if (r < acc) { return 1; }
  acc += a.z; if (r < acc) { return 2; }
  acc += a.w; if (r < acc) { return 3; }
  acc += b.x; if (r < acc) { return 4; }
  acc += b.y; if (r < acc) { return 5; }
  acc += b.z; if (r < acc) { return 6; }
  return 7;
}
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
@compute @workgroup_size(64) fn cull(@builtin(global_invocation_id) gid: vec3u) {
  let H0 = U.head[0]; let H1 = U.head[1];
  let side = i32(H1.x); let n = i32(gid.x);
  if (n >= side * side) { return; }
  let sp = H1.y; let R = H1.z; let half = side / 2;
  // (the cell of this number nearest the eye: locked to the world)
  let ec = vec2i(floor(P.eye.xz / sp));
  let g = vec2i(n % side, n / side);
  let c = ec + emod2(g - ec + vec2i(half), side) - vec2i(half);
  let s = hash4(c.x, c.y, 1u);
  let root = (vec2f(c) + s.xy) * sp;
  let d = length(root - P.eye.xz);
  // (beyond the radius; fewer in the degraded mode, the same everywhere)
  if (d > R || s.w >= H0.y) { return; }
  // (outside the view: a point 30 cm over the nearest texel's ground, with the tuft's reach)
  let q = root / H0.w - 0.5; let tq = floor(q); let f = q - tq; let ti = vec2i(tq);
  let near = mapAt(ti.x + select(0, 1, f.x > 0.5), ti.y + select(0, 1, f.y > 0.5));
  if (near.x < -1e8) { return; }
  let aspect = P.resolution.x / P.resolution.y;
  let m0 = vec3f(root.x, near.x + 0.3, root.y) - P.eye.xyz; let z0 = dot(m0, P.forward.xyz);
  if (z0 < -1.2) { return; }
  let zc = max(z0, 0.05);
  if (abs(dot(m0, P.right.xyz)) > P.fov * aspect * zc + 1.2 || abs(dot(m0, P.up.xyz)) > P.fov * zc + 1.2) { return; }
  // (its texel among the four around it, by their bilinear weights)
  let r2 = hash4(c.x, c.y, 2u);
  let pick = ti + vec2i(select(0, 1, r2.x < f.x), select(0, 1, r2.y < f.y));
  let here = mapAt(pick.x, pick.y);
  let me = i32(here.y);
  if (here.x < -1e8 || me <= 0) { return; }
  // (the entry it grows on: drawn from the splat map's chances where the top's entry is one of them, else the top's; the crests and the water)
  let r3 = hash4(c.x, c.y, 3u);
  var entry = me; var dryF = 0.0; var wetF = 0.0;
  let S0 = U.head[2];
  if (S0.x > 0.5) {
    let nn = i32(S0.z); let sq = root / S0.y - 0.5; let sf = sq - floor(sq);
    let sc = vec2i(floor(sq)) + vec2i(select(0, 1, r2.z < sf.x), select(0, 1, r2.w < sf.y));
    let dc = max(abs(f32(sc.x) - U.head[3].x), abs(f32(sc.y) - U.head[3].y));
    if (dc < f32(nn / 2) - 4.0) {
      let v = textureLoad(splatTex, emod2(sc, nn), 0);
      let e0 = i32(v.x & 255u); let e1 = i32(v.x >> 8u); let e2 = i32(v.y & 255u);
      let w1 = f32(v.y >> 8u) / 255.0; let w2 = f32(v.z & 255u) / 255.0;
      if (me == e0 || (e1 > 0 && me == e1) || (e2 > 0 && me == e2)) {
        entry = select(select(e2, e1, r3.x < 1.0 - w2), e0, r3.x < 1.0 - w1 - w2);
        dryF = clamp((f32(v.w & 255u) - 128.0) / 127.0, 0.0, 1.0); wetF = f32(v.w >> 8u) / 255.0;
      }
    }
  }
  let prof = profileOf(entry);
  if (prof < 0) { return; }
  // (its density: the profile's, by the clumps)
  let C = U.head[5]; let pr = prof * 7;
  let dens = U.profiles[pr].x * mix(1.0, 2.0 * smoothstep(0.2, 0.8, vnoise(root * C.y, 3u)), C.x);
  if (r3.y >= dens) { return; }
  // (its species: the profile's weights, the crests' and the water's added, drawn by its own number and its patch's)
  let wa = U.profiles[pr + 1] + dryF * U.profiles[pr + 3] + wetF * U.profiles[pr + 5];
  let wb = U.profiles[pr + 2] + dryF * U.profiles[pr + 4] + wetF * U.profiles[pr + 6];
  let total = dot(wa, vec4f(1.0)) + dot(wb, vec4f(1.0));
  if (total <= 0.0) { return; }
  let sk = pick8(wa, wb, mix(r3.z, vnoise(root * C.w, 5u), C.z) * total * 0.9999);
  if (f32(sk) >= U.head[7].x) { return; }
  let A = U.species[sk * 2]; let B = U.species[sk * 2 + 1];
  // (its size: smaller far away, under the snow as it deepens; none in a puddle)
  let fadeAt = H1.w * R;
  let size = 1.0 - smoothstep(mix(fadeAt, R, 0.5), R, d);
  let r4 = hash4(c.x, c.y, 4u);
  let tall = mix(A.x, A.y, r3.w) * size * max(0.0, 1.0 - P.snowCover.x / 18.0);
  if (tall <= 0.003) { return; }
  let a = mapAt(ti.x, ti.y).x; let b = mapAt(ti.x + 1, ti.y).x; let e = mapAt(ti.x, ti.y + 1).x; let h = mapAt(ti.x + 1, ti.y + 1).x;
  var y = here.x;
  if (min(min(a, b), min(e, h)) > -1e8) { y = mix(mix(a, b, f.x), mix(e, h, f.x), f.y); }
  let foot = vec3f(root.x, y, root.y);
  if (P.wet.x > 0.0 && puddleAt(foot.xz) > 0.35) { return; }
  // (none mostly under the water's level: the reeds of the shallows stand out of it)
  if (foot.y + 0.6 * tall < U.head[3].z) { return; }
  // (the wind at its top, a tuft's own flutter over the gusts: its frequency a whole number of turns in the 1 000 s its time wraps at)
  var wind = windAt(root) + U.head[4].yz;
  wind *= 1.0 + 0.35 * sin(H0.x * round((1.6 + r4.y) * 159.15494) * 0.006283185 + r4.y * 40.0 + root.x * 0.7 + root.y * 0.9);
  var lean = wind * U.head[4].x * tall / 0.17 * (1.0 - B.y);
  // (pushed away by the bodies near and the eye's feet, flattened)
  var push = vec2f(0.0); var press = 0.0;
  for (var k = 0; k < i32(P.moverInfo.x); k++) {
    let m = P.movers[k]; let dy = foot.y - m.y; let gr2 = m.w * m.w - dy * dy;
    if (gr2 <= 0.0) { continue; }
    let dv = root - m.xz; let dh = length(dv); let gr = sqrt(gr2);
    if (dh < gr) { let w = 1.0 - dh / gr; push += dv / max(dh, 1e-3) * w; press = max(press, w); }
  }
  let F = U.head[6];
  if (F.w > 0.0) { let dv = root - F.xz; let dh = length(dv); if (dh < F.w) { let w = 1.0 - dh / F.w; push += dv / max(dh, 1e-3) * w; press = max(press, w); } }
  lean += push * tall * 0.9;
  let ll = length(lean); if (ll > 1.2 * tall) { lean *= 1.2 * tall / ll; }
  // Its light: the image under its foot over the ground's albedo there (the tiles' pass's, else its entry's look), when the image shows that
  // ground (not something nearer: the hand's tool, a stone); else the sun's and the sky's
  let v0 = foot - P.eye.xyz; let zf = dot(v0, P.forward.xyz); let fd = length(v0);
  var light = P.sunColor.xyz * max(P.sunDir.y, 0.0) * 0.7 + P.skyLight.xyz * 0.8;
  var under = lookColor(entryLook(me));
  if (zf > 0.1) {
    let uvp = vec2f(dot(v0, P.right.xyz) / (P.fov * aspect * zf), dot(v0, P.up.xyz) / (P.fov * zf));
    let res = vec2i(P.resolution);
    // Account for TAA subpixel jitter (`P.jitter.xy`) and sample a small cross around the projected foot
    // so subpixel jitter across a rock/grass edge never flips a tuft's visibility or lighting frame-to-frame.
    let fp = (vec2f(uvp.x, -uvp.y) * 0.5 + 0.5) * P.resolution - P.jitter.xy;
    let px = clamp(vec2i(fp), vec2i(0), res - 1);
    let seen = textureLoad(ground, px, 0);
    let holeMargin = fd + 0.25 + 0.10 / max((P.eye.y - foot.y) / fd, 0.04);
    if (abs(uvp.x) <= 1.0 && abs(uvp.y) <= 1.0 && seen.a > holeMargin) {
      let s1 = textureLoad(ground, clamp(px + vec2i(1, 0), vec2i(0), res - 1), 0);
      let s2 = textureLoad(ground, clamp(px + vec2i(-1, 0), vec2i(0), res - 1), 0);
      let s3 = textureLoad(ground, clamp(px + vec2i(0, 1), vec2i(0), res - 1), 0);
      let s4 = textureLoad(ground, clamp(px + vec2i(0, -1), vec2i(0), res - 1), 0);
      if (min(min(s1.a, s2.a), min(s3.a, s4.a)) > holeMargin) { return; }
    }
    if (abs(uvp.x) <= 1.0 && abs(uvp.y) <= 1.0 && seen.a > fd - 0.6 - 0.04 * fd && seen.a <= holeMargin) {
      if (S0.w > 0.5) { let so = SO[px.y * res.x + px.x]; if ((so.y & 1u) == 1u) { let q8 = vec3f(f32(so.x & 255u), f32((so.x >> 8u) & 255u), f32((so.x >> 16u) & 255u)) / 255.0; under = q8 * q8; } }
      light = clamp(seen.rgb / max(under, vec3f(0.06)), vec3f(0.0), vec3f(8.0));
    }
  }
  // (the sun through its blades, seen against the light: as much as the ground's light says the sun reaches it)
  let into = max(dot(normalize(foot + vec3f(0.0, 0.5 * tall, 0.0) - P.eye.xyz), P.sunDir.xyz), 0.0);
  let sunIn = clamp((lum(light) - 0.4 * lum(P.skyLight.xyz)) / max(lum(P.sunColor.xyz) * max(P.sunDir.y, 0.0), 1e-3), 0.0, 1.0);
  let back = select(0.0, B.x * 0.8 * sunIn * into * into * into, P.sunDir.y > 0.0);
  let i = atomicAdd(&args.count, 1u);
  recs[i] = Rec(vec4f(foot, tall), vec4f(A.z * (0.8 + 0.4 * r4.w) * tall / max(A.y, 1e-3), r4.x * 6.2831853, B.z, A.w), vec4f(light * (0.9 + 0.2 * r4.z), back), vec4f(under, smoothstep(fadeAt, 0.92 * R, d)), vec4f(lean, press, U.head[7].z));
}