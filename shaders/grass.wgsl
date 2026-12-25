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
struct Grass { eye: vec4f, shape: vec4f, breeze: vec4f };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> U: Grass;
@group(0) @binding(2) var heights: texture_2d<f32>;
@group(0) @binding(3) var ground: texture_2d<f32>;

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
struct Blade { @builtin(position) position: vec4f, @location(0) tint: vec3f, @location(1) dist: f32 };
fn hash(x: i32, z: i32) -> vec3f {
  var h = (u32(x) * 1597334677u) ^ (u32(z) * 3812015801u); h = (h ^ (h >> 15u)) * 2246822519u; let a = h;
  h = (h ^ (h >> 13u)) * 3266489917u; let b = h;
  h = (h ^ (h >> 16u)) * 668265263u;
  return vec3f(f32(a >> 16u), f32(b >> 16u), f32(h >> 16u)) / 65535.0;
}
fn emod2(a: vec2i, n: i32) -> vec2i {
  let r = a - (a / n) * n;
  return select(r, r + n, r < vec2i(0));
}
fn texel(x: i32, z: i32) -> f32 {
  return textureLoad(heights, emod2(vec2i(x, z), 128), 0).r;
}
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> Blade {
  var o: Blade; o.position = vec4f(2.0, 2.0, 2.0, 1.0); o.tint = vec3f(0.0); o.dist = 0.0;
  let side = i32(U.shape.x); let sp = U.shape.y; let half = side / 2;
  // (the cell of this number nearest the eye: locked to the world)
  let ec = vec2i(floor(P.eye.xz / sp));
  let g = vec2i(i32(n) % side, i32(n) / side);
  let c = ec + emod2(g - ec + vec2i(half), side) - vec2i(half);
  let s = hash(c.x, c.y);
  let root = (vec2f(c) + s.xy) * sp;
  let away = root - P.eye.xz; let d = length(away); let R = f32(half) * sp;
  let size = 1.0 - smoothstep(0.55 * R, R, d);
  if (size <= 0.0) { return o; }
  // (its foot, between the four texels around it)
  let q = root / 0.5 - 0.5; let t = floor(q); let f = q - t; let ti = vec2i(t);
  let a = texel(ti.x, ti.y); let b = texel(ti.x + 1, ti.y); let e = texel(ti.x, ti.y + 1); let h = texel(ti.x + 1, ti.y + 1);
  if (min(min(a, b), min(e, h)) < -1e8) { return o; }
  let y = mix(mix(a, b, f.x), mix(e, h, f.x), f.y);
  let foot = vec3f(root.x, y, root.y);
  // (the ground's colour under it, as the image has it: above the screen's edge, behind the eye: nothing)
  let v0 = foot - P.eye.xyz; let z0 = dot(v0, P.forward.xyz);
  if (z0 < 0.1) { return o; }
  let aspect = P.resolution.x / P.resolution.y;
  let uv = vec2f(dot(v0, P.right.xyz) / (P.fov * aspect * z0), dot(v0, P.up.xyz) / (P.fov * z0));
  if (abs(uv.x) > 1.02 || abs(uv.y) > 1.02) { return o; }
  let px = vec2i((vec2f(uv.x, -uv.y) * 0.5 + 0.5) * P.resolution);
  let under = textureLoad(ground, clamp(px, vec2i(0), vec2i(P.resolution) - 1), 0).rgb;
  // Its shape: 5 points of a strip, bent toward the wind, by more as it goes up.
  let up = f32(i / 2u) / 2.0; let lr = f32(i & 1u) * 2.0 - 1.0;
  // (under the snow as it deepens)
  let tall = U.shape.z * size * (0.65 + 0.7 * s.z) * max(0.0, 1.0 - P.snowCover.x / 18.0);
  if (tall <= 0.0) { return o; }
  // (no blade in a puddle: they stood out of the water, its colour taken from under them)
  if (P.wet.x > 0.0 && puddleAt(foot.xz) > 0.35) { return o; }
  let wide = U.shape.w * (1.0 - up * up) * (0.7 + 0.6 * s.x);
  let yaw = s.y * 6.2831853; let across = vec3f(cos(yaw), 0.0, sin(yaw));
  var wind = windAt(root) + U.breeze.yz;
  // (a blade's own flutter over the gusts)
  // (session 70: its frequency a whole number of turns in the 1 000 s its time wraps at: every blade jumped at once every 16.7 min)
  let flutter = sin(U.eye.w * round((1.6 + s.x) * 159.15494) * 0.006283185 + s.z * 40.0 + root.x * 0.7 + root.y * 0.9);
  wind *= 1.0 + 0.35 * flutter;
  let lean = wind * U.breeze.x * up * up * tall / max(U.shape.z, 1e-3);
  let p = foot + across * lr * wide + vec3f(lean.x + across.z * 0.25 * up * tall * (s.z - 0.5), tall * up * (1.0 - 0.3 * min(1.0, length(lean))), lean.y);
  let v = p - P.eye.xyz; let z = max(dot(v, P.forward.xyz), 0.05);
  o.position = vec4f(dot(v, P.right.xyz) / (P.fov * aspect * z), dot(v, P.up.xyz) / (P.fov * z), min(P.depthFar * (z - P.depthNear) / ((P.depthFar - P.depthNear) * z), 0.99999), 1.0);
  // (darker at its foot, in the shade of the others; lighter at its tip; each its own)
  o.tint = under * mix(0.62, 1.22, up) * (0.86 + 0.28 * s.y);
  o.dist = length(v);
  return o;
}
// (alpha: its distance, as what the rays write: the TAA's)
@fragment fn fs(i: Blade) -> @location(0) vec4f { return vec4f(i.tint, i.dist); }