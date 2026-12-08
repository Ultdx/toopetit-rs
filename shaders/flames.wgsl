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
struct Flame { info: vec4f };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> U: Flame;
@group(0) @binding(2) var<storage, read> bricks: array<vec4f>;
struct Out { @builtin(position) position: vec4f, @location(0) uv: vec2f, @location(1) color: vec4f, @location(2) dist: f32 };
fn hash(n: u32) -> vec3f {
  var h = n * 2654435761u; h = (h ^ (h >> 15u)) * 2246822519u; let a = h;
  h = (h ^ (h >> 13u)) * 3266489917u; let b = h;
  h = (h ^ (h >> 16u)) * 668265263u;
  return vec3f(f32(a >> 16u), f32(b >> 16u), f32(h >> 16u)) / 65535.0;
}
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> Out {
  let c = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0))[i];
  var o: Out; o.uv = c; o.position = vec4f(2.0, 2.0, 2.0, 1.0); o.color = vec4f(0.0); o.dist = 1.0;
  let per = u32(U.info.y); let b = bricks[n / per]; let kind = U.info.x;
  // (session 71: a brick of the world's fire draws its flames from its place, a whole number of its 8 cm cells hashed; from its rank in the
  // list, every brick that burnt out shifted all those after it, their flames' height, phase and angle changing at once. What a game draws
  // at this frame, past U.info.w, keeps its rank: its points move with its hand)
  let q = vec3i(round(b.xyz * 12.5));
  let key = select(n, ((u32(q.x) * 73856093u) ^ (u32(q.y) * 19349663u) ^ (u32(q.z) * 83492791u)) + (n % per) * 7919u, f32(n / per) < U.info.w);
  let s = hash(key * 7u + u32(kind) * 31u);
  // (its own life over a few loops: brisk flames, buoyant rising smoke, billowing steam)
  // (session 70: a whole number of its loops in the 1 000 s its time wraps at, and its turn a whole number of turns: every flame and
  // puff jumped at once every 16.7 min)
  let span = 1000.0 / round(1000.0 / (select(select(2.5, 1.75, kind > 1.5), 0.34, kind < 0.5) * (0.7 + 0.6 * s.x)));
  let life = fract(U.info.z / span + s.y);
  let wind = P.wind.xy;
  let rise = select(select(5.8, 3.6, kind > 1.5), 0.95, kind < 0.5) * life * (0.6 + 0.8 * s.z);
  let spread = select(select(0.28 + life * 1.25, 0.24 + life * 0.95, kind > 1.5), 0.14 * (1.0 - life), kind < 0.5);
  let a = s.x * 40.0 + U.info.z * select(1.85, 3.8, kind < 0.5);
  let p = b.xyz + vec3f(cos(a) * spread + wind.x * life * span * select(0.32, 0.12, kind < 0.5), rise - 0.06, sin(a) * spread + wind.y * life * span * select(0.32, 0.12, kind < 0.5));
  let v = p - P.eye.xyz; let z = dot(v, P.forward.xyz);
  if (z < 0.2) { return o; }
  let aspect = P.resolution.x / P.resolution.y;
  let size = select(select(0.38 + life * 1.65, 0.16 + life * 0.56, kind > 1.5), (0.11 + 0.10 * s.y) * sin(life * 3.14159), kind < 0.5);
  let scr = vec2f(dot(v, P.right.xyz) / (P.fov * aspect), dot(v, P.up.xyz) / P.fov) + c * vec2f(size / (P.fov * aspect), size / P.fov);
  o.position = vec4f(scr / z, min(P.depthFar * (z - P.depthNear) / ((P.depthFar - P.depthNear) * z), 0.99999), 1.0);
  o.dist = length(v);
  if (kind < 0.5) {
    // (fire: from white-yellow at its foot to red at its tip; as bright as its heat)
    let t = 1.0 - life;
    // (faded close to the eye: a flamethrower's own stream would hide all the view)
    o.color = vec4f(mix(vec3f(1.0, 0.14, 0.006), vec3f(2.2, 0.88, 0.10), t * t) * (0.50 + 0.60 * b.w) * smoothstep(0.8, 2.6, z), 0.0);
  } else if (kind < 1.5) {
    // (smoke: rich charcoal plumes rising briskly above active fire)
    let l = P.skyLight.xyz * 0.20 + P.sunColor.xyz * max(P.sunDir.y, 0.0) * 0.03;
    let shade = sin(life * 3.14159) * 0.30;
    o.color = vec4f(l * shade, shade);
  } else {
    // (steam/vapor: soft billowing translucent white plumes when water extinguishes fire)
    let l = P.skyLight.xyz * 1.15 + P.sunColor.xyz * max(P.sunDir.y, 0.0) * 0.45;
    let shade = sin(life * 3.14159) * 0.24;
    o.color = vec4f(l * shade, shade);
  }
  return o;
}
// Flames: added onto RGB (scene depth alpha kept so objects behind flames never blink in TAAU).
@fragment fn flame(i: Out) -> @location(0) vec4f {
  let k = max(0.0, 1.0 - dot(i.uv, i.uv)); let soft = k * k;
  let col = i.color.rgb * soft;
  if (soft < 0.03 || dot(col, vec3f(1.0)) < 0.01) { discard; }
  return vec4f(col, 0.0);
}
@fragment fn smoke(i: Out) -> @location(0) vec4f {
  let k = max(0.0, 1.0 - dot(i.uv, i.uv)); let soft = k * k;
  return i.color * soft;
}