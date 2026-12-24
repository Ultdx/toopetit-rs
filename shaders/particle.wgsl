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
struct View { viewProjection: mat4x4f, now: vec4f };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> V: View;
@group(0) @binding(2) var shading: texture_2d<f32>;
struct Particle { @builtin(position) position: vec4f, @location(0) tint: vec3f, @location(1) dist: f32, @location(2) ray: vec3f };

fn grainAt(a0: vec4f, a1: vec4f, now: f32) -> vec3f {
  let tau = max(0.0, (now - a0.w) / 60.0);
  return a0.xyz + select(a1.xyz * tau + vec3f(0.0, -4.905, 0.0) * tau * tau, vec3f(0.0), a1.w > 0.5);
}
// The colour of the light grid's torches: the lights' in it (P.rainbow.w, a byte each from 0 to 2), or a fire's.
fn torchTint() -> vec3f {
  if (P.rainbow.w <= 0.0) { return vec3f(1.6, 1.1, 0.55); }
  let c = u32(P.rainbow.w); return vec3f(f32(c & 255u), f32((c >> 8u) & 255u), f32(c >> 16u)) * (2.0 / 255.0);
}
@vertex fn vs(@builtin(instance_index) k: u32, @location(0) corner: vec3f, @location(1) normal: vec3f, @location(2) a0: vec4f, @location(3) a1: vec4f, @location(4) a2: vec4f) -> Particle {
  let now = V.now.x; let left = (a2.x - now) / 60.0;
  let s = select(0.0, a2.z * 0.01 * clamp(left / 0.25, 0.0, 1.0), left > 0.0);
  let l = entryLook(i32(a2.y + 0.5));
  let glow = P.looks[4 * l + 3].xyz;
  let is_emissive = any(glow > vec3f(0.0));
  var offset = corner * s;
  if (is_emissive && a1.w <= 0.5 && s > 0.0) {
    let tau = max(0.0, (now - a0.w) / 60.0);
    let vel = a1.xyz + vec3f(0.0, -9.81, 0.0) * tau;
    let spd = length(vel);
    if (spd > 0.35) {
      let dir = vel / spd;
      let along = dot(offset, dir);
      let streak = 1.0 + min(spd * 0.45, 4.2);
      offset = offset + dir * along * (streak - 1.0);
    }
  }
  let w = grainAt(a0, a1, now) + offset;
  let seen = textureLoad(shading, vec2i(i32(k % 256u), i32(k / 256u)), 0).xy;
  // (its sky over a cone, never under 15 %; and light bounced from the sunlit ground on every face: under a tree or
  // on their side away from the sun, grains were black next to grey ground)
  let shade = textureLoad(shading, vec2i(i32(k % 256u), i32(k / 256u)), 0);
  var light = P.sunColor.xyz * (max(0.0, dot(normal, P.sunDir.xyz)) + 0.12) * seen.x + P.skyLight.xyz * (0.75 + 0.25 * normal.y) * (0.15 + 0.85 * seen.y) + vec3f(P.lighting.x);
  // (the light grids, P.skyGridLo.w > 0: no floor nor least light, black where nothing reaches; the torches' light (z); the sun the ground sends back (w), on what faces down and
  // sideways, as a surface has it: a face turned from the sun was nearly black over ground in full sun)
  if (P.skyGridLo.w > 0.0) { light = P.sunColor.xyz * max(0.0, dot(normal, P.sunDir.xyz)) * seen.x + P.skyLight.xyz * (0.75 + 0.25 * normal.y) * seen.y + torchTint() * shade.z * shade.z + P.sunColor.xyz * (shade.w * shade.w * clamp(0.5 - 0.5 * normal.y, 0.0, 1.0)); }
  for (var i = 0; i < 16; i++) {
    if (i >= P.lightCount) { break; }
    let L = P.lightPos[i].xyz - w; let d = length(L); let a = clamp(1.0 - d / P.lightPos[i].w, 0.0, 1.0);
    light += P.lightColor[i].xyz * a * a * (0.4 + 0.6 * max(0.0, dot(normal, L / max(d, 1e-4))));
  }
  var o: Particle;
  var emit = select(vec3f(0.0), glow * max(P.looks[4 * l + 1].w, 1.0), is_emissive);
  // (a piece of a model whose palette is its own: the colour it had there, tp-world's tints.rs)
  var albedo = lookColor(l); let t = u32(abs(a2.w) + 0.5);
  if (t > 1u) { let c = vec3f(vec3u(t - 2u, (t - 2u) / 255u, (t - 2u) / 65025u) % vec3u(255u)) / 254.0; albedo = c * c;
    // (below 0: the light it gives is of that colour too, as strong)
    if (a2.w < 0.0) { emit = albedo * max(emit.x, max(emit.y, emit.z)) / max(max(albedo.x, max(albedo.y, albedo.z)), 1e-4); } }
  o.tint = albedo * light + emit;
  o.dist = distance(w, P.eye.xyz);
  o.ray = w - P.eye.xyz;
  o.position = V.viewProjection * vec4f(w - P.eye.xyz, 1.0);
  return o;
}
@fragment fn fs(i: Particle) -> @location(0) vec4f {
  let c = atmosphere(i.tint, normalize(i.ray), i.dist);
  if (P.view >= 3) { return vec4f(pow(max(c, vec3f(0.0)), vec3f(0.4545)), 1.0); }
  // (negative distance: a grain, small and moving, taken by TAA as it is, without history)
  return vec4f(max(c, vec3f(0.0)), -i.dist);
}