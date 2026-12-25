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
// (the water's passes' own uniform, one buffer for the five shaders: water.rs writes it. From `absorb` on, the colour of the scene's waters
// (tp_scene::light::WaterLook): what the clear one takes a metre, its own colour; what a river's silt takes on top, what is taken of the
// light on its way down to a river's bed, a river's colour; seen from under the surface, what is taken a metre of sight and a metre
// down, the haze; the sun through a crest. absorb.w: the foam against the rocks that stand in the sea, 0 without)
struct View { viewProjection: mat4x4f, now: vec4f, mask: vec4f, shore: vec4f, waves: array<vec4f, 3>, drift: array<vec4f, 6>, farSea: vec4f, swell: vec4f, current: vec4f,
  absorb: vec4f, own: vec4f, silt: vec4f, riverDown: vec4f, riverOwn: vec4f, underAbsorb: vec4f, underDim: vec4f, underOwn: vec4f, crestOwn: vec4f };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> V: View;
@group(0) @binding(2) var sceneCopy: texture_2d<f32>;
// The rain's and snow's curtains of this frame (the clouds' pass, CloudPass.veilNow; without it a texel of nothing: rgb 0, alpha 1), read through a filter.
@group(0) @binding(7) var curtainVeil: texture_2d<f32>;
@group(0) @binding(8) var veilSampler: sampler;
// The clouds' cover over a point toward the sun (phase 32.2), 0 to 1: where its ray meets their layer in the grid of their field the
// page keeps (P.cloudGrid: the four corners of each cell; P.cloudGridAt: its corner in metres, a cell), read once per pixel, out of the ray's loop. The field interpolated,
// then its edge: the shape of the clouds stays sharp on cells of 100 m. Its ramp, from 0.03 under their edge to 0.14 over it, is about what the clouds drawn
// (clouds.ts, density: 1 700 m thick at 0.012 per metre) let through straight up (session 94).
fn cloudCover(p: vec3f) -> f32 {
  let l = P.sunDir.xyz; if (l.y <= 0.02) { return 0.0; }
  let on = p.xz + l.xz / (l.y + 0.08) * (P.cloudShape.x - p.y);
  let g = clamp((on - P.cloudGridAt.xy) / P.cloudGridAt.z, vec2f(0.0), vec2f(31.0 - 0.001));
  let c = floor(g); let f = g - c; let u = f * f * (3.0 - 2.0 * f); let i = i32(c.x) + i32(c.y) * 32;
  let k = P.cloudGrid[i]; let n = mix(mix(k.x, k.y, u.x), mix(k.z, k.w, u.x), u.y);
  let e = cloudEdge(mix(P.clouds.x, P.frontTo.x, cloudFront(on)));
  return smoothstep(e - 0.03, e + 0.14, n);
}
// The sun at a point under the weather (session 94): y the share of its beam that reaches it (the water's glint), x the share of its light the ground takes
// there. What hides it: the clouds' field along the beam's slant (cloudCover is the cover straight up; through a layer the way is 1 / the sun's height longer, at
// most 4 times: the grid's read is rough for a low sun), a front's deck (the sky drawn has no gap there: clouds.ts, density), the rain or snow on its way down
// from the clouds' bottom at the curtains' density (clouds.ts, curtains: kilometres of a downpour). Under the clouds the ground keeps a share of it, 1 - P.clouds.w
// (the eye's overcast), under a deck or a downpour as under an overcast eye (0.95): seen from outside, the ground under a storm kept 30 % of the sun. Under
// a storm the sea mirrored a sun its sky hid, and the ground had patches of sun under a closed sky.
fn cloudSun(p: vec3f) -> vec2f {
  let l = P.sunDir.xyz; let up = max(l.y, 0.02);
  let w = cloudFront(p.xz + l.xz / (up + 0.08) * (P.cloudShape.x - p.y));
  let deck = smoothstep(0.01, 0.2, w) * smoothstep(0.7, 1.0, P.frontTo.x);
  let amount = max(mix(P.precipSky.x, P.frontTo.z, w), mix(P.precipSky.y, P.frontTo.w, w));
  let rain = exp(-select(0.0, pow(amount, 2.2) * P.precipSky.z * max(P.cloudShape.x - p.y, 0.0) / up, amount > 0.0));
  let beam = pow(1.0 - cloudCover(p), 1.0 / max(up, 0.25)) * (1.0 - deck) * rain;
  let kept = mix(P.clouds.w, max(P.clouds.w, 0.95), max(deck, 1.0 - rain));
  return vec2f(1.0 - kept * (1.0 - beam), beam);
}
// The sun at a point of the water (session 94): the ground's under the clouds (cloudSun, x), and its disc mirrored (y).
fn waterSun(p: vec3f) -> vec2f {
  let up = select(0.0, 1.0, P.sunDir.w > 0.0);
  if (P.clouds.w <= 0.0 || P.fogEnd <= 0.0) { return vec2f(up); }
  return cloudSun(p) * up;
}
// The curtains in front of a point of the water (session 94): the clouds' pass lays them over the image before the water, written over it; here as its apply does
// (CloudPass), faded in over the first tens of metres; its march ends them at the sea's surface, not at the floor beyond it.
fn curtained(c: vec3f, pix: vec2f, world: vec3f) -> vec3f {
  // (no clouds, no clouds' pass: nothing read, a scene without weather pays nothing)
  if (P.clouds.w <= 0.0) { return c; }
  let k = smoothstep(30.0, 150.0, dot(world - P.eye.xyz, P.forward.xyz));
  if (k <= 0.0) { return c; }
  let v = textureSampleLevel(curtainVeil, veilSampler, pix / vec2f(textureDimensions(sceneCopy)), 0.0);
  return c * mix(1.0, v.a, k) + v.rgb * k;
}
struct Wakes { count: vec4u, at: array<vec4f, 64>, hull: array<vec4f, 24>, foot: array<vec4u, 3600> };
// (a point inside a floating body's hull, W.hull: its origin, rotation and size (m); the water is not drawn there: a hull is dry.
// Phase 30h.7: over its footprint only, W.foot: in its frame, 3600 cells across its box, a byte each, the lowest matter of
// that column (its box's height × v / 254; 255: no matter) and the point at or over it; the whole box showed the sea floor through
// the water at its corners out of the hull, the orange square under the boats. Session 71: and under the height the hull keeps the
// water out to (its byte 3600 further, hullFoot of engine/physics/hull-foot.ts): the open water over an appendix, an
// outboard motor's plate, was dry too. W.hull[i * 3 + 2].w < 0: the box, as before)
fn inHull(p: vec3f) -> bool {
  for (var i = 0u; i < 8u; i++) {
    if (i >= W.count.y) { break; }
    let q = W.hull[i * 3u + 1u]; let v = p - W.hull[i * 3u].xyz; let c = -q.xyz;
    let t = 2.0 * cross(c, v);
    let l = v + q.w * t + cross(c, t);
    let size = W.hull[i * 3u + 2u];
    if (all(l > vec3f(0.0)) && all(l < size.xyz)) {
      if (size.w < 0.0) { return true; }
      let g = vec2u(clamp(l.xz / size.xz * 60.0, vec2f(0.0), vec2f(59.0)));
      let b = g.x + 60u * g.y;
      let word = W.foot[i * 450u + b / 16u][(b / 4u) % 4u];
      let low = (word >> ((b % 4u) * 8u)) & 255u;
      let t = b + 3600u;
      let top = (W.foot[i * 450u + t / 16u][(t / 4u) % 4u] >> ((t % 4u) * 8u)) & 255u;
      if (low < 255u && l.y >= f32(low) / 254.0 * size.y - 0.01 && l.y < f32(top) / 254.0 * size.y) { return true; }
    }
  }
  return false;
}
@group(0) @binding(6) var<uniform> W: Wakes;
struct WaterOut { @location(0) color: vec4f, @location(1) light: vec4f };
fn whash(p: vec2f) -> f32 {
  var q = fract(p * vec2f(0.1031, 0.1030));
  q += dot(q, q.yx + 33.33);
  return fract((q.x + q.y) * q.x);
}
// (value noise and its gradient, quintic: the lava's and the falls' streaks)
fn vnoise(p: vec2f) -> vec3f {
  let i = floor(p); let f = p - i;
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  let a = whash(i); let b = whash(i + vec2f(1.0, 0.0)); let c = whash(i + vec2f(0.0, 1.0)); let e = whash(i + vec2f(1.0, 1.0));
  let k1 = b - a; let k2 = c - a; let k4 = a - b - c + e;
  return vec3f(a + k1 * u.x + k2 * u.y + k4 * u.x * u.y, du * vec2f(k1 + k4 * u.y, k2 + k4 * u.x));
}
// (a lattice point's gradient: pcg2d of its cell)
fn sgrad(i: vec2f) -> vec2f {
  var v = vec2u(vec2i(i)) * 1664525u + 1013904223u;
  v.x += v.y * 1664525u; v.y += v.x * 1664525u; v = v ^ (v >> vec2u(16u));
  v.x += v.y * 1664525u; v.y += v.x * 1664525u; v = v ^ (v >> vec2u(16u));
  return vec2f(f32(v.x & 65535u), f32(v.x >> 16u)) / 32767.5 - 1.0;
}
// Gradient noise on a simplex lattice and its gradient (about -0.9 to 0.9, rms 0.31; its gradient's rms 2.1), the port's: the value
// noise's square lattice showed as a grid of pillows across the water, its axes the world's.
fn snoise(p: vec2f) -> vec3f {
  let i = floor(p + (p.x + p.y) * 0.366025404);
  let a = p - i + (i.x + i.y) * 0.211324865;
  let m = select(0.0, 1.0, a.x > a.y);
  let o = vec2f(m, 1.0 - m);
  let b = a - o + 0.211324865;
  let c = a - 1.0 + 2.0 * 0.211324865;
  let h = max(vec3f(0.5) - vec3f(dot(a, a), dot(b, b), dot(c, c)), vec3f(0.0));
  let h2 = h * h; let h4 = h2 * h2;
  let ga = sgrad(i); let gb = sgrad(i + o); let gc = sgrad(i + 1.0);
  let n = vec3f(dot(a, ga), dot(b, gb), dot(c, gc));
  let g = -8.0 * (h2.x * h.x * n.x * a + h2.y * h.y * n.y * b + h2.z * h.z * n.z * c) + h4.x * ga + h4.y * gb + h4.z * gc;
  return 70.0 * vec3f(dot(n, h4), g);
}
// A resolved slope shrinks by f, its variance by f squared. Keep the missing
// variance in the solar lobe rather than dimming whole bands at their cutoff.
fn lostPower(f: f32) -> f32 {
  return 1.0 - f * f;
}
// Three pairs of simplex slopes. Each frequency has its own pixel filter.
// The CPU integrates their drift in the same rotating frame as q.
fn ripple(p: vec2f, foot: f32, both: bool) -> vec3f {
  let turn = mat2x2f(0.8, 0.6, -0.6, 0.8);
  var g = vec2f(0.0); var lost = 0.0; var q = p; var f = 1.7; var m = mat2x2f(1.0, 0.0, 0.0, 1.0);
  for (var o = 0; o < 3; o++) {
    let a = 1.0 - smoothstep(0.19, 0.47, foot * f);
    let b = select(a, 1.0 - smoothstep(0.19, 0.47, foot * f * 1.37), both);
    if (a > 0.0) {
      var dn = snoise(q * f + V.drift[o].xy).yz * a;
      if (!both) { dn *= 1.414214; }
      else if (b > 0.0) { dn += snoise(q * f * 1.37 + V.drift[o].zw + 17.0).yz * b; }
      g += m * dn;
    }
    lost += (lostPower(a) + lostPower(b)) * 4.4;
    q = turn * q; m = m * transpose(turn); f *= 2.3;
  }
  return vec3f(g, lost);
}
// The current carries two overlapping intervals. A gentle flow joins the
// stationary field continuously. Each interval is invisible when it restarts.
fn flowRipple(p: vec2f, foot: f32, flow: vec2f) -> vec3f {
  let carried = smoothstep(0.02, 0.25, length(flow));
  if (carried <= 0.0) { return ripple(p, foot, true); }
  let ph = fract(V.now.x / 96.0 + vec2f(0.0, 0.5));
  let w = smoothstep(vec2f(0.0), vec2f(1.0), 1.0 - abs(2.0 * ph - 1.0));
  let a = ripple(p - flow * ph.x * 1.6, foot, false);
  let b = ripple(p - flow * ph.y * 1.6 + vec2f(37.1, 11.3), foot, false);
  let run = vec3f((a.xy * w.x + b.xy * w.y) / sqrt(dot(w, w)), a.z);
  if (carried >= 1.0) { return run; }
  return mix(ripple(p, foot, true), run, carried);
}
// What the gusts make of the wind at p, `gust` its gustiness: how many times its speed (x), and how far its heading turns (y, radians), as `tp_scene::weather::gusting` has it.
fn gustsAt(p: vec2f, gust: f32) -> vec2f {
  let a = dot(p, vec2f(-0.0487174, -0.0232669)) + P.windPhase.x; let b = dot(p, vec2f(-0.0335107, -0.0077273)) + P.windPhase.y;
  let c = dot(p, vec2f(0.0190941, -0.0290014)) + P.windPhase.z; let e = dot(p, vec2f(-0.0431115, -0.0414326)) + P.windPhase.w;
  let n = 0.45 * sin(a) + 0.35 * sin(b) + 0.3 * sin(3.0 * a + c) + 0.2 * sin(5.0 * b - e);
  return vec2f(max(1.0 + gust * (n + 0.35 * (n * n - 0.22)), 0.1), 0.25 * gust * (sin(c) + sin(e)));
}
// The same world-space gust fronts as vegetation. The wind scale comes from the
// weather at this time, independent of which side of a front the camera is on.
fn rippleStrength(p: vec2f, speed: f32, exposure: f32) -> f32 {
  let front = cloudFront(p);
  let swell = clamp(mix(P.seaWind.z, P.frontExtra.y, front), 0.0, 2.5);
  let wind = mix(V.current.y, clamp(P.frontExtra.y, 0.0, 2.5), front);
  var gust = 1.0;
  if (V.current.z > 0.0) {
    // (half of what the wind does: ripples do not follow it at once)
    gust = 0.48 + 0.52 * gustsAt(p, V.current.z).x;
  }
  let open = 0.75 * swell + 0.45 * wind;
  let still = 0.24 * swell + 0.46 * wind;
  let run = smoothstep(0.02, 0.55, speed);
  let fresh = still + run * (0.65 + 0.48 * smoothstep(0.55, 2.5, speed));
  return 0.0047 * min(2.5, mix(fresh, open, exposure) * gust);
}
// The wakes at p: their slope (xy), foam (z) and height (w). Each: a ring leaving its point at the speed of waves of 1 m, wider and
// weaker as it ages, and foam where it was made fading over 3 s; a moving body leaves one every few steps (renderer.wakes): their
// rings make its wake, their foam its trail.
fn wakes(p: vec2f) -> vec4f {
  var o = vec4f(0.0);
  let now = V.now.x / 60.0;
  for (var i = 0u; i < 64u; i++) {
    if (i >= W.count.x) { break; }
    let s = W.at[i];
    let age = now - s.z;
    if (age < 0.0 || age > 6.0) { continue; }
    let dv = p - s.xy; let r = length(dv);
    let width = 0.3 + 0.25 * age;
    let q = (r - 1.25 * age) / width;
    let e = exp(-q * q) * exp(-age / 1.6) * s.w / (1.0 + r);
    let ph = 7.85 * (r - 1.25 * age);
    o += vec4f(dv / max(r, 1e-3) * e * cos(ph) * 7.85, 0.0, e * sin(ph));
    o.z += s.w * 14.0 * exp(-r * r / (0.06 + 0.12 * age)) * exp(-age / 1.2);
  }
  return o;
}
// Seen through d m of water from an eye under it (V.now.w: the eye's depth): absorbed, red first, hazed by what the water scatters
// (~25 m of sight), that light dimmer as the eye goes down.
fn underWater(c: vec3f, d: f32) -> vec3f {
  let T = exp(-d * V.underAbsorb.xyz);
  let sun = waterSun(P.eye.xyz).x;
  let lit = (P.skyLight.xyz * 0.6 + P.sunColor.xyz * max(0.0, P.sunDir.y) * 0.4 * sun) * exp(-V.now.w * V.underDim.xyz);
  return c * T + V.underOwn.xyz * lit * (vec3f(1.0) - T);
}
// Foam's texture, 0 to 1 about 0.5 (rms 0.17): gradient noise, its middle layer bent by a wider one so foam gathers in streaks and
// patches; the value noise's lattice made rows of blobs.
fn foamNoise(p: vec2f) -> f32 {
  let a = snoise(p * 0.9 + V.drift[3].xy * 0.4).x;
  let b = snoise(p * 2.3 + vec2f(0.7 * a, -0.5 * a) + V.drift[3].xy).x;
  let c = snoise(p * 6.1 + V.drift[3].zw).x;
  return clamp(0.5 + 0.75 * (0.6 * b + 0.4 * c) + 0.12 * a, 0.0, 1.0);
}
// The pixel of the image copy where world point q is seen (x < 0: off the image or behind the eye).
fn seenAt(q: vec3f, size: vec2f) -> vec2f {
  let c = V.viewProjection * vec4f(q - P.eye.xyz, 1.0);
  let uv = vec2f(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
  return select(vec2f(-1.0), uv * size, c.w > 0.0 && all(uv >= vec2f(0.0)) && all(uv < vec2f(1.0)));
}
// (a pixel's own number from 0 to 1, different each frame (P.jitter.z: the frame, of 64): interleaved gradient noise, its frames 5.588 pixels
// apart; 0.5 without the image's smoothing over frames (P.jitter.w 2), which would leave it as noise)
fn pixelNoise(pix: vec2f) -> f32 {
  if (P.jitter.w > 1.5) { return 0.5; }
  let q = pix + 5.588238 * P.jitter.z;
  return fract(52.9829189 * fract(dot(q, vec2f(0.06711056, 0.00583715))));
}
// The visible surface must lie within the step the reflected ray has just taken, with the same depth tolerance
// at every refinement. A nearer object can hide the bank from the eye without lying on the ray from the water.
fn reflectionHit(px: vec2f, point: vec3f, d: f32, span: f32) -> bool {
  let seen = abs(textureLoad(sceneCopy, vec2i(px), 0).w);
  let gap = distance(point, P.eye.xyz) - seen;
  return seen < 60000.0 && seen >= d * 0.98 && gap > 0.0 && gap <= span + seen * 0.02;
}
// Reflection of the scene in the water (phase 26.3, P.extras.y): the reflected ray from the surface walked in the image copy (screen
// space), 16 steps growing by half from a tenth of a metre plus 1 % of the distance, then 4 halvings of the step where it went behind
// what the image shows there (within the step and 2 % of that distance: a thin trunk in front of the far hills is no wall); its colour
// and how much to trust it (fading at the image's edges and toward the walk's end), 0 where it met nothing (the sky as before). Above
// the surface, the ray never meets what is seen under it (the sea floor in the copy is behind the surface at that pixel).
// The port's: the walk starts a pixel's own share of its first step further (`jitter`), different each frame: at the same steps
// everywhere, its misses made bands across the reflection; the image's smoothing over frames takes the noise.
fn waterReflection(world: vec3f, rv: vec3f, d: f32, jitter: f32) -> vec4f {
  if (P.extras.y <= 0.0 || rv.y <= 0.0) { return vec4f(0.0); }
  let size = vec2f(textureDimensions(sceneCopy));
  var s = (0.1 + d * 0.01) * (0.75 + 0.5 * jitter); var prev = 0.0;
  for (var i = 0; i < 16; i++) {
    let px = seenAt(world + rv * s, size);
    if (px.x < 0.0) { break; }
    if (reflectionHit(px, world + rv * s, d, s - prev)) {
      var a = prev; var b = s; var pb = px;
      for (var k = 0; k < 4; k++) {
        let m = (a + b) * 0.5; let pm = seenAt(world + rv * m, size);
        if (pm.x >= 0.0 && reflectionHit(pm, world + rv * m, d, m - a)) { b = m; pb = pm; } else { a = m; }
      }
      let uv = pb / size; let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
      return vec4f(textureLoad(sceneCopy, vec2i(pb), 0).xyz, smoothstep(0.0, 0.06, edge) * (1.0 - smoothstep(10.0, 16.0, f32(i))));
    }
    prev = s; s *= 1.5;
  }
  return vec4f(0.0);
}
fn mirrorHash(p: vec3i) -> f32 {
  var v = vec3u(p) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v = v ^ (v >> vec3u(16u));
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return f32(v.x >> 8u) / 16777216.0;
}
// The sky a reflected ray sees, as the sky is drawn (ray_phase42.wgsl, skyColor: its horizon's fog, the glow toward a low sun, the stars and the
// moon), without the sun's disc: the sun's highlight is the water's own (waterColor, GGX). The port's: a flat mix of fog and sky, a sunset's
// glow was not in its water.
fn mirrorSky(rd: vec3f) -> vec3f {
  if (P.fogEnd <= 0.0) { return P.sky.xyz; }
  var c = mix(fogLight(rd), P.sky.xyz, smoothstep(-0.02, 0.4, rd.y));
  let toSun = max(dot(rd, P.sun.xyz), 0.0);
  c += P.horizon.xyz * pow(toSun, 6.0) * (1.0 - smoothstep(0.0, 0.5, rd.y)) * 0.8;
  if (P.horizon.w > 0.0) {
    if (rd.y > 0.0) {
      let q = vec3i(floor(rd * 400.0)); let star = step(0.9975, mirrorHash(q));
      c += vec3f(0.6, 0.62, 0.7) * star * P.horizon.w * smoothstep(0.0, 0.2, rd.y) * (0.5 + 0.5 * mirrorHash(q + 3));
    }
    let r = acos(clamp(dot(rd, P.sunDir.xyz), -1.0, 1.0)) / 0.021; let disc = smoothstep(1.0, 0.9, r);
    c = mix(c, vec3f(0.82, 0.85, 0.94) * (0.7 + 0.3 * sqrt(max(0.0, 1.0 - r * r))) * 1.5, disc * P.horizon.w);
    c += vec3f(0.5, 0.55, 0.7) * 0.06 * exp(-r * 0.3) * P.horizon.w;
  }
  return c;
}
// Analytical cloud reflection fallback when foreground trees/hills occlude the sky in `sceneCopy`
// (or when `rv` projects off-screen), preventing tree-shaped cloudless cutouts/ghosts on water.
fn mirrorClouds(world: vec3f, rv: vec3f, sky: vec3f) -> vec3f {
  if (P.clouds.w <= 0.0 || rv.y <= 0.005) { return sky; }
  let hitY = max(P.cloudShape.x - world.y, 100.0);
  let on = world.xz + rv.xz / max(rv.y, 0.05) * hitY;
  let g = clamp((on - P.cloudGridAt.xy) / P.cloudGridAt.z, vec2f(0.0), vec2f(31.0 - 0.001));
  let c0 = floor(g); let f = g - c0; let u = f * f * (3.0 - 2.0 * f);
  let idx = i32(c0.x) + i32(c0.y) * 32;
  let k = P.cloudGrid[idx];
  let n = mix(mix(k.x, k.y, u.x), mix(k.z, k.w, u.x), u.y);
  let fr = cloudFront(on);
  let cover = mix(P.clouds.x, P.frontTo.x, fr);
  let edge = cloudEdge(cover);
  let cov = smoothstep(edge - 0.08, edge + 0.16, n) * smoothstep(0.01, 0.12, rv.y);
  let storm = mix(P.clouds.z, P.frontTo.y, fr);
  let dayDim = mix(0.16, 1.0, P.daylight);
  let lit = (P.sunColor.xyz * max(P.sunDir.y, 0.08) * 0.85 * mix(0.10, 1.0, P.daylight) + P.skyLight.xyz * 0.65) * dayDim;
  let cloudCol = mix(lit * 1.15, P.skyLight.xyz * 0.35 * dayDim + vec3f(0.05, 0.06, 0.08) * dayDim, clamp(storm * 0.85 + fr * 0.35, 0.0, 0.92));
  return mix(sky, cloudCol, cov * P.clouds.w);
}
// The sky a reflected ray sees: read in `sceneCopy` where it shows unoccluded sky, else analytical `mirrorClouds`
// so trees in front of the sky never punch cloudless holes/ghosts into cloud reflections.
fn skyInImage(world: vec3f, rv: vec3f, sky: vec3f) -> vec3f {
  if (P.clouds.w <= 0.0 || P.extras.y <= 0.0 || rv.y <= 0.0) { return sky; }
  let fallback = mirrorClouds(world, rv, sky);
  let c = V.viewProjection * vec4f(rv * 4000.0, 1.0);
  if (c.w <= 0.0) { return fallback; }
  let uv = vec2f(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
  if (any(uv < vec2f(0.0)) || any(uv >= vec2f(1.0))) { return fallback; }
  let size = textureDimensions(sceneCopy);
  let s = textureLoad(sceneCopy, clamp(vec2i(uv * vec2f(size)), vec2i(0), vec2i(size) - 1), 0);
  let screenSky = select(fallback, s.xyz, abs(s.w) >= 60000.0);
  return mix(fallback, screenSky, smoothstep(0.015, 0.12, rv.y));
}
// A pixel's footprint on the water at distance d seen along view (m): across the view, lengthened toward a grazing angle by the root
// of its sine (along the view it grows by the sine itself: the swell would be gone at the horizon, phase 30h.5).
fn waterFoot(d: f32, view: vec3f) -> f32 {
  return d * 2.0 * P.fov / P.resolution.y / sqrt(max(abs(view.y), 0.1));
}
// The sun mirrored by the water (the port's): GGX's microfacets, their roughness α² the calm water's (0.01²) plus what the pixel's ripples
// and waves too fine for it make (rough), plus the sun's own disc (0.03 rad: its half vector 0.015), Smith's shadowing, Schlick's Fresnel.
// (0.025² and the whole disc's 0.03² spread it over 4 times the angle it covers: a dull grey where the sun's path glitters) pow(n·h, 300) was one width
// near and far: a hard dot shimmering pixel to pixel far away, where the sea's waves are gone to a flat mirror.
fn sunGlint(n: vec3f, view: vec3f, rough: f32) -> f32 {
  let l = P.sunDir.xyz;
  let nl = dot(n, l); let nv = max(dot(n, view), 1e-3);
  if (nl <= 0.0) { return 0.0; }
  let a2 = clamp(0.0001 + 0.000225 + rough, 0.0, 0.6);
  let h = normalize(view + l); let nh = max(dot(n, h), 0.0);
  let dd = nh * nh * (a2 - 1.0) + 1.0;
  let D = a2 / (3.14159265 * dd * dd);
  let G = 4.0 * nv * nl / ((nv + sqrt(a2 + (1.0 - a2) * nv * nv)) * (nl + sqrt(a2 + (1.0 - a2) * nl * nl)));
  let F = 0.02 + 0.98 * pow(1.0 - max(dot(h, view), 0.0), 5.0);
  return D * G * F / (4.0 * nv);
}
fn waterColor(world: vec3f, surface: vec3f, pix: vec2f, crest: f32) -> WaterOut {
  return waterShade(world, surface, pix, crest, vec2f(0.0), 0.0, 0.0, 0.0, false, 0.0);
}
// The current drawn (the port's): streaks of gradient noise along the flow (m/s), 9 a metre across, 3 + 5 × its speed times longer along it,
// carried with it; -1 to 1 about
// 0 (rms 0.3). The noise in the flow's own frame, its origin each 2 m tile's centre, the four tiles around p mixed: from one origin, the frame
// turned a little with the flow made the noise far from it swirl. Two copies carried 1.6 s each, as the ripples.
fn currentStreaks(p: vec2f, flow: vec2f) -> f32 {
  let s = length(flow);
  let dir = flow / max(s, 1e-4); let side = vec2f(-dir.y, dir.x);
  let long = 3.0 + 5.0 * min(s, 3.0);
  let t = fract(V.now.x / 60.0 / 1.6 + vec2f(0.0, 0.5)); let wt = 1.0 - abs(2.0 * t - 1.0);
  let g = p * 0.5 - 0.5; let c0 = floor(g); let fw = g - c0;
  var sum = 0.0; var norm = 0.0;
  for (var j = 0; j < 4; j++) {
    let ij = vec2f(f32(j & 1), f32(j >> 1));
    let w = mix(1.0 - fw.x, fw.x, ij.x) * mix(1.0 - fw.y, fw.y, ij.y);
    let centre = (c0 + ij + 0.5) * 2.0;
    let seed = vec2f(whash(c0 + ij), whash(c0 + ij + 7.31)) * 97.0;
    for (var k = 0; k < 2; k++) {
      let q = p - centre - flow * t[k] * 1.6;
      let l = vec2f(dot(q, side) * 9.0, dot(q, dir) * 9.0 / long);
      sum += w * wt[k] * snoise(l + seed + 0.17 * V.drift[0].xy + f32(k) * vec2f(41.3, 17.9)).x;
      norm += w * w * wt[k] * wt[k];
    }
  }
  return sum / sqrt(max(norm, 1e-4));
}
// The water's colour at world, its surface's normal `surface` (the sea's waves' or a column's), `crest` its height on a wave (negative for
// river water, down to -1 at full silt), `flow` its run (m/s), `rough` the slope variance lost below a pixel, `current` 1 to draw its current,
// `surf` foam near rocks, `marine` enables beach lapping, `exposure` blends the common ripples towards those of the open sea.
fn waterShade(world: vec3f, surface: vec3f, pix: vec2f, crest: f32, flow: vec2f, rough: f32, current: f32, surf: f32, marine: bool, exposure: f32) -> WaterOut {
  var o: WaterOut;
  let d = distance(world, P.eye.xyz);
  let now = V.now.x / 60.0;
  let view = normalize(P.eye.xyz - world);
  let wk = wakes(world.xz);
  let rp = flowRipple(world.xz, waterFoot(d, view), flow);
  let lively = rippleStrength(world.xz, length(flow), exposure);
  let r = rp.xy * lively + wk.xy;
  // Project slopes into the view. A camera turn keeps refraction attached to
  // the same world direction above and below the waterline.
  let bend = vec2f(dot(r, P.right.xz), -dot(r, P.up.xz));
  let pixelScale = clamp(P.resolution.y / 1080.0, 0.5, 2.0);
  // (the eye out of the water, a normal turned away from it (the back of a wave at a grazing angle): turned toward the eye, the
  // surface seen from above; it was drawn as seen from under the water, dark patches, phase 30h.3)
  let nv = dot(view, surface);
  let n0 = select(surface, normalize(surface + view * (0.05 - nv)), V.now.w <= 0.0 && nv < 0.05);
  let n = normalize(n0 + vec3f(-r.x, 0.0, -r.y));
  // (the waves too fine for the pixel, their slopes' variance `lost`: of their facets, those turned toward the eye are seen more than those
  // turned away, so the mirror's Fresnel is theirs, at a steeper angle than the flat mean's (1.25 σ of the slope along the view), and the sky
  // they mirror is higher up (twice that). The port's: a grazing sea far away mirrored the horizon's haze at almost 1, as pale as the sky
  // over it, and its horizon was gone)
  let lost = rough + rp.z * lively * lively;
  let tilt = 1.25 * sqrt(lost * 0.5);
  let nvF = clamp(dot(n, view), 0.0, 1.0);
  let f = 0.02 + 0.98 * pow(1.0 - min(sqrt(nvF * nvF + tilt * tilt), 1.0), 5.0);
  let size = vec2i(textureDimensions(sceneCopy));
  let here = textureLoad(sceneCopy, clamp(vec2i(pix), vec2i(0), size - 1), 0);
  // Seen from under the water: what is over the surface through its window (refracted; beyond 48.6° the surface is a mirror of the
  // water, total reflection), then the water between the eye and the surface.
  if (V.now.w > 0.0 || dot(view, n0) < 0.0) {
    let t = refract(-view, -n, 1.33);
    var over = V.underOwn.xyz * (P.skyLight.xyz * 0.6 + P.sunColor.xyz * max(0.0, P.sunDir.y) * 0.4);
    if (dot(t, t) > 1e-4) {
      let up = textureLoad(sceneCopy, clamp(vec2i(pix) + vec2i(clamp(bend * 300.0, vec2f(-24.0), vec2f(24.0)) * pixelScale), vec2i(0), size - 1), 0);
      let fu = 0.02 + 0.98 * pow(1.0 - clamp(dot(n, t), 0.0, 1.0), 5.0);
      over = mix(select(here.xyz, up.xyz, abs(up.w) >= d), over, fu);
    }
    o.color = vec4f(underWater(over, d), 1.0);
    o.light = vec4f(0.0);
    return o;
  }
  // (at most 24 pixels at 1080 lines: the wakes' steep rings moved the image under them by 160)
  let off = vec2i(clamp(bend * min(max(0.0, abs(here.w) - d), 1.0) * 400.0, vec2f(-24.0), vec2f(24.0)) * pixelScale);
  var behind = textureLoad(sceneCopy, clamp(vec2i(pix) + off, vec2i(0), size - 1), 0);
  // (looked up on something just under the surface, a hull: moved less, as deep as that is; the hull was smeared over the water)
  let deep = max(0.0, abs(here.w) - d);
  if (abs(behind.w) - d < deep * 0.5) { behind = textureLoad(sceneCopy, clamp(vec2i(pix) + vec2i(vec2f(off) * clamp((abs(behind.w) - d) / max(deep, 1e-3), 0.0, 1.0)), vec2i(0), size - 1), 0); }
  if (abs(behind.w) < d) { behind = here; }
  // (a river's water, crest < 0: turbid, greener; 40 cm of clear water over its gravel did not show)
  let river = clamp(-crest, 0.0, 1.0);
  // (a river far away, the port's: its bed drawn by the terrain's coarse bricks comes up through 40 cm of water, and the shore's fade took
  // its sky away: a grey line like its gravel. V.drift[5].w 1: some water over the bed whatever its bricks say, and the sky in it)
  let over = max(0.0, abs(here.w) - d) * abs(view.y);
  let far = river * V.drift[5].w * mix(0.5 * smoothstep(0.01, 0.12, over), 1.0, smoothstep(12.0, 90.0, d));
  let sigma = V.absorb.xyz + river * V.silt.xyz;
  // (the port's: the bed is lit through the water over it too, its depth, before it is seen through the water's path to the eye: sand turns
  // turquoise and fades to the deep blue as the water deepens; seen through the path alone, a shallow bed kept its own colour. Clear water's
  // absorption only on the way down: a river's silt is in its path already)
  let path = max(far * 0.6 / max(view.y, 0.15), abs(behind.w) - d);
  let T = exp(-path * sigma);
  let down = exp(-min(path * max(abs(view.y), 0.05), 30.0) * mix(V.absorb.xyz, V.riverDown.xyz, river));
  let sunNow = waterSun(world);
  let sun = sunNow.x;
  let lit = P.skyLight.xyz * 0.6 + P.sunColor.xyz * max(0.0, P.sunDir.y) * 0.4 * sun;
  var under = behind.xyz * T * down + mix(V.own.xyz, V.riverOwn.xyz, river) * lit * (vec3f(1.0) - T);
  // (the sun through a thin crest seen against it: green light)
  under += V.crestOwn.xyz * P.sunColor.xyz * sun * pow(max(0.0, dot(-view, P.sunDir.xyz) * 0.5 + 0.5), 4.0) * clamp(crest, 0.0, 1.0);
  let rv = reflect(-view, n);
  let rs = normalize(vec3f(rv.x, select(rv.y, sqrt(rv.y * rv.y + 4.0 * tilt * tilt), rv.y > 0.0), rv.z));
  let sky = mirrorSky(rs);
  // (the scene reflected where the walk in the image met it, the sky elsewhere)
  let seen = waterReflection(world, rv, d, pixelNoise(pix));
  let mirrored = mix(skyInImage(world, rs, sky), seen.xyz, seen.w) + flashMirror(world, rv);
  // (a shore: the reflection and the glint fade where the water is thin, over a band widening with the distance; at a grazing
  // angle far away, the coarse terrain's steps through the surface made a checkerboard of sky and sand)
  let thick = max(0.0, abs(here.w) - d);
  let shore = max(smoothstep(0.0, 0.02 + d * 0.003, thick * max(abs(view.y), 0.02)), far);
  // (4 times GGX's: the sun's colour is the light the ground takes from it, about a quarter of its real share against the sky's; the port's
  // pow(·, 300) × 4 had 4 times GGX's energy over its lobe too. Without it, the glitter of the ripples was a dull grey)
  let glint = P.sunColor.xyz * 4.0 * sunGlint(n, view, lost) * sunNow.y * shore;
  // Foam: lapping on the shore (where the water is under ~30 cm, in bands coming in with the waves), whitecaps on the highest
  // crests, the wakes', a river's where it runs fast down a slope; broken by noise, gone far away (it would shimmer).
  // (its noises worked out only where foam can be: within 160 m, on the shore's last 22.5 cm, a crest high enough within 60 m, a wake, a
  // river's rapids; the same foam, without five gradient noises a pixel over all the water else)
  var foam = 0.0;
  let depth = thick * max(abs(view.y), 0.05);
  let fast = smoothstep(2.0, 3.5, length(flow));
  // (the current: faint streaks from 5 cm/s, brighter past 2.5 m/s, never as white as foam (at 1.6 and 3.5 to 1, short white dashes like rain);
  // gone as its streaks come under the pixel)
  var streak = 0.0;
  let speed = length(flow);
  if (current > 0.0 && speed > 0.05 && d < 80.0) {
    let seen = 1.0 - smoothstep(0.04, 0.11, waterFoot(d, view));
    if (seen > 0.0) {
      streak = smoothstep(0.3, 0.75, currentStreaks(world.xz, flow)) * smoothstep(0.05, 0.4, speed) * (0.25 + 0.35 * smoothstep(0.5, 2.5, speed)) * seen;
    }
  }
  // Only the sea laps. A shallow lake and the still reaches of a river stay clear.
  let laps = marine && depth < 0.225 && here.w < 60000.0 && P.seaWind.z > 0.0;
  foam = streak;
  if (d < 160.0 && (laps || (crest > 0.85 && d < 60.0) || wk.z > 0.0 || fast > 0.0 || surf > 0.0)) {
    let foamN = foamNoise(world.xz);
    if (laps) {
      // (a band at a constant phase: its depth goes down with time, toward the shore; "- now" took them out to sea, phase 30h.6. The port's:
      // its phase and its reach changing along the shore, and gaps between its stretches; at one phase all along it, its bands were rows of
      // stripes. Its reach 0.18 × 0.75 to 1.25: none past 22.5 cm)
      let along = snoise(world.xz * 0.09 + V.drift[4].zw);
      let lap = 0.5 + 0.5 * sin(depth * 18.0 + V.drift[5].z + foamN * 3.0 + along.x * 3.5);
      let reach = 0.18 * (0.75 + 0.5 * snoise(world.xz * 0.23 - V.drift[4].zw).x);
      let stretch = smoothstep(-0.35, 0.25, along.x + 0.15);
      foam += (1.0 - smoothstep(0.0, reach, depth)) * smoothstep(0.45, 0.8, lap * 0.6 + foamN * 0.6) * stretch;
    }
    foam += smoothstep(0.85, 1.15, crest) * smoothstep(0.55, 0.8, foamN) * (1.0 - smoothstep(25.0, 60.0, d));
    foam += clamp(wk.z, 0.0, 1.0) * smoothstep(0.25, 0.65, foamN + 0.2);
    // (against a rock: whole at its foot, then holes in it, then its last streaks)
    // (and nothing where there is hardly any: the noise's peaks alone were white dots, metres away from the shore)
    if (surf > 0.0) { let least = 0.95 - 1.2 * surf + 0.3 * (1.0 - smoothstep(0.0, 0.35, surf)); foam += 0.9 * smoothstep(least, least + 0.3, foamN + 0.25); }
    // (a river's rapids, the port's: white where its water runs over 2 m/s, in streaks carried with it)
    if (fast > 0.0) {
      let t = fract(now / 1.6 + vec2f(0.0, 0.5)); let w = 1.0 - abs(2.0 * t - 1.0);
      let streak = foamNoise(world.xz - flow * t.x * 1.6) * w.x + foamNoise(world.xz - flow * t.y * 1.6 + vec2f(13.7, 5.1)) * w.y;
      foam += fast * smoothstep(0.5, 0.8, streak) * (1.0 - smoothstep(30.0, 90.0, d));
    }
    foam = clamp(foam, 0.0, 0.9) * (1.0 - smoothstep(60.0, 160.0, d));
  }
  foam = min(foam, 0.9);
  let white = (P.skyLight.xyz * 0.8 + P.sunColor.xyz * max(0.0, P.sunDir.y) * 0.7 * sun) * 0.9;
  let water = mix(under, mirrored * 0.9, max(f * shore, far * 0.28)) + glint;
  o.color = vec4f(curtained(atmosphere(mix(water, white, foam), -view, d), pix, world), 1.0);
  o.light = vec4f(0.0);
  return o;
}
struct Water { @builtin(position) position: vec4f, @location(0) world: vec3f, @location(1) normal: vec3f, @location(2) fall: f32, @location(3) foot: f32, @location(4) depth: f32, @location(5) current: vec2f };
@vertex fn vs(@builtin(vertex_index) v: u32, @location(0) a0: vec4f, @location(1) a1: vec4f, @location(2) a2: vec4f) -> Water {
  return column(v, a0, a1, a2, vec4f(0.0), vec4f(0.0));
}
// The columns with their current drawn (`WaterPassGpu::flow`): their corners' velocities, a3: x0 z0, x1 z0, a4: x0 z1, x1 z1 (half floats).
@vertex fn vs_flow(@builtin(vertex_index) v: u32, @location(0) a0: vec4f, @location(1) a1: vec4f, @location(2) a2: vec4f, @location(3) a3: vec4f, @location(4) a4: vec4f) -> Water {
  return column(v, a0, a1, a2, a3, a4);
}
fn column(v: u32, a0: vec4f, a1: vec4f, a2: vec4f, a3: vec4f, a4: vec4f) -> Water {
  var o: Water;
  o.position = vec4f(0.0, 0.0, 0.0, 1.0); o.world = vec3f(0.0); o.normal = vec3f(0.0, 1.0, 0.0); o.fall = 0.0; o.current = vec2f(0.0);
  // (at the foot of a waterfall: its depth + 100)
  // (on its face, the port's: its depth + 200)
  let step = a1.z > 150.0;
  o.foot = select(0.0, 1.0, a1.z > 50.0 && !step);
  o.depth = a1.z - o.foot * 100.0 - select(0.0, 200.0, step);
  if (a1.z <= 0.0) { return o; }
  let face = v / 6u; let k = v % 6u;
  let u = select(0.0, 1.0, k == 1u || k == 2u || k == 4u);
  let t = select(0.0, 1.0, k == 2u || k == 4u || k == 5u);
  let c = a2.w; let x = a0.x; let z = a0.y;
  var p = vec3f(0.0); var n = vec3f(0.0, 1.0, 0.0);
  if (face == 0u) {
    // (corners x0 z0, x1 z0, x0 z1, x1 z1: a0.z, a0.w, a1.x, a1.y)
    p = vec3f(x + u * c, mix(mix(a0.z, a0.w, u), mix(a1.x, a1.y, u), t), z + t * c);
    // (its velocity at the corners, a3: x0 z0, x1 z0, a4: x0 z1, x1 z1, the physics' (`ShallowWater::column_velocity`'s means))
    o.current = mix(mix(a3.xy, a3.zw, u), mix(a4.xy, a4.zw, u), t);
    n = normalize(vec3f(-(a0.w - a0.z + a1.y - a1.x) * 0.5, c, -(a1.x - a0.z + a1.y - a0.w) * 0.5));
    // (a sheet down a rock face: falling water too)
    o.fall = select(0.0, 1.0, n.y < 0.75);
    // (the port's: the top of a column whose water falls from its side, the steps of a cascade: white as its curtains, not bare rock between)
    let low = min(min(a1.w, a2.x), min(a2.y, a2.z));
    if (step || (V.drift[5].w > 0.0 && low < max(max(a0.z, a0.w), max(a1.x, a1.y)) - 0.24)) { o.fall = 1.0; p.y += 0.04; }
  } else {
    // (sides +x, -x, +z, -z: along the edge (u), from its bottom to the edge (t))
    var top0 = a0.z; var top1 = a0.w; var b = a2.z; var e0 = vec3f(x, 0.0, z); var e1 = vec3f(x + c, 0.0, z); n = vec3f(0.0, 0.0, -1.0);
    var v0 = a3.xy; var v1 = a3.zw;
    if (face == 1u) { top0 = a0.w; top1 = a1.y; b = a1.w; e0 = vec3f(x + c, 0.0, z); e1 = vec3f(x + c, 0.0, z + c); n = vec3f(1.0, 0.0, 0.0); v0 = a3.zw; v1 = a4.zw; }
    else if (face == 2u) { top0 = a0.z; top1 = a1.x; b = a2.x; e0 = vec3f(x, 0.0, z); e1 = vec3f(x, 0.0, z + c); n = vec3f(-1.0, 0.0, 0.0); v0 = a3.xy; v1 = a4.xy; }
    else if (face == 3u) { top0 = a1.x; top1 = a1.y; b = a2.y; e0 = vec3f(x, 0.0, z + c); e1 = vec3f(x + c, 0.0, z + c); n = vec3f(0.0, 0.0, 1.0); v0 = a4.xy; v1 = a4.zw; }
    o.current = mix(v0, v1, u);
    if (b >= max(top0, top1) - 0.002) { return o; }
    p = mix(e0, e1, u);
    // (its bottom never over its top at either end: a top corner under the bottom twisted the side into two triangles, phase 30h.2)
    let top = mix(top0, top1, u);
    o.fall = max(top0, top1) - b;
    // Only push sheer vertical cliff curtains (`!step && o.fall > 0.25`) slightly proud of 1 cm rock faces;
    // sloped cascade steps (`step == true`) lift face 0 by +0.04, so match their skirt top (+0.045) flush without outward shove.
    let sheer = !step && o.fall > 0.25;
    let topEdge = top + select(0.0, 0.045, step);
    let bot = min(b, top) - select(0.0, 0.05, o.fall > 0.15);
    p.y = mix(bot, topEdge, t);
    if (sheer) { p += n * 0.04; }
  }
  // (far away, the port's: nearer in depth than they are, at the same pixel, by what the terrain's coarse bricks may rise over their bed)
  let e = p - P.eye.xyz; let d = max(length(e), 1e-3);
  let farOver = V.drift[5].w * smoothstep(40.0, 160.0, d) * min(0.006 / max(abs(e.y) / d, 0.05), 0.12);
  let over = max(farOver, select(0.0, 0.008, o.fall > 0.15));
  o.position = V.viewProjection * vec4f(e * (1.0 - over), 1.0);
  o.world = p; o.normal = n;
  return o;
}
// A fall's streaks at `p`, height `y`, along its face `t` (0 to 1). Their place is told from an anchor each 32 m, two of them mixed over 2 m
// half way: told from the world's origin, a face that turns a little from a cell to the next moved them by metres, kilometres away (a wall of
// bricks).
fn fallStreaks(p: vec2f, y: f32, t: vec2f) -> f32 {
  let g = p / 32.0; let c = floor(g); let f = clamp((g - c - 0.5) * 16.0 + 0.5, vec2f(0.0), vec2f(1.0));
  var sum = 0.0;
  for (var k = 0; k < 4; k++) {
    let ij = vec2f(f32(k & 1), f32(k >> 1u)); let m = mix(1.0 - f, f, ij); let w = m.x * m.y;
    if (w <= 0.0) { continue; }
    let at = dot(p - (c + ij) * 32.0, t); let a = at + 0.25 * snoise(vec2f(at * 0.8, y * 0.3)).x;
    sum += w * (snoise(vec2f(a * 6.0, y * 0.9 + V.drift[4].x)).x * 0.65 + snoise(vec2f(a * 17.0, y * 2.0 + V.drift[4].y)).x * 0.35);
  }
  return 0.5 + 0.5 * sum;
}
@fragment fn fs(i: Water) -> WaterOut {
  if (inHull(i.world)) { discard; }
  // (a column's side or top seen from its back, the eye out of the water: never seen through the water, phase 30h.3; drawn as seen
  // from under the water, dark triangles at a river's mouth)
  if (V.now.w <= 0.0 && dot(P.eye.xyz - i.world, i.normal) < 0.0) { discard; }
  // (its run, the port's: down its surface's slope at Manning's speed, depth^(2/3) √slope / n (V.swell.y: the world's n), at most 4 m/s; a
  // column's side none)
  let nn = normalize(i.normal);
  let tilt = length(nn.xz);
  var flow = vec2f(0.0);
  if (nn.y > 0.3 && tilt > 1e-4) { flow = nn.xz / tilt * min(pow(max(i.depth, 0.02), 0.6667) * sqrt(tilt / nn.y) / V.swell.y, 4.0); }
  // (its current drawn, V.current.x: the physics' own velocities, a dug channel's or a spring's as they run, not a guess from the slope; on
  // its top only, its falls' sides keep their streaks)
  let current = select(0.0, V.current.x, nn.y > 0.5);
  if (V.current.x > 0.0) { flow = i.current; }
  // (at the foot of a waterfall: foam, as on a high crest)
  var o = waterShade(i.world, nn, i.position.xy, select(-1.0, 1.15, i.foot > 0.5), flow, 0.0, current, 0.0, false, 0.0);
  // A waterfall (a side over 15 cm): white streaks falling over the water seen through it.
  if (i.fall > 0.15) {
    // (along its face, the port's: across the side's normal; x + z was flat on a fall facing the diagonal. Gradient noise, its streaks
    // wavering: the value noise's lattice made rows of panels, a cardboard fall)
    let nh = nn.xz;
    let t = select(vec2f(0.7071, 0.7071), vec2f(-nh.y, nh.x) / max(length(nh), 1e-4), dot(nh, nh) > 0.01);
    let s = fallStreaks(i.world.xz, i.world.y, t);
    let sun = waterSun(i.world).x;
    let white = (P.skyLight.xyz * 0.8 + P.sunColor.xyz * max(0.0, P.sunDir.y) * 0.7 * sun) * 0.9;
    // (through the fog and the curtains as the water under it, session 94: mixed in after them, the streaks of a far fall stood out of the fog)
    let d = distance(i.world, P.eye.xyz);
    let seen = curtained(atmosphere(white, (i.world - P.eye.xyz) / max(d, 1e-4), d), i.position.xy, i.world);
    let foamW = select(0.42 + 0.52 * smoothstep(0.25, 0.75, s), 0.58 + 0.36 * smoothstep(0.25, 0.75, s), abs(nn.y) > 0.5);
    o.color = vec4f(mix(o.color.xyz, seen, foamW), 1.0);
  }
  return o;
}
// A standing river (the port's: `standing_rivers.rs`, a relief's river whose water the world does not step: kilometres of it): one segment
// an instance, its middle and the two ends its joints leave it, its surface over the bed as the relief digs it (`river_place`). Cut by the
// image's distances, as the far sea, with room for the terrain's coarse bricks.
struct River {
  @builtin(position) position: vec4f, @location(0) world: vec3f,
  @location(1) @interpolate(flat) a: vec4f, @location(2) @interpolate(flat) b: vec4f, @location(3) @interpolate(flat) joints: vec4f,
  @location(4) @interpolate(flat) middle: vec2f, @location(5) @interpolate(flat) joins: vec4f
};
// Signed grade and speed travel together. The centres retain Manning's speed for 60 cm of water.
fn channelSpeed(grade: f32, manning: f32) -> f32 {
  return select(-1.0, 1.0, grade >= 0.0) * clamp(0.71 * sqrt(abs(grade)) / manning, 0.3, 3.0);
}
fn channelBlend(along: f32, reach: f32) -> f32 {
  let u = clamp(along / max(reach, 1e-4), 0.0, 1.0);
  return u * u * (3.0 - 2.0 * u);
}
// A free end without an adjacent lake or sea keeps the channel's rates.
// Only at a free end does its second input carry a still-water flag.
fn channelJoint(direction: vec2f, gradeOrStill: f32, middle: vec2f, manning: f32) -> vec2f {
  if (dot(direction, direction) == 0.0) { return middle * (1.0 - gradeOrStill); }
  return 0.5 * (middle + vec2f(gradeOrStill, channelSpeed(gradeOrStill, manning)));
}
fn channelSilt(linked: bool, endpointSpeed: f32, blend: f32) -> f32 {
  return select(1.0, blend, !linked && endpointSpeed == 0.0);
}
@vertex fn vs_river(@builtin(vertex_index) v: u32, @location(0) a0: vec4f, @location(1) a1: vec4f, @location(2) a2: vec4f, @location(3) grades: vec2f) -> River {
  var o: River;
  let part = v / 6u; let k = v % 6u;
  let u = select(0.0, 1.0, k == 1u || k == 2u || k == 4u);
  let side = select(-1.0, 1.0, k == 2u || k == 4u || k == 5u);
  let along = a1.xy - a0.xy; let l = max(length(along), 1e-3); let dir = along / l;
  // (a0: x, z, the water's level, half its width; a1: the other end, half its width there: 0, the same as here, a scene's river over its bed alone;
  // under 0, a strip of a lake, without the round ends of a river's joints)
  let there = select(a0.w, a1.w, a1.w > 0.0); let ends = select(1.0, 0.0, a1.w < 0.0);
  var s = u * l; var y = mix(a0.z, a1.z, u); var wide = mix(a0.w, there, u);
  if (part == 0u) { s = (u - 1.0) * a0.w * ends; y = a0.z; wide = a0.w; }
  if (part == 2u) { s = l + u * there * ends; y = a1.z; wide = there; }
  let p = a0.xy + dir * s + vec2f(-dir.y, dir.x) * side * wide;
  o.world = vec3f(p.x, y, p.y); o.a = a0; o.b = a1; o.joints = a2;
  let grade = (a0.z - a1.z) / l;
  o.middle = vec2f(grade, channelSpeed(grade, V.swell.y));
  // Both sides agree even where a steep reach meets a flat one.
  o.joins = vec4f(channelJoint(a2.xy, grades.x, o.middle, V.swell.y),
                  channelJoint(a2.zw, grades.y, o.middle, V.swell.y));
  o.position = V.viewProjection * vec4f(o.world - P.eye.xyz, 1.0);
  o.position.z = 0.0;
  return o;
}
@fragment fn fs_river(i: River) -> WaterOut {
  let p = i.world.xz; let ab = i.b.xy - i.a.xy;
  let lake = i.b.w < 0.0;
  var t = dot(p - i.a.xy, ab) / max(dot(ab, ab), 1e-6);
  if (t < 0.0) { if (dot(p - i.a.xy, i.joints.xy) < 0.0) { discard; } t = 0.0; }
  if (t > 1.0) { if (dot(p - i.b.xy, i.joints.zw) > 0.0) { discard; } t = 1.0; }
  if (distance(p, i.a.xy + t * ab) > select(i.a.w, mix(i.a.w, i.b.w, t), i.b.w > 0.0) || inHull(i.world)) { discard; }
  let e = P.eye.xyz - i.world; let d = length(e); let down = abs(e.y) / max(d, 1e-3);
  let seen = abs(textureLoad(sceneCopy, vec2i(i.position.xy), 0).w);
  let room = 0.0015 + smoothstep(40.0, 160.0, d) * min(0.006 / max(down, 0.05), 0.12);
  // (ground far under its level is not its bed: the surface would hang over a hollow)
  if (seen < d * (1.0 - room) || (i.b.w == 0.0 && (seen - d) * down > 2.0 + d * 0.01)) { discard; }
  if (lake) { return waterShade(i.world, vec3f(0.0, 1.0, 0.0), i.position.xy, 0.0, vec2f(0.0), 0.0, 0.0, 0.0, false, 0.0); }
  let lengthM = max(length(ab), 1e-3);
  let dir = ab / lengthM;
  let tangentIn = dir + i.joints.xy;
  let tangentOut = dir + i.joints.zw;
  let axis = mix(tangentIn / max(length(tangentIn), 0.1), tangentOut / max(length(tangentOut), 0.1), smoothstep(0.0, 1.0, t));
  let tangent = axis / max(length(axis), 0.25);
  let start = t < 0.5;
  let joint = select(i.joints.zw, i.joints.xy, start);
  let width = select(i.b.w, i.a.w, start || i.b.w <= 0.0);
  let reach = min(0.5 * lengthM, clamp(2.0 * width, 1.0, 6.0));
  let blend = channelBlend(min(t, 1.0 - t) * lengthM, reach);
  // A tributary's round cap remains running water. A joint where opposite
  // currents cancel retains its silt too, even though its speed is zero.
  let endpoint = select(i.joins.zw, i.joins.xy, start);
  let river = channelSilt(dot(joint, joint) > 0.0, endpoint.y, blend);
  let rates = mix(endpoint, i.middle, blend);
  let normal = normalize(vec3f(tangent.x * rates.x, 1.0, tangent.y * rates.x));
  return waterShade(i.world, normal, i.position.xy, -river, tangent * rates.y, 0.0, V.current.x, 0.0, false, 0.0);
}
