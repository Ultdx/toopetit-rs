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
struct View { viewProjection: mat4x4f, now: vec4f, mask: vec4f, shore: vec4f, waves: array<vec4f, 3>, drift: array<vec4f, 6>, farSea: vec4f };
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
// (value noise and its gradient, quintic)
fn vnoise(p: vec2f) -> vec3f {
  let i = floor(p); let f = p - i;
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  let a = whash(i); let b = whash(i + vec2f(1.0, 0.0)); let c = whash(i + vec2f(0.0, 1.0)); let e = whash(i + vec2f(1.0, 1.0));
  let k1 = b - a; let k2 = c - a; let k4 = a - b - c + e;
  return vec3f(a + k1 * u.x + k2 * u.y + k4 * u.x * u.y, du * vec2f(k1 + k4 * u.y, k2 + k4 * u.x));
}
// Small ripples: the slope of two layers of value noise, 3 octaves each, one drifting with the wind at the speed of its waves, the
// other across it (sliding alone, a pattern is seen to move as one sheet); octaves turned from each other.
// Each octave fades as its cells come under 2 to 4 of the pixel's footprint (foot, m; phase 30h.5: by 20 to 80 m from the eye, the
// sea was a mirror past them).
fn ripple(p: vec2f, foot: f32) -> vec2f {
  // (the wind's direction turned by the weather's, phase 32.1)
  let w0 = vec2f(0.95534, 0.29552);
  let w = vec2f(w0.x * P.seaWind.x - w0.y * P.seaWind.y, w0.y * P.seaWind.x + w0.x * P.seaWind.y);
  let c = vec2f(-w.y, w.x);
  let turn = mat2x2f(0.8, 0.6, -0.6, 0.8);
  var g = vec2f(0.0); var q = p; var f = 1.7; var m = mat2x2f(1.0, 0.0, 0.0, 1.0);
  for (var o = 0; o < 3; o++) {
    let speed = sqrt(9.81 / (6.2832 * f));
    let fade = 1.0 - smoothstep(0.25, 0.5, foot * f);
    g += m * (vnoise(q * f + V.drift[o].xy).yz + vnoise(q * f * 1.37 + V.drift[o].zw + 17.0).yz) * 0.016 * fade * min(mix(P.seaWind.z, P.frontExtra.y, cloudFront(p)), 2.5);
    q = turn * q; m = m * transpose(turn); f *= 2.3;
  }
  return g;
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
  let T = exp(-d * vec3f(0.48, 0.18, 0.15));
  let sun = waterSun(P.eye.xyz).x;
  let lit = (P.skyLight.xyz * 0.6 + P.sunColor.xyz * max(0.0, P.sunDir.y) * 0.4 * sun) * exp(-V.now.w * vec3f(0.21, 0.06, 0.045));
  return c * T + vec3f(0.02, 0.09, 0.11) * lit * (vec3f(1.0) - T);
}
fn foamNoise(p: vec2f) -> f32 {
  return vnoise(p * 2.3 + V.drift[3].xy).x * 0.6 + vnoise(p * 6.1 + V.drift[3].zw).x * 0.4;
}
// The pixel of the image copy where world point q is seen (x < 0: off the image or behind the eye).
fn seenAt(q: vec3f, size: vec2f) -> vec2f {
  let c = V.viewProjection * vec4f(q - P.eye.xyz, 1.0);
  let uv = vec2f(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
  return select(vec2f(-1.0), uv * size, c.w > 0.0 && all(uv >= vec2f(0.0)) && all(uv < vec2f(1.0)));
}
// Reflection of the scene in the water (phase 26.3, P.extras.y): the reflected ray from the surface walked in the image copy (screen
// space), 16 steps growing by half from a tenth of a metre plus 1 % of the distance, then 4 halvings of the step where it went behind
// what the image shows there (within the step and 2 % of that distance: a thin trunk in front of the far hills is no wall); its colour
// and how much to trust it (fading at the image's edges and toward the walk's end), 0 where it met nothing (the sky as before). Above
// the surface, the ray never meets what is seen under it (the sea floor in the copy is behind the surface at that pixel).
fn waterReflection(world: vec3f, rv: vec3f, d: f32) -> vec4f {
  if (P.extras.y <= 0.0 || rv.y <= 0.0) { return vec4f(0.0); }
  let size = vec2f(textureDimensions(sceneCopy));
  var s = 0.1 + d * 0.01; var prev = 0.0;
  for (var i = 0; i < 16; i++) {
    let px = seenAt(world + rv * s, size);
    if (px.x < 0.0) { break; }
    let seen = abs(textureLoad(sceneCopy, vec2i(px), 0).w); let dq = distance(world + rv * s, P.eye.xyz);
    if (seen < 60000.0 && dq > seen && dq - seen <= (s - prev) + seen * 0.02) {
      var a = prev; var b = s;
      for (var k = 0; k < 4; k++) {
        let m = (a + b) * 0.5; let pm = seenAt(world + rv * m, size);
        if (pm.x >= 0.0 && distance(world + rv * m, P.eye.xyz) > abs(textureLoad(sceneCopy, vec2i(pm), 0).w)) { b = m; } else { a = m; }
      }
      let pb = seenAt(world + rv * b, size);
      if (pb.x < 0.0) { break; }
      let uv = pb / size; let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
      return vec4f(textureLoad(sceneCopy, vec2i(pb), 0).xyz, smoothstep(0.0, 0.06, edge) * (1.0 - smoothstep(10.0, 16.0, f32(i))));
    }
    prev = s; s *= 1.5;
  }
  return vec4f(0.0);
}
// The sky a reflected ray sees, read in the image copy where the image shows it (phase 32: clouds and bolts are drawn before the water; the flat sky mirrored
// a storm blue, no bolt in it); over the image's top, its top row: a storm's dark goes on over it; the flat sky where the image shows anything else. No clouds, as before.
fn skyInImage(rv: vec3f, sky: vec3f) -> vec3f {
  if (P.clouds.w <= 0.0 || P.extras.y <= 0.0 || rv.y <= 0.0) { return sky; }
  let c = V.viewProjection * vec4f(rv * 4000.0, 1.0);
  if (c.w <= 0.0) { return sky; }
  let size = textureDimensions(sceneCopy);
  let at = vec2f(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5) * vec2f(size);
  let s = textureLoad(sceneCopy, clamp(vec2i(at), vec2i(0), vec2i(size) - 1), 0);
  return select(sky, s.xyz, abs(s.w) >= 60000.0);
}
// A pixel's footprint on the water at distance d seen along view (m): across the view, lengthened toward a grazing angle by the root
// of its sine (along the view it grows by the sine itself: the swell would be gone at the horizon, phase 30h.5).
fn waterFoot(d: f32, view: vec3f) -> f32 {
  return d * 2.0 * P.fov / P.resolution.y / sqrt(max(abs(view.y), 0.1));
}
fn waterColor(world: vec3f, surface: vec3f, pix: vec2f, crest: f32) -> WaterOut {
  var o: WaterOut;
  let d = distance(world, P.eye.xyz);
  let now = V.now.x / 60.0;
  let view = normalize(P.eye.xyz - world);
  let wk = wakes(world.xz);
  // (a river's water, the port's: livelier, flowing over its bed; calm and clear over gravel it looked like a grey road from close by)
  let r = ripple(world.xz, waterFoot(d, view)) * (1.0 + 1.8 * V.drift[5].w * select(0.0, 1.0, crest < 0.0)) + wk.xy;
  // (the eye out of the water, a normal turned away from it (the back of a wave at a grazing angle): turned toward the eye, the
  // surface seen from above; it was drawn as seen from under the water, dark patches, phase 30h.3)
  let nv = dot(view, surface);
  let n0 = select(surface, normalize(surface + view * (0.05 - nv)), V.now.w <= 0.0 && nv < 0.05);
  let n = normalize(n0 + vec3f(-r.x, 0.0, -r.y));
  let f = 0.02 + 0.98 * pow(1.0 - clamp(dot(n, view), 0.0, 1.0), 5.0);
  let size = vec2i(textureDimensions(sceneCopy));
  let here = textureLoad(sceneCopy, clamp(vec2i(pix), vec2i(0), size - 1), 0);
  // Seen from under the water: what is over the surface through its window (refracted; beyond 48.6° the surface is a mirror of the
  // water, total reflection), then the water between the eye and the surface.
  if (V.now.w > 0.0 || dot(view, n0) < 0.0) {
    let t = refract(-view, -n, 1.33);
    var over = vec3f(0.02, 0.09, 0.11) * (P.skyLight.xyz * 0.6 + P.sunColor.xyz * max(0.0, P.sunDir.y) * 0.4);
    if (dot(t, t) > 1e-4) {
      let up = textureLoad(sceneCopy, clamp(vec2i(pix) + vec2i(r * 300.0), vec2i(0), size - 1), 0);
      let fu = 0.02 + 0.98 * pow(1.0 - clamp(dot(n, t), 0.0, 1.0), 5.0);
      over = mix(select(here.xyz, up.xyz, abs(up.w) >= d), over, fu);
    }
    o.color = vec4f(underWater(over, d), 1.0);
    o.light = vec4f(0.0);
    return o;
  }
  // (at most 24 pixels: the wakes' steep rings moved the image under them by 160)
  let off = vec2i(clamp(r * min(max(0.0, abs(here.w) - d), 1.0) * 400.0, vec2f(-24.0), vec2f(24.0)));
  var behind = textureLoad(sceneCopy, clamp(vec2i(pix) + off, vec2i(0), size - 1), 0);
  // (looked up on something just under the surface, a hull: moved less, as deep as that is; the hull was smeared over the water)
  let deep = max(0.0, abs(here.w) - d);
  if (abs(behind.w) - d < deep * 0.5) { behind = textureLoad(sceneCopy, clamp(vec2i(pix) + vec2i(vec2f(off) * clamp((abs(behind.w) - d) / max(deep, 1e-3), 0.0, 1.0)), vec2i(0), size - 1), 0); }
  if (abs(behind.w) < d) { behind = here; }
  // (a river's water, crest < 0: turbid, greener; 40 cm of clear water over its gravel did not show)
  let river = select(0.0, 1.0, crest < 0.0);
  // (a river far away, the port's: its bed drawn by the terrain's coarse bricks comes up through 40 cm of water, and the shore's fade took
  // its sky away: a grey line like its gravel. V.drift[5].w 1: some water over the bed whatever its bricks say, and the sky in it)
  let over = max(0.0, abs(here.w) - d) * abs(view.y);
  let far = river * V.drift[5].w * mix(0.5 * smoothstep(0.01, 0.12, over), 1.0, smoothstep(12.0, 90.0, d));
  let T = exp(-max(far * 0.6 / max(view.y, 0.15), abs(behind.w) - d) * (vec3f(0.42, 0.12, 0.09) + river * vec3f(1.3, 1.1, 1.2)));
  let sunNow = waterSun(world);
  let sun = sunNow.x;
  let lit = P.skyLight.xyz * 0.6 + P.sunColor.xyz * max(0.0, P.sunDir.y) * 0.4 * sun;
  var under = behind.xyz * T + mix(vec3f(0.015, 0.075, 0.09), vec3f(0.03, 0.07, 0.055), river) * lit * (vec3f(1.0) - T);
  // (the sun through a thin crest seen against it: green light)
  under += vec3f(0.02, 0.12, 0.1) * P.sunColor.xyz * sun * pow(max(0.0, dot(-view, P.sunDir.xyz) * 0.5 + 0.5), 4.0) * clamp(crest, 0.0, 1.0);
  let sky = mix(fogLight(reflect(-view, n)), P.sky.xyz, clamp(reflect(-view, n).y * 2.0 + 0.3, 0.0, 1.0));
  // (the scene reflected where the walk in the image met it, the sky elsewhere)
  let seen = waterReflection(world, reflect(-view, n), d);
  let mirrored = mix(skyInImage(reflect(-view, n), sky), seen.xyz, seen.w) + flashMirror(world, reflect(-view, n));
  // (a shore: the reflection and the glint fade where the water is thin, over a band widening with the distance; at a grazing
  // angle far away, the coarse terrain's steps through the surface made a checkerboard of sky and sand)
  let thick = max(0.0, abs(here.w) - d);
  let shore = max(smoothstep(0.0, 0.02 + d * 0.003, thick * max(abs(view.y), 0.02)), far);
  let glint = P.sunColor.xyz * pow(max(0.0, dot(reflect(-P.sunDir.xyz, n), view)), 300.0) * 4.0 * sunNow.y * shore;
  // Foam: lapping on the shore (where the water is under ~30 cm, in bands coming in with the waves), whitecaps on the highest
  // crests, the wakes'; broken by noise, gone far away (it would shimmer).
  let foamN = foamNoise(world.xz);
  let depth = thick * max(abs(view.y), 0.05);
  // (a band at a constant phase: its depth goes down with time, toward the shore; « - now » took them out to sea, phase 30h.6)
  let lap = 0.5 + 0.5 * sin(depth * 18.0 + V.drift[5].z + foamN * 3.0);
  // (crest < 0: a river's water, no lapping: it covered a shallow river)
  var foam = (1.0 - smoothstep(0.0, 0.18, depth)) * smoothstep(0.45, 0.8, lap * 0.6 + foamN * 0.6) * select(0.0, 1.0, here.w < 60000.0 && crest >= 0.0);
  foam += smoothstep(0.85, 1.15, crest) * smoothstep(0.55, 0.8, foamN) * (1.0 - smoothstep(25.0, 60.0, d));
  foam += clamp(wk.z, 0.0, 1.0) * smoothstep(0.25, 0.65, foamN + 0.2);
  foam = clamp(foam, 0.0, 0.9) * (1.0 - smoothstep(60.0, 160.0, d));
  let white = (P.skyLight.xyz * 0.8 + P.sunColor.xyz * max(0.0, P.sunDir.y) * 0.7 * sun) * 0.9;
  let water = mix(under, mirrored * 0.9, max(f * shore, far * 0.28)) + glint;
  o.color = vec4f(curtained(atmosphere(mix(water, white, foam), -view, d), pix, world), 1.0);
  o.light = vec4f(0.0);
  return o;
}

fn seaWave(p0: vec2f, spacing: f32, shore0: vec3f) -> vec3f {
  var h = vec3f(0.0);
  let wc = P.seaWind.x; let ws = P.seaWind.y;
  let p = vec2f(p0.x * wc + p0.y * ws, p0.y * wc - p0.x * ws);
  let shore = vec3f(shore0.x, shore0.y * wc + shore0.z * ws, shore0.z * wc - shore0.y * ws);
  let near = 1.0 - smoothstep(30.0, 90.0, shore.x);
  let calm = smoothstep(0.0, 6.0, shore.x);
  {
    let f = 1.0 - smoothstep(2.3333, 3.5000, spacing);
    let ph = 0.421710 * p.x + 0.153562 * p.y - V.waves[0][0] + 1.276995;
    let e = exp(sin(ph) - 1.0) * 0.196170;
    var w = vec3f(e - 0.091368, 0.421710 * cos(ph) * e, 0.153562 * cos(ph) * e);
    if (near > 0.0) {
      let sp = 0.448799 * shore.x + V.waves[0][0] + 1.276995;
      let se = exp(sin(sp) - 1.0) * 0.196170;
      w = mix(w, vec3f(se - 0.091368, 0.448799 * cos(sp) * se * shore.yz), near);
    }
    h += f * w;
  }
  {
    let f = 1.0 - smoothstep(1.7812, 2.6718, spacing);
    let ph = 0.480560 * p.x + 0.338704 * p.y - V.waves[0][1] + 3.399549;
    let e = exp(sin(ph) - 1.0) * 0.155938;
    var w = vec3f(e - 0.072630, 0.480560 * cos(ph) * e, 0.338704 * cos(ph) * e);
    if (near > 0.0) {
      let sp = 0.587927 * shore.x + V.waves[0][1] + 3.399549;
      let se = exp(sin(sp) - 1.0) * 0.155938;
      w = mix(w, vec3f(se - 0.072630, 0.587927 * cos(sp) * se * shore.yz), near);
    }
    h += f * w;
  }
  {
    let f = 1.0 - smoothstep(1.3597, 2.0395, spacing);
    let ph = 0.732581 * p.x + 0.237716 * p.y - V.waves[0][2] + 5.415655;
    let e = exp(sin(ph) - 1.0) * 0.123957;
    var w = vec3f(e - 0.057734, 0.732581 * cos(ph) * e, 0.237716 * cos(ph) * e);
    if (near > 0.0) {
      let sp = 0.770184 * shore.x + V.waves[0][2] + 5.415655;
      let se = exp(sin(sp) - 1.0) * 0.123957;
      w = mix(w, vec3f(se - 0.057734, 0.770184 * cos(sp) * se * shore.yz), near);
    }
    h += f * w;
  }
  {
    let f = 1.0 - smoothstep(1.0379, 1.5569, spacing);
    let ph = 0.986753 * p.x + 0.210428 * p.y - V.waves[0][3] + 0.460402;
    let e = exp(sin(ph) - 1.0) * 0.098535;
    var w = vec3f(e - 0.045894, 0.986753 * cos(ph) * e, 0.210428 * cos(ph) * e);
    if (near > 0.0) {
      let sp = 1.008941 * shore.x + V.waves[0][3] + 0.460402;
      let se = exp(sin(sp) - 1.0) * 0.098535;
      w = mix(w, vec3f(se - 0.045894, 1.008941 * cos(sp) * se * shore.yz), near);
    }
    h += f * w;
  }
  {
    let f = 1.0 - smoothstep(0.7923, 1.1885, spacing);
    let ph = 1.240526 * p.x + 0.456090 * p.y - V.waves[1][0] + 4.650417;
    let e = exp(sin(ph) - 1.0) * 0.078327;
    var w = vec3f(e - 0.036482, 1.240526 * cos(ph) * e, 0.456090 * cos(ph) * e);
    h += f * w;
  }
  {
    let f = 1.0 - smoothstep(0.6048, 0.9072, spacing);
    let ph = 1.669204 * p.x + 0.460058 * p.y - V.waves[1][1] + 1.359533;
    let e = exp(sin(ph) - 1.0) * 0.062263;
    var w = vec3f(e - 0.029000, 1.669204 * cos(ph) * e, 0.460058 * cos(ph) * e);
    h += f * w;
  }
  {
    let f = 1.0 - smoothstep(0.4617, 0.6925, spacing);
    let ph = 1.939868 * p.x + 1.175415 * p.y - V.waves[1][2] + 3.789592;
    let e = exp(sin(ph) - 1.0) * 0.049494;
    var w = vec3f(e - 0.023052, 1.939868 * cos(ph) * e, 1.175415 * cos(ph) * e);
    h += f * w;
  }
  {
    let f = 1.0 - smoothstep(0.3524, 0.5287, spacing);
    let ph = 1.664715 * p.x + 2.461204 * p.y - V.waves[1][3] + 0.237942;
    let e = exp(sin(ph) - 1.0) * 0.039343;
    var w = vec3f(e - 0.018324, 1.664715 * cos(ph) * e, 2.461204 * cos(ph) * e);
    h += f * w;
  }
  {
    let f = 1.0 - smoothstep(0.2690, 0.4036, spacing);
    let ph = 3.771880 * p.x + 0.961265 * p.y - V.waves[2][0] + 1.190461;
    let e = exp(sin(ph) - 1.0) * 0.031274;
    var w = vec3f(e - 0.014566, 3.771880 * cos(ph) * e, 0.961265 * cos(ph) * e);
    h += f * w;
  }
  {
    let f = 1.0 - smoothstep(0.2054, 0.3081, spacing);
    let ph = 5.095954 * p.x + 0.179073 * p.y - V.waves[2][1] + 4.061909;
    let e = exp(sin(ph) - 1.0) * 0.024860;
    var w = vec3f(e - 0.011579, 5.095954 * cos(ph) * e, 0.179073 * cos(ph) * e);
    h += f * w;
  }
  {
    let f = 1.0 - smoothstep(0.1568, 0.2352, spacing);
    let ph = 6.431337 * p.x + -1.804966 * p.y - V.waves[2][2] + 1.351451;
    let e = exp(sin(ph) - 1.0) * 0.019762;
    var w = vec3f(e - 0.009204, 6.431337 * cos(ph) * e, -1.804966 * cos(ph) * e);
    h += f * w;
  }
  {
    let f = 1.0 - smoothstep(0.1197, 0.1795, spacing);
    let ph = 4.811956 * p.x + -7.308725 * p.y - V.waves[2][3] + 4.167082;
    let e = exp(sin(ph) - 1.0) * 0.015709;
    var w = vec3f(e - 0.007317, 4.811956 * cos(ph) * e, -7.308725 * cos(ph) * e);
    h += f * w;
  }
  // (P.seaWind.z the sea's height, frontExtra.y under a front; a storm's swell comes with it)
  return vec3f(h.x, h.y * wc - h.z * ws, h.y * ws + h.z * wc) * calm * mix(P.seaWind.z, P.frontExtra.y, cloudFront(p0));
}
@group(0) @binding(3) var seaMask: texture_2d<f32>;
@group(0) @binding(4) var seaShore: texture_2d<f32>;
// (the distance to the shore at p (m) and its gradient, from VoxelWorld.seaShore's field (V.shore: corner x, z, cell; w 0: none),
// between its cells' centres as SeaMap.distance reads it: the waves turned toward it, waves.ts)
fn shoreAt(p: vec2f) -> vec3f {
  if (V.shore.w <= 0.0) { return vec3f(1e6, 0.0, 0.0); }
  let n = vec2i(textureDimensions(seaShore));
  let q = (p - V.shore.xy) / V.shore.z - 0.5;
  let c = vec2i(floor(q)); let f = q - floor(q);
  if (any(c < vec2i(-1)) || any(c >= n)) { return vec3f(1e6, 0.0, 0.0); }
  let a = textureLoad(seaShore, clamp(c, vec2i(0), n - 1), 0).r;
  let b = textureLoad(seaShore, clamp(c + vec2i(1, 0), vec2i(0), n - 1), 0).r;
  let e = textureLoad(seaShore, clamp(c + vec2i(0, 1), vec2i(0), n - 1), 0).r;
  let g = textureLoad(seaShore, clamp(c + vec2i(1, 1), vec2i(0), n - 1), 0).r;
  return vec3f(mix(mix(a, b, f.x), mix(e, g, f.x), f.y), (mix(b, g, f.y) - mix(a, e, f.y)) / V.shore.z, (mix(e, g, f.x) - mix(a, b, f.x)) / V.shore.z);
}
// (where the sea is, physics/sea.ts: V.mask = corner x, z, cell (m), 1 with a map; read between its cells, dropped under one half;
// beyond the map, the terrain's depth decides)
@group(0) @binding(5) var seaFarMask: texture_2d<f32>;
fn seaHere(p: vec2f) -> bool {
  if (V.mask.w <= 0.0) { return true; }
  let n = vec2i(textureDimensions(seaMask));
  let q = (p - V.mask.xy) / V.mask.z - 0.5;
  let c = vec2i(floor(q)); let f = q - floor(q);
  // (beyond the map, the port's: where the sea is as far as it is seen (V.farSea: its corner x, z, cell, 1), read between its cells)
  if (V.farSea.w > 0.0 && (any(c < vec2i(0)) || any(c >= n - 1))) {
    let m = vec2i(textureDimensions(seaFarMask));
    let r = (p - V.farSea.xy) / V.farSea.z - 0.5;
    let i = vec2i(floor(r)); let g = r - floor(r);
    let w0 = mix(textureLoad(seaFarMask, clamp(i, vec2i(0), m - 1), 0).r, textureLoad(seaFarMask, clamp(i + vec2i(1, 0), vec2i(0), m - 1), 0).r, g.x);
    let w1 = mix(textureLoad(seaFarMask, clamp(i + vec2i(0, 1), vec2i(0), m - 1), 0).r, textureLoad(seaFarMask, clamp(i + vec2i(1, 1), vec2i(0), m - 1), 0).r, g.x);
    return mix(w0, w1, g.y) >= 0.5;
  }
  // (beyond the map, its nearest edge cell: the open sea goes on to the horizon where it reaches the edge, and an inland basin across
  // the edge stays dry; taken for sea everywhere beyond, as the oracle does, such a basin was filled past the edge only, cut along it)
  let a = textureLoad(seaMask, clamp(c, vec2i(0), n - 1), 0).r;
  let b = textureLoad(seaMask, clamp(c + vec2i(1, 0), vec2i(0), n - 1), 0).r;
  let e = textureLoad(seaMask, clamp(c + vec2i(0, 1), vec2i(0), n - 1), 0).r;
  let g = textureLoad(seaMask, clamp(c + vec2i(1, 1), vec2i(0), n - 1), 0).r;
  return mix(mix(a, b, f.x), mix(e, g, f.x), f.y) >= 0.5;
}
struct Sea { @builtin(position) position: vec4f, @location(0) world: vec3f, @location(1) normal: vec3f, @location(2) crest: f32, @location(3) @interpolate(flat) far: f32 };
// The sea beyond its rings (the port's: the oracle's sea ends at 819 m): four flat sides of a square ring from 740 m to past the fog's
// end. At those distances the depth buffer's steps are metres (1.2e-6 d²): over it in depth, cut by the image's own distances instead.
const RINGS = 8u * 4096u; const FAR_FROM = 740.0;
fn seaFar(v: u32, side: u32) -> Sea {
  var o: Sea;
  let to = max(select(30000.0, P.fogEnd * 1.05, P.fogEnd > 0.0), FAR_FROM);
  let u = select(-1.0, 1.0, v == 1u || v == 2u || v == 4u);
  let r = select(FAR_FROM, to, v == 2u || v == 4u || v == 5u);
  let q = vec2f(u * r, r);
  let k = side & 3u;
  let p = P.eye.xz + select(select(select(vec2f(q.y, -q.x), -q, k == 2u), vec2f(-q.y, q.x), k == 1u), q, k == 0u);
  o.world = vec3f(p.x, V.now.z, p.y); o.normal = vec3f(0.0, 1.0, 0.0); o.crest = 0.0; o.far = 1.0;
  o.position = V.viewProjection * vec4f(o.world - P.eye.xyz, 1.0);
  o.position.z = 0.0;
  return o;
}
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) s: u32) -> Sea {
  var o: Sea;
  o.position = vec4f(0.0, 0.0, 0.0, 1.0); o.world = vec3f(0.0); o.normal = vec3f(0.0, 1.0, 0.0); o.crest = 0.0; o.far = 0.0;
  if (s >= RINGS) { return seaFar(v, s - RINGS); }
  let ring = s / 4096u; let c = s % 4096u;
  let i = i32(c % 64u) - 32; let j = i32(c / 64u) - 32;
  if (ring > 0u && i >= -14 && i < 14 && j >= -14 && j < 14) { return o; }
  let u = select(0.0, 1.0, v == 1u || v == 2u || v == 4u);
  let t = select(0.0, 1.0, v == 2u || v == 4u || v == 5u);
  let size = 0.2 * exp2(f32(ring));
  let center = floor(P.eye.xz / (2.0 * size)) * 2.0 * size;
  let p = center + (vec2f(f32(i), f32(j)) + vec2f(u, t)) * size;
  // (each wave faded by a spacing growing with the distance from the eye, not by its ring's: the swell was cut along a square around
  // the eye, two rings' edges at two heights; the rings' quads are 1 / 32 to 1 / 14 of that distance, phase 30h.5)
  let away = max(abs(p.x - P.eye.x), abs(p.y - P.eye.z));
  let w = seaWave(p, max(0.2, away / 18.0), shoreAt(p));
  // (the wakes' rings lift the grid where it is fine enough to carry them)
  let k = select(0.0, wakes(p).w, size < 0.5);
  o.world = vec3f(p.x, V.now.z + w.x + k, p.y);
  o.normal = normalize(vec3f(-w.y, 1.0, -w.z));
  o.crest = w.x / 0.2466;
  o.position = V.viewProjection * vec4f(o.world - P.eye.xyz, 1.0);
  return o;
}
@fragment fn fs(i: Sea) -> WaterOut {
  if (!seaHere(i.world.xz) || inHull(i.world)) { discard; }
  // (the swell's normal at the pixel, its waves faded by the pixel's footprint, not the grid's: seen in the light up to the horizon
  // where the grid is flat, phase 30h.5)
  let d = distance(i.world, P.eye.xyz);
  if (i.far > 0.5 && abs(textureLoad(sceneCopy, vec2i(i.position.xy), 0).w) < d * 0.9995) { discard; }
  // (a pixel wider than the longest wave: none of them seen in it, seaWave's fades)
  let foot = waterFoot(d, (P.eye.xyz - i.world) / max(d, 1e-4)) * 0.7;
  var w = vec3f(0.0);
  if (foot < 3.5) { w = seaWave(i.world.xz, foot, shoreAt(i.world.xz)); }
  // (never under 0: waterColor takes a negative crest for a river's turbid water, and every trough of the swell was drawn as one,
  // dark bands moving with the waves)
  return waterColor(i.world, normalize(vec3f(-w.y, 1.0, -w.z)), i.position.xy, max(i.crest, 0.0));
}