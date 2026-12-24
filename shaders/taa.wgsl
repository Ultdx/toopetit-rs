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
  entries: array<vec4f, 256>, looks: array<vec4f, 1024>, crownRows: array<vec4u, 64>, partings: array<vec4f, 17>, lean: vec4f, leanAt: vec4f, leanBeat: vec4f, leanWas: vec4f, leanSwings: vec4f, leanGround: array<vec4f, 256>,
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
struct Prev { eye: vec4f, forward: vec4f, right: vec4f, up: vec4f, info: vec4f, size: vec4f };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var current: texture_2d<f32>;
@group(0) @binding(2) var history: texture_2d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<uniform> V: Prev;
@group(0) @binding(5) var moved: texture_2d<f32>;
@group(0) @binding(6) var objects: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.299, 0.587, 0.114)); }
// (phase 33.9) How still a pixel's point is on the screen, 1 still, 0 moving: the whole image when the eye has not moved (V.info.w under
// 0.15), else the point's motion across the ray from the eye's, in pixels of the traced image, under V.size.w (options.slowPixels; 0: the
// whole image only, as before). Walking, a point 60 m away moves a quarter of a pixel a frame: the jitter met its thin details one frame
// in a few at the moving share, and the far edges flickered as the view moved. Never beside a moving object (stirred: one in the 3 x 3
// around): its colour, accepted there by the neighbourhood's distances, would fade at the still share, a trail behind a runner.
fn calm(rd: vec3f, dist: f32, stirred: bool) -> f32 {
  if (V.size.w <= 0.0) { return select(0.0, 1.0, V.info.w < 0.15); }
  if (stirred) { return 0.0; }
  if (V.info.w < 0.15) { return 1.0; }
  let e = P.eye.xyz - V.eye.xyz;
  let px = length(e - rd * dot(e, rd)) / max(dist, 1e-3) * P.resolution.y / (2.0 * P.fov);
  return 1.0 - smoothstep(0.5 * V.size.w, V.size.w, px);
}
// (the share of a still point: options.stillShare, V.size.z; while the eye moves, options.slowShare, V.eye.w, if set: a history kept at
// 96 % and resampled at every frame of a motion softened the far crowns)
fn stillShare() -> f32 { return select(V.size.z, V.eye.w, V.info.w >= 0.15 && V.eye.w > 0.0); }
// The plants leaning in the wind (`leaning.rs`), as the view draws them.
fn leanGroundAt(q: vec2f) -> f32 {
  let c = floor(q); let f = q - c; let i = vec2i(c); var g: array<f32, 4>;
  for (var k = 0; k < 4; k++) { let o = (i + vec2i(k & 1, k >> 1u)) & vec2i(31); let w = o.x + 32 * o.y; g[k] = P.leanGround[w >> 2u][w & 3]; }
  return mix(mix(g[0], g[1], f.x), mix(g[2], g[3], f.x), f.y);
}
// How far the wind has moved what is seen at p (m from the eye), of a plant that sways as much as the most does, its waves at `beat`. Nothing at the foot, half of it 14 cm over the ground,
// then a little more and more: blades of grass go as far as the leaves of a bush. Less from half the reach on, nothing at its end. The gusts are the water's and the grass's
// (`rippleStrength`), a shorter front six times in each: it lays the plants down one after the other, they rise behind it, and swing.
fn leanOf(p: vec3f, beat: vec4f) -> vec3f {
  let up = max(P.leanAt.y + p.y - leanGroundAt(P.leanAt.xz + p.xz) - 0.02, 0.0); let u2 = up * up;
  let s = P.lean.z * (1.0 - smoothstep(0.5 * P.lean.w, P.lean.w, length(p))) * u2 / (u2 + 0.02) * (1.0 + 0.07 * min(up, 10.0));
  let d = P.lean.xy; let a = dot(p.xz, d); let c = p.z * d.x - p.x * d.y;
  let g = dot(p.xz, vec2f(-0.0487174, -0.0232669)) + beat.z; let h = dot(p.xz, vec2f(-0.0335107, -0.0077273)) + beat.w;
  let front = smoothstep(-0.5, 1.0, sin(6.0 * g + sin(2.0 * h))) * (0.75 + 0.125 * (sin(g) + sin(h)));
  let along = 0.35 + P.leanAt.w * front + (0.1 + 0.12 * front) * sin(2.0 * a + 1.1 * c - beat.x);
  let across = 0.14 * sin(0.6 * a + 1.7 * c - beat.y);
  return s * vec3f(d.x * along - d.y * across, -0.2 * along * min(up, 1.0), d.y * along + d.x * across);
}
// (the end of the field)
// A pixel of a moving object (phase 31), its point at rel from the eye: where it was from the previous eye (the planner's texels 8 and 9
// of its object: rotated, then moved), w 1; w 0: a grain, or an object whose last pose is not known: no history.
fn wasAt(q: vec2i, a: f32, rel: vec3f) -> vec4f {
  let m = textureLoad(moved, q, 0);
  // (a leaf the wind moves: where it was then, by the same field)
  if (P.wind.w > 0.0 && (m.w > 0.0 || m.x < 0.0)) {
    let told = -select(m.z, m.w, m.w > 0.0);
    if (abs(told - a) > 0.01 * abs(a) + 0.02) { return vec4f(0.0); }
    // (told 0.6 % farther than it is: one of those that sway the less)
    let swing = P.leanSwings[u32(told < 1.003 * a)];
    return vec4f((P.eye.xyz - V.eye.xyz) + (rel + swing * (leanOf(rel, P.leanWas) - leanOf(rel, P.leanBeat))), 1.0);
  }
  if (m.w != -2.0 || abs(m.z + a) > 0.01 * abs(a) + 0.02) { return vec4f(0.0); }
  let id = i32(m.x + 0.5) + 256 * i32(m.y + 0.5);
  let T = textureLoad(objects, vec2i(9, id), 0);
  if (T.w < 0.5) { return vec4f(0.0); }
  let D = textureLoad(objects, vec2i(8, id), 0);
  return vec4f(rel + 2.0 * cross(D.xyz, cross(D.xyz, rel) + D.w * rel) + T.xyz, 1.0);
}
// An animation step can span several displayed frames. A rigid surface
// alternately tagged moving and still must retain its lighting history.
// Test the actual reprojected depth, never a neighbour, on those transitions.
// At the trailing edge a moving neighbour still rules out the old hit.
fn matchesHistory(depth: f32, expected: f32, near: f32, far: f32, moving: bool, stirred: bool) -> bool {
  if (moving || depth < 0.0) {
    return (moving || !stirred) && abs(abs(depth) - expected) < 0.01 * expected + 0.02;
  }
  return abs(depth - expected) < 0.04 * expected + 0.03 || (!stirred && depth > near * 0.96 - 0.03 && depth < far * 1.04 + 0.03);
}
// A static background can alternate with a moving foreground at a
// jittered edge. Check the nearest moving neighbour in output pixels
// before accepting that coverage, at native and reconstructed sizes.
fn stableHistory(depth: f32, expected: f32, near: f32, far: f32, moving: bool, stirred: bool,
                 motionPixel: vec2i, closestMotion: f32, deltaPixels: vec2f, rs: vec2f) -> bool {
  let quietPixel = dot(deltaPixels, deltaPixels) < 0.0625;
  var seen = matchesHistory(depth, expected, near, far, moving, stirred);
  if (!seen && quietPixel && stirred && matchesHistory(abs(depth), expected, near, far, false, false)) {
    if (moving) {
      seen = true;
    } else {
      let pixel = vec2f(motionPixel) + 0.5;
      let plane = (pixel * 2.0 - P.resolution) * vec2f(1.0, -1.0) / P.resolution.y;
      let dir = normalize(P.forward.xyz + P.fov * (plane.x * P.right.xyz + plane.y * P.up.xyz));
      let before = wasAt(motionPixel, closestMotion, dir * -closestMotion);
      let z0 = dot(before.xyz, V.forward.xyz);
      if (before.w > 0.0 && z0 > 1e-4) {
        let proj = vec2f(dot(before.xyz, V.right.xyz) / V.info.y, -dot(before.xyz, V.up.xyz)) / (z0 * V.info.x);
        let travel = (proj * 0.5 + 0.5) * V.size.xy - pixel / rs;
        seen = dot(travel, travel) < 0.0625;
      }
    }
  }
  return seen;
}
// A close stationary surface needs the same time to average the light
// as one in the distance. Preserve the faster response during travel.
fn nearStill(delta: vec2f) -> f32 {
  return select(0.0, 1.0 - smoothstep(0.0025, 0.0625, dot(delta, delta)), V.size.z > 0.0 && V.info.w < 0.15);
}
// Do not clip shade abruptly when a jittered sample loses a
// highlight. Large colour changes must still replace history promptly.
fn preserveShade(historyRgb: vec3f, bounded: vec3f, confidence: f32) -> vec3f {
  let old = historyRgb / (1.0 + luma(historyRgb));
  let error = abs(old - bounded);
  let largest = max(error.r, max(error.g, error.b));
  return mix(bounded, old, 0.90 * confidence * (1.0 - smoothstep(0.035, 0.09, largest)));
}
fn stillWeight(share: f32, confidence: f32) -> f32 {
  return mix(share, min(share, V.size.z), confidence);
}
// A slowly animated point needs as many shadow samples as a static one.
// Ramp to the faster response between a quarter and two output pixels.
fn movingShare(huv: vec2f, pixel: vec2f) -> f32 {
  let travel = huv * V.size.xy - pixel;
  return mix(0.08, 0.20, smoothstep(0.0625, 4.0, dot(travel, travel)));
}
// The history's colour at uv through a Catmull-Rom filter (5 bilinear taps): read bilinearly, the history was
// resampled again at every frame of a motion and the image grew blurrier while the camera moved.
fn sharpHistory(uv: vec2f) -> vec3f {
  let size = vec2f(textureDimensions(history)); let sp = uv * size; let tp = floor(sp - 0.5) + 0.5; let f = sp - tp;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f); let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2; let t0 = (tp - 1.0) / size; let t3 = (tp + 2.0) / size; let t12 = (tp + w2 / w12) / size;
  let r = textureSampleLevel(history, lin, vec2f(t12.x, t0.y), 0.0).rgb * (w12.x * w0.y) + textureSampleLevel(history, lin, vec2f(t0.x, t12.y), 0.0).rgb * (w0.x * w12.y)
    + textureSampleLevel(history, lin, t12, 0.0).rgb * (w12.x * w12.y) + textureSampleLevel(history, lin, vec2f(t3.x, t12.y), 0.0).rgb * (w3.x * w12.y)
    + textureSampleLevel(history, lin, vec2f(t12.x, t3.y), 0.0).rgb * (w12.x * w3.y);
  return max(r / (w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y), vec3f(0.0));
}
// A newly revealed surface has no temporal average of the lighting rays.
// Filter only fresh samples on its own depth layer. Keep the centre's signed
// distance for the next projection, never the vanished occluder's colour.
fn revealed(q: vec2i, c: vec4f) -> vec4f {
  let size = vec2i(textureDimensions(current));
  var sum = vec4f(0.0);
  // (five by five, nearly even: some twenty rays' worth. Its grain is averaged at a tenth of each frame after, so what this one leaves of it lasts some twenty frames)
  for (var y = -2; y <= 2; y++) {
    for (var x = -2; x <= 2; x++) {
      let v = textureLoad(current, clamp(q + vec2i(x, y), vec2i(0), size - 1), 0); let far = f32(max(abs(x), abs(y)));
      if (abs(v.a - c.a) <= 0.006 * far * abs(c.a) + 0.012) {
        let w = select(2.0, 1.0, abs(x) == 2) * select(2.0, 1.0, abs(y) == 2);
        sum += w * vec4f(v.rgb / (1.0 + luma(v.rgb)), 1.0);
      }
    }
  }
  return vec4f(sum.xyz / max(1e-3, sum.w - luma(sum.xyz)), c.a);
}
@fragment fn fs(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let q = vec2i(position.xy); let size = vec2i(textureDimensions(current));
  let c = textureLoad(current, q, 0);
  if (P.view >= 3 || V.info.z == 0.0) { return c; }
  // Where the previous camera saw this pixel's point.
  let uv = vec2f(position.x / P.resolution.x, 1.0 - position.y / P.resolution.y);
  let p = (uv * 2.0 - 1.0) * vec2f(P.resolution.x / P.resolution.y, 1.0);
  let rd = normalize(P.forward.xyz + P.fov * (p.x * P.right.xyz + p.y * P.up.xyz));
  let rel = rd * min(abs(c.a), 60000.0);
  // (the eyes' difference first: added to a point beside it, a kilometre from the origin, it lost 0.1 mm, 0.2 pixel on a tool held at 0.3 m)
  var d = (P.eye.xyz - V.eye.xyz) + rel;
  // A grain (particle pass): this frame's colour (a history would blend it away or leave a trail). A moving object: where it was.
  let moving = c.a < 0.0;
  if (moving) { let w = wasAt(q, c.a, rel); if (w.w == 0.0) { return vec4f(c.rgb, -c.a); } d = w.xyz; }
  // Neighbourhood of the pixel (3 × 3), in a compressed range (bright flashes do not dominate).
  var lo = vec3f(1e9); var hi = vec3f(-1e9); var near = 1e9; var far = 0.0; var stirred = false; var thin = false;
  var closestMotion = 0.0; var motionPixel = vec2i(0);
  for (var k = 0; k < 9; k++) {
    let o = clamp(q + vec2i(k % 3 - 1, k / 3 - 1), vec2i(0), size - 1);
    let s = textureLoad(current, o, 0); let w = s.rgb / (1.0 + luma(s.rgb));
    lo = min(lo, w); hi = max(hi, w); near = min(near, abs(s.a)); far = max(far, abs(s.a)); stirred = stirred || s.a < 0.0;
    if (s.a < 0.0 && (closestMotion == 0.0 || s.a > closestMotion)) { closestMotion = s.a; motionPixel = o; }
    if (V.forward.w > 0.5) { thin = thin || textureLoad(moved, o, 0).w < -2.5; }
  }
  let cc = c.rgb / (1.0 + luma(c.rgb));
  let still = c;
  let z = dot(d, V.forward.xyz);
  if (z <= 1e-4) { return still; }
  let hp = vec2f(dot(d, V.right.xyz) / (z * V.info.x * V.info.y), dot(d, V.up.xyz) / (z * V.info.x));
  let huv = vec2f(hp.x * 0.5 + 0.5, 0.5 - hp.y * 0.5);
  if (any(huv < vec2f(0.0)) || any(huv > vec2f(1.0))) { return still; }
  let h = textureSampleLevel(history, lin, huv, 0.0);
  // Something else there before (disocclusion): the distance from the previous eye is neither this
  // pixel's nor within those around it (the jitter moves an edge's or a grazing pixel's point from one
  // surface to the other: rejected, edges of leaves, branches and hills shimmered).
  let expected = length(d);
  let deltaPixels = huv * V.size.xy - position.xy;
  let stillness = nearStill(deltaPixels) * select(1.0, 0.65, far >= 60000.0 && abs(c.a) < 60000.0);
  let seen = stableHistory(h.a, expected, near, far, moving, stirred, motionPixel, closestMotion, deltaPixels, vec2f(1.0));
  if (!seen) {
    if (abs(c.a) >= 60000.0) { return still; }
    return revealed(q, c);
  }
  let hrgb = select(h.rgb, sharpHistory(huv), P.image.x > 0.0);
  // (phase 34.2: thin matter's pixels and those beside them, calm: their history not clamped to this frame's neighbourhood, where the jitter
  // left only one side of the thin cell, which made them flap)
  let k = select(0.0, calm(rd, abs(c.a), stirred), V.size.z > 0.0);
  let hc = select(clamp(hrgb / (1.0 + luma(hrgb)), lo, hi), hrgb / (1.0 + luma(hrgb)), thin && !stirred && k > 0.5);
  // (session 71: still, at most V.size.z, options.stillShare, as the reconstruction's; phase 33.9: still by the pixel's own motion, calm)
  let share = select(mix(V.info.w, mix(V.info.w, min(V.info.w, stillShare()), smoothstep(4.0, 12.0, abs(c.a))), k), movingShare(huv, position.xy), moving);
  let retained = preserveShade(hrgb, hc, stillness);
  let blended = mix(retained, cc, stillWeight(share, stillness));
  return vec4f(blended / max(1.0 - luma(blended), 1e-3), c.a);
}
// Temporal reconstruction (phase 29.8, options.reconstruct): the rays traced at a share of the canvas, the history at the canvas's
// size (V.size). An output pixel takes this frame's samples near its centre (the 3 x 3 traced pixels around it, each sampled at its
// centre plus the jitter), weighted by their distance in output pixels (a Gaussian close to a Blackman-Harris, as Unreal's TAAU), into
// its history reprojected as by the TAA (Catmull-Rom, clamped to the colours of those samples, rejected by the distance); the more
// weight landed near it this frame, the larger this frame's share. No history (disocclusion, a grain, a moving object): those samples.
// (the output pixel's ray is made with the traced image's aspect, as the previous camera's: a still view reprojects onto itself)
@fragment fn upscale(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let size = vec2i(textureDimensions(current)); let rs = vec2f(size) / V.size.xy;
  let at = position.xy * rs - P.jitter.xy; let k0 = vec2i(floor(at));
  var lo = vec3f(1e9); var hi = vec3f(-1e9); var near = 1e9; var far = 0.0;
  var closestMotion = 0.0; var motionPixel = vec2i(0);
  var sum = vec3f(0.0); var weight = 0.0; var best = -1.0; var c = vec4f(0.0); var cq = vec2i(0); var stirred = false; var thin = false;
  for (var k = 0; k < 9; k++) {
    let o = clamp(k0 + vec2i(k % 3 - 1, k / 3 - 1), vec2i(0), size - 1);
    let s = textureLoad(current, o, 0); let w = s.rgb / (1.0 + luma(s.rgb));
    lo = min(lo, w); hi = max(hi, w); near = min(near, abs(s.a)); far = max(far, abs(s.a)); stirred = stirred || s.a < 0.0;
    if (V.forward.w > 0.5) { thin = thin || textureLoad(moved, o, 0).w < -2.5; }
    if (s.a < 0.0 && (closestMotion == 0.0 || s.a > closestMotion)) { closestMotion = s.a; motionPixel = o; }
    let e = (vec2f(o) + 0.5 - at) / rs; let g = exp(-2.29 * dot(e, e));
    sum += w * g; weight += g;
    if (g > best) { best = g; c = s; cq = o; }
  }
  // (diagnostic views: the nearest sample as it is, its values are counts)
  if (P.view >= 3) { return c; }
  let cc = sum / max(weight, 1e-6);
  let spatial = vec4f(cc / max(1.0 - luma(cc), 1e-3), c.a);
  if (V.info.z == 0.0) { return spatial; }
  let uv = vec2f(position.x / V.size.x, 1.0 - position.y / V.size.y);
  let p = (uv * 2.0 - 1.0) * vec2f(P.resolution.x / P.resolution.y, 1.0);
  let rd = normalize(P.forward.xyz + P.fov * (p.x * P.right.xyz + p.y * P.up.xyz));
  let rel = rd * min(abs(c.a), 60000.0);
  // (the eyes' difference first: added to a point beside it, a kilometre from the origin, it lost 0.1 mm, 0.2 pixel on a tool held at 0.3 m)
  var d = (P.eye.xyz - V.eye.xyz) + rel;
  let moving = c.a < 0.0;
  if (moving) { let w = wasAt(cq, c.a, rel); if (w.w == 0.0) { return vec4f(spatial.rgb, -c.a); } d = w.xyz; }
  let z = dot(d, V.forward.xyz);
  if (z <= 1e-4) { return spatial; }
  let hp = vec2f(dot(d, V.right.xyz) / (z * V.info.x * V.info.y), dot(d, V.up.xyz) / (z * V.info.x));
  let huv = vec2f(hp.x * 0.5 + 0.5, 0.5 - hp.y * 0.5);
  if (any(huv < vec2f(0.0)) || any(huv > vec2f(1.0))) { return spatial; }
  let h = textureSampleLevel(history, lin, huv, 0.0);
  let expected = length(d);
  let deltaPixels = huv * V.size.xy - position.xy;
  let stillness = nearStill(deltaPixels) * select(1.0, 0.65, far >= 60000.0 && abs(c.a) < 60000.0);
  let seen = stableHistory(h.a, expected, near, far, moving, stirred, motionPixel, closestMotion, deltaPixels, rs);
  if (!seen) {
    // At a silhouette let the original subpixel weights reconstruct
    // partial coverage. Sky has no lighting rays to average.
    // (but where what moves was before the ground: beside its outline too, or a body that turns left the raw grain round it)
    if (far >= 60000.0 || (moving || !stirred) && far - near > 0.04 * near + 0.03) { return spatial; }
    return revealed(cq, c);
  }
  let hrgb = select(h.rgb, sharpHistory(huv), P.image.x > 0.0);
  // (this frame's share: the TAA's times the weight landed here over its mean, 1.37 for samples one output pixel apart, 1.37 rs.x rs.y
  // for samples 1 / rs output pixels apart)
  // (session 71: still, the camera and the point, beyond 4 to 12 m, at most V.size.z, options.stillShare; 0: 0.5 as before. A detail thinner
  // than a pixel is met by the jitter one frame in a few: at a tenth of each frame, the far crowns and edges flickered on a still view; near,
  // the leaves in the wind keep their share)
  // (phase 33.9: still by the pixel's own motion, calm: walking, what is far keeps the still share)
  let still = V.size.z > 0.0 && !moving;
  let k = select(0.0, calm(rd, abs(c.a), stirred), still);
  // (phase 34.2: thin matter's pixels, calm: the history not clamped, as the TAA's)
  let unclamped = thin && !stirred && k > 0.5;
  let hc = select(clamp(hrgb / (1.0 + luma(hrgb)), lo, hi), hrgb / (1.0 + luma(hrgb)), unclamped);
  // Preserve the relative subpixel weights of the reconstruction.
  let baseShare = select(mix(V.info.w, 0.1, k), movingShare(huv, position.xy), moving);
  let share = stillWeight(baseShare, stillness) * weight / (1.372 * rs.x * rs.y);
  let limit = mix(0.5, mix(0.5, stillShare(), smoothstep(4.0, 12.0, abs(c.a))), k);
  let retained = preserveShade(hrgb, hc, stillness);
  let blended = mix(retained, cc, min(limit, share));
  return vec4f(blended / max(1.0 - luma(blended), 1e-3), c.a);
}