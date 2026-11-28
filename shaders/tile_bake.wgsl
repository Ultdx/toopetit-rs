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
@group(0) @binding(0) var<uniform> P: Params;
// A hash of a whole cell (p: whole numbers, exact in a float up to 16 km in cm). (session 70: the sine of a dot product of the cell, times 43758, of cells
// 10 m from the origin had 497 values over 4 096 cells on the RTX 2070, 13 at 1 km: the sine of 1e5 to 1e8 keeps no fraction in f32)
fn pcg3(c: vec3i) -> u32 {
  var v = bitcast<vec3u>(c) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v.x;
}
struct Bake { look: i32, side: u32, size: f32, layer: i32 };
@group(1) @binding(2) var<uniform> BK: Bake;
@group(1) @binding(0) var tileA: texture_storage_2d_array<rgba8unorm, write>;
@group(1) @binding(1) var tileB: texture_storage_2d_array<rgba8unorm, write>;

struct Layers { head: array<vec4u, 64>, v: array<vec4f, 4000> };
@group(1) @binding(4) var<uniform> LY: Layers;
// (phase 42.2, the bake: a lattice's periods on the tile, in 3D (LP) and in the plane of the cells (LC), 0 along an axis that does not wrap)
var<private> LP: vec3i = vec3i(0);
var<private> LC: vec2i = vec2i(0);
fn lyWrap(i: vec3i) -> vec3i {
  let m = max(LP, vec3i(1));
  let r = i - (i / m) * m;
  return select(i, select(r, r + m, r < vec3i(0)), LP > vec3i(0));
}
fn lyWrap2(g: vec2i) -> vec2i {
  let m = max(LC, vec2i(1));
  let r = g - (g / m) * m;
  return select(g, select(r, r + m, r < vec2i(0)), LC > vec2i(0));
}
fn lyCorner(i: vec3i, s: i32) -> f32 { return f32(pcg3(lyWrap(i) + vec3i(s * 7919, s * 104729, s * 1299709)) >> 8u) / 16777216.0; }
// (its value and its gradient along x, y, z: Quilez's analytic derivatives of the quintic interpolation; computed for the layers in relief
// only, nothing measurable was saved, 23/11)
fn lyValue(p: vec3f, s: i32) -> vec4f {
  let i = vec3i(floor(p)); let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  let a = lyCorner(i, s); let b = lyCorner(i + vec3i(1, 0, 0), s); let c = lyCorner(i + vec3i(0, 1, 0), s); let d = lyCorner(i + vec3i(1, 1, 0), s);
  let e = lyCorner(i + vec3i(0, 0, 1), s); let g = lyCorner(i + vec3i(1, 0, 1), s); let k = lyCorner(i + vec3i(0, 1, 1), s); let m = lyCorner(i + vec3i(1, 1, 1), s);
  let k1 = b - a; let k2 = c - a; let k3 = e - a; let k4 = a - b - c + d; let k5 = a - c - e + k; let k6 = a - b - e + g; let k7 = -a + b + c - d + e - g - k + m;
  let v = a + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
  let dv = du * vec3f(k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z, k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x, k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y);
  return vec4f(2.0 * v - 1.0, 2.0 * dv);
}
// (a ramp from a to b, decreasing when a > b, smoothed: a mask's part)
fn lyRamp(a: f32, b: f32, x: f32) -> f32 { let u = clamp((x - a) / (b - a), 0.0, 1.0); return u * u * (3.0 - 2.0 * u); }
// (octave o of period per / 2^o fades from 3 pixels' footprint to one: what would flicker under the TAA is gone, its weight kept; its
// gradient per unit of p with it. Phase 42.1: an octave faded out, and every finer one, not computed: the same sum, the weights' total in
// closed form, exact)
fn lyFbm(p: vec3f, s: i32, n: i32, foot: f32, per: f32, ridged: bool) -> vec4f {
  var r = vec4f(0.0); var q = p; var w = 0.5; let tot = 1.0 - 1.0 / f32(1u << u32(n)); var pe = per; var fr = 1.0; let lp0 = LP;
  for (var o = 0; o < 4; o++) {
    if (o >= n) { break; }
    let k = w * (1.0 - smoothstep(0.33 * pe, pe, 3.0 * foot));
    if (k <= 0.0) { break; }
    var v = lyValue(q, s + o); if (ridged) { v = vec4f(1.0 - 2.0 * abs(v.x), -2.0 * sign(v.x) * v.yzw); }
    r += vec4f(v.x * k, v.yzw * k * fr);
    q *= 2.0; w *= 0.5; pe *= 0.5; fr *= 2.0; LP *= 2;
  }
  LP = lp0;
  return r / tot;
}
// (phase 42.1) A gradient noise and its gradient (Perlin's, the analytic derivatives of the quintic interpolation), times 2: the value
// noise's spread; a corner's gradient from one hash (three fields of ten bits, -1 to 1).
fn lyGrad(i: vec3i, s: i32) -> vec3f { let h = pcg3(lyWrap(i) + vec3i(s * 7919, s * 104729, s * 1299709)); return vec3f(f32(h & 1023u), f32((h >> 10u) & 1023u), f32((h >> 20u) & 1023u)) / 511.5 - 1.0; }
fn lyGradient(p: vec3f, s: i32) -> vec4f {
  // (its corners summed one by one, each by its weight and the weight's derivatives along u: few values live at once)
  let i = vec3i(floor(p)); let w = fract(p);
  let u = w * w * w * (w * (w * 6.0 - 15.0) + 10.0); let du = 30.0 * w * w * (w * (w - 2.0) + 1.0);
  var v = 0.0; var gi = vec3f(0.0); var dvu = vec3f(0.0);
  for (var c = 0; c < 8; c++) {
    let o = vec3i(c & 1, (c >> 1) & 1, c >> 2); let oc = vec3f(o);
    let g = lyGrad(i + o, s); let vc = dot(g, w - oc);
    let wt = select(1.0 - u, u, o == vec3i(1)); let sg = 2.0 * oc - 1.0; let k = wt.x * wt.y * wt.z;
    v += k * vc; gi += k * g; dvu += vc * sg * vec3f(wt.y * wt.z, wt.x * wt.z, wt.x * wt.y);
  }
  let dv = gi + du * dvu;
  return 2.0 * vec4f(v, dv);
}
// (its fractal sum: each octave turned by a fixed rotation (orthonormal) and doubled, no octave along another's axes, faded under the pixel
// as lyFbm; its gradient per unit of p back through the rotations, the transpose of their product)
fn lyFbmGradient(p: vec3f, s: i32, n: i32, foot: f32, per: f32, ridged: bool) -> vec4f {
  let turn = mat3x3f(0.0, 0.8, 0.6, -0.8, 0.36, -0.48, -0.6, -0.48, 0.64);
  var r = vec4f(0.0); var q = p; var w = 0.5; let tot = 1.0 - 1.0 / f32(1u << u32(n)); var pe = per; var back = mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0); let lp0 = LP;
  for (var o = 0; o < 4; o++) {
    if (o >= n) { break; }
    let k = w * (1.0 - smoothstep(0.33 * pe, pe, 3.0 * foot));
    if (k <= 0.0) { break; }
    var v = lyGradient(q, s + o); if (ridged) { v = vec4f(1.0 - 2.0 * abs(v.x), -2.0 * sign(v.x) * v.yzw); }
    r += vec4f(v.x * k, (back * v.yzw) * k);
    q = 2.0 * q; back = 2.0 * back; LP *= 2; w *= 0.5; pe *= 0.5;
  }
  LP = lp0;
  return r / tot;
}
// (a cellular noise in the plane of the face, 2D: its nearest point among 3 × 3, then the distance to its cell's edge among the 5 × 5 around
// that point (the exact distance to the bisectors, Quilez) and the direction across that edge (its gradient is minus it: the joint's relief).
// In 3D, cut by a face, two cells one over the other met it along a bisector almost parallel to it: their joint was a wide dark wedge across
// the cells, Yohan's gradients on the castle's floor, 23/11; 3 × 3 for the edge left joints cut off)
struct LyCell { id: f32, edge: f32, across: vec2f };
fn lyPoint(g: vec2i, s: i32) -> vec3f { let hs = pcg3(vec3i(lyWrap2(g), s * 7919)); return vec3f(f32(hs & 1023u) / 1023.0, f32((hs >> 10u) & 1023u) / 1023.0, f32(hs >> 8u) / 16777216.0); }
fn lyCells(p: vec2f, s: i32) -> LyCell {
  let i = vec2i(floor(p)); let f = fract(p);
  var best = 64.0; var mg = vec2i(0); var mr = vec2f(0.0); var id = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let g = vec2i(x, y); let k = lyPoint(i + g, s); let rr = vec2f(g) + k.xy - f; let d2 = dot(rr, rr);
    if (d2 < best) { best = d2; mg = g; mr = rr; id = k.z; }
  } }
  var edge = 8.0; var across = vec2f(0.0);
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    let g = mg + vec2i(x, y); let rr = vec2f(g) + lyPoint(i + g, s).xy - f; let dd = rr - mr;
    if (dot(dd, dd) > 1e-5) { let nd = normalize(dd); let e = dot(0.5 * (mr + rr), nd); if (e < edge) { edge = e; across = nd; } }
  } }
  return LyCell(id, edge, across);
}
// (a layer's periods on the tile, even: its warp's lattice half as fine wraps too)
fn lyPeriods(f: vec3f) -> vec3i { return vec3i(2.0 * max(vec3f(1.0), round(f * BK.size * 0.5))); }
fn srgbEncode(c: vec3f) -> vec3f { let x = clamp(c, vec3f(0.0), vec3f(1.0)); return select(1.055 * pow(x, vec3f(1.0 / 2.4)) - 0.055, 12.92 * x, x <= vec3f(0.0031308)); }
@compute @workgroup_size(8, 8) fn bake(@builtin(global_invocation_id) g: vec3u) {
  let R = textureDimensions(tileA).x;
  if (g.x >= R || g.y >= R) { return; }
  let uv = (vec2f(g.xy) + 0.5) / f32(R) * BK.size;
  let bakeSide = BK.side == 1u;
  let bakeAt = select(vec3f(uv.x, 0.0, uv.y), vec3f(uv.x, uv.y, 0.0), bakeSide);
  let bakeN = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), bakeSide);
  let look = BK.look; var base = lookColor(look); let skyVis = 1.0; var lyH = 0.0; var lyHR = 0.0;
  var lyRough = 0.0; var lyBump = vec3f(0.0); var lyAo = 1.0;
  {
    // (the point touched itself, never its cell's centre (h.local: a joint in steps of a centimetre); an object's in its frame, from its
    // eye's voxel and fraction as the objects' normals read it)
    // (phase 42.2, the bake: the tile's point and the normal of its face; no footprint, no height)
    let at = bakeAt; let foot = 0.0; let nl = bakeN; let up = 0.0;
    let hd = LY.head[look >> 2][look & 3]; let start = i32(hd & 0xffffu); let count = i32(hd >> 16u);
    var t0 = 0.5; var t1 = 0.5; var grad = vec3f(0.0);
    for (var j = 0; j < 3; j++) {
      if (j >= count) { break; }
      let o = (start + j) * 10; let a = LY.v[o]; let b = LY.v[o + 1]; let c = LY.v[o + 2]; let d = LY.v[o + 3];
      let e = LY.v[o + 4]; let mf = LY.v[o + 5]; let mg = LY.v[o + 6]; let mh = LY.v[o + 7]; let lw = LY.v[o + 8]; let lx = LY.v[o + 9];
      let kind = i32(a.x + 0.5); let seed = i32(c.w + 0.5); let flags = u32(e.w + 0.5);
      // (its mask first: a layer that does not show here costs no noise)
      var m = 1.0;
      if ((flags & 1u) != 0u) { m *= lyRamp(mf.x, mf.y, dot(nl, e.xyz)); }
      if ((flags & 2u) != 0u) { m *= lyRamp(mf.z, mf.w, skyVis); }
      // (the bake: a height or a distance means nothing on a tile, those masks left out)
      if ((flags & 16u) != 0u) { m *= lyRamp(mh.z, mh.w, select(t0, t1, mh.y > 0.5)); }
      // (the bake: the layer's lattice snapped to a whole number of periods on the tile, even for its warp's)
      let per = lyPeriods(a.yzw); LP = per; LC = select(per.xz, per.xy, bakeSide); let fq = vec3f(per) / BK.size;
      var q = at * fq; let fade = 1.0 - smoothstep(0.33 * d.z, d.z, 3.0 * foot);
      if (c.y > 0.0 && m > 0.0 && fade > 0.0) { LP = per / 2; let wq = q * 0.5; q += c.y * fq * vec3f(lyValue(wq, seed + 11).x, lyValue(wq + 17.0, seed + 12).x, lyValue(wq + 31.0, seed + 13).x); LP = per; }
      var t = 0.5; var g = vec3f(0.0); var joint = 0.0;
      if (m > 0.0 && fade > 0.0) {
        if (kind == 1) { let v = lyFbm(q, seed, i32(c.x + 0.5), foot, d.z, false); t = 0.5 + 0.5 * v.x; g = 0.5 * v.yzw; }
        if (kind == 3) { let v = lyFbm(q, seed + 5, i32(c.x + 0.5), foot, d.z, true); t = 0.5 + 0.5 * v.x; g = 0.5 * v.yzw; }
        if (kind >= 4) { let v = lyFbmGradient(q, seed + select(0, 5, kind == 5), i32(c.x + 0.5), foot, d.z, kind == 5); t = clamp(0.5 + 0.5 * v.x, 0.0, 1.0); g = 0.5 * v.yzw; }
        if (kind == 2) {
          // (the face's plane: the dominant axis of the normal; its 2D gradient back on its two axes)
          let n = abs(nl); let onX = n.x > n.y && n.x > n.z; let onZ = !onX && n.z > n.y;
          var cp = select(select(q.xz, q.xy, onZ), q.zy, onX);
          // (phase 42.1: one value noise three times finer than a cell: its gradient moves the plane (its edges no straight lines), its value
          // changes the joint's width along it)
          var ev = vec4f(0.0); if (lx.y > 0.0 || lx.z > 0.0) { LP = vec3i(3 * LC, 0); ev = lyValue(vec3f(cp * 3.0, 0.0), seed + 21); LP = per; }
          cp += lx.y * 0.3 * ev.yz;
          let jw = d.x * max(0.0, 1.0 + lx.z * ev.x);
          let cl = lyCells(cp, seed); t = mix(0.5, cl.id, fade);
          if (d.x > 0.0) {
            // (a joint 1 at the edge, 0 from d.x on; its relief a groove one joint wider, the cell's edge rounded into it where the joint
            // does not darken it: the height −bevel, its gradient −dB/dedge × −across)
            let u = clamp((cl.edge - 0.5 * jw) / (0.5 * jw), 0.0, 1.0); joint = (1.0 - u * u * (3.0 - 2.0 * u)) * fade;
            let ub = clamp((cl.edge - 0.5 * jw) / (1.5 * jw), 0.0, 1.0);
            let s2 = -6.0 * ub * (1.0 - ub) / (1.5 * jw) * fade * cl.across;
            g = select(select(vec3f(s2.x, 0.0, s2.y), vec3f(s2.x, s2.y, 0.0), onZ), vec3f(0.0, s2.y, s2.x), onX);
          }
        }
      }
      base = mix(base, b.rgb, clamp(b.w * (2.0 * t - 1.0), 0.0, 1.0) * m);
      // (phase 42.1: the low colour where the field is low; the hollows, a cell's joint or the field's low part, hiding the sky)
      if (lw.w > 0.0) { base = mix(base, lw.rgb, clamp(lw.w * (1.0 - 2.0 * t), 0.0, 1.0) * m); }
      if (lx.x > 0.0) { let hl = clamp(1.0 - 2.0 * t, 0.0, 1.0); lyAo *= 1.0 - lx.x * select(hl * hl, joint, kind == 2) * m; }
      base *= 1.0 - d.y * joint * m;
      lyRough += c.z * (2.0 * t - 1.0) * m;
      grad += d.w * m * g * fq; lyH += d.w * m * (t - 0.5 - joint); lyHR += d.w * m;
      if (j == 0) { t0 = t; } else { t1 = t; }
    }
    lyBump = grad;
  }
  var nb = bakeN;
  if (dot(lyBump, lyBump) > 0.0) { let tg = lyBump - bakeN * dot(lyBump, bakeN); let tl = length(tg); nb = normalize(bakeN - tg * min(1.0, 0.7 / max(tl, 1e-6))); }
  let tn = select(nb.xz, nb.xy, bakeSide);
  var rough = P.looks[4 * look + 1].x; if (lyRough != 0.0) { rough = clamp(rough + lyRough, 0.02, 0.999); }
  textureStore(tileA, g.xy, BK.layer, vec4f(srgbEncode(base), lyAo));
  // (the height on 0 to 1 by the look's whole relief, whatever its size: what the splat's blend reads; 0.5 without relief)
  textureStore(tileB, g.xy, BK.layer, vec4f(tn * 0.5 + 0.5, rough, clamp(0.5 + 0.5 * lyH / max(lyHR, 1e-6), 0.0, 1.0)));
}