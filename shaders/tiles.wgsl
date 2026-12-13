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
fn lookColor(l: i32) -> vec3f { return lookPart(l, 0).xyz; }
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
@group(0) @binding(2) var objects: texture_2d<f32>;
@group(0) @binding(12) var<storage, read> objectSlots: array<i32>;
const TREE_ID: i32 = 2047;
fn obj(i: i32, id: i32) -> vec4f { return textureLoad(objects, vec2i(i, id), 0); }
// The looks past the 256 of P.looks (the models with a palette of their own, own.rs): at the head of objectSlots, 20 words each: its four rows as
// P.looks has them, the word of its first layer and how many it has, its tile + 1 and 1 over its size.
fn ownRow(w: i32) -> vec4f { return bitcast<vec4f>(vec4i(objectSlots[w], objectSlots[w + 1], objectSlots[w + 2], objectSlots[w + 3])); }
// Row k of look l: every reading of a look an object may have goes by here (colour, variation; roughness, metal, opacity, intensity; tint, outline;
// glow, sway).
fn lookPart(l: i32, k: i32) -> vec4f { if (l < 256) { return P.looks[4 * l + k]; } return ownRow(20 * (l - 256) + 4 * k); }
// The look of cell matter m of object id: its palette's when it has one of its own (texel 1.w: the first of its 256 words + 1; an entry each: its
// look, its matter << 16, its flags << 24: those of P.entries[m].w, 8 for a colour of its own), else the entry's.
fn lookAt(m: i32, id: i32) -> i32 {
  if (id >= 0 && id != TREE_ID) { let at = i32(obj(1, id).w); if (at > 0) { return objectSlots[at - 1 + m] & 0xffff; } }
  return entryLook(m);
}
// The tile of look l: its layer + 1, 1 over its size.
fn tileOf(l: i32) -> vec4f { if (l < 256) { return SL[l]; } let w = 20 * (l - 256) + 18; return vec4f(bitcast<f32>(objectSlots[w]), bitcast<f32>(objectSlots[w + 1]), 0.0, 0.0); }
fn rotateQ(v: vec3f, q: vec4f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
@group(1) @binding(0) var viewA: texture_2d<f32>;
@group(1) @binding(1) var viewB: texture_2d<i32>;
@group(1) @binding(2) var tilesA: texture_2d_array<f32>;
@group(1) @binding(3) var tileSampler: sampler;
@group(1) @binding(4) var<storage, read_write> SO: array<vec2u>;
@group(1) @binding(5) var<uniform> SL: array<vec4f, 260>;
@group(1) @binding(6) var tilesB: texture_2d_array<f32>;
@group(1) @binding(7) var splatTex: texture_2d<u32>;
// (phase 42.3: a ground's candidates, three at most: its entries and their weights; the same entry's weights summed; an entry the map lists
// with no weight stays one (a halo over the whole texel leaves the ground's own entry at 0: it is still what the generator puts there))
struct Cand { e: vec3i, w: vec3f };
fn candAdd(c: Cand, e: i32, w: f32) -> Cand {
  var r = c;
  if (e <= 0) { return r; }
  if (r.e.x == e) { r.w.x += w; } else if (r.e.y == e) { r.w.y += w; } else if (r.e.z == e) { r.w.z += w; }
  else if (r.e.x < 0) { r.e.x = e; r.w.x = w; } else if (r.e.y < 0) { r.e.y = e; r.w.y = w; } else if (r.e.z < 0) { r.e.z = e; r.w.z = w; }
  return r;
}
// (one candidate's tops' tile at the point (its own side), its taps and its score: its weight plus the depth times its height; -1e9 when it
// has no tile or no weight)
struct SplatTap { t: Taps, s: f32 };
fn splatTap(e: i32, w: f32, xz: vec2f, gx: vec2f, gy: vec2f, depth: f32, hex: bool, cells: f32) -> SplatTap {
  let none = SplatTap(Taps(vec4f(0.0), vec4f(0.0)), -1e9);
  if (e <= 0 || w < 0.01) { return none; }
  let sj = SL[entryLook(e)];
  if (sj.x < 0.5) { return none; }
  let t = tileTaps(xz * sj.y, gx * sj.y, gy * sj.y, 2 * (i32(sj.x + 0.5) - 1), hex, cells);
  return SplatTap(t, w + depth * t.b.w);
}
// A hash of a whole cell (p: whole numbers, exact in a float up to 16 km in cm). (session 70: the sine of a dot product of the cell, times 43758, of cells
// 10 m from the origin had 497 values over 4 096 cells on the RTX 2070, 13 at 1 km: the sine of 1e5 to 1e8 keeps no fraction in f32)
fn pcg3(c: vec3i) -> u32 {
  var v = bitcast<vec3u>(c) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v.x;
}
// (the tiles' two maps at a point of a projection, with its footprint)
struct Taps { a: vec4f, b: vec4f };
fn tileTap(t: vec2f, gx: vec2f, gy: vec2f, layer: i32) -> Taps { return Taps(textureSampleGrad(tilesA, tileSampler, t, layer, gx, gy), textureSampleGrad(tilesB, tileSampler, t, layer, gx, gy)); }
// (a vertex's shift of the tile, drawn from its place and its layer)
fn hexShift(v: vec2i, layer: i32) -> vec2f { let h = pcg3(vec3i(v, layer)); return vec2f(f32(h & 65535u), f32(h >> 16u)) / 65536.0; }
// (hex tiling: the triangle grid over the tile at `scale` cells a tile, each of its vertices the tile shifted by its own draw; the three
// taps of the point's triangle blended by their weights sharpened and by the tiles' height (a stone stands over the earth between); no
// turn, a grain along an axis keeps its direction)
fn tileTaps(t: vec2f, gx: vec2f, gy: vec2f, layer: i32, hex: bool, scale: f32) -> Taps {
  if (!hex) { return tileTap(t, gx, gy, layer); }
  let st = t * scale; let sk = vec2f(st.x - 0.57735027 * st.y, 1.15470054 * st.y);
  let base = vec2i(floor(sk)); let f = fract(sk); let z = 1.0 - f.x - f.y;
  var w3 = vec3f(z, f.y, f.x); var v1 = base; var v2 = base + vec2i(0, 1); var v3 = base + vec2i(1, 0);
  if (z <= 0.0) { w3 = vec3f(-z, 1.0 - f.y, 1.0 - f.x); v1 = base + vec2i(1, 1); v2 = base + vec2i(1, 0); v3 = base + vec2i(0, 1); }
  let s1 = tileTap(t + hexShift(v1, layer), gx, gy, layer); let s2 = tileTap(t + hexShift(v2, layer), gx, gy, layer); let s3 = tileTap(t + hexShift(v3, layer), gx, gy, layer);
  var k = pow(w3, vec3f(4.0)) * (vec3f(s1.b.w, s2.b.w, s3.b.w) + 0.25); k /= (k.x + k.y + k.z);
  return Taps(k.x * s1.a + k.y * s2.a + k.z * s3.a, k.x * s1.b + k.y * s2.b + k.z * s3.b);
}
fn octWord(n: vec3f) -> u32 {
  var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.0) { p = (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0)); }
  let e = vec2u(clamp(p * 0.5 + 0.5, vec2f(0.0), vec2f(1.0)) * 4095.0 + 0.5);
  return e.x | (e.y << 12u);
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let size = textureDimensions(viewA);
  if (g.x >= size.x || g.y >= size.y) { return; }
  let q = vec2i(g.xy); let i = g.y * size.x + g.x;
  let a = textureLoad(viewA, q, 0); let b = vec4u(textureLoad(viewB, q, 0));
  let id = i32((b.x >> 22u) | ((b.y >> 22u) << 10u)) - 1;
  if (id < 0) { SO[i] = vec2u(0u); return; }
  let look = lookAt(i32(b.z >> 24u), id); let sl = tileOf(look);
  if (sl.x < 0.5) { SO[i] = vec2u(0u); return; }
  // (the point the lighting's ray meets: its pixel jittered as there, the distance of the view's hit)
  let at = vec2f(g.xy) + 0.5 + P.jitter.xy;
  let uv = vec2f(at.x / P.resolution.x, 1.0 - at.y / P.resolution.y);
  let pp = (uv * 2.0 - 1.0) * vec2f(P.resolution.x / P.resolution.y, 1.0);
  let rd = normalize(P.forward.xyz + P.fov * (pp.x * P.right.xyz + pp.y * P.up.xyz));
  let point = P.eye.xyz + rd * a.w;
  // (the pixel's footprint on the hit's plane: the next pixel's ray along x and y, met on that plane; a grazing look bounded)
  let k = 2.0 * P.fov / P.resolution.y; let dx = k * P.right.xyz; let dy = -k * P.up.xyz;
  let dn0 = dot(a.xyz, rd); let dn = select(min(dn0, -0.02), max(dn0, 0.02), dn0 > 0.0);
  let dpx = a.w * (dx - rd * (dot(a.xyz, dx) / dn)); let dpy = a.w * (dy - rd * (dot(a.xyz, dy) / dn));
  // (an object's point, normal and footprint in its frame, as its layers read it; the terrain's in the world's)
  let oi = max(id, 0); let rq = obj(2, oi); let back = vec4f(-rq.xyz, rq.w); let tree = id == TREE_ID;
  let pl = select((rotateQ(point - P.eye.xyz, back) * 100.0 + obj(7, oi).xyz + obj(4, oi).xyz) * 0.01, point, tree);
  let nl = select(rotateQ(a.xyz, back), a.xyz, tree);
  let lx = select(rotateQ(dpx, back), dpx, tree); let ly = select(rotateQ(dpy, back), dpy, tree);
  // (the projections: the tops' tile along y, the sides' along x and z, each with its axes U, V; triplanar (SL's last row: x), their
  // weights the normal's components to the power z, those under 0.02 not read; else the dominant axis alone; hex tiling: y, its cells w)
  let fl = SL[256]; let n = abs(nl);
  var w = pow(n, vec3f(fl.z)); w /= w.x + w.y + w.z;
  if (fl.x < 0.5) { let top = n.y >= n.x && n.y >= n.z; let onX = !top && n.x >= n.z; w = select(select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), onX), vec3f(0.0, 1.0, 0.0), top); }
  var ca = vec4f(0.0); var cb = vec4f(0.0); var bend = vec3f(0.0); var wsum = 0.0;
  for (var ax = 0; ax < 3; ax++) {
    let wa = w[ax];
    if (wa < 0.02) { continue; }
    let U = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), ax == 0); let V = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), ax == 1);
    let t2 = vec2f(dot(pl, U), dot(pl, V)) * sl.y;
    let gx = vec2f(dot(lx, U), dot(lx, V)) * sl.y; let gy = vec2f(dot(ly, U), dot(ly, V)) * sl.y;
    let tp = tileTaps(t2, gx, gy, 2 * (i32(sl.x + 0.5) - 1) + select(1, 0, ax == 1), fl.y > 0.5, fl.w);
    ca += wa * tp.a; cb += wa * tp.b; wsum += wa;
    // (the normal bent by the tile's relief: its in-plane part along U and V)
    bend += wa * (U * (tp.b.x * 2.0 - 1.0) + V * (tp.b.y * 2.0 - 1.0));
  }
  ca /= wsum; cb /= wsum; bend /= wsum;
  // (phase 42.3: the ground's splat (SL's rows 257, 258): on the terrain's tops, the entries its map gives
  // around the point and their weights (its four texels, bilinear), each candidate's tops' tile, blended by height (its weight plus its
  // tile's height times the depth, the highest and those within the depth of it: the earth in the paving's joints first); only where the
  // hit's own entry is one of them (an edited cell keeps its own look), faded out before the map's window ends)
  let sp = SL[257];
  if (sp.x > 0.5 && tree && nl.y > 0.6) {
    let nn = i32(sp.z); let cpos = pl.xz / sp.y - 0.5; let i0 = vec2i(floor(cpos)); let fr = cpos - floor(cpos);
    let cen = SL[258].xy; let dc = max(abs(f32(i0.x) - cen.x), abs(f32(i0.y) - cen.y));
    let keep = 1.0 - smoothstep(f32(nn / 2) - 12.0, f32(nn / 2) - 4.0, dc);
    var cd = Cand(vec3i(-1), vec3f(0.0)); var mac = vec2f(0.0);
    for (var k = 0; k < 4; k++) {
      let o = vec2i(k & 1, k >> 1);
      let a = i0 + o; let r = a - (a / nn) * nn; let ti = select(r, r + nn, r < vec2i(0));
      let v = textureLoad(splatTex, ti, 0);
      let bw = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
      mac += bw * vec2f((f32(v.w & 255u) - 128.0) / 127.0, f32(v.w >> 8u) / 255.0);
      let wb = f32(v.y >> 8u) / 255.0; let wc = f32(v.z & 255u) / 255.0;
      cd = candAdd(cd, i32(v.x & 255u), bw * (1.0 - wb - wc)); cd = candAdd(cd, i32(v.x >> 8u), bw * wb); cd = candAdd(cd, i32(v.y & 255u), bw * wc);
    }
    let me = i32(b.z >> 24u);
    if (keep > 0.0 && (cd.e.x == me || cd.e.y == me || cd.e.z == me) && (cd.e.y > 0 || cd.e.z > 0)) {
      let gx2 = vec2f(lx.x, lx.z); let gy2 = vec2f(ly.x, ly.z);
      let s0 = splatTap(cd.e.x, cd.w.x, pl.xz, gx2, gy2, sp.w, fl.y > 0.5, fl.w);
      let s1 = splatTap(cd.e.y, cd.w.y, pl.xz, gx2, gy2, sp.w, fl.y > 0.5, fl.w);
      let s2 = splatTap(cd.e.z, cd.w.z, pl.xz, gx2, gy2, sp.w, fl.y > 0.5, fl.w);
      let top = max(s0.s, max(s1.s, s2.s));
      let hw = max(vec3f(s0.s, s1.s, s2.s) - vec3f(top - SL[258].z), vec3f(0.0)); let ht = hw.x + hw.y + hw.z;
      if (ht > 0.0) {
        let sa = (hw.x * s0.t.a + hw.y * s1.t.a + hw.z * s2.t.a) / ht; let sb = (hw.x * s0.t.b + hw.y * s1.t.b + hw.z * s2.t.b) / ht;
        ca = mix(ca, sa, keep); cb = mix(cb, sb, keep);
        bend = mix(bend, vec3f(sb.x * 2.0 - 1.0, 0.0, sb.y * 2.0 - 1.0), keep);
      }
    }
    // (the macro variation: a crest drier and golden, a hollow greener (the curvature, SL's row 258.w); a band above the
    // water darker and less rough (its darkening, row 259.x))
    if (keep > 0.0) {
      let cv = SL[258].w * keep; let wet = SL[259].x * mac.y * keep;
      let tint = mix(vec3f(1.0), vec3f(1.14, 1.05, 0.8), clamp(mac.x * cv, 0.0, 1.0)) * mix(vec3f(1.0), vec3f(0.86, 0.97, 0.84), clamp(-mac.x * cv, 0.0, 1.0));
      ca = vec4f(ca.rgb * tint * (1.0 - wet), ca.a); cb.z *= 1.0 - 0.5 * mac.y * keep;
    }
  }
  // (in the object's frame, then the world's)
  let bentL = normalize(nl + bend);
  let bent = select(rotateQ(bentL, rq), bentL, tree);
  let e = vec3u(sqrt(clamp(ca.rgb, vec3f(0.0), vec3f(1.0))) * 255.0 + 0.5);
  let ao = u32(clamp(ca.a, 0.0, 1.0) * 255.0 + 0.5);
  let rough = u32(clamp(cb.z, 0.0, 1.0) * 127.0 + 0.5);
  SO[i] = vec2u(e.x | (e.y << 8u) | (e.z << 16u) | (ao << 24u), 1u | (rough << 1u) | (octWord(bent) << 8u));
}